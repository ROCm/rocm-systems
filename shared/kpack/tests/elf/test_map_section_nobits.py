"""Regression tests for NOBITS PT_LOAD offset collisions in the kpack transform.

Background:
-----------
A bss-only PT_LOAD (``p_filesz == 0``) keeps whatever ``p_offset`` the linker
gave it, even though it occupies no bytes in the file.  Real binaries get one
from ``.lbss`` (``-mcmodel=large``) or a trailing ``.bss``.  ``ElfVerifier``
rejects any other PT_LOAD that starts at that same ``p_offset``:

    PT_LOAD segments N and M share file offset 0x... (NOBITS collision)

The transform picks a fresh, page-aligned file offset in three places, and each
of them must step past bss-only offsets:

* ``map_section_to_load()`` when it splices ``.rocm_kpack_ref`` in before the
  first non-allocatable section (the debug-info / ASAN layout),
* ``ProgramHeaderManager._relocate_to_end()`` when the program header table no
  longer fits in place,
* ``normalize_phdr_vaddr()`` when it moves the relocated table above the
  address ceiling of an executable.

Every step is a whole page of the *target* page size (64 KiB on PPC64), and the
moved table must start on such a page boundary so that it never shares a
virtual page with another segment.

These tests build small debug-info ELFs with the system C compiler, so they do
not depend on the bundled (Git LFS) test assets.  The bss-only segments are
created by repurposing non-essential program headers (PT_GNU_STACK, ...) of the
freshly compiled binary; the tests only check ELF structure and never run the
binary.
"""

import shutil
import struct
import subprocess
import sys
from pathlib import Path

import pytest

from rocm_kpack.elf import (
    ElfSurgery,
    ElfVerifier,
    kpack_offload_binary,
    map_section_to_load,
    normalize_phdr_vaddr,
    read_kpack_ref_marker,
    ProgramHeader,
    PT_LOAD,
    PT_GNU_STACK,
    PT_GNU_RELRO,
    PT_GNU_EH_FRAME,
    PF_R,
    PF_W,
)
from rocm_kpack.elf.types import ELF_MAGIC, EM_PPC64, get_arch_config

# ELF identification fields kpack depends on (System V ABI, ELF64).
EI_CLASS = 4
EI_DATA = 5
ELFCLASS64 = 2
ELFDATA2LSB = 1
E_MACHINE_OFFSET = 18

KPACK_REF_SECTION = ".rocm_kpack_ref"
KPACK_REF_CONTENT = b"\x5a" * 0xB0
KPACK_SEARCH_PATHS = ["../.kpack/nobits_test.kpack"]
KERNEL_NAME = "nobits_test"

# Program headers that are safe to repurpose as bss-only PT_LOADs in a test
# binary, in preference order.
REPURPOSABLE_PHDR_TYPES = (PT_GNU_STACK, PT_GNU_RELRO, PT_GNU_EH_FRAME)

# A file offset that is page-aligned for every supported page size and far
# beyond anything the transform can pick.  A bss-only PT_LOAD planted here has
# the same effect on virtual addresses as a real trap but collides with
# nothing, which lets a test observe where the transform puts things before it
# plants the trap at exactly that offset.
FAR_OFFSET = 1 << 40

PPC64_PAGE_SIZE = 0x10000

MINIMAL_SOURCE = "int main(void) { return 0; }\n"

# A host program shaped like a HIP fat binary: one __CudaFatBinaryWrapper in
# .hipFatBinSegment pointing at .hip_fatbin.  .hip_fatbin is smaller than a
# page, so zero-paging is a no-op and file offsets are not shifted afterwards.
# The large .bss puts the address ceiling far above the file size, which makes
# normalize_phdr_vaddr() move the program header table in executables.
FAT_BINARY_SOURCE = """
struct wrapper {
    unsigned int magic;
    unsigned int version;
    const void *binary;
    void *reserved1;
};

__attribute__((section(".hip_fatbin"), used))
static const char fatbin[0x60] = {1};

__attribute__((section(".hipFatBinSegment"), used))
static struct wrapper wrapper = {0x48495046, 1, fatbin, 0};

static char large_bss[0x40000];

int touch_bss(void) {
    large_bss[1] = 1;
    return large_bss[0];
}

int main(void) { return touch_bss(); }
"""

pytestmark = pytest.mark.skipif(
    not sys.platform.startswith("linux") or shutil.which("cc") is None,
    reason="requires Linux and a C compiler to build a debug-info ELF",
)


def _unsupported_target_reason(binary: Path) -> str | None:
    """Why kpack cannot handle the compiler's output, or None if it can.

    Only the ELF class, byte order and ``e_machine`` are inspected.  Anything
    else that is wrong with the file (bad magic, truncation, a parser
    regression) is left for ``ElfSurgery.load()`` to report as a test failure.
    """
    header = binary.read_bytes()[: E_MACHINE_OFFSET + 2]
    if len(header) < E_MACHINE_OFFSET + 2 or header[:4] != ELF_MAGIC:
        return None
    if header[EI_CLASS] != ELFCLASS64:
        return "not a 64-bit ELF (ELFCLASS64)"
    if header[EI_DATA] != ELFDATA2LSB:
        return "not a little-endian ELF (ELFDATA2LSB)"
    e_machine = struct.unpack_from("<H", header, E_MACHINE_OFFSET)[0]
    try:
        get_arch_config(e_machine)
    except ValueError as exc:
        return str(exc)
    return None


def _build(
    tmp_path_factory: pytest.TempPathFactory, name: str, source: str, *flags: str
) -> Path:
    """Compile ``source`` with debug info; skip if kpack cannot handle the target."""
    build_dir = tmp_path_factory.mktemp(name)
    source_path = build_dir / f"{name}.c"
    source_path.write_text(source)
    binary = build_dir / name
    subprocess.run(
        ["cc", "-g", *flags, "-o", str(binary), str(source_path)],
        check=True,
        capture_output=True,
    )
    reason = _unsupported_target_reason(binary)
    if reason is not None:
        pytest.skip(f"C compiler target is not supported by kpack: {reason}")
    # A supported target must parse; an error here is a real failure, not a skip.
    ElfSurgery.load(binary)
    return binary


@pytest.fixture(scope="module")
def debug_elf(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A small ELF with non-allocatable (.debug_*) sections after the alloc ones."""
    return _build(tmp_path_factory, "nobits_elf", MINIMAL_SOURCE)


def _build_large_page(
    tmp_path_factory: pytest.TempPathFactory, name: str, source: str
) -> Path:
    """Build ``source`` laid out for 64 KiB pages and mark it as a PPC64 binary.

    kpack derives the page size from ``e_machine`` alone, so relabelling a
    binary whose segments are already 64 KiB-congruent exercises the PPC64 page
    size without a cross compiler.
    """
    binary = _build(
        tmp_path_factory,
        name,
        source,
        f"-Wl,-z,max-page-size={PPC64_PAGE_SIZE:#x}",
    )
    surgery = ElfSurgery.load(binary)
    surgery.ehdr.e_machine = EM_PPC64
    surgery.update_elf_header()
    surgery.save(binary)
    return binary


@pytest.fixture(scope="module")
def large_page_elf(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """``debug_elf`` with 64 KiB pages."""
    return _build_large_page(tmp_path_factory, "nobits_large_page_elf", MINIMAL_SOURCE)


@pytest.fixture(scope="module")
def fat_executable(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A debug-info executable with .hip_fatbin, a wrapper, and a large .bss."""
    return _build(tmp_path_factory, "nobits_fat_exe", FAT_BINARY_SOURCE)


@pytest.fixture(scope="module")
def large_page_fat_executable(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """``fat_executable`` with 64 KiB pages."""
    return _build_large_page(
        tmp_path_factory, "nobits_large_page_fat_exe", FAT_BINARY_SOURCE
    )


@pytest.fixture(scope="module")
def fat_shared_library(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A debug-info shared library with .hip_fatbin and a wrapper."""
    return _build(
        tmp_path_factory, "nobits_fat_lib", FAT_BINARY_SOURCE, "-shared", "-fPIC"
    )


def _plant_bss_only_loads(surgery: ElfSurgery, nobits_offsets: list[int]) -> None:
    """Rewrite spare program headers into bss-only PT_LOADs at ``nobits_offsets``.

    One existing, non-essential program header is rewritten into a bss-only
    PT_LOAD (``p_filesz == 0``) for each requested ``p_offset``.  The headers
    get distinct virtual addresses above every existing segment, congruent with
    their offset so the alignment invariant
    ``p_offset % page == p_vaddr % page`` holds.
    """
    if not nobits_offsets:
        return

    page = surgery.page_size
    max_end = max(ph.p_vaddr + ph.p_memsz for _, ph in surgery.iter_load_segments())
    next_vaddr = (max_end + page - 1) // page * page

    candidates = [
        idx
        for wanted in REPURPOSABLE_PHDR_TYPES
        for idx, ph in surgery.iter_program_headers()
        if ph.p_type == wanted
    ]
    if len(candidates) < len(nobits_offsets):
        pytest.skip("compiled binary has too few program headers to repurpose")

    for slot, offset in zip(candidates, nobits_offsets):
        vaddr = next_vaddr + (offset % page)
        next_vaddr += 2 * page
        surgery.update_program_header(
            slot,
            ProgramHeader(
                p_type=PT_LOAD,
                p_flags=PF_R | PF_W,
                p_offset=offset,
                p_vaddr=vaddr,
                p_paddr=vaddr,
                p_filesz=0,
                p_memsz=0x61,
                p_align=page,
            ),
        )


def _prepare(binary: Path, nobits_offsets: list[int]) -> ElfSurgery:
    """Load ``binary``, add the kpack ref section, and plant bss-only PT_LOADs."""
    surgery = ElfSurgery.load(binary)
    surgery.add_section(name=KPACK_REF_SECTION, content=KPACK_REF_CONTENT)
    _plant_bss_only_loads(surgery, nobits_offsets)
    return surgery


def _transform(binary: Path, tmp_path: Path, nobits_offsets: list[int]) -> ElfSurgery:
    """Plant bss-only PT_LOADs in a copy of ``binary`` and run the full transform."""
    tag = "_".join(f"{offset:x}" for offset in nobits_offsets) or "plain"
    source = tmp_path / f"{binary.name}.{tag}.in"
    output = tmp_path / f"{binary.name}.{tag}.out"

    surgery = ElfSurgery.load(binary)
    _plant_bss_only_loads(surgery, nobits_offsets)
    surgery.save(source)

    kpack_offload_binary(
        source,
        output,
        kpack_search_paths=KPACK_SEARCH_PATHS,
        kernel_name=KERNEL_NAME,
    )

    marker = read_kpack_ref_marker(output)
    assert marker == {
        "kpack_search_paths": KPACK_SEARCH_PATHS,
        "kernel_name": KERNEL_NAME,
    }
    return ElfSurgery.load(output)


def _nobits_collisions(surgery: ElfSurgery) -> list[tuple[int, int]]:
    """Independent re-check: PT_LOAD pairs sharing p_offset where one is filesz 0."""
    loads = list(surgery.iter_load_segments())
    collisions = []
    for i, (idx_a, a) in enumerate(loads):
        for idx_b, b in loads[i + 1 :]:
            if a.p_offset == b.p_offset and (a.p_filesz == 0 or b.p_filesz == 0):
                collisions.append((idx_a, idx_b))
    return collisions


def _assert_clean(surgery: ElfSurgery) -> None:
    assert _nobits_collisions(surgery) == []
    assert ElfVerifier.verify_data(surgery.data).errors == []


def _natural_offset(binary: Path) -> int:
    """File offset map_section_to_load() picks when nothing is in the way."""
    surgery = _prepare(binary, [])
    result = map_section_to_load(surgery, KPACK_REF_SECTION)
    assert result.success, result.error
    return result.file_offset


def _kpack_ref_offset(surgery: ElfSurgery) -> int:
    section = surgery.find_section(KPACK_REF_SECTION)
    assert section is not None
    return section.offset


def _phdr_table_load(surgery: ElfSurgery) -> ProgramHeader:
    """The PT_LOAD that starts exactly at the (relocated) program header table."""
    e_phoff = surgery.ehdr.e_phoff
    covering = [
        ph
        for _, ph in surgery.iter_load_segments()
        if ph.p_offset == e_phoff and ph.p_filesz > 0
    ]
    assert len(covering) == 1, "program header table was not relocated"
    return covering[0]


def _assert_table_on_own_pages(surgery: ElfSurgery) -> None:
    """The table's PT_LOAD shares no virtual page with any other PT_LOAD.

    Two segments in one virtual page must be backed by the same file page.  The
    relocated table never is, so it has to start on a page of its own, where a
    page is the *target* page size (64 KiB on PPC64), not 4 KiB.
    """
    page = surgery.page_size
    table = _phdr_table_load(surgery)
    table_pages = range(
        table.p_vaddr // page, (table.p_vaddr + table.p_memsz - 1) // page + 1
    )
    for idx, ph in surgery.iter_load_segments():
        if ph.p_memsz == 0 or (
            ph.p_offset == table.p_offset and ph.p_vaddr == table.p_vaddr
        ):
            continue
        first = ph.p_vaddr // page
        last = (ph.p_vaddr + ph.p_memsz - 1) // page
        assert (
            last < table_pages.start or first >= table_pages.stop
        ), f"program header table at {table.p_vaddr:#x} shares a {page:#x} page with PT_LOAD {idx} at {ph.p_vaddr:#x}"


def _map_and_normalize(binary: Path, nobits_offsets: list[int]) -> ElfSurgery:
    """Map .rocm_kpack_ref and normalize the table, with traps planted first."""
    surgery = _prepare(binary, nobits_offsets)
    result = map_section_to_load(surgery, KPACK_REF_SECTION)
    assert result.success, result.error
    relocated_offset = surgery.ehdr.e_phoff
    assert normalize_phdr_vaddr(surgery)
    assert (
        surgery.ehdr.e_phoff != relocated_offset
    ), "fixture must make normalize_phdr_vaddr() move the table"
    return surgery


class TestMapSectionNobitsCollision:
    """map_section_to_load() must not reuse a bss-only PT_LOAD's p_offset."""

    def test_baseline_has_no_collision(self, debug_elf: Path):
        """Sanity check: the unmodified debug-info binary maps cleanly."""
        surgery = _prepare(debug_elf, [])
        result = map_section_to_load(surgery, KPACK_REF_SECTION)

        assert result.success, result.error
        _assert_clean(surgery)

    def test_skips_offset_used_by_bss_only_load(self, debug_elf: Path):
        """A bss-only PT_LOAD at the natural insert offset pushes it one page."""
        natural = _natural_offset(debug_elf)

        surgery = _prepare(debug_elf, [natural])
        page = surgery.page_size
        result = map_section_to_load(surgery, KPACK_REF_SECTION)

        assert result.success, result.error
        assert (
            result.file_offset != natural
        ), f"new PT_LOAD reused bss-only p_offset {natural:#x} (NOBITS collision)"
        assert result.file_offset == natural + page
        assert result.file_offset % page == result.vaddr % page
        _assert_clean(surgery)

    def test_skips_consecutive_bss_only_offsets(self, debug_elf: Path):
        """Several bss-only PT_LOADs on consecutive pages are all skipped."""
        natural = _natural_offset(debug_elf)
        page = ElfSurgery.load(debug_elf).page_size

        surgery = _prepare(debug_elf, [natural, natural + page])
        result = map_section_to_load(surgery, KPACK_REF_SECTION)

        assert result.success, result.error
        assert result.file_offset == natural + 2 * page
        assert result.file_offset % page == result.vaddr % page
        _assert_clean(surgery)

    def test_section_header_matches_new_load_segment(self, debug_elf: Path):
        """The relocated section header and its PT_LOAD agree on the offset."""
        natural = _natural_offset(debug_elf)

        surgery = _prepare(debug_elf, [natural])
        result = map_section_to_load(surgery, KPACK_REF_SECTION)
        assert result.success, result.error

        section = surgery.find_section(KPACK_REF_SECTION)
        assert section is not None
        assert section.is_alloc
        assert section.offset == result.file_offset
        assert section.vaddr == result.vaddr

        new_load = [
            ph
            for _, ph in surgery.iter_load_segments()
            if ph.p_vaddr == result.vaddr and ph.p_filesz > 0
        ]
        assert len(new_load) == 1
        assert new_load[0].p_offset == result.file_offset
        assert new_load[0].p_filesz == len(KPACK_REF_CONTENT)
        assert (
            surgery.get_section_content(section) == KPACK_REF_CONTENT
        ), "section content must survive the relocation"

    def test_advances_by_target_page_size(self, large_page_elf: Path):
        """On a 64 KiB-page target the insert offset advances by 64 KiB."""
        natural = _natural_offset(large_page_elf)

        surgery = _prepare(large_page_elf, [natural])
        assert surgery.page_size == PPC64_PAGE_SIZE
        result = map_section_to_load(surgery, KPACK_REF_SECTION)

        assert result.success, result.error
        assert result.file_offset == natural + PPC64_PAGE_SIZE
        assert result.file_offset % PPC64_PAGE_SIZE == result.vaddr % PPC64_PAGE_SIZE
        _assert_clean(surgery)


class TestRelocatedPhdrTableNobitsCollision:
    """A relocated program header table must not reuse a bss-only p_offset."""

    def test_relocated_table_skips_bss_only_offset(self, debug_elf: Path):
        """Pushing .rocm_kpack_ref a page must not push the table onto a trap."""
        natural = _natural_offset(debug_elf)

        # Find where the table lands once .rocm_kpack_ref has left `natural`.
        probe = _prepare(debug_elf, [natural, FAR_OFFSET])
        result = map_section_to_load(probe, KPACK_REF_SECTION)
        assert result.success, result.error
        if not result.phdr_relocated:
            pytest.skip("linker left spare program header slots; table not relocated")
        table_offset = probe.ehdr.e_phoff

        surgery = _prepare(debug_elf, [natural, table_offset])
        page = surgery.page_size
        result = map_section_to_load(surgery, KPACK_REF_SECTION)

        assert result.success, result.error
        assert result.phdr_relocated
        assert result.file_offset == natural + page
        assert surgery.ehdr.e_phoff == table_offset + page
        table_load = _phdr_table_load(surgery)
        assert table_load.p_offset % page == table_load.p_vaddr % page
        _assert_clean(surgery)

    def test_normalize_phdr_vaddr_skips_bss_only_offset(self, fat_executable: Path):
        """The offset normalize_phdr_vaddr() moves the table to avoids a trap."""
        probe = _map_and_normalize(fat_executable, [FAR_OFFSET])
        normalized_offset = probe.ehdr.e_phoff

        surgery = _map_and_normalize(fat_executable, [normalized_offset])
        page = surgery.page_size

        assert surgery.ehdr.e_phoff == normalized_offset + page
        table_load = _phdr_table_load(surgery)
        assert table_load.p_vaddr == table_load.p_offset
        _assert_table_on_own_pages(surgery)
        _assert_clean(surgery)

    def test_normalize_phdr_vaddr_rounds_to_target_page_size(
        self, large_page_fat_executable: Path
    ):
        """On a 64 KiB-page target the moved table starts on a 64 KiB boundary.

        Rounding to 4 KiB would put the table in the same 64 KiB virtual page
        as .rocm_kpack_ref while backing it with a different file page.
        """
        surgery = _map_and_normalize(large_page_fat_executable, [])
        assert surgery.page_size == PPC64_PAGE_SIZE

        table_load = _phdr_table_load(surgery)
        assert table_load.p_vaddr == table_load.p_offset
        assert table_load.p_offset % PPC64_PAGE_SIZE == 0
        _assert_table_on_own_pages(surgery)
        _assert_clean(surgery)

    def test_normalize_phdr_vaddr_skips_bss_only_offset_on_large_pages(
        self, large_page_fat_executable: Path
    ):
        """The 64 KiB table offset also steps past a trap, by 64 KiB."""
        probe = _map_and_normalize(large_page_fat_executable, [FAR_OFFSET])
        normalized_offset = probe.ehdr.e_phoff
        assert normalized_offset % PPC64_PAGE_SIZE == 0

        surgery = _map_and_normalize(large_page_fat_executable, [normalized_offset])

        assert surgery.ehdr.e_phoff == normalized_offset + PPC64_PAGE_SIZE
        table_load = _phdr_table_load(surgery)
        assert table_load.p_vaddr == table_load.p_offset
        _assert_table_on_own_pages(surgery)
        _assert_clean(surgery)


class TestFullTransformNobitsCollision:
    """kpack_offload_binary() end to end, the path that failed in CI."""

    def test_shared_library_with_two_bss_only_offsets(
        self, fat_shared_library: Path, tmp_path: Path
    ):
        """Traps at the insert offset and at the relocated table offset."""
        natural = _kpack_ref_offset(_transform(fat_shared_library, tmp_path, []))

        probe = _transform(fat_shared_library, tmp_path, [natural, FAR_OFFSET])
        page = probe.page_size
        assert _kpack_ref_offset(probe) == natural + page
        table_offset = _phdr_table_load(probe).p_offset

        transformed = _transform(fat_shared_library, tmp_path, [natural, table_offset])

        assert _kpack_ref_offset(transformed) == natural + page
        assert transformed.ehdr.e_phoff == table_offset + page
        _assert_clean(transformed)

    def test_executable_with_bss_only_at_normalized_table_offset(
        self, fat_executable: Path, tmp_path: Path
    ):
        """A trap where normalize_phdr_vaddr() wants to put the table."""
        probe = _transform(fat_executable, tmp_path, [FAR_OFFSET])
        page = probe.page_size
        table_load = _phdr_table_load(probe)
        assert table_load.p_vaddr == table_load.p_offset
        _assert_table_on_own_pages(probe)
        normalized_offset = table_load.p_offset

        transformed = _transform(fat_executable, tmp_path, [normalized_offset])

        assert transformed.ehdr.e_phoff == normalized_offset + page
        table_load = _phdr_table_load(transformed)
        assert table_load.p_vaddr == table_load.p_offset
        _assert_table_on_own_pages(transformed)
        _assert_clean(transformed)
