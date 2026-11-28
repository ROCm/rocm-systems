"""Regression tests for NOBITS PT_LOAD offset collisions in map_section_to_load().

Background:
-----------
A bss-only PT_LOAD (``p_filesz == 0``) keeps whatever ``p_offset`` the linker
gave it, even though it occupies no bytes in the file.  When
``map_section_to_load()`` splices ``.rocm_kpack_ref`` in before the first
non-allocatable section (the debug-info / ASAN layout), the new PT_LOAD can be
placed at exactly that same ``p_offset``.  ``ElfVerifier`` rejects the result:

    PT_LOAD segments N and M share file offset 0x... (NOBITS collision)

These tests build a small debug-info ELF with the system C compiler, so they do
not depend on the bundled (Git LFS) test assets.  The bss-only segment is
created by repurposing a non-essential program header (PT_GNU_STACK, ...) of
the freshly compiled binary; the tests only check ELF structure and never run
the binary.
"""

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from rocm_kpack.elf import (
    ElfSurgery,
    ElfVerifier,
    map_section_to_load,
    ProgramHeader,
    PT_LOAD,
    PT_GNU_STACK,
    PT_GNU_RELRO,
    PT_GNU_EH_FRAME,
    PF_R,
    PF_W,
    PAGE_SIZE,
)

KPACK_REF_SECTION = ".rocm_kpack_ref"
KPACK_REF_CONTENT = b"\x5a" * 0xB0

# Program headers that are safe to repurpose as bss-only PT_LOADs in a test
# binary, in preference order.
REPURPOSABLE_PHDR_TYPES = (PT_GNU_STACK, PT_GNU_RELRO, PT_GNU_EH_FRAME)

pytestmark = pytest.mark.skipif(
    not sys.platform.startswith("linux") or shutil.which("cc") is None,
    reason="requires Linux and a C compiler to build a debug-info ELF",
)


@pytest.fixture(scope="module")
def debug_elf(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A small ELF with non-allocatable (.debug_*) sections after the alloc ones."""
    build_dir = tmp_path_factory.mktemp("nobits_elf")
    source = build_dir / "main.c"
    source.write_text("int main(void) { return 0; }\n")
    binary = build_dir / "main"
    subprocess.run(
        ["cc", "-g", "-o", str(binary), str(source)],
        check=True,
        capture_output=True,
    )
    return binary


def _prepare(binary: Path, nobits_offsets: list[int]) -> ElfSurgery:
    """Load ``binary``, add the kpack ref section, and plant bss-only PT_LOADs.

    One existing, non-essential program header is rewritten into a bss-only
    PT_LOAD (``p_filesz == 0``) for each requested ``p_offset``.  The headers
    get distinct, page-aligned-with-offset virtual addresses above every
    existing segment so the alignment invariant
    ``p_offset % page == p_vaddr % page`` holds.
    """
    surgery = ElfSurgery.load(binary)
    surgery.add_section(name=KPACK_REF_SECTION, content=KPACK_REF_CONTENT)

    if not nobits_offsets:
        return surgery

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
    return surgery


def _nobits_collisions(surgery: ElfSurgery) -> list[tuple[int, int]]:
    """Independent re-check: PT_LOAD pairs sharing p_offset where one is filesz 0."""
    loads = list(surgery.iter_load_segments())
    collisions = []
    for i, (idx_a, a) in enumerate(loads):
        for idx_b, b in loads[i + 1 :]:
            if a.p_offset == b.p_offset and (a.p_filesz == 0 or b.p_filesz == 0):
                collisions.append((idx_a, idx_b))
    return collisions


def _natural_offset(binary: Path) -> int:
    """File offset map_section_to_load() picks when nothing is in the way."""
    surgery = _prepare(binary, [])
    result = map_section_to_load(surgery, KPACK_REF_SECTION)
    assert result.success, result.error
    return result.file_offset


class TestMapSectionNobitsCollision:
    """map_section_to_load() must not reuse a bss-only PT_LOAD's p_offset."""

    def test_baseline_has_no_collision(self, debug_elf: Path):
        """Sanity check: the unmodified debug-info binary maps cleanly."""
        surgery = _prepare(debug_elf, [])
        result = map_section_to_load(surgery, KPACK_REF_SECTION)

        assert result.success, result.error
        assert _nobits_collisions(surgery) == []
        assert ElfVerifier.verify_data(surgery.data).errors == []

    def test_skips_offset_used_by_bss_only_load(self, debug_elf: Path):
        """A bss-only PT_LOAD at the natural insert offset pushes it one page."""
        natural = _natural_offset(debug_elf)

        surgery = _prepare(debug_elf, [natural])
        result = map_section_to_load(surgery, KPACK_REF_SECTION)

        assert result.success, result.error
        assert result.file_offset != natural, (
            f"new PT_LOAD reused bss-only p_offset {natural:#x} (NOBITS collision)"
        )
        assert result.file_offset == natural + PAGE_SIZE
        assert result.file_offset % PAGE_SIZE == result.vaddr % PAGE_SIZE
        assert _nobits_collisions(surgery) == []
        assert ElfVerifier.verify_data(surgery.data).errors == []

    def test_skips_consecutive_bss_only_offsets(self, debug_elf: Path):
        """Several bss-only PT_LOADs on consecutive pages are all skipped."""
        natural = _natural_offset(debug_elf)

        surgery = _prepare(debug_elf, [natural, natural + PAGE_SIZE])
        result = map_section_to_load(surgery, KPACK_REF_SECTION)

        assert result.success, result.error
        assert result.file_offset == natural + 2 * PAGE_SIZE
        assert result.file_offset % PAGE_SIZE == result.vaddr % PAGE_SIZE
        assert _nobits_collisions(surgery) == []
        assert ElfVerifier.verify_data(surgery.data).errors == []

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
