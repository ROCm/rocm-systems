"""Unit tests for normalize_phdr_vaddr() on ET_EXEC (non-PIE) and ET_DYN (PIE) binaries."""

from rocm_kpack.elf import (
    ElfSurgery,
    ElfVerifier,
    normalize_phdr_vaddr,
)
from rocm_kpack.elf.types import (
    ELF64_EHDR_SIZE,
    ELF64_PHDR_SIZE,
    ELF64_SHDR_SIZE,
    EM_X86_64,
    ET_DYN,
    ET_EXEC,
    PAGE_SIZE,
    PF_R,
    PF_X,
    PT_INTERP,
    PT_LOAD,
    PT_PHDR,
    ElfHeader,
    ProgramHeader,
    SectionHeader,
    SHT_NULL,
    SHT_STRTAB,
)


def _build_relocated_phdr_elf(
    *,
    e_type: int,
    load_addr: int,
    first_load_memsz: int,
    phdr_offset: int,
    initial_phdr_vaddr: int,
    first_load_offset: int = 0,
    first_load_filesz: int = 0x1000,
) -> ElfSurgery:
    """Build a minimal ELF64 executable whose PHDR table has already been relocated."""
    phdr_count = 4  # PT_PHDR, PT_INTERP, main PT_LOAD, relocated PHDR PT_LOAD
    phdr_size = phdr_count * ELF64_PHDR_SIZE

    interp_offset = 0x200
    interp_bytes = b"/lib64/ld-linux-x86-64.so.2\x00"
    shstrtab_bytes = b"\x00.shstrtab\x00"
    shstrtab_offset = 0x300

    shoff = phdr_offset + PAGE_SIZE
    total_size = shoff + 2 * ELF64_SHDR_SIZE
    buf = bytearray(total_size)

    buf[interp_offset : interp_offset + len(interp_bytes)] = interp_bytes
    buf[shstrtab_offset : shstrtab_offset + len(shstrtab_bytes)] = shstrtab_bytes

    e_ident = b"\x7fELF\x02\x01\x01" + b"\x00" * 9
    ehdr = ElfHeader(
        e_ident=e_ident,
        e_type=e_type,
        e_machine=EM_X86_64,
        e_version=1,
        e_entry=load_addr + 0x100,
        e_phoff=phdr_offset,
        e_shoff=shoff,
        e_flags=0,
        e_ehsize=ELF64_EHDR_SIZE,
        e_phentsize=ELF64_PHDR_SIZE,
        e_phnum=phdr_count,
        e_shentsize=ELF64_SHDR_SIZE,
        e_shnum=2,
        e_shstrndx=1,
    )
    ehdr.write_to(buf, 0)

    phdrs = [
        ProgramHeader(
            p_type=PT_PHDR,
            p_flags=PF_R,
            p_offset=phdr_offset,
            p_vaddr=initial_phdr_vaddr,
            p_paddr=initial_phdr_vaddr,
            p_filesz=phdr_size,
            p_memsz=phdr_size,
            p_align=8,
        ),
        ProgramHeader(
            p_type=PT_INTERP,
            p_flags=PF_R,
            p_offset=interp_offset,
            p_vaddr=load_addr + interp_offset,
            p_paddr=load_addr + interp_offset,
            p_filesz=len(interp_bytes),
            p_memsz=len(interp_bytes),
            p_align=1,
        ),
        ProgramHeader(
            p_type=PT_LOAD,
            p_flags=PF_R | PF_X,
            p_offset=first_load_offset,
            p_vaddr=load_addr + first_load_offset,
            p_paddr=load_addr + first_load_offset,
            p_filesz=first_load_filesz,
            p_memsz=first_load_memsz,
            p_align=PAGE_SIZE,
        ),
        ProgramHeader(
            p_type=PT_LOAD,
            p_flags=PF_R,
            p_offset=phdr_offset,
            p_vaddr=initial_phdr_vaddr,
            p_paddr=initial_phdr_vaddr,
            p_filesz=phdr_size,
            p_memsz=phdr_size,
            p_align=PAGE_SIZE,
        ),
    ]
    for i, ph in enumerate(phdrs):
        pos = phdr_offset + i * ELF64_PHDR_SIZE
        buf[pos : pos + ELF64_PHDR_SIZE] = ph.to_bytes()

    shdrs = [
        SectionHeader(
            sh_name=0,
            sh_type=SHT_NULL,
            sh_flags=0,
            sh_addr=0,
            sh_offset=0,
            sh_size=0,
            sh_link=0,
            sh_info=0,
            sh_addralign=0,
            sh_entsize=0,
        ),
        SectionHeader(
            sh_name=1,
            sh_type=SHT_STRTAB,
            sh_flags=0,
            sh_addr=0,
            sh_offset=shstrtab_offset,
            sh_size=len(shstrtab_bytes),
            sh_link=0,
            sh_info=0,
            sh_addralign=1,
            sh_entsize=0,
        ),
    ]
    for i, sh in enumerate(shdrs):
        pos = shoff + i * ELF64_SHDR_SIZE
        buf[pos : pos + ELF64_SHDR_SIZE] = sh.to_bytes()

    return ElfSurgery(buf)


def _find_phdr_cover_and_pt_phdr(surgery: ElfSurgery):
    e_phoff = surgery.ehdr.e_phoff
    cover = None
    pt_phdr = None
    for _, ph in surgery.iter_program_headers():
        if ph.p_type == PT_PHDR:
            pt_phdr = ph
        if ph.p_type == PT_LOAD and ph.p_offset <= e_phoff < ph.p_offset + ph.p_filesz:
            cover = ph
    return cover, pt_phdr


def test_normalize_phdr_vaddr_et_exec_in_place_and_idempotent():
    """ET_EXEC pins relocated PHDR PT_LOAD and PT_PHDR to load_addr + e_phoff without file growth."""
    load_addr = 0x200000
    phdr_offset = 0x10000
    # Initial relocated vaddr is arbitrary (only page-congruent), simulating pre-normalization.
    surgery = _build_relocated_phdr_elf(
        e_type=ET_EXEC,
        load_addr=load_addr,
        first_load_memsz=0x5000,
        phdr_offset=phdr_offset,
        initial_phdr_vaddr=0x206000,
    )
    orig_len = len(surgery.data)

    assert normalize_phdr_vaddr(surgery) is True
    assert len(surgery.data) == orig_len  # pure metadata edit, no file growth
    assert surgery.ehdr.e_phoff == phdr_offset

    cover, pt_phdr = _find_phdr_cover_and_pt_phdr(surgery)
    expected_vaddr = load_addr + phdr_offset
    assert cover is not None
    assert cover.p_offset == phdr_offset
    assert cover.p_vaddr == expected_vaddr
    assert cover.p_paddr == expected_vaddr
    assert cover.p_vaddr % PAGE_SIZE == cover.p_offset % PAGE_SIZE
    assert pt_phdr is not None
    assert pt_phdr.p_offset == phdr_offset
    assert pt_phdr.p_vaddr == expected_vaddr
    assert pt_phdr.p_paddr == expected_vaddr

    verify_result = ElfVerifier.verify_data(surgery.data)
    assert verify_result.passed, verify_result.errors

    # Idempotency: second call must recognize load_addr + e_phoff and do nothing.
    snapshot = bytes(surgery.data)
    assert normalize_phdr_vaddr(surgery) is False
    assert bytes(surgery.data) == snapshot


def test_normalize_phdr_vaddr_et_exec_moves_table_when_vaddr_would_overlap():
    """ET_EXEC relocates table to EOF when load_addr + e_phoff falls below segment ceiling."""
    load_addr = 0x400000
    # First PT_LOAD spans [0x400000, 0x420000); phdr_offset=0x4000 -> load_addr+e_phoff=0x404000 < 0x420000.
    surgery = _build_relocated_phdr_elf(
        e_type=ET_EXEC,
        load_addr=load_addr,
        first_load_memsz=0x20000,
        phdr_offset=0x4000,
        initial_phdr_vaddr=0x420000,
    )

    assert normalize_phdr_vaddr(surgery) is True
    new_phoff = surgery.ehdr.e_phoff
    expected_vaddr = load_addr + new_phoff
    assert expected_vaddr >= 0x420000

    cover, pt_phdr = _find_phdr_cover_and_pt_phdr(surgery)
    assert cover is not None
    assert cover.p_offset == new_phoff
    assert cover.p_vaddr == expected_vaddr
    assert cover.p_vaddr % PAGE_SIZE == cover.p_offset % PAGE_SIZE
    assert pt_phdr is not None
    assert pt_phdr.p_offset == new_phoff
    assert pt_phdr.p_vaddr == expected_vaddr

    verify_result = ElfVerifier.verify_data(surgery.data)
    assert verify_result.passed, verify_result.errors

    # Idempotent on second call.
    assert normalize_phdr_vaddr(surgery) is False


def test_normalize_phdr_vaddr_et_exec_unaligned_load_addr_falls_back_cleanly():
    """Non-page-aligned ET_EXEC load_addr skips normalization instead of breaking page congruence."""
    # first_load.p_vaddr - first_load.p_offset = 0x200100 (not page-aligned)
    surgery = _build_relocated_phdr_elf(
        e_type=ET_EXEC,
        load_addr=0x200100,
        first_load_memsz=0x5000,
        phdr_offset=0x10000,
        initial_phdr_vaddr=0x206000,
    )
    snapshot = bytes(surgery.data)

    assert normalize_phdr_vaddr(surgery) is False
    assert bytes(surgery.data) == snapshot


def test_normalize_phdr_vaddr_et_dyn_unchanged():
    """PIE (ET_DYN) continues pinning p_vaddr == p_offset == e_phoff."""
    phdr_offset = 0x10000
    surgery = _build_relocated_phdr_elf(
        e_type=ET_DYN,
        load_addr=0,
        first_load_memsz=0x5000,
        phdr_offset=phdr_offset,
        initial_phdr_vaddr=0x6000,
    )

    assert normalize_phdr_vaddr(surgery) is True
    cover, pt_phdr = _find_phdr_cover_and_pt_phdr(surgery)
    assert cover is not None
    assert cover.p_offset == phdr_offset
    assert cover.p_vaddr == phdr_offset
    assert pt_phdr is not None
    assert pt_phdr.p_offset == phdr_offset
    assert pt_phdr.p_vaddr == phdr_offset

    verify_result = ElfVerifier.verify_data(surgery.data)
    assert verify_result.passed, verify_result.errors
    assert normalize_phdr_vaddr(surgery) is False
