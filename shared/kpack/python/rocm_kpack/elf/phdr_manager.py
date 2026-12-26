"""
Program Header Table Management.

This module handles the complexity of managing the ELF program header table,
including resizing and relocating it when space runs out.

The ELF program header table is at a fixed location in the file (e_phoff).
When we need to add more program headers than fit in the available space,
we must relocate the table to the end of the file and create a new PT_LOAD
segment to map it into memory.

Key invariants:
- (p_offset % PAGE_SIZE) == (p_vaddr % PAGE_SIZE) for all PT_LOAD segments
- PT_PHDR (if present) must point to the program header table location
- The program header table must be covered by a PT_LOAD segment

See normalize_phdr_vaddr() for the additional p_vaddr == p_offset constraint
that old kernels (e.g. EL8 4.18) require on the relocated PHDR segment.
"""

from dataclasses import dataclass
from typing import Iterable, Iterator

from .types import (
    ProgramHeader,
    ELF64_PHDR_SIZE,
    ET_EXEC,
    PAGE_SIZE,
    PT_LOAD,
    PT_PHDR,
    PT_INTERP,
    PF_R,
    round_up_to_page,
    page_align_offset,
)
from .surgery import ElfSurgery


def bss_only_load_offsets(phdrs: Iterable[ProgramHeader]) -> set[int]:
    """Return the file offsets held by bss-only PT_LOAD segments.

    A PT_LOAD with p_filesz == 0 occupies no bytes in the file but still has a
    p_offset. ElfVerifier rejects any other PT_LOAD that starts at that same
    offset (NOBITS collision), so every place that picks a fresh file offset
    for a new PT_LOAD must step past these.
    """
    return {ph.p_offset for ph in phdrs if ph.p_type == PT_LOAD and ph.p_filesz == 0}


@dataclass
class PhdrResizeResult:
    """Result of resizing the program header table."""

    # Whether the table was relocated
    relocated: bool

    # New e_phoff value
    new_phoff: int

    # New program headers (including any added PT_LOAD for PHDR)
    program_headers: list[ProgramHeader]

    # Number of spare slots available
    spare_slots: int


class ProgramHeaderManager:
    """Manages the program header table for an ELF binary.

    This class handles:
    - Adding new program headers
    - Resizing the table when space runs out
    - Relocating the table to end of file when needed
    - Maintaining PT_PHDR consistency

    Usage:
        surgery = ElfSurgery.load(path)
        manager = ProgramHeaderManager(surgery)

        # Add a new PT_LOAD segment
        new_phdr = ProgramHeader(PT_LOAD, 4, ...)
        manager.add_program_header(new_phdr)

        # Apply changes
        result = manager.apply()
    """

    def __init__(
        self,
        surgery: ElfSurgery,
        spare_slots: int = 16,
    ):
        """Initialize with an ElfSurgery instance.

        Args:
            surgery: Parsed ELF binary
            spare_slots: Number of extra slots to allocate when relocating
        """
        self._surgery = surgery
        self._spare_slots = spare_slots

        # Copy current program headers
        self._phdrs: list[ProgramHeader] = []
        for _, phdr in surgery.iter_program_headers():
            self._phdrs.append(phdr)

        # Track if we've made changes
        self._modified = False

    @property
    def program_headers(self) -> list[ProgramHeader]:
        """Current program headers."""
        return self._phdrs

    def add_program_header(self, phdr: ProgramHeader) -> int:
        """Add a new program header.

        Args:
            phdr: Program header to add

        Returns:
            Index of the new program header
        """
        self._phdrs.append(phdr)
        self._modified = True
        return len(self._phdrs) - 1

    def update_program_header(self, index: int, phdr: ProgramHeader) -> None:
        """Update an existing program header.

        Args:
            index: Index of program header to update
            phdr: New program header value
        """
        if index < 0 or index >= len(self._phdrs):
            raise ValueError(f"Invalid program header index: {index}")
        self._phdrs[index] = phdr
        self._modified = True

    def get_max_vaddr(self) -> int:
        """Get maximum virtual address across all PT_LOAD segments."""
        max_vaddr = 0
        for phdr in self._phdrs:
            if phdr.p_type == PT_LOAD:
                max_vaddr = max(max_vaddr, phdr.end_memsz_vaddr)
        return max_vaddr

    def allocate_vaddr(self) -> int:
        """Get next available virtual address after all existing segments.

        Returns:
            Virtual address at page boundary after existing segments
        """
        return round_up_to_page(self.get_max_vaddr(), self._surgery.page_size)

    def _get_available_space(self) -> int:
        """Get available space for program headers at current location."""
        ehdr = self._surgery.ehdr
        min_offset = self._surgery.get_min_content_offset()
        return min_offset - ehdr.e_phoff

    def _get_current_capacity(self) -> int:
        """Get current capacity in number of program headers."""
        return self._get_available_space() // ELF64_PHDR_SIZE

    def _needs_relocation(self) -> bool:
        """Check if the program header table needs to be relocated."""
        required_size = len(self._phdrs) * ELF64_PHDR_SIZE
        available = self._get_available_space()
        return required_size > available

    def apply(self) -> PhdrResizeResult:
        """Apply changes to the program header table.

        This may:
        - Write in place if sufficient space exists
        - Relocate to end of file if needed

        Returns:
            PhdrResizeResult with details of what was done
        """
        required_size = len(self._phdrs) * ELF64_PHDR_SIZE
        available_space = self._get_available_space()

        if required_size <= available_space:
            # Fits in place
            return self._write_in_place()
        else:
            # Need to relocate
            return self._relocate_to_end()

    def _write_in_place(self) -> PhdrResizeResult:
        """Write program headers in place at current location."""
        ehdr = self._surgery.ehdr
        new_count = len(self._phdrs)

        # Update e_phnum BEFORE the write loop so that
        # surgery.update_program_header() accepts new indices.
        # Also extend surgery's internal phdr list to match — otherwise
        # the list assignment in update_program_header() would IndexError.
        self._surgery._ehdr.e_phnum = new_count
        while len(self._surgery._phdrs) < new_count:
            self._surgery._phdrs.append(self._phdrs[len(self._surgery._phdrs)])

        for i, phdr in enumerate(self._phdrs):
            self._surgery.update_program_header(i, phdr)

        # Flush the updated e_phnum to the binary buffer
        self._surgery.update_elf_header()

        spare = self._get_current_capacity() - len(self._phdrs)
        return PhdrResizeResult(
            relocated=False,
            new_phoff=ehdr.e_phoff,
            program_headers=list(self._phdrs),
            spare_slots=spare,
        )

    def _relocate_to_end(self) -> PhdrResizeResult:
        """Relocate program header table to end of file."""
        # Calculate new virtual address for PHDR table
        phdr_vaddr = self.allocate_vaddr()

        # Calculate file offset with proper alignment
        page_size = self._surgery.page_size
        current_end = len(self._surgery.data)
        new_phoff = page_align_offset(current_end, phdr_vaddr, page_size)

        # The table gets its own PT_LOAD at new_phoff, which must not start at
        # the p_offset of a bss-only PT_LOAD (NOBITS collision). self._phdrs is
        # the table about to be written, so it is the one to check against.
        nobits_offsets = bss_only_load_offsets(self._phdrs)
        while new_phoff in nobits_offsets:
            new_phoff += page_size

        # Add padding to reach aligned offset
        padding = new_phoff - current_end
        if padding > 0:
            self._surgery.append_bytes(b"\x00" * padding, "padding for PHDR relocation")
            new_phoff = len(self._surgery.data)

        # Calculate capacity with spare slots
        # We need +1 for the PT_LOAD that will cover the PHDR
        entries_needed = len(self._phdrs) + 1
        capacity = (
            (entries_needed + self._spare_slots - 1) // self._spare_slots
        ) * self._spare_slots
        allocated_size = capacity * ELF64_PHDR_SIZE

        # Update PT_PHDR if present
        pt_phdr_index = None
        for i, phdr in enumerate(self._phdrs):
            if phdr.p_type == PT_PHDR:
                pt_phdr_index = i
                self._phdrs[i] = ProgramHeader(
                    p_type=PT_PHDR,
                    p_flags=phdr.p_flags,
                    p_offset=new_phoff,
                    p_vaddr=phdr_vaddr,
                    p_paddr=phdr_vaddr,
                    p_filesz=allocated_size,
                    p_memsz=allocated_size,
                    p_align=phdr.p_align,
                )
                break

        # Create PT_LOAD segment to cover relocated PHDR
        phdr_load = ProgramHeader(
            p_type=PT_LOAD,
            p_flags=PF_R,
            p_offset=new_phoff,
            p_vaddr=phdr_vaddr,
            p_paddr=phdr_vaddr,
            p_filesz=allocated_size,
            p_memsz=allocated_size,
            p_align=self._surgery.page_size,
        )
        self._phdrs.append(phdr_load)

        # Write all program headers to new location
        for phdr in self._phdrs:
            self._surgery.append_bytes(phdr.to_bytes(), "program header")

        # Write zero padding for spare slots
        unused = capacity - len(self._phdrs)
        if unused > 0:
            self._surgery.append_bytes(
                b"\x00" * (unused * ELF64_PHDR_SIZE), "PHDR spare slots"
            )

        # Update ELF header
        self._surgery._ehdr.e_phoff = new_phoff
        self._surgery._ehdr.e_phnum = len(self._phdrs)
        self._surgery.update_elf_header()

        # Re-parse program headers from new location
        self._surgery._phdrs = self._surgery._parse_program_headers()

        return PhdrResizeResult(
            relocated=True,
            new_phoff=new_phoff,
            program_headers=list(self._phdrs),
            spare_slots=unused,
        )


def create_load_segment(
    vaddr: int,
    file_offset: int,
    size: int,
    flags: int = PF_R,
    page_size: int = PAGE_SIZE,
) -> ProgramHeader:
    """Create a PT_LOAD segment.

    Args:
        vaddr: Virtual address
        file_offset: File offset (must be page-aligned with vaddr)
        size: Size of segment
        flags: Segment flags (default: read-only)

    Returns:
        New ProgramHeader
    """
    # Verify alignment constraint
    if (file_offset % page_size) != (vaddr % page_size):
        raise ValueError(
            f"File offset 0x{file_offset:x} not page-aligned with vaddr 0x{vaddr:x}"
        )

    return ProgramHeader(
        p_type=PT_LOAD,
        p_flags=flags,
        p_offset=file_offset,
        p_vaddr=vaddr,
        p_paddr=vaddr,
        p_filesz=size,
        p_memsz=size,
        p_align=page_size,
    )


def normalize_phdr_vaddr(surgery: ElfSurgery) -> bool:
    """Pin the relocated PHDR PT_LOAD/PT_PHDR to the kernel's AT_PHDR address.

    When the program header table has been relocated to a trailing PT_LOAD, its
    p_vaddr is only page-congruent with its file offset. Old kernels (e.g. EL8
    4.18, before Linux commit 0da1d500) compute AT_PHDR = load_addr + e_phoff
    without translating e_phoff through the covering segment, so direct exec
    maps an unmapped address and SIGSEGVs in ld.so before main:
    - For PIE (ET_DYN), load_addr == load_bias (0 relative to segment vaddrs),
      so the target vaddr is p_offset (e_phoff).
    - For non-PIE (ET_EXEC), load_addr = first_pt_load.p_vaddr - first_pt_load.p_offset
      (excluding the relocated PHDR cover), so the target vaddr is
      load_addr + e_phoff.

    Run as the final step, after all size-changing transforms. When the target
    vaddr already sits above every other segment's address range (the common
    case for real binaries) this is a pure metadata edit; otherwise the table
    is moved to a fresh end-of-file offset so load_addr + offset >= ceiling,
    which grows the file (only happens for fully zero-paged binaries whose file
    shrank below it).

    Only applied to executables (those with a PT_INTERP). Shared libraries are
    always mapped by ld.so, which handles a relocated PHDR correctly, so they are
    left untouched to avoid needless file growth.

    Returns True if the binary was modified.
    """
    ehdr = surgery.ehdr
    e_phoff = ehdr.e_phoff

    if not any(ph.p_type == PT_INTERP for _, ph in surgery.iter_program_headers()):
        return False

    cover_idx = None
    cover = None
    pt_phdr_idx = None
    for idx, ph in surgery.iter_program_headers():
        if ph.p_type == PT_PHDR:
            pt_phdr_idx = idx
        if ph.p_type == PT_LOAD and ph.p_offset <= e_phoff < ph.p_offset + ph.p_filesz:
            cover_idx, cover = idx, ph

    # Only act on a *relocated* PHDR table: a dedicated PT_LOAD that begins
    # exactly at e_phoff. This excludes the non-relocated case where the PHDR
    # still lives in the first PT_LOAD (e.g. ET_EXEC, where that segment has
    # p_vaddr != p_offset and must not be rewritten).
    if cover is None or cover.p_offset != e_phoff:
        return False

    ceiling = 0  # max p_vaddr+p_memsz over OTHER PT_LOAD segments
    first_load = None
    for idx, ph in surgery.iter_program_headers():
        if ph.p_type == PT_LOAD and idx != cover_idx:
            if first_load is None:
                first_load = ph
            ceiling = max(ceiling, ph.p_vaddr + ph.p_memsz)

    # Round with the target page size, not the 4 KiB default: on a 64 KiB
    # target a 4 KiB-rounded table could share a virtual page with another
    # segment while being backed by a different file page.
    page_size = surgery.page_size

    if ehdr.e_type == ET_EXEC:
        if first_load is None:
            return False
        load_addr = first_load.p_vaddr - first_load.p_offset
        # Page congruence requires (load_addr + offset) % page_size == offset % page_size.
        if load_addr < 0 or (load_addr % page_size) != 0:
            return False
    else:
        load_addr = 0

    target_vaddr = load_addr + e_phoff
    pt_phdr = surgery._phdrs[pt_phdr_idx] if pt_phdr_idx is not None else None

    # Idempotency check against the computed target vaddr (for ET_EXEC, a
    # normalized table has p_vaddr == load_addr + e_phoff != p_offset).
    if cover.p_vaddr == target_vaddr and (
        pt_phdr is None
        or (pt_phdr.p_offset == e_phoff and pt_phdr.p_vaddr == target_vaddr)
    ):
        return False

    page_ceiling = round_up_to_page(ceiling, page_size)

    def _pin(idx: int, source: ProgramHeader, vaddr: int, offset: int) -> None:
        surgery.update_program_header(
            idx,
            ProgramHeader(
                p_type=source.p_type,
                p_flags=source.p_flags,
                p_offset=offset,
                p_vaddr=vaddr,
                p_paddr=vaddr,
                p_filesz=source.p_filesz,
                p_memsz=source.p_memsz,
                p_align=source.p_align,
            ),
        )

    if target_vaddr >= page_ceiling:
        # Target vaddr already clears every other segment's address range: just
        # pin vaddr at the existing offset. No file growth.
        _pin(cover_idx, cover, target_vaddr, cover.p_offset)
        if pt_phdr is not None:
            _pin(pt_phdr_idx, pt_phdr, load_addr + pt_phdr.p_offset, pt_phdr.p_offset)
        return True

    # Target vaddr at current offset is below the address ceiling; pinning
    # vaddr there would overlap another segment. Copy the table to a fresh
    # end-of-file offset so load_addr + new_off >= page_ceiling without overlap.
    # Copy the covering segment's full p_filesz (table entries plus any spare
    # slots), not just e_phnum*e_phentsize, so the file actually contains every
    # byte the relocated PT_LOAD claims (otherwise it could map past EOF).
    table = bytes(surgery.data[e_phoff : e_phoff + cover.p_filesz])
    min_off = max(len(surgery.data), max(0, page_ceiling - load_addr))
    new_off = round_up_to_page(min_off, page_size)
    # The moved table must not start at the p_offset of a bss-only PT_LOAD
    # (NOBITS collision). Stepping up keeps it above the address ceiling.
    nobits_offsets = bss_only_load_offsets(ph for _, ph in surgery.iter_load_segments())
    while new_off in nobits_offsets:
        new_off += page_size
    new_vaddr = load_addr + new_off
    pad = new_off - len(surgery.data)
    if pad > 0:
        surgery.append_bytes(b"\x00" * pad, "padding for PHDR vaddr normalization")
    surgery.append_bytes(table, "relocated PHDR table (AT_PHDR normalized)")

    surgery._ehdr.e_phoff = new_off
    surgery.update_elf_header()

    _pin(cover_idx, cover, new_vaddr, new_off)
    if pt_phdr is not None:
        _pin(pt_phdr_idx, pt_phdr, new_vaddr, new_off)
    surgery._phdrs = surgery._parse_program_headers()
    return True
