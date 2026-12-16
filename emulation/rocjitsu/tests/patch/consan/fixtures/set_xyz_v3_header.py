# Copyright (c) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Finish the synthetic V3 XYZ fixture whose assembly emits V3 metadata."""

from pathlib import Path
import struct
import sys


def main():
    source, output = map(Path, sys.argv[1:])
    image = bytearray(source.read_bytes())
    if len(image) < 64 or image[:9] != b'\x7fELF\x02\x01\x01\x40\x02':
        sys.exit('expected a little-endian AMDHSA V4 ELF64 fixture')
    (flags,) = struct.unpack_from('<I', image, 48)
    machine = flags & 0xFF
    # The gfx942 simulator agent uses SRAM ECC on and XNACK off. V3 encodes
    # those settings in bits 9 and 8, with no target-feature "any" value.
    v3_flags = {0x4C: 0x24C, 0x41: 0x41}
    if machine not in v3_flags:
        sys.exit(f'no V3 XYZ fixture flags for AMDGPU machine {machine:#x}')
    image[8] = 1  # AMDHSA ELF ABI byte for code-object V3.
    struct.pack_into('<I', image, 48, v3_flags[machine])
    output.write_bytes(image)


if __name__ == '__main__':
    main()
