#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE.txt for license information
"""Extract the device code objects a HIP test executable embeds.

llvm-cov reads coverage mappings only from the objects it is given. librccl's
device code comes out of the device linker as device-<arch>.elf, but a test
executable keeps its device code inside the host binary: every non-RDC TU
contributes one offload bundle to the .hip_fatbin section, each holding one code
object per GPU target. To attribute the test kernels' device counters, each of
those code objects has to be written out and passed as its own --object.

Only code objects with a coverage mapping (__llvm_covmap) are kept: llvm-cov
fails on objects without one, and test TUs built with -fgpu-rdc are not
instrumented.
"""

import os
import struct
import subprocess

FATBIN_SECTION = ".hip_fatbin"
COVMAP_SECTION = "__llvm_covmap"
# Uncompressed and compressed (--offload-compress) offload bundle magics.
BUNDLE_MAGICS = (b"__CLANG_OFFLOAD_BUNDLE__", b"CCOB")
# Each TU's .hip_fatbin input section is 4096-aligned, so every bundle in the
# linked section starts on a 4096-byte boundary. Scanning only those offsets
# keeps a magic-looking byte run inside a code object from splitting a bundle.
FATBIN_ALIGN = 4096
# Offload kinds clang-offload-bundler reports for HIP device code objects.
DEVICE_TARGET_PREFIXES = ("hip-amdgcn-", "hipv4-amdgcn-")


def read_elf_sections(path):
    """Map section name -> bytes for a 64-bit little-endian ELF file.

    Returns {} for anything that is not such an ELF. SHT_NOBITS sections map to
    b"" since they have no file contents.
    """
    try:
        with open(path, "rb") as f:
            data = f.read()
    except OSError:
        return {}
    if len(data) < 64 or data[:4] != b"\x7fELF" or data[4] != 2 or data[5] != 1:
        return {}
    e_shoff, = struct.unpack_from("<Q", data, 0x28)
    e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHH", data, 0x3A)
    if e_shoff == 0 or e_shnum == 0 or e_shstrndx >= e_shnum:
        return {}
    if e_shoff + e_shnum * e_shentsize > len(data):
        return {}

    headers = []
    for i in range(e_shnum):
        sh_name, sh_type, _flags, _addr, sh_offset, sh_size = struct.unpack_from(
            "<IIQQQQ", data, e_shoff + i * e_shentsize)
        headers.append((sh_name, sh_type, sh_offset, sh_size))

    _, _, str_off, str_size = headers[e_shstrndx]
    strtab = data[str_off:str_off + str_size]
    sections = {}
    for sh_name, sh_type, sh_offset, sh_size in headers:
        end = strtab.find(b"\0", sh_name)
        name = strtab[sh_name:end if end >= 0 else None].decode("ascii", "replace")
        sections[name] = b"" if sh_type == 8 else data[sh_offset:sh_offset + sh_size]
    return sections


def split_bundles(fatbin):
    """Split a linked .hip_fatbin section into its per-TU offload bundles."""
    starts = [off for off in range(0, len(fatbin), FATBIN_ALIGN)
              if fatbin.startswith(BUNDLE_MAGICS, off)]
    ends = starts[1:] + [len(fatbin)]
    return [fatbin[start:end] for start, end in zip(starts, ends)]


def _target_suffix(target):
    """File-name-safe form of a bundle target ID such as
    hipv4-amdgcn-amd-amdhsa--gfx950:xnack-."""
    arch = target.rsplit("--", 1)[-1]
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in arch)


def export_device_code_objects(binary, out_dir, bundler, run=subprocess.run):
    """Write the instrumented device code objects embedded in <binary> to
    <out_dir> and return their paths, in bundle order.

    <bundler> is the clang-offload-bundler matching the compiler that built the
    binary. A binary with no .hip_fatbin yields []. Raises
    subprocess.CalledProcessError if the bundler fails.
    """
    fatbin = read_elf_sections(binary).get(FATBIN_SECTION)
    if not fatbin:
        return []

    os.makedirs(out_dir, exist_ok=True)
    base = os.path.basename(binary)
    exported = []
    for index, bundle in enumerate(split_bundles(fatbin)):
        bundle_path = os.path.join(out_dir, f"{base}.bundle{index}.bin")
        with open(bundle_path, "wb") as f:
            f.write(bundle)
        try:
            listing = run([bundler, "--list", "--type=o", f"--input={bundle_path}"],
                          capture_output=True, text=True, check=True).stdout
            targets = [t.strip() for t in listing.splitlines()
                       if t.strip().startswith(DEVICE_TARGET_PREFIXES)]
            for target in targets:
                elf_path = os.path.join(
                    out_dir, f"{base}.{index}.{_target_suffix(target)}.elf")
                run([bundler, "--unbundle", "--type=o", f"--input={bundle_path}",
                     f"--targets={target}", f"--output={elf_path}"],
                    capture_output=True, text=True, check=True)
                if COVMAP_SECTION in read_elf_sections(elf_path):
                    exported.append(elf_path)
                else:
                    os.remove(elf_path)
        finally:
            os.remove(bundle_path)
    return exported
