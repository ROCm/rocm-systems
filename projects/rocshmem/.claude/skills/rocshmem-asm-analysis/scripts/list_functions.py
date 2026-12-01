#!/usr/bin/env python3
###############################################################################
# Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT
###############################################################################
"""List the mangled+demangled function names found in one or more per-arch
.s files produced by extract_asm.sh, without printing any assembly.

A real per-arch .s file for a library source can hold thousands of template
instantiations (see Concepts in SKILL.md) -- this is the low-token way to
find the exact mangled name to hand to compare_asm.py, instead of grepping
the multi-thousand-line .s files directly into context.

Usage:
    python3 list_functions.py asm-runs/rocshmem_gpu [--filter kernel]
    python3 list_functions.py asm-runs/rocshmem_gpu/rocshmem_gpu_gfx950.s --filter barrier
"""
import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from asm_common import demangle_all

FUNC_RE = re.compile(r"^\t\.type\t([^,]+),@function", re.M)


def collect_names(path: Path):
    names = set()
    if path.is_dir():
        files = sorted(path.glob("*.s"))
    else:
        files = [path]
    for f in files:
        names.update(FUNC_RE.findall(f.read_text(errors="replace")))
    return names


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("path", type=Path, help="a .s file, or a directory of them (as produced by extract_asm.sh)")
    ap.add_argument("--filter", default=None, help="only show names whose mangled OR demangled form contains this substring (case-insensitive)")
    ap.add_argument("--limit", type=int, default=200, help="max names to print (default 200; use --filter to narrow instead of raising this)")
    args = ap.parse_args()

    if not args.path.exists():
        print(f"error: {args.path} does not exist", file=sys.stderr)
        sys.exit(1)

    names = sorted(collect_names(args.path))
    demangled = demangle_all(names)

    if args.filter:
        needle = args.filter.lower()
        names = [
            n for n in names
            if needle in n.lower() or needle in demangled.get(n, "").lower()
        ]

    print(f"{len(names)} matching function(s)" + (f" (showing first {args.limit})" if len(names) > args.limit else ""))
    for n in names[: args.limit]:
        d = demangled.get(n, n)
        if d != n:
            print(f"  {d}\n    mangled: {n}")
        else:
            print(f"  {n}")


if __name__ == "__main__":
    main()
