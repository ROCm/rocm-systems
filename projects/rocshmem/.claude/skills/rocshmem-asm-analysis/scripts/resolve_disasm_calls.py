#!/usr/bin/env python3
###############################################################################
# Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT
###############################################################################
"""Confirm whether a real out-of-line call survives in linked AMDGPU device
disassembly, or whether a callee was fully inlined away.

Resource-usage counters (VGPR/SGPR/scratch) are compiler *remarks* -- they can
drift from build-to-build noise (AMDGPU LTO codegen is not deterministic) or
be misread. The only way to be sure a specific call was actually inlined (or
still exists as a real branch) is to read the linked binary's own
disassembly. This script does that: it finds each function whose demangled
name matches --function, walks its instructions, and resolves every
s_getpc_b64 / s_add_u32 / s_addc_u32 / s_swappc_b64 call sequence to a target
address and (if resolvable) a symbol name from the object's symbol table.

AMDGPU indirect/PC-relative calls only exist in this triad+swappc idiom (no
direct PC-relative call opcode on this ISA), so scanning for s_swappc_b64 and
back-resolving the register pair that feeds it is a complete enumeration of
real out-of-line calls made by a function -- llvm-objdump does not annotate
these targets itself since the addend is split across two plain arithmetic
instructions, not a relocation entry, in a final linked (non-relocatable)
code object.

Usage:
  resolve_disasm_calls.py --disasm full.s --symtab symtab.txt \
      --function <regex> [--callee <regex>]

Inputs (produced by extract_device_disasm.sh):
  --disasm   llvm-objdump -d output of the linked device code object
  --symtab   llvm-objdump -t output of the same object

--function selects which disassembled function bodies to inspect (regex
against the demangled label, case-insensitive substring search unless the
pattern itself uses regex syntax). --callee, if given, additionally flags
whether any resolved call target's demangled name matches it -- i.e. whether
that callee is still invoked out-of-line (not inlined) from --function.

For a whole-library sweep across every function instead of one named
--function (e.g. "which of these 2000 template instantiations are inlined
away vs. still real calls"), see inline_census.py -- it reuses the same
call-resolution logic from asm_common.py.
"""
import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from asm_common import LABEL_RE, demangle_all, parse_symtab, resolve_addr, iter_functions, find_calls


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--disasm", required=True, help="llvm-objdump -d output file")
    ap.add_argument("--symtab", required=True, help="llvm-objdump -t output file")
    ap.add_argument("--function", required=True, help="regex/substring matched against demangled caller name")
    ap.add_argument("--callee", default=None, help="regex/substring; flag resolved calls matching this")
    args = ap.parse_args()

    symtab = parse_symtab(args.symtab)
    func_re = re.compile(args.function, re.IGNORECASE)
    callee_re = re.compile(args.callee, re.IGNORECASE) if args.callee else None

    # Demangle every label and symbol in ONE c++filt call up front; a linked
    # library has thousands of them and per-name subprocesses are very slow.
    labels = []
    with open(args.disasm) as f:
        for line in f:
            m = LABEL_RE.match(line.rstrip("\n"))
            if m:
                labels.append(m.group(2))
    demangled_map = demangle_all(sorted(set(labels) | {name for _, _, name in symtab}))

    def demangle(name):
        return demangled_map.get(name, name)

    matched_any = False
    for raw_label, body in iter_functions(args.disasm):
        demangled = demangle(raw_label)
        if not func_re.search(demangled):
            continue
        matched_any = True
        calls = find_calls(body)
        print(f"=== {demangled}  ({len(body)} instructions, {len(calls)} real out-of-line call(s)) ===")
        if not calls:
            print("  (no s_swappc_b64 calls found -- fully leaf/inlined)")
        for addr, target in calls:
            if target is None:
                print(f"  call @ 0x{addr:x} -> <unresolved target>")
                continue
            sym = resolve_addr(symtab, target)
            sym_demangled = demangle(sym) if sym else None
            flag = ""
            if callee_re and sym_demangled and callee_re.search(sym_demangled):
                flag = "  <-- matches --callee"
            print(f"  call @ 0x{addr:x} -> 0x{target:x} {sym_demangled or '<unknown>'}{flag}")
        print()

    if not matched_any:
        print(f"No functions matched --function {args.function!r}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
