#!/usr/bin/env python3
###############################################################################
# Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT
###############################################################################
"""Extract one function's body from each per-arch .s file (as produced by
extract_asm.sh) and report latency-relevant instruction counts side by side,
without ever printing the full multi-thousand-line .s files into context.

Categories tracked (see Concepts in SKILL.md for why each matters):
  wait      - s_waitcnt (unified vmcnt/expcnt/lgkmcnt model: gfx90a/gfx1100/
              gfx942/gfx950) or s_wait_{load,store,bvh,sample,exp,km}cnt
              (split-counter model: gfx1201/gfx1250)
  cache     - sc0/sc1/slc/glc/nt scope-and-coherence modifiers on memory ops
  mem       - flat/global/buffer load, store, atomic instructions
  waterfall - v_readfirstlane_b32, v_cmp_eq_*, s_and_saveexec_b64,
              s_xor_b64, s_cbranch_execnz (divergence-waterfall signature;
              same mnemonics rocshmem-profile-analysis's analyze.py tracks
              dynamically -- this is the static/ahead-of-time counterpart)
  barrier   - s_barrier, s_sleep

Usage:
    python3 compare_asm.py asm-runs/rocshmem_gpu <mangled_or_demangled_name> \\
        [--archs gfx950,gfx1201] [--show gfx1201]

Exact mangled name recommended (get it from list_functions.py); a unique
demangled substring also works if it matches exactly one function per file.
"""
import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from asm_common import demangle_all

FUNC_START_RE = re.compile(r"^\t\.type\t([^,]+),@function\n(?:.*\n)*?^\1:", re.M)
# RDNA archs (gfx1100/gfx1201/gfx1250) omit NumAgprs/TotalNumVgprs (no matrix-core
# AGPRs); CDNA archs (gfx90a/gfx942/gfx950) include them -- parse each field
# independently rather than requiring one fixed block shape (confirmed by
# comparing real "; Function info:" blocks across all six DEFAULT_GPUS archs).
RESOURCE_FIELD_RES = {
    "codeLenBytes": re.compile(r"; codeLenInByte = (\d+)"),
    "TotalSGPRs": re.compile(r"; TotalNumSgprs: (\d+)"),
    "VGPRs": re.compile(r"; NumVgprs: (\d+)"),
    "AGPRs": re.compile(r"; NumAgprs: (\d+)"),
    "TotalVGPRs": re.compile(r"; TotalNumVgprs: (\d+)"),
    "ScratchSize": re.compile(r"; ScratchSize: (\d+)"),
}

CATEGORY_PATTERNS = {
    "wait": re.compile(r"\bs_wait(?:cnt|_\w+cnt)\b"),
    "cache_modifier": re.compile(r"\b(sc0|sc1|slc|glc|nt)\b"),
    "mem_op": re.compile(
        r"\b(flat_load\w*|flat_store\w*|flat_atomic\w*|"
        r"global_load\w*|global_store\w*|global_atomic\w*|"
        r"buffer_load\w*|buffer_store\w*|buffer_atomic\w*|"
        r"scratch_load\w*|scratch_store\w*)\b"
    ),
    "waterfall": re.compile(
        r"\b(v_readfirstlane_b32|v_cmp_eq_\w+|s_and_saveexec_\w+|"
        r"s_xor_\w+|s_cbranch_execnz)\b"
    ),
    "barrier_sleep": re.compile(r"\b(s_barrier|s_sleep)\b"),
}


def demangle(name: str) -> str:
    return demangle_all([name])[name]


def extract_function(text: str, target: str):
    """Return (mangled_name, body_text) for the function whose .type name
    matches `target` exactly, or whose demangled name contains `target`."""
    starts = [(m.start(), m.group(1)) for m in re.finditer(r"^\t\.type\t([^,]+),@function", text, re.M)]
    names = [n for _, n in starts]

    match_name = None
    if target in names:
        match_name = target
    else:
        # One c++filt process for the whole file, not one per function.
        demangled = demangle_all(names)
        candidates = [n for n in names if target.lower() in demangled[n].lower()]
        if len(candidates) == 1:
            match_name = candidates[0]
        elif len(candidates) > 1:
            raise ValueError(
                f"'{target}' matches {len(candidates)} functions, be more specific:\n"
                + "\n".join(f"  {demangled[n]}" for n in candidates[:10])
            )
    if match_name is None:
        return None, None

    idx = names.index(match_name)
    start = starts[idx][0]
    end_marker = f"\n{match_name}:\n" if False else None
    # body runs from the .type line to the matching .Lfunc_endN: for this function
    label_pos = text.index(f"\n{match_name}:", start)
    body_start = start
    end_search = text.find("\n.Lfunc_end", label_pos)
    if end_search == -1:
        body_end = len(text)
    else:
        body_end = text.find("\n", end_search + 1) + 1
    return match_name, text[body_start:body_end]


def classify(body: str):
    counts = {}
    for cat, pat in CATEGORY_PATTERNS.items():
        counts[cat] = len(pat.findall(body))
    return counts


def resource_info(text: str, func_name: str, body: str):
    # The "; Function info:" comment block follows the function body, in the
    # .AMDGPU.csdata section -- not inside `body` itself, so search forward
    # from wherever body ends in the full file.
    idx = text.find(body)
    if idx == -1:
        return None
    block_start = text.find("; Function info:", idx + len(body))
    if block_start == -1:
        return None
    block_end = text.find(".text", block_start)
    tail = text[block_start: block_end if block_end != -1 else block_start + 4000]
    result = {}
    for field, pat in RESOURCE_FIELD_RES.items():
        m = pat.search(tail)
        if m:
            result[field] = int(m.group(1))
    return result or None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("asmdir", type=Path, help="directory of <base>_<arch>.s files from extract_asm.sh")
    ap.add_argument("function", help="mangled name (exact) or a substring of the demangled name (must be unique)")
    ap.add_argument("--archs", default=None, help="comma-separated archs to restrict to (default: all .s files found)")
    ap.add_argument("--show", default=None, help="print the full annotated instruction body for this one arch (still no other arch's assembly)")
    args = ap.parse_args()

    if not args.asmdir.is_dir():
        print(f"error: {args.asmdir} is not a directory", file=sys.stderr)
        sys.exit(1)

    files = sorted(args.asmdir.glob("*.s"))
    if args.archs:
        wanted = set(a.strip() for a in args.archs.split(","))
        files = [f for f in files if any(f.stem.endswith(f"_{a}") for a in wanted)]
    if not files:
        print(f"error: no .s files found in {args.asmdir}", file=sys.stderr)
        sys.exit(1)

    rows = []
    mangled_name = None
    for f in files:
        arch = f.stem.rsplit("_", 1)[-1]
        text = f.read_text(errors="replace")
        try:
            name, body = extract_function(text, args.function)
        except ValueError as e:
            print(f"error: {e}", file=sys.stderr)
            sys.exit(1)
        if body is None:
            rows.append((arch, None, None, None))
            continue
        mangled_name = name
        counts = classify(body)
        res = resource_info(text, name, body)
        rows.append((arch, body, counts, res))

    if mangled_name is None:
        print(f"'{args.function}' not found in any of: {[f.name for f in files]}", file=sys.stderr)
        sys.exit(1)

    print(f"Function: {demangle(mangled_name)}")
    print(f"Mangled:  {mangled_name}\n")

    header = f"{'arch':<10} {'wait':>5} {'cache':>6} {'mem':>5} {'waterfall':>10} {'barrier':>8} {'SGPR':>5} {'VGPR':>5} {'AGPR':>5} {'scratch':>8} {'bytes':>7}"
    print(header)
    print("-" * len(header))
    for arch, body, counts, res in rows:
        if body is None:
            print(f"{arch:<10} (function not found/inlined away for this arch)")
            continue
        r = res or {}
        print(
            f"{arch:<10} {counts['wait']:>5} {counts['cache_modifier']:>6} {counts['mem_op']:>5} "
            f"{counts['waterfall']:>10} {counts['barrier_sleep']:>8} "
            f"{r.get('TotalSGPRs', '?'):>5} {r.get('VGPRs', '?'):>5} {r.get('AGPRs', '?'):>5} "
            f"{r.get('ScratchSize', '?'):>8} {r.get('codeLenBytes', '?'):>7}"
        )

    if args.show:
        for arch, body, counts, res in rows:
            if arch == args.show:
                if body is None:
                    print(f"\n(no body found for {arch})")
                else:
                    print(f"\n--- {arch} body ---")
                    print(body)
                break
        else:
            print(f"\nwarning: --show {args.show} did not match any of the compared archs", file=sys.stderr)


if __name__ == "__main__":
    main()
