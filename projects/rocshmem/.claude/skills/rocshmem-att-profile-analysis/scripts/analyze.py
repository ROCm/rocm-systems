#!/usr/bin/env python3
"""
Summarize a single ATT (rocprofv3 --att) code.json trace: per-source-line
hit/latency/stall/idle totals, and per-instruction-mnemonic totals (with
per-location vs per-hit counts broken out, since a single static instruction
site can be hit many times if it's inside a divergence waterfall or a loop).

code.json's "code" array rows are:
  [ISA, _, LineNumber, Source, Codeobj, Vaddr, Hit, Latency, Stall, Idle]

"Source" is a call-chain string ("fileA:line -> fileB:line -> ...", innermost
frame first) when the instruction came from an inlined function; the last
segment is where the instruction textually lives.

Usage:
  analyze.py <path/to/code.json> [--top N] [--instr PATTERN ...]

  --top N          : how many rows to print per ranking (default 20)
  --instr PATTERN  : substring-match instruction mnemonics to call out
                     explicitly with their total hit/stall/idle (repeatable).
                     Defaults to a curated list of "divergence waterfall" and
                     buffer-intrinsic mnemonics relevant to rocSHMEM's
                     copy_bulk / AsmAccess buffer-descriptor code path.
"""
import argparse
import json
import sys
from collections import defaultdict, Counter


DEFAULT_INSTR_PATTERNS = [
    "v_readfirstlane_b32",
    "s_and_saveexec_b64",
    "s_or_saveexec_b64",
    "s_cbranch_execnz",
    "s_cbranch_execz",
    "s_xor_b64",
    "s_andn2_b64",
    "buffer_load",
    "buffer_store",
    "s_waitcnt",
]


def load_rows(path):
    with open(path) as f:
        data = json.load(f)
    return data["code"]


def totals(rows):
    hit = lat = stall = idle = 0
    for row in rows:
        if len(row) < 10:
            continue
        _, _, _, _, _, _, h, l, s, i = row[:10]
        hit += h or 0
        lat += l or 0
        stall += s or 0
        idle += i or 0
    return hit, lat, stall, idle


def by_source(rows):
    agg = defaultdict(lambda: [0, 0, 0, 0])  # hit, lat, stall, idle
    for row in rows:
        if len(row) < 10:
            continue
        isa, _, lineno, source, codeobj, vaddr, hit, lat, stall, idle = row[:10]
        key = source or "<unknown>"
        v = agg[key]
        v[0] += hit or 0
        v[1] += lat or 0
        v[2] += stall or 0
        v[3] += idle or 0
    return agg


def by_mnemonic(rows):
    locations = Counter()
    hits = Counter()
    stalls = Counter()
    idles = Counter()
    lats = Counter()
    for row in rows:
        if len(row) < 10:
            continue
        isa = row[0] or ""
        mnem = isa.split()[0] if isa.split() else ""
        hit, lat, stall, idle = row[6] or 0, row[7] or 0, row[8] or 0, row[9] or 0
        locations[mnem] += 1
        hits[mnem] += hit
        lats[mnem] += lat
        stalls[mnem] += stall
        idles[mnem] += idle
    return locations, hits, lats, stalls, idles


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("code_json")
    ap.add_argument("--top", type=int, default=20)
    ap.add_argument("--instr", action="append", default=None,
                     help="substring to match instruction mnemonics (repeatable); default: curated waterfall/buffer list")
    args = ap.parse_args()

    rows = load_rows(args.code_json)
    hit, lat, stall, idle = totals(rows)

    print(f"=== {args.code_json} ===")
    print(f"TOTAL  hit={hit}  latency={lat}  stall={stall}  idle={idle}")
    print()

    print(f"--- top {args.top} source locations by stall ---")
    agg = by_source(rows)
    for src, (h, l, s, i) in sorted(agg.items(), key=lambda kv: -kv[1][2])[:args.top]:
        print(f"  stall={s:<8} idle={i:<8} lat={l:<8} hit={h:<6} {src}")
    print()

    print(f"--- top {args.top} source locations by idle ---")
    for src, (h, l, s, i) in sorted(agg.items(), key=lambda kv: -kv[1][3])[:args.top]:
        print(f"  idle={i:<8} stall={s:<8} lat={l:<8} hit={h:<6} {src}")
    print()

    patterns = args.instr if args.instr else DEFAULT_INSTR_PATTERNS
    locations, hits, lats, stalls, idles = by_mnemonic(rows)
    print("--- instruction mnemonics of interest (locations = distinct static sites) ---")
    matched_any = set()
    for pat in patterns:
        for mnem in sorted(locations):
            if pat in mnem and mnem not in matched_any:
                matched_any.add(mnem)
                print(f"  {mnem:<28} locations={locations[mnem]:<6} hits={hits[mnem]:<8} "
                      f"lat={lats[mnem]:<8} stall={stalls[mnem]:<8} idle={idles[mnem]:<8}")
    if not matched_any:
        print("  (no matches)")


if __name__ == "__main__":
    sys.exit(main())
