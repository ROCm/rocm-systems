#!/usr/bin/env python3
"""
Compare two ATT code.json traces (e.g. before/after a source change) and
report the delta in totals, per-source-line stall/idle, and per-instruction
mnemonic counts. Meant to answer "did my change actually remove the
divergence waterfall / reduce stalls" without eyeballing two raw JSON dumps.

Usage:
  diff.py <old/code.json> <new/code.json> [--top N] [--instr PATTERN ...]
"""
import argparse
import json
import sys
from collections import defaultdict, Counter

# Keep in sync with analyze.py's DEFAULT_INSTR_PATTERNS.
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


def by_mnemonic(rows):
    locations, hits, stalls, idles = Counter(), Counter(), Counter(), Counter()
    for row in rows:
        if len(row) < 10:
            continue
        isa = row[0] or ""
        mnem = isa.split()[0] if isa.split() else ""
        hit, _, stall, idle = row[6] or 0, row[7] or 0, row[8] or 0, row[9] or 0
        locations[mnem] += 1
        hits[mnem] += hit
        stalls[mnem] += stall
        idles[mnem] += idle
    return locations, hits, stalls, idles


def by_source_stall(rows):
    agg = defaultdict(int)
    for row in rows:
        if len(row) < 10:
            continue
        source, stall = row[3] or "<unknown>", row[8] or 0
        agg[source] += stall
    return agg


def fmt_delta(old, new):
    d = new - old
    sign = "+" if d > 0 else ""
    pct = f" ({sign}{100*d/old:.0f}%)" if old else ""
    return f"{old} -> {new}  ({sign}{d}){pct}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("old_json")
    ap.add_argument("new_json")
    ap.add_argument("--top", type=int, default=15)
    ap.add_argument("--instr", action="append", default=None)
    args = ap.parse_args()

    old_rows = load_rows(args.old_json)
    new_rows = load_rows(args.new_json)

    oh, ol, os_, oi = totals(old_rows)
    nh, nl, ns, ni = totals(new_rows)

    print(f"=== {args.old_json}  vs  {args.new_json} ===")
    print(f"hit:      {fmt_delta(oh, nh)}")
    print(f"latency:  {fmt_delta(ol, nl)}")
    print(f"stall:    {fmt_delta(os_, ns)}")
    print(f"idle:     {fmt_delta(oi, ni)}")
    print()

    patterns = args.instr if args.instr else DEFAULT_INSTR_PATTERNS
    o_loc, o_hit, o_stall, o_idle = by_mnemonic(old_rows)
    n_loc, n_hit, n_stall, n_idle = by_mnemonic(new_rows)
    all_mnem = set(o_loc) | set(n_loc)

    print("--- instruction mnemonic deltas (locations = distinct static sites) ---")
    matched = sorted(m for m in all_mnem if any(p in m for p in patterns))
    for m in matched:
        ol_, nl_ = o_loc.get(m, 0), n_loc.get(m, 0)
        oh_, nh_ = o_hit.get(m, 0), n_hit.get(m, 0)
        os2, ns2 = o_stall.get(m, 0), n_stall.get(m, 0)
        oi2, ni2 = o_idle.get(m, 0), n_idle.get(m, 0)
        if ol_ == 0 and nl_ == 0 and oh_ == 0 and nh_ == 0:
            continue
        print(f"  {m}")
        print(f"    locations: {fmt_delta(ol_, nl_)}")
        print(f"    hits:      {fmt_delta(oh_, nh_)}")
        print(f"    stall:     {fmt_delta(os2, ns2)}")
        print(f"    idle:      {fmt_delta(oi2, ni2)}")
    if not matched:
        print("  (no matching mnemonics found in either trace)")
    print()

    print(f"--- top {args.top} source locations by |stall delta| ---")
    o_src = by_source_stall(old_rows)
    n_src = by_source_stall(new_rows)
    all_src = set(o_src) | set(n_src)
    ranked = sorted(all_src, key=lambda s: -abs(n_src.get(s, 0) - o_src.get(s, 0)))[:args.top]
    for src in ranked:
        o, n = o_src.get(src, 0), n_src.get(src, 0)
        if o == 0 and n == 0:
            continue
        print(f"  {fmt_delta(o, n)}  {src}")


if __name__ == "__main__":
    sys.exit(main())
