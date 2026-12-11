#!/usr/bin/env python3
"""Design-relevant aggregates layered on the census: where the dynamic
instructions actually sit by block length, and how often a trace would be
interrupted mid-block."""
import glob, os, sys, collections, statistics as st
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze import load_cell, CATS

ROOT = os.path.expanduser("runs")
BUCKETS = [(0, 8), (8, 16), (16, 32), (32, 64), (64, 128), (128, 256), (256, 1024), (1024, 1 << 30)]

cells = []
for census in sorted(glob.glob(f"{ROOT}/census/*/*/*/census.tsv.*")):
    d = os.path.dirname(census)
    key = tuple(d.split("/")[-3:])
    if any(k == key for k, _ in cells):
        continue
    b = load_cell(os.path.join(d, "census.tsv.*"))
    if b:
        cells.append((key, b))

print(f"{len(cells)} cells\n")
print("Share of dynamic instructions by the length of the block they sit in:")
agg = collections.Counter()
for _, blocks in cells:
    tot = sum(b.insns for b in blocks.values()) or 1
    for b in blocks.values():
        for lo, hi in BUCKETS:
            if lo <= b.lmean < hi:
                agg[(lo, hi)] += b.insns / tot / len(cells)
                break
for lo, hi in BUCKETS:
    label = f"{lo}-{hi}" if hi < (1 << 30) else f"{lo}+"
    print(f"  {label:>10s} insns  {100 * agg[(lo, hi)]:5.1f}%")

print()
stalls, barriers, nt, parks = [], [], [], []
for _, blocks in cells:
    tot = sum(b.insns for b in blocks.values()) or 1
    stalls.append(sum(b.ni / max(b.visits, 1) * b.insns for b in blocks.values()) / tot)
    barriers.append(sum(b.cat["barrier"] / max(b.visits, 1) * b.insns for b in blocks.values()) / tot)
    nt.append(sum(b.cat["branch_nt"] / max(b.visits, 1) * b.insns for b in blocks.values()) / tot)
    parks.append(sum(b.parks / max(b.visits, 1) * b.insns for b in blocks.values()) / tot)
for name, v in [("non-retiring issue attempts per block", stalls),
                ("barriers per block", barriers),
                ("not-taken branches per block", nt),
                ("wave parks (mid-trace exits) per block", parks)]:
    print(f"  {name:38s} mean {st.mean(v):7.2f}  median {st.median(v):7.2f}  max {max(v):8.2f}")
