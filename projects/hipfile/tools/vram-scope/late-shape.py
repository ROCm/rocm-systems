#!/usr/bin/env python3
"""For reads whose data landed after the interrupt handler: was the data slow or the interrupt early?
usage: late-shape.py IOS.csv TRACE.csv IRQ_NAME_PREFIX"""
import bisect, csv, statistics, sys
ios_path, trace_path, irq_prefix = sys.argv[1:4]
irqs = set()
for line in open("/proc/interrupts"):
    f = line.split()
    if f and f[-1].startswith(irq_prefix) and f[0].rstrip(":").isdigit():
        irqs.add(f[0].rstrip(":"))
S, I = [], []
for line in open(trace_path):
    p = line.strip().split(",")
    if len(p) < 4 or not p[1].isdigit():
        continue
    if p[0] == "S":
        S.append(int(p[1]))
    elif p[0] == "I" and p[2] in irqs:
        I.append(int(p[1]))
S.sort(); I.sort()
rows = []
for row in csv.DictReader(open(ios_path)):
    sub, ret = int(row["submit_ns"]), int(row["returned_ns"])
    a = bisect.bisect_left(S, sub); b = bisect.bisect_right(I, ret) - 1
    if a >= len(S) or S[a] > ret or b < 0 or I[b] < sub:
        continue
    low, high = float(row["land_low_ns"]), float(row["land_high_ns"])
    rows.append((sub, S[a], I[b], low, high, int(row["iteration"])))
def show(name, sel):
    if not sel:
        print(f"{name}: none"); return
    d = sorted((r[3] + r[4]) / 2 - r[1] for r in sel); q = sorted(r[2] - r[1] for r in sel)
    pct = lambda v, f: v[min(len(v) - 1, int(len(v) * f))]
    print(f"{name}: {len(sel)} reads; command -> data in VRAM {pct(d,.5):.0f} ns median ({pct(d,.05):.0f} to {pct(d,.95):.0f}); "
          f"command -> interrupt {pct(q,.5):.0f} ns median ({pct(q,.05):.0f} to {pct(q,.95):.0f})")
late = [r for r in rows if r[3] > r[2]]
show("all reads            ", rows)
show("data after interrupt ", late)
show("data before interrupt", [r for r in rows if r[4] < r[2]])
# how far behind the interrupt the data is, as a histogram of the midpoint
edges = [-8000, -4000, -3000, -2000, -1000, 0, 1000, 2000, 3000, 4000, 6000, 8000]
counts = [0] * (len(edges) + 1)
for r in rows:
    counts[bisect.bisect_right(edges, (r[3] + r[4]) / 2 - r[2])] += 1
print("data in VRAM relative to the interrupt handler (midpoint of what is known), ns: count")
for i, c in enumerate(counts):
    lo = "-inf" if i == 0 else edges[i - 1]; hi = "+inf" if i == len(edges) else edges[i]
    print(f"    {lo:>6} to {hi:>6}: {c}")
# spacing in time of the late reads
t = [r[0] for r in late]
gaps = sorted((b - a) / 1e3 for a, b in zip(t, t[1:]))
if gaps:
    print(f"time between late reads: median {statistics.median(gaps):.0f} us, shortest {gaps[0]:.0f} us; "
          f"late iterations (first 30): {[r[5] for r in late[:30]]}")
