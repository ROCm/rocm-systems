#!/usr/bin/env python3
"""When, on CLOCK_MONOTONIC, the late reads happened. usage: late-period.py IOS.csv [MIN_LATE_NS]
Late: land_low after hipFileRead's return minus MIN_LATE_NS (default: data within 4 us of the return or later)."""
import csv, sys
slack = float(sys.argv[2]) if len(sys.argv) > 2 else 4000.0
rows = list(csv.DictReader(open(sys.argv[1])))
margins = sorted(int(r["returned_ns"]) - (float(r["land_low_ns"]) + float(r["land_high_ns"])) / 2 for r in rows)
print(f"{len(rows)} reads; return minus data-in-VRAM: median {margins[len(margins)//2]:.0f} ns, 0.1% {margins[len(margins)//1000]:.0f} ns, least {margins[0]:.0f} ns")
late = [float(r["land_low_ns"]) for r in rows if (float(r["land_low_ns"]) + float(r["land_high_ns"])) / 2 > int(r["returned_ns"]) - slack]
print(f"{len(late)} reads whose data landed less than {slack:.0f} ns before the return, or after it")
if len(late) < 5:
    sys.exit()
t0 = late[0]
print("times (us after the first):", " ".join(f"{(t - t0) / 1e3:.0f}" for t in late[:40]))
# Fold on candidate periods: how concentrated are the phases?
best = []
for period in [x * 1000.0 for x in range(200, 20001, 1)]:
    import math
    c = sum(math.cos(2 * math.pi * t / period) for t in late); s = sum(math.sin(2 * math.pi * t / period) for t in late)
    best.append((math.hypot(c, s) / len(late), period))
best.sort(reverse=True)
print("periods the late reads line up with best (coherence 0 to 1, period us):", ", ".join(f"{c:.2f} {p/1e3:.0f}" for c, p in best[:6]))
