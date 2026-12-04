#!/usr/bin/env python3
"""Prints every traced kernel event in the window of some reads: slow-data reads and, for comparison, normal ones.
usage: late-dump.py IOS.csv TRACE.csv COUNT"""
import bisect, csv, sys
ios_path, trace_path, count = sys.argv[1], sys.argv[2], int(sys.argv[3])
names = {}
for line in open("/proc/interrupts"):
    f = line.split()
    if f and f[0].rstrip(":").isdigit():
        names[f[0].rstrip(":")] = f[-1]
ev = []
for line in open(trace_path):
    p = line.strip().split(",")
    if len(p) >= 4 and p[1].isdigit():
        ev.append((int(p[1]), p[0], p[2], p[3]))
ev.sort()
times = [e[0] for e in ev]
rows = list(csv.DictReader(open(ios_path)))
def show(r):
    sub, ret = int(r["submit_ns"]), int(r["returned_ns"])
    mid = (float(r["land_low_ns"]) + float(r["land_high_ns"])) / 2
    items = [(e[0] - sub, e[1] + (":" + names.get(e[2], e[2]) if e[1] == "I" else "")) for e in ev[bisect.bisect_left(times, sub - 3000):bisect.bisect_right(times, ret + 1000)]]
    items.append((mid - sub, "DATA")); items.append((ret - sub, "ret")); items.sort()
    print(f"  iter {r['iteration']:>6}: " + "  ".join(f"{name}@{t / 1000:.1f}" for t, name in items))
slow = [r for r in rows if (float(r["land_low_ns"]) + float(r["land_high_ns"])) / 2 > int(r["returned_ns"]) - 4000]
print("slow-data reads (times in us after the submit):")
for r in slow[:count]:
    show(r)
print("normal reads:")
for r in rows[1000:1000 + 4]:
    show(r)
