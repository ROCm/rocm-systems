#!/usr/bin/env python3
"""order-stats.py PREFIX : for a vram-scope --drive run, on the GPU's clock alone:
the delay from a read's last data becoming readable to the completion queue entry being seen,
and the order in which the watched lines of a read become readable."""
import bisect, csv, statistics, sys
prefix = sys.argv[1]
TICK = 10.0
ios = []
with open(prefix + ".ios.csv") as f:
    for r in csv.DictReader(f):
        ios.append((int(r["submit_ns"]), int(r["generation"]), int(r["size"]), int(r["mark_before_ticks"]), int(r["mark_after_ticks"])))
ios.sort()
by_gen = {}
for i, io in enumerate(ios):
    by_gen.setdefault(io[1], []).append(i)
sub_of = {g: [ios[i][0] for i in idx] for g, idx in by_gen.items()}
lines = [dict() for _ in ios]
with open(prefix + ".events.csv") as f:
    for r in csv.DictReader(f):
        g = int(r["tag"], 16) & 0xFFFF
        if g not in by_gen:
            continue
        k = bisect.bisect_right(sub_of[g], float(r["cpu_high_ns"])) - 1
        if k < 0:
            continue
        i = by_gen[g][k]
        line = int(r["line"])
        t1 = int(r["gpu_ticks"]); t0 = t1 - int(r["window_ticks"])
        if line not in lines[i] or t1 < lines[i][line][1]:
            lines[i][line] = (t0, t1)
def pct(v, p):
    v = sorted(v); return v[min(len(v) - 1, int(len(v) * p))]
for size in sorted({io[2] for io in ios}):
    mids, lows, highs, cqw, dw = [], [], [], [], []
    adj = adj_inv = adj_fwd = 0
    page_seq = page_inv = reads_pages = mono_reads = 0
    first_line = {}
    for i, io in enumerate(ios):
        if io[2] != size or not io[4]:
            continue
        ev = {l: w for l, w in lines[i].items() if l * 64 < size}
        if len(ev) < size // 4096 * 16:
            continue
        d0 = max(w[0] for w in ev.values()); d1 = max(w[1] for w in ev.values())
        m0, m1 = io[3], io[4]
        mids.append(((m0 + m1) - (d0 + d1)) / 2 * TICK)
        lows.append((m0 - d1) * TICK); highs.append((m1 - d0) * TICK)
        cqw.append((m1 - m0) * TICK); dw.append((d1 - d0) * TICK)
        order = sorted(ev)
        for a, b in zip(order, order[1:]):
            adj += 1
            if ev[b][1] < ev[a][0]: adj_inv += 1
            if ev[a][1] < ev[b][0]: adj_fwd += 1
        first = min(order, key=lambda l: ev[l][0] + ev[l][1])
        first_line[first] = first_line.get(first, 0) + 1
        pages = size // 4096
        if pages > 1:
            reads_pages += 1
            last = [max((ev[l][0] + ev[l][1]) / 2 for l in order if l // 64 == p) for p in range(pages)]
            lo = [max(ev[l][0] for l in order if l // 64 == p) for p in range(pages)]
            hi = [max(ev[l][1] for l in order if l // 64 == p) for p in range(pages)]
            inv = sum(1 for p in range(pages - 1) if hi[p + 1] < lo[p])
            page_seq += pages - 1; page_inv += inv
            mono_reads += all(last[p] <= last[p + 1] for p in range(pages - 1))
    if not mids:
        continue
    n = len(mids)
    print(f"== {size} bytes: {n} reads")
    print(f"   last data readable -> completion entry seen, ns (midpoints): median {statistics.median(mids):.0f}, mean {statistics.mean(mids):.0f}, sd {statistics.pstdev(mids):.0f}, "
          f"1% {pct(mids,.01):.0f}, 5% {pct(mids,.05):.0f}, 95% {pct(mids,.95):.0f}, 99% {pct(mids,.99):.0f}, min {min(mids):.0f}, max {max(mids):.0f}")
    print(f"   it is at least (median/min) {statistics.median(lows):.0f}/{min(lows):.0f} and at most (median/max) {statistics.median(highs):.0f}/{max(highs):.0f}; "
          f"windows: completion {statistics.median(cqw):.0f}, data {statistics.median(dw):.0f}")
    print(f"   completion proven before the last data: {sum(1 for h in highs if h < 0)}; proven after: {sum(1 for l in lows if l > 0)}")
    print(f"   neighbouring watched lines: {adj}; proven in address order {adj_fwd} ({100*adj_fwd/adj:.1f}%), proven out of order {adj_inv}, same sampling window {adj-adj_fwd-adj_inv}")
    if reads_pages:
        print(f"   pages: last-line midpoints in address order in {mono_reads} of {reads_pages} reads; neighbouring pages proven out of order {page_inv} of {page_seq}")
    top = sorted(first_line.items(), key=lambda kv: -kv[1])[:4]
    print("   first line to turn (line: reads): " + ", ".join(f"{l}: {c}" for l, c in top))
