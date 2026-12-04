#!/usr/bin/env python3
"""Per-read arrival of every watched piece of a read, against the kernel's NVMe timeline.

usage: shot-merge.py PREFIX IRQ_NAME_PREFIX [CHUNK_BYTES]

Reads PREFIX.ios.csv, PREFIX.events.csv (vram-scope --ios/--events) and
PREFIX.trace.csv (nvme-trace.bt). Writes PREFIX.shots.csv with one row per
read: every time in ns after the NVMe command was set up (the last thing the
CPU does before it rings the drive's doorbell), and one column per CHUNK_BYTES
(default 4096) of the buffer with the time its last watched line turned new.

The time of a line is the middle of [last old sample, first new sample].
"""
import bisect
import csv
import statistics
import sys

prefix, irq_prefix = sys.argv[1:3]
chunk = int(sys.argv[3]) if len(sys.argv) > 3 else 4096
LINE = 64

irqs = set()
with open("/proc/interrupts") as f:
    for line in f:
        fields = line.split()
        if fields and fields[-1].startswith(irq_prefix) and fields[0].rstrip(":").isdigit():
            irqs.add(fields[0].rstrip(":"))
kinds = {k: [] for k in "ARSCI"}
# No kernel trace: the read was done by the user-space driver (vram-scope --drive). Then "submit" is
# just before the doorbell write, "complete" is when the host saw the completion queue entry, and
# "the mark" is the completion queue entry as the GPU's queue watcher saw it.
traced = True
try:
    with open(prefix + ".trace.csv") as f:
        for line in f:
            parts = line.strip().split(",")
            if len(parts) < 4 or parts[0] not in kinds or not parts[1].isdigit():
                continue
            if parts[0] == "I" and parts[2] not in irqs:
                continue
            kinds[parts[0]].append(int(parts[1]))
except FileNotFoundError:
    traced = False
for times in kinds.values():
    times.sort()


def first_in(times, low, high):
    i = bisect.bisect_left(times, low)
    return times[i] if i < len(times) and times[i] <= high else None


def last_in(times, low, high):
    i = bisect.bisect_right(times, high) - 1
    return times[i] if i >= 0 and times[i] >= low else None


ios = []
with open(prefix + ".ios.csv") as f:
    for row in csv.DictReader(f):
        ios.append((int(row["submit_ns"]), int(row["returned_ns"]), int(row["iteration"]), int(row["generation"]),
                    int(row.get("size") or 0), int(row.get("marked_ns") or 0), float(row.get("mark_low_ns") or 0),
                    float(row.get("mark_high_ns") or 0), int(row.get("mark_before_ticks") or 0),
                    int(row.get("mark_after_ticks") or 0)))
ios.sort()
submits = [io[0] for io in ios]
by_generation = {}
for index, io in enumerate(ios):
    by_generation.setdefault(io[3], []).append(index)

# events of each read: line -> (low, high), the first turn to this read's generation
lines_of = [dict() for _ in ios]
windows = []
with open(prefix + ".events.csv") as f:
    for row in csv.DictReader(f):
        generation = int(row["tag"], 16) & 0xFFFF
        candidates = by_generation.get(generation)
        if not candidates:
            continue
        high = float(row["cpu_high_ns"])
        low = float(row["cpu_low_ns"])
        # The last read of that generation submitted before the event
        k = bisect.bisect_right([submits[c] for c in candidates], high) - 1
        if k < 0:
            continue
        index = candidates[k]
        line = int(row["line"])
        seen = lines_of[index].get(line)
        if seen is None or high < seen[1]:
            ticks = int(row["gpu_ticks"])
            lines_of[index][line] = (low, high, ticks - int(row["window_ticks"]), ticks)
        windows.append(high - low)

rows = []
for index, (submit, returned, iteration, generation, size, marked, mark_low, mark_high, mark_t0, mark_t1) in enumerate(ios):
    s = first_in(kinds["S"], submit, returned)
    c = last_in(kinds["C"], submit, returned)
    i = last_in(kinds["I"], submit, returned)
    a = first_in(kinds["A"], submit, returned)
    r = last_in(kinds["R"], submit, returned)
    lines = lines_of[index]
    # A read into host memory does not go through kfd_ioctl_ais
    a = submit if a is None else a
    r = returned if r is None else r
    if not traced:
        s, c = submit, returned
    if None in (s, c):
        continue
    chunks = {}
    data_t0 = data_t1 = first_t1 = None
    for line, (low, high, t0, t1) in lines.items():
        if not (size and line * LINE >= size):
            data_t0 = t0 if data_t0 is None else max(data_t0, t0)
            data_t1 = t1 if data_t1 is None else max(data_t1, t1)
            first_t1 = t1 if first_t1 is None else min(first_t1, t1)
    for line, (low, high, t0, t1) in lines.items():
        if size and line * LINE >= size:
            continue
        key = line * LINE // chunk
        mid = (low + high) / 2 - s
        entry = chunks.setdefault(key, [mid, mid, low - s, high - s])
        entry[0] = min(entry[0], mid)
        if mid >= entry[1]:
            entry[1], entry[2], entry[3] = mid, low - s, high - s
    if not chunks:
        continue
    rows.append({"iteration": iteration, "size": size, "idle_before": submit - (ios[index - 1][1] if index else submit),
                 "submit": submit - s, "setup": 0, "irq": None if i is None else i - s, "complete": c - s,
                 "ioctl_return": r - s, "returned": returned - s, "chunks": chunks,
                 "marked": marked - s if mark_high else None,
                 "mark_seen": (mark_low + mark_high) / 2 - s if mark_high else None,
                 "mark_low": mark_low - s, "mark_high": mark_high - s,
                 # On the GPU's clock alone, in ticks: no clock fix between the two
                 "mark_t": (mark_t0, mark_t1), "data_t": (data_t0, data_t1), "first_t1": first_t1,
                 "win": (submit, returned + 20000)})
if not rows:
    sys.exit("no read has both a kernel timeline and events")
count = max(max(row["chunks"]) for row in rows) + 1

with open(prefix + ".shots.csv", "w") as out:
    out.write("size,iteration,idle_before_ns,submit,irq,complete,ioctl_return,returned,first_data,last_data,last_low,last_high,"
              + ",".join(f"chunk{k}" for k in range(count)) + "\n")
    for row in rows:
        chunks = row["chunks"]
        first = min(entry[0] for entry in chunks.values())
        last_key = max(chunks, key=lambda k: chunks[k][1])
        row["first"], row["last"] = first, chunks[last_key][1]
        row["last_low"], row["last_high"] = chunks[last_key][2], chunks[last_key][3]
        out.write(f"{row['size']},{row['iteration']},{row['idle_before']},{row['submit']},{'' if row['irq'] is None else row['irq']},"
                  f"{row['complete']},{row['ioctl_return']},{row['returned']},{first:.0f},{row['last']:.0f},"
                  f"{row['last_low']:.0f},{row['last_high']:.0f},"
                  + ",".join(f"{chunks[k][1]:.0f}" if k in chunks else "" for k in range(count)) + "\n")


def pct(values, p):
    values = sorted(values)
    return values[min(len(values) - 1, int(len(values) * p))]


def line(name, values):
    values = [v for v in values if v is not None]
    if values:
        print(f"    {name:34s} {statistics.median(values) / 1000:8.2f} {pct(values, 0.05) / 1000:8.2f} "
              f"{pct(values, 0.95) / 1000:8.2f}")


stalls = []
try:
    with open(prefix + ".stalls.csv") as f:
        for row in csv.DictReader(f):
            stalls.append((int(row["start_ticks"]), int(row["end_ticks"]), float(row["cpu_start_low_ns"]),
                           float(row["cpu_end_high_ns"])))
except FileNotFoundError:
    pass
stalls.sort(key=lambda st: st[3])
stall_ends = [st[3] for st in stalls]
windows.sort()
print(f"{len(rows)} reads; a line's time is known to within {statistics.median(windows):.0f} ns (median), "
      f"{pct(windows, 0.99):.0f} ns (99%), most of it the clock fix, which is common to the whole run")
all_rows = rows
groups = sorted({(row["size"], row["idle_before"] > 500_000) for row in all_rows})
for size, idle in groups:
    rows = [row for row in all_rows if row["size"] == size and (row["idle_before"] > 500_000) == idle]
    # The first read of a run has no idle before it on record
    print(f"\n== {size} bytes, {'after an idle' if idle else 'back to back'}: {len(rows)} reads")
    print("  us after the NVMe command was set up: median, 5%, 95%")
    line("hipFileRead called", [row["submit"] for row in rows])
    line("first data in VRAM", [row["first"] for row in rows])
    line("last data in VRAM", [row["last"] for row in rows])
    line("interrupt handler", [row["irq"] for row in rows])
    line("request completed", [row["complete"] for row in rows])
    line("hipFileRead returned", [row["returned"] for row in rows])
    line("CPU stored the mark", [row["marked"] for row in rows])
    line("GPU saw the mark", [row["mark_seen"] for row in rows])
    line("mark stored -> GPU saw it", [row["mark_seen"] - row["marked"] for row in rows if row["mark_seen"] is not None])
    line("last data -> GPU saw the mark", [row["mark_seen"] - row["last"] for row in rows if row["mark_seen"] is not None])
    marked = [row for row in rows if row["mark_seen"] is not None]
    if marked:
        before = sum(1 for row in marked if row["mark_t"][1] < row["data_t"][0])
        after = sum(1 for row in marked if row["data_t"][1] < row["mark_t"][0])
        print(f"    on the GPU's clock alone: mark seen before the last data in {before}, after it in {after}, "
              f"undecided {len(marked) - before - after}, of {len(marked)}")
    if stalls:
        found = []
        for row in rows:
            lo = bisect.bisect_left(stall_ends, row["win"][0])
            hi = bisect.bisect_right(stall_ends, row["win"][1])
            if hi > lo:
                longest = max(stalls[lo:hi], key=lambda st: st[1] - st[0])
                found.append((row, longest))
        print(f"    reads with a GPU load of the mark that took over 1 us: {len(found)} of {len(rows)}")
        if found:
            line("  that load: duration", [(st[1] - st[0]) * 10 for _, st in found])
            line("  that load: started", [st[2] - row["win"][0] + row["submit"] for row, st in found])
            line("  that load: ended", [st[3] - row["win"][0] + row["submit"] for row, st in found])
            line("  first data seen -> load ended", [(st[1] - row["first_t1"]) * 10 for row, st in found])
    line("first -> last data", [row["last"] - row["first"] for row in rows])
    line("last data -> request completed", [row["complete"] - row["last"] for row in rows])
    after = sum(1 for row in rows if row["last_low"] > row["complete"])
    maybe = sum(1 for row in rows if row["last_low"] <= row["complete"] < row["last_high"])
    late = sum(1 for row in rows if row["last_low"] > row["returned"])
    print(f"    last data after the completion: {after} proven, {maybe} within the window; after the return: {late}")
    medians = []
    for k in range(count):
        values = [row["chunks"][k][1] for row in rows if k in row["chunks"]]
        if values:
            medians.append(statistics.median(values) / 1000)
    print(f"    {chunk}-byte chunks, median us: " + " ".join(f"{m:.2f}" for m in medians))
