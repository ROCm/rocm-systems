#!/usr/bin/env python3
"""Merges vram-scope's per-read CSV with nvme-trace.bt's kernel timeline.

usage: scope-merge.py IOS.csv TRACE.csv IRQ_NAME_PREFIX [PER_READ_OUT.csv]

PER_READ_OUT.csv gets one row per traced read, every time in ns after the submit.

Every time is CLOCK_MONOTONIC nanoseconds. Prints the stages of a read as
medians, and counts the reads whose data landed in VRAM after the CPU had
the drive's completion.
"""
import bisect
import csv
import statistics
import sys

ios_path, trace_path, irq_prefix = sys.argv[1:4]
per_read = open(sys.argv[4], "w") if len(sys.argv) > 4 else None
if per_read:
    per_read.write("iteration,ioctl_enter,cmd_setup,first_data,last_data_low,last_data_high,irq,complete,ioctl_return,returned,late_probes\n")
# The interrupt numbers of the controller's queues
irqs = set()
with open("/proc/interrupts") as f:
    for line in f:
        fields = line.split()
        if fields and fields[-1].startswith(irq_prefix) and fields[0].rstrip(":").isdigit():
            irqs.add(fields[0].rstrip(":"))
kinds = {k: [] for k in "ARSCI"}
with open(trace_path) as f:
    for line in f:
        parts = line.strip().split(",")
        if len(parts) < 4 or parts[0] not in kinds or not parts[1].isdigit():
            continue
        if parts[0] == "I" and parts[2] not in irqs:
            continue
        kinds[parts[0]].append(int(parts[1]))
for times in kinds.values():
    times.sort()


def first_in(times, low, high):
    i = bisect.bisect_left(times, low)
    return times[i] if i < len(times) and times[i] <= high else None


def last_in(times, low, high):
    i = bisect.bisect_right(times, high) - 1
    return times[i] if i >= 0 and times[i] >= low else None


stages = {name: [] for name in (
    "submit -> ioctl entered", "ioctl entered -> NVMe command set up", "command set up -> first line in VRAM",
    "first line -> last line in VRAM", "last line in VRAM -> interrupt handler", "interrupt handler -> request completed",
    "last line in VRAM -> request completed (polled)",
    "request completed -> ioctl returned", "ioctl returned -> hipFileRead returned", "whole hipFileRead")}
reads = traced = polled = 0
late = {"interrupt handler": [0, 0], "request completed": [0, 0], "ioctl returned": [0, 0], "hipFileRead returned": [0, 0]}
worst = {name: 0.0 for name in late}
with open(ios_path) as f:
    for row in csv.DictReader(f):
        reads += 1
        submit, returned = int(row["submit_ns"]), int(row["returned_ns"])
        first, low, high = float(row["first_land_ns"]), float(row["land_low_ns"]), float(row["land_high_ns"])
        a = first_in(kinds["A"], submit, returned)
        s = first_in(kinds["S"], submit, returned)
        i = last_in(kinds["I"], submit, returned)
        c = last_in(kinds["C"], submit, returned)
        r = last_in(kinds["R"], submit, returned)
        if None in (a, s, c, r):
            continue
        if per_read:
            per_read.write(f"{row['iteration']},{a - submit},{s - submit},{first - submit:.0f},{low - submit:.0f},"
                           f"{high - submit:.0f},{'' if i is None else i - submit},{c - submit},{r - submit},"
                           f"{returned - submit},{row['late_probes']}\n")
        if i is None:
            # Polled read: no interrupt; the poll loop finds the completion itself
            traced += 1
            polled += 1
            mid = (low + high) / 2
            stages["submit -> ioctl entered"].append(a - submit)
            stages["ioctl entered -> NVMe command set up"].append(s - a)
            stages["command set up -> first line in VRAM"].append(first - s)
            stages["first line -> last line in VRAM"].append(mid - first)
            stages["last line in VRAM -> request completed (polled)"].append(c - mid)
            stages["request completed -> ioctl returned"].append(r - c)
            stages["ioctl returned -> hipFileRead returned"].append(returned - r)
            stages["whole hipFileRead"].append(returned - submit)
            for name, when in (("request completed", c), ("ioctl returned", r), ("hipFileRead returned", returned)):
                if low > when:
                    late[name][0] += 1
                    worst[name] = max(worst[name], low - when)
                elif high > when:
                    late[name][1] += 1
            continue
        traced += 1
        mid = (low + high) / 2
        stages["submit -> ioctl entered"].append(a - submit)
        stages["ioctl entered -> NVMe command set up"].append(s - a)
        stages["command set up -> first line in VRAM"].append(first - s)
        stages["first line -> last line in VRAM"].append(mid - first)
        stages["last line in VRAM -> interrupt handler"].append(i - mid)
        stages["interrupt handler -> request completed"].append(c - i)
        stages["request completed -> ioctl returned"].append(r - c)
        stages["ioctl returned -> hipFileRead returned"].append(returned - r)
        stages["whole hipFileRead"].append(returned - submit)
        for name, when in (("interrupt handler", i), ("request completed", c), ("ioctl returned", r),
                           ("hipFileRead returned", returned)):
            if low > when:
                late[name][0] += 1
                worst[name] = max(worst[name], low - when)
            elif high > when:
                late[name][1] += 1

print(f"{reads} reads, {traced} with a complete kernel timeline, {polled} of them polled (no interrupt)")
print("\nstages of a read (ns): median, 1st percentile, 99th percentile")
for name, values in stages.items():
    if values:
        values.sort()
        print(f"    {name:42s} {statistics.median(values):9.0f} {values[len(values) // 100]:9.0f} "
              f"{values[len(values) * 99 // 100]:9.0f}")
print("\nreads whose last data landed in VRAM after the CPU reached ... (proven, within the clock error)")
for name, (proven, maybe) in late.items():
    print(f"    {name:24s} {proven:7d} {maybe:7d}   worst proven: {worst[name] / 1000:.2f} us")
