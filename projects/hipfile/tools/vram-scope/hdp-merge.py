#!/usr/bin/env python3
"""hdp-merge.py PREFIX : lines up hdp-poll's log of HDP_OUTSTANDING_REQ changes (PREFIX.reg.csv) with
vram-scope's reads (PREFIX.ios.csv) and line arrivals (PREFIX.events.csv), all on CLOCK_MONOTONIC.
Prints, per read and in microseconds after the submit, when the count of outstanding writes rises,
reaches its ceiling, leaves it and returns to zero, next to when the data became readable."""
import bisect
import csv
import sys

prefix = sys.argv[1]
BIN_NS = 500
SPAN_NS = 60000


def percentile(values, share):
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(len(ordered) * share))]


def row(name, values):
    if not values:
        print(f"  {name:<48} none")
        return
    print(
        f"  {name:<48} {percentile(values, 0.5) / 1000:7.2f}  "
        f"{percentile(values, 0.1) / 1000:7.2f}  {percentile(values, 0.9) / 1000:7.2f}  {len(values):7d}"
    )


times, values = [], []
with open(prefix + ".reg.csv") as file:
    for record in csv.DictReader(file):
        times.append((int(record["before_ns"]) + int(record["after_ns"])) / 2)
        values.append(int(record["value"], 16) & 0xFF)
reads = []
with open(prefix + ".ios.csv") as file:
    for record in csv.DictReader(file):
        reads.append(
            {
                "submit": int(record["submit_ns"]),
                "returned": int(record["returned_ns"]),
                "generation": int(record["generation"]),
                "size": int(record["size"]),
                "lines": {},
            }
        )
reads.sort(key=lambda read: read["submit"])
by_generation = {}
for index, read in enumerate(reads):
    by_generation.setdefault(read["generation"], []).append(index)
submits_of = {g: [reads[i]["submit"] for i in indexes] for g, indexes in by_generation.items()}
with open(prefix + ".events.csv") as file:
    for record in csv.DictReader(file):
        generation = int(record["tag"], 16) & 0xFFFF
        if generation not in by_generation:
            continue
        high = float(record["cpu_high_ns"])
        k = bisect.bisect_right(submits_of[generation], high) - 1
        if k < 0:
            continue
        lines = reads[by_generation[generation][k]]["lines"]
        line = int(record["line"])
        mid = (float(record["cpu_low_ns"]) + high) / 2
        if line not in lines or mid < lines[line]:
            lines[line] = mid

ceiling = max(values)
print(f"{len(times)} register changes, {len(reads)} reads, highest count {ceiling}")
for size in sorted({read["size"] for read in reads}):
    rise, reach, leave, zero, at_ceiling, first_data, last_data, returned = ([] for _ in range(8))
    leave_minus_first, zero_minus_last, peaks, paths = [], [], {}, {}
    profile = [0.0] * (SPAN_NS // BIN_NS)
    profiled = 0
    samples = []
    for index, read in enumerate(reads[:-1]):
        submit, until = read["submit"], reads[index + 1]["submit"]
        if read["size"] != size or submit < times[0] or until > times[-1] or not read["lines"]:
            continue
        low = bisect.bisect_left(times, submit)
        high = bisect.bisect_left(times, until)
        before = values[low - 1] if low else 0
        steps = [(times[k] - submit, values[k]) for k in range(low, high)]
        first = min(read["lines"].values()) - submit
        last = max(read["lines"].values()) - submit
        first_data.append(first)
        last_data.append(last)
        returned.append(read["returned"] - submit)
        peak = max([before] + [value for _, value in steps])
        peaks[peak] = peaks.get(peak, 0) + 1
        path = tuple([before] + [value for _, value in steps])
        paths[path] = paths.get(path, 0) + 1
        if len(samples) < 4 and len(steps) > 2 and index > len(reads) // 2:
            samples.append((steps, first, last, read["returned"] - submit))
        nonzero = [t for t, value in steps if value]
        if nonzero:
            rise.append(nonzero[0])
            zeros = [t for t, value in steps if not value and t > nonzero[0]]
            if zeros:
                zero.append(zeros[-1])
                zero_minus_last.append(zeros[-1] - last)
        held = 0.0
        entered = None
        left = None
        for k, (t, value) in enumerate(steps):
            if value == ceiling:
                if entered is None:
                    entered = t
                end = steps[k + 1][0] if k + 1 < len(steps) else until - submit
                held += end - t
                left = end
        if entered is not None:
            reach.append(entered)
            leave.append(left)
            at_ceiling.append(held)
            leave_minus_first.append(left - first)
        profiled += 1
        value, k = before, 0
        for b in range(len(profile)):
            t = (b + 0.5) * BIN_NS
            while k < len(steps) and steps[k][0] <= t:
                value = steps[k][1]
                k += 1
            if t < until - submit:
                profile[b] += value
    print(f"\nsize {size}: {profiled} reads covered by the register log")
    print(f"  {'microseconds after the submit':<48}  median     10%     90%   reads")
    row("count first above zero", rise)
    row(f"count first at {ceiling}", reach)
    row(f"count last leaves {ceiling}", leave)
    row("count back to zero for the last time", zero)
    row("first watched line readable", first_data)
    row("last watched line readable", last_data)
    row("hipFileRead returned", returned)
    row(f"time spent at {ceiling}", at_ceiling)
    row(f"count leaves {ceiling} minus first line readable", leave_minus_first)
    row("count back to zero minus last line readable", zero_minus_last)
    print("  highest count in a read: " + ", ".join(f"{p}: {n}" for p, n in sorted(peaks.items())))
    print("  commonest sequences of values:")
    for path, n in sorted(paths.items(), key=lambda item: -item[1])[:6]:
        print(f"    {n:7d}  {' '.join(str(v) for v in path)}")
    print("  mean count against time since the submit (0.5 us steps, from 0):")
    print("    " + " ".join(f"{total / max(profiled, 1):.1f}" for total in profile[:80]))
    for steps, first, last, back in samples:
        print(
            f"  sample: first line {first / 1000:.2f}, last line {last / 1000:.2f}, returned {back / 1000:.2f}: "
            + " ".join(f"{t / 1000:.2f}={v}" for t, v in steps)
        )
