#!/usr/bin/env python3
"""launch-merge.py PREFIX : for a vram-scope --launch-scrub run, lines up what the kernel launched
after each read saw (PREFIX.launches.csv) with when the scrubber that ran throughout saw the same
lines change (PREFIX.events.csv). Both kernels read the GPU's clock, so those are compared in GPU
ticks; times against the read's return are on the CPU's clock, through the tool's clock fixes."""
import bisect
import csv
import sys

prefix = sys.argv[1]
TICK_NS = 10.0


def percentile(values, share):
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(len(ordered) * share))]


def row(name, values, scale=1000.0):
    if not values:
        print(f"    {name:<58} none")
        return
    print(
        f"    {name:<58} {percentile(values, 0.5) / scale:7.2f} {percentile(values, 0.001) / scale:7.2f} "
        f"{min(values) / scale:7.2f} {percentile(values, 0.999) / scale:7.2f} {max(values) / scale:7.2f}"
    )


# (line, generation) -> the scrubber's events, sorted by GPU time
events = {}
with open(prefix + ".events.csv") as file:
    for record in csv.DictReader(file):
        tag = int(record["tag"], 16)
        events.setdefault((int(record["line"]), tag & 0xFFFF), []).append(
            (
                int(record["gpu_ticks"]),
                int(record["window_ticks"]),
                float(record["cpu_low_ns"]),
                float(record["cpu_high_ns"]),
            )
        )
for found in events.values():
    found.sort()
ticks_of = {key: [event[0] for event in found] for key, found in events.items()}

reads = {}
with open(prefix + ".launches.csv") as file:
    for record in csv.DictReader(file):
        read = reads.setdefault(
            int(record["iteration"]),
            {
                "generation": int(record["generation"]),
                "size": int(record["size"]),
                "submit": int(record["submit_ns"]),
                "returned": int(record["returned_ns"]),
                "launched": int(record["launched_ns"]),
                "entered": int(record["entered_ticks"]),
                "stale": int(record["stale_lines"]),
                "lines": [],
            },
        )
        read["lines"].append((int(record["line"]), int(record["first_look_ticks"]), int(record["found_ticks"])))

for size in sorted({read["size"] for read in reads.values()}):
    arrival_after_return, arrival_after_submit, entered_after_arrival, look_after_arrival = [], [], [], []
    look_after_entry, found_after_look, entered_after_return = [], [], []
    total = stale_reads = late_reads = unmatched = stale_looks = looks = before_arrival = contradictions = 0
    for read in reads.values():
        if read["size"] != size:
            continue
        total += 1
        stale_reads += read["stale"] != 0
        last_high = None
        last_ticks = None
        for line, first_look, found in read["lines"]:
            key = (line, read["generation"])
            if key not in events:
                unmatched += 1
                continue
            at = bisect.bisect_left(ticks_of[key], read["entered"])
            nearest = min(
                (k for k in (at - 1, at) if 0 <= k < len(events[key])),
                key=lambda k: abs(ticks_of[key][k] - read["entered"]),
            )
            ticks, window, cpu_low, cpu_high = events[key][nearest]
            if abs(ticks - read["entered"]) * TICK_NS > 1e6:
                unmatched += 1
                continue
            looks += 1
            was_stale = found != first_look
            stale_looks += was_stale
            # The scrubber saw the line change between ticks - window and ticks
            look_after_arrival.append((first_look - ticks) * TICK_NS)
            if first_look < ticks - window:
                before_arrival += 1
                contradictions += not was_stale
            look_after_entry.append((first_look - read["entered"]) * TICK_NS)
            if was_stale and found:
                found_after_look.append((found - first_look) * TICK_NS)
            if last_ticks is None or ticks > last_ticks:
                last_ticks, last_high, last_low = ticks, cpu_high, cpu_low
        if last_ticks is None:
            continue
        arrival_after_return.append(last_low - read["returned"])
        arrival_after_submit.append(last_high - read["submit"])
        late_reads += last_low > read["returned"]
        entered_after_arrival.append((read["entered"] - last_ticks) * TICK_NS)
        entered_after_return.append(read["launched"] - read["returned"])
    print(f"size {size}: {total} reads, {looks} looks by launched kernels at lines the scrubber watches")
    print(f"  launched kernels that found a line without the read's data: {stale_reads} of {total}")
    print(f"  their looks at watched lines that found no data: {stale_looks} of {looks}")
    print(f"  looks taken before the scrubber's window for the line opened: {before_arrival}")
    print(f"    of those, looks that found the data all the same: {contradictions}")
    print(f"  reads whose last watched line the scrubber saw only after the return: {late_reads} of {total}")
    print(f"  lines with no scrubber event to compare with: {unmatched}")
    print(f"    {'microseconds':<58}  median    0.1%     min   99.9%     max")
    row("scrubber saw the last line, after the submit (latest)", arrival_after_submit)
    row("scrubber saw the last line, after the return (earliest)", arrival_after_return)
    row("launch call took (CPU)", entered_after_return)
    row("launched kernel entered, after the scrubber saw the last line", entered_after_arrival)
    row("launched kernel's first look, after its entry", look_after_entry)
    row("launched kernel's first look, after the scrubber saw the line", look_after_arrival)
    row("stale looks: data found this long after the first look", found_after_look)
