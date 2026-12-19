#!/usr/bin/env python3

# MIT License
#
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.

"""Compare the replay passes of a range replay run.

Reads a rocprofv3 JSON results file written with ``--replay-mode range-host``. Each
counter record carries ``replay_pass``. Launches are matched across passes by
kernel name and by their order within the pass, because a range's passes are
separate launches and do not share a dispatch id. Prints one row per launch and
pass, then checks that every pass launched the same kernels in the same order
and that counters repeated in every pass agree. Standard library only.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ABS_TOLERANCE = {"SQ_WAVES": 8.0}
EXACT_PREFIX = "SQ_INSTS_"
EXACT_REL = 0.005
DRIFT_REL = 0.10


def load_launches(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        document = json.load(handle)
    tool = document.get("rocprofiler-sdk-tool")
    if tool is None:
        raise ValueError(
            "not a rocprofv3 JSON results file (no rocprofiler-sdk-tool key)"
        )
    tool = tool[0] if isinstance(tool, list) else tool
    records = (tool.get("callback_records") or {}).get("counter_collection")
    if not records:
        raise ValueError(f"{path} has no counter_collection records")

    def entries(container):
        return (
            list(container.values())
            if isinstance(container, dict)
            else list(container or [])
        )

    counter_names = {}
    for counter in entries(tool.get("counters")):
        handle = counter.get("id", {})
        handle = handle.get("handle") if isinstance(handle, dict) else handle
        if handle is not None and counter.get("name"):
            counter_names[int(handle)] = counter["name"]
    kernel_names = {}
    for symbol in entries(tool.get("kernel_symbols")):
        name = symbol.get("formatted_kernel_name") or symbol.get("kernel_name")
        if symbol.get("kernel_id") is not None and name:
            kernel_names[int(symbol["kernel_id"])] = name.split("(")[0]

    launches = []
    for record in records:
        info = record["dispatch_data"]["dispatch_info"]
        counters: dict[str, float] = defaultdict(float)
        for sample in record.get("records", []):
            name = counter_names.get(int(sample["counter_id"]["handle"]))
            if name is not None:
                counters[name] += float(sample["value"])
        launches.append(
            {
                "pass": int(record.get("replay_pass") or 0),
                "kernel": kernel_names.get(int(info.get("kernel_id", -1)), "<unknown>"),
                "counters": dict(counters),
            }
        )
    return launches


def group_by_pass(launches: list[dict]) -> dict[int, list[dict]]:
    by_pass: dict[int, list[dict]] = defaultdict(list)
    for launch in launches:
        by_pass[launch["pass"]].append(launch)
    return dict(sorted(by_pass.items()))


def match_launches(
    by_pass: dict[int, list[dict]],
) -> dict[tuple[str, int], dict[int, dict]]:
    """(kernel, ordinal within pass) -> {pass: launch}."""
    matched: dict[tuple[str, int], dict[int, dict]] = {}
    for pass_index, launches in by_pass.items():
        seen: dict[str, int] = defaultdict(int)
        for launch in launches:
            key = (launch["kernel"], seen[launch["kernel"]])
            seen[launch["kernel"]] += 1
            matched.setdefault(key, {})[pass_index] = launch
    return matched


def allowed_spread(counter: str, high: float) -> float:
    if counter in ABS_TOLERANCE:
        return ABS_TOLERANCE[counter]
    rel = EXACT_REL if counter.startswith(EXACT_PREFIX) else DRIFT_REL
    return rel * max(abs(high), 1.0)


def check(by_pass: dict[int, list[dict]]) -> list[str]:
    findings: list[str] = []
    passes = list(by_pass)
    if len(passes) < 2:
        return ["Only one pass was recorded, so nothing was replayed or compared."]
    counts = {p: len(launches) for p, launches in by_pass.items()}
    if len(set(counts.values())) > 1:
        findings.append(
            "The passes launched different numbers of kernels "
            f"({', '.join(f'pass {p}: {n}' for p, n in counts.items())}). The phase did not "
            "repeat the same work, so its counters cannot be compared pass to pass."
        )
    matched = match_launches(by_pass)
    for (kernel, ordinal), per_pass in matched.items():
        if len(per_pass) != len(passes):
            missing = sorted(set(passes) - set(per_pass))
            findings.append(
                f"`{kernel}` launch {ordinal + 1} is missing from pass(es) {missing}."
            )
            continue
        shared = set.intersection(
            *(set(launch["counters"]) for launch in per_pass.values())
        )
        compared = [
            name for name in sorted(shared) if "GRBM" not in name and "BUSY" not in name
        ]
        if not compared:
            findings.append(
                f"`{kernel}` launch {ordinal + 1}: no counter is shared by every pass, so the "
                "passes were not compared. Add SQ_WAVES to every --pmc group."
            )
            continue
        for name in compared:
            values = [launch["counters"][name] for launch in per_pass.values()]
            high, low = max(values), min(values)
            if high - low > allowed_spread(name, high):
                findings.append(
                    f"`{kernel}` launch {ordinal + 1}: `{name}` differs between passes "
                    f"({low:,.0f} to {high:,.0f}). The passes did not start from the same state."
                )
    return findings


def render(by_pass: dict[int, list[dict]], findings: list[str]) -> str:
    lines = ["# Range replay passes", ""]
    names = sorted(
        {
            name
            for launches in by_pass.values()
            for launch in launches
            for name in launch["counters"]
        }
    )
    lines.append("| Pass | # | Kernel | " + " | ".join(names) + " |")
    lines.append("| ---: | ---: | --- | " + " | ".join("---:" for _ in names) + " |")
    for pass_index, launches in by_pass.items():
        for ordinal, launch in enumerate(launches):
            values = [f"{launch['counters'].get(n, float('nan')):,.0f}" for n in names]
            lines.append(
                f"| {pass_index} | {ordinal + 1} | {launch['kernel']} | "
                + " | ".join(values)
                + " |"
            )
    lines += ["", "## Findings", ""]
    lines += (
        [f"- {text}" for text in findings]
        if findings
        else [
            "- Every pass launched the same kernels in the same order, and the counters shared by "
            "all passes agree."
        ]
    )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("results", type=Path, help="rocprofv3 JSON results file")
    parser.add_argument(
        "-o", "--output", type=Path, default=None, help="Write the report here"
    )
    args = parser.parse_args(argv)
    try:
        launches = load_launches(args.results)
    except (ValueError, OSError, KeyError, json.JSONDecodeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    by_pass = group_by_pass(launches)
    text = render(by_pass, check(by_pass))
    if args.output:
        args.output.write_text(text, encoding="utf-8")
        print(f"Wrote report to {args.output}", file=sys.stderr)
    else:
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
