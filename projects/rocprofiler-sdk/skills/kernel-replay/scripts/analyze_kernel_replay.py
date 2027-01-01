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

"""Verify and summarize a rocprofv3 kernel-replay counter collection.

Reads the output of ``rocprofv3 --pmc ... --pmc ... --replay-mode kernel
--kernel-replay-beta-enabled``: a JSON results file (``--output-format json``,
which carries ``replay_pass`` on every counter record), a rocpd database
(``*_results.db``, the default format), or a directory holding either. For
each dispatch it checks how many replay passes ran, reports dispatches that
ran once without replay, compares counters that several passes collected
(the determinism check), and prints per-kernel counter means. Standard
library only.
"""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

# A counter collected by several passes of one dispatch should read the same in each pass.
# Snapshot and restore give every pass identical inputs, so a larger spread points at
# replay that did not restore everything (or at a counter that depends on timing).
DRIFT_REL_TOLERANCE = 0.10
# Instruction counts are reproduced bit-for-bit in the SDK's own validation.
EXACT_REL_TOLERANCE = 0.005
EXACT_COUNTER_PREFIXES = ("SQ_INSTS_",)
# SQ_WAVES is launch-geometry driven but jitters by a few waves on multi-XCD GPUs.
ABS_TOLERANCE = {"SQ_WAVES": 8.0}
# Time- and contention-dependent counters legitimately differ between passes.
TIMING_COUNTER = re.compile(
    r"GRBM_|CYCLES|BUSY|Busy|ACTIVE|STALL|Stall|Util|Occupancy|WAIT|TA_|TD_|TCP_|TCC_|TCA_",
)


@dataclass
class Dispatch:
    source: str
    dispatch_id: int
    kernel: str = ""
    # replay pass index -> counter name -> value summed over hardware instances
    passes: dict[int, dict[str, float]] = field(default_factory=lambda: defaultdict(dict))

    def add(self, replay_pass: int, counter: str, value: float) -> None:
        values = self.passes[replay_pass]
        values[counter] = values.get(counter, 0.0) + value

    def per_counter(self) -> dict[str, list[float]]:
        """Counter name -> the value each collecting pass reported."""
        out: dict[str, list[float]] = defaultdict(list)
        for pass_index in sorted(self.passes):
            for name, value in self.passes[pass_index].items():
                out[name].append(value)
        return out


@dataclass
class Report:
    dispatches: list[Dispatch] = field(default_factory=list)
    sources: list[str] = field(default_factory=list)


def _unwrap_tool(document: dict) -> dict:
    tool = document.get("rocprofiler-sdk-tool")
    if tool is None:
        raise ValueError(
            "not a rocprofv3 JSON results file (no rocprofiler-sdk-tool key)"
        )
    if isinstance(tool, list):
        if not tool:
            raise ValueError("empty rocprofiler-sdk-tool array")
        tool = tool[0]
    return tool


def _entries(container) -> list:
    if not container:
        return []
    return list(container.values()) if isinstance(container, dict) else list(container)


def _handle(value) -> int | None:
    if isinstance(value, dict):
        value = value.get("handle")
    return int(value) if value is not None else None


def load_json(path: Path, report: Report) -> int:
    with path.open(encoding="utf-8") as handle:
        document = json.load(handle)
    tool = _unwrap_tool(document)
    callback = tool.get("callback_records") or {}
    records = callback.get("counter_collection")
    if not records:
        raise ValueError(f"{path} has no counter_collection records")

    counter_names = {}
    for counter in _entries(tool.get("counters")):
        handle = _handle(counter.get("id"))
        if handle is not None and counter.get("name"):
            counter_names[handle] = counter["name"]
    kernel_names = {}
    symbols = tool.get("kernel_symbols") or callback.get("kernel_symbols")
    for symbol in _entries(symbols):
        kernel_id = symbol.get("kernel_id")
        name = (
            symbol.get("formatted_kernel_name")
            or symbol.get("demangled_kernel_name")
            or symbol.get("kernel_name")
        )
        if kernel_id is not None and name:
            kernel_names[int(kernel_id)] = name

    by_id: dict[int, Dispatch] = {}
    for record in records:
        info = record["dispatch_data"]["dispatch_info"]
        dispatch_id = int(info["dispatch_id"])
        dispatch = by_id.get(dispatch_id)
        if dispatch is None:
            dispatch = by_id[dispatch_id] = Dispatch(str(path), dispatch_id)
            dispatch.kernel = kernel_names.get(int(info.get("kernel_id", -1)), "")
        pass_index = int(record.get("replay_pass") or record.get("n") or 0)
        dispatch.passes.setdefault(pass_index, {})
        for sub in record.get("records", []):
            name = counter_names.get(_handle(sub.get("counter_id")))
            if name is not None:
                dispatch.add(pass_index, name, float(sub["value"]))
    report.dispatches.extend(by_id[key] for key in sorted(by_id))
    return len(records)


def load_db(path: Path, report: Report) -> int:
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        views = {
            row[0]
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type='view'")
        }
        if "pmc_events" not in views:
            raise ValueError(f"{path} is not a rocprofv3 rocpd database")
        rows = conn.execute(
            "SELECT pid, dispatch_id, name, counter_name, counter_value, replay_pass "
            "FROM pmc_events ORDER BY dispatch_id"
        ).fetchall()
    except sqlite3.OperationalError as error:
        # An older rocpd schema has no replay_pass column: every row is pass 0.
        if "replay_pass" not in str(error):
            raise
        rows = [
            (*row, 0)
            for row in conn.execute(
                "SELECT pid, dispatch_id, name, counter_name, counter_value FROM pmc_events"
            )
        ]
    finally:
        conn.close()

    by_key: dict[tuple, Dispatch] = {}
    for pid, dispatch_id, kernel, counter, value, pass_index in rows:
        key = (pid, dispatch_id)
        dispatch = by_key.get(key)
        if dispatch is None:
            dispatch = by_key[key] = Dispatch(str(path), int(dispatch_id), kernel or "")
        dispatch.add(int(pass_index or 0), counter, float(value or 0.0))
    report.dispatches.extend(
        by_key[key] for key in sorted(by_key, key=lambda k: (k[0] or 0, k[1]))
    )
    return len(rows)


def _expand(path: Path) -> list[Path]:
    if path.is_dir():
        found = sorted(path.rglob("*_results.json")) + sorted(path.rglob("*_results.db"))
        if not found:
            raise ValueError(f"no *_results.json or *_results.db under {path}")
        return found
    if not path.exists():
        raise ValueError(f"{path} does not exist")
    return [path]


def parse_inputs(paths: list[Path]) -> Report:
    items: list[Path] = []
    for path in paths:
        items.extend(_expand(path))
    # The same run written as both json and rocpd would be counted twice; keep the JSON, which
    # carries replay_pass explicitly.
    json_stems = {(item.parent, item.stem) for item in items if item.suffix != ".db"}
    report = Report()
    for item in items:
        if item.suffix == ".db" and (item.parent, item.stem) in json_stems:
            continue
        loader = load_db if item.suffix == ".db" else load_json
        if loader(item, report) == 0:
            raise ValueError(f"{item} has no counter records")
        report.sources.append(str(item))
    return report


def spread_allowed(counter: str, high: float) -> float:
    if counter in ABS_TOLERANCE:
        # Absolute only, as in the SDK's own validator: a relative band would hide a dropped
        # hardware instance, which is only a few percent of a large wave count.
        return ABS_TOLERANCE[counter]
    if counter.startswith(EXACT_COUNTER_PREFIXES):
        rel = EXACT_REL_TOLERANCE
    else:
        rel = DRIFT_REL_TOLERANCE
    return rel * max(abs(high), 1.0)


@dataclass
class KernelSummary:
    name: str
    dispatches: int = 0
    pass_counts: set[int] = field(default_factory=set)
    means: dict[str, list[float]] = field(default_factory=lambda: defaultdict(list))
    # counter -> worst (max - min) / max across the kernel's dispatches, for counters that
    # more than one pass collected and that should not depend on timing
    drift: dict[str, float] = field(default_factory=dict)


def summarize(report: Report, expected_passes: int | None, kernel_filter: str | None):
    selected = [
        d
        for d in report.dispatches
        if not kernel_filter or kernel_filter in (d.kernel or "")
    ]
    observed = max((len(d.passes) for d in selected), default=0)
    passes = expected_passes if expected_passes else observed

    kernels: dict[str, KernelSummary] = {}
    unreplayed: list[Dispatch] = []
    short: list[Dispatch] = []
    gapped: list[Dispatch] = []
    unverified: list[Dispatch] = []
    for dispatch in selected:
        summary = kernels.setdefault(
            dispatch.kernel or "<unknown>", KernelSummary(dispatch.kernel or "<unknown>")
        )
        summary.dispatches += 1
        summary.pass_counts.add(len(dispatch.passes))
        if passes > 1 and len(dispatch.passes) == 1:
            unreplayed.append(dispatch)
        elif len(dispatch.passes) < passes:
            short.append(dispatch)
        if sorted(dispatch.passes) != list(range(len(dispatch.passes))):
            gapped.append(dispatch)
        if len(dispatch.passes) > 1:
            shared = set.intersection(
                *(set(values) for values in dispatch.passes.values())
            )
            if not any(not TIMING_COUNTER.search(name) for name in shared):
                unverified.append(dispatch)
        for counter, values in dispatch.per_counter().items():
            summary.means[counter].append(sum(values) / len(values))
            if len(values) > 1 and not TIMING_COUNTER.search(counter):
                high, low = max(values), min(values)
                if high - low > spread_allowed(counter, high):
                    ratio = (high - low) / max(abs(high), 1.0)
                    summary.drift[counter] = max(summary.drift.get(counter, 0.0), ratio)
    return selected, passes, kernels, unreplayed, short, gapped, unverified


def _fmt(value: float) -> str:
    if value == int(value) and abs(value) < 1e15:
        return f"{int(value):,}"
    return f"{value:,.4g}"


def render_report(
    report: Report, *, expected_passes: int | None, kernel_filter: str | None, top_n: int
) -> str:
    selected, passes, kernels, unreplayed, short, gapped, unverified = summarize(
        report, expected_passes, kernel_filter
    )
    lines = ["# Kernel replay report", ""]
    if not selected:
        lines.append("No dispatches with counter records matched.")
        return "\n".join(lines) + "\n"

    replayed = sum(1 for d in selected if len(d.passes) > 1)
    basis = "from --passes" if expected_passes else "the most passes seen on any dispatch"
    lines += [
        f"- Sources: {', '.join(report.sources)}",
        f"- Dispatches: {len(selected)}, kernels: {len(kernels)}",
        f"- Expected passes per dispatch: {passes} ({basis})",
        f"- Dispatches replayed (2+ passes): {replayed}; ran once: "
        f"{sum(1 for d in selected if len(d.passes) == 1)}",
        "",
        "## Findings",
        "",
    ]
    findings: list[str] = []
    if passes > 1 and replayed == 0:
        findings.append(
            f"**Replay did not engage.** Every dispatch has one pass but {passes} were expected. "
            "Check that the run used `--replay-mode kernel --kernel-replay-beta-enabled`, that "
            "`--pmc` was given once per group, and that stderr has no replay warnings."
        )
    if unreplayed and replayed:
        names = sorted({d.kernel or "<unknown>" for d in unreplayed})
        findings.append(
            f"**Dispatches that ran once without replay: {len(unreplayed)}** "
            f"({', '.join(names[:5])}{', ...' if len(names) > 5 else ''}). Their counters come "
            "from the first group only. Causes: HIP graph, multi-packet "
            "submission, or memory the snapshot cannot cover (managed, `hipMallocAsync`, "
            "fine-grained or host memory). Read the profiler's stderr for the reason."
        )
    if short:
        findings.append(
            f"**Dispatches with fewer than {passes} passes: {len(short)}.** An agent with fewer "
            "collectable groups than the `--pmc` list is replayed only that many times; confirm "
            "with `rocprofv3-avail pmc-check` on that GPU."
        )
    if gapped:
        findings.append(
            f"**Dispatches with non-contiguous pass indices: {len(gapped)}.** Treat their "
            "counters as incomplete."
        )
    if unverified:
        findings.append(
            f"**Counter agreement not verified for {len(unverified)} replayed dispatches:** no "
            "counter other than timing counters was collected in every pass, so nothing shows "
            "that the passes saw the same inputs. Add a stable counter such as `SQ_WAVES` to "
            "every `--pmc` group and re-run."
        )
    for summary in kernels.values():
        for counter, ratio in sorted(summary.drift.items(), key=lambda kv: -kv[1]):
            findings.append(
                f"**Pass-to-pass drift in `{counter}` for `{summary.name}`:** "
                f"{ratio:.1%} between passes. Passes should see identical inputs, so some memory "
                "was not restored (check the snapshot limits) or another process shared the GPU."
            )
    if not findings:
        findings.append(
            "Every dispatch ran all expected passes and the counters shared between passes "
            "agree. The values below are consistent across groups."
            if passes > 1
            else "One pass per dispatch: this run collected a single group, so nothing was replayed."
        )
    lines += [f"- {text}" for text in findings]
    lines.append("")

    lines += ["## Per-kernel counters", ""]
    lines.append(
        "Each value is the mean over dispatches of the counter averaged across the passes that "
        "collected it (summed over hardware instances within a pass)."
    )
    ordered = sorted(kernels.values(), key=lambda k: -k.dispatches)[:top_n]
    for summary in ordered:
        counts = sorted(summary.pass_counts)
        pass_text = (
            "-".join(map(str, (counts[0], counts[-1])))
            if len(counts) > 1
            else str(counts[0])
        )
        lines += [
            "",
            f"### `{summary.name}`",
            "",
            f"Dispatches: {summary.dispatches}, passes per dispatch: {pass_text}",
            "",
            "| Counter | Mean | Drift across passes |",
            "| --- | ---: | ---: |",
        ]
        for counter in sorted(summary.means):
            values = summary.means[counter]
            drift = summary.drift.get(counter)
            lines.append(
                f"| {counter} | {_fmt(sum(values) / len(values))} | "
                f"{'%.1f%%' % (drift * 100) if drift else '-'} |"
            )
    if len(kernels) > top_n:
        lines += ["", f"{len(kernels) - top_n} more kernels not shown (raise --top)."]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "input",
        nargs="+",
        type=Path,
        help="JSON results file, rocpd *_results.db, or a directory containing them",
    )
    parser.add_argument(
        "--passes",
        type=int,
        default=None,
        help="Expected passes per dispatch: the number of --pmc groups "
        "(default: the most passes seen on any dispatch)",
    )
    parser.add_argument(
        "--kernel", default=None, help="Only kernels whose name contains this substring"
    )
    parser.add_argument(
        "--top",
        type=int,
        default=15,
        help="Kernels to show, by dispatch count (default: 15)",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Write the report here (default: stdout)",
    )
    args = parser.parse_args(argv)

    try:
        report = parse_inputs(args.input)
    except (ValueError, OSError, KeyError, json.JSONDecodeError, sqlite3.Error) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    text = render_report(
        report,
        expected_passes=args.passes,
        kernel_filter=args.kernel,
        top_n=max(1, args.top),
    )
    if args.output:
        args.output.write_text(text, encoding="utf-8")
        print(f"Wrote report to {args.output}", file=sys.stderr)
    else:
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
