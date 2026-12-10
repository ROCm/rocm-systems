#!/usr/bin/env python3
###############################################################################
# Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT
###############################################################################
#
# Single entry point for rocSHMEM build-time analysis: parses .ninja_log once
# and from it produces everything the three older standalone scripts used to
# produce separately (ninja_build_timing.py, ftime_trace_summary.py,
# build_timeline_svg.py), plus the Graphviz dependency graphs that previously
# had to be hand-maintained:
#
#   - a per-component time budget + slowest-edges table (text)
#   - a -ftime-trace phase/template-instantiation summary (text), if the
#     build was configured with -DROCSHMEM_BUILD_TIME_TRACE=ON
#   - an interactive build-timeline.json (Chrome Trace Event Format -- open
#     at https://ui.perfetto.dev or chrome://tracing), one slice per ninja
#     edge with flow arrows for real producer/consumer dependencies
#   - build-dependency-graph.dot / build-dependency-graph-compact.dot,
#     rendered to .svg (and .png, if --png is passed)
#   - a single build-time-analysis.md report stitching all of the above
#     together
#
# Usage:
#
#   python3 scripts/analysis/build_time_report.py --build-dir build --output-dir docs/images/diagrams
#
# The HSACO-chain gate (which target `CMakeDeviceBitcodeTester.cmake`'s
# add_dependencies(${PROJECT_NAME}, device_bitcode_tester_hsacos) actually
# attaches to) and whether examples/unit-tests exist in this configuration
# are both detected from build.ninja/.ninja_log directly, not assumed, so
# this stays correct if the CMake wiring or MPI availability changes. The same
# goes for the device-bitcode and tester-HSACO steps (drawn as whichever of
# them the build actually ran, labeled with the real command) and for the
# critical path, which is computed from build.ninja's dependencies and the
# measured edge times rather than assumed.

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import textwrap

# ============================================================================
# .ninja_log parsing (shared by every section below)
# ============================================================================


def parse_ninja_log(path):
    """Dedup by output, keeping the most recent run of each edge. Drops the
    absolute-path alias add_custom_command() targets leave behind alongside
    the build-dir-relative path, so group/edge totals aren't double-counted.
    """
    latest = {}
    with open(path) as f:
        first = f.readline()
        if not first.startswith("# ninja log"):
            f.seek(0)
        for line in f:
            if not line.strip() or line.startswith("#"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 5:
                continue
            try:
                start_ms, end_ms = int(parts[0]), int(parts[1])
            except ValueError:
                continue
            output = parts[3]
            if os.path.isabs(output):
                continue
            latest[output] = (start_ms, end_ms)
    return latest


# ============================================================================
# §1. Per-component budget + slowest edges (was ninja_build_timing.py)
# ============================================================================

COMPONENT_PATTERNS = [
    (re.compile(r"tests/unit_tests/"), "tests/unit"),
    (re.compile(r"tests/functional_tests/"), "tests/functional"),
    (re.compile(r"tests/rocprofiler_register/"), "tests/rocprofiler_register"),
    (re.compile(r"(^|/)examples/"), "examples"),
    (re.compile(r"(^|/)tools/"), "tools"),
    (re.compile(r"src/gda/"), "src/gda"),
    (re.compile(r"src/reverse_offload/"), "src/reverse_offload"),
    (re.compile(r"src/ipc/"), "src/ipc"),
    (re.compile(r"src/sdma/"), "src/sdma"),
    (re.compile(r"src/net/"), "src/net"),
    (re.compile(r"src/host/"), "src/host"),
    (re.compile(r"src/containers/"), "src/containers"),
    (re.compile(r"src/memory/"), "src/memory"),
    (re.compile(r"src/sync/"), "src/sync"),
    (re.compile(r"src/bootstrap/"), "src/bootstrap"),
    (re.compile(r"src/memfabric/"), "src/memfabric"),
    (re.compile(r"src/device/"), "src/device"),
    (re.compile(r"CMakeFiles/rocshmem\.dir/"), "src/(top-level)"),
]


def classify_component(output):
    for pattern, group in COMPONENT_PATTERNS:
        if pattern.search(output):
            return group
    if output.endswith((".o", ".obj")):
        return "other-compile"
    return "link/other"


def component_report(edges, top=30):
    import collections

    durations = sorted(((e - s, out) for out, (s, e) in edges.items()), reverse=True)
    wall_start = min(s for s, _ in edges.values())
    wall_end = max(e for _, e in edges.values())

    totals, counts = collections.Counter(), collections.Counter()
    for dur, out in durations:
        group = classify_component(out)
        totals[group] += dur
        counts[group] += 1

    lines = [
        f"ninja-tracked wall time: {(wall_end - wall_start) / 1000:.1f}s over {len(edges)} edges",
        f"sum of all (deduped) edge durations: {sum(totals.values()) / 1000:.1f}s",
        "",
        f"{'component':<24}{'#edges':>8}{'cpu-sum(s)':>12}{'avg(s)':>9}",
    ]
    component_rows = []
    for group, total in totals.most_common():
        count = counts[group]
        lines.append(f"{group:<24}{count:>8}{total / 1000:>12.1f}{(total / count) / 1000:>9.2f}")
        component_rows.append((group, count, total / 1000, (total / count) / 1000))

    lines += ["", f"slowest {top} edges:"]
    slow_rows = []
    for dur, out in durations[:top]:
        lines.append(f"{dur / 1000:8.1f}s  {out}")
        slow_rows.append((dur / 1000, out))

    return "\n".join(lines), component_rows, slow_rows, wall_start, wall_end


# ============================================================================
# §2. -ftime-trace phase + template-instantiation summary (was
#     ftime_trace_summary.py)
# ============================================================================


def iter_trace_files(build_dir):
    for root, _dirs, files in os.walk(build_dir):
        for name in files:
            if name.endswith(".json"):
                yield os.path.join(root, name)


def load_trace(path):
    try:
        with open(path) as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict) or "traceEvents" not in data:
        return None
    return data["traceEvents"]


def ftime_trace_report(build_dir, top=30):
    import collections

    category_totals, category_counts = collections.Counter(), collections.Counter()
    detail_totals = collections.Counter()
    num_traces = 0

    for path in iter_trace_files(build_dir):
        events = load_trace(path)
        if events is None:
            continue
        num_traces += 1
        for ev in events:
            dur, name = ev.get("dur"), ev.get("name")
            if not dur or not name:
                continue
            category_totals[name] += dur
            category_counts[name] += 1
            if name in ("InstantiateFunction", "InstantiateClass", "ParseTemplate"):
                detail = ev.get("args", {}).get("detail")
                if detail:
                    detail_totals[(name, detail)] += dur

    if num_traces == 0:
        return None

    lines = [f"parsed {num_traces} time-trace file(s)", "",
             f"{'category':<30}{'#events':>10}{'sum(s)':>12}"]
    for name, total in category_totals.most_common(top):
        lines.append(f"{name:<30}{category_counts[name]:>10}{total / 1e6:>12.2f}")

    lines += ["", f"hottest instantiated symbols (summed across all TUs), top {top}:"]
    for (name, detail), total in detail_totals.most_common(top):
        lines.append(f"{total / 1e6:8.2f}s  [{name}] {detail}")

    phases = {
        "ExecuteCompiler": category_totals.get("Total ExecuteCompiler", 0) / 1e6,
        "Frontend": category_totals.get("Total Frontend", 0) / 1e6,
        "Source": category_totals.get("Total Source", 0) / 1e6,
        "Backend": category_totals.get("Total Backend", 0) / 1e6,
        "Optimizer": category_totals.get("Total Optimizer", 0) / 1e6,
    }
    top_instantiations = [(total / 1e6, detail) for (_name, detail), total in detail_totals.most_common(4)]

    return "\n".join(lines), num_traces, phases, top_instantiations


# ============================================================================
# §3. rocSHMEM-specific milestone detection (device bitcode / HSACO chain)
# ============================================================================

_TESTER = r"^tests/functional_tests/device_bitcode_tester_kernel_"

# Which of these steps exist depends on the DeviceBitcode.cmake /
# CMakeDeviceBitcodeTester.cmake version that produced the build, so the graph
# draws whichever are present (see BC_CHAIN / TESTER_CHAIN) instead of
# assuming one pipeline:
#   device library: per-source .bc -> llvm-link [-> _unopt.bc -> opt -O3]
#                   -> librocshmem_device_<arch>.bc
#   tester HSACO:   kernel .bc [-> llvm-link _unopt.bc] [-> opt _linked.bc]
#                   [-> .o] -> .hsaco
MILESTONE_PATTERNS = [
    ("bc_unopt_link", re.compile(r"^bitcode/[^/]+/librocshmem_device_.*_unopt\.bc$")),
    ("bc_out", re.compile(r"^librocshmem_device_[^/]+\.bc$")),
    ("kernel_compile", re.compile(_TESTER + r"[^/]+(?<!_unopt)(?<!_linked)\.bc$")),
    ("kernel_unopt_link", re.compile(_TESTER + r"[^/]+_unopt\.bc$")),
    ("kernel_opt", re.compile(_TESTER + r"[^/]+_linked\.bc$")),
    ("kernel_obj", re.compile(_TESTER + r"[^/]+\.o$")),
    ("hsaco", re.compile(_TESTER + r"[^/]+\.hsaco$")),
    ("host_archive", re.compile(r"^librocshmem\.a$")),
    ("functest_link", re.compile(r"^tests/functional_tests/rocshmem_functional_tests$")),
]

# (milestone, compact label) in build order; the compact label is used when
# build.ninja has no command for the step.
BC_CHAIN = [
    ("bc_unopt_link", "llvm-link -> _unopt.bc"),
    ("bc_out", "librocshmem_device_<arch>.bc"),
]
TESTER_CHAIN = [
    ("kernel_compile", "clang++ kernel compile"),
    ("kernel_unopt_link", "llvm-link kernel + library"),
    ("kernel_opt", "opt -O3 merged kernel + library"),
    ("kernel_obj", "clang -x ir -c codegen"),
    ("hsaco", "link -> .hsaco"),
]

TIMELINE_GROUP_PATTERNS = [
    ("bc_compiles", re.compile(r"^bitcode/[^/]+/(?!.*unopt).*\.bc$"), None),
    ("host_tus", re.compile(r"^CMakeFiles/rocshmem\.dir/"), None),
    # Not anchored to a single path segment: example targets can live in
    # subdirectories (e.g. examples/LL_MoE/ll_moe), and anchoring to
    # `examples/[^/]+$` silently dropped those from every count/total below.
    ("examples_links", re.compile(r"^examples/"), re.compile(r"\.o$")),
    ("other_links",
     re.compile(r"^(tools/|tests/unit_tests/rocshmem_unit_tests$|tests/rocprofiler_register/)"),
     re.compile(r"\.o$")),
    ("functest_sources",
     re.compile(r"^tests/functional_tests/CMakeFiles/rocshmem_functional_tests\.dir/"), None),
]


def find_milestones(edges):
    milestones = {}
    for name, pattern in MILESTONE_PATTERNS:
        matches = sorted(((s, e, out) for out, (s, e) in edges.items() if pattern.search(out)))
        if matches:
            s, e, out = matches[0]
            milestones[name] = (s, e, out)
    return milestones


def group_window(edges, include, exclude):
    starts, ends = [], []
    for out, (s, e) in edges.items():
        if not include.search(out):
            continue
        if exclude and exclude.search(out):
            continue
        starts.append(s)
        ends.append(e)
    if not starts:
        return None
    return min(starts), max(ends), len(starts), sum(e - s for s, e in zip(starts, ends))


def group_members(edges, include, exclude):
    """Like group_window, but returns the individual (output, duration_s)
    pairs sorted slowest-first -- for listing every target in a group inside
    one node label instead of just the aggregate.
    """
    members = [(out, (e - s) / 1000.0) for out, (s, e) in edges.items()
               if include.search(out) and not (exclude and exclude.search(out))]
    members.sort(key=lambda m: -m[1])
    return members


def short_target_name(out):
    """Strips the common group-path prefix off a ninja output so individual
    targets can be labeled by just their own name (keeping any subdirectory
    that distinguishes them, e.g. examples/LL_MoE/ll_moe -> LL_MoE/ll_moe).
    """
    for prefix in ("examples/", "tools/", "tests/unit_tests/", "tests/rocprofiler_register/"):
        if out.startswith(prefix):
            return out[len(prefix):]
    return os.path.basename(out)


def detect_hsaco_gate(build_ninja_path):
    """Figures out, from build.ninja itself, which target
    add_dependencies(${PROJECT_NAME}, device_bitcode_tester_hsacos) actually
    attached to -- rather than assuming it's still rocshmem_functional_tests,
    in case a future CMakeLists.txt change moves it.
    """
    if not os.path.exists(build_ninja_path):
        return None
    with open(build_ninja_path) as f:
        text = f.read()

    # A gated target shows up as several build.ninja outputs (the target itself,
    # its binary, CMake's cmake_object_order_depends_target_<X> phony that makes
    # its sources wait); normalize them all to <X>. Directory `all` phonies list
    # every ALL target and are not a gate.
    gated_targets = []
    for m in re.finditer(r"^build ([^:]+):(.*)$", text, re.MULTILINE):
        if not any(os.path.basename(tok) == "device_bitcode_tester_hsacos"
                   for tok in m.group(2).split()):
            continue
        for out in m.group(1).split():
            name = os.path.basename(out.replace("${cmake_ninja_workdir}", ""))
            name = name.replace("cmake_object_order_depends_target_", "")
            if out == "|" or name == "all" or "device_bitcode_tester" in name:
                continue
            if name == "librocshmem.a":
                name = "rocshmem"
            if name not in gated_targets:
                gated_targets.append(name)

    library_gated = "rocshmem" in gated_targets
    return {"gated_targets": gated_targets, "library_gated": library_gated}


def detect_examples_built(edges):
    return group_window(edges, TIMELINE_GROUP_PATTERNS[2][1], TIMELINE_GROUP_PATTERNS[2][2]) is not None


def detect_unit_tests_built(edges):
    return any(re.search(r"^tests/unit_tests/rocshmem_unit_tests$", out) for out in edges)


# ============================================================================
# §4. Chrome Trace Event Format export (interactive build-timeline.json,
#     replaces the old static Gantt build-timeline.svg). Open in
#     https://ui.perfetto.dev or chrome://tracing. Every ninja edge gets its
#     own slice (not hand-picked groups), so genuine zoom/pan makes
#     sub-second serial ops just as inspectable as multi-minute parallel
#     phases, and flow arrows connect each edge to the edges that consume
#     its output -- drawn straight from build.ninja's explicit
#     `build <out>: RULE <in...>` inputs, not inferred from timing overlap.
# ============================================================================


def read_stage_timings(timing_log):
    """Reads configure/install/total stage durations out of build_timing.log,
    if present. Supports two producers: a prior version of this tooling that
    hooked _common.sh directly and timed configure/build/install separately
    (`[timing] configure 4.97s` / `[timing] install 0.10s`), and the current
    scripts/analysis/build_time.sh, which wraps an unmodified build script
    from the outside and can only measure build (read back exactly from
    .ninja_log, not from here), a combined configure+install remainder
    (`[timing] configure+install (approx) 5.07s`, reported as configure_s
    with install_s left at 0 -- install is normally under a second anyway),
    and the whole wrapped invocation (`[timing] total 12.34s`, reported as
    total_s -- 0.0 if the log predates that line or wasn't produced by
    build_time.sh at all).
    """
    configure_s = install_s = total_s = 0.0
    if timing_log and os.path.exists(timing_log):
        with open(timing_log) as f:
            for line in f:
                m = re.match(r"\[timing\]\s+configure\s+([\d.]+)s", line)
                if m:
                    configure_s = float(m.group(1))
                m = re.match(r"\[timing\]\s+install\s+([\d.]+)s", line)
                if m:
                    install_s = float(m.group(1))
                m = re.match(r"\[timing\]\s+configure\+install \(approx\)\s+(-?[\d.]+)s", line)
                if m:
                    configure_s = max(float(m.group(1)), 0.0)
                m = re.match(r"\[timing\]\s+total\s+([\d.]+)s", line)
                if m:
                    total_s = float(m.group(1))
    return configure_s, install_s, total_s


def _assign_lanes(items):
    """Greedy interval scheduling: gives each (key, start, end) the lowest
    lane index whose previous occupant has already finished, so edges that
    really overlap in time land on separate Perfetto track rows instead of
    all stacking onto one.
    """
    import heapq

    lanes = []  # heap of (free_at, lane_idx)
    assignment = {}
    for key, start, end in sorted(items, key=lambda it: it[1]):
        if lanes and lanes[0][0] <= start:
            _free_at, lane_idx = heapq.heappop(lanes)
        else:
            lane_idx = len(lanes)
        assignment[key] = lane_idx
        heapq.heappush(lanes, (end, lane_idx))
    return assignment


def write_chrome_trace(edges, build_ninja_path, configure_s, install_s, wall_start, wall_end, out_path):
    """Emits one Chrome Trace Event Format JSON covering every ninja edge
    (one 'X' slice each, grouped into per-component process tracks via
    classify_component, packed into parallel-safe lanes via _assign_lanes),
    plus 's'/'f' flow events linking each edge to the edges whose explicit
    inputs (from build.ninja, via extract_ninja_inputs) it feeds -- real
    producer/consumer arrows, not an inferred ordering from timing overlap.
    Load the result at https://ui.perfetto.dev or chrome://tracing.
    """
    pid_of = {out: classify_component(out) for out in edges}
    pid_names = sorted(set(pid_of.values()))
    pid_index = {name: i + 1 for i, name in enumerate(pid_names)}  # pid 0 = build stages

    tid_of = {}
    for group in pid_names:
        members = [(out, s, e) for out, (s, e) in edges.items() if pid_of[out] == group]
        tid_of.update(_assign_lanes(members))

    inputs_map = extract_ninja_inputs(build_ninja_path, list(edges.keys()))

    def ts_us(ms):
        return int(configure_s * 1e6 + (ms - wall_start) * 1000)

    events = [{"ph": "M", "pid": 0, "name": "process_name", "args": {"name": "build stages"}}]
    for name in pid_names:
        events.append({"ph": "M", "pid": pid_index[name], "name": "process_name", "args": {"name": name}})

    if configure_s > 0:
        events.append({"ph": "X", "pid": 0, "tid": 0, "name": "configure",
                        "ts": 0, "dur": int(configure_s * 1e6), "cat": "stage"})

    for out, (s, e) in edges.items():
        pid, tid = pid_index[pid_of[out]], tid_of[out]
        events.append({
            "ph": "X", "pid": pid, "tid": tid, "name": out,
            "ts": ts_us(s), "dur": max(int((e - s) * 1000), 0),
            "cat": pid_of[out],
            "args": {"output": out, "duration_s": round((e - s) / 1000.0, 3)},
        })

    if install_s > 0:
        events.append({"ph": "X", "pid": 0, "tid": 1, "name": "install",
                        "ts": ts_us(wall_end), "dur": int(install_s * 1e6), "cat": "stage"})

    flow_id = 0
    for out, in_tokens in inputs_map.items():
        pid, tid, cs = pid_index[pid_of[out]], tid_of[out], ts_us(edges[out][0])
        for inp in in_tokens:
            if inp not in edges or inp == out:
                continue
            p_pid, p_tid = pid_index[pid_of[inp]], tid_of[inp]
            flow_id += 1
            events.append({"ph": "s", "id": flow_id, "pid": p_pid, "tid": p_tid,
                            "ts": ts_us(edges[inp][1]), "cat": "dep", "name": "feeds"})
            events.append({"ph": "f", "bp": "e", "id": flow_id, "pid": pid, "tid": tid,
                            "ts": cs, "cat": "dep", "name": "feeds"})

    with open(out_path, "w") as f:
        json.dump({"traceEvents": events, "displayTimeUnit": "ms"}, f)


# ============================================================================
# §5. Graphviz dependency graphs (full + compact), generated from the same
#     parsed edges/milestones instead of hand-maintained
# ============================================================================


def extract_ninja_commands(build_ninja_path, wanted_outputs):
    """Pulls the real `COMMAND = ...` line for each of `wanted_outputs` (an
    output path as it appears after `build `) straight out of build.ninja --
    the actual flags a build used, not a hand-maintained guess at them.
    """
    commands = {}
    remaining = set(wanted_outputs)
    if not remaining or not os.path.exists(build_ninja_path):
        return commands
    current_outputs = None
    with open(build_ninja_path) as f:
        for line in f:
            if line.startswith("build "):
                head = line[len("build "):].split(":", 1)[0].split("|", 1)[0]
                current_outputs = set(head.split())
            elif current_outputs and line.strip().startswith("COMMAND ="):
                hit = current_outputs & remaining
                if hit:
                    cmd = line.strip()[len("COMMAND = "):]
                    for out in hit:
                        commands[out] = cmd
                    remaining -= hit
                    if not remaining:
                        break
                current_outputs = None
    return commands


def extract_ninja_inputs(build_ninja_path, wanted_outputs):
    """Maps each of `wanted_outputs` to its explicit source input(s), read
    straight off the `build <out...>: RULE <in...> [| implicit] [|| order-only]`
    line -- the actual source file(s) ninja thinks that output is built from,
    so the dependency graph can show which sources feed each node (and where
    the same source feeds more than one node, e.g. a dual host+device compile).
    """
    inputs = {}
    remaining = set(wanted_outputs)
    if not remaining or not os.path.exists(build_ninja_path):
        return inputs
    with open(build_ninja_path) as f:
        for line in f:
            if not line.startswith("build "):
                continue
            content = line[len("build "):].rstrip("\n")
            outputs_part, sep, rest = content.partition(":")
            if not sep:
                continue
            outs = {tok for tok in outputs_part.split() if tok != "|"}
            hit = outs & remaining
            if not hit:
                continue
            rest = rest.strip().split(" || ", 1)[0].split(" | ", 1)[0]
            tokens = rest.split()[1:]  # drop the rule name, keep explicit inputs
            for out in hit:
                inputs[out] = tokens
            remaining -= hit
            if not remaining:
                break
    return inputs


def extract_ninja_deps(build_ninja_path, build_dir):
    """Maps every build output to *all* of its inputs (explicit, implicit `|`
    and order-only `||`), with phony targets kept as nodes so callers can
    resolve through them. Paths are normalized to the build-dir-relative form
    .ninja_log uses. Unlike extract_ninja_inputs this is about scheduling (what
    an edge waited for), not which sources it compiles.
    """
    deps, phony = {}, set()
    if not build_ninja_path or not os.path.exists(build_ninja_path):
        return deps, phony
    prefix = os.path.abspath(build_dir).rstrip("/") + "/"

    def norm(tok):
        tok = tok.replace("${cmake_ninja_workdir}", "").replace("$:", ":").replace("$ ", " ")
        return tok[len(prefix):] if tok.startswith(prefix) else tok

    with open(build_ninja_path) as f:
        for line in f:
            if not line.startswith("build "):
                continue
            content = line[len("build "):].rstrip("\n")
            outputs_part, sep, rest = content.partition(": ")
            if not sep:
                continue
            outs = [norm(t) for t in outputs_part.split() if t != "|"]
            tokens = rest.split()
            if not tokens:
                continue
            rule, ins = tokens[0], [norm(t) for t in tokens[1:] if t not in ("|", "||")]
            for out in outs:
                deps[out] = ins
                if rule == "phony":
                    phony.add(out)
    return deps, phony


def critical_path(edges, build_ninja_path, build_dir):
    """The chain of edges that actually determined the build's wall time:
    start from the edge that finished last and repeatedly step to the input it
    waited for longest (the dependency that finished latest), resolving phony
    targets through to the real edges behind them. Returns outputs in build
    order. Inputs finishing after the consumer started belong to a different
    ninja run (incremental build) and are ignored.
    """
    deps, phony = extract_ninja_deps(build_ninja_path, build_dir)
    if not deps:
        return []

    resolved = {}

    def real_inputs(out, stack=()):
        if out in resolved:
            return resolved[out]
        found = set()
        for inp in deps.get(out, []):
            if inp in edges and inp not in phony:
                found.add(inp)
            elif inp in deps and inp not in stack:
                found |= real_inputs(inp, stack + (out,))
        resolved[out] = found
        return found

    cur = max(edges, key=lambda o: edges[o][1])
    path = [cur]
    while True:
        start = edges[cur][0]
        cands = [d for d in real_inputs(cur) if d not in path and edges[d][1] <= start + 50]
        if not cands:
            break
        cur = max(cands, key=lambda d: edges[d][1])
        path.append(cur)
    return list(reversed(path))


def _main_command_segment(cmd):
    """CMake wraps custom commands as `cd <dir> && <cmd> [&& cmake -E ...]`
    (e.g. cmake_transform_depfile after a DEPFILE command), so the last `&&`
    segment is not necessarily the real tool; return the last segment that is
    neither a `cd` nor a `cmake -E` helper.
    """
    segments = [s.strip() for s in cmd.strip().split(" && ")]
    real = [s for s in segments
            if s and not s.startswith("cd ") and not re.match(r"^\S*cmake\s+-E\b", s)]
    return real[-1] if real else segments[-1]


def command_tool(cmd):
    """Basename of the executable a ninja COMMAND actually runs (clang++, opt,
    llvm-link, ld.lld, ...)."""
    seg = _main_command_segment(cmd) if cmd else ""
    return os.path.basename(seg.split()[0]) if seg else None


def simplify_command(cmd):
    """Turns a raw ninja COMMAND (leading `cd <dir> &&`, absolute paths,
    possibly dozens of same-extension inputs) into a short, readable,
    still-real flag summary suitable for a graph node label.
    """
    cmd = _main_command_segment(cmd)
    raw_tokens = cmd.split()
    tokens, skip_next = [], False
    for tok in raw_tokens:
        if skip_next:
            skip_next = False
            continue
        if tok in ("-isystem", "-I", "-L"):
            skip_next = True  # path is the next token
            continue
        if re.match(r"^-(I|isystem|L)/", tok):
            continue  # path baked into the flag (absolute, machine-local)
        tokens.append(os.path.basename(tok) if tok.startswith("/") else tok)
    out, i = [], 0
    while i < len(tokens):
        tok = tokens[i]
        if not tok.startswith("-") and "." in tok:
            ext = tok.rsplit(".", 1)[-1]
            j = i
            while j < len(tokens) and not tokens[j].startswith("-") and tokens[j].endswith(f".{ext}"):
                j += 1
            if j - i >= 4:
                out.append(f"<{j - i} x *.{ext} inputs>")
                i = j
                continue
        out.append(tok)
        i += 1
    return " ".join(out)


def read_build_config_summary(build_dir):
    """Short GPU_TARGETS/backend-flags summary read from CMakeCache.txt, for
    the cmake-configure node -- avoids hand-copying this into the graph.
    """
    cache_path = os.path.join(build_dir, "CMakeCache.txt")
    if not os.path.exists(cache_path):
        return None
    wanted = ("GPU_TARGETS", "USE_IPC", "USE_RO", "USE_GDA", "USE_THREADS",
              "BUILD_EXAMPLES", "BUILD_UNIT_TESTS", "USE_ROCPROFILER_REGISTER")
    values = {}
    with open(cache_path) as f:
        for line in f:
            if line.startswith("//") or ":" not in line or "=" not in line:
                continue
            name, rest = line.split(":", 1)
            if name not in wanted:
                continue
            _, _, value = rest.partition("=")
            values[name] = value.strip()
    if not values:
        return None
    parts = []
    if "GPU_TARGETS" in values:
        parts.append(f"GPU_TARGETS={values['GPU_TARGETS']}")
    backends_on = [name[len('USE_'):] for name in ("USE_IPC", "USE_RO", "USE_GDA", "USE_THREADS")
                   if values.get(name) == "ON"]
    if backends_on:
        parts.append(f"backends: {','.join(backends_on)}")
    extras_off = [name for name in ("BUILD_EXAMPLES", "BUILD_UNIT_TESTS", "USE_ROCPROFILER_REGISTER")
                  if values.get(name) == "OFF"]
    if extras_off:
        parts.append(f"off: {','.join(extras_off)}")
    return "\n".join(parts) if parts else None


def wrap_label(text, width=55):
    """Word-wraps each existing line of a node label independently, so a long
    single-line command (real flags pulled from build.ninja) doesn't blow up
    the box -- without disturbing labels that already chose their own line
    breaks.
    """
    out_lines = []
    for line in text.split("\n"):
        out_lines.extend(textwrap.wrap(line, width=width, break_long_words=False,
                                        break_on_hyphens=False) or [""])
    return "\n".join(out_lines)


def _circle(name, label, color="#f08c00", width=0.55, fontsize=8, penwidth=1.5):
    return (f'  t_{name} [label="{label}", shape=circle, fixedsize=true, width={width}, '
            f'height={width}, fontsize={fontsize}, fillcolor="#fff9db", color="{color}", '
            f'penwidth={penwidth}];\n'
            f'  {name} -> t_{name} [style=dashed, arrowhead=none, color="{color}", '
            f'constraint=false, weight=0];\n'
            f'  {{rank=same; {name}; t_{name};}}\n')


def _node(name, label, fillcolor, style="rounded,filled", color=None, penwidth=None, shape="box"):
    attrs = [f'label="{wrap_label(label)}"', f'style="{style}"', f'fillcolor="{fillcolor}"']
    if color:
        attrs.append(f'color={color}' if not color.startswith("#") else f'color="{color}"')
    if penwidth:
        attrs.append(f'penwidth={penwidth}')
    if shape != "box":
        attrs.append(f'shape={shape}')
    return f'  {name} [{", ".join(attrs)}];\n'


def _legend(fs):
    """A horizontal color-key strip (rank=same + invisible chaining edges, so
    it lays out as one row regardless of where the rest of the graph grows).
    """
    entries = [
        ("leg_config", "configure / source", "#cfe2ff", "rounded,filled", None, None, "box"),
        ("leg_parallel", "parallel compile (TUs)", "#b2f2bb", "rounded,filled", None, None, "box"),
        ("leg_serial", "serial custom step\n(clang/opt/llvm-link/lld)", "#ffd8a8", "rounded,filled", None, None, "box"),
        ("leg_bottleneck", "on the critical path\n(red border / red arrow)",
         "#ffd8a8", "rounded,filled", "red", 2, "box"),
        ("leg_link", "whole-program\n-fgpu-rdc link", "#ffa8a8", "rounded,filled", None, None, "box"),
        ("leg_artifact", "artifact / target / install\n(dashed, no duration of its own)",
         "#e9ecef", "rounded,filled,dashed", None, None, "box"),
        ("leg_gate", "cross-target\ndependency gate", "#fff3bf", "filled,dashed", "#f08c00", 2, "note"),
        ("leg_done", "final build outcome", "#d0bfff", "rounded,filled", None, None, "doubleoctagon"),
    ]
    lines = ["  subgraph cluster_legend {\n", f'    label="Legend"; style=dashed; fontsize={fs}; rank=same;\n']
    for name, label, fill, style, color, pw, shape in entries:
        lines.append("  " + _node(name, label, fill, style=style, color=color, penwidth=pw, shape=shape))
    lines.append('    leg_duration [label="measured\\nduration (s)", shape=circle, fixedsize=false, '
                  'width=0.7, height=0.7, fontsize=7, fillcolor="#fff9db", color="#f08c00", penwidth=1.5];\n')
    chain = " -> ".join(name for name, *_ in entries) + " -> leg_duration"
    lines.append(f"    {chain} [style=invis];\n")
    lines.append("  }\n")
    return "".join(lines)


def generate_dot_graphs(edges, milestones, gate_info, examples_built, unit_tests_built,
                         configure_s, install_s, wall_start, wall_end, out_full, out_compact,
                         build_ninja_path=None, build_dir=None, crit_path=None):
    wall_total = (wall_end - wall_start) / 1000.0

    bc_members = [out for out in edges if TIMELINE_GROUP_PATTERNS[0][1].search(out)]
    bc_longest_out = max(bc_members, key=lambda o: edges[o][1] - edges[o][0]) if bc_members else None
    chain_names = [n for n, _ in BC_CHAIN + TESTER_CHAIN]
    wanted_outputs = {milestones[n][2] for n in chain_names if n in milestones}
    if bc_longest_out:
        wanted_outputs.add(bc_longest_out)
    raw_cmds = extract_ninja_commands(build_ninja_path, wanted_outputs) if build_ninja_path else {}
    real_cmds = {out: simplify_command(cmd) for out, cmd in raw_cmds.items()}

    def real_cmd(name):
        return real_cmds.get(milestones[name][2]) if name in milestones else None

    def step_label(name, fallback):
        """Compact label: '<tool> -> <output>' from the real command, so it
        names whatever tool this build's CMake actually ran for the step."""
        out = milestones[name][2]
        tool = command_tool(raw_cmds.get(out))
        return f"{tool} -> {os.path.basename(out)}" if tool else fallback

    # Red = on the critical path (the dependency chain that set the wall time).
    crit = set(crit_path or [])

    def hot(*outs):
        return any(o in crit for o in outs)

    def ms_hot(name):
        return name in milestones and milestones[name][2] in crit

    def group_hot(idx):
        inc, exc = TIMELINE_GROUP_PATTERNS[idx][1], TIMELINE_GROUP_PATTERNS[idx][2]
        return hot(*(o for o in edges if inc.search(o) and not (exc and exc.search(o))))

    def arrow(a, b, a_hot, b_hot, extra=""):
        style = ' [color=red, penwidth=2' + (f", {extra}" if extra else "") + ']' if a_hot and b_hot \
            else (f" [{extra}]" if extra else "")
        return f"  {a} -> {b}{style};\n"

    def step_nodes(name, label, fill="#ffd8a8"):
        """Box + duration circle for one serial step, red when on the critical path."""
        s, e = t(name)
        is_hot = ms_hot(name)
        color = "red" if is_hot else "#f08c00"
        return [
            _node(name, f"{label}\nt={s:.1f}s -> {e:.1f}s", fill,
                  color=color, penwidth=2 if is_hot else None),
            _circle(name, f"{dur(name):.1f}s", color=color, width=0.6 if is_hot else 0.45,
                    fontsize=9 if is_hot else 7, penwidth=2 if is_hot else 1.5),
        ]

    config_summary = read_build_config_summary(build_dir) if build_dir else None

    host_component_breakdown = None
    if build_dir:
        host_outs = [out for out in edges if TIMELINE_GROUP_PATTERNS[1][1].search(out)]
        if host_outs:
            import collections
            counts = collections.Counter(classify_component(out) for out in host_outs)
            host_component_breakdown = ", ".join(f"{g}:{c}" for g, c in counts.most_common())

    # Source-file traceability: which .cpp/.hip actually feeds each parallel-compile
    # group, and where the *same* source feeds more than one group (e.g. a source
    # compiled once to device bitcode and once to a host object isn't a bug -- it's
    # how -fgpu-rdc dual host+device compilation works -- but it's exactly the kind
    # of thing that's invisible without seeing the source lists side by side).
    source_groups = {}
    if build_ninja_path:
        group_outs = {
            "bc_sources": {out for out in edges if TIMELINE_GROUP_PATTERNS[0][1].search(out)},
            "host_sources": {out for out in edges if TIMELINE_GROUP_PATTERNS[1][1].search(out)},
            "functest_sources": {out for out in edges if TIMELINE_GROUP_PATTERNS[4][1].search(out)},
        }
        all_outs = set().union(*group_outs.values())
        src_inputs = extract_ninja_inputs(build_ninja_path, all_outs)

        def sources_of(group):
            names = set()
            for out in group_outs[group]:
                for inp in src_inputs.get(out, []):
                    names.add(os.path.basename(inp))
            return names

        source_groups = {name: sources_of(name) for name in group_outs}

    def shared_sources_note(group_name):
        """"shares N files with <other group>" for every other group that overlaps --
        the signal that a source is intentionally dual-compiled (or, if that's
        unexpected, worth a second look).
        """
        mine = source_groups.get(group_name)
        if not mine:
            return None
        notes = []
        for other, files in source_groups.items():
            if other == group_name:
                continue
            shared = mine & files
            if shared:
                notes.append(f"shares {len(shared)} file(s) with {other}")
        return "; ".join(notes) if notes else None

    def dur(name):
        s, e, _ = milestones[name]
        return (e - s) / 1000.0

    def t(name):
        s, e, _ = milestones[name]
        return (s - wall_start) / 1000.0, (e - wall_start) / 1000.0

    host_group = group_window(edges, TIMELINE_GROUP_PATTERNS[1][1], TIMELINE_GROUP_PATTERNS[1][2])
    bc_group = group_window(edges, TIMELINE_GROUP_PATTERNS[0][1], TIMELINE_GROUP_PATTERNS[0][2])
    ex_group = group_window(edges, TIMELINE_GROUP_PATTERNS[2][1], TIMELINE_GROUP_PATTERNS[2][2])
    other_group = group_window(edges, TIMELINE_GROUP_PATTERNS[3][1], TIMELINE_GROUP_PATTERNS[3][2])
    ft_group = group_window(edges, TIMELINE_GROUP_PATTERNS[4][1], TIMELINE_GROUP_PATTERNS[4][2])
    ex_members = group_members(edges, TIMELINE_GROUP_PATTERNS[2][1], TIMELINE_GROUP_PATTERNS[2][2])
    other_members = group_members(edges, TIMELINE_GROUP_PATTERNS[3][1], TIMELINE_GROUP_PATTERNS[3][2])

    gated_note = (
        f"gates: {', '.join(gate_info['gated_targets'])}" if gate_info and gate_info["gated_targets"]
        else "no device_bitcode_tester_hsacos dependency found"
    )
    gates_library = bool(gate_info and gate_info["library_gated"])

    for compact, out_path in [(False, out_full), (True, out_compact)]:
        lines = []
        lines.append(f"// rocSHMEM build dependency graph{' (compact)' if compact else ''}")
        lines.append("// Auto-generated by scripts/analysis/build_time_report.py from build/.ninja_log")
        lines.append("// and build/build.ninja -- do not hand-edit, re-run the script instead.")
        lines.append(f"// HSACO-chain add_dependencies() {gated_note}"
                      f"{' (THIS GATES THE LIBRARY ITSELF)' if gates_library else ''}.")
        if not examples_built:
            lines.append("// examples/* not present in build.ninja this run (commonly: no MPI found).")
        if not unit_tests_built:
            lines.append("// rocshmem_unit_tests not present in build.ninja this run (commonly: no MPI found).")
        lines.append("")
        lines.append(f'digraph rocshmem_build{"_compact" if compact else ""} {{')
        lines.append("  rankdir=TB; fontname=\"Helvetica\"; labelloc=\"t\";")
        fs = 10 if compact else 11
        lines.append(f'  label=<<B>rocSHMEM build dependency graph{" (compact)" if compact else ""}</B>'
                      f'<BR/><FONT POINT-SIZE="{fs-1}">wall {wall_total:.1f}s -- generated from .ninja_log</FONT>>;')
        lines.append(f'  node [shape=box, style="rounded,filled", fontname="Helvetica", '
                      f'fontsize={fs}, margin="0.12,0.06"];')
        lines.append('  edge [fontname="Helvetica", fontsize=8, color="#555555"];')
        lines.append("")

        lines.append(_legend(fs - 1))
        lines.append("")

        # configure
        configure_label = "cmake configure"
        if not compact and config_summary:
            configure_label += f"\n{config_summary}"
        lines.append(_node("cmake_configure", configure_label, "#cfe2ff"))
        lines.append(_circle("cmake_configure", f"{configure_s:.2f}s"))

        # device bitcode library
        bc_steps = [(n, lbl) for n, lbl in BC_CHAIN if n in milestones]
        if bc_group and "bc_out" in milestones:
            bc_sources_label = f"BITCODE_SOURCES ({bc_group[2]} files)"
            if not compact and source_groups.get("bc_sources"):
                bc_sources_label += "\n" + ", ".join(sorted(source_groups["bc_sources"]))
            note = shared_sources_note("bc_sources")
            if not compact and note:
                bc_sources_label += f"\n({note})"
            lines.append(_node("bc_sources", bc_sources_label,
                                "#cfe2ff", style="rounded,filled,dashed"))
            bc_cmd = raw_cmds.get(bc_longest_out, "")
            no_passes = "-disable-llvm-passes" in bc_cmd
            if compact:
                compile_label = ("clang++ per-source bitcode compile\n"
                                 + ("(LLVM passes disabled)" if no_passes else "(-O3, in parallel)"))
            else:
                opt_flag = re.search(r"\s(-O\d)\b", bc_cmd)
                compile_label = ("clang++ -x hip --cuda-device-only -emit-llvm -fgpu-rdc "
                                 f"{opt_flag.group(1) if opt_flag else ''}"
                                 + (" -Xclang -disable-llvm-passes" if no_passes else "")
                                 + "\n(per-source .bc, parallel)")
            bc_compile_hot = group_hot(0)
            lines.append(_node("bc_compile", compile_label, "#b2f2bb",
                                color="red" if bc_compile_hot else None,
                                penwidth=2 if bc_compile_hot else None))
            longest_bc = (edges[bc_longest_out][1] - edges[bc_longest_out][0]) / 1000.0
            lines.append(_circle("bc_compile", f"longest\n{longest_bc:.1f}s",
                                  color="red" if bc_compile_hot else "#f08c00"))
            for name, fallback in bc_steps:
                label = step_label(name, fallback) if compact else (real_cmd(name) or fallback)
                lines += step_nodes(name, label)
            lines.append(_node("bc_target", "rocshmem_device_bitcode (ALL)", "#e9ecef",
                                style="rounded,filled,dashed"))
            lines.append("  cmake_configure -> bc_sources;\n")
            lines.append("  bc_sources -> bc_compile;\n")
            prev, prev_hot = "bc_compile", bc_compile_hot
            for name, _ in bc_steps:
                lines.append(arrow(prev, name, prev_hot, ms_hot(name)))
                prev, prev_hot = name, ms_hot(name)
            lines.append(f"  {prev} -> bc_target;\n")

        # host library
        if host_group:
            s0, e0, n, cpu = host_group
            host_label = f"{n} host/device TU compiles\nparallel"
            if not compact and host_component_breakdown:
                host_label += f"\n{host_component_breakdown}"
            note = shared_sources_note("host_sources")
            if not compact and note:
                host_label += f"\n({note})"
            host_hot = group_hot(1)
            lines.append(_node("host_sources", host_label, "#b2f2bb",
                                color="red" if host_hot else None, penwidth=2 if host_hot else None))
            lines.append(_circle("host_sources", f"{cpu/1000:.1f}s\ncpu-sum", width=0.6))
            lines.append(_node("host_archive", "librocshmem.a (-fgpu-rdc PUBLIC)", "#e9ecef",
                                style="rounded,filled,dashed"))
            lines += ["  cmake_configure -> host_sources;\n",
                      arrow("host_sources", "host_archive", host_hot, ms_hot("host_archive"))]

        has_gate = bool(gate_info and gate_info["gated_targets"])
        # The gate is on the critical path when the path runs through the HSACO
        # and keeps going (something downstream of the gate waited for it).
        hsaco_out = milestones["hsaco"][2] if "hsaco" in milestones else None
        gate_hot = bool(has_gate and crit_path and hsaco_out in crit and crit_path[-1] != hsaco_out)
        if has_gate:
            lines.append(_node("project_dep_hack",
                                f"add_dependencies(${{PROJECT_NAME}}, device_bitcode_tester_hsacos)\n{gated_note}",
                                "#fff3bf", style="filled,dashed", color="red" if gate_hot else "#f08c00",
                                penwidth=2, shape="note"))

        # device_bitcode_tester HSACO chain (whichever steps this build has)
        t_steps = [(n, lbl) for n, lbl in TESTER_CHAIN if n in milestones]
        has_hsaco_chain = "kernel_compile" in milestones and "hsaco" in milestones
        if has_hsaco_chain:
            chain_s = milestones["kernel_compile"][0]
            chain_e = milestones["hsaco"][1]
            chain_dur = (chain_e - chain_s) / 1000.0
            chain_hot = any(ms_hot(n) for n, _ in t_steps)
            lines.append(f"  subgraph cluster_hsaco {{\n"
                          f'    label="device_bitcode_tester_hsacos ({len(t_steps)} steps, '
                          f'{chain_dur:.1f}s end to end)";\n'
                          f'    style="filled,dashed"; fillcolor="#fff5f5"; '
                          f'color={"red" if chain_hot else "#f08c00"}; fontsize={fs};\n')
            lines.append(_node("kernel_hip", "device_bitcode_tester_kernel.hip", "#cfe2ff",
                                style="rounded,filled,dashed"))
            for name, fallback in t_steps:
                label = step_label(name, fallback) if compact else (real_cmd(name) or fallback)
                lines += step_nodes(name, label,
                                    fill="#b2f2bb" if name == "kernel_compile" else "#ffd8a8")
            lines.append(_node("hsaco_target", "device_bitcode_tester_hsacos (ALL)", "#e9ecef",
                                style="rounded,filled,dashed"))
            lines.append("  }\n")
            lines.append(f"  kernel_hip -> {t_steps[0][0]};\n")
            for (a, _), (b, _) in zip(t_steps, t_steps[1:]):
                lines.append(arrow(a, b, ms_hot(a), ms_hot(b)))
            lines.append(arrow("hsaco", "hsaco_target", ms_hot("hsaco"), gate_hot))
            # The library .bc feeds the first tester step after the kernel compile
            # (llvm-link in older pipelines, the HSACO link itself in newer ones).
            if "bc_out" in milestones and len(t_steps) > 1:
                consumer = t_steps[1][0]
                lines.append(arrow("bc_out", consumer, ms_hot("bc_out"), ms_hot(consumer),
                                   'label="  librocshmem_device.bc"'))
            if has_gate:
                lines.append(arrow("hsaco_target", "project_dep_hack", gate_hot, gate_hot))

        # examples (when present)
        if ex_group:
            s0, e0, n, cpu = ex_group
            lines.append(f"  subgraph cluster_examples {{\n"
                          f'    label="examples -- depend on librocshmem.a only'
                          f'{"\n(NOT gated by HSACO chain)" if not gates_library else ""}";\n'
                          f'    fillcolor="#f8f9fa"; style=filled; fontsize={fs};\n')
            ex_label = f"{n} targets (examples/*)"
            if not compact:
                ex_label += "\n" + "\n".join(f"{short_target_name(o)}: {d:.1f}s" for o, d in ex_members)
            ex_hot = group_hot(2)
            lines.append(_node("examples_link", ex_label, "#ffa8a8",
                                color="red" if ex_hot else None, penwidth=2 if ex_hot else None))
            lines.append(_circle("examples_link", f"{cpu/1000:.1f}s\ncpu total",
                                  color="red" if ex_hot else "#f08c00", width=0.7))
            lines.append("  }\n")
            if "host_archive" in [n for n in ["host_archive"] if host_group]:
                lines.append(arrow("host_archive", "examples_link", ms_hot("host_archive"), group_hot(2)))

        # other independent links (tools / rocprofiler-register / unit-tests, when present)
        if other_group:
            s0, e0, n, cpu = other_group
            lines.append(f"  subgraph cluster_consumers {{\n"
                          f'    label="independent links -- depend on librocshmem.a only'
                          f'{"\n(NOT gated by HSACO chain)" if not gates_library else ""}";\n'
                          f'    fillcolor="#f8f9fa"; style=filled; fontsize={fs};\n')
            other_label = "{} targets (tools/unit-tests/\nrocprofiler-register)".format(n)
            if not compact:
                other_label += "\n" + "\n".join(f"{short_target_name(o)}: {d:.1f}s" for o, d in other_members)
            other_hot = group_hot(3)
            lines.append(_node("other_links", other_label, "#ffa8a8",
                                color="red" if other_hot else None, penwidth=2 if other_hot else None))
            lines.append(_circle("other_links", f"{cpu/1000:.1f}s\ncpu total",
                                  color="red" if other_hot else "#f08c00", width=0.7))
            lines.append("  }\n")
            if "host_archive" in [n for n in ["host_archive"] if host_group]:
                lines.append(arrow("host_archive", "other_links", ms_hot("host_archive"), group_hot(3)))
        if not examples_built or not unit_tests_built:
            missing = []
            if not examples_built:
                missing.append("examples/*")
            if not unit_tests_built:
                missing.append("rocshmem_unit_tests")
            lines.append(_node("not_built", f"NOT BUILT this run:\n{', '.join(missing)}\n(commonly: no MPI found)",
                                "#e9ecef", style="rounded,filled,dashed", color="#adb5bd"))
            if "host_archive" in [n for n in ["host_archive"] if host_group]:
                lines.append('  host_archive -> not_built [style=dashed, color="#adb5bd"];\n')

        # functional tests
        functest_gated = bool(gate_info and "rocshmem_functional_tests" in gate_info["gated_targets"])
        ft_src_hot = group_hot(4)
        if ft_group or "functest_link" in milestones:
            lines.append(f"  subgraph cluster_functest {{\n"
                          f'    label="rocshmem_functional_tests'
                          f'{" -- gated by device_bitcode_tester_hsacos" if functest_gated else ""}";\n'
                          f'    style="filled,dashed"; fillcolor="#fff5f5"; color=red; fontsize={fs};\n')
            if ft_group:
                s0, e0, n, cpu = ft_group
                functest_label = f"{n} functional-test source compiles\nparallel"
                note = shared_sources_note("functest_sources")
                if not compact and note:
                    functest_label += f"\n({note})"
                lines.append(_node("functest_sources", functest_label, "#b2f2bb",
                                    color="red" if ft_src_hot else None,
                                    penwidth=2 if ft_src_hot else None))
                longest = max((e - s) for out, (s, e) in edges.items()
                              if TIMELINE_GROUP_PATTERNS[4][1].search(out)) / 1000.0
                lines.append(_circle("functest_sources", f"{cpu/1000:.1f}s cpu\nlongest {longest:.1f}s", width=0.7))
            if "functest_link" in milestones:
                s, e = t("functest_link")
                lines.append(_node("functest_link",
                                    "rocshmem_functional_tests (link)" if compact else
                                    f"rocshmem_functional_tests (link)\nwhole-program -fgpu-rdc device LTO\n"
                                    f"t={s:.1f}s -> {e:.1f}s",
                                    "#ffa8a8", color="red" if ms_hot("functest_link") else None,
                                    penwidth=2 if ms_hot("functest_link") else None))
                lines.append(_circle("functest_link", f"{dur('functest_link'):.1f}s",
                                      color="red" if ms_hot("functest_link") else "#f08c00",
                                      width=0.65, fontsize=9, penwidth=2))
            lines.append("  }\n")
            if ft_group and functest_gated:
                lines.append(arrow("project_dep_hack", "functest_sources", gate_hot, ft_src_hot))
            if ft_group and "functest_link" in milestones:
                lines.append(arrow("functest_sources", "functest_link", group_hot(4), ms_hot("functest_link")))
            lines.append('  hsaco_target -> functest_link [style=dashed, label="  HSACO used at runtime"];\n'
                          if "functest_link" in milestones and has_hsaco_chain else "")

        # final outcome
        lines.append(_node("build_done", f"ninja build complete\nwall {wall_total:.1f}s", "#d0bfff",
                            shape="doubleoctagon"))
        lines.append(_circle("build_done", f"{wall_total:.1f}s\nwall", color="#7048e8", width=0.65, penwidth=2))
        for target in ["functest_link", "other_links", "examples_link", "bc_target", "hsaco_target"]:
            if any(f"{target} [" in l for l in lines):
                lines.append(f"  {target} -> build_done;\n")
        lines.append(_node("install_step", "cmake --install", "#e9ecef"))
        lines.append(_circle("install_step", f"{install_s:.2f}s", color="#868e96", width=0.45, fontsize=7))
        lines.append("  build_done -> install_step;\n")

        lines.append("}\n")
        with open(out_path, "w") as f:
            f.write("".join(l if l.endswith("\n") else l + "\n" for l in lines))


def format_critical_path(edges, path, wall_start):
    """Text table of the critical path: start/end relative to the first edge."""
    if not path:
        return "critical path: unavailable (no build.ninja next to .ninja_log)"
    total = sum(edges[o][1] - edges[o][0] for o in path) / 1000.0
    lines = [f"critical path ({len(path)} edges, {total:.1f}s of busy time):"]
    for o in path:
        s, e = edges[o]
        lines.append(f"  {(s - wall_start) / 1000:7.1f}s -> {(e - wall_start) / 1000:7.1f}s "
                     f"({(e - s) / 1000:6.1f}s)  {o}")
    return "\n".join(lines)


def run_dot(dot_path, svg_path, png_path=None):
    dot_bin = shutil.which("dot")
    if not dot_bin:
        print(f"warning: `dot` not found on PATH, skipping render of {dot_path}", file=sys.stderr)
        return False
    subprocess.run([dot_bin, "-Tsvg", dot_path, "-o", svg_path], check=True)
    if png_path:
        subprocess.run([dot_bin, "-Tpng", dot_path, "-o", png_path], check=True)
    return True


# ============================================================================
# §6. Markdown report
# ============================================================================


def write_markdown_report(path, component_rows, slow_rows, wall_start, wall_end, edges,
                           configure_s, build_s, install_s, ftime_result, gate_info,
                           examples_built, unit_tests_built, docs_rel_dir, crit_path=None):
    wall_total = (wall_end - wall_start) / 1000.0
    total_cpu = sum(r[2] for r in component_rows)
    top10 = slow_rows[:10]
    top10_sum = sum(d for d, _ in top10)

    mpi_note = ""
    if not examples_built or not unit_tests_built:
        mpi_note = (
            "\n**This build has no `examples/*` and/or no `rocshmem_unit_tests`** "
            "(absent from `build.ninja` entirely) -- commonly because external MPI "
            "wasn't found (`BUILD_UNIT_TESTS`/`BUILD_EXAMPLES` are force-disabled by "
            "`CMakeLists.txt` when `MPI_FOUND` is false, regardless of their cache "
            "value). Check `build/CMakeCache.txt` for `MPI_CXX_COMPILER` if that's "
            "unexpected.\n"
        )

    gate_note = (
        f"`add_dependencies(${{PROJECT_NAME}}, device_bitcode_tester_hsacos)` "
        f"(in `tests/functional_tests/CMakeDeviceBitcodeTester.cmake`) currently gates: "
        f"**{', '.join(gate_info['gated_targets']) if gate_info and gate_info['gated_targets'] else 'nothing found'}**"
        + (" -- this includes the main library, so it blocks every downstream link."
           if gate_info and gate_info["library_gated"] else
           " -- not the main library, so other link targets are unaffected by this chain.")
    )

    lines = []
    lines.append("# rocSHMEM build-time analysis")
    lines.append("")
    lines.append("Generated by `scripts/analysis/build_time_report.py` from this build's "
                  "`build/.ninja_log`, `build/build_timing.log`, `build/build.ninja`, "
                  "and (if present) `-ftime-trace` JSON output. Re-run the script after "
                  "any new build to refresh this report and the dependency graphs/timeline "
                  f"under `{docs_rel_dir}/`.")
    lines.append(mpi_note)
    lines.append("## Summary")
    lines.append("")
    lines.append("```")
    lines.append(f"configure: {configure_s:>8.2f}s")
    lines.append(f"build:     {build_s:>8.2f}s")
    lines.append(f"install:   {install_s:>8.2f}s")
    lines.append("-" * 21)
    lines.append(f"total:     {configure_s + build_s + install_s:>8.2f}s")
    lines.append("")
    lines.append(f"ninja-tracked wall time: {wall_total:.1f}s over {len(edges)} edges")
    lines.append(f"sum of all (deduped) edge durations: {total_cpu:.1f}s "
                 f"-> realized parallelism ~{total_cpu/wall_total:.1f}x")
    lines.append("```")
    lines.append("")
    lines.append(f"{gate_note}")
    lines.append("")

    lines.append("## Critical path")
    lines.append("")
    lines.append("The dependency chain that set the build's wall time: starting from the "
                  "last edge to finish, each step is the input that edge waited on longest "
                  "(all explicit, implicit and order-only inputs from `build.ninja`, through "
                  "phony targets). Shortening anything off this chain does not shorten the "
                  "build. Drawn with red borders/arrows in the dependency graphs.")
    lines.append("")
    if crit_path:
        lines.append("| start | end | duration | edge |")
        lines.append("| ---: | ---: | ---: | --- |")
        for o in crit_path:
            s, e = edges[o]
            lines.append(f"| {(s - wall_start) / 1000:.1f}s | {(e - wall_start) / 1000:.1f}s | "
                          f"{(e - s) / 1000:.1f}s | `{o}` |")
    else:
        lines.append("_Unavailable: no `build.ninja` found next to `.ninja_log`._")
    lines.append("")

    lines.append("## Per-component time budget")
    lines.append("")
    lines.append("| component | #edges | cpu-sum (s) | avg (s) |")
    lines.append("| --- | ---: | ---: | ---: |")
    for group, count, total, avg in component_rows:
        lines.append(f"| {group} | {count} | {total:.1f} | {avg:.2f} |")
    lines.append("")

    lines.append("## Slowest individual build edges")
    lines.append("")
    lines.append("| time | edge |")
    lines.append("| ---: | --- |")
    for dur, out in slow_rows[:16]:
        lines.append(f"| {dur:.1f}s | `{out}` |")
    lines.append("")
    lines.append(f"**The top 10 edges account for ~{top10_sum:.1f} of the {total_cpu:.1f} "
                 f"total cpu-seconds ({top10_sum/total_cpu*100:.0f}%).**")
    lines.append("")

    if ftime_result:
        _, num_traces, phases, top_instantiations = ftime_result
        lines.append("## `-ftime-trace` phase breakdown")
        lines.append("")
        lines.append(f"{num_traces} time-trace JSON file(s) captured.")
        lines.append("")
        lines.append("| phase | sum (s) |")
        lines.append("| --- | ---: |")
        for phase, val in phases.items():
            lines.append(f"| {phase} | {val:.1f}s |")
        lines.append("")
        if top_instantiations:
            lines.append("Top template instantiations (summed across every TU that instantiates "
                          "them -- note `-ftime-trace` durations are inclusive of nested spans, so "
                          "this table is not additive on top of the phase totals above):")
            lines.append("")
            for dur, detail in top_instantiations:
                short = detail if len(detail) < 160 else detail[:157] + "..."
                lines.append(f"- {dur:.1f}s  `{short}`")
            lines.append("")
    else:
        lines.append("## `-ftime-trace` phase breakdown")
        lines.append("")
        lines.append("No `-ftime-trace` JSON found under the build directory -- configure with "
                      "`-DROCSHMEM_BUILD_TIME_TRACE=ON` and rebuild to get this section.")
        lines.append("")

    lines.append("## Dependency graph and timeline")
    lines.append("")
    lines.append(f"`{docs_rel_dir}/` has the Graphviz dependency graph "
                  "(`build-dependency-graph.dot`, full compiler-flag detail; "
                  "`build-dependency-graph-compact.dot`, trimmed) and an interactive "
                  "`build-timeline.json` (Chrome Trace Event Format), all regenerated by "
                  "this script from this run's data. The trace has one slice per ninja "
                  "edge, grouped into per-component tracks, with flow arrows connecting "
                  "each edge to the edges that consume its output -- zoom in freely, "
                  "sub-second serial steps are just as inspectable as multi-minute "
                  "parallel phases.")
    lines.append("")
    lines.append("View it by dragging the file onto "
                  "[ui.perfetto.dev](https://ui.perfetto.dev) or `chrome://tracing`, or "
                  f"deep-link straight to it (`ui.perfetto.dev`'s `?url=` needs CORS -- a "
                  f"plain `file://` link won't work) by serving `{docs_rel_dir}/` with "
                  "CORS enabled:")
    lines.append("")
    lines.append("```bash")
    lines.append(f"cd {docs_rel_dir} && python3 -c \"")
    lines.append("import http.server, socketserver")
    lines.append("class H(http.server.SimpleHTTPRequestHandler):")
    lines.append("    def end_headers(self):")
    lines.append("        self.send_header('Access-Control-Allow-Origin', '*'); super().end_headers()")
    lines.append("socketserver.TCPServer(('127.0.0.1', 9001), H).serve_forever()\"")
    lines.append("# then open:")
    lines.append("# https://ui.perfetto.dev/#!/?url=http://127.0.0.1:9001/build-timeline.json")
    lines.append("```")
    lines.append("")

    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


# ============================================================================
# main
# ============================================================================


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--build-dir", default="build", help="build directory")
    ap.add_argument("--output-dir", default="docs/images/diagrams",
                     help="where to write the .dot/.svg/.png/timeline.json files")
    ap.add_argument("--report", default="build-time-analysis.md",
                     help="path to write the combined markdown report")
    ap.add_argument("--top", type=int, default=30, help="rows to show per text table")
    ap.add_argument("--png", action="store_true", help="also render .png alongside .svg")
    ap.add_argument("--no-report", action="store_true", help="skip writing the markdown report")
    ap.add_argument("--summary-only", action="store_true",
                     help="print only the per-component/slowest-edges text (what the old "
                          "ninja_build_timing.py did) and exit -- no ftime-trace, trace "
                          "JSON, dot graphs, or markdown report. Meant for a build script's "
                          "post-build hook, run every build, not just on-demand analysis.")
    args = ap.parse_args()

    ninja_log = os.path.join(args.build_dir, ".ninja_log")
    timing_log = os.path.join(args.build_dir, "build_timing.log")
    build_ninja = os.path.join(args.build_dir, "build.ninja")

    if not os.path.exists(ninja_log):
        print(f"no ninja log at {ninja_log} (did the build use -G Ninja?)", file=sys.stderr)
        return 1

    edges = parse_ninja_log(ninja_log)
    if not edges:
        print(f"{ninja_log} has no edges recorded yet", file=sys.stderr)
        return 1

    wall_start = min(s for s, _ in edges.values())
    wall_end = max(e for _, e in edges.values())

    text, component_rows, slow_rows, wall_start, wall_end = component_report(edges, top=args.top)
    print(text)

    crit_path = critical_path(edges, build_ninja, args.build_dir)
    print()
    print(format_critical_path(edges, crit_path, wall_start))

    if args.summary_only:
        return 0
    print()

    ftime_result = ftime_trace_report(args.build_dir, top=args.top)
    if ftime_result:
        print(ftime_result[0])
    else:
        print("no -ftime-trace JSON found; skip with -DROCSHMEM_BUILD_TIME_TRACE=ON off, "
              "or configure with it ON and rebuild for that section.", file=sys.stderr)

    configure_s, install_s, _total_s = read_stage_timings(timing_log)
    build_s = (wall_end - wall_start) / 1000.0

    milestones = find_milestones(edges)
    gate_info = detect_hsaco_gate(build_ninja)
    examples_built = detect_examples_built(edges)
    unit_tests_built = detect_unit_tests_built(edges)

    os.makedirs(args.output_dir, exist_ok=True)

    timeline_path = os.path.join(args.output_dir, "build-timeline.json")
    write_chrome_trace(edges, build_ninja, configure_s, install_s, wall_start, wall_end, timeline_path)
    print(f"\nwrote {timeline_path}")
    print("  view it: drag the file onto https://ui.perfetto.dev, or chrome://tracing")
    print("  or deep-link straight to it (ui.perfetto.dev's ?url= needs CORS, a plain")
    print("  file:// link won't work) -- from the output dir:")
    print(f"    cd {os.path.abspath(args.output_dir)} && python3 -c \"")
    print("import http.server, socketserver")
    print("class H(http.server.SimpleHTTPRequestHandler):")
    print("    def end_headers(self):")
    print("        self.send_header('Access-Control-Allow-Origin', '*'); super().end_headers()")
    print("socketserver.TCPServer(('127.0.0.1', 9001), H).serve_forever()\"")
    print("  then open: https://ui.perfetto.dev/#!/?url=http://127.0.0.1:9001/build-timeline.json")

    dot_full = os.path.join(args.output_dir, "build-dependency-graph.dot")
    dot_compact = os.path.join(args.output_dir, "build-dependency-graph-compact.dot")
    generate_dot_graphs(edges, milestones, gate_info, examples_built, unit_tests_built,
                        configure_s, install_s, wall_start, wall_end, dot_full, dot_compact,
                        build_ninja_path=build_ninja, build_dir=args.build_dir,
                        crit_path=crit_path)
    print(f"wrote {dot_full}")
    print(f"wrote {dot_compact}")

    for dot_path in (dot_full, dot_compact):
        svg_path = dot_path[:-4] + ".svg"
        png_path = dot_path[:-4] + ".png" if args.png else None
        if run_dot(dot_path, svg_path, png_path):
            print(f"wrote {svg_path}" + (f" and {png_path}" if png_path else ""))

    if not args.no_report:
        write_markdown_report(args.report, component_rows, slow_rows, wall_start, wall_end,
                               edges, configure_s, build_s, install_s, ftime_result, gate_info,
                               examples_built, unit_tests_built, args.output_dir,
                               crit_path=crit_path)
        print(f"wrote {args.report}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
