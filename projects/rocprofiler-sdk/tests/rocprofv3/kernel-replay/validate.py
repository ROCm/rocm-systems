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
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.

# Validates multi-pass kernel-replay counter collection (JSON output) produced by:
#   rocprofv3 --pmc <grp0> --pmc <grp1> ... --replay-mode kernel --kernel-replay-beta-enabled -- kernel-replay
# where each --pmc group shares the same sanity counters (SQ_WAVES, SQ_INSTS_VALU) plus one unique
# counter. The number of groups drives the number of replay passes.
#
# Key validation metrics:
#   1. Every dispatch is replayed exactly N times (replay_pass 0..N-1, one per --pmc group).
#   2. The shared sanity counters are CONSTANT across a given kernel's replay passes -- the
#      determinism snapshot/restore guarantees (each pass runs against identical inputs).
#   3. Each pass collects a DISTINCT batch (the unique counters differ pass-to-pass), proving real
#      multi-pass rather than one repeated batch.
#   4. Counters differ between the three kernels (vecAdd / saxpy / vecScale), so they are real
#      per-dispatch measurements, not a constant artifact.
#   5. dispatch_id identity: a replayed dispatch keeps ONE dispatch_id across its passes (only the
#      replay_pass index advances), and dispatch_id increments sequentially across dispatches -- one
#      id minted per logical dispatch, reused by every pass (never one id per pass).
#   6. With --rocpd-input, the rocpd counters_collection view reports each (dispatch, counter) as
#      the mean of the passes that collected it, so the common counters are not multiplied by N,
#      and every raw rocpd row carries the replay pass that pmc_events reports.
#   7. With --expected-pass-counts, each dispatch carries the passes its memory allowed: a dispatch
#      replay cannot save runs once, so a run mixing such memory with replayable memory yields
#      dispatches of different lengths, in the order the dispatches were issued.
# (The app verifies its own results in the generate step, guarding the restored data itself.)

import collections
import json
import math
import re
import sys

# Python 3.6 compatibility: dataclasses added in 3.7
try:
    from dataclasses import dataclass

    _HAVE_DATACLASS = True
except ImportError:
    _HAVE_DATACLASS = False

import pytest

# Tolerate the in-flight rename of the per-pass index field (replay_pass <-> n).
_PASS_KEYS = ("replay_pass", "n")

# Launch dims of the kernel-replay app's three kernels (grid_size = grid blocks x block threads):
#   vecAdd<<<1024,1024>>>, saxpy<<<512,512>>>, vecScale<<<256,256>>>.
EXPECTED_DIMS = {
    "vecAdd": {"grid_size": 1024 * 1024, "workgroup_size": 1024},
    "saxpy": {"grid_size": 512 * 512, "workgroup_size": 512},
    "vecScale": {"grid_size": 256 * 256, "workgroup_size": 256},
}

EXPECTED_KERNELS = ("vecAdd", "saxpy", "vecScale")

# Union of every counter across all --pmc groups; all must appear in the collected records.
EXPECTED_COUNTERS = (
    "SQ_WAVES",
    "SQ_INSTS_VALU",
    "GRBM_COUNT",
    "GRBM_GUI_ACTIVE",
    "SQ_INSTS_SALU",
    "SQ_INSTS_SMEM",
    "SQ_INSTS_LDS",
)

DIM_TOLERANCE = 0.05
COUNTER_TOLERANCE = 0.10

# SQ_WAVES is launch-geometry driven but not bit-stable on gfx94x kernel replay.
# CI testing on Ubuntu 22.04/MI325 observed 2-5 wave spreads (measurements: vecAdd
# [16386, 16387, 16388], saxpy [4097, 4100, 4102]). Other GPU architectures
# (gfx90a, gfx908, etc.) may show different absolute values but similar small spreads.
# Cap the allowed min/max gap at 8 waves - covers observed variance with margin while
# still catching structural issues (dropped HW instance = ~3% = much larger spread).
SQ_WAVES_ABS_TOLERANCE = 8.0

# Instruction-stream counters: replaying one dispatch against restored inputs
# reproduces them bit-for-bit, so they are compared exactly. A relative band
# would only hide structural loss -- these values are summed over every hardware
# instance, so a pass that drops 1 of 32 instance records is off by 3%, well
# inside COUNTER_TOLERANCE. GRBM_* cycle counters are absent on purpose.
EXACT_ACROSS_PASSES = frozenset(
    {
        "SQ_INSTS_VALU",
        "SQ_INSTS_SALU",
        "SQ_INSTS_SMEM",
        "SQ_INSTS_LDS",
    }
)


if _HAVE_DATACLASS:

    @dataclass(frozen=True)
    class PassTolerance:
        """Tolerance specification for counter variance across replay passes.

        Supports both relative (percentage) and absolute tolerances. The effective
        tolerance is the maximum of the two, allowing different counters to use
        appropriate comparison methods:
        - Relative: for counters that scale with workload (most counters)
        - Absolute: for counters with hardware jitter independent of value (SQ_WAVES)
        """

        relative: float  # Relative tolerance as a fraction (e.g., 0.10 = 10%)
        absolute: float  # Absolute tolerance in counter units (e.g., 8.0 waves)

else:
    # Python 3.6 fallback: simple immutable-by-convention class
    class PassTolerance:
        """Tolerance specification for counter variance across replay passes.

        Supports both relative (percentage) and absolute tolerances. The effective
        tolerance is the maximum of the two, allowing different counters to use
        appropriate comparison methods:
        - Relative: for counters that scale with workload (most counters)
        - Absolute: for counters with hardware jitter independent of value (SQ_WAVES)
        """

        __slots__ = ("relative", "absolute")

        def __init__(self, relative, absolute):
            object.__setattr__(self, "relative", float(relative))
            object.__setattr__(self, "absolute", float(absolute))

        def __repr__(self):
            return f"PassTolerance(relative={self.relative}, absolute={self.absolute})"

        def __eq__(self, other):
            if not isinstance(other, PassTolerance):
                return NotImplemented
            return self.relative == other.relative and self.absolute == other.absolute

        def __hash__(self):
            return hash((self.relative, self.absolute))


def _within_tolerance(actual, expected):
    ret = abs(actual - expected) <= DIM_TOLERANCE * expected
    return ret


def _approx_equal(
    a: float,
    b: float,
    relative: float = COUNTER_TOLERANCE,
    absolute: float = 0.0,
) -> bool:
    """Compare two values with both relative and absolute tolerance.

    Returns True if |a - b| <= max(relative * scale, absolute)
    where scale = max(|a|, |b|, 1.0) to handle values near zero.
    """
    scale = max(abs(a), abs(b), 1.0)
    allowed = max(relative * scale, absolute)
    ret = abs(a - b) <= allowed
    return ret


def _pass_tolerance(counter: str) -> PassTolerance:
    """Return tolerance specification for a given counter across replay passes.

    - SQ_WAVES: 8-wave absolute tolerance (accounts for hardware jitter)
    - Instruction counters: exact match (bit-for-bit reproducible)
    - Other counters: 10% relative tolerance (default)

    This works across all GPU architectures - the absolute tolerance handles
    the spread regardless of the baseline SQ_WAVES value.
    """
    if counter == "SQ_WAVES":
        ret = PassTolerance(relative=0.0, absolute=SQ_WAVES_ABS_TOLERANCE)
    elif counter in EXACT_ACROSS_PASSES:
        ret = PassTolerance(relative=0.0, absolute=0.0)
    else:
        ret = PassTolerance(relative=COUNTER_TOLERANCE, absolute=0.0)
    return ret


def _sdk(json_data):
    assert "rocprofiler-sdk-tool" in json_data, "missing rocprofiler-sdk-tool in JSON"
    tool = json_data["rocprofiler-sdk-tool"]
    if isinstance(tool, list):
        assert len(tool) > 0, "empty rocprofiler-sdk-tool array"
        tool = tool[0]
    return tool


def _counter_records(sdk):
    callback = sdk.get("callback_records", {})
    records = callback.get("counter_collection")
    assert records, "no counter_collection records in callback_records"
    return records


def _pass_index(record):
    for key in _PASS_KEYS:
        if key in record and record[key] is not None:
            return int(record[key])
    raise AssertionError(
        f"no replay-pass field {_PASS_KEYS} in counter record keys={list(record.keys())}"
    )


def _dispatch_info(record):
    return record["dispatch_data"]["dispatch_info"]


def _dispatch_id(record):
    return int(_dispatch_info(record)["dispatch_id"])


def _aggregated_named_counters(record, counter_id_to_name):
    """counter name -> summed value across all dimension instances in this record."""
    agg = collections.defaultdict(float)
    for sub in record.get("records", []):
        name = counter_id_to_name.get(int(sub["counter_id"]["handle"]))
        if name is not None:
            agg[name] += float(sub["value"])
    assert agg, "counter record has no named counter values"
    return dict(agg)


def _counter_id_to_name(sdk):
    counters = sdk.get("counters")
    assert counters, "missing counters section in JSON"
    entries = counters.values() if isinstance(counters, dict) else counters
    mapping = {}
    for counter in entries:
        cid = counter.get("id", {})
        handle = cid.get("handle") if isinstance(cid, dict) else cid
        name = counter.get("name")
        if handle is not None and name:
            mapping[int(handle)] = name
    assert mapping, "no named counters found"
    return mapping


def _kernel_id_to_name(sdk):
    symbols = sdk.get("kernel_symbols")
    if not symbols:
        callback = sdk.get("callback_records", {})
        symbols = callback.get("kernel_symbols") if isinstance(callback, dict) else None
    assert symbols, "missing kernel_symbols in JSON"

    entries = symbols.values() if isinstance(symbols, dict) else symbols
    mapping = {}
    for sym in entries:
        kid = sym.get("kernel_id")
        name = (
            sym.get("formatted_kernel_name")
            or sym.get("demangled_kernel_name")
            or sym.get("kernel_name")
        )
        if kid is not None and name:
            mapping[int(kid)] = name
    assert mapping, "no named kernel symbols found"
    return mapping


def _records_by_dispatch(sdk):
    """dispatch_id -> {"kernel": name, "passes": {pass_index: {counter_name: value}}}."""
    counter_id_to_name = _counter_id_to_name(sdk)
    kernel_id_to_name = _kernel_id_to_name(sdk)
    table = {}
    for rec in _counter_records(sdk):
        did = _dispatch_id(rec)
        entry = table.setdefault(
            did,
            {
                "kernel": kernel_id_to_name.get(
                    int(_dispatch_info(rec)["kernel_id"]), ""
                ),
                "passes": {},
            },
        )
        entry["passes"][_pass_index(rec)] = _aggregated_named_counters(
            rec, counter_id_to_name
        )
    assert table, "no counter records found"
    return table


def _dispatch_passes(sdk):
    """dispatch_id -> {"kernel_id": int, "passes": [replay_pass, ...]} from raw counter records.

    Kept separate from _records_by_dispatch, which keys passes in a dict (hiding a duplicate pass
    index) and groups by counter name. Here every pass occurrence is retained alongside the
    kernel_id so a dispatch_id can be asserted stable: one kernel, each replay pass exactly once.
    """
    table = {}
    for rec in _counter_records(sdk):
        info = _dispatch_info(rec)
        did = int(info["dispatch_id"])
        kid = int(info["kernel_id"])
        entry = table.setdefault(did, {"kernel_id": kid, "passes": []})
        assert entry["kernel_id"] == kid, (
            f"dispatch_id {did} appears with two kernel_ids {entry['kernel_id']} and {kid}: "
            "a dispatch_id must identify a single logical dispatch"
        )
        entry["passes"].append(_pass_index(rec))
    assert table, "no counter records found"
    return table


def test_dispatch_id_constant_across_replay_passes(json_data, expected_passes):
    # A replayed dispatch carries ONE dispatch_id across all of its passes; only the replay_pass
    # index advances, taking each value 0..N-1 exactly once. This is the reserve-one-id-per-dispatch
    # invariant: minting an id per pass would fan a single dispatch across N ids (shrinking each
    # pass sequence to one entry), and a CONFIG/pass id mismatch would drop or duplicate a pass.
    table = _dispatch_passes(_sdk(json_data))
    want = list(range(expected_passes))
    for did, entry in table.items():
        passes = sorted(entry["passes"])
        assert passes == want, (
            f"dispatch {did} (kernel_id={entry['kernel_id']}) replay_pass sequence {passes} != "
            f"{want}: dispatch_id must stay constant while replay_pass covers 0..N-1 once each"
        )


# rocprofv3 names each thread trace file <agent>_shader_engine_<se>_<dispatch_id>.att.
_ATT_FILENAME = re.compile(r"(\d+)_shader_engine_(\d+)_(\d+)\.att$")


def test_one_thread_trace_per_dispatch(json_data, expect_thread_trace):
    # With --att, replay traces a dispatch once, on a pass of its own after the counter groups. A
    # trace on every pass would write the same agent/shader-engine/dispatch file once per pass, and
    # a trace on a dispatch without counter records (or the reverse) would mean the two services
    # disagreed about which dispatches were profiled.
    if not expect_thread_trace:
        pytest.skip("--thread-trace was not specified")

    att_files = _sdk(json_data).get("strings", {}).get("att_filenames")
    assert att_files, "run used --att but produced no thread trace files"

    keys = []
    for name in att_files:
        match = _ATT_FILENAME.search(name)
        assert match, f"unexpected thread trace file name: {name}"
        keys.append(tuple(int(group) for group in match.groups()))

    repeated = sorted(
        key for key, count in collections.Counter(keys).items() if count > 1
    )
    assert not repeated, (
        "dispatches traced more than once, as (agent, shader_engine, dispatch_id): "
        f"{repeated}"
    )

    traced = {dispatch_id for _, _, dispatch_id in keys}
    counted = set(_dispatch_passes(_sdk(json_data)))
    assert traced == counted, (
        f"traced dispatch_ids {sorted(traced)} != dispatch_ids with counter records "
        f"{sorted(counted)}"
    )


def test_thread_trace_pass_has_no_counter_row(
    json_data, expected_passes, expect_thread_trace
):
    # The thread-trace pass follows the counter groups and runs with counter collection stopped, so
    # it must not add a counter record, and in particular must not wrap onto group 0. Counter
    # records keep numbering the groups 0..N-1.
    if not expect_thread_trace:
        pytest.skip("--thread-trace was not specified")

    beyond = sorted(
        {
            (_dispatch_id(rec), _pass_index(rec))
            for rec in _counter_records(_sdk(json_data))
            if _pass_index(rec) >= expected_passes
        }
    )
    assert not beyond, (
        f"counter records for (dispatch_id, replay_pass) {beyond} come from the thread-trace "
        f"pass; counter groups are passes 0..{expected_passes - 1}"
    )

    for did, entry in _dispatch_passes(_sdk(json_data)).items():
        assert len(entry["passes"]) == expected_passes, (
            f"dispatch {did} has {len(entry['passes'])} counter records, expected one per "
            f"counter group ({expected_passes}); the thread-trace pass must not add or repeat one"
        )


def test_thread_trace_runs_one_extra_pass(
    json_data, expected_passes, expect_thread_trace
):
    # The kernel trace has a record per execution, so a profiled dispatch has one per counter group
    # plus the thread-trace pass. This is what separates "groups plus one" from a trace sharing a
    # counter pass, which would leave the count at the number of groups.
    if not expect_thread_trace:
        pytest.skip("--thread-trace was not specified")

    sdk = _sdk(json_data)
    executions = sdk.get("buffer_records", {}).get("kernel_dispatch", [])
    if not executions:
        pytest.skip("generated without --kernel-trace")

    runs = collections.Counter(
        int(rec["dispatch_info"]["dispatch_id"]) for rec in executions
    )
    for did in sorted(_dispatch_passes(sdk)):
        assert runs[did] == expected_passes + 1, (
            f"dispatch {did} ran {runs[did]} time(s), expected {expected_passes + 1}: one per "
            "counter group and one for thread trace"
        )


def test_expected_logical_dispatch_count(json_data, expected_dispatch_count):
    if expected_dispatch_count is None:
        pytest.skip("--expected-dispatch-count was not specified")

    table = _dispatch_passes(_sdk(json_data))
    assert len(table) == expected_dispatch_count, (
        f"expected {expected_dispatch_count} selected logical dispatches, found {len(table)}: "
        f"dispatch_ids={sorted(table)}"
    )


def test_unselected_dispatches_run_once(json_data, expected_passes, expect_thread_trace):
    # Only the dispatches the kernel filters select are replayed; the others run once. The kernel
    # trace has a record per execution, so a selected dispatch has one per pass and any other has
    # one. With --att, a selected dispatch has one more for thread trace.
    sdk = _sdk(json_data)
    executions = sdk.get("buffer_records", {}).get("kernel_dispatch", [])
    if not executions:
        pytest.skip("generated without --kernel-trace")

    names = _kernel_id_to_name(sdk)
    selected = set(_dispatch_passes(sdk))
    runs = collections.Counter()
    kernels = {}
    for rec in executions:
        info = rec["dispatch_info"]
        runs[int(info["dispatch_id"])] += 1
        kernels[int(info["dispatch_id"])] = names.get(int(info["kernel_id"]), "")

    unselected = [did for did in runs if did not in selected]
    assert unselected, f"no unselected dispatches to check: dispatch_ids={sorted(runs)}"
    selected_runs = expected_passes + (1 if expect_thread_trace else 0)
    for did, count in sorted(runs.items()):
        want = selected_runs if did in selected else 1
        assert (
            count == want
        ), f"dispatch {did} ({kernels[did]}) ran {count} time(s), expected {want}: " + (
            "a selected dispatch runs once per pass"
            if did in selected
            else "a dispatch the kernel filters do not select must not be replayed"
        )


def test_iteration_range_selects_launches(json_data, selected_kernel, selected_launches):
    # --kernel-iteration-range numbers the launches the profiler observes, from 1, once each however
    # often a selected launch is replayed. With --selected-regions only the launches inside a region
    # are observed, and the kernel trace records exactly those.
    if not selected_kernel or not selected_launches:
        pytest.skip("--selected-kernel and --selected-launches were not specified")

    sdk = _sdk(json_data)
    executions = sdk.get("buffer_records", {}).get("kernel_dispatch", [])
    if not executions:
        pytest.skip("generated without --kernel-trace")

    names = _kernel_id_to_name(sdk)
    launches = sorted(
        {
            int(rec["dispatch_info"]["dispatch_id"])
            for rec in executions
            if selected_kernel in names.get(int(rec["dispatch_info"]["kernel_id"]), "")
        }
    )
    assert len(launches) >= max(selected_launches), (
        f"only {len(launches)} launches of {selected_kernel} were traced, expected at least "
        f"{max(selected_launches)}"
    )

    want = [launches[launch - 1] for launch in selected_launches]
    got = sorted(
        did
        for did, entry in _dispatch_passes(sdk).items()
        if selected_kernel in names.get(entry["kernel_id"], "")
    )
    assert got == want, (
        f"counters came from {selected_kernel} dispatches {got}, expected launches "
        f"{selected_launches} of {len(launches)}, which are dispatches {want}"
    )


def test_pass_counts_per_dispatch(json_data, expected_pass_counts):
    # Each dispatch carries the passes its memory allowed, in the order the dispatches were issued.
    # A dispatch whose kernel arguments point at memory the snapshot does not cover runs once instead
    # of once per counter group, so a run mixing such memory with replayable memory yields dispatches
    # of different lengths. The sequence says which ones were replayed, which the application's own
    # result cannot: running once and running twice-then-restoring both leave y correct.
    if expected_pass_counts is None:
        pytest.skip("--expected-pass-counts was not specified")

    table = _dispatch_passes(_sdk(json_data))
    got = [sorted(table[did]["passes"]) for did in sorted(table)]
    want = [list(range(count)) for count in expected_pass_counts]
    assert got == want, (
        f"per-dispatch replay_pass sequences {got} != {want}: "
        f"dispatch_ids={sorted(table)} kernel_ids={[table[d]['kernel_id'] for d in sorted(table)]}"
    )


def test_dispatch_ids_increment_sequentially(json_data):
    # Across distinct dispatches the dispatch_id increments sequentially -- one fresh id per logical
    # dispatch, none skipped, none reused. Replay passes reuse their dispatch's reserved id (they
    # must not consume new ids), so the observed ids form a contiguous ascending run. A regression
    # that minted per pass, or double-minted at CONFIG, would leave gaps or duplicates here.
    table = _dispatch_passes(_sdk(json_data))
    ids = sorted(table)
    assert len(ids) == len(set(ids)), f"duplicate dispatch_ids observed: {ids}"
    assert ids == list(
        range(ids[0], ids[0] + len(ids))
    ), f"dispatch_ids are not sequential (expected a contiguous ascending run): {ids}"


def test_dispatch_id_nonzero_every_pass(json_data):
    # dispatch_id 0 is the "unset" sentinel (make_dispatch_info leaves it 0): the replay path
    # reserves a real, nonzero id before CONFIG and threads it through every pass, so no pass record
    # may carry 0. This is the C9 regression directly -- CONFIG/pass callbacks and pass records
    # previously saw 0 instead of the reserved id, which a contiguous-run check alone can mask.
    zero = [
        _pass_index(rec)
        for rec in _counter_records(_sdk(json_data))
        if _dispatch_id(rec) == 0
    ]
    assert (
        not zero
    ), f"{len(zero)} pass record(s) carry dispatch_id==0 (replay_pass indices {zero})"


def _agent_counter_names(sdk):
    """agent handle -> names of the counters that agent reports in the counters section."""
    names = collections.defaultdict(set)
    counters = sdk.get("counters") or []
    entries = counters.values() if isinstance(counters, dict) else counters
    for counter in entries:
        agent = counter.get("agent_id", {})
        handle = agent.get("handle") if isinstance(agent, dict) else agent
        if handle is not None and counter.get("name"):
            names[int(handle)].add(counter["name"])
    return names


def _agent_names(sdk):
    """agent handle -> name from the agents section (gfx942, gfx1201, a CPU model, ...)."""
    names = {}
    agents = sdk.get("agents") or []
    entries = agents.values() if isinstance(agents, dict) else agents
    for agent in entries:
        aid = agent.get("id", {})
        handle = aid.get("handle") if isinstance(aid, dict) else aid
        name = agent.get("name")
        if handle is not None and name:
            names[int(handle)] = name
    return names


# Navi4: any listed counter may never increment.
_NAVI4_AGENTS = frozenset({"gfx1200", "gfx1201"})

# gfx1250 lists SQ_INSTS_VALU, but it reads zero there in plain counter collection as well
# as under kernel replay (ROCM-32192), so a zero says nothing about replay. Only this
# counter is exempt: any other counter that reads zero on gfx1250 is still a failure.
_GFX1250_ZERO_COUNTERS = frozenset({"SQ_INSTS_VALU"})


def _agent_may_read_zero(arch, counter):
    if arch in _NAVI4_AGENTS:
        return True
    return arch == "gfx1250" and counter in _GFX1250_ZERO_COUNTERS


def _zero_reading_expected(sdk, agent_handles, counter):
    """True only when the counter is known not to increment on every replayed agent.

    An agent missing from the agents section is not exempt, so the zero-everywhere skip
    below cannot hide a regression when the architecture is unknown.
    """
    if not agent_handles:
        return False
    names = _agent_names(sdk)
    return all(
        _agent_may_read_zero(names.get(handle), counter) for handle in agent_handles
    )


def _counter_is_zero_everywhere(table, counter):
    # A batch missing the counter is not a zero reading: it must reach the per-pass
    # presence check instead of being skipped.
    return all(
        counter in batch and batch[counter] == 0
        for entry in table.values()
        for batch in entry["passes"].values()
    )


def _replayed_agents(sdk):
    return {
        int(_dispatch_info(rec)["agent_id"]["handle"]) for rec in _counter_records(sdk)
    }


def _agents_not_reporting(sdk, counter):
    reported = _agent_counter_names(sdk)
    return sorted(
        a for a in _replayed_agents(sdk) if counter not in reported.get(a, set())
    )


def _unusable_common_counter_reason(sdk, table, counter):
    """Why a requested common counter cannot serve as a replay sanity check, or None.

    None means do not skip: the counter is kept, and the per-pass checks decide whether it
    passes. A counter that a replayed agent does not report is skipped. gfx1200 and gfx1201
    list counters that never increment (SQ_INSTS_VALU in every performance level), and
    gfx1250 lists SQ_INSTS_VALU, which reads zero there without kernel replay too. On those
    targets such a counter is skipped when it is explicitly zero for every pass of every
    dispatch, rather than treated as a replay defect. On every other target, including
    gfx942, and for any other counter on gfx1250, that same shape is a regression and fails
    the per-pass checks. A counter zero or absent in only some passes or dispatches always
    fails.
    """
    missing = _agents_not_reporting(sdk, counter)
    if missing:
        return f"{counter} is not reported by replayed agent(s) {missing}"
    if _zero_reading_expected(
        sdk, _replayed_agents(sdk), counter
    ) and _counter_is_zero_everywhere(table, counter):
        return (
            f"{counter} reads zero for every dispatch; it does not increment on this "
            "gfx1200/gfx1201/gfx1250 agent"
        )
    return None


def _usable_common_counters(sdk, table, common_counters):
    return [
        c
        for c in common_counters
        if _unusable_common_counter_reason(sdk, table, c) is None
    ]


def test_some_common_counter_usable(json_data, common_counters):
    # Skipping unimplemented counters must not leave the replay sanity check with nothing
    # to compare.
    sdk = _sdk(json_data)
    table = _records_by_dispatch(sdk)
    usable = _usable_common_counters(sdk, table, common_counters)
    reasons = {c: _unusable_common_counter_reason(sdk, table, c) for c in common_counters}
    assert usable, f"no requested common counter is usable on this agent: {reasons}"


def test_common_counters_constant_across_passes(json_data, common_counter):
    # Check each shared counter separately so an unimplemented counter does not skip the
    # wave-count check or replay-structure validation.
    sdk = _sdk(json_data)
    table = _records_by_dispatch(sdk)
    counter = common_counter
    reason = _unusable_common_counter_reason(sdk, table, counter)
    if reason is not None:
        pytest.skip(reason)

    for dispatch_id, entry in table.items():
        passes = entry["passes"]
        values = [batch[counter] for batch in passes.values() if counter in batch]
        assert len(values) == len(passes), (
            f"dispatch {dispatch_id} ({entry['kernel']}) common counter {counter} missing in "
            f"some passes: present in {len(values)}/{len(passes)}"
        )
        # A counter stuck at zero is constant, so the spread check below cannot see it.
        # min() and max() skip a NaN that is not the first value, so check every value.
        assert all(math.isfinite(v) and v > 0 for v in values), (
            f"dispatch {dispatch_id} ({entry['kernel']}) common counter {counter} is not a "
            f"finite value > 0 in every replay pass: {values}"
        )
        # Apply tolerance check with both relative and absolute components.
        # For SQ_WAVES, this allows up to 8-wave spread regardless of magnitude.
        # This works across all GPU architectures (gfx90a, gfx908, gfx942, etc.)
        # since the absolute tolerance handles the spread independent of baseline value.
        tolerance = _pass_tolerance(counter)
        assert _approx_equal(
            min(values),
            max(values),
            relative=tolerance.relative,
            absolute=tolerance.absolute,
        ), (
            f"dispatch {dispatch_id} ({entry['kernel']}) counter {counter} varies across "
            f"replay passes (allowed relative {tolerance.relative:.0%}, "
            f"absolute {tolerance.absolute:g}): {values}"
        )


def test_rocpd_counters_collection_averages_passes(json_data, rocpd_db):
    # rocpd stores every pass of a replayed dispatch under the dispatch's one event, so the
    # counters_collection view must average a counter over the passes that collected it. Summing
    # them reported each common counter, which every group lists, at N times its value.
    per_pass = {}
    for dispatch_id, entry in _records_by_dispatch(_sdk(json_data)).items():
        for batch in entry["passes"].values():
            for counter, value in batch.items():
                per_pass.setdefault((dispatch_id, counter), []).append(value)
    assert any(
        len(values) > 1 for values in per_pass.values()
    ), "no counter was collected by more than one pass, so the run cannot show summed passes"

    actual = {
        (int(dispatch_id), counter): float(value)
        for dispatch_id, counter, value in rocpd_db.execute(
            "SELECT dispatch_id, counter_name, value FROM counters_collection"
        )
    }
    assert sorted(actual) == sorted(per_pass), (
        "rocpd counters_collection and JSON disagree on the (dispatch, counter) pairs: "
        f"only in rocpd {sorted(set(actual) - set(per_pass))}, "
        f"only in JSON {sorted(set(per_pass) - set(actual))}"
    )
    for (dispatch_id, counter), values in sorted(per_pass.items()):
        mean = sum(values) / len(values)
        assert actual[(dispatch_id, counter)] == pytest.approx(mean, rel=1e-9), (
            f"dispatch {dispatch_id} counter {counter}: rocpd counters_collection reports "
            f"{actual[(dispatch_id, counter)]}, but its replay passes in JSON are {values} "
            f"(mean {mean})"
        )


def test_rocpd_rows_carry_replay_pass(json_data, rocpd_db):
    # The averaging above depends on the writer tagging every row: a pass after the first
    # carries exactly {"replay_pass":N} in extdata and pass 0 keeps "{}". Each (dispatch, pass)
    # must hold one row per instance value in that pass's JSON record, and pmc_events must
    # report the same pass for each row.
    want = collections.Counter()
    for rec in _counter_records(_sdk(json_data)):
        want[(_dispatch_id(rec), _pass_index(rec))] += len(rec.get("records", []))

    got = collections.Counter()
    for dispatch_id, extdata, rows in rocpd_db.execute(
        "SELECT K.dispatch_id, E.extdata, COUNT(*) FROM rocpd_pmc_event E "
        "INNER JOIN rocpd_kernel_dispatch K ON K.event_id = E.event_id AND K.guid = E.guid "
        "WHERE E.sample_id IS NULL GROUP BY K.dispatch_id, E.extdata"
    ):
        pass_index = json.loads(extdata).get("replay_pass", 0)
        tag = "{}" if pass_index == 0 else f'{{"replay_pass":{pass_index}}}'
        assert (
            extdata == tag
        ), f"dispatch {dispatch_id}: rocpd_pmc_event extdata {extdata!r}, expected {tag!r}"
        got[(int(dispatch_id), pass_index)] += rows
    assert got == want, (
        "rocpd_pmc_event rows per (dispatch, replay pass) do not match the JSON instance "
        f"records: rocpd {sorted(got.items())}, JSON {sorted(want.items())}"
    )

    by_view = collections.Counter()
    for dispatch_id, pass_index, rows in rocpd_db.execute(
        "SELECT dispatch_id, replay_pass, COUNT(*) FROM pmc_events "
        "GROUP BY dispatch_id, replay_pass"
    ):
        by_view[(int(dispatch_id), int(pass_index))] += rows
    assert by_view == want, (
        "pmc_events rows per (dispatch, replay_pass) do not match the JSON instance records: "
        f"rocpd {sorted(by_view.items())}, JSON {sorted(want.items())}"
    )


def test_each_pass_collects_distinct_batch(json_data, expected_passes, common_counters):
    # Metric 3: each pass collects exactly one unique (non-common) counter, and those per-pass
    # counters differ — proving real multi-pass batch rotation rather than one pass carrying
    # every unique counter while the rest collect none.
    table = _records_by_dispatch(_sdk(json_data))
    common = set(common_counters)
    for dispatch_id, entry in table.items():
        unique_by_pass = {}
        for pass_index, batch in entry["passes"].items():
            unique = {c for c in batch if c not in common}
            assert len(unique) == 1, (
                f"dispatch {dispatch_id} ({entry['kernel']}) replay_pass {pass_index} "
                f"expected exactly one non-common counter, got {sorted(unique)} "
                f"(full batch {sorted(batch)})"
            )
            unique_by_pass[pass_index] = next(iter(unique))
        assert len(set(unique_by_pass.values())) == expected_passes, (
            f"dispatch {dispatch_id} ({entry['kernel']}) expected {expected_passes} "
            f"distinct per-pass unique counters, got {unique_by_pass}"
        )


def test_counters_differ_between_kernels(json_data, common_counters):
    # Metric 4: each kernel has a distinct signature over the usable shared counters.
    sdk = _sdk(json_data)
    table = _records_by_dispatch(sdk)
    usable = _usable_common_counters(sdk, table, common_counters)
    if not usable:
        pytest.skip("no usable common counter; see test_some_common_counter_usable")
    signatures = {}
    for entry in table.values():
        first_pass = entry["passes"][min(entry["passes"])]
        sig = tuple(round(first_pass.get(c, float("nan")), 3) for c in usable)
        signatures[entry["kernel"]] = sig
    values = list(signatures.values())
    assert len(set(values)) == len(
        values
    ), f"kernels are not distinguishable by common counters {usable}: {signatures}"


def test_replayed_kernels_present(json_data):
    names = {entry["kernel"] for entry in _records_by_dispatch(_sdk(json_data)).values()}
    for kernel in EXPECTED_KERNELS:
        assert any(kernel in (n or "") for n in names), f"{kernel} not found in {names}"


def test_expected_counters_present(json_data, common_counters, expected_counters):
    sdk = _sdk(json_data)
    id_to_name = _counter_id_to_name(sdk)
    seen = set()
    for rec in _counter_records(sdk):
        for sub in rec.get("records", []):
            name = id_to_name.get(int(sub["counter_id"]["handle"]))
            if name:
                seen.add(name)
    # A common candidate a replayed agent does not report cannot be collected there;
    # test_common_counters_constant_across_passes already skips it with the reason.
    unreported = {c for c in common_counters if _agents_not_reporting(sdk, c)}
    for counter in expected_counters or EXPECTED_COUNTERS:
        if not expected_counters and counter in unreported and counter not in seen:
            continue
        assert counter in seen, f"counter {counter} not collected; seen={sorted(seen)}"


def test_launch_dimensions(json_data):
    sdk = _sdk(json_data)
    id_to_name = _kernel_id_to_name(sdk)
    checked = set()
    for rec in _counter_records(sdk):
        info = _dispatch_info(rec)
        name = id_to_name.get(int(info["kernel_id"]), "") or ""
        for key, expected in EXPECTED_DIMS.items():
            if key not in name:
                continue
            grid = int(info["grid_size"]["x"])
            workgroup = int(info["workgroup_size"]["x"])
            assert _within_tolerance(
                grid, expected["grid_size"]
            ), f"{key} grid_size {grid} not within {DIM_TOLERANCE:.0%} of {expected['grid_size']}"
            assert _within_tolerance(workgroup, expected["workgroup_size"]), (
                f"{key} workgroup_size {workgroup} not within {DIM_TOLERANCE:.0%} of "
                f"{expected['workgroup_size']}"
            )
            checked.add(key)
    missing = set(EXPECTED_DIMS) - checked
    assert not missing, f"expected kernels not found for dimension check: {missing}"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__] + sys.argv[1:]))
