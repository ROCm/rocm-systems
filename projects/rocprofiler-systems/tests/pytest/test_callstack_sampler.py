# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""
Tests for the call-stack sampler and for the choice between it and the legacy one.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

import pytest
from conftest import RocprofsysTest, check_use_perfetto
from rocprofsys.validators import query_trace

pytestmark = [pytest.mark.callstack_sampler]

# The sampler's own summary at finalization. The legacy sampler does not print it, so
# requiring it shows that the run used the new one.
SUMMARY_REGEX = r"call-stack sampler: \d+ samples on \d+ threads"
WORKER_FAILED_REGEX = (
    r"the sampler's worker thread failed|worker thread terminated by an exception"
)

# Only the legacy sampler prints this
LEGACY_SAMPLER_REGEX = r"\[SIG\d+\] Sampler for thread \d+ will be triggered"
METRICS_REGEX = r"Thread metrics \(CPU time[^\n]*\) are not collected"

# Far below what the workloads produce: the sample count depends on the machine.
MIN_SAMPLES_PER_THREAD = 10

# <nfib> <nthreads> <nitr>: two threads and the main thread run fib()
PARALLEL_OVERHEAD_ARGS = ["30", "2", "200"]
PARALLEL_OVERHEAD_THREADS = 3

# <nthreads> <niterations> <sync interval>: the main thread and one more
TRANSPOSE_ARGS = ["2", "500", "10"]
TRANSPOSE_THREADS = 2

# What ROCPROFSYS_SAMPLING_KEEP_INTERNAL=OFF hides, by the start of the file name
INTERNAL_LIBRARIES = ("librocprof-sys", "librocprofiler-sdk.so")

SLEEP_ITERATIONS = 60

# Between the profile's time of a thread and the time of its slices in the trace
PROFILE_TOLERANCE = 0.01

WINDOW_DELAY_SEC = 0.5
WINDOW_DURATION_SEC = 0.5
# For signals in flight when the window closes, on a loaded machine
WINDOW_SLACK_SEC = 0.2
# Runs well past the window's end
WINDOW_WORKLOAD_ARGS = ["30", "2", "1000"]

_SAMPLES_PER_TRACK_QUERY = """
    SELECT track.name AS name, COUNT(DISTINCT slice.ts) AS samples
    FROM slice
    INNER JOIN track ON slice.track_id = track.id
    WHERE slice.category = 'timer_sampling'
    GROUP BY track.id
"""

# A trace with a delayed window has no host slices: the samples are the only reference.
_SAMPLED_SPAN_QUERY = """
    SELECT COUNT(DISTINCT track_id) AS tracks, MAX(ts) - MIN(ts) AS span_ns
    FROM slice
    WHERE category = 'timer_sampling'
"""

# The frames of one sample are one stack: nested, one per depth, with the same start
# and end. A frame with another start shows up as a sample that does not begin at
# depth 0.
_BROKEN_SAMPLES_QUERY = """
    SELECT track_id, ts
    FROM slice
    WHERE category = 'timer_sampling'
    GROUP BY track_id, ts
    HAVING COUNT(DISTINCT dur) != 1 OR MIN(depth) != 0 OR MAX(depth) + 1 != COUNT(*)
"""

_TRACKS_WITH_FUNCTION_QUERY = """
    SELECT DISTINCT track.name AS name
    FROM slice
    INNER JOIN track ON slice.track_id = track.id
    WHERE slice.category = 'timer_sampling' AND slice.name = '{function}'
"""

# Tracks that have at least one sample in which {caller} is above {callee}
_CALLER_TRACKS_QUERY = """
    SELECT DISTINCT name
    FROM (
        SELECT track.name AS name
        FROM slice
        INNER JOIN track ON slice.track_id = track.id
        WHERE slice.category = 'timer_sampling'
        GROUP BY track.id, slice.ts
        HAVING MIN(CASE WHEN slice.name = '{caller}' THEN slice.depth END)
             < MAX(CASE WHEN slice.name = '{callee}' THEN slice.depth END)
    )
"""

_FRAME_FILES_QUERY = """
    SELECT DISTINCT args.string_value AS file
    FROM slice
    INNER JOIN args ON slice.arg_set_id = args.arg_set_id
    WHERE slice.category = 'timer_sampling' AND args.key = 'debug.file'
"""

# The time of each thread's outermost frames
_OUTERMOST_TIME_QUERY = """
    SELECT track.name AS name, SUM(slice.dur) AS total_ns
    FROM slice
    INNER JOIN track ON slice.track_id = track.id
    WHERE slice.category = 'timer_sampling' AND slice.depth = 0
    GROUP BY track.id
"""


def _callstack_env(**settings: str) -> dict[str, str]:
    return {
        "ROCPROFSYS_USE_LEGACY_CALLSTACK_SAMPLER": "OFF",
        "ROCPROFSYS_USE_SAMPLING": "ON",
        **settings,
    }


def _trace_of(result) -> Path:
    if not check_use_perfetto():
        pytest.skip("Perfetto is disabled")
    if result.perfetto_file is None:
        pytest.fail("No Perfetto trace file was produced by the run")
    return result.perfetto_file


def _main_track_name(result) -> str:
    """The main thread's track, named after the process id that the log lines show."""
    main_thread = re.search(r"\[P:(\d+) T:\1\]", result.test_output)
    if main_thread is None:
        pytest.fail("No log line of the main thread in the output")
    return f"Thread {main_thread.group(1)}"


def _assert_sampled_tracks(trace: Path, tests_dir: Path, thread_count: int) -> None:
    samples = {
        row.name: row.samples
        for row in query_trace(trace, _SAMPLES_PER_TRACK_QUERY, tests_dir)
    }
    assert len(samples) == thread_count, f"Tracks with timer_sampling: {samples}"
    assert min(samples.values()) >= MIN_SAMPLES_PER_THREAD, f"Too few: {samples}"

    broken = query_trace(trace, _BROKEN_SAMPLES_QUERY, tests_dir)
    assert not broken, f"{len(broken)} samples are not one stack with one time span"


def _tracks_with_function(trace: Path, tests_dir: Path, function: str) -> set[str]:
    query = _TRACKS_WITH_FUNCTION_QUERY.format(function=function)
    return {row.name for row in query_trace(trace, query, tests_dir)}


def _tracks_with_call(trace: Path, tests_dir: Path, caller: str, callee: str) -> set[str]:
    query = _CALLER_TRACKS_QUERY.format(caller=caller, callee=callee)
    return {row.name for row in query_trace(trace, query, tests_dir)}


def _profile_rows(result) -> list[dict]:
    profile = result.output_dir / "sampling_cpu_clock.json"
    if not profile.is_file():
        pytest.fail(f"No {profile.name} in {result.output_dir}")
    report = json.loads(profile.read_text())["rocprofiler-systems"]
    return report["sampling_cpu_clock"]["ranks"][0]["graph"]


def _calls(rows: list[dict], caller: str, callee: str) -> bool:
    """Whether a row of ``callee`` is in the subtree of a row of ``caller``."""
    caller_depth = None
    for row in rows:
        if caller_depth is not None and row["depth"] <= caller_depth:
            caller_depth = None
        name = row["prefix"].split(">>> ", 1)[1].lstrip(" ").removeprefix("|_")
        if caller_depth is not None and name == callee:
            return True
        if caller_depth is None and name == caller:
            caller_depth = row["depth"]
    return False


def _unset_env(**settings: str) -> dict[str, str]:
    """An environment in which the user set nothing about the choice of sampler.

    To be used without a base environment: the presets set the legacy sampler, and a
    layer cannot remove a variable.
    """
    return {
        "ROCPROFSYS_CI": "ON",
        "ROCPROFSYS_CONFIG_FILE": "",
        "ROCPROFSYS_USE_PID": "OFF",
        "ROCPROFSYS_TIME_OUTPUT": "OFF",
        "ROCPROFSYS_USE_SAMPLING": "ON",
        **settings,
    }


# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture
def callstack_rocpd_env() -> dict[str, str]:
    return _callstack_env()


@pytest.fixture
def callstack_rocpd_rules(validation_rules_dir: Path) -> list[Path]:
    return [validation_rules_dir / "callstack-sampler" / "timer-sampling-rules.json"]


# =============================================================================
# Call-stack sampler tests
# =============================================================================


@pytest.mark.class_name("callstack-sampler")
class TestCallstackSampler(RocprofsysTest):

    @pytest.mark.parametrize("mode", ["sampling", "sys_run", "binary_rewrite"])
    def test_parallel_overhead(self, mode, tests_dir):
        result = self.run_test(
            mode,
            "parallel-overhead",
            env=_callstack_env(),
            run_args=PARALLEL_OVERHEAD_ARGS,
            binary_rewrite_args=["-e", "-i", "256"],
        )
        self.assert_regex(
            result, pass_regex=[SUMMARY_REGEX], fail_regex=[WORKER_FAILED_REGEX]
        )

        trace = _trace_of(result)
        _assert_sampled_tracks(trace, tests_dir, PARALLEL_OVERHEAD_THREADS)

        run, fib = "run(unsigned long, long)", "fib(long)"
        tracks = _tracks_with_function(trace, tests_dir, fib)
        assert len(tracks) == PARALLEL_OVERHEAD_THREADS, f"fib() on {tracks}"

        # Dyninst moves run() and main() of a rewritten binary into code that has no
        # symbols, so their frames have no names there.
        if mode == "binary_rewrite":
            return

        tracks = _tracks_with_call(trace, tests_dir, run, fib)
        assert len(tracks) == PARALLEL_OVERHEAD_THREADS, f"run() -> fib() on {tracks}"
        assert _main_track_name(result) in _tracks_with_call(
            trace, tests_dir, "main", run
        ), "No sample of the main thread has main() above run()"

    @pytest.mark.sampling
    def test_profile(self, tests_dir):
        result = self.run_test(
            "sampling",
            "parallel-overhead",
            env=_callstack_env(ROCPROFSYS_PROFILE="ON", ROCPROFSYS_TRACE="ON"),
            run_args=PARALLEL_OVERHEAD_ARGS,
        )
        self.assert_regex(
            result, pass_regex=[SUMMARY_REGEX], fail_regex=[WORKER_FAILED_REGEX]
        )

        rows = _profile_rows(result)
        assert _calls(rows, "run(unsigned long, long)", "fib(long)")

        # A prefix is "|<n>>>> name"; the threads are numbered in the order of their ids
        profile_ns: dict[int, int] = defaultdict(int)
        for row in rows:
            if row["depth"] == 0:
                thread = int(row["prefix"].split(">>>", 1)[0].strip("|"))
                profile_ns[thread] += row["entry"]["value"]

        trace = query_trace(_trace_of(result), _OUTERMOST_TIME_QUERY, tests_dir)
        traced = sorted(trace, key=lambda row: int(row.name.split()[1]))
        assert len(traced) == PARALLEL_OVERHEAD_THREADS
        assert sorted(profile_ns) == list(range(len(traced)))
        for thread, track in enumerate(traced):
            assert profile_ns[thread] == pytest.approx(
                track.total_ns, rel=PROFILE_TOLERANCE
            ), track.name

        for name in ("sampling_wall_clock", "sampling_percent"):
            assert not list(result.output_dir.glob(f"{name}*")), name

    @pytest.mark.sampling
    def test_time_window(self, tests_dir):
        result = self.run_test(
            "sampling",
            "parallel-overhead",
            env=_callstack_env(
                ROCPROFSYS_TRACE_DELAY=str(WINDOW_DELAY_SEC),
                ROCPROFSYS_TRACE_DURATION=str(WINDOW_DURATION_SEC),
            ),
            run_args=WINDOW_WORKLOAD_ARGS,
        )
        self.assert_regex(
            result, pass_regex=[SUMMARY_REGEX], fail_regex=[WORKER_FAILED_REGEX]
        )

        row = query_trace(_trace_of(result), _SAMPLED_SPAN_QUERY, tests_dir)[0]
        assert row.tracks == PARALLEL_OVERHEAD_THREADS, f"{row.tracks} threads sampled"
        span_sec = row.span_ns / 1.0e9
        assert span_sec <= WINDOW_DURATION_SEC + WINDOW_SLACK_SEC, (
            f"timer_sampling spans {span_sec:.3f}s, the window is "
            f"{WINDOW_DURATION_SEC}s"
        )

    @pytest.mark.sampling
    def test_fork(self):
        result = self.run_test("sampling", "fork-example", env=_callstack_env())
        self.assert_regex(
            result,
            pass_regex=[
                r"fork.. called on PID",
                # A child ran: a process whose parent is the profiled process printed
                # its line. Its later output is buffered and is lost at its exit.
                r"\[P:(\d+) T:.*ppid = \1\b",
                r"returning \(error code: 0\)",
                # the parent's summary, with at least one sample
                r"call-stack sampler: [1-9]\d* samples on \d+ threads",
            ],
            fail_regex=[WORKER_FAILED_REGEX],
        )

    @pytest.mark.sys_run
    def test_leaves_sleeps_undisturbed(self):
        result = self.run_test(
            "sys_run",
            "minimal-sleep-interrupts",
            env=_callstack_env(ROCPROFSYS_SAMPLING_FREQ="1000"),
            run_args=[str(SLEEP_ITERATIONS)],
        )
        self.assert_regex(
            result,
            pass_regex=[
                r"call-stack sampler: \d+ samples on [1-9]\d* threads",
                r"sleep_interrupts:.*interrupted=0 short_sleeps=0",
            ],
        )

    @pytest.mark.sys_run
    @pytest.mark.parametrize(
        "setting", ["ROCPROFSYS_SAMPLING_REALTIME", "ROCPROFSYS_SAMPLING_OVERFLOW"]
    )
    def test_rejects(self, setting):
        result = self.run_test(
            "sys_run",
            "parallel-overhead",
            env=_callstack_env(**{setting: "ON"}),
            fail_on_pass=True,
        )
        # one message that names both settings
        message = (
            rf"{setting} needs the legacy call-stack sampler, but "
            rf"ROCPROFSYS_USE_LEGACY_CALLSTACK_SAMPLER=OFF"
        )
        self.assert_regex(result, pass_regex=[message], use_abort_fail_regex=False)

    @pytest.mark.gpu
    @pytest.mark.sampling
    @pytest.mark.rocpd("callstack_rocpd_env")
    def test_transpose(self, callstack_rocpd_env, callstack_rocpd_rules, tests_dir):
        result = self.run_test(
            "sampling",
            "transpose",
            env=callstack_rocpd_env,
            run_args=TRANSPOSE_ARGS,
            check_target_arch=True,
        )
        self.assert_regex(
            result, pass_regex=[SUMMARY_REGEX], fail_regex=[WORKER_FAILED_REGEX]
        )
        self.assert_rocpd(result, rules_files=callstack_rocpd_rules)

        trace = _trace_of(result)
        _assert_sampled_tracks(trace, tests_dir, TRANSPOSE_THREADS)

    @pytest.mark.gpu
    @pytest.mark.sampling
    @pytest.mark.parametrize("keep_internal", ["ON", "OFF"])
    def test_internal_frames(self, keep_internal, tests_dir):
        result = self.run_test(
            "sampling",
            "transpose",
            env=_callstack_env(ROCPROFSYS_SAMPLING_KEEP_INTERNAL=keep_internal),
            run_args=TRANSPOSE_ARGS,
            check_target_arch=True,
        )
        self.assert_regex(
            result, pass_regex=[SUMMARY_REGEX], fail_regex=[WORKER_FAILED_REGEX]
        )

        rows = query_trace(_trace_of(result), _FRAME_FILES_QUERY, tests_dir)
        files = {Path(row.file).name for row in rows}
        shown = [
            library
            for library in INTERNAL_LIBRARIES
            if any(name.startswith(library) for name in files)
        ]
        assert shown == (list(INTERNAL_LIBRARIES) if keep_internal == "ON" else []), files
        assert any(name.startswith("libamdhip64") for name in files), files


# =============================================================================
# Choice of the sampler
# =============================================================================


@pytest.mark.class_name("callstack-sampler-selection")
class TestCallstackSamplerSelection(RocprofsysTest):

    @pytest.mark.sys_run
    def test_default(self):
        result = self.run_test(
            "sys_run",
            "parallel-overhead",
            env=_unset_env(),
            run_args=PARALLEL_OVERHEAD_ARGS,
            no_base_env=True,
        )
        self.assert_regex(
            result, pass_regex=[SUMMARY_REGEX], fail_regex=[LEGACY_SAMPLER_REGEX]
        )
        lines = re.findall(METRICS_REGEX, result.test_output)
        assert len(lines) == 1, f"Thread metrics lines: {lines}"

    @pytest.mark.sys_run
    def test_default_without_rocpd(self):
        result = self.run_test(
            "sys_run",
            "parallel-overhead",
            env=_unset_env(ROCPROFSYS_USE_ROCPD="OFF"),
            run_args=PARALLEL_OVERHEAD_ARGS,
            no_base_env=True,
        )
        self.assert_regex(result, pass_regex=[SUMMARY_REGEX], fail_regex=[METRICS_REGEX])

    @pytest.mark.sys_run
    @pytest.mark.parametrize(
        "setting, value",
        [
            pytest.param("ROCPROFSYS_SAMPLING_REALTIME", "ON", id="realtime"),
            pytest.param("ROCPROFSYS_SAMPLING_CPUTIME_DELAY", "0.1", id="cputime-delay"),
        ],
    )
    def test_request_selects_legacy(self, setting, value):
        result = self.run_test(
            "sys_run",
            "parallel-overhead",
            env=_unset_env(**{setting: value}),
            run_args=PARALLEL_OVERHEAD_ARGS,
            no_base_env=True,
        )
        # no line of the new sampler, and no warning about samplers
        self.assert_regex(
            result,
            pass_regex=[LEGACY_SAMPLER_REGEX],
            fail_regex=[r"call-stack sampler"],
        )

    @pytest.mark.sys_run
    def test_thread_ids_select_legacy(self, tests_dir):
        result = self.run_test(
            "sys_run",
            "parallel-overhead",
            env=_unset_env(
                ROCPROFSYS_TRACE="ON",
                ROCPROFSYS_SAMPLING_CPUTIME_TIDS="0",
                ROCPROFSYS_SAMPLING_FREQ="300",
                ROCPROFSYS_SAMPLING_DELAY="0.05",
            ),
            run_args=PARALLEL_OVERHEAD_ARGS,
            no_base_env=True,
        )
        self.assert_regex(result, pass_regex=[LEGACY_SAMPLER_REGEX])

        samples = query_trace(_trace_of(result), _SAMPLES_PER_TRACK_QUERY, tests_dir)
        tracks = [row.name for row in samples]
        assert len(tracks) == 1 and tracks[0].startswith("Thread 0 "), tracks

    @pytest.mark.sys_run
    def test_config_file_rejects(self, create_config_file):
        config_file = create_config_file(
            {
                "ROCPROFSYS_USE_LEGACY_CALLSTACK_SAMPLER": "false",
                "ROCPROFSYS_SAMPLING_REALTIME": "true",
            }
        )
        result = self.run_test(
            "sys_run",
            "parallel-overhead",
            env=_unset_env(ROCPROFSYS_CONFIG_FILE=str(config_file)),
            run_args=PARALLEL_OVERHEAD_ARGS,
            no_base_env=True,
            fail_on_pass=True,
        )
        # The application prints its thread count when it starts
        self.assert_regex(
            result,
            pass_regex=[
                r"ROCPROFSYS_SAMPLING_REALTIME needs the legacy call-stack sampler"
            ],
            fail_regex=[r"\] Threads: \d+"],
            use_abort_fail_regex=False,
        )
