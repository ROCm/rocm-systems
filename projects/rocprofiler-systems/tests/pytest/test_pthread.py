# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""
pthread tests
"""

from __future__ import annotations

import pytest
from conftest import RocprofsysTest

pytestmark = [pytest.mark.pthreads]


# =============================================================================
# pthread fixtures
# =============================================================================


@pytest.fixture
def pthread_env(lock_env) -> dict[str, str]:
    """Environment variables for pthread tests."""
    env = lock_env
    env["ROCPROFSYS_PROFILE"] = "ON"
    env["ROCPROFSYS_TRACE"] = "ON"
    env["ROCPROFSYS_COLLAPSE_THREADS"] = "OFF"
    env["ROCPROFSYS_SAMPLING_REALTIME"] = "ON"
    env["ROCPROFSYS_SAMPLING_REALTIME_FREQ"] = "10"
    env["ROCPROFSYS_SAMPLING_REALTIME_TIDS"] = "0"
    env["ROCPROFSYS_SAMPLING_KEEP_INTERNAL"] = "OFF"
    return env


@pytest.fixture
def pthread_timemory_env(lock_env) -> dict[str, str]:
    """Environment variables for pthread timemory tests."""
    env = lock_env
    env["ROCPROFSYS_FLAT_PROFILE"] = "ON"
    env["ROCPROFSYS_PROFILE"] = "ON"
    env["ROCPROFSYS_SAMPLING_KEEP_INTERNAL"] = "OFF"
    return env


# =============================================================================
# pthread tests
# =============================================================================


class TestPthreads(RocprofsysTest):
    OVERHEAD_LOCKS_PASS_REGEX = (
        (
            r"wall_clock .*"
            r"\|_pthread_create .* 4 .*"
            r"\|_pthread_mutex_lock .* 1000 .*"
            r"\|_pthread_mutex_unlock .* 1000 .*"
            r"\|_pthread_mutex_lock .* 1000 .*"
            r"\|_pthread_mutex_unlock .* 1000 .*"
            r"\|_pthread_mutex_lock .* 1000 .*"
            r"\|_pthread_mutex_unlock .* 1000 .*"
            r"\|_pthread_mutex_lock .* 1000 .*"
            r"\|_pthread_mutex_unlock .* 1000"
        ),
    )
    OVERHEAD_LOCKS_TIMEMORY_PASS_REGEX = (
        (
            r"start_thread (.*) 4 (.*) "
            r"pthread_mutex_lock (.*) 4000 (.*) "
            r"pthread_mutex_unlock (.*) 4000"
        ),
    )

    @pytest.mark.parametrize(
        "mode",
        ["baseline", "sampling", "binary_rewrite", "runtime_instrument", "sys_run"],
    )
    def test_parallel_overhead_locks(self, mode, pthread_env):
        result = self.run_test(
            mode,
            "parallel-overhead-locks",
            env=pthread_env,
            binary_rewrite_args=["-e", "-i", "256"],
            runtime_instrument_args=["-e", "-i", "256"],
            run_args=["30", "4", "1000"],
        )
        self.assert_regex(
            result,
            mode,
            binary_rewrite_pass_regex=self.OVERHEAD_LOCKS_PASS_REGEX,
            runtime_instrument_pass_regex=self.OVERHEAD_LOCKS_PASS_REGEX,
        )

    @pytest.mark.parametrize(
        "mode", ["baseline", "sampling", "binary_rewrite", "sys_run"]
    )
    def test_parallel_overhead_locks_timemory(self, mode, pthread_timemory_env):
        timemory_binary_rewrite_args = [
            "-e",
            "-v",
            "2",
            "--min-instructions=32",
            "--dyninst-options",
            "InstrStackFrames",
            "SaveFPR",
            "TrampRecursive",
        ]
        result = self.run_test(
            mode,
            "parallel-overhead-locks",
            env=pthread_timemory_env,
            binary_rewrite_args=timemory_binary_rewrite_args,
            run_args=["10", "4", "1000"],
        )
        self.assert_regex(
            result,
            mode,
            binary_rewrite_pass_regex=self.OVERHEAD_LOCKS_TIMEMORY_PASS_REGEX,
        )


# =============================================================================
# thread monitor tests
# =============================================================================

# Each worker must outlive several monitor scans (100 ms period) to be observed.
THREAD_MONITOR_FIB = "42"
THREAD_MONITOR_WORKERS = 4


@pytest.fixture
def thread_monitor_env() -> dict[str, str]:
    """Environment variables for thread monitor tests."""
    return {
        "ROCPROFSYS_USE_SAMPLING": "ON",
        "ROCPROFSYS_USE_PROCESS_SAMPLING": "OFF",
        "ROCPROFSYS_LOG_LEVEL": "debug",
    }


THREAD_MONITOR_PASS_REGEX = [
    r"Thread \d+ 'parallel-overhe' application started",
    r"Thread \d+ 'omni\.thread_mon' internal started",
    *(
        rf"Thread \d+ 'Thread {worker}' application {event}"
        for worker in range(1, THREAD_MONITOR_WORKERS + 1)
        for event in ("started", "exited")
    ),
]
THREAD_MONITOR_FAIL_REGEX = [
    r"Thread \d+ 'omni\.\w+' application",
    r"Thread \d+ 'Thread \d+' internal",
]


class TestThreadMonitor(RocprofsysTest):
    @pytest.mark.parametrize("mode", ["sampling", "sys_run"])
    def test_thread_origin(self, mode, thread_monitor_env):
        result = self.run_test(
            mode,
            "parallel-overhead-locks",
            env=thread_monitor_env,
            run_args=[THREAD_MONITOR_FIB, str(THREAD_MONITOR_WORKERS), "1"],
        )
        self.assert_regex(
            result,
            mode,
            pass_regex=THREAD_MONITOR_PASS_REGEX,
            fail_regex=THREAD_MONITOR_FAIL_REGEX,
        )
