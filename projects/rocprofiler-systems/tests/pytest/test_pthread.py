# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""
pthread tests
"""

from __future__ import annotations

import re

import pytest
from conftest import RocprofsysTest, get_rocprof_config

pytestmark = [pytest.mark.pthreads]


def get_thread_limit() -> int:
    """Compile-time thread limit, or skip when rocprof-sys-avail cannot report it."""
    thread_limit = get_rocprof_config().capabilities.max_threads
    if not thread_limit:
        pytest.skip(
            "Could not determine ROCPROFSYS_MAX_THREADS from "
            "'rocprof-sys-avail --max-threads'"
        )
    return thread_limit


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
# thread registry tests
# =============================================================================

# Workload for the registration log test: the 4 workers each run fib(30) once.
REGISTRY_WORKERS = 4
REGISTRY_FIB = "30"

# Failures the registry raises when a thread is added twice or removed unknown.
REGISTRY_FAIL_REGEX = [r"logic_error", r"already registered", r"not registered"]

_APPLICATION_RE = re.compile(r"Thread (\d+) registered as application")
_UNREGISTERED_RE = re.compile(r"Thread (\d+) unregistered")
_INTERNAL_RE = re.compile(r"Thread (\d+) (?:internal|excluded): ")
_ELIGIBLE_RE = re.compile(r"Thread (\d+) eligible for sampling")
_MAIN_RE = re.compile(r"Thread (\d+) registered as application \(main thread\)")


@pytest.fixture
def thread_registry_env() -> dict[str, str]:
    """Environment variables for thread registry tests."""
    return {
        "ROCPROFSYS_USE_SAMPLING": "ON",
        "ROCPROFSYS_USE_PROCESS_SAMPLING": "OFF",
        "ROCPROFSYS_LOG_LEVEL": "debug",
    }


@pytest.fixture
def thread_churn_env() -> dict[str, str]:
    """Environment variables for the thread churn test."""
    return {
        "ROCPROFSYS_USE_SAMPLING": "ON",
        "ROCPROFSYS_SAMPLING_FREQ": "250",
        "ROCPROFSYS_USE_PROCESS_SAMPLING": "OFF",
        "ROCPROFSYS_LOG_LEVEL": "debug",
    }


def _tids(pattern: re.Pattern[str], output: str) -> list[str]:
    return pattern.findall(output)


class TestThreadRegistry(RocprofsysTest):
    @pytest.mark.parametrize("mode", ["sampling", "sys_run"])
    def test_thread_origin(self, mode, thread_registry_env):
        result = self.run_test(
            mode,
            "parallel-overhead-locks",
            env=thread_registry_env,
            run_args=[REGISTRY_FIB, str(REGISTRY_WORKERS), "1"],
        )
        self.assert_regex(
            result,
            mode,
            pass_regex=[r"Thread registry at finalization: application: \[\d+\]"],
            fail_regex=REGISTRY_FAIL_REGEX,
        )

        output = result.test_output
        workers = set(_tids(_ELIGIBLE_RE, output))
        assert len(workers) == REGISTRY_WORKERS, f"workers: {sorted(workers)}"

        registered = set(_tids(_APPLICATION_RE, output))
        unregistered = set(_tids(_UNREGISTERED_RE, output))
        assert workers <= registered, "worker not registered as application"
        assert workers <= unregistered, "worker not unregistered"

        internal = set(_tids(_INTERNAL_RE, output))
        assert internal, "no internal thread logged"
        assert not internal & registered, "internal thread registered as application"


# Thread-limit workload: threads are created CHURN_CONCURRENCY at a time and joined,
# so each thread registers and unregisters while later ones are still being created.
CHURN_FIB = 15
CHURN_CONCURRENCY = 2


@pytest.mark.class_name("thread-limit")
class TestThreadRegistryChurn(RocprofsysTest):
    @pytest.mark.parametrize("mode", ["sampling", "sys_run"])
    def test_thread_churn(self, mode, thread_churn_env):
        # Half the compile-time thread limit: threads past the limit are created
        # unwrapped and never registered. TID reuse was not observed at this count:
        # the kernel allocates TIDs cyclically up to kernel.pid_max (4194304 on the
        # measured host), far more than the limit allows, so this proves
        # register/unregister pairing under churn and not reuse.
        thread_count = get_thread_limit() // 2
        result = self.run_test(
            mode,
            "thread-limit",
            env=thread_churn_env,
            run_args=[str(CHURN_FIB), str(CHURN_CONCURRENCY), str(thread_count)],
        )
        self.assert_regex(result, mode, fail_regex=REGISTRY_FAIL_REGEX)

        output = result.test_output
        registered = _tids(_APPLICATION_RE, output)
        unregistered = _tids(_UNREGISTERED_RE, output)
        main_thread = _tids(_MAIN_RE, output)
        assert len(main_thread) == 1, f"main thread lines: {main_thread}"
        # Every workload thread is joined before finalization, so its pair is logged.
        assert len(registered) == len(unregistered) + len(
            main_thread
        ), f"registered={len(registered)} unregistered={len(unregistered)}"
        assert len(registered) >= thread_count
