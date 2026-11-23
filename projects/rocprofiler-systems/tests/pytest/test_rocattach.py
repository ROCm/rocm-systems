# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Tests for the rocprof-sys-attach binary (rocattach codepath).

Exercises a long-running HIP target (transpose in infinite mode) and runs
N attach/detach sessions against its PID. The target keeps a single output
directory across re-attaches, so each session adds a run-counter-suffixed
perfetto trace rather than a fresh per-session directory. Asserts that N
attach sessions yield at least N perfetto traces and that the target
survives all sessions.
"""

from __future__ import annotations

import contextlib
import os
import sqlite3
import subprocess
import time
from pathlib import Path

import pytest

pytestmark = [
    pytest.mark.rocattach,
    pytest.mark.gpu,
    pytest.mark.attach,
    pytest.mark.rocm,
]


@pytest.mark.parametrize("n_sessions", [1, 2, 3])
class TestRocattach:
    """Attach the rocprof-sys-attach binary to a long-running transpose target."""

    SESSION_DURATION_S = 5
    TARGET_WARMUP_S = 2
    INTER_SESSION_PAUSE_S = 1
    ATTACH_TIMEOUT_S = 60
    TARGET_TERMINATE_TIMEOUT_S = 10

    def test_attach_loop(
        self,
        n_sessions: int,
        rocprof_config,
        test_output_dir: Path,
    ) -> None:
        """Run N attach sessions sequentially against a single transpose process."""
        if rocprof_config.rocprofsys_attach is None:
            pytest.skip("rocprof-sys-attach binary not found")

        try:
            transpose = rocprof_config.get_target_executable("transpose")
        except FileNotFoundError:
            pytest.skip("transpose target not found")

        target_env = {
            **os.environ,
            "ROCP_TOOL_ATTACH": "1",
            "LD_LIBRARY_PATH": rocprof_config.get_library_path(),
        }
        target_proc = subprocess.Popen(
            [str(transpose), "2", "0"],  # 2 threads, nitr=0 (infinite)
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            cwd=str(test_output_dir),
            env=target_env,
        )

        try:
            time.sleep(self.TARGET_WARMUP_S)
            assert target_proc.poll() is None, (
                "transpose target exited before first attach "
                f"(returncode={target_proc.returncode})"
            )

            for session_idx in range(n_sessions):
                session_out = test_output_dir / f"session_{session_idx}"
                result = subprocess.run(
                    [
                        str(rocprof_config.rocprofsys_attach),
                        "-p",
                        str(target_proc.pid),
                        "-d",
                        str(self.SESSION_DURATION_S),
                        "-F",
                        "perfetto",
                        "-o",
                        str(session_out),
                    ],
                    timeout=self.ATTACH_TIMEOUT_S,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                assert result.returncode == 0, (
                    f"session {session_idx} failed (rc={result.returncode})\n"
                    f"stdout:\n{result.stdout}\n"
                    f"stderr:\n{result.stderr}"
                )
                assert target_proc.poll() is None, (
                    f"transpose target died after session {session_idx} "
                    f"(returncode={target_proc.returncode})"
                )
                time.sleep(self.INTER_SESSION_PAUSE_S)

            # Re-attaching to the same process reuses the output directory set
            # on the first attach; each session is distinguished by a run-counter
            # suffix (perfetto-trace-<pid>-<n>.pftrace), not a fresh session_N dir.
            traces = sorted(test_output_dir.rglob("perfetto-trace*.pftrace"))
            assert len(traces) >= n_sessions, (
                f"expected at least {n_sessions} perfetto-trace*.pftrace file(s) under "
                f"{test_output_dir}, found {len(traces)}: {traces}"
            )
        finally:
            if target_proc.poll() is None:
                target_proc.terminate()
                try:
                    target_proc.wait(timeout=self.TARGET_TERMINATE_TIMEOUT_S)
                except subprocess.TimeoutExpired:
                    target_proc.kill()
                    target_proc.wait()


@pytest.mark.class_name("rocattach")
class TestRocattachReattachFormat:
    """Re-attach to one target with a different output format on each session."""

    SESSION_DURATION_S = 5
    TARGET_WARMUP_S = 2
    INTER_SESSION_PAUSE_S = 1
    ATTACH_TIMEOUT_S = 60
    TARGET_TERMINATE_TIMEOUT_S = 10

    def test_reattach_uses_selected_format(
        self,
        rocprof_config,
        test_output_dir: Path,
    ) -> None:
        """Attach with ``-F rocpd`` then ``-F perfetto``; expect one output of each kind.

        Before the re-attach fix the second session reused the first session's
        format, so no perfetto trace was produced.
        """
        if rocprof_config.rocprofsys_attach is None:
            pytest.skip("rocprof-sys-attach binary not found")

        try:
            transpose = rocprof_config.get_target_executable("transpose")
        except FileNotFoundError:
            pytest.skip("transpose target not found")

        target_env = {
            **os.environ,
            "ROCP_TOOL_ATTACH": "1",
            "LD_LIBRARY_PATH": rocprof_config.get_library_path(),
        }
        target_proc = subprocess.Popen(
            [str(transpose), "2", "0"],  # 2 threads, nitr=0 (infinite)
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            cwd=str(test_output_dir),
            env=target_env,
        )

        try:
            time.sleep(self.TARGET_WARMUP_S)
            assert target_proc.poll() is None, (
                "transpose target exited before first attach "
                f"(returncode={target_proc.returncode})"
            )

            for output_format in ("rocpd", "perfetto"):
                result = subprocess.run(
                    [
                        str(rocprof_config.rocprofsys_attach),
                        "-p",
                        str(target_proc.pid),
                        "-d",
                        str(self.SESSION_DURATION_S),
                        "-F",
                        output_format,
                        "-o",
                        str(test_output_dir / "attach_output"),
                    ],
                    timeout=self.ATTACH_TIMEOUT_S,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                assert result.returncode == 0, (
                    f"-F {output_format} session failed (rc={result.returncode})\n"
                    f"stdout:\n{result.stdout}\n"
                    f"stderr:\n{result.stderr}"
                )
                assert target_proc.poll() is None, (
                    f"transpose target died after the -F {output_format} session "
                    f"(returncode={target_proc.returncode})"
                )
                time.sleep(self.INTER_SESSION_PAUSE_S)

            databases = sorted(test_output_dir.rglob("rocpd-*.db"))
            traces = sorted(test_output_dir.rglob("perfetto-trace*.pftrace"))
            assert len(databases) == 1, (
                f"expected exactly one rocpd-*.db under {test_output_dir} "
                f"(from the -F rocpd session), found {len(databases)}: {databases}"
            )
            assert len(traces) == 1, (
                f"expected exactly one perfetto-trace*.pftrace under {test_output_dir} "
                f"(from the -F perfetto session), found {len(traces)}: {traces}"
            )
        finally:
            if target_proc.poll() is None:
                target_proc.terminate()
                try:
                    target_proc.wait(timeout=self.TARGET_TERMINATE_TIMEOUT_S)
                except subprocess.TimeoutExpired:
                    target_proc.kill()
                    target_proc.wait()


def _counter_event_count(database: Path, counter: str) -> int:
    """Count the samples of ``counter`` (any dimension instance) in a rocpd database."""
    with contextlib.closing(
        sqlite3.connect(f"file:{database}?mode=ro", uri=True)
    ) as connection:
        (count,) = connection.execute(
            "SELECT COUNT(*) FROM rocpd_pmc_event AS event "
            "JOIN pmc_info AS info ON event.pmc_id = info.id "
            "WHERE info.name LIKE ?",
            (f"{counter}%",),
        ).fetchone()
    return count


@pytest.mark.class_name("rocattach")
class TestRocattachReattachCounters:
    """Re-attach to one target while device-wide GPU counters are sampled."""

    GPU_PERF_COUNTER = "GRBM_COUNT"
    SESSION_DURATION_S = 5
    TARGET_WARMUP_S = 2
    INTER_SESSION_PAUSE_S = 1
    ATTACH_TIMEOUT_S = 60
    TARGET_TERMINATE_TIMEOUT_S = 10

    def test_reattach_keeps_counter_sampling(
        self,
        rocprof_config,
        test_output_dir: Path,
    ) -> None:
        """Two ``-F rocpd`` sessions must both record the GPU counter.

        The counter contexts last as long as the target. A second attach used to
        start a context whose callback data was already freed, which killed the
        target, and a surviving second session recorded no counter samples.
        """
        if rocprof_config.rocprofsys_attach is None:
            pytest.skip("rocprof-sys-attach binary not found")

        try:
            transpose = rocprof_config.get_target_executable("transpose")
        except FileNotFoundError:
            pytest.skip("transpose target not found")

        target_env = {
            **os.environ,
            "ROCP_TOOL_ATTACH": "1",
            "LD_LIBRARY_PATH": rocprof_config.get_library_path(),
        }
        attach_env = {
            **os.environ,
            "ROCPROFSYS_GPU_PERF_COUNTERS": self.GPU_PERF_COUNTER,
        }
        target_proc = subprocess.Popen(
            [str(transpose), "2", "0"],  # 2 threads, nitr=0 (infinite)
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            cwd=str(test_output_dir),
            env=target_env,
        )

        try:
            time.sleep(self.TARGET_WARMUP_S)
            assert target_proc.poll() is None, (
                "transpose target exited before first attach "
                f"(returncode={target_proc.returncode})"
            )

            for session_idx in range(2):
                result = subprocess.run(
                    [
                        str(rocprof_config.rocprofsys_attach),
                        "-p",
                        str(target_proc.pid),
                        "-d",
                        str(self.SESSION_DURATION_S),
                        "-F",
                        "rocpd",
                        "-o",
                        str(test_output_dir / "attach_output"),
                    ],
                    timeout=self.ATTACH_TIMEOUT_S,
                    capture_output=True,
                    text=True,
                    check=False,
                    env=attach_env,
                )
                assert result.returncode == 0, (
                    f"session {session_idx} failed (rc={result.returncode})\n"
                    f"stdout:\n{result.stdout}\n"
                    f"stderr:\n{result.stderr}"
                )
                assert target_proc.poll() is None, (
                    f"transpose target died after session {session_idx} "
                    f"(returncode={target_proc.returncode})"
                )
                time.sleep(self.INTER_SESSION_PAUSE_S)

            databases = sorted(test_output_dir.rglob("rocpd-*.db"))
            assert len(databases) == 2, (
                f"expected one rocpd-*.db per session under {test_output_dir}, "
                f"found {len(databases)}: {databases}"
            )

            counts = [
                _counter_event_count(database, self.GPU_PERF_COUNTER)
                for database in databases
            ]
            if counts[0] == 0:
                pytest.skip(f"{self.GPU_PERF_COUNTER} produced no samples on this GPU")
            assert counts[1] > 0, (
                f"the re-attached session recorded no {self.GPU_PERF_COUNTER} "
                f"samples; samples per session database: "
                f"{dict(zip((db.name for db in databases), counts))}"
            )
        finally:
            if target_proc.poll() is None:
                target_proc.terminate()
                try:
                    target_proc.wait(timeout=self.TARGET_TERMINATE_TIMEOUT_S)
                except subprocess.TimeoutExpired:
                    target_proc.kill()
                    target_proc.wait()


@pytest.mark.class_name("rocattach")
class TestRocattachMultiPid:
    """Attach one rocprof-sys-attach invocation to several transpose targets."""

    N_TARGETS = 3
    SESSION_DURATION_S = 5
    TARGET_WARMUP_S = 2
    ATTACH_TIMEOUT_S = 60
    TARGET_TERMINATE_TIMEOUT_S = 10

    def test_attach_multiple_pids(
        self,
        rocprof_config,
        test_output_dir: Path,
    ) -> None:
        """Attach to N targets with a single ``-p a,b,c`` and expect one trace per PID."""
        if rocprof_config.rocprofsys_attach is None:
            pytest.skip("rocprof-sys-attach binary not found")

        try:
            transpose = rocprof_config.get_target_executable("transpose")
        except FileNotFoundError:
            pytest.skip("transpose target not found")

        target_env = {**os.environ, "ROCP_TOOL_ATTACH": "1"}
        targets = [
            subprocess.Popen(
                [str(transpose), "2", "0"],  # 2 threads, nitr=0 (infinite)
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                cwd=str(test_output_dir),
                env=target_env,
            )
            for _ in range(self.N_TARGETS)
        ]

        try:
            time.sleep(self.TARGET_WARMUP_S)
            for target in targets:
                assert target.poll() is None, (
                    "transpose target exited before attach "
                    f"(returncode={target.returncode})"
                )

            pids = [target.pid for target in targets]
            result = subprocess.run(
                [
                    str(rocprof_config.rocprofsys_attach),
                    "-p",
                    ",".join(str(pid) for pid in pids),
                    "-d",
                    str(self.SESSION_DURATION_S),
                    "-F",
                    "perfetto",
                    "-o",
                    str(test_output_dir / "multi_pid"),
                ],
                timeout=self.ATTACH_TIMEOUT_S,
                capture_output=True,
                text=True,
                check=False,
            )
            assert result.returncode == 0, (
                f"multi-pid attach failed (rc={result.returncode})\n"
                f"stdout:\n{result.stdout}\n"
                f"stderr:\n{result.stderr}"
            )

            for target in targets:
                assert target.poll() is None, (
                    f"transpose target {target.pid} died after detach "
                    f"(returncode={target.returncode})"
                )

            # Output files are named after the PID, so each target must own a trace.
            for pid in pids:
                traces = list(test_output_dir.rglob(f"perfetto-trace-{pid}*.pftrace"))
                assert traces, (
                    f"no perfetto trace for pid {pid} under {test_output_dir}; "
                    f"found {sorted(test_output_dir.rglob('*.pftrace'))}"
                )
        finally:
            for target in targets:
                if target.poll() is None:
                    target.terminate()
            for target in targets:
                try:
                    target.wait(timeout=self.TARGET_TERMINATE_TIMEOUT_S)
                except subprocess.TimeoutExpired:
                    target.kill()
                    target.wait()


@pytest.mark.class_name("rocattach")
class TestRocattachPartialAttach:
    """One PID in ``-p`` cannot be attached; the others must still be profiled."""

    SESSION_DURATION_S = 3
    TARGET_WARMUP_S = 2
    ATTACH_TIMEOUT_S = 60
    TARGET_TERMINATE_TIMEOUT_S = 10

    def test_detaches_attached_targets_when_one_pid_fails(
        self,
        rocprof_config,
        test_output_dir: Path,
    ) -> None:
        """A failed attach must not leave the successfully attached target hanging.

        The tool exits non-zero because one attach failed, but the live target is
        still detached (and therefore finalized) after ``-d`` seconds, so its trace
        exists and the process keeps running.
        """
        if rocprof_config.rocprofsys_attach is None:
            pytest.skip("rocprof-sys-attach binary not found")

        try:
            transpose = rocprof_config.get_target_executable("transpose")
        except FileNotFoundError:
            pytest.skip("transpose target not found")

        # pid_max + 1 can never name a live process, so this attach always fails.
        dead_pid = int(Path("/proc/sys/kernel/pid_max").read_text().strip()) + 1

        target_env = {**os.environ, "ROCP_TOOL_ATTACH": "1"}
        target = subprocess.Popen(
            [str(transpose), "2", "0"],  # 2 threads, nitr=0 (infinite)
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            cwd=str(test_output_dir),
            env=target_env,
        )

        try:
            time.sleep(self.TARGET_WARMUP_S)
            assert target.poll() is None, (
                "transpose target exited before attach "
                f"(returncode={target.returncode})"
            )

            result = subprocess.run(
                [
                    str(rocprof_config.rocprofsys_attach),
                    "-p",
                    f"{target.pid},{dead_pid}",
                    "-d",
                    str(self.SESSION_DURATION_S),
                    "-F",
                    "perfetto",
                    "-o",
                    str(test_output_dir / "partial_attach"),
                ],
                timeout=self.ATTACH_TIMEOUT_S,
                capture_output=True,
                text=True,
                check=False,
            )
            assert result.returncode != 0, (
                "attach reported success although one PID could not be attached\n"
                f"stdout:\n{result.stdout}\n"
                f"stderr:\n{result.stderr}"
            )

            assert target.poll() is None, (
                f"transpose target {target.pid} died after detach "
                f"(returncode={target.returncode})"
            )

            traces = list(test_output_dir.rglob(f"perfetto-trace-{target.pid}*.pftrace"))
            assert traces, (
                f"no perfetto trace for pid {target.pid} under {test_output_dir}: "
                "the attached target was not detached after the other PID failed\n"
                f"stdout:\n{result.stdout}\n"
                f"stderr:\n{result.stderr}"
            )
        finally:
            if target.poll() is None:
                target.terminate()
                try:
                    target.wait(timeout=self.TARGET_TERMINATE_TIMEOUT_S)
                except subprocess.TimeoutExpired:
                    target.kill()
                    target.wait()
