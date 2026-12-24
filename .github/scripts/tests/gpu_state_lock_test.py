# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Tests for gpu-state-lock.sh.

Each step is a separate bash process, as in a workflow, with LSTT_GPU_LOCK_DIR
pointing at a temporary directory.
"""

import os
import signal
import subprocess
import time
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "gpu-state-lock.sh"


@pytest.fixture
def lock_dir(tmp_path: Path) -> Path:
    path = tmp_path / "locks"
    path.mkdir()
    return path


def start(body: str, lock_dir: Path | None, name: str = "job") -> subprocess.Popen:
    env = {**os.environ, "RUNNER_NAME": name}
    env.pop("GPU_LOCK_HELD_SINCE", None)
    env.pop("GITHUB_STEP_SUMMARY", None)
    if lock_dir is not None:
        env["LSTT_GPU_LOCK_DIR"] = str(lock_dir)
    else:
        env["LSTT_GPU_LOCK_DIR"] = "/nonexistent/lstt-ci-locks"
    return subprocess.Popen(
        ["bash", "-c", f". {SCRIPT}; {body}"],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )


def run(body: str, lock_dir: Path | None, name: str = "job") -> tuple[int, str, float]:
    began = time.monotonic()
    proc = start(body, lock_dir, name)
    out, _ = proc.communicate(timeout=30)
    return proc.returncode, out, time.monotonic() - began


def holder(
    lock_dir: Path, mode: str, seconds: int, name: str = "holder"
) -> subprocess.Popen:
    """A step that takes the lock, then keeps it for `seconds`."""
    proc = start(f"gpu_lock {mode} 10 && echo HELD && sleep {seconds}", lock_dir, name)
    for line in iter(proc.stdout.readline, ""):
        if line.strip() == "HELD":
            return proc
    raise AssertionError("holder never took the lock")


def stop(proc: subprocess.Popen) -> None:
    if proc.poll() is None:
        os.killpg(proc.pid, signal.SIGKILL)
    proc.communicate()


def test_without_the_lock_directory_it_is_a_no_op():
    rc, out, _ = run("gpu_lock exclusive 3", None)
    assert rc == 0
    assert "without the host GPU lock" in out


def test_a_bad_mode_is_rejected(lock_dir):
    rc, out, _ = run("gpu_lock sideways 3", lock_dir)
    assert rc == 2
    assert "bad mode" in out


def test_shared_waits_behind_exclusive_and_names_the_holder(lock_dir):
    held = holder(lock_dir, "exclusive", 20, "writer-1")
    try:
        rc, out, took = run("gpu_lock shared 2", lock_dir)
    finally:
        stop(held)
    assert rc == 1
    assert "::error::Timed out" in out
    assert "writer-1" in out
    assert took < 5


def test_the_lock_is_free_once_the_holding_step_ends(lock_dir):
    rc, _, _ = run("gpu_lock exclusive 3", lock_dir)
    assert rc == 0
    rc, out, _ = run("gpu_lock exclusive 3", lock_dir)
    assert rc == 0
    assert "Acquired host GPU lock (exclusive)" in out


def test_a_killed_holder_frees_the_lock(lock_dir):
    held = holder(lock_dir, "exclusive", 60)
    stop(held)
    rc, _, took = run("gpu_lock exclusive 5", lock_dir)
    assert rc == 0
    assert took < 3


def test_two_shared_holders_run_together(lock_dir):
    held = holder(lock_dir, "shared", 20)
    try:
        rc, out, _ = run("gpu_lock shared 3", lock_dir)
    finally:
        stop(held)
    assert rc == 0
    assert "Acquired host GPU lock (shared)" in out


def test_a_writer_waits_for_readers(lock_dir):
    held = holder(lock_dir, "shared", 20)
    try:
        rc, out, _ = run("gpu_lock exclusive 2", lock_dir)
    finally:
        stop(held)
    assert rc == 1
    assert "::error::Timed out" in out


def test_a_waiting_writer_blocks_new_readers(lock_dir):
    reader = holder(lock_dir, "shared", 20)
    writer = start("gpu_lock exclusive 15", lock_dir, "writer")
    try:
        time.sleep(1)
        rc, out, _ = run("gpu_lock shared 2", lock_dir)
    finally:
        stop(reader)
        stop(writer)
    assert rc == 1
    assert "::error::Timed out" in out


def test_one_deadline_covers_the_turnstile_and_the_lock(lock_dir):
    held = holder(lock_dir, "exclusive", 30)
    first = start(
        "gpu_lock exclusive 3", lock_dir, "first"
    )  # holds the turnstile for 3 s
    try:
        time.sleep(0.7)
        rc, _, took = run("gpu_lock shared 4", lock_dir)
    finally:
        stop(held)
        stop(first)
    assert rc == 1
    assert took < 5.5


def test_a_killed_waiter_does_not_take_the_lock_later(lock_dir):
    held = holder(lock_dir, "exclusive", 30)
    waiter = start("gpu_lock exclusive 60", lock_dir, "waiter")
    time.sleep(1)
    stop(waiter)
    stop(held)
    rc, out, took = run("gpu_lock exclusive 3", lock_dir)
    assert rc == 0
    assert took < 3


def test_a_second_lock_in_one_step_is_rejected_and_unlock_releases(lock_dir):
    rc, out, _ = run(
        "gpu_lock exclusive 3 >/dev/null; gpu_lock shared 1; echo second=$?; gpu_unlock",
        lock_dir,
    )
    assert "already holds the host GPU lock" in out
    assert "second=1" in out
    assert "Released host GPU lock" in out


def test_a_lock_directory_that_cannot_be_written_fails_at_once(lock_dir):
    if os.geteuid() == 0:
        pytest.skip("root can write to any directory")
    lock_dir.chmod(0o555)
    try:
        rc, out, took = run("gpu_lock exclusive 5", lock_dir)
    finally:
        lock_dir.chmod(0o755)
    assert rc == 1
    assert "::error::Cannot write" in out
    assert took < 3
