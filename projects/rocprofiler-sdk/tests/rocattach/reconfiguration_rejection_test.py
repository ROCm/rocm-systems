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
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

TIMEOUT_SECONDS = 30
NUM_STREAMS = 2
ITERATIONS_PER_PHASE = 3


def _wait_for(path, process=None):
    deadline = time.monotonic() + TIMEOUT_SECONDS
    while time.monotonic() < deadline:
        if path.exists():
            return
        if process is not None and process.poll() is not None:
            raise RuntimeError(
                f"phased workload exited with status {process.returncode} "
                f"before creating {path}"
            )
        time.sleep(0.05)
    raise RuntimeError(f"timed out waiting for {path}")


def _run_phase(kernels):
    if kernels.hip_kernels_create_streams(NUM_STREAMS) != 0:
        raise RuntimeError("hip_kernels_create_streams failed")
    for _ in range(ITERATIONS_PER_PHASE):
        for stream in range(NUM_STREAMS):
            if kernels.hip_kernels_launch(stream) != 0:
                raise RuntimeError(f"hip_kernels_launch({stream}) failed")
    if kernels.hip_kernels_synchronize() != 0:
        raise RuntimeError("hip_kernels_synchronize failed")
    kernels.hip_kernels_destroy_streams()


def _wait_for_attach_thread(process):
    deadline = time.monotonic() + TIMEOUT_SECONDS
    task_dir = Path(f"/proc/{process.pid}/task")
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(
                f"target exited with status {process.returncode} before attachment"
            )
        for comm in task_dir.glob("*/comm"):
            try:
                if comm.read_text().strip() == "rocp-bg-attach":
                    return
            except OSError:
                pass
        time.sleep(0.05)
    raise RuntimeError("timed out waiting for attachment listener")


def _load_rocattach(path):
    library = ctypes.CDLL(path)
    library.rocattach_attach.argtypes = [ctypes.c_int]
    library.rocattach_attach.restype = ctypes.c_int
    library.rocattach_detach.argtypes = [ctypes.c_int]
    library.rocattach_detach.restype = ctypes.c_int
    return library


def _output_files(output_dir):
    return {path for path in output_dir.glob("*_results.json") if path.is_file()}


def _validate_output(path, target_pid):
    data = json.loads(path.read_text(encoding="utf-8"))
    payload = data.get("rocprofiler-sdk-tool")
    entries = payload if isinstance(payload, list) else [payload]
    entry = next(
        (
            item
            for item in entries
            if isinstance(item, dict)
            and item.get("metadata", {}).get("pid") == target_pid
        ),
        None,
    )
    if entry is None:
        raise RuntimeError(f"{path} has no metadata for target PID {target_pid}")
    records = entry.get("buffer_records", {}).get("kernel_dispatch", [])
    if not records:
        raise RuntimeError(f"{path} contains no kernel dispatch records")
    return len(records)


def _wait_for_output(output_dir, previous, target_pid):
    deadline = time.monotonic() + TIMEOUT_SECONDS
    last_error = None
    while time.monotonic() < deadline:
        created = _output_files(output_dir) - previous
        if len(created) > 1:
            raise RuntimeError(f"attachment created multiple output files: {created}")
        if created:
            path = next(iter(created))
            try:
                return path, _validate_output(path, target_pid)
            except (OSError, json.JSONDecodeError, RuntimeError) as error:
                last_error = error
        time.sleep(0.05)
    if last_error is not None:
        raise RuntimeError(f"attachment output did not become valid: {last_error}")
    raise RuntimeError("timed out waiting for attachment output")


def _fingerprint(path):
    stat = path.stat()
    return stat.st_mtime_ns, stat.st_size, hashlib.sha256(path.read_bytes()).digest()


def _configure_profile(args, output_dir, output_name, synchronous, output_format="json"):
    os.environ["ROCPROF_ATTACH_TOOL_LIBRARY"] = args.tool
    os.environ["ROCPROF_KERNEL_TRACE"] = "1"
    os.environ.pop("ROCPROF_HIP_RUNTIME_API_TRACE", None)
    os.environ["ROCPROF_OUTPUT_PATH"] = str(output_dir)
    os.environ["ROCPROF_OUTPUT_FILE_NAME"] = output_name
    os.environ["ROCPROF_OUTPUT_FORMAT"] = output_format
    if synchronous:
        os.environ["ROCPROF_ATTACH_OUTPUT_GENERATION_SYNC"] = "1"
    else:
        os.environ.pop("ROCPROF_ATTACH_OUTPUT_GENERATION_SYNC", None)


def _set_environment(changes):
    previous = {name: os.environ.get(name) for name in changes}
    for name, value in changes.items():
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value
    return previous


def _restore_environment(previous):
    for name, value in previous.items():
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value


def _child(args):
    sync_dir = Path(args.sync_dir)
    kernels = ctypes.CDLL(args.kernels, mode=ctypes.RTLD_GLOBAL)
    _run_phase(kernels)
    (sync_dir / "phase-1.done").touch()

    phase = 2
    while True:
        run_path = sync_dir / f"phase-{phase}.run"
        stop_path = sync_dir / "stop"
        deadline = time.monotonic() + TIMEOUT_SECONDS
        while time.monotonic() < deadline:
            if stop_path.exists():
                return 0
            if run_path.exists():
                _run_phase(kernels)
                (sync_dir / f"phase-{phase}.done").touch()
                phase += 1
                break
            time.sleep(0.05)
        else:
            raise RuntimeError(f"timed out waiting to run workload phase {phase}")


def _launch_target(args, output_dir):
    sync_dir = output_dir / "sync"
    sync_dir.mkdir(parents=True, exist_ok=True)
    for path in sync_dir.iterdir():
        if path.is_file():
            path.unlink()

    child_env = os.environ.copy()
    child_env["ROCP_TOOL_ATTACH"] = "1"
    child_env.pop("ROCPROF_KERNEL_TRACE", None)
    child_env.pop("ROCPROF_HIP_RUNTIME_API_TRACE", None)
    command = [
        sys.executable,
        __file__,
        "--child",
        "--kernels",
        args.kernels,
        "--sync-dir",
        str(sync_dir),
    ]
    return subprocess.Popen(command, env=child_env), sync_dir


def _run_target_phase(target, sync_dir, phase):
    (sync_dir / f"phase-{phase}.run").touch()
    _wait_for(sync_dir / f"phase-{phase}.done", target)


def _stop_target(target, sync_dir):
    if target.poll() is not None:
        return
    (sync_dir / "stop").touch()
    try:
        target.wait(timeout=TIMEOUT_SECONDS)
    except subprocess.TimeoutExpired:
        target.send_signal(signal.SIGINT)
        try:
            target.wait(timeout=TIMEOUT_SECONDS)
        except subprocess.TimeoutExpired:
            target.kill()
            target.wait()


def _expect_rejected_configuration(
    label,
    changes,
    target,
    output_dir,
    initial_path,
    initial_fingerprint,
    rocattach,
):
    attempted_changes = {
        **changes,
        "ROCPROF_OUTPUT_FILE_NAME": f"rejected_{label}",
    }
    previous = _set_environment(attempted_changes)
    before_rejection = _output_files(output_dir)
    try:
        if rocattach.rocattach_attach(target.pid) == 0:
            raise RuntimeError(f"{label} configuration change unexpectedly succeeded")
    finally:
        _restore_environment(previous)

    if target.poll() is not None:
        raise RuntimeError(
            f"{label} configuration change terminated target with "
            f"status {target.returncode}"
        )
    if (
        _output_files(output_dir) != before_rejection
        or _fingerprint(initial_path) != initial_fingerprint
    ):
        raise RuntimeError(f"{label} configuration change created or modified output")


def _run_reconfiguration(args, output_dir, rocattach):
    target, sync_dir = _launch_target(args, output_dir)

    try:
        _wait_for(sync_dir / "phase-1.done", target)
        _wait_for_attach_thread(target)

        _configure_profile(args, output_dir, "initial", True)
        initial_files = _output_files(output_dir)
        if rocattach.rocattach_attach(target.pid) != 0:
            raise RuntimeError("initial attachment failed")
        _run_target_phase(target, sync_dir, 2)
        if rocattach.rocattach_detach(target.pid) != 0:
            raise RuntimeError("initial detachment failed")
        initial_path, initial_records = _wait_for_output(
            output_dir, initial_files, target.pid
        )
        initial_fingerprint = _fingerprint(initial_path)

        rejected_configurations = (
            ("service", {"ROCPROF_HIP_RUNTIME_API_TRACE": "1"}),
            (
                "pmc-groups",
                {"ROCPROF_COUNTER_GROUPS": "pmc: SQ_WAVES\npmc: GRBM_COUNT"},
            ),
            ("spm-interval", {"ROCPROF_SPM_SAMPLE_INTERVAL": "2"}),
            ("pc-sampling-interval", {"ROCPROF_PC_SAMPLING_INTERVAL": "2"}),
            ("kfd-service", {"ROCPROF_KFD_QUEUE_TRACE": "1"}),
        )
        for label, changes in rejected_configurations:
            _expect_rejected_configuration(
                label,
                changes,
                target,
                output_dir,
                initial_path,
                initial_fingerprint,
                rocattach,
            )

        format_change_dir = output_dir / "format-change"
        format_change_dir.mkdir(parents=True, exist_ok=True)
        _configure_profile(
            args,
            format_change_dir,
            "format_change",
            False,
            output_format="csv",
        )
        if rocattach.rocattach_attach(target.pid) != 0:
            raise RuntimeError("output-format-only reattachment failed")
        if rocattach.rocattach_detach(target.pid) != 0:
            raise RuntimeError("output-format-only detachment failed")

        allowed_output_dir = output_dir / "allowed-output"
        allowed_output_dir.mkdir(parents=True, exist_ok=True)
        for path in allowed_output_dir.iterdir():
            if path.is_file():
                path.unlink()
        _configure_profile(
            args,
            allowed_output_dir,
            "allowed",
            False,
            output_format="json",
        )
        before_recovery = _output_files(allowed_output_dir)
        if rocattach.rocattach_attach(target.pid) != 0:
            raise RuntimeError("output-only reattachment failed after rejection")
        _run_target_phase(target, sync_dir, 3)
        if rocattach.rocattach_detach(target.pid) != 0:
            raise RuntimeError("output-only detachment failed after rejection")
        recovered_path, recovered_records = _wait_for_output(
            allowed_output_dir, before_recovery, target.pid
        )
        if (
            recovered_path == initial_path
            or _fingerprint(initial_path) != initial_fingerprint
        ):
            raise RuntimeError("recovery overwrote the initial session output")
        recovered_fingerprint = _fingerprint(recovered_path)

        _stop_target(target, sync_dir)
        if target.returncode != 0:
            raise RuntimeError(
                f"target failed after rejected configuration with status "
                f"{target.returncode}"
            )
        if (
            _fingerprint(initial_path) != initial_fingerprint
            or _fingerprint(recovered_path) != recovered_fingerprint
        ):
            raise RuntimeError("finalization modified completed session output")
        print(
            "Attachment reconfiguration rejection test PASSED: "
            f"initial={initial_records}, recovered={recovered_records}"
        )
        return 0
    finally:
        _stop_target(target, sync_dir)


def _run_async_detach(args, output_dir, rocattach):
    target, sync_dir = _launch_target(args, output_dir)
    try:
        _wait_for(sync_dir / "phase-1.done", target)
        _wait_for_attach_thread(target)
        _configure_profile(args, output_dir, "async_detach", False)
        previous = _output_files(output_dir)
        if rocattach.rocattach_attach(target.pid) != 0:
            raise RuntimeError("asynchronous-output attachment failed")
        _run_target_phase(target, sync_dir, 2)
        if rocattach.rocattach_detach(target.pid) != 0:
            raise RuntimeError("asynchronous-output detachment failed")

        output_path, record_count = _wait_for_output(output_dir, previous, target.pid)
        output_fingerprint = _fingerprint(output_path)
        _stop_target(target, sync_dir)
        if target.returncode != 0:
            raise RuntimeError("target failed after asynchronous detach")
        if (
            _output_files(output_dir) != {output_path}
            or _fingerprint(output_path) != output_fingerprint
        ):
            raise RuntimeError("finalization duplicated or modified asynchronous output")

        print(
            "Attachment asynchronous detach output test PASSED: "
            f"records={record_count}"
        )
        return 0
    finally:
        _stop_target(target, sync_dir)


def _run_exit_attached(args, output_dir, rocattach):
    target, sync_dir = _launch_target(args, output_dir)
    try:
        _wait_for(sync_dir / "phase-1.done", target)
        _wait_for_attach_thread(target)
        _configure_profile(args, output_dir, "active_exit", False)
        previous = _output_files(output_dir)
        if rocattach.rocattach_attach(target.pid) != 0:
            raise RuntimeError("active-exit attachment failed")
        _run_target_phase(target, sync_dir, 2)

        _stop_target(target, sync_dir)
        if target.returncode != 0:
            raise RuntimeError("target failed while exiting with an active attachment")
        if rocattach.rocattach_detach(target.pid) != 0:
            raise RuntimeError("rocattach did not clean up the naturally exited target")
        _, record_count = _wait_for_output(output_dir, previous, target.pid)

        print("Attachment active-exit output test PASSED: " f"records={record_count}")
        return 0
    finally:
        _stop_target(target, sync_dir)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--child", action="store_true")
    parser.add_argument("--rocattach")
    parser.add_argument("--kernels")
    parser.add_argument("--tool")
    parser.add_argument("--output-dir")
    parser.add_argument("--sync-dir")
    parser.add_argument(
        "--scenario",
        choices=("reconfiguration", "async-detach", "exit-attached"),
        default="reconfiguration",
    )
    args = parser.parse_args()

    if args.child:
        if not args.kernels or not args.sync_dir:
            parser.error("--child requires --kernels and --sync-dir")
        return _child(args)

    for name in ("rocattach", "kernels", "tool", "output_dir"):
        if not getattr(args, name):
            parser.error(f"--{name.replace('_', '-')} is required")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for path in _output_files(output_dir):
        path.unlink()

    rocattach = _load_rocattach(args.rocattach)
    if args.scenario == "async-detach":
        return _run_async_detach(args, output_dir, rocattach)
    if args.scenario == "exit-attached":
        return _run_exit_attached(args, output_dir, rocattach)
    return _run_reconfiguration(args, output_dir, rocattach)


if __name__ == "__main__":
    sys.exit(main())
