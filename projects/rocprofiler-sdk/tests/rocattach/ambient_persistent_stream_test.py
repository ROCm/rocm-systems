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

"""Exercise late attachment to an SDK initialized by a dormant ambient configure symbol.

The child retains one HIP stream across every phase. Without a startup tool, it verifies that the
late attachment can trace that pre-existing stream and stops tracing after detach. With a startup
tool, it additionally proves startup records continue while attachment detach is blocked and after
detach completes. The same checks can force-configure that unrelated tool on the application thread
to verify that attachment ownership remains scoped to the requested tool.
"""

import argparse
import ctypes
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

TIMEOUT_SECONDS = 30


def _wait_for(path, process=None):
    deadline = time.monotonic() + TIMEOUT_SECONDS
    while time.monotonic() < deadline:
        if path.exists():
            return
        if process is not None and process.poll() is not None:
            raise RuntimeError(
                f"target exited with status {process.returncode} before creating {path}"
            )
        time.sleep(0.05)
    raise RuntimeError(f"timed out waiting for {path}")


def _wait_for_listener(pid):
    deadline = time.monotonic() + TIMEOUT_SECONDS
    task_dir = Path(f"/proc/{pid}/task")
    while time.monotonic() < deadline:
        for comm in task_dir.glob("*/comm"):
            try:
                if comm.read_text().strip() == "rocp-bg-attach":
                    return
            except OSError:
                pass
        time.sleep(0.05)
    raise RuntimeError("timed out waiting for attachment listener")


def _run_dispatches(kernels):
    for _ in range(3):
        if kernels.hip_kernels_launch(0) != 0:
            raise RuntimeError("hip_kernels_launch failed")
    if kernels.hip_kernels_synchronize() != 0:
        raise RuntimeError("hip_kernels_synchronize failed")


def _tool_count(tool_path):
    # The exported accessor flushes the tool's buffer before returning. Each phase compares against
    # a fresh baseline because runtime initialization may legitimately emit unrelated dispatches.
    tool = ctypes.CDLL(tool_path, mode=os.RTLD_LOCAL | os.RTLD_NOLOAD)
    count = tool.rocprofiler_test_dispatch_count
    count.restype = ctypes.c_uint64
    return count()


def _wait_tool_count(tool_path, expected):
    deadline = time.monotonic() + TIMEOUT_SECONDS
    while time.monotonic() < deadline:
        value = _tool_count(tool_path)
        if value >= expected:
            if value != expected:
                raise RuntimeError(
                    f"unexpected dispatch count for {tool_path}: "
                    f"expected={expected}, actual={value}"
                )
            return value
        time.sleep(0.01)
    raise RuntimeError(
        f"timed out waiting for dispatch count {expected} from {tool_path}; "
        f"actual={_tool_count(tool_path)}"
    )


def _native_getenv(name):
    # Native setenv/unsetenv calls do not update Python's cached os.environ mapping.
    libc = ctypes.CDLL(None)
    getenv = libc.getenv
    getenv.argtypes = [ctypes.c_char_p]
    getenv.restype = ctypes.c_void_p
    return getenv(name.encode("utf-8"))


def _failed_tools(args):
    tools = []
    if args.rollback_tool:
        tools.append(args.rollback_tool)
    if args.callback_success_tool:
        tools.append(args.callback_success_tool)
    if args.callback_failure_tool:
        tools.append(args.callback_failure_tool)
    return tools


def _child(args):
    sync_dir = Path(args.sync_dir)
    kernels = ctypes.CDLL(args.kernels, mode=ctypes.RTLD_GLOBAL)
    # Create once and reuse the same stream before attachment, while attached, and after detach.
    if kernels.hip_kernels_create_streams(1) != 0:
        raise RuntimeError("hip_kernels_create_streams failed")
    startup_tool_handle = None
    if args.force_startup_tool:
        sdk = ctypes.CDLL(args.sdk, mode=os.RTLD_LOCAL | os.RTLD_NOLOAD)
        startup_tool_handle = ctypes.CDLL(args.startup_tool, mode=os.RTLD_LOCAL)
        configure = ctypes.cast(
            startup_tool_handle.rocprofiler_configure, ctypes.c_void_p
        )
        force_configure = sdk.rocprofiler_force_configure
        force_configure.argtypes = [ctypes.c_void_p]
        force_configure.restype = ctypes.c_int
        if force_configure(configure) != 0:
            raise RuntimeError("ordinary anytime force configuration failed")
    startup_count = 0
    attachment_count = 0
    failed_tool_counts = {}
    try:
        # Phase 1: startup collection only; the attachment tool is not loaded yet.
        if args.startup_tool:
            startup_count = _tool_count(args.startup_tool)
        _run_dispatches(kernels)
        if args.startup_tool:
            startup_count = _wait_tool_count(args.startup_tool, startup_count + 3)
            (sync_dir / "startup-1.count").write_text(
                f"{startup_count}\n", encoding="utf-8"
            )
        (sync_dir / "phase-1.done").touch()

        failed_tools = _failed_tools(args)
        if failed_tools:
            _wait_for(sync_dir / "failed-attach.continue")
            if args.startup_tool:
                startup_count = _tool_count(args.startup_tool)
            failed_tool_counts = {tool: _tool_count(tool) for tool in failed_tools}
            _run_dispatches(kernels)
            if args.startup_tool:
                startup_count = _wait_tool_count(args.startup_tool, startup_count + 3)
            for tool, count in failed_tool_counts.items():
                failed_tool_counts[tool] = _wait_tool_count(tool, count)
            (sync_dir / "failed-attach.done").touch()

        _wait_for(sync_dir / "phase-1.continue")

        if _native_getenv("ROCPROFILER_REGISTER_TOOL_ATTACHED") is not None:
            raise RuntimeError(
                "legacy attachment ownership marker is unexpectedly present"
            )

        # Phase 2: both the startup and attachment clients must receive exactly three records.
        if args.startup_tool:
            startup_count = _tool_count(args.startup_tool)
        for tool in failed_tool_counts:
            failed_tool_counts[tool] = _tool_count(tool)
        attachment_count = _tool_count(args.tool)
        _run_dispatches(kernels)
        if args.startup_tool:
            startup_count = _wait_tool_count(args.startup_tool, startup_count + 3)
            (sync_dir / "startup-2.count").write_text(
                f"{startup_count}\n", encoding="utf-8"
            )
        attachment_count = _wait_tool_count(args.tool, attachment_count + 3)
        for tool, count in failed_tool_counts.items():
            failed_tool_counts[tool] = _wait_tool_count(tool, count)
        (sync_dir / "attached.count").write_text(
            f"{attachment_count}\n", encoding="utf-8"
        )
        (sync_dir / "phase-2.done").touch()
        _wait_for(sync_dir / "phase-2.continue")

        # Phase 3 runs after normal detach in the ambient-only case. In the coexistence case, the
        # parent deliberately holds tool_detach open while these dispatches verify that the startup
        # client remains active and the attachment context is already stopped.
        if args.startup_tool:
            startup_count = _tool_count(args.startup_tool)
        attachment_count = _tool_count(args.tool)
        _run_dispatches(kernels)
        if args.startup_tool:
            startup_count = _wait_tool_count(args.startup_tool, startup_count + 3)
            (sync_dir / "startup-3.count").write_text(
                f"{startup_count}\n", encoding="utf-8"
            )
        attachment_count = _wait_tool_count(args.tool, attachment_count)
        count_path = "during-detach.count" if args.startup_tool else "detached.count"
        (sync_dir / count_path).write_text(f"{attachment_count}\n", encoding="utf-8")
        (sync_dir / "phase-3.done").touch()
        if args.reattach_failure:
            _wait_for(sync_dir / "phase-3.continue")

            # A failed reattach must leave the context stopped until the same tool retries.
            attachment_count = _tool_count(args.tool)
            _run_dispatches(kernels)
            attachment_count = _wait_tool_count(args.tool, attachment_count)
            (sync_dir / "failed-reattach.done").touch()
            _wait_for(sync_dir / "reattach.continue")

            attachment_count = _tool_count(args.tool)
            _run_dispatches(kernels)
            attachment_count = _wait_tool_count(args.tool, attachment_count + 3)
            (sync_dir / "attached.count").write_text(
                f"{attachment_count}\n", encoding="utf-8"
            )
            (sync_dir / "phase-4.done").touch()
            _wait_for(sync_dir / "phase-4.continue")

            attachment_count = _tool_count(args.tool)
            _run_dispatches(kernels)
            attachment_count = _wait_tool_count(args.tool, attachment_count)
            (sync_dir / "detached.count").write_text(
                f"{attachment_count}\n", encoding="utf-8"
            )
            (sync_dir / "phase-5.done").touch()
        elif args.startup_tool:
            _wait_for(sync_dir / "phase-3.continue")

            # Phase 4 verifies the same ownership after tool_detach has returned.
            startup_count = _tool_count(args.startup_tool)
            attachment_count = _tool_count(args.tool)
            _run_dispatches(kernels)
            startup_count = _wait_tool_count(args.startup_tool, startup_count + 3)
            attachment_count = _wait_tool_count(args.tool, attachment_count)
            (sync_dir / "startup-4.count").write_text(
                f"{startup_count}\n", encoding="utf-8"
            )
            (sync_dir / "detached.count").write_text(
                f"{attachment_count}\n", encoding="utf-8"
            )
            (sync_dir / "phase-4.done").touch()
    finally:
        kernels.hip_kernels_destroy_streams()
    return 0


def _parent(args):
    sync_dir = Path(args.sync_dir)
    sync_dir.mkdir(parents=True, exist_ok=True)
    for path in sync_dir.iterdir():
        if path.is_file():
            path.unlink()

    env = os.environ.copy()
    # REGISTER_LIBRARY selects the SDK build under test; FORCE_LOAD=0 ensures the ambient symbol,
    # rather than the explicit path, is what triggers startup SDK initialization.
    env.update(
        {
            "ROCP_TOOL_ATTACH": "1",
            "ROCPROFILER_REGISTER_LIBRARY": args.sdk,
            "ROCPROFILER_REGISTER_FORCE_LOAD": "0",
            "ROCPROFILER_REGISTER_LOG_LEVEL": "warning",
            "ROCPROFILER_LOG_LEVEL": "warning",
            "ROCATTACH_LOG_LEVEL": "warning",
            "LD_PRELOAD": f"{args.fixture}:{env.get('LD_PRELOAD', '')}".rstrip(":"),
        }
    )
    if args.missing_startup_tool:
        env["ROCP_TOOL_LIBRARIES"] = args.missing_startup_tool
    elif args.startup_tool and not args.force_startup_tool:
        env["ROCP_TOOL_LIBRARIES"] = args.startup_tool
    child = subprocess.Popen(
        [
            sys.executable,
            __file__,
            "--child",
            "--kernels",
            args.kernels,
            "--sdk",
            args.sdk,
            "--tool",
            args.tool,
            *(["--startup-tool", args.startup_tool] if args.startup_tool else []),
            *(["--rollback-tool", args.rollback_tool] if args.rollback_tool else []),
            *(
                ["--callback-success-tool", args.callback_success_tool]
                if args.callback_success_tool
                else []
            ),
            *(
                ["--callback-failure-tool", args.callback_failure_tool]
                if args.callback_failure_tool
                else []
            ),
            *(["--reattach-failure"] if args.reattach_failure else []),
            *(["--force-startup-tool"] if args.force_startup_tool else []),
            "--sync-dir",
            str(sync_dir),
        ],
        env=env,
    )

    detach_thread = None
    detach_errors = []
    detach_entered = sync_dir / "detach.entered"
    detach_release = sync_dir / "detach.release"
    try:
        _wait_for(sync_dir / "phase-1.done", child)
        _wait_for_listener(child.pid)

        os.environ["ROCPROFILER_REGISTER_LIBRARY"] = args.sdk
        rocattach = ctypes.CDLL(args.rocattach)
        rocattach.rocattach_attach.argtypes = [ctypes.c_int]
        rocattach.rocattach_attach.restype = ctypes.c_int
        rocattach.rocattach_detach.argtypes = [ctypes.c_int]
        rocattach.rocattach_detach.restype = ctypes.c_int

        if args.rollback_tool:
            os.environ["ROCPROF_ATTACH_TOOL_LIBRARY"] = (
                f"{args.rollback_tool}:{args.declining_tool}"
            )
            if rocattach.rocattach_attach(child.pid) == 0:
                raise RuntimeError("partial attachment tool list unexpectedly succeeded")

        if args.callback_success_tool:
            os.environ["ROCPROF_ATTACH_TOOL_LIBRARY"] = (
                f"{args.callback_success_tool}:{args.callback_failure_tool}"
            )
            os.environ["ROCPROFILER_TEST_ATTACH_FAIL_ONCE"] = "1"
            callback_status = rocattach.rocattach_attach(child.pid)
            os.environ.pop("ROCPROFILER_TEST_ATTACH_FAIL_ONCE", None)
            if callback_status == 0:
                raise RuntimeError("failing attachment callback unexpectedly succeeded")

        if _failed_tools(args):
            (sync_dir / "failed-attach.continue").touch()
            _wait_for(sync_dir / "failed-attach.done", child)

        os.environ["ROCPROF_ATTACH_TOOL_LIBRARY"] = args.tool
        if args.startup_tool:
            os.environ["ROCPROFILER_TEST_DETACH_ENTERED"] = str(detach_entered)
            os.environ["ROCPROFILER_TEST_DETACH_RELEASE"] = str(detach_release)

        if rocattach.rocattach_attach(child.pid) != 0:
            raise RuntimeError("rocattach_attach failed")
        (sync_dir / "phase-1.continue").touch()
        _wait_for(sync_dir / "phase-2.done", child)

        if args.startup_tool:

            def detach_target():
                status = rocattach.rocattach_detach(child.pid)
                if status != 0:
                    detach_errors.append(f"rocattach_detach failed with status {status}")

            detach_thread = threading.Thread(target=detach_target)
            detach_thread.start()
            # Wait until the attachment callback is blocked, then let the child dispatch through
            # the startup context during that exact detach window.
            _wait_for(detach_entered, child)
            (sync_dir / "phase-2.continue").touch()
            _wait_for(sync_dir / "phase-3.done", child)
            detach_release.touch()
            detach_thread.join(timeout=TIMEOUT_SECONDS)
            if detach_thread.is_alive():
                raise RuntimeError("rocattach_detach did not complete")
            if detach_errors:
                raise RuntimeError(detach_errors[0])
            (sync_dir / "phase-3.continue").touch()
            _wait_for(sync_dir / "phase-4.done", child)
        else:
            if rocattach.rocattach_detach(child.pid) != 0:
                raise RuntimeError("rocattach_detach failed")
            (sync_dir / "phase-2.continue").touch()
            if args.reattach_failure:
                _wait_for(sync_dir / "phase-3.done", child)

                os.environ["ROCPROFILER_TEST_ATTACH_FAIL_ONCE"] = "1"
                failed_status = rocattach.rocattach_attach(child.pid)
                os.environ.pop("ROCPROFILER_TEST_ATTACH_FAIL_ONCE", None)
                if failed_status == 0:
                    raise RuntimeError("reattach unexpectedly succeeded")

                (sync_dir / "phase-3.continue").touch()
                _wait_for(sync_dir / "failed-reattach.done", child)

                if rocattach.rocattach_attach(child.pid) != 0:
                    raise RuntimeError("same-tool retry after failed reattach failed")
                (sync_dir / "reattach.continue").touch()
                _wait_for(sync_dir / "phase-4.done", child)

                if rocattach.rocattach_detach(child.pid) != 0:
                    raise RuntimeError("final rocattach_detach failed")
                (sync_dir / "phase-4.continue").touch()
                _wait_for(sync_dir / "phase-5.done", child)

        if child.wait(timeout=TIMEOUT_SECONDS) != 0:
            raise RuntimeError("target failed")
    finally:
        detach_release.touch()
        if detach_thread is not None:
            detach_thread.join(timeout=TIMEOUT_SECONDS)
        if child.poll() is None:
            child.kill()
            child.wait()

    attached = int((sync_dir / "attached.count").read_text(encoding="utf-8"))
    detached = int((sync_dir / "detached.count").read_text(encoding="utf-8"))
    if attached <= 0 or detached != attached:
        raise RuntimeError(
            f"unexpected attachment records: attached={attached}, detached={detached}"
        )
    if args.startup_tool:
        startup_counts = [
            int((sync_dir / f"startup-{phase}.count").read_text(encoding="utf-8"))
            for phase in range(1, 5)
        ]
        if not (
            startup_counts[0] > 0
            and startup_counts[1] > startup_counts[0]
            and startup_counts[2] > startup_counts[1]
            and startup_counts[3] > startup_counts[2]
        ):
            raise RuntimeError(f"startup client did not remain active: {startup_counts}")
    print(
        "Ambient persistent-stream attachment test PASSED: "
        f"attached={attached}, detached={detached}"
    )
    return 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--child", action="store_true")
    parser.add_argument("--rocattach")
    parser.add_argument("--sdk")
    parser.add_argument("--fixture")
    parser.add_argument("--kernels", required=True)
    parser.add_argument("--tool", required=True)
    parser.add_argument("--startup-tool")
    parser.add_argument("--missing-startup-tool")
    parser.add_argument("--rollback-tool")
    parser.add_argument("--declining-tool")
    parser.add_argument("--callback-success-tool")
    parser.add_argument("--callback-failure-tool")
    parser.add_argument("--reattach-failure", action="store_true")
    parser.add_argument("--force-startup-tool", action="store_true")
    parser.add_argument("--sync-dir", required=True)
    args = parser.parse_args()
    if args.force_startup_tool and not args.startup_tool:
        parser.error("--force-startup-tool requires --startup-tool")
    if args.startup_tool and args.missing_startup_tool:
        parser.error("--startup-tool and --missing-startup-tool are mutually exclusive")
    if not args.child and bool(args.rollback_tool) != bool(args.declining_tool):
        parser.error("--rollback-tool and --declining-tool must be specified together")
    if not args.child and bool(args.callback_success_tool) != bool(
        args.callback_failure_tool
    ):
        parser.error(
            "--callback-success-tool and --callback-failure-tool must be specified together"
        )
    if args.child:
        return _child(args)
    for name in ("rocattach", "sdk", "fixture"):
        if not getattr(args, name):
            parser.error(f"--{name} is required")
    return _parent(args)


if __name__ == "__main__":
    sys.exit(main())
