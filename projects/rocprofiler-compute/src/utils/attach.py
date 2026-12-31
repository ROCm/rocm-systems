# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

"""Attach to a running process, profile it, and detach."""

import ctypes
import os
import shutil
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional

from utils.logger import (
    console_debug,
    console_error,
    console_log,
    console_warning,
)
from utils.utils_common import ProfilerOptions, resolve_rocm_library_path

PROCFS_ROOT = Path("/proc")
# The attach library has renamed its functions over time. Newest first.
_ATTACH_AND_DETACH_FUNCTIONS = {
    "rocattach_attach_tree": "rocattach_detach_tree",
    "rocattach_attach": "rocattach_detach",
    "attach": "detach",
}


def is_live_attach(
    profiler_options: ProfilerOptions,
) -> bool:
    """Return True if the profiler options indicate a live-attach (pid) mode."""
    return (isinstance(profiler_options, list) and "--pid" in profiler_options) or (
        isinstance(profiler_options, dict)
        and profiler_options.get("ROCPROF_ATTACH_PID") is not None
    )


def is_in_container(pid: int) -> bool:
    """Return True if a process runs in a container."""
    try:
        return not (PROCFS_ROOT / str(pid) / "root").samefile("/")
    except OSError as error:
        console_error(f"Cannot read the root directory of process {pid}: {error}")


def perform_attach_detach(new_env: Dict[str, str], options: Dict[str, Any]) -> None:
    """Attach to the process in ROCPROF_ATTACH_PID, profile it, and detach.

    A process in a container cannot write to the output directory. For such a
    process, the output goes to a folder in its own /tmp. After detach, the
    folder is copied to the output directory and deleted.
    """
    pid = options["ROCPROF_ATTACH_PID"]
    if not is_in_container(pid):
        _attach_and_detach(new_env, options)
        return
    target_root = PROCFS_ROOT / str(pid) / "root"
    output_path = new_env["ROCPROF_OUTPUT_PATH"]
    staging_path = Path(
        tempfile.mkdtemp(
            prefix=f"rocprof_compute_attach_{pid}_", dir=target_root / "tmp"
        )
    )
    console_debug(
        f"Process {pid} runs in a container. Its output goes to {staging_path}"
    )
    # The process sees the folder in its own /tmp.
    new_env["ROCPROF_OUTPUT_PATH"] = f"/tmp/{staging_path.name}"
    try:
        _attach_and_detach(new_env, options)
        if not staging_path.is_dir():
            console_error(
                f"Cannot copy the profiling output: process {pid} has exited."
            )
        shutil.copytree(staging_path, output_path, dirs_exist_ok=True)
    finally:
        shutil.rmtree(staging_path, ignore_errors=True)


def find_sdk_tool(pid: int) -> Optional[str]:
    """Return the SDK tool from the ROCm that a process loaded, or None.

    If the process itself loaded no ROCm, its child processes are searched. The path
    is inside the root directory of the process, so it also works for a container.
    """
    tree_pids = [pid]
    # The list grows during the loop, so that it also covers children of children.
    for tree_pid in tree_pids:
        try:
            attach_library = _find_attach_library(tree_pid)
        except OSError as error:
            if tree_pid == pid:
                console_error(f"Cannot read the memory map of process {pid}: {error}")
            continue  # The child has exited.
        if attach_library is not None:
            break
        tree_pids += _read_child_pids(tree_pid)
    else:
        return None
    tool_path = attach_library.parent / "rocprofiler-sdk/librocprofiler-sdk-tool.so"
    target_root = PROCFS_ROOT / str(pid) / "root"
    resolved = resolve_rocm_library_path(str(target_root / tool_path.relative_to("/")))
    if resolved is None or not Path(resolved).is_file():
        return None
    return str(tool_path.parent / Path(resolved).name)


@contextmanager
def _temporary_env(env_vars: Dict[str, str]) -> Generator[None, None, None]:
    """Temporarily change the environment variables of this application."""
    original_env = os.environ.copy()
    os.environ.update({k: str(v) for k, v in env_vars.items()})
    try:
        yield
    finally:
        os.environ.clear()
        os.environ.update(original_env)


def _attach_and_detach(new_env: Dict[str, str], options: Dict[str, Any]) -> None:
    with _temporary_env(new_env):
        libname = options["ROCPROF_ATTACH_LIBRARY"]

        try:
            c_lib = ctypes.CDLL(libname)
            if c_lib is None:
                console_error(f"Error opening {libname}")
        except Exception as e:
            console_error(f"Error loading {libname}: {e}")

        for attach_name, detach_name in _ATTACH_AND_DETACH_FUNCTIONS.items():
            if hasattr(c_lib, attach_name):
                break
        else:
            console_error(f"No live attach functions found in {libname}")

        pid = options["ROCPROF_ATTACH_PID"]
        if pid is None:
            console_error("Live attach mode requires a process ID (ROCPROF_ATTACH_PID)")

        attach_status = getattr(c_lib, attach_name)(int(pid))
        if attach_status != 0:
            console_debug(f"{attach_name} returned {attach_status}")
            console_error(
                f"Cannot attach to process {pid}. The messages above or the output "
                "of the process show the reason."
            )

        duration = os.environ.get("ROCPROF_ATTACH_DURATION", None)
        if duration is None:
            console_log(
                f"\033[93mAttach to process with ID {pid} is successful, "
                "Press Enter to detach...\033[0m"
            )
            input()
        else:
            console_log(
                f"\033[93mAttach to process with ID {pid} is successful, "
                f"detach will happen in {duration} milliseconds...\033[0m"
            )
            time.sleep(int(duration) / 1000)

        detach_status = getattr(c_lib, detach_name)(int(pid))
        if detach_status == 0:
            return
        # A detach also fails when a child process has exited in the meantime. The
        # data of the other processes is still good.
        if detach_name == "rocattach_detach_tree":
            console_warning(
                f"Some processes did not detach cleanly, {detach_name} returned "
                f"{detach_status}."
            )
        else:
            console_error(
                f"Error detaching from process {pid}, "
                f"{detach_name} returned {detach_status}"
            )


def _find_attach_library(pid: int) -> Optional[Path]:
    """Return the attach library that process pid loaded."""
    maps_path = PROCFS_ROOT / str(pid) / "maps"
    for line in maps_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if "librocprofiler-sdk-attach.so" in line and not line.endswith("(deleted)"):
            return Path(line[line.index("/") :])
    return None


def _read_child_pids(pid: int) -> List[int]:
    """Return the child processes of pid, which each of its threads lists."""
    child_pids: List[int] = []
    for children_path in (PROCFS_ROOT / str(pid) / "task").glob("*/children"):
        try:
            child_pids += map(int, children_path.read_text(encoding="utf-8").split())
        except OSError:
            continue  # The thread has exited.
    return child_pids
