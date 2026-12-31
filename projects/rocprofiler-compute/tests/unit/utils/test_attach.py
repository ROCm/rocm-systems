# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

"""Unit tests for utils/attach.py."""

import os
import shutil
from pathlib import Path
from types import SimpleNamespace
from typing import List

import pytest

import utils.attach as attach

# The /proc/<pid>/maps line of a process that loaded ROCm from /opt/rocm-9
TARGET_ATTACH_MAPS_LINE = (
    "7f20-7f30 r-xp 00000000 08:01 3 /opt/rocm-9/lib/librocprofiler-sdk-attach.so.1"
)
TARGET_SDK_TOOL = "/opt/rocm-9/lib/rocprofiler-sdk/librocprofiler-sdk-tool.so"
# A maps line of a process that has not loaded ROCm
NO_ROCM_MAPS_LINE = "7f10-7f20 r-xp 00000000 08:01 2 /usr/lib/libc.so.6"
# The attach and detach functions that attach libraries have had
TREE_API = ("rocattach_attach_tree", "rocattach_detach_tree")
SINGLE_PROCESS_API = ("rocattach_attach", "rocattach_detach")
LEGACY_API = ("attach", "detach")


def raise_system_exit(message):
    """Stand in for console_error that keeps the message on the exception."""
    raise SystemExit(message)


def make_container_target(tmp_path, monkeypatch):
    """Create a fake /proc/42 for a process in a container. Return its root."""
    procfs_root = tmp_path / "proc"
    target_root = procfs_root / "42" / "root"
    (target_root / "tmp").mkdir(parents=True)
    monkeypatch.setattr(attach, "PROCFS_ROOT", procfs_root)
    return target_root


def make_shared_root_target(tmp_path, monkeypatch):
    """Create a fake /proc/42 for a process with the same root directory as ours."""
    procfs_root = tmp_path / "proc"
    (procfs_root / "42").mkdir(parents=True)
    (procfs_root / "42" / "root").symlink_to("/")
    monkeypatch.setattr(attach, "PROCFS_ROOT", procfs_root)


def write_target_maps(lines, pid=42):
    """Write /proc/<pid>/maps under the patched PROCFS_ROOT."""
    maps_path = attach.PROCFS_ROOT / str(pid) / "maps"
    maps_path.parent.mkdir(parents=True, exist_ok=True)
    maps_path.write_text("".join(f"{line}\n" for line in lines), encoding="utf-8")


def write_child_processes(pid, *child_pids):
    """List child_pids as the children of pid under the patched PROCFS_ROOT."""
    task_dir = attach.PROCFS_ROOT / str(pid) / "task" / str(pid)
    task_dir.mkdir(parents=True)
    (task_dir / "children").write_text(
        "".join(f"{child_pid} " for child_pid in child_pids), encoding="utf-8"
    )


def write_target_sdk_tool(target_root):
    """Put the SDK tool into the ROCm of the fake target."""
    tool_path = target_root / TARGET_SDK_TOOL.lstrip("/")
    tool_path.parent.mkdir(parents=True)
    tool_path.touch()


def make_fake_attach_library(
    target_root,
    attach_status=0,
    on_detach=None,
    detach_status=0,
    apis=(SINGLE_PROCESS_API,),
):
    """Return a fake attach library with the functions of apis, and what it saw.

    On detach, it writes results.db to ROCPROF_OUTPUT_PATH inside target_root.
    Then it calls on_detach with the local path of that folder.
    """
    seen = {"calls": []}

    def make_attach(name):
        def attach(pid):
            seen["calls"].append(name)
            return attach_status

        return attach

    def make_detach(name):
        def detach(pid):
            seen["calls"].append(name)
            seen["output_path"] = os.environ["ROCPROF_OUTPUT_PATH"]
            local_output = target_root / seen["output_path"].lstrip("/")
            (local_output / "results.db").write_text("rows", encoding="utf-8")
            if on_detach is not None:
                on_detach(local_output)
            return detach_status

        return detach

    functions = {}
    for attach_name, detach_name in apis:
        functions[attach_name] = make_attach(attach_name)
        functions[detach_name] = make_detach(detach_name)
    return SimpleNamespace(**functions), seen


def run_attach(monkeypatch, attach_library, output_dir):
    """Run perform_attach_detach on process 42 with a fake attach library."""
    monkeypatch.setattr(attach.ctypes, "CDLL", lambda _name: attach_library)
    monkeypatch.setattr(attach, "console_log", lambda *a, **k: None)
    attach.perform_attach_detach(
        {"ROCPROF_OUTPUT_PATH": str(output_dir), "ROCPROF_ATTACH_DURATION": "0"},
        {"ROCPROF_ATTACH_LIBRARY": "librocattach.so", "ROCPROF_ATTACH_PID": 42},
    )


def test_perform_attach_detach_copies_output_from_container(tmp_path, monkeypatch):
    """Copy the output of a process in a container back from its /tmp."""
    target_root = make_container_target(tmp_path, monkeypatch)
    output_dir = tmp_path / "workload"
    output_dir.mkdir()
    attach_library, seen = make_fake_attach_library(target_root)

    run_attach(monkeypatch, attach_library, output_dir)

    assert seen["output_path"].startswith("/tmp/rocprof_compute_attach_42_")
    assert (output_dir / "results.db").read_text(encoding="utf-8") == "rows"
    assert list((target_root / "tmp").iterdir()) == []


def test_perform_attach_detach_deletes_container_folder_when_attach_fails(
    tmp_path, monkeypatch
):
    target_root = make_container_target(tmp_path, monkeypatch)
    output_dir = tmp_path / "workload"
    output_dir.mkdir()
    attach_library, _seen = make_fake_attach_library(target_root, attach_status=1)

    with pytest.raises(SystemExit):
        run_attach(monkeypatch, attach_library, output_dir)

    assert list((target_root / "tmp").iterdir()) == []
    assert list(output_dir.iterdir()) == []


def test_perform_attach_detach_errors_when_process_exits_before_copy(
    tmp_path, monkeypatch
):
    target_root = make_container_target(tmp_path, monkeypatch)
    output_dir = tmp_path / "workload"
    output_dir.mkdir()
    attach_library, _seen = make_fake_attach_library(
        target_root, on_detach=shutil.rmtree
    )

    with pytest.raises(SystemExit):
        run_attach(monkeypatch, attach_library, output_dir)

    assert list(output_dir.iterdir()) == []


def test_perform_attach_detach_writes_output_directly_for_shared_root(
    tmp_path, monkeypatch
):
    make_shared_root_target(tmp_path, monkeypatch)
    output_dir = tmp_path / "workload"
    output_dir.mkdir()
    attach_library, seen = make_fake_attach_library(Path("/"))

    run_attach(monkeypatch, attach_library, output_dir)

    assert seen["output_path"] == str(output_dir)
    assert (output_dir / "results.db").is_file()


@pytest.mark.parametrize(
    "apis, expected_calls",
    [
        pytest.param((LEGACY_API, SINGLE_PROCESS_API, TREE_API), TREE_API, id="tree"),
        pytest.param(
            (LEGACY_API, SINGLE_PROCESS_API), SINGLE_PROCESS_API, id="single_process"
        ),
        pytest.param((LEGACY_API,), LEGACY_API, id="legacy"),
    ],
)
def test_attach_uses_the_newest_functions_of_the_library(
    tmp_path, monkeypatch, apis, expected_calls
):
    make_shared_root_target(tmp_path, monkeypatch)
    attach_library, seen = make_fake_attach_library(Path("/"), apis=apis)

    run_attach(monkeypatch, attach_library, tmp_path)

    assert tuple(seen["calls"]) == expected_calls


def test_attach_errors_when_the_library_has_no_attach_functions(tmp_path, monkeypatch):
    make_shared_root_target(tmp_path, monkeypatch)
    attach_library, _seen = make_fake_attach_library(Path("/"), apis=())

    with pytest.raises(SystemExit):
        run_attach(monkeypatch, attach_library, tmp_path)


@pytest.mark.parametrize(
    "api",
    [TREE_API, SINGLE_PROCESS_API, LEGACY_API],
    ids=["tree", "single_process", "legacy"],
)
def test_refused_attach_is_an_error(tmp_path, monkeypatch, api):
    make_shared_root_target(tmp_path, monkeypatch)
    attach_library, _seen = make_fake_attach_library(
        Path("/"), attach_status=1, apis=(api,)
    )
    monkeypatch.setattr(attach, "console_error", raise_system_exit)

    with pytest.raises(SystemExit, match="Cannot attach to process 42"):
        run_attach(monkeypatch, attach_library, tmp_path)


def test_failed_tree_detach_warns_and_continues(tmp_path, monkeypatch):
    make_shared_root_target(tmp_path, monkeypatch)
    attach_library, _seen = make_fake_attach_library(
        Path("/"), detach_status=1, apis=(TREE_API,)
    )
    warnings: List[str] = []
    monkeypatch.setattr(attach, "console_warning", warnings.append)

    run_attach(monkeypatch, attach_library, tmp_path)

    assert "did not detach cleanly" in warnings[0]


@pytest.mark.parametrize(
    "api", [SINGLE_PROCESS_API, LEGACY_API], ids=["single_process", "legacy"]
)
def test_failed_detach_of_one_process_is_an_error(tmp_path, monkeypatch, api):
    make_shared_root_target(tmp_path, monkeypatch)
    attach_library, _seen = make_fake_attach_library(
        Path("/"), detach_status=1, apis=(api,)
    )
    monkeypatch.setattr(attach, "console_error", raise_system_exit)

    with pytest.raises(SystemExit, match=f"{api[1]} returned 1"):
        run_attach(monkeypatch, attach_library, tmp_path)


def test_is_in_container_errors_when_the_process_is_gone(tmp_path, monkeypatch):
    monkeypatch.setattr(attach, "PROCFS_ROOT", tmp_path / "proc")

    with pytest.raises(SystemExit):
        attach.is_in_container(42)


def test_find_sdk_tool_uses_target_rocm(tmp_path, monkeypatch):
    """Use the tool library next to the attach library that the process maps."""
    target_root = make_container_target(tmp_path, monkeypatch)
    write_target_maps([
        "7f00-7f10 r-xp 00000000 08:01 1 "
        "/opt/old/lib/librocprofiler-sdk-attach.so.1 (deleted)",
        "7f10-7f20 r-xp 00000000 08:01 2 /usr/lib/libc.so.6",
        "7f20-7f30 r-xp 00000000 08:01 3 "
        "/opt/rocm-9/lib/librocprofiler-sdk-attach.so.1",
    ])
    for rocm_dir in ("opt/old/lib", "opt/rocm-9/lib"):
        tool_dir = target_root / rocm_dir / "rocprofiler-sdk"
        tool_dir.mkdir(parents=True)
        (tool_dir / "librocprofiler-sdk-tool.so.1").touch()

    assert attach.find_sdk_tool(42) == (
        "/opt/rocm-9/lib/rocprofiler-sdk/librocprofiler-sdk-tool.so.1"
    )


def test_find_sdk_tool_none_without_mapped_attach_library(tmp_path, monkeypatch):
    make_container_target(tmp_path, monkeypatch)
    write_target_maps(["7f10-7f20 r-xp 00000000 08:01 2 /usr/lib/libc.so.6"])

    assert attach.find_sdk_tool(42) is None


def test_find_sdk_tool_none_when_target_rocm_lacks_tool(tmp_path, monkeypatch):
    target_root = make_container_target(tmp_path, monkeypatch)
    write_target_maps([
        "7f20-7f30 r-xp 00000000 08:01 3 /opt/rocm-9/lib/librocprofiler-sdk-attach.so.1"
    ])
    (target_root / "opt/rocm-9/lib").mkdir(parents=True)

    assert attach.find_sdk_tool(42) is None


def test_find_sdk_tool_searches_child_processes_breadth_first(tmp_path, monkeypatch):
    """Child 44 is searched before grandchild 45, which loaded another ROCm."""
    target_root = make_container_target(tmp_path, monkeypatch)
    write_target_maps([NO_ROCM_MAPS_LINE])
    write_child_processes(42, 43, 44)
    write_target_maps([NO_ROCM_MAPS_LINE], pid=43)
    write_child_processes(43, 45)
    write_target_maps([TARGET_ATTACH_MAPS_LINE], pid=44)
    write_target_maps(
        ["7f20-7f30 r-xp 00000000 08:01 3 /opt/old/lib/librocprofiler-sdk-attach.so.1"],
        pid=45,
    )
    write_target_sdk_tool(target_root)

    assert attach.find_sdk_tool(42) == TARGET_SDK_TOOL


def test_find_sdk_tool_skips_a_child_that_exited(tmp_path, monkeypatch):
    target_root = make_container_target(tmp_path, monkeypatch)
    write_target_maps([NO_ROCM_MAPS_LINE])
    # Child 43 has no /proc folder, as after it exited.
    write_child_processes(42, 43, 44)
    write_target_maps([TARGET_ATTACH_MAPS_LINE], pid=44)
    write_target_sdk_tool(target_root)

    assert attach.find_sdk_tool(42) == TARGET_SDK_TOOL


def test_find_sdk_tool_errors_when_maps_are_unreadable(tmp_path, monkeypatch):
    monkeypatch.setattr(attach, "PROCFS_ROOT", tmp_path / "proc")

    with pytest.raises(SystemExit):
        attach.find_sdk_tool(42)
