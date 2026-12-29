# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

"""Profile a vLLM or SGLang sample with rocprof-compute, then analyze the workload.

The scripts in vllm_framework/ and sglang_framework/ name their samples, relative
to sample/, and call profile_offline or profile_online.
"""

import importlib.util
import os
import signal
import subprocess
import sys
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import IO, Iterator

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ROCPROF_COMPUTE = str(PROJECT_ROOT / "src" / "rocprof-compute")
SAMPLE_DIRECTORY = PROJECT_ROOT / "sample"
ONLINE_METRIC_SET = "compute_thruput_util"
POLL_INTERVAL_SECONDS = 2
SERVER_STOP_TIMEOUT_SECONDS = 60
# Test runners treat exit code 77 as a skipped test.
FRAMEWORK_MISSING_EXIT_CODE = 77


def require_framework(module_name: str) -> None:
    """Exit with FRAMEWORK_MISSING_EXIT_CODE when module_name is not installed."""
    if importlib.util.find_spec(module_name) is not None:
        return
    print(
        f"{module_name} is not installed for {sys.executable}. Run this script in a"
        " vLLM or SGLang image from docker/README.md.",
        file=sys.stderr,
    )
    sys.exit(FRAMEWORK_MISSING_EXIT_CODE)


def profile_offline(workload_name: str, inference_sample: str) -> None:
    """Profile a whole run of the inference sample, then analyze the workload."""
    workload_directory = _new_workload_directory(workload_name)
    subprocess.run(
        [
            ROCPROF_COMPUTE,
            "profile",
            "--output-directory",
            workload_directory,
            "--iteration-multiplexing",
            "--speed-of-light",
            "--",
            sys.executable,
            str(SAMPLE_DIRECTORY / inference_sample),
        ],
        check=True,
    )
    subprocess.run(
        [ROCPROF_COMPUTE, "analyze", "--path", workload_directory], check=True
    )


def profile_online(workload_name: str, server_sample: str, client_sample: str) -> None:
    """Profile the server sample during a client run, then analyze the workload."""
    workload_directory = _new_workload_directory(workload_name)
    with _running_server(server_sample) as server:
        # The first client run waits until the server is ready and warms it up.
        _run_client(client_sample, server)
        _profile_attached(workload_directory, server, client_sample)
    subprocess.run(
        [ROCPROF_COMPUTE, "analyze", "--path", workload_directory], check=True
    )


def _new_workload_directory(workload_name: str) -> str:
    """Return workloads/<workload_name>_<timestamp> under the current directory."""
    timestamp = datetime.now().strftime("%Y%m%dT%H%M%S")
    return str(Path.cwd() / "workloads" / f"{workload_name}_{timestamp}")


@contextmanager
def _running_server(server_sample: str) -> Iterator[subprocess.Popen]:
    """Start the server sample in a new process group, and stop the group on exit."""
    server = subprocess.Popen(
        [sys.executable, str(SAMPLE_DIRECTORY / server_sample)],
        start_new_session=True,
    )
    try:
        yield server
    finally:
        _stop_server(server)


def _stop_server(server: subprocess.Popen) -> None:
    """Stop the server, then kill the processes left in its process group."""
    server.terminate()
    try:
        server.wait(timeout=SERVER_STOP_TIMEOUT_SECONDS)
    finally:
        _kill_process_group(server.pid)


def _kill_process_group(group_id: int) -> None:
    try:
        os.killpg(group_id, signal.SIGKILL)
    except ProcessLookupError:
        # The group has no processes left.
        return


def _run_client(client_sample: str, server: subprocess.Popen) -> None:
    """Run the client sample to the end. Stop it if the server exits first."""
    client = subprocess.Popen([sys.executable, str(SAMPLE_DIRECTORY / client_sample)])
    while client.poll() is None:
        if server.poll() is not None:
            client.kill()
            raise ServerExitedError(
                f"The server exited with status {server.returncode}."
            )
        time.sleep(POLL_INTERVAL_SECONDS)
    if client.returncode != 0:
        raise subprocess.CalledProcessError(client.returncode, client.args)


def _profile_attached(
    workload_directory: str, server: subprocess.Popen, client_sample: str
) -> None:
    """Attach rocprof-compute to the server, run the client sample, then detach."""
    command = [
        ROCPROF_COMPUTE,
        "profile",
        "--output-directory",
        workload_directory,
        "--attach-pid",
        str(server.pid),
        "--set",
        ONLINE_METRIC_SET,
    ]
    with subprocess.Popen(
        command,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    ) as profiler:
        _print_until_attached(profiler.stdout, server.pid)
        _run_client(client_sample, server)
        # rocprof-compute detaches when Enter is pressed.
        profiler.stdin.write("\n")
        profiler.stdin.close()
        _print_lines(profiler.stdout)
    if profiler.returncode != 0:
        raise subprocess.CalledProcessError(profiler.returncode, command)


def _print_until_attached(output: IO[str], pid: int) -> None:
    """Print the rocprof-compute output until it reports that it attached to pid."""
    attached_message = f"Attach to process with ID {pid} is successful"
    for line in output:
        print(line, end="", flush=True)
        if attached_message in line:
            return
    raise AttachFailedError(f"rocprof-compute did not attach to process {pid}.")


def _print_lines(output: IO[str]) -> None:
    for line in output:
        print(line, end="", flush=True)


class ServerExitedError(RuntimeError):
    """The server sample exited before the client sample finished."""


class AttachFailedError(RuntimeError):
    """rocprof-compute exited before it attached to the server."""
