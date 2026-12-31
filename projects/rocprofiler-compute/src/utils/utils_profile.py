# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

import csv
import ctypes
import fcntl
import importlib
import os
import pkgutil
import re
import shlex
import shutil
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Generator, List, NamedTuple, Optional, Tuple, Union, cast

import utils.utils_profile_csv as csv_ops
from ml_api_tracing.profiling.storage import save_ml_api_trace_inputs
from utils import csv_compression, rocpd_data
from utils.logger import (
    console_debug,
    console_error,
    console_log,
    console_warning,
    demarcate,
)
from utils.native_tool_finder import NativeToolFinder
from utils.utils_common import (
    NATIVE_AGENTS_PREFIX,
    NATIVE_COUNTERS_PREFIX,
    NATIVE_DISPATCH_PREFIX,
    NATIVE_KERNEL_SYMBOLS_PREFIX,
    NATIVE_MARKERS_PREFIX,
    NATIVE_PC_SAMPLES_PREFIX,
    capture_subprocess_output,
    create_temp_rocprofiler_metrics_path,
    find_native_artifacts,
    get_rocprof_cmd,
    parse_pmc_perf,
    resolve_rocm_library_path,
)
from vendored import yaml

_PROFILER_INTERNAL_RE = re.compile(
    r"^\[rocprofiler"  # rocprofiler-sdk and rocprofiler-compute tool messages
    r"|^[WI]\d{8}\s"  # glog-style timestamps (W/I followed by YYYYMMDD)
)

_LLVM_DUPLICATE_OPTION = "registered more than once"
_ROCPROFILER_REGISTER_CONFLICT = "ROCPROFILER_REGISTER_LIBRARY is already set to"
_DUPLICATE_ROCM_MESSAGE = (
    "The workload and the profiler loaded two different ROCm installations in "
    "the same process. Duplicate ROCm libraries abort at startup. Install "
    "PyTorch and rocm[profiler] from the same package index: "
    "https://rocm.docs.amd.com/projects/rocprofiler-compute/en/latest/"
    "how-to/profile/mode.html#torch-trace-requirements"
)

# Exit code the integration suite skips on instead of failing.
EXIT_CODE_OUTDATED_GPU_FIRMWARE = 3
_FIRMWARE_TOO_OLD_RE = re.compile(
    r"firmware version \d+ which is below minimum required version \d+"
)
_OUTDATED_FIRMWARE_MESSAGE = (
    "GPU firmware on this machine is below the minimum rocprofiler-sdk requires."
)
_NO_KERNEL_DATA_WARNING = (
    "No GPU kernel data collected. "
    "The workload may not have dispatched any GPU kernels."
)

PROCFS_ROOT = Path("/proc")


class _AttachApi(NamedTuple):
    """The attach and detach functions of one version of the attach library."""

    attach_name: str
    detach_name: str
    pid_type: type


# Newest first
_ATTACH_APIS = (
    _AttachApi("rocattach_attach_tree", "rocattach_detach_tree", ctypes.c_int),
    _AttachApi("rocattach_attach", "rocattach_detach", ctypes.c_int),
    _AttachApi("attach", "detach", ctypes.c_uint),
)

ProfilerOptions = Union[List[str], Dict[str, Union[str, List[str]]]]


def is_live_attach(
    profiler_options: ProfilerOptions,
) -> bool:
    """Return True if the profiler options indicate a live-attach (pid) mode."""
    return (isinstance(profiler_options, list) and "--pid" in profiler_options) or (
        isinstance(profiler_options, dict)
        and profiler_options.get("ROCPROF_ATTACH_PID") is not None
    )


def pc_sampling_unit(method: str) -> str:
    """Map a PC sampling method to its sampling unit."""
    return "time" if method == "host_trap" else "cycles"


def is_in_container(pid: int) -> bool:
    """Return True if the root directory of process pid is not ours."""
    try:
        return not (PROCFS_ROOT / str(pid) / "root").samefile("/")
    except OSError as error:
        console_error(f"Cannot read the root directory of process {pid}: {error}")


def perform_attach_detach(new_env: Dict[str, str], options: Dict[str, Any]) -> None:
    """Attach to the process in ROCPROF_ATTACH_PID, profile it, and detach.

    A process in a container cannot write to our output directory. For such a
    process, the output goes to a folder in its own /tmp. After detach, the
    folder is copied to our output directory and deleted.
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


def find_attach_tool_library(pid: int) -> Optional[str]:
    """Return the SDK tool library from the ROCm installation of process pid.

    The path is inside the root directory of the process, so it also works for a
    process in a container.
    """
    return _find_in_process_rocm(
        pid, Path("rocprofiler-sdk", "librocprofiler-sdk-tool.so")
    )


def find_attach_native_tool_library(pid: int) -> Optional[str]:
    """Return the native tool from the ROCm installation of process pid.

    The path is inside the root directory of the process. None if the tool is
    missing or cannot attach.
    """
    tool_path = _find_in_process_rocm(
        pid, Path("rocprofiler-compute", NativeToolFinder.lib_name)
    )
    if tool_path is None:
        return None
    # Read the file: loading it would need the libraries of the process.
    local_path = PROCFS_ROOT / str(pid) / "root" / Path(tool_path).relative_to("/")
    if b"rocprofiler_configure_attach" not in local_path.read_bytes():
        return None
    return tool_path


@contextmanager
def file_lock(
    lock_path: Path,
    wait_message: str = "",
    acquired_message: str = "",
) -> Generator[None, None, None]:
    """Hold an exclusive advisory lock on a shared, multi-user lock file."""
    fd, mode = _open_shared_lock_fd(lock_path)
    with os.fdopen(fd, mode, encoding="utf-8") as lock_handle:
        try:
            fcntl.flock(lock_handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            if wait_message:
                print(wait_message, flush=True)
            fcntl.flock(lock_handle, fcntl.LOCK_EX)  # blocking wait
            if acquired_message:
                print(acquired_message, flush=True)
        yield


def _open_shared_lock_fd(lock_path: Path) -> Tuple[int, str]:
    """Open a shared world-rw lock file, creating it if needed.

    flock advisory locks do not require write access, so a read-only fd is
    enough to keep a legacy file owned by another user lockable.
    """
    nofollow = getattr(os, "O_NOFOLLOW", 0)  # don't open through a symlink
    cloexec = getattr(os, "O_CLOEXEC", 0)
    create_flags = os.O_RDWR | os.O_CREAT | os.O_EXCL | nofollow | cloexec
    try:
        fd = os.open(lock_path, create_flags, 0o666)
        os.fchmod(fd, 0o666)  # fchmod defeats umask -> world-rw
        return fd, "r+"
    except FileExistsError:
        pass  # already published; open the existing file below

    try:
        return os.open(lock_path, os.O_RDWR | nofollow | cloexec), "r+"
    except PermissionError:
        pass  # foreign-owned legacy file; fall back to read-only
    except OSError as e:
        raise RuntimeError(f"Cannot open lock file {lock_path}: {e}.") from e

    try:
        return os.open(lock_path, os.O_RDONLY | nofollow | cloexec), "r"
    except OSError as e:
        raise RuntimeError(
            f"Cannot open lock file {lock_path}: {e}. A stale lock file owned "
            "by another user may exist; remove it and retry."
        ) from e


def _classify_output_line(line: str) -> None:
    """Log a subprocess output line at the appropriate level.

    Profiler-internal messages go to DEBUG (visible with -v).
    Everything else goes to ERROR (always visible on failure).
    """
    if _PROFILER_INTERNAL_RE.match(line):
        console_debug(line)
    else:
        console_error(line, exit=False)


def _duplicate_rocm_install_message(output: str) -> Optional[str]:
    """Return the duplicate-ROCm hint if the output shows that failure."""
    if _LLVM_DUPLICATE_OPTION in output or _ROCPROFILER_REGISTER_CONFLICT in output:
        return _DUPLICATE_ROCM_MESSAGE
    return None


def keep_native_artifacts(source_dir: Path, workload_dir: Path, fbase: str) -> None:
    """Move the native tool's per-pid CSVs from source_dir into workload_dir.

    The pass name goes in each file name, because every pass is its own run
    with its own processes and dispatch ids.
    """
    for prefix, suffix in (
        (NATIVE_COUNTERS_PREFIX, "_native_counter_collection.csv"),
        (NATIVE_DISPATCH_PREFIX, "_dispatch.csv"),
        (NATIVE_KERNEL_SYMBOLS_PREFIX, "_kernel_symbols.csv"),
        (NATIVE_AGENTS_PREFIX, "_agents.csv"),
        (NATIVE_MARKERS_PREFIX, "_markers.csv"),
        (NATIVE_PC_SAMPLES_PREFIX, "_pc_samples.csv"),
    ):
        pattern = f"*{suffix}{csv_compression.GZIP_SUFFIX}"
        for source in sorted(source_dir.glob(pattern)):
            pid = source.name.split("_")[0]
            destination = csv_compression.compressed_name(
                workload_dir / f"{prefix}_{fbase}_{pid}.csv"
            )
            shutil.move(str(source), str(destination))
            console_debug(f"Kept native profiling data: {destination}")


def run_prof(
    fnames: Union[List[str], str],
    profiler_options: ProfilerOptions,
    workload_dir: str,
    arch: str,
    sdk_config: Optional[Dict[str, Any]],
    ml_api_trace_enabled: bool = False,
    retain_rocpd_output: bool = False,
) -> None:
    multiple_files = isinstance(fnames, list)
    if multiple_files and (
        (
            isinstance(profiler_options, dict)
            and profiler_options.get("ROCPROF_ITERATION_MULTIPLEXING") is None
        )
        or (
            isinstance(profiler_options, list)
            and "--iteration-multiplexing" not in profiler_options
        )
    ):
        console_error(
            "Multiple pmc files detected but ROCPROF_ITERATION_MULTIPLEXING is not set."
        )
        return

    fpath = Path(fnames[0]) if multiple_files else Path(fnames)
    fbase = fpath.stem
    if multiple_files:
        console_debug(f"pmc files: {', '.join([Path(fname).name for fname in fnames])}")
    else:
        console_debug(f"pmc file: {fpath.name}")

    # standard rocprof options
    if get_rocprof_cmd() == "rocprofiler-sdk":
        options = cast(Dict[str, Union[str, List[str]]], profiler_options).copy()
        if multiple_files:
            options["ROCPROF_COUNTERS"] = ", ".join([
                f"pmc: {' '.join(parse_pmc_perf(fname))}" for fname in fnames
            ])
        else:
            options["ROCPROF_COUNTERS"] = f"pmc: {' '.join(parse_pmc_perf(fnames))}"
        options["ROCPROF_AGENT_INDEX"] = "absolute"
    else:
        if multiple_files:
            console_error(
                "Multiple pmc files detected but rocprofv3 does not "
                "support multiple input files."
            )
            return
        default_options = ["-i", fnames]
        options = default_options + cast(List[str], profiler_options)
        options = ["-A", "absolute"] + options

    new_env = os.environ.copy()

    metrics_path: Optional[Path] = None
    if sdk_config is not None:
        metrics_path = _write_counter_definitions(
            fnames if multiple_files else [fnames], profiler_options, arch, sdk_config
        )
        new_env["ROCPROFILER_METRICS_PATH"] = f"/tmp/{metrics_path.name}"
        console_debug(
            "Adding env var for counter definitions: "
            f"ROCPROFILER_METRICS_PATH={new_env['ROCPROFILER_METRICS_PATH']}"
        )

    time_1 = time.time()

    output_path = Path(workload_dir + "/out/pmc_1")
    output_path.mkdir(parents=True, exist_ok=True)

    try:
        if get_rocprof_cmd() == "rocprofiler-sdk":
            app_cmd = options.pop("APP_CMD") if "APP_CMD" in options else None
            for key, value in options.items():
                new_env[key] = value
            # Log only the os.environ delta to avoid leaking secrets in shared logs.
            env_delta = {k: v for k, v in new_env.items() if os.environ.get(k) != v}
            console_debug(f"rocprof sdk env vars: {env_delta}")

            if is_live_attach(profiler_options):
                perform_attach_detach(new_env, options)
            else:
                if app_cmd is None:
                    console_error(
                        "APP_CMD, the workload's executable must be provided "
                        "when not in live attach mode"
                    )

                console_debug(f"rocprof sdk user provided command: {app_cmd}")
                success, output = capture_subprocess_output(
                    app_cmd, new_env=new_env, profileMode=True
                )
        else:
            # print in readable format using shlex
            console_debug(
                f"rocprof command: {shlex.join([get_rocprof_cmd()] + options)}"
            )
            # profile the app
            success, output = capture_subprocess_output(
                [get_rocprof_cmd()] + options, new_env=new_env, profileMode=True
            )
    finally:
        if metrics_path is not None:
            shutil.rmtree(metrics_path, ignore_errors=True)

    time_2 = time.time()
    console_debug(
        f"Finishing subprocess of pmc file(s), the time taken is "
        f"{int((time_2 - time_1) / 60)} m {str((time_2 - time_1) % 60)} sec "
    )

    if get_rocprof_cmd() != "rocprofiler-sdk":
        # rocprofv3 with yaml input file can write out/pass_1 instead of out/pmc_1
        # Move files from out/pass_1 to out/pmc_1 if pass_1 exists
        pass_1 = Path(workload_dir) / "out" / "pass_1"
        if pass_1.exists():
            shutil.copytree(
                pass_1, Path(workload_dir) / "out" / "pmc_1", dirs_exist_ok=True
            )

    if (not is_live_attach(profiler_options)) and (not success):
        for line in output.splitlines():
            stripped = line.strip()
            if stripped:
                _classify_output_line(stripped)
        duplicate_rocm_message = _duplicate_rocm_install_message(output)
        if duplicate_rocm_message is not None:
            console_error(duplicate_rocm_message, exit=False)
        if _FIRMWARE_TOO_OLD_RE.search(output):
            console_error(
                _OUTDATED_FIRMWARE_MESSAGE,
                exit_code=EXIT_CODE_OUTDATED_GPU_FIRMWARE,
            )
        console_error("Profiling execution failed.")

    out_dir = Path(workload_dir) / "out"
    out_pmc_1 = out_dir / "pmc_1"
    db_paths = sorted(out_pmc_1.glob("*/*.db"))

    native_tool_used = (
        get_rocprof_cmd() == "rocprofiler-sdk"
        and options["ROCPROF_COUNTER_COLLECTION"] == "0"
    )
    if native_tool_used:
        for db_name in db_paths:
            pid = db_name.stem.split("_")[0]
            native_counter_csv = csv_compression.compressed_name(
                out_pmc_1 / f"{pid}_native_counter_collection.csv"
            )
            if not native_counter_csv.is_file():
                console_debug(
                    f"No native counter CSV for pid {pid}; "
                    f"skipping rocpd update for {db_name}."
                )
                continue
            rocpd_data.update_rocpd_pmc_events(
                str(native_counter_csv),
                str(db_name),
            )
            console_debug(f"Updated rocpd db {db_name} with native tool counters.")

        # out_pmc_1 is deleted at the end of this function, so move the files
        # analyze needs into the workload directory first.
        keep_native_artifacts(out_pmc_1, Path(workload_dir), fbase)
        # An attach loads only the native tool, so there is no rocpd database.
        if is_live_attach(profiler_options):
            artifacts = find_native_artifacts(Path(workload_dir))
            if not any(artifact.counters for artifact in artifacts):
                console_warning(_NO_KERNEL_DATA_WARNING)
            shutil.rmtree(str(out_dir), ignore_errors=True)
            return
    # Write results_fbase.csv
    counter_csv = csv_compression.compressed_name(
        out_pmc_1 / f"{fbase}_counter_collection.csv"
    )
    marker_csv = csv_compression.compressed_name(
        out_pmc_1 / f"{fbase}_marker_api_trace.csv"
    )
    kernel_symbols_csv = csv_compression.compressed_name(
        Path(workload_dir) / f"rocpd_kernel_symbols_{fbase}.csv"
    )
    rocpd_data.convert_dbs_to_csv(
        [str(p) for p in db_paths],
        str(counter_csv),
        str(marker_csv),
        str(kernel_symbols_csv),
    )

    # Reset Dispatch_ID based on PID, Kernel_Name, Grid_Size, Workgroup_Size,
    # LDS_Per_Workgroup, Start_Timestamp, End_Timestamp, and Kernel_ID based on
    # Kernel_Name, Grid_Size, Workgroup_Size, LDS_Per_Workgroup.
    dispatch_ids = csv_ops.GroupIdAssigner(
        [
            "PID",
            "Kernel_Name",
            "Grid_Size",
            "Workgroup_Size",
            "LDS_Per_Workgroup",
            "Start_Timestamp",
            "End_Timestamp",
        ],
        "Dispatch_ID",
        start=1,
    )
    kernel_ids = csv_ops.GroupIdAssigner(
        ["Kernel_Name", "Grid_Size", "Workgroup_Size", "LDS_Per_Workgroup"],
        "Kernel_ID",
    )

    # The counter CSV has one row per dispatch per counter, so it is streamed
    # rather than held in memory. PID only groups dispatches; drop it from output.
    results_csv = csv_compression.compressed_name(
        Path(workload_dir) / f"results_{fbase}.csv"
    )

    # Subprocess succeeded but may have dispatched zero GPU kernels,
    # in which case the CSV is missing or has no data rows.
    try:
        rows_written = csv_ops.stream_csv_to_file(
            str(counter_csv),
            str(results_csv),
            transform=lambda row: kernel_ids.apply(dispatch_ids.apply(row)),
            drop_columns=["PID"],
        )
    except (FileNotFoundError, ValueError):
        rows_written = 0
    if not rows_written:
        results_csv.unlink(missing_ok=True)
        kernel_symbols_csv.unlink(missing_ok=True)
        console_warning(_NO_KERNEL_DATA_WARNING)
        shutil.rmtree(str(out_dir), ignore_errors=True)
        return
    # The native tool traced the ROCTX ranges, so the rocpd conversion has none to copy.
    if ml_api_trace_enabled and not native_tool_used:
        # results_*.csv already holds the relabeled counters the ML API trace
        # path needs; copy it and the marker trace to the workload dir.
        save_ml_api_trace_inputs(
            workload_dir, fbase, results_csv, src_marker=marker_csv
        )
    if retain_rocpd_output:
        for db_path in db_paths:
            pid = db_path.stem.split("_")[0]
            dest = Path(workload_dir) / f"{fbase}_{pid}.db"
            shutil.copyfile(db_path, dest)
            console_warning(f"Retaining large raw rocpd database: {dest}")
    # Remove temp directory
    shutil.rmtree(str(out_dir), ignore_errors=True)


@demarcate
def gen_sysinfo(
    workload_dir: str,
    app_cmd: str,
    skip_roof: bool,
    mspec: Any,  # noqa: ANN401
) -> None:
    data = mspec.get_class_members()

    # Append workload information to machine specs
    data["command"] = app_cmd
    data["workload_path"] = workload_dir

    blocks = ["SQ", "LDS", "SQC", "TA", "TD", "TCP", "TCC", "SPI", "CPC", "CPF"]
    if not skip_roof:
        blocks.append("roofline")
    data["ip_blocks"] = "|".join(blocks)

    # sysinfo.csv is the one profile CSV that stays plain.
    sysinfo_path = Path(workload_dir) / "sysinfo.csv"
    with open(sysinfo_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(data.keys()))
        writer.writeheader()
        writer.writerow(data)


def get_submodules(package_name: str) -> List[str]:
    """List all submodules for a target package"""

    submodules: list[str] = []

    # walk all submodules in target package
    package = importlib.import_module(package_name)
    for _, name, _ in pkgutil.walk_packages(package.__path__):
        pretty_name = name.split("_", 1)[1].replace("_", "")
        # ignore base submodule, add all other
        if pretty_name != "base":
            submodules.append(pretty_name)

    return submodules


def _write_counter_definitions(
    pmc_files: List[str],
    profiler_options: ProfilerOptions,
    arch: str,
    sdk_config: Dict[str, Any],
) -> Path:
    """Write the counter definitions for rocprofiler-sdk to a new temporary directory
    and return it. They come from sdk_config.yaml and the counter_def file next to
    each pmc file. An attach target reads them from its own /tmp."""
    counters = list(sdk_config["rocprofiler-sdk"]["counters"])
    for fname in pmc_files:
        fname_path = Path(fname)
        counter_def_fname = fname_path.parent / (
            "counter_def_" + fname_path.name[len("pmc_perf_") :]
        )
        if counter_def_fname.exists():
            with open(Path(counter_def_fname), encoding="utf-8") as file:
                counters.extend(yaml.safe_load(file)["rocprofiler-sdk"]["counters"])
    sdk_config = {
        **sdk_config,
        "rocprofiler-sdk": {**sdk_config["rocprofiler-sdk"], "counters": counters},
    }
    attach_pid = (
        profiler_options.get("ROCPROF_ATTACH_PID")
        if isinstance(profiler_options, dict)
        else None
    )
    metrics_parent = (
        PROCFS_ROOT / str(attach_pid) / "root" / "tmp" if attach_pid else Path("/tmp")
    )
    return Path(create_temp_rocprofiler_metrics_path(sdk_config, arch, metrics_parent))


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

        api = next(
            (api for api in _ATTACH_APIS if hasattr(c_lib, api.attach_name)), None
        )
        if api is None:
            console_error(f"No live attach functions found in {libname}")
        attach = getattr(c_lib, api.attach_name)
        detach = getattr(c_lib, api.detach_name)
        for function in (attach, detach):
            function.restype = ctypes.c_int
            function.argtypes = [api.pid_type]

        pid = options["ROCPROF_ATTACH_PID"]
        if pid is None:
            console_error("Live attach mode requires a process ID (ROCPROF_ATTACH_PID)")

        attach_status = attach(int(pid))
        if attach_status != 0:
            console_error(
                f"Error attaching to process {pid}, "
                f"{api.attach_name} returned {attach_status}. "
                "If you attached to this process before, note that the PC sampling "
                "settings, and the choice between counters and PC sampling, cannot "
                "change after the first attach. Restart the process to change them."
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

        detach_status = detach(int(pid))
        if detach_status == 0:
            return
        # The tree call also fails when a child exits while attached.
        if api.detach_name == "rocattach_detach_tree":
            console_warning(
                f"Some processes did not detach cleanly, {api.detach_name} returned "
                f"{detach_status}."
            )
        else:
            console_error(
                f"Error detaching from process {pid}, "
                f"{api.detach_name} returned {detach_status}"
            )


def _read_process_maps(pid: int) -> List[str]:
    """Return the lines of /proc/<pid>/maps."""
    maps_path = PROCFS_ROOT / str(pid) / "maps"
    return maps_path.read_text(encoding="utf-8", errors="replace").splitlines()


def _read_child_pids(pid: int) -> List[int]:
    """Return the child processes of pid, which each of its threads lists."""
    child_pids: List[int] = []
    for children_path in (PROCFS_ROOT / str(pid) / "task").glob("*/children"):
        try:
            child_pids += map(int, children_path.read_text(encoding="utf-8").split())
        except OSError:
            continue  # The thread has exited.
    return child_pids


def _find_attach_library_directory(pid: int) -> Optional[str]:
    """Return the attach library directory of process pid, or else of the first
    child process that has one, searched breadth first as the SDK attaches.
    """
    tree_pids = [pid]
    # tree_pids grows while the loop reads it, which walks the tree breadth first.
    for tree_pid in tree_pids:
        try:
            maps_lines = _read_process_maps(tree_pid)
        except OSError as error:
            if tree_pid == pid:
                console_error(f"Cannot read the memory map of process {pid}: {error}")
            continue  # The child has exited.
        directory = _find_mapped_library_directory(
            maps_lines, "librocprofiler-sdk-attach.so"
        )
        if directory is not None:
            return directory
        tree_pids += _read_child_pids(tree_pid)
    return None


def _find_in_process_rocm(pid: int, library: Path) -> Optional[str]:
    """Find library in the ROCm that process pid, or a child of it, loaded."""
    attach_library_dir = _find_attach_library_directory(pid)
    if attach_library_dir is None:
        return None
    library_path = Path(attach_library_dir, library)
    target_root = PROCFS_ROOT / str(pid) / "root"
    resolved = resolve_rocm_library_path(
        str(target_root / library_path.relative_to("/"))
    )
    if resolved is None or not Path(resolved).is_file():
        return None
    return str(library_path.parent / Path(resolved).name)


def _find_mapped_library_directory(
    maps_lines: List[str], library_name: str
) -> Optional[str]:
    """Return the directory of the first mapped file that matches library_name."""
    for line in maps_lines:
        if library_name in line and not line.endswith("(deleted)"):
            return str(Path(line[line.index("/") :]).parent)
    return None
