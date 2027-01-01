#!/usr/bin/env python3

# MIT License
#
# Copyright (c) 2024-2026 Advanced Micro Devices, Inc. All rights reserved.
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
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.

import os
import sys
import re
import argparse
import textwrap
import subprocess

# version info for rocprofiler-sdk / rocprofv3
CONST_VERSION_INFO = {
    "version": "@FULL_VERSION_STRING@",
    "git_revision": "@ROCPROFILER_SDK_GIT_REVISION@",
    "library_arch": "@CMAKE_LIBRARY_ARCHITECTURE@",
    "system_name": "@CMAKE_SYSTEM_NAME@",
    "system_processor": "@CMAKE_SYSTEM_PROCESSOR@",
    "system_version": "@CMAKE_SYSTEM_VERSION@",
    "compiler_id": "@CMAKE_CXX_COMPILER_ID@",
    "compiler_version": "@CMAKE_CXX_COMPILER_VERSION@",
    "rocm_version": "@rocm_version_FULL_VERSION@",
}

# `rocprofv3 --doctor` execs this script. SYNC: DOCTOR_FLAG and DOCTOR_COMMAND in
# source/lib/python/rocprofv3/doctor_result.py, and source/libexec/rocprofiler-sdk/
# rocprofv3-doctor/CMakeLists.txt for where it is installed.
DOCTOR_FLAG = "--doctor"
DOCTOR_LIBEXEC_DIR = "@CMAKE_INSTALL_LIBEXECDIR@"

# Perfetto's TraceConfig BufferConfig.size_kb field is a uint32_t, and the
# tracing service allocates size_kb * 1024 bytes and rejects the config when
# that byte count does not fit in a uint32_t. So although the option is named
# in "KB", the value is treated as KiB (multiplied by 1024). The usable range
# is 1 KiB up to floor((2^32 - 1) / 1024) = 4,194,303 KiB. These bounds mirror
# the C++ limits (defaults::perfetto_buffer_size_{min,max}_kb in
# source/lib/output/output_config.hpp) so both validation paths agree.
PERFETTO_BUFFER_SIZE_KB_MIN = 1
PERFETTO_BUFFER_SIZE_KB_MAX = ((1 << 32) - 1) // 1024
DEPRECATED_DIRECT_OUTPUT_FORMATS = ("csv", "pftrace", "otf2")
STATS_OUTPUT_FORMATS = ("csv", "json")
ATT_RESOURCE_MODES = ("default", "hsa", "code-object")
REATTACH_INVARIANT_FILTER = (
    r".*_trace|^pc_sampling_.*$|^att_.*$|"
    r"^(pmc|pmc_groups|output_config|extra_counters)$|"
    r"^selected_regions(_ref_count)?$|"
    r"^kernel_(include_regex|exclude_regex|iteration_range)$"
)

_BASH_COMPLETION_VALUE_HELP = {
    "output_format": (
        (
            "rocpd",
            "Complete SQLite output; all services and future additions (default)",
        ),
        ("json", "JSON for ad hoc programmatic analysis; schema is not stable"),
        (
            "csv",
            "Deprecated direct CSV; export using rocpd convert; incomplete coverage; "
            "new services are rocpd-only",
        ),
        (
            "pftrace",
            "Deprecated direct Perfetto output; export using rocpd convert; "
            "incomplete coverage; new services are rocpd-only",
        ),
        (
            "otf2",
            "Deprecated direct OTF2 output; export using rocpd convert; incomplete "
            "coverage; new services are rocpd-only",
        ),
    ),
    "log_level": (
        ("fatal", "Fatal errors only"),
        ("error", "Errors and fatal errors"),
        ("warning", "Warnings and errors"),
        ("info", "Informational messages"),
        ("trace", "Detailed tracing diagnostics"),
        ("env", "Environment configuration"),
        ("config", "Resolved tool configuration"),
    ),
    "ompt_trace": (
        ("all", "Collect every OMPT category (default)"),
        ("thread", "Thread lifecycle events"),
        ("parallel", "Parallel-region events"),
        ("task", "Task lifecycle and scheduling events"),
        ("sync", "Synchronization-region events"),
        ("mutex", "Mutex events"),
        ("target", "Target offload events"),
        ("device", "Device lifecycle events"),
        ("error", "OMPT error events"),
        ("true", "Alias for all categories"),
        ("false", "Disable OMPT tracing explicitly"),
    ),
    "replay_mode": (
        ("application", "Re-run the application once per counter group (default)"),
        (
            "kernel",
            "Replay kernels in process; beta and requires "
            "--kernel-replay-beta-enabled",
        ),
    ),
    "spm_sample_interval_unit": (("sclk_cycles", "Shader-clock cycles"),),
    "pc_sampling_unit": (
        ("instructions", "Sample by retired instructions"),
        ("cycles", "Sample by device cycles"),
        ("time", "Sample by elapsed time"),
    ),
    "pc_sampling_method": (
        ("stochastic", "Hardware stochastic sampling"),
        ("host_trap", "Host-trap sampling"),
    ),
    "summary_units": (
        ("sec", "Seconds"),
        ("msec", "Milliseconds"),
        ("usec", "Microseconds"),
        ("nsec", "Nanoseconds"),
    ),
    "collection_period_unit": (
        ("sec", "Seconds (default)"),
        ("hour", "Hours"),
        ("min", "Minutes"),
        ("msec", "Milliseconds"),
        ("usec", "Microseconds"),
        ("nsec", "Nanoseconds"),
    ),
    "perfetto_backend": (
        ("inprocess", "In-process Perfetto backend"),
        ("system", "System backend; requires traced and perfetto daemons"),
    ),
    "perfetto_buffer_fill_policy": (
        ("discard", "Drop new records when the buffer is full"),
        ("ring_buffer", "Overwrite the oldest records when the buffer is full"),
    ),
    "agent_index": (
        ("relative", "Logical agent index after cgroup masking (default)"),
        ("absolute", "Physical KFD topology node index"),
        ("type-relative", "Logical index within each agent type"),
    ),
    "att_resource_mode": (
        (
            "code-object",
            "Allocate at the first code object for each GPU (default)",
        ),
        ("default", "Let the profiler choose the allocation point"),
        ("hsa", "Allocate during HSA initialization"),
    ),
    "summary_output_file": (
        ("stderr", "Write the summary to standard error (default)"),
        ("stdout", "Write the summary to standard output"),
    ),
}

_BASH_COMPLETION_PATH_TYPES = {
    "input": "file",
    "extra_counters": "file",
    "preload": "file",
    "summary_output_file": "file",
    "output_directory": "directory",
    "rocm_root": "directory",
    "att_library_path": "directory",
}

_BASH_COMPLETION_BOOLEAN_HELP = (
    ("true", "Enable; implied when the option is specified without a value"),
    ("false", "Disable explicitly"),
)

# Keep synchronized with source/lib/output/output_key.cpp.
_BASH_COMPLETION_OUTPUT_SUBSTITUTIONS = (
    ("%argv%", "", "Entire command line condensed into a single string"),
    (
        "%argt%",
        "",
        "Command line with the first argument reduced to its basename",
    ),
    ("%args%", "", "Application arguments condensed into a single string"),
    ("%tag%", "", "Basename of the application executable"),
    (
        "%arg0%",
        "",
        "Application argument number 0; replace 0 with another index",
    ),
    ("%hostname%", "%h", "Network hostname"),
    ("%pid%", "%p", "Process identifier"),
    ("%ppid%", "", "Parent process identifier"),
    ("%pgid%", "", "Process group identifier"),
    ("%psid%", "", "Process session identifier"),
    ("%psize%", "", "Number of sibling processes"),
    ("%job%", "%j", "SLURM job identifier"),
    ("%rank%", "%r", "SLURM or MPI rank"),
    ("%size%", "%s", "MPI world size"),
    ("%nid%", "", "Rank when available, otherwise process identifier"),
    ("%cwd%", "", "Current working directory"),
    ("%launch_date%", "", "Launch date using ROCPROF_DATE_FORMAT"),
    ("%launch_time%", "", "Launch time using ROCPROF_TIME_FORMAT"),
    ("%env{NAME}%", "", "Value of environment variable NAME"),
)

_BASH_COMPLETION_FILE_DIRECTIVE = "__ROCPROFV3_COMPLETE_FILE__"
_BASH_COMPLETION_DIRECTORY_DIRECTIVE = "__ROCPROFV3_COMPLETE_DIRECTORY__"
_BASH_COMPLETION_DELEGATE_DIRECTIVE = "__ROCPROFV3_COMPLETE_DELEGATE__"


class dotdict(dict):
    """dot.notation access to dictionary attributes"""

    __getattr__ = dict.get
    __setattr__ = dict.__setitem__
    __delattr__ = dict.__delitem__

    def __init__(self, d):
        super(dotdict, self).__init__(d)
        for k, v in self.items():
            if isinstance(v, dict):
                self.__setitem__(k, dotdict(v))
            elif isinstance(v, (list, tuple)):
                self.__setitem__(
                    k,
                    [dotdict(i) if isinstance(i, (dict)) else i for i in v],
                )

    def __getstate__(self):
        return self.__dict__

    def __setstate__(self, d):
        self.__dict__ = d


def patch_message(msg, *args):
    msg = textwrap.dedent(msg)

    if len(args) > 0:
        msg = msg.format(*args)

    return msg.strip("\n").strip()


def fatal_error(msg, *args, exit_code=1):
    msg = patch_message(msg, *args)
    sys.stderr.write(f"[rocprofv3] Fatal error: {msg}\n")
    sys.stderr.flush()
    sys.exit(exit_code)


def warning(msg, *args):
    msg = patch_message(msg, *args)
    sys.stderr.write(f"[rocprofv3] Warning: {msg}\n")
    sys.stderr.flush()


def warn_deprecated_output_formats(output_formats):
    requested_formats = {
        str(itr).strip().lower() for itr in (output_formats or []) if str(itr).strip()
    }
    deprecated_formats = [
        itr for itr in DEPRECATED_DIRECT_OUTPUT_FORMATS if itr in requested_formats
    ]

    if deprecated_formats:
        display_names = {
            "csv": "CSV",
            "pftrace": "PFTrace (Perfetto)",
            "otf2": "OTF2",
        }
        warning(
            "The following direct rocprofv3 output format(s) are deprecated: "
            f"{', '.join(display_names[itr] for itr in deprecated_formats)}. "
            "Some tracing features, including hipFILE, rocSHMEM, and HIP event tracing, might not "
            "produce output in these formats. Use `--output-format rocpd` (the default), "
            "then run `rocpd convert -i <database>.db --output-format csv` when CSV "
            "output is needed."
        )


def warn_unsupported_stats_output_formats(stats_enabled, output_formats):
    if not stats_enabled:
        return

    requested_formats = list(
        dict.fromkeys(
            str(itr).strip().lower() for itr in (output_formats or []) if str(itr).strip()
        )
    )
    if any(itr in STATS_OUTPUT_FORMATS for itr in requested_formats):
        return

    if "rocpd" in requested_formats:
        recovery = (
            "use `rocpd summary -i <database>.db` to generate statistics from the "
            "rocpd database"
        )
    else:
        recovery = (
            "add `--output-format rocpd` and use `rocpd summary -i <database>.db` to "
            "generate statistics from the rocpd database"
        )

    warning(
        f"--stats has no effect for the requested output format(s) "
        f"{', '.join(requested_formats)}; {recovery}. Direct csv and json output also "
        "support --stats."
    )


def format_help(formatter, w=120, h=40):
    """Return a wider HelpFormatter, if possible."""
    try:
        kwargs = {"width": w, "max_help_position": h}
        formatter(None, **kwargs)
        return lambda prog: formatter(prog, **kwargs)
    except TypeError:
        return formatter


def strtobool(val):
    """Convert a string representation of truth to true or false.
    True values are 'y', 'yes', 't', 'true', 'on', and '1'; false values
    are 'n', 'no', 'f', 'false', 'off', and '0'.  Raises ValueError if
    'val' is anything else.
    """
    if isinstance(val, (list, tuple)):
        if len(val) > 1:
            val_type = type(val).__name__
            raise ValueError(f"invalid truth value {val} (type={val_type})")
        else:
            val = val[0]

    if isinstance(val, bool):
        return val
    elif isinstance(val, str) and val.lower() in ("y", "yes", "t", "true", "on", "1"):
        return True
    elif isinstance(val, str) and val.lower() in ("n", "no", "f", "false", "off", "0"):
        return False
    else:
        val_type = type(val).__name__
        raise ValueError(f"invalid truth value {val} (type={val_type})")


def perfetto_buffer_size_kb(val):
    if isinstance(val, bool) or not isinstance(val, (int, str)):
        raise argparse.ArgumentTypeError(f"invalid integer value: {val}")

    try:
        value = int(val)
    except (TypeError, ValueError):
        raise argparse.ArgumentTypeError(f"invalid integer value: {val}")

    if not PERFETTO_BUFFER_SIZE_KB_MIN <= value <= PERFETTO_BUFFER_SIZE_KB_MAX:
        raise argparse.ArgumentTypeError(
            f"must be between {PERFETTO_BUFFER_SIZE_KB_MIN} and "
            f"{PERFETTO_BUFFER_SIZE_KB_MAX} KB"
        )

    return value


def get_mpi_env_int(var_name, label, minimum):
    """Read an integer MPI environment variable, rejecting values that cannot be used.

    Returns None when the variable is not set, which callers treat as "undetected".
    """
    if var_name not in os.environ:
        return None

    value = os.environ[var_name]
    try:
        result = int(value)
    except ValueError:
        fatal_error(f"MPI {label} variable {var_name}='{value}' is not an integer")

    if result < minimum:
        fatal_error(
            f"MPI {label} variable {var_name}={result} is out of range "
            f"(expected {minimum} or greater)"
        )

    return result


def get_mpi_rank_and_size(custom_rank_env=None, custom_size_env=None):
    """Detect MPI rank and size from the same MPI implementation's environment variables.

    This ensures that rank and size come from the same source (e.g., both from OpenMPI,
    not mixing OpenMPI rank with SLURM size).

    Args:
        custom_rank_env: Optional custom environment variable name for rank detection.
        custom_size_env: Optional custom environment variable name for size detection.

    Returns:
        Tuple of (rank, size, rank_var, size_var) where:
        - rank and size are integers or None
        - rank_var and size_var are the environment variable names used (strings or None)
    """
    # If custom environment variables are specified, use them exclusively
    if custom_rank_env is not None and custom_size_env is not None:
        rank = get_mpi_env_int(custom_rank_env, "rank", 0)
        size = get_mpi_env_int(custom_size_env, "world size", 1)
        if rank is not None and size is not None and rank >= size:
            fatal_error(
                f"MPI rank variable {custom_rank_env}={rank} is out of range for world "
                f"size variable {custom_size_env}={size} (expected 0-{size - 1})"
            )
        return (rank, size, custom_rank_env, custom_size_env)

    for rank_var, size_var in [
        ["PBS_NODENUM", "PBS_O_TASKNUM"],  # most runtime-specific to most generic
        ["SLURM_PROCID", "SLURM_NTASKS"],
        ["PMI_RANK", "PMI_SIZE"],
        ["MV2_COMM_WORLD_RANK", "MV2_COMM_WORLD_SIZE"],
        ["OMPI_COMM_WORLD_RANK", "OMPI_COMM_WORLD_SIZE"],
        ["MPI_RANKID", "MPI_NRANKS"],
        ["MPI_LOCALRANKID", "MPI_LOCALNRANKS"],
        ["MPI_RANK", "MPI_SIZE"],
    ]:
        if rank_var in os.environ and size_var in os.environ:
            return (
                int(os.environ[rank_var]),
                int(os.environ[size_var]),
                rank_var,
                size_var,
            )

    # MPICH (PMI_ID is rank-like, but no corresponding size variable in this check)
    # Skip this to avoid returning incomplete information

    return (None, None, None, None)


def parse_rank_specification(rank_spec):
    """Parse a rank specification string and return a set of ranks.
    Supports comma-separated ranges and individual ranks.
    Examples: "0-3,8,10-15" -> {0,1,2,3,8,10,11,12,13,14,15}
              "0,1,2" -> {0,1,2}
    """
    ranks = set()
    if not rank_spec:
        return ranks

    for part in rank_spec.split(","):
        part = part.strip()
        match = re.match(r"^(\d+)-(\d+)$", part)
        if match:
            start, end = int(match.group(1)), int(match.group(2))
            if start > end:
                fatal_error(f"Invalid range: {part} (start > end)")
            ranks.update(range(start, end + 1))
        elif re.match(r"^\d+$", part):
            ranks.add(int(part))
        else:
            fatal_error(
                f"Invalid rank specification '{part}': not a valid integer or range"
            )

    return ranks


def should_rank_provide_output(
    mpi_ranks_spec=None, custom_rank_env=None, custom_size_env=None
):
    """Check if the current MPI rank should provide profile/trace output.
    Args:
        mpi_ranks_spec: String specification of ranks (e.g., "0-3,8,10-15")
                       If None, all ranks provide output (default behavior).
        custom_rank_env: Optional custom environment variable name for rank detection.
        custom_size_env: Optional custom environment variable name for world size detection.
    Returns:
        True if this rank should provide output, False otherwise.
    """
    # If no specification provided, all ranks provide output (default)
    if not mpi_ranks_spec:
        return True

    # Get both rank and size from the same source
    current_rank, world_size, _, _ = get_mpi_rank_and_size(
        custom_rank_env, custom_size_env
    )

    # If we can't detect the rank, assume we should provide output
    if current_rank is None:
        return True

    # Parse the rank specification
    selected_ranks = parse_rank_specification(mpi_ranks_spec)

    # Validate that selected ranks are within the valid range
    if world_size is not None and selected_ranks:
        max_selected_rank = max(selected_ranks)
        if max_selected_rank >= world_size:
            fatal_error(
                f"Invalid rank specification: rank {max_selected_rank} is out of range. "
                f"MPI world size is {world_size} (valid ranks: 0-{world_size - 1})"
            )

    # Check if current rank is in the selected set
    return current_rank in selected_ranks


def resolve_library_path(val, args, is_sdk_lib=True):
    from pathlib import Path

    if not isinstance(args, dotdict):
        args = dotdict(args)

    ROCPROF_SDK_VERSION = ".".join(CONST_VERSION_INFO["version"].split(".")[0:3])
    ROCPROF_SDK_SOVERSION = CONST_VERSION_INFO["version"].split(".")[0]

    # set default values
    for name, value in [
        ["required", True],
        ["readlink", False],
        ["realpath", False],
        ["sdk_version", ROCPROF_SDK_VERSION],
        ["sdk_soversion", ROCPROF_SDK_SOVERSION],
    ]:
        # set the attribute if it doesn't exist or value is set to None
        if not hasattr(args, name) or (
            hasattr(args, name) and getattr(args, name) is None
        ):
            setattr(args, name, value)

    if is_sdk_lib:
        if not os.path.exists(val) and args.sdk_soversion:
            val = f"{val}.{args.sdk_soversion}"

        if not os.path.exists(val) and args.sdk_version:
            val = f"{val}.{args.sdk_version}"

    if args.required and not os.path.exists(val):
        fatal_error(f"Failed to resolve path. '{val}' does not exist")

    if os.path.islink(val):
        if args.readlink:
            lnk = Path(val).readlink()
            if not lnk.is_absolute():
                val = os.path.join(Path(val).parent.absolute(), lnk)
            else:
                val = f"{lnk}"
        if args.realpath:
            val = os.path.realpath(val)
    else:
        if args.realpath:
            val = os.path.realpath(val)

    return val


def get_att_paths(args):
    ROCPROFV3_DIR = os.path.dirname(os.path.realpath(__file__))
    ROCM_DIR = os.path.dirname(ROCPROFV3_DIR)
    if args.rocm_root is not None:
        ROCM_DIR = os.path.abspath(args.rocm_root)

    library_paths = []

    if args.att_library_path:
        library_paths.extend(args.att_library_path)
    elif os.environ.get("ROCPROF_ATT_LIBRARY_PATH"):
        # Return a list (not a bare str) so the caller iterates over paths and
        # not over the individual characters of the string. Support a
        # colon-separated list for consistency with LD_LIBRARY_PATH.
        for itr in os.environ["ROCPROF_ATT_LIBRARY_PATH"].split(":"):
            if itr and itr not in library_paths:
                library_paths += [itr]
    else:
        default_lib_path_env = os.environ.get("LD_LIBRARY_PATH", "").split(":") + [
            f"{ROCM_DIR}/lib"
        ]
        for itr in default_lib_path_env:
            if itr not in library_paths:
                library_paths += [itr]

    return library_paths


def check_att_capability(args, att_lib_name="librocprof-trace-decoder.so"):
    library_paths = get_att_paths(args)

    for path in library_paths:
        # Skip entries that are not existing directories so a stray value (e.g.
        # an empty string, a file, or a bad path) cannot become an os.walk()
        # root and silently trigger a full "/" scan.
        if not path or not os.path.isdir(path):
            continue
        for root, dirs, files in os.walk(path, topdown=True):
            for itr in files:
                if att_lib_name in itr:
                    args.att_library_path = resolve_library_path(
                        root, args, is_sdk_lib=False
                    )
                    return True

    return False


class booleanArgAction(argparse.Action):
    def __call__(self, parser, args, value, option_string=None):
        setattr(args, self.dest, strtobool(value))


# Categories recognized by --ompt-trace
OMPT_TRACE_CATEGORIES = (
    "all",
    "thread",
    "parallel",
    "task",
    "sync",
    "mutex",
    "target",
    "device",
    "error",
)


class omptTraceArgAction(argparse.Action):
    def __call__(self, parser, args, values, option_string=None):
        # nargs="*" with no value -> values is an empty list -> bare bool
        if not values:
            setattr(args, self.dest, True)
            setattr(args, f"{self.dest}_operations", "")
            return

        tokens = [str(v).strip().lower() for v in values if str(v).strip()]

        # Reject comma-containing tokens with an explicit migration hint, so users
        # who tried 'parallel,task,target' (a natural-looking but inconsistent
        # spelling) get an actionable error instead of "unknown category".
        bad_commas = [t for t in tokens if "," in t]
        if bad_commas:
            parser.error(
                "--ompt-trace: tokens must be space-separated, not comma-separated; "
                "use e.g. '--ompt-trace parallel task target' (got {bad!r})".format(
                    bad=" ".join(bad_commas),
                )
            )

        # Single bool-like token preserves the historical --ompt-trace=true/false contract
        if len(tokens) == 1:
            try:
                bool_val = strtobool(tokens[0])
                setattr(args, self.dest, bool_val)
                setattr(args, f"{self.dest}_operations", "")
                return
            except (ValueError, AttributeError):
                pass

        unknown = [t for t in tokens if t not in OMPT_TRACE_CATEGORIES]
        if unknown:
            parser.error(
                "--ompt-trace: unknown categor{plural} {bad!r}; "
                "valid categories: {good}".format(
                    plural="ies" if len(unknown) > 1 else "y",
                    bad=" ".join(unknown),
                    good=" ".join(OMPT_TRACE_CATEGORIES),
                )
            )

        # "all" is the natural superset and is equivalent to no filter
        if "all" in tokens:
            extra = [t for t in tokens if t != "all"]
            if extra:
                warning(
                    "--ompt-trace: 'all' already selects every category; ignoring "
                    "additional categor{plural} {extra}".format(
                        plural="ies" if len(extra) > 1 else "y",
                        extra=" ".join(extra),
                    )
                )
            tokens = []
        setattr(args, self.dest, True)
        # The tool-side env var still uses comma separation (env vars are single
        # strings; the rest of the SDK uses comma for list-valued env vars).
        setattr(args, f"{self.dest}_operations", ",".join(tokens))


def build_argument_parser():

    usage_examples = """

%(prog)s requires double-hyphen (--) before the application to be executed, e.g.

    $ rocprofv3 [<rocprofv3-option> ...] -- <application> [<application-arg> ...]
    $ rocprofv3 --hip-trace -- ./myapp -n 1

For MPI applications (or other job launchers such as SLURM), place rocprofv3 inside the job launcher:

    $ mpirun -n 4 rocprofv3 --hip-trace -- ./mympiapp

For MPI applications, select specific ranks to provide profile/trace output:

    $ mpirun -n 16 rocprofv3 --hip-trace --profile-mpi-ranks 0-3,8 -- ./mympiapp
    $ srun -n 32 rocprofv3 --hip-trace --profile-mpi-ranks 0 -- ./myapp

For attachment profiling of running processes:

    $ rocprofv3 --attach <PID> --hip-trace --kernel-trace
    $ rocprofv3 --attach 1234 --attach-duration-msec 10 --hsa-trace

"""

    # Create the parser
    parser = argparse.ArgumentParser(
        description="ROCProfilerV3 Run Script",
        usage="%(prog)s [options] -- <application> [application options]",
        epilog=usage_examples,
        allow_abbrev=False,
        formatter_class=format_help(argparse.RawTextHelpFormatter),
    )

    def add_parser_bool_argument(gparser, *args, **kwargs):
        gparser.add_argument(
            *args,
            **kwargs,
            action=booleanArgAction,
            nargs="?",
            const=True,
            type=str,
            required=False,
            metavar="BOOL",
        )

    parser.add_argument(
        "-v",
        "--version",
        action="store_true",
        help="Print the version information and exit",
    )

    io_options = parser.add_argument_group("I/O options")

    io_options.add_argument(
        "-i",
        "--input",
        help="Input file for run configuration (JSON or YAML) or counter collection (TXT)",
        required=False,
    )
    io_options.add_argument(
        "-o",
        "--output-file",
        help="For the output file name. If nothing specified default path is `%%hostname%%/%%pid%%`",
        default=None,
        type=str,
        required=False,
    )
    io_options.add_argument(
        "-d",
        "--output-directory",
        help="For adding output path where the output files will be saved. If nothing specified default path is `%%hostname%%/%%pid%%`",
        default=None,
        type=str,
        required=False,
    )
    io_options.add_argument(
        "-f",
        "--output-format",
        help="For adding output format (supported formats: csv, json, pftrace, otf2, rocpd). Direct csv, pftrace, and otf2 output is deprecated; use rocpd and rocpd convert",
        nargs="+",
        default=None,
        choices=("csv", "json", "pftrace", "otf2", "rocpd"),
        type=str.lower,
    )
    add_parser_bool_argument(
        io_options,
        "--output-config",
        help="Generate a output file of the rocprofv3 configuration, e.g. out_config.json",
    )
    io_options.add_argument(
        "--log-level",
        help="Set the desired log level",
        default=None,
        choices=("fatal", "error", "warning", "info", "trace", "env", "config"),
        type=str.lower,
    )
    io_options.add_argument(
        "-E",
        "--extra-counters",
        help="Path to YAML file containing extra counter definitions",
        type=str,
        required=False,
    )

    aggregate_tracing_options = parser.add_argument_group("Aggregate tracing options")

    add_parser_bool_argument(
        aggregate_tracing_options,
        "-r",
        "--runtime-trace",
        help="Collect tracing data for HIP runtime API, Marker (ROCTx) API, RCCL API, rocDecode API, rocJPEG API, rocSHMEM API, hipFILE API, HIP event barriers, Memory operations (copies, scratch, and allocation), and Kernel dispatches. Similar to --sys-trace but without tracing HIP compiler API and the underlying HSA API.",
    )
    add_parser_bool_argument(
        aggregate_tracing_options,
        "-s",
        "--sys-trace",
        help="Collect tracing data for HIP API, HSA API, Marker (ROCTx) API, RCCL API, rocDecode API, rocJPEG API, rocSHMEM API, hipFILE API, HIP event barriers, Memory operations (copies, scratch, and allocations), and Kernel dispatches.",
    )

    basic_tracing_options = parser.add_argument_group("Basic tracing options")

    # Add the arguments
    add_parser_bool_argument(
        basic_tracing_options,
        "--hip-trace",
        help="Combination of --hip-runtime-trace and --hip-compiler-trace (which in turn enables --hip-event-trace and --hip-graph-trace). This option only enables the tracing of the HIP API. Unlike previous iterations of rocprof, this does not enable kernel tracing, memory copy tracing, etc",
    )
    add_parser_bool_argument(
        basic_tracing_options,
        "--marker-trace",
        help="For collecting Marker (ROCTx) Traces. Similar to --roctx-trace option in earlier rocprof versions but with improved ROCTx library with more features",
    )
    add_parser_bool_argument(
        basic_tracing_options,
        "--kernel-trace",
        help="For collecting Kernel Dispatch Traces",
    )
    add_parser_bool_argument(
        basic_tracing_options,
        "--hip-graph-trace",
        help="For collecting one record per hipGraphLaunch invocation. Emits graph launch records to JSON and rocpd with the graph_exec_id and kernel_dispatch_count for each launch. Independent of --kernel-trace; kernel-dispatch records are emitted by --kernel-trace. Automatically enabled by --hip-trace and --hip-runtime-trace.",
    )
    add_parser_bool_argument(
        basic_tracing_options,
        "--hip-event-trace",
        help="Trace GPU-side HIP event barriers produced by hipEventRecord and hipStreamWaitEvent. Emits hip_event records to JSON and rocpd with the operation, event handle, queue, and source queue for cross-stream dependencies. Independent of --kernel-trace. Automatically enabled by --hip-trace and --hip-runtime-trace. Use rocpd convert for CSV or Perfetto output.",
    )
    add_parser_bool_argument(
        basic_tracing_options,
        "--memory-copy-trace",
        help="For collecting Memory Copy Traces. This was part of HIP and HSA traces in previous rocprof versions but is now a separate option",
    )
    add_parser_bool_argument(
        basic_tracing_options,
        "--memory-allocation-trace",
        help="For collecting Memory Allocation Traces. Displays starting address, allocation size, and agent where allocation occurred.",
    )
    add_parser_bool_argument(
        basic_tracing_options,
        "--kfd-trace",
        help="For collecting --kfd-page-migration-trace, --kfd-page-mapping-trace, --kfd-queue-trace, and --kfd-dropped-events-trace. KFD (Kernel Fusion Driver) traces capture low level driver routines involved in mapping, unmapping, and migration of data between GPU and system memories, as well as eviction/restoration of GPU queues to facilitate such routines.",
    )
    add_parser_bool_argument(
        basic_tracing_options,
        "--scratch-memory-trace",
        help="For collecting Scratch Memory operations Traces. Helps in determining scratch allocations and manage them efficiently",
    )
    add_parser_bool_argument(
        basic_tracing_options,
        "--hsa-trace",
        help="For collecting --hsa-core-trace, --hsa-amd-trace,--hsa-image-trace and --hsa-finalizer-trace. This option only enables the tracing of the HSA API. Unlike previous iterations of rocprof, this does not enable kernel tracing, memory copy tracing, etc",
    )
    add_parser_bool_argument(
        basic_tracing_options,
        "--rccl-trace",
        help="For collecting RCCL(ROCm Communication Collectives Library. Also pronounced as 'Rickle' ) Traces",
    )
    basic_tracing_options.add_argument(
        "--ompt-trace",
        action=omptTraceArgAction,
        nargs="*",
        type=str,
        required=False,
        default=None,
        metavar="CATEGORY",
        help=(
            "For collecting OMPT (OpenMP Tools) Traces. With no value (or "
            "'true'/'all') collects every OMPT operation. Pass a space-separated "
            "list of categories to filter, e.g. '--ompt-trace parallel task "
            "target'. Categories: " + " ".join(OMPT_TRACE_CATEGORIES)
        ),
    )
    add_parser_bool_argument(
        basic_tracing_options,
        "--kokkos-trace",
        help="Enable built-in Kokkos Tools support (implies --marker-trace and --kernel-rename)",
    )
    add_parser_bool_argument(
        basic_tracing_options,
        "--rocdecode-trace",
        help="For collecting rocDecode Traces",
    )
    add_parser_bool_argument(
        basic_tracing_options,
        "--rocjpeg-trace",
        help="For collecting rocJPEG Traces",
    )
    add_parser_bool_argument(
        basic_tracing_options,
        "--rocshmem-trace",
        help="For collecting rocSHMEM (ROCm SHared MEMory) host-stream API Traces",
    )
    add_parser_bool_argument(
        basic_tracing_options,
        "--hipfile-trace",
        help="For collecting hipFILE Traces",
    )

    extended_tracing_options = parser.add_argument_group("Granular tracing options")

    add_parser_bool_argument(
        extended_tracing_options,
        "--hip-runtime-trace",
        help="For collecting HIP Runtime API Traces, e.g. public HIP API functions starting with 'hip' (i.e. hipSetDevice).",
    )
    add_parser_bool_argument(
        extended_tracing_options,
        "--hip-compiler-trace",
        help="For collecting HIP Compiler generated code Traces, e.g. HIP API functions starting with '__hip' (i.e. __hipRegisterFatBinary).",
    )
    add_parser_bool_argument(
        extended_tracing_options,
        "--hsa-core-trace",
        help="For collecting HSA API Traces (core API), e.g. HSA functions prefixed with only 'hsa_' (i.e. hsa_init).",
    )
    add_parser_bool_argument(
        extended_tracing_options,
        "--hsa-amd-trace",
        help="For collecting HSA API Traces (AMD-extension API), e.g. HSA function prefixed with 'hsa_amd_' (i.e. hsa_amd_coherency_get_type).",
    )
    add_parser_bool_argument(
        extended_tracing_options,
        "--hsa-image-trace",
        help="For collecting HSA API Traces (Image-extension API), e.g. HSA functions prefixed with only 'hsa_ext_image_' (i.e. hsa_ext_image_get_capability).",
    )
    add_parser_bool_argument(
        extended_tracing_options,
        "--hsa-finalizer-trace",
        help="For collecting HSA API Traces (Finalizer-extension API), e.g. HSA functions prefixed with only 'hsa_ext_program_' (i.e. hsa_ext_program_create).",
    )

    add_parser_bool_argument(
        extended_tracing_options,
        "--kfd-page-migration-trace",
        help="For collecting KFD Trace events involving migration of pages across memory devices.",
    )

    add_parser_bool_argument(
        extended_tracing_options,
        "--kfd-page-mapping-trace",
        help="For collecting KFD Trace events involving faulting, mapping, and invalidation of pages.",
    )

    add_parser_bool_argument(
        extended_tracing_options,
        "--kfd-queue-trace",
        help="For collecting KFD Trace events involving GPU queue eviction and restore operations.",
    )

    add_parser_bool_argument(
        extended_tracing_options,
        "--kfd-dropped-events-trace",
        help="For collecting KFD Trace events involving events dropped by KFD.",
    )

    counter_collection_options = parser.add_argument_group("Counter collection options")

    counter_collection_options.add_argument(
        "--pmc",
        help=(
            "Specify Performance Monitoring Counters to collect (space-separated). "
            "For single-pass: --pmc COUNTER1 COUNTER2 ... "
            'For multi-pass: --pmc "GROUP1_C1 GROUP1_C2" --pmc "GROUP2_C1 GROUP2_C2" ... '
            "Note: Use multiple --pmc flags for multi-pass collection when counters "
            "cannot be collected simultaneously due to hardware limitations"
        ),
        default=None,
        nargs="*",
        action="append",
    )

    kernel_replay_options = parser.add_argument_group("Kernel replay options (beta)")

    kernel_replay_options.add_argument(
        "--replay-mode",
        help=(
            "Select the counter-collection replay strategy. "
            "'kernel' collects all counter groups within a single application run via in-process "
            "kernel replay: each dispatch is replayed once per counter group, with device-memory "
            "snapshot/restore between passes, instead of re-running the whole application per "
            "group. Requires --pmc and --kernel-replay-beta-enabled. "
            "'application' (default) re-runs the whole application once per counter group."
        ),
        choices=("kernel", "application"),
        default=None,
    )

    add_parser_bool_argument(
        kernel_replay_options,
        "--kernel-replay-beta-enabled",
        help=(
            "Acknowledge that kernel replay (--replay-mode kernel) is a beta feature and its "
            "behaviour may change in a future release. Required when --replay-mode kernel is "
            "specified. This does not select kernel replay on its own: pass --replay-mode kernel "
            "as well, otherwise the acknowledgement is rejected rather than silently ignored."
        ),
    )

    spm_options = parser.add_argument_group("Streaming Performance Monitor(SPM) options")

    add_parser_bool_argument(
        spm_options,
        "--spm-beta-enabled",
        help="enable SPM; beta version",
    )

    spm_options.add_argument(
        "--spm",
        help=(
            "Specify SPM events to collect(comma OR space separated in case of more than 1 counters). "
            "Note: job will fail if entire set of counters cannot be collected in single pass"
        ),
        default=None,
        nargs="*",
    )

    spm_options.add_argument(
        "--spm-sample-interval",
        help="Specifies the sampling interval for SPM counter collection. It is used with spm-sample-interval-unit to define how frequently counters are sampled",
        default=None,
        type=int,
    )

    spm_options.add_argument(
        "--spm-sample-interval-unit",
        help="Specifies the unit for the SPM sample interval. Used with --spm-sample-interval to define the sampling interval",
        default=None,
        type=str.lower,
        choices=("sclk_cycles", "refclk_cycles"),
    )

    pc_sampling_options = parser.add_argument_group("PC sampling options")

    add_parser_bool_argument(
        pc_sampling_options,
        "--pc-sampling-beta-enabled",
        help="enable pc sampling support; beta version",
    )

    pc_sampling_options.add_argument(
        "--pc-sampling-unit",
        help="",
        default=None,
        type=str.lower,
        choices=("instructions", "cycles", "time"),
    )

    pc_sampling_options.add_argument(
        "--pc-sampling-method",
        help="",
        default=None,
        type=str.lower,
        choices=("stochastic", "host_trap"),
    )

    pc_sampling_options.add_argument(
        "--pc-sampling-interval",
        help="",
        default=None,
        type=int,
    )

    isa_decode_options = parser.add_argument_group("ISA decode options")

    add_parser_bool_argument(
        isa_decode_options,
        "--complete-isa-decode",
        help=(
            "Persist the instruction text and comments resolved during PC sampling "
            "ISA decode directly in ROCPD output. "
            "Default: off (ROCPD post-processing lazily disassembles local code objects "
            "whose bytes still match their recorded content hash when no text is "
            "stored). For PC sampling this adds one row per distinct sampled program "
            "counter to the database."
        ),
    )

    post_processing_options = parser.add_argument_group("Post-processing tracing options")

    add_parser_bool_argument(
        post_processing_options,
        "--stats",
        help="For collecting statistics of enabled tracing types. Must be combined with one or more tracing options. No default kernel stats unlike previous rocprof versions",
    )
    add_parser_bool_argument(
        post_processing_options,
        "-S",
        "--summary",
        help="Output single summary of tracing data at the conclusion of the profiling session",
    )
    add_parser_bool_argument(
        post_processing_options,
        "-D",
        "--summary-per-domain",
        help="Output summary for each tracing domain at the conclusion of the profiling session",
    )
    post_processing_options.add_argument(
        "--summary-groups",
        help="Output a summary for each set of domains matching the regular expression, e.g. 'KERNEL_DISPATCH|MEMORY_COPY' will generate a summary from all the tracing data in the KERNEL_DISPATCH and MEMORY_COPY domains; '*._API' will generate a summary from all the tracing data in the HIP_API, HSA_API, and MARKER_API domains",
        nargs="+",
        default=None,
        type=str,
        metavar="REGULAR_EXPRESSION",
    )

    summary_options = parser.add_argument_group("Summary options")

    summary_options.add_argument(
        "--summary-output-file",
        help="Output summary to a file, stdout, or stderr (default: stderr)",
        default=None,
        type=str,
    )
    summary_options.add_argument(
        "-u",
        "--summary-units",
        help="Timing units for output summary",
        default=None,
        type=str,
        choices=("sec", "msec", "usec", "nsec"),
    )

    kernel_naming_options = parser.add_argument_group("Kernel naming options")

    add_parser_bool_argument(
        kernel_naming_options,
        "-M",
        "--mangled-kernels",
        help="Do not demangle the kernel names",
    )
    add_parser_bool_argument(
        kernel_naming_options,
        "-T",
        "--truncate-kernels",
        help="Truncate the demangled kernel names. In earlier rocprof versions, this was known as --basenames [on/off]",
    )
    add_parser_bool_argument(
        kernel_naming_options,
        "--kernel-rename",
        help="Use region names defined by roctxRangePush/roctxRangePop regions to rename the kernels. Known as --roctx-rename in earlier rocprof versions",
    )

    filter_options = parser.add_argument_group("Filtering options")

    filter_options.add_argument(
        "--profile-mpi-ranks",
        help="Specify which MPI ranks should provide profile/trace output using comma-separated ranges and individual ranks (e.g., '0-3,8,10-15'). If not specified, all ranks provide output. The tool runs on all ranks but only selected ranks generate output files.",
        default=os.environ.get("ROCPROF_MPI_RANKS", None),
        type=str,
        metavar="RANK_SPECIFICATION",
    )
    filter_options.add_argument(
        "--mpi-world-rank-variable",
        help="Specify the environment variable to use for determining the MPI rank (e.g., 'MY_CUSTOM_RANK_VAR'). If not specified, the tool will automatically detect the rank from common MPI environment variables.",
        default=None,
        type=str,
        metavar="ENVIRONMENT_VARIABLE",
    )
    filter_options.add_argument(
        "--mpi-world-size-variable",
        help="Specify the environment variable to use for determining the MPI world size (e.g., 'MY_CUSTOM_SIZE_VAR'). If not specified, the tool will automatically detect the world size from common MPI environment variables.",
        default=None,
        type=str,
        metavar="ENVIRONMENT_VARIABLE",
    )
    filter_options.add_argument(
        "--kernel-include-regex",
        help="Include the kernels matching this filter from counter-collection, thread-trace data and kernel replay (non-matching kernels will be excluded)",
        default=None,
        type=str,
        metavar="REGULAR_EXPRESSION",
    )
    filter_options.add_argument(
        "--kernel-exclude-regex",
        help="Exclude the kernels matching this filter from counter-collection, thread-trace data and kernel replay (applied after --kernel-include-regex option)",
        default=None,
        type=str,
        metavar="REGULAR_EXPRESSION",
    )
    filter_options.add_argument(
        "--kernel-iteration-range",
        help="Iteration range",
        nargs="+",
        default=None,
        type=str,
    )
    filter_options.add_argument(
        "-P",
        "--collection-period",
        help="The times are specified in seconds by default, but the unit can be changed using the `--collection-period-unit` option. Start Delay Time is the time in seconds before the collection begins, Collection Time is the duration in seconds for which data is collected, and Rate is the number of times the cycle is repeated. A repeat of 0 indicates that the cycle will repeat indefinitely. Users can specify multiple configurations, each defined by a triplet in the format `start_delay:collection_time:repeat`",
        nargs="+",
        default=None,
        type=str,
        metavar=("(START_DELAY_TIME):(COLLECTION_TIME):(REPEAT)"),
    )
    filter_options.add_argument(
        "--collection-period-unit",
        help="To change the unit used in `--collection-period` or `-P`, you can specify the desired unit using the `--collection-period-unit` option. The available units are `hour` for hours, `min` for minutes, `sec` for seconds, `msec` for milliseconds, `usec` for microseconds, and `nsec` for nanoseconds",
        nargs=1,
        default=["sec"],
        type=str,
        choices=("hour", "min", "sec", "msec", "usec", "nsec"),
    )
    add_parser_bool_argument(
        filter_options,
        "--selected-regions",
        help="If set, rocprofv3 will only profile regions of code surrounded by roctxProfilerResume(0) and roctxProfilerPause(0).",
    )
    add_parser_bool_argument(
        filter_options,
        "--selected-regions-ref-count",
        help="If set, rocprofv3 will reference count roctxProfilerResume and roctxProfilerPause calls to ignore nested pause/resume pairs",
    )

    perfetto_options = parser.add_argument_group("Perfetto-specific options")

    perfetto_options.add_argument(
        "--perfetto-backend",
        help="Perfetto data collection backend. 'system' mode requires starting traced and perfetto daemons",
        default=None,
        type=str,
        nargs=1,
        choices=("inprocess", "system"),
    )
    perfetto_options.add_argument(
        "--perfetto-buffer-size",
        help=f"Size of buffer for perfetto output in KB ({PERFETTO_BUFFER_SIZE_KB_MIN}-{PERFETTO_BUFFER_SIZE_KB_MAX}). default: 1 GB",
        default=None,
        type=perfetto_buffer_size_kb,
        metavar="KB",
    )
    perfetto_options.add_argument(
        "--perfetto-buffer-fill-policy",
        help="Policy for handling new records when perfetto has reached the buffer limit",
        default=None,
        type=str,
        choices=("discard", "ring_buffer"),
    )
    perfetto_options.add_argument(
        "--perfetto-shmem-size-hint",
        help="Perfetto shared memory size hint in KB. default: 64 KB",
        default=None,
        type=int,
        metavar="KB",
    )

    display_options = parser.add_argument_group("Display options")

    add_parser_bool_argument(
        display_options,
        "-L",
        "--list-avail",
        help="List available PC sampling configurations, SPM configurations, and metrics for counter collection. Backed by a valid YAML file. In earlier rocprof versions, this was known as --list-basic, --list-derived and --list-counters",
    )

    add_parser_bool_argument(
        display_options,
        "--group-by-queue",
        help="For displaying the HIP streams that kernels and memory copy operations are submitted to rather than HSA queues.",
    )

    advanced_options = parser.add_argument_group("Advanced options")

    advanced_options.add_argument(
        "--preload",
        help="Libraries to prepend to LD_PRELOAD (useful for sanitizer libraries)",
        default=os.environ.get("ROCPROF_PRELOAD", "").split(":"),
        nargs="*",
    )

    advanced_options.add_argument(
        "--rocm-root",
        help="Use the given path as the root ROCm path instead of the relative path of this script",
        type=str,
        metavar="PATH",
        default=None,
    )
    advanced_options.add_argument(
        "--sdk-soversion",
        help="Use provided rocprofiler-sdk shared object version number when resolving library paths, e.g. `--sdk-soversion=X` for librocprofiler-sdk.so.X",
        type=int,
        default=None,
    )
    advanced_options.add_argument(
        "--sdk-version",
        help="Use provided rocprofiler-sdk version number when resolving library paths, e.g. `--sdk-version=X.Y.Z` for librocprofiler-sdk.so.X.Y.Z",
        type=str,
        default=None,
    )
    add_parser_bool_argument(
        advanced_options,
        "--readlink",
        help=argparse.SUPPRESS,
    )
    add_parser_bool_argument(
        advanced_options,
        "--realpath",
        help=argparse.SUPPRESS,
    )
    advanced_options.add_argument(
        "--benchmark-mode",
        choices=(
            "disabled-sdk-contexts",
            "sdk-buffer-overhead",
            "sdk-callback-overhead",
            "tool-runtime-overhead",
            "execution-profile",
        ),
        help=argparse.SUPPRESS,
        default=None,
        type=str.lower,
    )
    advanced_options.add_argument(
        "-A",
        "--agent-index",
        choices=("absolute", "relative", "type-relative"),
        help="""absolute == node_id, e.g. Agent-0, Agent-2, Agent-4- absolute index of the agent regardless of cgroups masking.
        This is a monotonically increasing number that is incremented for every folder in /sys/class/kfd/kfd/topology/nodes.
    relative == logical_node_id,
        e.g. Agent-0, Agent-1, Agent-2- relative index of the agent accounting for cgroups masking.
        This is a monotonically increasing number which is incremented for every folder in /sys/class/kfd/kfd/topology/nodes/ whose properties file was non-empty.
    type-relative == logical_node_type_id,
        e.g. CPU-0, GPU-0, GPU-1- relative index of the agent accounting for cgroups masking where indexing starts at zero for each agent type.
        It is a monotonically increasing number for each agent type and is incremented for every type folder in /sys/class/kfd/kfd/topology/nodes/ whose properties file is non-empty.
        If agent-index is not provided then the default value for it is relative.""",
    )
    # below is available for CI because LD_PRELOADing a library linked to a sanitizer library
    # causes issues in apps where HIP is part of shared library.
    add_parser_bool_argument(
        advanced_options,
        "--suppress-marker-preload",
        help=argparse.SUPPRESS,
    )

    # just echo the command line
    add_parser_bool_argument(
        advanced_options,
        "--echo",
        help=argparse.SUPPRESS,
    )

    add_parser_bool_argument(
        advanced_options,
        "--disable-signal-handlers",
        help="""Enables the signal handlers in the rocprofv3 tool.
        When --disable-signal-handlers is set to true,
        and application has its signal handler on SIGSEGV or similar installed,
        then its signal handler will be used, not the rocprofv3 signal handler.
        Note: glog still installs signal handlers which provide backtraces""",
    )

    add_parser_bool_argument(
        advanced_options,
        "--process-sync",
        help="""Enables the process synchronization in the rocprofv3 tool finalization stage.
        When --process-sync is set to true,
        and rocprofv3 tool will force process to wait for its peer processes finishing write the trace data,
        then they proceed.
        Note: some workloads will terminate the process group when one of the processes is finished""",
    )

    advanced_options.add_argument(
        "--minimum-output-data",
        help="""Output files are generated only if output data size > minimum output data".
        It can be used for controlling the generation of output files so that user don't receive empty files.
        The input is in KB units.""",
        default=None,
        type=int,
        metavar="KB",
    )

    advanced_options.add_argument(
        "-p",
        "--pid",
        "--attach",
        help="""Attach to a target process by pid and execute as a tool from within said process. Uses the tool library of the rocprofiler-sdk installation the target process is running when it can be located, otherwise the tool library of this installation (with a warning). Set ROCPROF_ATTACH_TOOL_LIBRARY to attach a different tool library. Options the target's rocprofiler-sdk does not support are skipped with warnings.""",
        type=int,
        default=None,
    )

    advanced_options.add_argument(
        "--attach-duration-msec",
        help="""When --pid is used, sets the amount of time in milliseconds the profiler will be attached before detaching. When unset, the profiler will wait until Enter is pressed to detach.""",
        type=int,
        default=None,
    )

    add_parser_bool_argument(
        advanced_options,
        "--attach-children",
        help="""When --pid is used, attach to the target process and all of its descendant processes. Enabled by default; use --attach-children=false to attach only to the specified PID.""",
        default=True,
    )

    # NOTE: --doctor is intercepted in main() before parse_arguments() runs, so
    # this entry exists only to document the flag in --help. Any remaining
    # arguments are forwarded verbatim to the doctor, which is why the
    # interception cannot be deferred to argparse: flags such as --format have
    # incompatible meanings in the two.
    advanced_options.add_argument(
        DOCTOR_FLAG,
        action="store_true",
        help="""Check whether this machine and ROCm installation are ready for profiling, report what would stop rocprofv3 from working and how to fix it, then exit. Options after --doctor configure the check (for example: rocprofv3 --doctor --format json); see rocprofv3 --doctor --help.""",
        default=False,
    )

    add_parser_bool_argument(
        advanced_options,
        "--attach-sync-output",
        help="[Attach mode only] Generate output files synchronously during detachment (default: async). Use this option when scripts need to access output files immediately after rocprofv3 exits",
    )

    att_options = parser.add_argument_group("Advanced Thread Trace (ATT) options")

    add_parser_bool_argument(
        att_options,
        "--advanced-thread-trace",
        "--att",
        help="Enables thread trace",
    )

    add_parser_bool_argument(
        att_options,
        "--att-no-intercept",
        help="Enables ATT quick-scan mode without kernel-dispatch interception.",
    )

    att_options.add_argument(
        "--att-library-path",
        help="Search path to decoder library.",
        default=None,
        nargs="+",
    )

    att_options.add_argument(
        "--att-target-cu",
        help="Target compute unit ID (or WGP). Default 1",
        default=None,
    )

    att_options.add_argument(
        "--att-simd-select",
        help="Bitmask of SIMDs to enable (gfx9) or SIMD ID (gfx10+). Default 0xF",
        default=None,
        type=str,
    )

    att_options.add_argument(
        "--att-consecutive-kernels",
        help="Consecutive kernels to profile with ATT. Default 0",
        default=None,
        type=str,
    )

    att_options.add_argument(
        "--att-buffer-size",
        help="Thread trace buffer size. Default 384MB",
        default=None,
        type=str,
    )

    att_options.add_argument(
        "--att-resource-mode",
        help="When to allocate thread trace resources: profiler-selected, HSA initialization, or the first code object per GPU. Default: code-object.",
        default=None,
        choices=ATT_RESOURCE_MODES,
    )

    att_options.add_argument(
        "--att-shader-engine-mask",
        help="Bitmask of shader engines to enable. Default 0x1",
        default=None,
        type=str,
    )

    att_options.add_argument(
        "--att-gpu-index",
        help="Comma-separated list of GPU index(es) to enable thread trace. Default: All",
        default=None,
        type=str,
    )

    att_options.add_argument(
        "--att-perfcounters",
        help="(gfx9) List of performance counters, and optionally their SIMD mask.",
        default=None,
        type=str.upper,
    )

    att_options.add_argument(
        "--att-perfcounter-ctrl",
        help="(gfx9) Integer in [1,32] range specifying collection period. 0 = disabled.",
        default=None,
        type=int,
    )

    add_parser_bool_argument(
        att_options,
        "--att-perfcounter-target-only",
        default=False,
        help="(gfx9) Enable performance counters only for the target CU. This heavily reduces bandwidth use.",
    )

    att_options.add_argument(
        "--att-activity",
        help="(gfx9) Collect HW activity counters. Integer in [1,16] range specifying collection period. Recommended: 8",
        default=None,
        type=int,
    )

    add_parser_bool_argument(
        att_options,
        "--att-serialize-all",
        default=False,
        help="Serialize all kernels, not just the traced ones.",
    )

    add_parser_bool_argument(
        att_options,
        "--att-no-detail",
        help="Collect occupancy data without instruction-level detail.",
    )

    return parser


def parse_arguments(args=None):
    if args is None:
        args = sys.argv[1:]

    rocp_args = args[:]
    app_args = []

    for idx, itr in enumerate(args):
        if itr == "--":
            rocp_args = args[0:idx]
            app_args = args[(idx + 1) :]
            break

    return (build_argument_parser().parse_args(rocp_args), app_args)


def _bash_completion_description(value):
    if value in (None, argparse.SUPPRESS):
        return ""
    return " ".join(str(value).replace("%%", "%").replace("\t", " ").split())


def _bash_completion_record(value, description="", display=None):
    display = value if display is None else display
    description = _bash_completion_description(description)
    if display != value or description:
        return f"{value}\t{display}\t{description}"
    return value


def _bash_completion_value_help(action):
    if isinstance(action, booleanArgAction):
        return _BASH_COMPLETION_BOOLEAN_HELP

    metadata = _BASH_COMPLETION_VALUE_HELP.get(action.dest, ())
    if action.dest == "ompt_trace":
        descriptions = dict(metadata)
        values = (*OMPT_TRACE_CATEGORIES, "true", "false")
        return tuple((value, descriptions.get(value, "")) for value in values)

    if action.choices is None:
        return metadata

    choices = tuple(str(choice) for choice in action.choices)
    choice_set = set(choices)
    ordered = [
        (value, description) for value, description in metadata if value in choice_set
    ]
    documented = {value for value, _ in ordered}
    ordered.extend((value, "") for value in choices if value not in documented)
    return tuple(ordered)


def _bash_completion_output_substitutions(current, prefix=""):
    if current.count("%") % 2 == 1:
        substitution_start = current.rfind("%")
        value_prefix = current[:substitution_start]
        fragment = current[substitution_start:]
    else:
        if current and not current.endswith(("-", "_", ".", "/")):
            return []
        value_prefix = current
        fragment = ""

    records = []
    for long_form, short_form, description in _BASH_COMPLETION_OUTPUT_SUBSTITUTIONS:
        matching = [
            value
            for value in (long_form, short_form)
            if value and value.startswith(fragment)
        ]
        if not matching:
            continue

        if short_form and short_form == fragment:
            value = short_form
        elif long_form in matching:
            value = long_form
        else:
            value = matching[0]

        value_base = f"{prefix}{value_prefix}"
        if short_form:
            display = f"{value_base}{short_form}, {value_base}{long_form}"
        else:
            display = f"{value_base}{long_form}"

        records.append(
            _bash_completion_record(f"{value_base}{value}", description, display)
        )
    return records


def _bash_completion_for_action(action, current, prefix=""):
    records = []
    if action.dest == "output_file" or (
        action.dest == "output_directory" and (not current or current.count("%") % 2 == 1)
    ):
        records.extend(_bash_completion_output_substitutions(current, prefix))

    current_lower = current.lower()
    for value, description in _bash_completion_value_help(action):
        if value.lower().startswith(current_lower):
            records.append(_bash_completion_record(f"{prefix}{value}", description))

    path_type = _BASH_COMPLETION_PATH_TYPES.get(action.dest)
    if path_type == "file":
        records.append(_BASH_COMPLETION_FILE_DIRECTIVE)
    elif path_type == "directory":
        records.append(_BASH_COMPLETION_DIRECTORY_DIRECTIVE)

    return records


def _bash_completion_options(parser, current):
    records = []
    if "--".startswith(current):
        records.append(
            _bash_completion_record(
                "--",
                "Separate rocprofv3 options from the application command",
                "--",
            )
        )

    for action in parser._actions:
        if action.help == argparse.SUPPRESS:
            continue

        matching_options = [
            option for option in action.option_strings if option.startswith(current)
        ]
        if not matching_options:
            continue

        long_options = [
            option for option in action.option_strings if option.startswith("--")
        ]
        short_options = [
            option
            for option in action.option_strings
            if option.startswith("-") and not option.startswith("--")
        ]

        if current == "-" and long_options:
            value = long_options[0]
        else:
            value = matching_options[0]

        if value.startswith("--"):
            displayed_longs = [value, *(itr for itr in long_options if itr != value)]
            displayed_shorts = short_options
        else:
            displayed_longs = long_options
            displayed_shorts = [value, *(itr for itr in short_options if itr != value)]

        if displayed_longs:
            display = ", ".join(displayed_longs)
            if current.startswith("--") and displayed_shorts:
                display += f" ({', '.join(displayed_shorts)})"
            elif displayed_shorts:
                display = f"{', '.join(displayed_shorts)}, {display}"
        else:
            display = ", ".join(displayed_shorts)

        description = _bash_completion_description(action.help)
        records.append(_bash_completion_record(value, description, display))
    return records


def _bash_completion_records(parser, words, cword):
    while len(words) <= cword:
        words.append("")

    current = words[cword]
    previous = words[cword - 1] if cword > 0 else ""
    option_actions = {
        option: action for action in parser._actions for option in action.option_strings
    }

    for index, word in enumerate(words[1:cword], start=1):
        if word == "--":
            return [f"{_BASH_COMPLETION_DELEGATE_DIRECTIVE}\t{index + 1}"]

    if current.startswith("-") and "=" in current:
        option, value = current.split("=", 1)
        action = option_actions.get(option)
        if action is not None:
            return _bash_completion_for_action(action, value, f"{option}=")

    if current.startswith("-"):
        return _bash_completion_options(parser, current)

    if previous.startswith("-"):
        option = previous.split("=", 1)[0]
        action = option_actions.get(option)
        if action is not None and action.nargs != 0:
            if "=" not in previous or action.nargs in ("*", "+"):
                return _bash_completion_for_action(action, current)

    for word in reversed(words[1:cword]):
        if word == "--":
            break
        if word.startswith("-"):
            option = word.split("=", 1)[0]
            action = option_actions.get(option)
            if action is not None and action.nargs in ("*", "+"):
                return _bash_completion_for_action(action, current)
            break

    return _bash_completion_options(parser, current)


def emit_bash_completion(args):
    if not args:
        return 2

    try:
        cword = int(args[0])
    except ValueError:
        return 2

    words = list(args[1:])
    if cword < 0 or not words:
        return 2

    records = _bash_completion_records(build_argument_parser(), words, cword)
    if records:
        sys.stdout.write("\n".join(records))
        sys.stdout.write("\n")
    return 0


def parse_yaml(yaml_file):
    try:
        import yaml
    except ImportError as e:
        fatal_error(
            f"{e}\n\nYAML package is not installed. Run '{sys.executable} -m pip install pyyaml' or use JSON or text format"
        )
    try:
        lst = []
        with open(yaml_file, "r") as file:
            data = yaml.safe_load(file)
        for itr in data["jobs"]:
            # TODO: support naming jobs
            # if isinstance(itr, str):
            #     itr = data["jobs"][itr]
            itr["sub_directory"] = "pass_"
            lst.append(itr)

        return [dotdict(itr) for itr in lst]

    except yaml.YAMLError as exc:
        fatal_error(f"{exc}")

    return None


def parse_json(json_file):
    import json

    try:
        lst = []
        with open(json_file, "r") as file:
            data = json.load(file)
        for itr in data["jobs"]:
            itr["sub_directory"] = "pass_"
            lst.append(itr)

        return [dotdict(itr) for itr in lst]

    except Exception as e:
        fatal_error(f"{e}")

    return None


def parse_text(text_file):
    def process_line(line):
        # Strip leading/trailing whitespace
        line = line.strip()
        # Remove comments first (before checking for pmc:)
        pos = line.find("#")
        if pos >= 0:
            line = line[0:pos]
        # Trim again after comment removal
        line = line.strip()

        # Now check if line contains pmc: (after comment removal)
        if "pmc:" not in line:
            return ""

        def _dedup(_line, _sep):
            for itr in _sep:
                _line = " ".join(_line.split(itr))
            return _line.strip()

        # remove tabs and duplicate spaces
        return _dedup(line.replace("pmc:", ""), ["\n", "\t", " "]).split(" ")

    try:
        with open(text_file, "r") as file:
            return [
                litr
                for litr in [process_line(itr) for itr in file.readlines()]
                if len(litr) > 0
            ]
    except Exception as e:
        fatal_error(f"{e}")

    return None


def parse_input(input_file):
    _, extension = os.path.splitext(input_file)
    if extension == ".txt" or extension == ".text":
        warning("""
            Text file format for counter collection is deprecated and will be removed in a future release.
            Please use JSON or YAML format instead.

            Example conversion:
            Text file (deprecated):
                pmc: counter1 counter2

            YAML file (recommended):
                jobs:
                  - pmc:
                      - counter1
                  - pmc:
                      - counter2

            JSON file (recommended):
                {"jobs":[{"pmc": ["SQ_WAVES"]},{ "pmc":["GRBM_COUNT"]}]}
            """)
        text_input = parse_text(input_file)
        text_input_lst = [{"pmc": itr, "sub_directory": "pmc_"} for itr in text_input]
        return [dotdict(itr) for itr in text_input_lst]
    elif extension in (".yaml", ".yml"):
        return parse_yaml(input_file)
    elif extension == ".json":
        return parse_json(input_file)
    else:
        fatal_error(
            f"Input file '{input_file}' does not have a recognized extension (.txt, .json, .yaml, .yml)\n"
        )

    return None


def has_set_attr(obj, key):
    if obj and hasattr(obj, key) and getattr(obj, key) is not None:
        return True
    else:
        return False


def services_conflicting_with_kernel_replay(args, environ=None):
    """Services that kernel replay cannot collect correctly in the same run.

    Kernel replay re-runs each dispatch once per counter group. Counter collection is the only
    pass-aware service: the tool hands the SDK a pass count derived from the counter groups and
    picks a different group on each pass. Every other service is simply left enabled for the whole
    replay loop, so it instruments all of the passes and reports them under the one dispatch id the
    replay reuses -- N thread traces, or N sets of PC samples, where the run asked for one.

    Returns the display names of the conflicting services, in the order they are reported.
    """
    environ = os.environ if environ is None else environ
    conflicts = []

    if getattr(args, "advanced_thread_trace", None):
        conflicts.append("--att")

    if (
        getattr(args, "pc_sampling_beta_enabled", None)
        or environ.get("ROCPROFILER_PC_SAMPLING_BETA_ENABLED", None) is not None
    ):
        conflicts.append("PC sampling")

    # SPM is rejected alongside counter collection further down, but that check only looks at
    # --pmc. Counter groups can also arrive from an input file, which is the form kernel replay
    # takes, so name SPM here too rather than letting it through to fail inside the SDK.
    if getattr(args, "spm", None):
        conflicts.append("--spm")

    return conflicts


def validate_kernel_replay_configuration(args):
    """Reject an invalid effective run configuration before launching an application."""
    pmc = getattr(args, "pmc", None)
    pmc_groups = getattr(args, "pmc_groups", None)
    if pmc and pmc_groups:
        fatal_error("Cannot specify both --pmc and (input file) pmc_groups")

    kernel_replay_mode = getattr(args, "replay_mode", None) == "kernel"
    beta_acknowledged = getattr(args, "kernel_replay_beta_enabled", None)

    if kernel_replay_mode:
        if not beta_acknowledged:
            fatal_error(
                "--replay-mode kernel requires acknowledgement that kernel replay is a beta "
                "feature via --kernel-replay-beta-enabled"
            )
        if not pmc and not pmc_groups:
            fatal_error(
                "--replay-mode kernel requires counter collection "
                "(--pmc or pmc_groups)"
            )
        replay_conflicts = services_conflicting_with_kernel_replay(args)
        if replay_conflicts:
            fatal_error(
                "--replay-mode kernel cannot be combined with "
                + " or ".join(replay_conflicts)
                + ". Kernel replay only varies counter groups from one pass to the next; "
                "every other service stays on for all of the passes and would report each "
                "kernel once per pass. Collect them in a separate run."
            )
    elif beta_acknowledged:
        fatal_error(
            "--kernel-replay-beta-enabled acknowledges that kernel replay is a beta feature but "
            "does not select it. Add --replay-mode kernel to use kernel replay, or drop the "
            "acknowledgement to use application replay"
        )


def patch_args(data):
    """Used to handle certain fields which might be specified as a string instead of an array or vice-versa"""

    if hasattr(data, "perfetto_buffer_size") and data.perfetto_buffer_size is not None:
        try:
            data.perfetto_buffer_size = perfetto_buffer_size_kb(data.perfetto_buffer_size)
        except argparse.ArgumentTypeError as err:
            fatal_error(f"Invalid perfetto_buffer_size: {err}")

    if hasattr(data, "kernel_iteration_range") and isinstance(
        data.kernel_iteration_range, str
    ):
        data.kernel_iteration_range = [data.kernel_iteration_range]

    # Normalize pmc field: flatten nested lists from action="append" to match input file format
    if hasattr(data, "pmc") and isinstance(data.pmc, list):
        # If pmc is a list of lists (from --pmc flags with action="append"),
        # and we're in single-pass mode (len == 1), flatten it to match input file format
        if len(data.pmc) == 1 and isinstance(data.pmc[0], list):
            data.pmc = data.pmc[0]

    return data


def get_args(
    cmd_args, inp_args, filter=None, require_in_both=False, ignore_prev_inp=None
):
    """
    Merges key and values in dict cmd_args and inp_args and returns the merged dict. This is typically used to combine
    arguments from multiple sources (e.g. command line and an input file).

    If a key has conflicting values in cmd_args and inp_args, a RuntimeError is thrown.
    If a filter is provided (as a list of regex strings), only keys matching at least one filter regex will throw a
    RuntimeError for conflicting values. If the key with conflicting values does not match a filter, a warning is
    generated instead, and the value from cmd_args is used in the merged dict.
    If require_in_both is True, all keys must be present in both cmd_args and inp_args or a RuntimeError is thrown.
    This is typically used when arguments must match exactly.
    If a filter is provided and require_in_both is True, only keys matching at least one filter regex will throw a
    RuntimeError if they are not present in both cmd_args and inp_args. If the key does not match a filter, a warning
    is generated instead, and the unique key is used in the merged dict.
    """

    import re

    filter_regex = re.compile(filter) if filter is not None else None
    ignored_regex = re.compile(ignore_prev_inp) if ignore_prev_inp is not None else None

    def ensure_type(name, var, type_id):
        if not isinstance(var, type_id):
            raise TypeError(
                f"{name} is of type {type(var).__name__}, expected {type_id.__name__}"
            )

    if isinstance(cmd_args, argparse.Namespace):
        ensure_type("cmd_args", cmd_args, argparse.Namespace)
        ensure_type("inp_args", inp_args, dotdict)

        cmd_keys = list(cmd_args.__dict__.keys())
        inp_keys = list(inp_args.keys())

    else:
        ensure_type("cmd_args", cmd_args, dotdict)
        ensure_type("inp_args", inp_args, dotdict)

        cmd_keys = list(cmd_args.keys())
        inp_keys = list(inp_args.keys())

    data = {}

    def is_ignored(key):
        if ignored_regex:
            return ignored_regex.match(key)
        return False

    def get_attr(key):
        if has_set_attr(cmd_args, key):
            return getattr(cmd_args, key)
        elif is_ignored(key):
            return None
        elif has_set_attr(inp_args, key):
            return getattr(inp_args, key)
        return None

    def is_filtered(key):
        if filter_regex:
            return filter_regex.match(key)
        else:
            # if there are no filters, all keys match
            return True
        return False

    for itr in set(cmd_keys + inp_keys):
        # check for conflicting args between the two argument lists
        if (
            has_set_attr(cmd_args, itr)
            and has_set_attr(inp_args, itr)
            and getattr(cmd_args, itr) != getattr(inp_args, itr)
        ):
            if is_filtered(itr):
                raise RuntimeError(
                    f"Option '{itr}' has conflicting values: {getattr(cmd_args, itr)} vs {getattr(inp_args, itr)}"
                )
            else:
                warning(
                    f"Option '{itr}' has been modified. {itr}={getattr(cmd_args, itr)} (previously {itr}={getattr(inp_args, itr)})"
                )

        # if require_in_both was set, check for keys unique to each argument list
        if require_in_both and (
            has_set_attr(cmd_args, itr) != has_set_attr(inp_args, itr)
        ):
            if is_filtered(itr):
                raise RuntimeError(
                    f"Option '{itr}' was only present in one argument list : {getattr(cmd_args, itr, None)} vs {getattr(inp_args, itr, None)}"
                )
            else:
                warning(
                    f"Option '{itr}' was only present in one argument list, but will be used : {itr}={get_attr(itr)}"
                )

        # has preference towards command line args
        data[itr] = get_attr(itr)

    return patch_args(dotdict(data))


def int_auto(num_str):
    if isinstance(num_str, str):
        if "0x" in num_str:
            return int(num_str, 16)
        else:
            return int(num_str, 10)
    elif isinstance(num_str, int):
        return num_str
    else:
        raise ValueError(
            f"{type(num_str)} is not supported. {num_str} should be of type integer or string."
        )


def run(app_args, args, **kwargs):
    app_env = dict(os.environ)
    use_execv = kwargs.get("use_execv", True)
    app_pass = kwargs.get("pass_id", None)
    validate_kernel_replay_configuration(args)

    # Validate custom MPI environment variables
    # If one custom variable is specified, both must be provided
    custom_rank_env = (
        args.mpi_world_rank_variable
        if has_set_attr(args, "mpi_world_rank_variable")
        else None
    )
    custom_size_env = (
        args.mpi_world_size_variable
        if has_set_attr(args, "mpi_world_size_variable")
        else None
    )

    if (custom_rank_env is not None and custom_size_env is None) or (
        custom_rank_env is None and custom_size_env is not None
    ):
        fatal_error(
            "When using custom MPI environment variables, "
            "both --mpi-world-rank-variable and --mpi-world-size-variable must be specified"
        )

    # Set ROCPROF_MPI_RANK_VAR and ROCPROF_MPI_SIZE_VAR to tell C++ which env variables to read
    # This allows subprocesses to correctly read their own rank/size from MPI environment
    # instead of inheriting stale values from parent process
    # Use get_mpi_rank_and_size to ensure rank and size come from the same source
    # This normalizes all MPI implementations (OpenMPI, MVAPICH2, SLURM, custom, etc.)
    mpi_rank, mpi_size, rank_var, size_var = get_mpi_rank_and_size(
        custom_rank_env, custom_size_env
    )
    if rank_var is not None:
        app_env["ROCPROF_MPI_RANK_VAR"] = rank_var
    if size_var is not None:
        app_env["ROCPROF_MPI_SIZE_VAR"] = size_var

    # Check if this MPI rank should provide profile/trace output
    # If not, run the application without profiling instrumentation
    if has_set_attr(args, "profile_mpi_ranks"):
        if not should_rank_provide_output(
            args.profile_mpi_ranks, custom_rank_env, custom_size_env
        ):
            # We already have mpi_rank from above, just use it for logging
            if mpi_rank is not None and args.log_level in ("info", "trace"):
                sys.stderr.write(
                    f"[rocprofv3] MPI rank {mpi_rank} not in selected ranks "
                    f"({args.profile_mpi_ranks}), running application without profiling\n"
                )
                sys.stderr.flush()
            # Execute application without profiling
            if use_execv:
                os.execvpe(app_args[0], app_args, env=app_env)
            else:
                try:
                    exit_code = subprocess.check_call(app_args, env=app_env)
                    return exit_code
                except Exception as e:
                    fatal_error(f"{e}\n")

    def setattrifnone(obj, attr, value):
        if getattr(obj, f"{attr}") is None:
            setattr(obj, f"{attr}", value)

    def update_env(env_var, env_val, **kwargs):
        """Local function for updating application environment which supports
        various options for dealing with existing environment variables
        """
        _overwrite = kwargs.get("overwrite", True)
        _prepend = kwargs.get("prepend", False)
        _append = kwargs.get("append", False)
        _join_char = kwargs.get("join_char", ":")

        # only overwrite if env_val evaluates as true
        _overwrite_if_true = kwargs.get("overwrite_if_true", False)
        # only overwrite if env_val evaluates as false
        _overwrite_if_false = kwargs.get("overwrite_if_false", False)

        _formatter = kwargs.get(
            "formatter",
            lambda x: f"{x}" if not isinstance(x, bool) else "1" if x else "0",
        )

        for itr in kwargs.keys():
            if itr not in (
                "overwrite",
                "prepend",
                "append",
                "join_char",
                "overwrite_if_true",
                "overwrite_if_false",
                "formatter",
            ):
                fatal_error(
                    f"Internal error in update_env('{env_var}', {env_val}, {itr}={kwargs[itr]}). Invalid key: {itr}"
                )

        if env_val is None:
            return app_env.get(env_var, None)

        _val = _formatter(env_val)
        _curr_val = app_env.get(env_var, None)

        def _write_env_value():
            if _overwrite_if_true:
                if bool(env_val) is True:
                    app_env[env_var] = _val
            elif _overwrite_if_false:
                if bool(env_val) is False:
                    app_env[env_var] = _val
            else:
                app_env[env_var] = _val

        if _curr_val is not None:
            if not _overwrite:
                pass
            elif _prepend:
                app_env[env_var] = (
                    "{}{}{}".format(_val, _join_char, _curr_val) if _val else _curr_val
                ).strip(":")
            elif _append:
                app_env[env_var] = (
                    "{}{}{}".format(_curr_val, _join_char, _val) if _val else _curr_val
                ).strip(":")
            elif _overwrite:
                _write_env_value()
        else:
            _write_env_value()

        return app_env.get(env_var, None)

    update_env("ROCPROFILER_LIBRARY_CTOR", True)

    ROCPROFV3_DIR = os.path.dirname(os.path.realpath(__file__))
    ROCM_DIR = os.path.dirname(ROCPROFV3_DIR)
    if args.rocm_root is not None:
        ROCM_DIR = os.path.abspath(args.rocm_root)
    ROCPROF_TOOL_LIBRARY = f"{ROCM_DIR}/lib/rocprofiler-sdk/librocprofiler-sdk-tool.so"
    ROCPROF_SDK_LIBRARY = f"{ROCM_DIR}/lib/librocprofiler-sdk.so"
    ROCPROF_ROCTX_LIBRARY = f"{ROCM_DIR}/lib/librocprofiler-sdk-roctx.so"
    ROCPROF_KOKKOSP_LIBRARY = (
        f"{ROCM_DIR}/lib/rocprofiler-sdk/librocprofiler-sdk-tool-kokkosp.so"
    )
    ROCPROF_LIST_AVAIL_TOOL_LIBRARY = (
        f"{ROCM_DIR}/lib/rocprofiler-sdk/librocprofv3-list-avail.so"
    )
    ROCPROF_ATTACH_TOOL_LIBRARY = (
        f"{ROCM_DIR}/lib/rocprofiler-sdk/librocprofiler-sdk-tool.so"
    )

    ROCPROF_TOOL_LIBRARY = resolve_library_path(ROCPROF_TOOL_LIBRARY, args)
    ROCPROF_SDK_LIBRARY = resolve_library_path(ROCPROF_SDK_LIBRARY, args)
    ROCPROF_ROCTX_LIBRARY = resolve_library_path(ROCPROF_ROCTX_LIBRARY, args)
    ROCPROF_KOKKOSP_LIBRARY = resolve_library_path(ROCPROF_KOKKOSP_LIBRARY, args)
    ROCPROF_LIST_AVAIL_TOOL_LIBRARY = resolve_library_path(
        ROCPROF_LIST_AVAIL_TOOL_LIBRARY, args
    )
    ROCPROF_ATTACH_TOOL_LIBRARY = resolve_library_path(ROCPROF_ATTACH_TOOL_LIBRARY, args)

    prepend_preload = [itr for itr in args.preload if itr]
    append_preload = [
        ROCPROF_TOOL_LIBRARY,
        ROCPROF_SDK_LIBRARY,
    ]

    if not args.pid:
        update_env("LD_PRELOAD", ":".join(prepend_preload), prepend=True)
        update_env("LD_PRELOAD", ":".join(append_preload), append=True)

    # in attach mode, rocprof-attach selects the tool library for the target process
    if not args.pid:
        update_env(
            "ROCP_TOOL_LIBRARIES",
            f"{ROCPROF_TOOL_LIBRARY}",
            append=True,
        )
    update_env(
        "LD_LIBRARY_PATH",
        f"{ROCM_DIR}/lib",
        append=True,
    )

    # -o/-d stay None so a typed option stays distinguishable from an inherited
    # ROCPROF_OUTPUT_*, which the listing subprocess always inherits from below;
    # this restores the effective values the argparse defaults used to supply
    _output_file = (
        args.output_file
        if args.output_file is not None
        else os.environ.get("ROCPROF_OUTPUT_FILE_NAME")
    )
    _output_path = (
        args.output_directory
        if args.output_directory is not None
        else os.environ.get("ROCPROF_OUTPUT_PATH", os.getcwd())
    )

    update_env("ROCPROF_OUTPUT_FILE_NAME", _output_file)
    update_env("ROCPROF_OUTPUT_PATH", _output_path)
    update_env("ROCPROF_OUTPUT_CONFIG_FILE", args.output_config, overwrite_if_true=True)
    update_env("ROCPROF_ATTACH_OUTPUT_GENERATION_SYNC", args.attach_sync_output)
    if app_pass is not None and args.sub_directory is not None:
        app_env["ROCPROF_OUTPUT_PATH"] = os.path.join(
            f"{_output_path}", f"{args.sub_directory}{app_pass}"
        )

    if not args.output_format:
        args.output_format = ["rocpd"]

    effective_output_formats = list(args.output_format)
    effective_output_formats.extend(
        re.split(r"[\s,;:]+", app_env.get("ROCPROF_OUTPUT_FORMAT", ""))
    )
    warn_unsupported_stats_output_formats(args.stats, effective_output_formats)
    if args.hipfile_trace or args.rocshmem_trace:
        warn_deprecated_output_formats(effective_output_formats)

    if args.kokkos_trace:
        update_env("KOKKOS_TOOLS_LIBS", ROCPROF_KOKKOSP_LIBRARY, append=True)
        for itr in (
            "marker_trace",
            "kernel_rename",
        ):
            setattrifnone(args, itr, True)

    if args.sys_trace:
        for itr in (
            "hip_trace",
            "hsa_trace",
            "marker_trace",
            "kernel_trace",
            "kfd_trace",
            "memory_copy_trace",
            "memory_allocation_trace",
            "scratch_memory_trace",
            "rccl_trace",
            "ompt_trace",
            "rocdecode_trace",
            "rocjpeg_trace",
            "rocshmem_trace",
            "hipfile_trace",
            "hip_event_trace",
        ):
            setattrifnone(args, itr, True)

    if args.runtime_trace:
        for itr in (
            "hip_runtime_trace",
            "marker_trace",
            "kernel_trace",
            "kfd_trace",
            "memory_copy_trace",
            "memory_allocation_trace",
            "scratch_memory_trace",
            "rccl_trace",
            "ompt_trace",
            "rocdecode_trace",
            "rocjpeg_trace",
            "rocshmem_trace",
            "hipfile_trace",
            "hip_event_trace",
        ):
            setattrifnone(args, itr, True)

    update_env(
        "ROCPROF_OUTPUT_FORMAT", ",".join(args.output_format), append=True, join_char=","
    )

    if args.hip_trace:
        for itr in ("compiler", "runtime"):
            setattrifnone(args, f"hip_{itr}_trace", True)

    if args.hip_runtime_trace:
        # HIP graphs and HIP events are part of the HIP runtime
        setattrifnone(args, "hip_graph_trace", True)
        setattrifnone(args, "hip_event_trace", True)

    if args.hsa_trace:
        for itr in ("core", "amd", "image", "finalizer"):
            setattrifnone(args, f"hsa_{itr}_trace", True)

    if args.kfd_trace:
        for itr in ("page_migration", "page_mapping", "queue", "dropped_events"):
            setattrifnone(args, f"kfd_{itr}_trace", True)

    if args.att_no_intercept:
        args.advanced_thread_trace = True

    trace_count = 0
    trace_opts = ["--hip-trace", "--hsa-trace", "--kfd-trace"]
    for opt, env_val in dict(
        [
            ["hip_compiler_trace", "HIP_COMPILER_API_TRACE"],
            ["hip_runtime_trace", "HIP_RUNTIME_API_TRACE"],
            ["hsa_core_trace", "HSA_CORE_API_TRACE"],
            ["hsa_amd_trace", "HSA_AMD_EXT_API_TRACE"],
            ["hsa_image_trace", "HSA_IMAGE_EXT_API_TRACE"],
            ["hsa_finalizer_trace", "HSA_FINALIZER_EXT_API_TRACE"],
            ["marker_trace", "MARKER_API_TRACE"],
            ["rccl_trace", "RCCL_API_TRACE"],
            ["ompt_trace", "OMPT_TRACE"],
            ["rocdecode_trace", "ROCDECODE_API_TRACE"],
            ["rocjpeg_trace", "ROCJPEG_API_TRACE"],
            ["rocshmem_trace", "ROCSHMEM_API_TRACE"],
            ["hipfile_trace", "HIPFILE_API_TRACE"],
            ["kernel_trace", "KERNEL_TRACE"],
            ["hip_graph_trace", "HIP_GRAPH_TRACE"],
            ["memory_copy_trace", "MEMORY_COPY_TRACE"],
            ["memory_allocation_trace", "MEMORY_ALLOCATION_TRACE"],
            ["kfd_page_migration_trace", "KFD_PAGE_MIGRATION_TRACE"],
            ["kfd_page_mapping_trace", "KFD_PAGE_MAPPING_TRACE"],
            ["kfd_queue_trace", "KFD_QUEUE_TRACE"],
            ["kfd_dropped_events_trace", "KFD_DROPPED_EVENTS_TRACE"],
            ["scratch_memory_trace", "SCRATCH_MEMORY_TRACE"],
            ["hip_event_trace", "HIP_EVENT_TRACE"],
            ["group_by_queue", "GROUP_BY_QUEUE"],
        ]
    ).items():
        val = getattr(args, f"{opt}")
        update_env(f"ROCPROF_{env_val}", val, overwrite_if_true=True)
        trace_count += 1 if val else 0
        trace_opts += ["--{}".format(opt.replace("_", "-"))]

    for opt in ["advanced_thread_trace", "pmc", "pc_sampling_beta_enabled"]:
        if not hasattr(args, f"{opt}"):
            continue
        val = getattr(args, f"{opt}")
        trace_count += 1 if val else 0
        trace_opts += ["--{}".format(opt.replace("_", "-"))]

    if args.pmc_groups:
        trace_count += 1

    # if marker tracing was requested, LD_PRELOAD the rocprofiler-sdk-roctx library
    # to override the roctx symbols of an app linked to the old roctracer roctx
    if args.marker_trace and not args.suppress_marker_preload:
        update_env("LD_PRELOAD", ROCPROF_ROCTX_LIBRARY, append=True)

    # Propagate the optional OMPT category filter (set by omptTraceArgAction)
    if getattr(args, "ompt_trace_operations", ""):
        update_env(
            "ROCPROF_OMPT_TRACE_OPERATIONS",
            args.ompt_trace_operations,
            overwrite_if_true=True,
        )

    if trace_count == 0 and len(app_args) != 0:
        warning("No tracing options were enabled.")

        # if no tracing was enabled but the options below were enabled, raise an error
        for oitr in [
            "stats",
            "summary",
            "summary-per-domain",
            "summary-groups",
            "summary-output-file",
            "summary-units",
        ]:
            _attr = oitr.replace("-", "_")
            if not hasattr(args, _attr):
                fatal_error(
                    f"Internal error. parser does not support --{oitr} argument (i.e. args.{_attr})"
                )
            elif getattr(args, _attr):
                _len = max([len(f"{key}") for key in args.keys()])
                _args = "\n    ".join(
                    sorted([f"{key:<{_len}} = {val}" for key, val in args.items()])
                )
                fatal_error(
                    """
                    No tracing options were enabled for --{} option.

                    Configuration argument values:
                        {}

                    Tracing options:
                        {}
                    """,
                    oitr,
                    f"{_args}",
                    "\n    ".join(trace_opts),
                )

        rocprofiler_ci_env = os.environ.get("ROCPROFILER_CI", "0")
        if strtobool(rocprofiler_ci_env):
            fatal_error(
                f"rocprofv3 tracing options are required when ROCPROFILER_CI={rocprofiler_ci_env}"
            )

    _summary_groups = "##@@##".join(args.summary_groups) if args.summary_groups else None
    _summary_output_fname = args.summary_output_file
    if args.summary and _summary_output_fname is None:
        _summary_output_fname = "stderr"
    elif args.summary and _summary_output_fname.lower() in ("stdout", "stderr"):
        _summary_output_fname = _summary_output_fname.lower()

    update_env("ROCPROF_STATS", args.stats, overwrite_if_true=True)
    update_env(
        "ROCPROF_COMPLETE_ISA_DECODE",
        args.complete_isa_decode,
        overwrite=True,
    )
    update_env("ROCPROF_STATS_SUMMARY", args.summary, overwrite_if_true=True)
    update_env("ROCPROF_STATS_SUMMARY_UNITS", args.summary_units, overwrite=True)
    update_env("ROCPROF_STATS_SUMMARY_OUTPUT", _summary_output_fname, overwrite=True)
    update_env("ROCPROF_STATS_SUMMARY_GROUPS", _summary_groups, overwrite=True)
    update_env(
        "ROCPROF_STATS_SUMMARY_PER_DOMAIN",
        args.summary_per_domain,
        overwrite_if_true=True,
    )
    update_env(
        "ROCPROF_DEMANGLE_KERNELS",
        not args.mangled_kernels,
        overwrite_if_false=True,
    )
    update_env(
        "ROCPROF_TRUNCATE_KERNELS",
        args.truncate_kernels,
        overwrite_if_true=True,
    )
    update_env(
        "ROCPROF_SELECTED_REGIONS",
        args.selected_regions,
        overwrite_if_true=True,
    )
    update_env(
        "ROCPROF_SELECTED_REGIONS_REF_COUNT",
        args.selected_regions_ref_count,
        overwrite_if_true=True,
    )

    if args.list_avail:
        update_env(
            "ROCPROF_LIST_AVAIL_TOOL_LIBRARY",
            ROCPROF_LIST_AVAIL_TOOL_LIBRARY,
            overwrite_if_true=True,
        )

    if args.collection_period:
        factors = {
            "hour": 60 * 60 * 1e9,
            "min": 60 * 1e9,
            "sec": 1e9,
            "msec": 1e6,
            "usec": 1e3,
            "nsec": 1,
        }

        def to_nanosec(val):
            return int(float(val) * factors[args.collection_period_unit[0]])

        def convert_triplet(delay, duration, repeat):
            return ":".join(
                [
                    f"{itr}"
                    for itr in [to_nanosec(delay), to_nanosec(duration), int(repeat)]
                ]
            )

        periods = [convert_triplet(*itr.split(":")) for itr in args.collection_period]
        update_env(
            "ROCPROF_COLLECTION_PERIOD",
            ";".join(periods),
            overwrite_if_true=True,
        )

    if args.log_level and args.log_level not in ("env", "config"):
        for itr in ("ROCPROF", "ROCPROFILER", "ROCTX"):
            update_env(
                f"{itr}_LOG_LEVEL",
                args.log_level,
            )

    if args.benchmark_mode:
        if args.benchmark_mode == "execution-profile":
            if args.group_by_queue is None:
                update_env(
                    "ROCPROF_GROUP_BY_QUEUE",
                    False,
                    overwrite=True,
                )
            elif args.group_by_queue:
                fatal_error(
                    "rocprofv3 requires --group-by-queue=false for --benchmark-mode=execution-profile"
                )

        update_env(
            "ROCPROF_BENCHMARK_MODE",
            args.benchmark_mode,
        )

    for opt, env_val in dict(
        [
            ["kernel_rename", "KERNEL_RENAME"],
        ]
    ).items():
        val = getattr(args, f"{opt}")
        if val is not None:
            update_env(f"ROCPROF_{env_val}", val, overwrite_if_true=True)

    for opt, env_val in dict(
        [
            ["perfetto_buffer_size", "PERFETTO_BUFFER_SIZE_KB"],
            ["perfetto_shmem_size_hint", "PERFETTO_SHMEM_SIZE_HINT_KB"],
            ["perfetto_fill_policy", "PERFETTO_BUFFER_FILL_POLICY"],
            ["perfetto_backend", "PERFETTO_BACKEND"],
        ]
    ).items():
        val = getattr(args, f"{opt}")
        if val is not None:
            if isinstance(val, (list, tuple, set)):
                val = ", ".join(val)
            update_env(f"ROCPROF_{env_val}", val, overwrite=True)

    def log_config(_env):
        cfg_init_message = "\n- rocprofv3 configuration{}:\n".format(
            "" if app_pass is None else f" (pass {app_pass})"
        )
        if args.log_level in ("info", "trace", "config"):
            _len = max([len(f"{key}") for key in args.keys()])
            _args = sorted([f"{key:<{_len}} = {val}" for key, val in args.items()])
            sys.stderr.write(cfg_init_message)
            cfg_init_message = None
            for itr in _args:
                sys.stderr.write(f"    - {itr}\n")

        env_init_message = "\n- rocprofv3 environment{}:\n".format(
            "" if app_pass is None else f" (pass {app_pass})"
        )
        if args.log_level in ("info", "trace", "env"):
            existing_env = dict(os.environ)
            for key, itr in _env.items():
                if key not in existing_env.keys():
                    if env_init_message:
                        sys.stderr.write(env_init_message)
                        env_init_message = None
                    sys.stderr.write(f"    - {key}={itr}\n")

        if cfg_init_message is None or env_init_message is None:
            sys.stderr.write("\n")
        sys.stderr.flush()

    if args.list_avail:
        update_env("ROCPROFILER_PC_SAMPLING_BETA_ENABLED", "on")
        path = os.path.join(f"{ROCM_DIR}", "bin/rocprofv3-avail")

        # rocprofv3-avail owns the library and the output file; pass it options
        # and let it decide, so a direct invocation behaves the same way. Only a
        # requested output location, -o/-d or an input file, diverts the listing
        # from stdout. A placeholder in the name is expanded by rocprofv3-avail,
        # so the listing shares the run's stem only when the name has none
        avail_command = [sys.executable, path]
        if args.output_file is not None or args.output_directory is not None:
            avail_command += ["--output-directory", _output_path]
            if _output_file is not None:
                avail_command += ["--output-file", _output_file]
        avail_command += ["info", "--pmc", "--pc-sampling", "--spm-config"]

        if app_args:
            if args.echo:
                # the listing runs as its own process, so report it alongside the
                # application command echoed at the end of this function
                sys.stderr.flush()
                print(f"command: {avail_command}")
                sys.stdout.flush()
            else:
                try:
                    subprocess.check_call(avail_command, env=app_env)
                except subprocess.CalledProcessError as error:
                    fatal_error(
                        "rocprofv3-avail exit with error", exit_code=error.returncode
                    )
        else:
            # with no application to profile the listing is what rocprofv3 runs,
            # so --echo and the exit code flow through the common path below
            app_args = avail_command
            for itr in ("ROCPROF", "ROCPROFILER", "ROCTX"):
                update_env(
                    f"{itr}_LOG_LEVEL",
                    "error",
                )

    elif args.pid:
        update_env("ROCPROF_ATTACH_PID", args.pid)
        if args.attach_duration_msec is not None:
            update_env("ROCPROF_ATTACH_DURATION", f"{args.attach_duration_msec}")
        update_env("ROCPROF_ATTACH_CHILDREN", "1" if args.attach_children else "0")
        path = os.path.join(f"{ROCM_DIR}", "bin/rocprof-attach")
        # rocprof-attach prefers the tool library of the target's rocprofiler-sdk
        # installation and falls back to this one
        attach_args = [
            sys.executable,
            path,
            "--fallback-tool-library",
            ROCPROF_ATTACH_TOOL_LIBRARY,
        ]
        if app_args:
            exit_code = subprocess.check_call(attach_args, env=app_env)
        else:
            app_args = attach_args

    elif not app_args and not args.echo:
        log_config(app_env)
        fatal_error("No application provided")

    if args.kernel_include_regex:
        update_env(
            "ROCPROF_KERNEL_FILTER_INCLUDE_REGEX",
            args.kernel_include_regex,
        )

    if args.kernel_exclude_regex:
        update_env(
            "ROCPROF_KERNEL_FILTER_EXCLUDE_REGEX",
            args.kernel_exclude_regex,
        )

    if args.kernel_iteration_range:
        update_env("ROCPROF_KERNEL_FILTER_RANGE", ", ".join(args.kernel_iteration_range))

    if args.agent_index:
        update_env("ROCPROF_AGENT_INDEX", args.agent_index)

    if args.extra_counters is not None:
        with open(args.extra_counters, "r") as e_file:
            e_file_contents = e_file.read()
            if not e_file_contents.strip():
                warning("Extra counter file '{}' was empty.", args.extra_counters)
            update_env("ROCPROF_EXTRA_COUNTERS_CONTENTS", e_file_contents, overwrite=True)

    kernel_replay_mode = getattr(args, "replay_mode", None) == "kernel"

    if kernel_replay_mode:
        # Route counter collection through the in-process kernel-replay service. The SDK derives
        # the pass count from the number of counter groups via the tool's pass-count callback, so
        # there is nothing else to communicate.
        update_env("ROCPROF_KERNEL_REPLAY", True, overwrite_if_true=True)

    if args.pmc:
        update_env("ROCPROF_COUNTER_COLLECTION", True, overwrite=True)

        # Check if multi-pass mode (multiple --pmc flags)
        # argparse with action='append' + nargs='*' creates list of lists
        # Multi-pass: args.pmc = [['SQ_WAVES'], ['GRBM_COUNT']] (list of lists)
        # Single-pass: args.pmc = ['SQ_WAVES', 'FETCH_SIZE'] (list of strings)
        is_multipass = len(args.pmc) > 0 and isinstance(args.pmc[0], list)
        if is_multipass:
            # Multi-pass: set ROCPROF_COUNTER_GROUPS (newline-delimited)
            # args.pmc is a list of lists: [['SQ_WAVES'], ['GRBM_COUNT']]
            group_env = ""
            for group in args.pmc:
                # Each group is a list of counter names
                counter_str = " ".join(group)
                group_env += f"pmc: {counter_str}\n"
            group_env = group_env.rstrip()

            update_env("ROCPROF_COUNTER_GROUPS", group_env, overwrite=True)

            # Set interval if specified
            if hasattr(args, "pmc_group_interval") and args.pmc_group_interval:
                update_env(
                    "ROCPROF_COUNTER_GROUPS_INTERVAL",
                    f"{str(args.pmc_group_interval)}",
                    overwrite=True,
                )
        else:
            # Single-pass: set ROCPROF_COUNTERS (existing behavior)
            # args.pmc is a list of counter names: ['SQ_WAVES', 'FETCH_SIZE']
            counter_str = " ".join(args.pmc)
            update_env("ROCPROF_COUNTERS", f"pmc: {counter_str}", overwrite=True)

    if args.pmc_groups:
        group_env = ""
        update_env("ROCPROF_COUNTER_COLLECTION", True, overwrite=True)

        for row in map(" ".join, args.pmc_groups):
            # pmc: added to allow for the same parser to be shared between the two
            #      counter collection modes. Output will be new line delimited between
            #      groups.
            group_env += f"pmc: {row}\n"
        group_env = group_env.rstrip()

        update_env("ROCPROF_COUNTER_GROUPS", group_env, overwrite=True)

        if args.pmc_group_interval:
            update_env(
                "ROCPROF_COUNTER_GROUPS_INTERVAL",
                f"{str(args.pmc_group_interval)}",
                overwrite=True,
            )

    if args.pc_sampling_unit or args.pc_sampling_method or args.pc_sampling_interval:
        if (
            not args.pc_sampling_beta_enabled
            and os.environ.get("ROCPROFILER_PC_SAMPLING_BETA_ENABLED", None) is None
        ):
            fatal_error(
                "PC sampling unavailable. The feature is implicitly disabled. To enable it, use --pc-sampling-beta-enable option or set ROCPROFILER_PC_SAMPLING_BETA_ENABLED=ON in the environment"
            )

        update_env(
            "ROCPROFILER_PC_SAMPLING_BETA_ENABLED",
            args.pc_sampling_beta_enabled,
            overwrite_if_true=True,
        )

        if not (
            args.pc_sampling_unit
            and args.pc_sampling_method
            and args.pc_sampling_interval
        ):
            fatal_error("All three PC sampling configurations need to be set")

        if args.pc_sampling_interval <= 0:
            fatal_error("PC sampling interval must be a positive number.")

        update_env("ROCPROF_PC_SAMPLING_UNIT", args.pc_sampling_unit)
        update_env("ROCPROF_PC_SAMPLING_METHOD", args.pc_sampling_method)
        update_env("ROCPROF_PC_SAMPLING_INTERVAL", args.pc_sampling_interval)

    if args.spm or args.spm_sample_interval or args.spm_sample_interval_unit:
        if (
            not args.spm_beta_enabled
            and os.environ.get("ROCPROFILER_SPM_BETA_ENABLED", None) is None
        ):
            fatal_error(
                "SPM unavailable. The feature is implicitly disabled. To enable it, use --spm-beta-enabled option"
            )

        update_env("ROCPROFILER_SPM_BETA_ENABLED", True, overwrite=True)
        update_env("ROCPROF_SPM_COUNTER_COLLECTION", True, overwrite=True)

        if (
            args.pmc
            or args.pc_sampling_beta_enabled
            or os.environ.get("ROCPROFILER_PC_SAMPLING_BETA_ENABLED", None) is not None
        ):
            fatal_error(
                "SPM feature cannot be enabled along with pc sampling or pmc counter collection"
            )

        if args.spm is None:
            fatal_error("Please input list of counters to be sampled")

        update_env(
            "ROCPROF_SPM_COUNTERS",
            "spm: {}".format(" ".join(args.spm)),
            overwrite=True,
        )

        if args.spm_sample_interval:
            update_env(
                "ROCPROF_SPM_SAMPLE_INTERVAL",
                args.spm_sample_interval,
                overwrite=True,
            )
        if args.spm_sample_interval_unit:
            update_env(
                "ROCPROF_SPM_SAMPLE_INTERVAL_UNIT",
                args.spm_sample_interval_unit,
                overwrite=True,
            )

    if args.disable_signal_handlers is not None:
        update_env("ROCPROF_SIGNAL_HANDLERS", not args.disable_signal_handlers)

    if args.process_sync is not None:
        update_env("ROCPROF_PROCESS_SYNC", args.process_sync)

    if args.minimum_output_data:
        update_env("ROCPROF_MINIMUM_OUTPUT_BYTES", args.minimum_output_data * 1024)

    if args.advanced_thread_trace:
        update_env("ROCPROF_ADVANCED_THREAD_TRACE", True, overwrite=True)
        update_env("ROCPROF_ATT_NO_INTERCEPT", args.att_no_intercept, overwrite=True)

        if args.att_resource_mode is not None:
            if args.att_resource_mode not in ATT_RESOURCE_MODES:
                fatal_error(
                    f"Invalid att_resource_mode: {args.att_resource_mode}. "
                    f"Valid choices are: {', '.join(ATT_RESOURCE_MODES)}"
                )
            update_env(
                "ROCPROF_ATT_PARAM_RESOURCE_MODE",
                args.att_resource_mode,
                overwrite=True,
            )

        if args.att_target_cu is not None:
            update_env(
                "ROCPROF_ATT_PARAM_TARGET_CU",
                int_auto(args.att_target_cu),
                overwrite=True,
            )

        if args.att_shader_engine_mask:
            update_env(
                "ROCPROF_ATT_PARAM_SHADER_ENGINE_MASK",
                int_auto(args.att_shader_engine_mask),
                overwrite=True,
            )
        if args.att_buffer_size:
            update_env(
                "ROCPROF_ATT_PARAM_BUFFER_SIZE",
                int_auto(args.att_buffer_size),
                overwrite=True,
            )
        if args.att_simd_select:
            update_env(
                "ROCPROF_ATT_PARAM_SIMD_SELECT",
                int_auto(args.att_simd_select),
                overwrite=True,
            )
        if args.att_consecutive_kernels:
            update_env(
                "ROCPROF_ATT_CONSECUTIVE_KERNELS",
                int_auto(args.att_consecutive_kernels),
                overwrite=True,
            )
        if args.att_serialize_all:
            update_env(
                "ROCPROF_ATT_PARAM_SERIALIZE_ALL",
                args.att_serialize_all,
                overwrite=True,
            )
        if args.att_no_detail:
            update_env(
                "ROCPROF_ATT_PARAM_NO_DETAIL",
                args.att_no_detail,
                overwrite=True,
            )
        if args.att_gpu_index:
            update_env(
                "ROCPROF_ATT_PARAM_GPU_INDEX",
                args.att_gpu_index,
                overwrite=True,
            )
        if check_att_capability(args):
            update_env(
                "ROCPROF_ATT_LIBRARY_PATH",
                args.att_library_path,
                overwrite=True,
            )
        elif not args.att_no_intercept:
            fatal_error(
                f"rocprof-trace-decoder library path not found in {get_att_paths(args)}"
            )

        if args.att_perfcounters:
            if args.pmc:
                fatal_error("ATT perfcounters cannot be enabled with PMC")
            else:
                update_env(
                    "ROCPROF_ATT_PARAM_PERFCOUNTERS",
                    args.att_perfcounters,
                    overwrite=True,
                )
        if args.att_perfcounter_ctrl:
            if args.pmc:
                fatal_error("ATT perfcounters cannot be enabled with PMC")
            else:
                update_env(
                    "ROCPROF_ATT_PARAM_PERFCOUNTER_CTRL",
                    args.att_perfcounter_ctrl,
                    overwrite=True,
                )
        if args.att_perfcounter_target_only:
            update_env(
                "ROCPROF_ATT_PARAM_TARGET_ONLY",
                1 if args.att_perfcounter_target_only else 0,
                overwrite=True,
            )
        if args.att_activity:
            if args.pmc:
                fatal_error("ATT activity cannot be enabled with PMC")
            elif args.att_perfcounters or args.att_perfcounter_ctrl:
                fatal_error(
                    "ATT activity cannot be enabled with att-perfcounters or att-perfcounter-ctrl."
                )
            else:
                update_env(
                    "ROCPROF_ATT_PARAM_PERFCOUNTER_CTRL",
                    args.att_activity,
                    overwrite=True,
                )
                update_env(
                    "ROCPROF_ATT_PARAM_PERFCOUNTERS",
                    "SQ_BUSY_CU_CYCLES SQ_VALU_MFMA_BUSY_CYCLES SQ_ACTIVE_INST_VALU SQ_ACTIVE_INST_LDS SQ_ACTIVE_INST_VMEM SQ_ACTIVE_INST_FLAT SQ_ACTIVE_INST_SCA SQ_ACTIVE_INST_MISC",
                    overwrite=True,
                )

    if args.log_level in ("info", "trace", "env", "config"):
        log_config(app_env)

    if use_execv:
        if args.echo:
            sys.stderr.flush()
            print(f"command: {app_args}")
            sys.stdout.flush()
        else:
            # does not return
            os.execvpe(app_args[0], app_args, env=app_env)
    else:
        if args.echo:
            sys.stderr.flush()
            print(f"command: {app_args}")
            sys.stdout.flush()
            return 0
        try:
            exit_code = subprocess.check_call(app_args, env=app_env)
            if exit_code != 0:
                fatal_error("Application exited with non-zero exit code", exit_code)
        except Exception as e:
            fatal_error(f"{e}\n")
        return exit_code


def find_doctor_script():
    """Path of the script behind --doctor, or None.

    Installed and build trees keep it at <prefix>/<libexecdir>/rocprofiler-sdk/;
    a source checkout keeps it under source/libexec/.
    """
    prefix = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
    libexec_dirs = ["libexec"]
    if not DOCTOR_LIBEXEC_DIR.startswith("@"):
        libexec_dirs.insert(0, DOCTOR_LIBEXEC_DIR)
    candidates = [
        os.path.join(prefix, libexec_dir, "rocprofiler-sdk", "rocprofv3-doctor")
        for libexec_dir in libexec_dirs
    ]
    candidates.append(
        os.path.join(
            prefix,
            "libexec",
            "rocprofiler-sdk",
            "rocprofv3-doctor",
            "rocprofv3-doctor.py",
        )
    )
    for candidate in candidates:
        if os.path.isfile(candidate):
            return candidate
    return None


def dispatch_doctor(raw_args):
    """Replace this process with the doctor, passing the remaining arguments.

    Intercepted before parse_arguments() because rocprofv3 and the doctor both
    define --format and --output with different meanings; letting argparse see
    the doctor's flags would be an error rather than a passthrough.

    exec rather than a child process: no rocprofv3 process lingers while the
    doctor runs (it would otherwise appear to the doctor as a running
    profiler), and signals and the exit status pass straight through.
    Returns only when the doctor cannot be started.
    """
    args = [itr for itr in raw_args if itr != DOCTOR_FLAG]
    script = find_doctor_script()
    if script is None:
        sys.stderr.write(
            "rocprofv3: the {} component is not installed next to this rocprofv3 "
            "({}); reinstall rocprofiler-sdk\n".format(
                DOCTOR_FLAG, os.path.dirname(os.path.realpath(__file__))
            )
        )
        return 2

    sys.stdout.flush()
    sys.stderr.flush()
    try:
        os.execv(sys.executable, [sys.executable, script] + args)
    except OSError as exc:
        sys.stderr.write("rocprofv3: cannot run {} ({})\n".format(script, exc))
    return 2


def main(argv=None):
    raw_args = list(sys.argv[1:] if argv is None else argv)
    # only rocprofv3's own options count: everything after "--" belongs to the
    # application and must reach it verbatim, "--doctor" included
    profiler_args = raw_args[: raw_args.index("--")] if "--" in raw_args else raw_args
    if DOCTOR_FLAG in profiler_args:
        return dispatch_doctor(profiler_args)

    cmd_args, app_args = parse_arguments(argv)

    if cmd_args.version:
        for key, itr in CONST_VERSION_INFO.items():
            print(f"    {key:>16}: {itr}")
        return 0

    # If no arguments provided, show help and exit
    if (argv is None and len(sys.argv) == 1) or (argv is not None and len(argv) == 0):
        parse_arguments(["--help"])
        return 0

    inp_args = (
        parse_input(cmd_args.input) if getattr(cmd_args, "input") else [dotdict({})]
    )

    # Detect CLI multi-pass mode (multiple --pmc flags)
    cli_multipass = (
        hasattr(cmd_args, "pmc") and cmd_args.pmc is not None and len(cmd_args.pmc) > 1
    )

    # Validate CLI multi-pass usage
    if cli_multipass:
        # Check for empty groups
        for idx, group in enumerate(cmd_args.pmc):
            if not group or (isinstance(group, list) and len(group) == 0):
                fatal_error(
                    f"Empty counter group in --pmc flag {idx + 1}. "
                    "Each --pmc must specify at least one counter."
                )

    def validate_selected_regions_conflicts(_args):
        if getattr(_args, "selected_regions", False) and getattr(
            _args, "att_no_intercept", False
        ):
            warning(
                "--selected-regions does not control --att-no-intercept captures; "
                "ATT no-intercept will quick-scan after each selected GPU agent's "
                "first code-object upload"
            )
        elif getattr(_args, "selected_regions", False) and getattr(
            _args, "att_consecutive_kernels", None
        ):
            fatal_error(
                "--selected-regions and --att-consecutive-kernels are mutually exclusive"
            )
        if getattr(_args, "selected_regions", False) and getattr(
            _args, "collection_period", None
        ):
            fatal_error(
                "--selected-regions and --collection-period are mutually exclusive"
            )

    # Check if we should use multi-pass mode:
    # 1. Multiple --pmc flags on CLI (cli_multipass)
    # 2. Multiple pmc lines in input file (len(inp_args) > 1)
    # 3. CLI has --pmc AND input file has pmc (combine them as separate passes)
    cli_has_pmc = hasattr(cmd_args, "pmc") and cmd_args.pmc is not None
    input_has_pmc = len(inp_args) > 0 and has_set_attr(inp_args[0], "pmc")

    replay_enabled = getattr(cmd_args, "replay_mode", None) == "kernel"

    # Kernel replay replays each dispatch once per counter group within one application run, so
    # the groups given on the command line are passes of a single run rather than the per-group
    # child-process relaunch application replay uses. Normalize them to the list-of-lists shape
    # process_args turns into ROCPROF_COUNTER_GROUPS. Input-file jobs are left alone: a job is a
    # unit of configuration in its own right, so each one still runs as its own job with its own
    # output configuration, kernel filters and ranges, and replay applies to the groups that job
    # asks for.
    if replay_enabled and cli_has_pmc:
        cmd_args.pmc = [g if isinstance(g, list) else [g] for g in cmd_args.pmc]
        cli_multipass = False

    def multipass_source(cmd_args, inp_args):
        """Return why the arguments request application-replay counter multi-pass."""
        cli_pmc = getattr(cmd_args, "pmc", None)
        input_pmc_jobs = [itr for itr in inp_args if has_set_attr(itr, "pmc")]

        if (
            cli_pmc is not None
            and len(cli_pmc) > 1
            and getattr(cmd_args, "replay_mode", None) != "kernel"
        ):
            return "multiple --pmc flags"
        if len(input_pmc_jobs) > 1:
            return "multiple input-file jobs"
        if cli_pmc is not None and input_pmc_jobs:
            return "--pmc combined with input-file pmc"
        return None

    def multipass_incompatible_message(cmd_args, inp_args):
        """Return an error for options incompatible with counter multi-pass."""
        source = multipass_source(cmd_args, inp_args)
        if source is None:
            return None
        if has_set_attr(cmd_args, "pid") or any(
            has_set_attr(itr, "pid") for itr in inp_args
        ):
            return (
                f"Multi-pass counter collection ({source}) is not compatible "
                "with attach mode (--pid)"
            )
        if has_set_attr(cmd_args, "collection_period") or any(
            has_set_attr(itr, "collection_period") for itr in inp_args
        ):
            return (
                f"Multi-pass counter collection ({source}) is not compatible "
                "with --collection-period"
            )
        return None

    incompatible = multipass_incompatible_message(cmd_args, inp_args)
    if incompatible is not None:
        fatal_error(incompatible)

    use_multipass = cli_multipass or len(inp_args) > 1 or (cli_has_pmc and input_has_pmc)

    if not use_multipass:
        # Single-pass mode: only one source of PMC (either CLI or input file, but not both)
        # Normalize cmd_args.pmc before comparison with inp_args
        # Single --pmc flag creates [['SQ_WAVES']] due to action="append", but input file has ['SQ_WAVES']
        if cli_has_pmc and len(cmd_args.pmc) == 1 and isinstance(cmd_args.pmc[0], list):
            cmd_args.pmc = cmd_args.pmc[0]

        args = get_args(cmd_args, inp_args[0])
        validate_selected_regions_conflicts(args)
        validate_kernel_replay_configuration(args)

        if args.pid:
            # For reattachment support, args must be the same as previous rocprofv3 sessions
            # Store args in a temporary file for future sessions. If the temporary file already exists,
            # compare those args and error out if the tracing options are not the same.
            import pickle

            if args.collection_period:
                fatal_error("--collection-period is not compatible with attach mode")

            # SECURITY: this cache file lives at a predictable path in a world-writable
            # directory (/tmp) and is deserialized with pickle, which would execute
            # arbitrary code if another user on a shared system planted a malicious
            # payload. To prevent this, the file is created exclusively (O_EXCL) with
            # 0600 permissions and is only ever read back if it is owned by the current
            # user; O_NOFOLLOW prevents symlink redirection attacks. As a result, we only
            # ever unpickle a file that we created ourselves.
            fname = f"/tmp/rocprofv3_attach_{args.pid}.pkl"
            try:
                # if this is the first attachment, exclusively create the temp
                # configuration file for future attachments
                fd = os.open(
                    fname, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600
                )
            except FileExistsError:
                fd = None

            if fd is not None:
                with os.fdopen(fd, "wb") as ofs:
                    if args.log_level in ("config", "info", "trace"):
                        print(f"Saving attach configuration to {fname}...")
                    pickle.dump(args, ofs)
            else:
                # if this is not the first attachment
                # load the configuration from the previous attachment.
                # O_NOFOLLOW rejects symlinks; a stale file owned by another user (from a
                # crashed session that reused this PID) surfaces here as PermissionError
                # (0600) or via the ownership check below. Translate any such failure into a
                # clear, actionable message instead of an unhandled traceback.
                try:
                    rfd = os.open(fname, os.O_RDONLY | os.O_NOFOLLOW)
                except OSError as _e:
                    fatal_error(
                        f"Could not open attach configuration file {fname}: {_e}. "
                        "It may be stale or owned by another user; remove it and retry "
                        "(or wait for the target PID's previous session to clean it up)."
                    )
                with os.fdopen(rfd, "rb") as ifs:
                    # refuse to unpickle a configuration file that is not owned by the
                    # current user (e.g. planted by another user on a shared system)
                    if os.fstat(rfd).st_uid != os.getuid():
                        fatal_error(
                            f"Refusing to load attach configuration from {fname}: "
                            f"file is not owned by the current user (uid={os.getuid()}). "
                            "It may be stale or owned by another user; remove it and retry."
                        )
                    if args.log_level in ("config", "info", "trace"):
                        print(f"Loading attach configuration from {fname}...")
                    prev_args = pickle.load(ifs)

                # get_args will compare the arguments used to the previous attachments's arguments
                # arguments matching the filter will throw an error if they are different
                args = get_args(
                    args,
                    dotdict(prev_args),
                    # when updating this filter, please also update documentation on reattachment
                    # in using-rocprofv3-process-attachment.rst
                    filter=REATTACH_INVARIANT_FILTER,
                    require_in_both=True,
                    # Allow this value to be None if it is not set in current cmd line
                    ignore_prev_inp=r"attach_duration_msec",
                )

        pass_idx = None
        if has_set_attr(args, "pmc") and len(args.pmc) > 0:
            pass_idx = 1
        ec = run(app_args, args, pass_id=pass_idx)
    elif use_multipass:
        # Multi-pass mode: from CLI --pmc flags and/or input file
        ec = 0

        # Collect all pass configs from both CLI and input file
        all_pass_configs = []

        # Add CLI PMC groups as pass configs if present
        if cli_has_pmc:
            cli_pmc_groups = cmd_args.pmc
            cmd_args.pmc = None  # Clear to avoid conflicts when merging with input file
            # Normalize: action="append" creates [['GRBM_COUNT']] for single --pmc
            if len(cli_pmc_groups) == 1 and isinstance(cli_pmc_groups[0], list):
                all_pass_configs.append({"pmc": cli_pmc_groups[0], "from_cli": True})
            elif replay_enabled:
                # Replay covers every command-line group inside one run, so they are one config
                # here rather than one per group.
                all_pass_configs.append({"pmc": cli_pmc_groups, "from_cli": True})
            else:
                # Multiple --pmc flags: already a list of lists
                for pmc_group in cli_pmc_groups:
                    all_pass_configs.append({"pmc": pmc_group, "from_cli": True})

        # Add input file job configs (preserving all settings, not just PMC)
        for inp_arg in inp_args:
            if has_set_attr(inp_arg, "pmc"):
                all_pass_configs.append({"config": inp_arg, "from_cli": False})

        # Get base args from first input arg (for CLI-only passes)
        base_args = get_args(cmd_args, inp_args[0])

        # Construct and validate every effective run before starting any application.
        all_pass_args = []
        for idx, pass_config in enumerate(all_pass_configs):
            if pass_config["from_cli"]:
                # CLI pass: use base_args and override PMC
                pass_args = dotdict(dict(base_args))
                pass_args.pmc = pass_config["pmc"]
                pass_args.sub_directory = "pass_"
            else:
                # Input file pass: merge cmd_args with the full job config
                pass_args = get_args(cmd_args, pass_config["config"])

            validate_selected_regions_conflicts(pass_args)
            validate_kernel_replay_configuration(pass_args)
            all_pass_args.append((idx + 1, pass_args))

        # Run each pass with its specific config only after all configurations are valid.
        for pass_id, pass_args in all_pass_args:
            _ec = run(
                app_args,
                pass_args,
                pass_id=pass_id,
                use_execv=False,
            )
            if _ec is not None and _ec != 0:
                ec = _ec

    # return error code
    return ec if not None else 0


if __name__ == "__main__":
    if os.environ.get("_ROCPROFV3_BASH_COMPLETE") == "1":
        ec = emit_bash_completion(sys.argv[1:])
    else:
        ec = main(sys.argv[1:])
    sys.exit(ec)
