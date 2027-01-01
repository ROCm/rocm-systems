#!/usr/bin/env python3
# PYTHON_ARGCOMPLETE_OK
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

import functools
import logging
import sys
import os

try:
    import argcomplete
except ImportError as e:
    logging.debug(f"Unhandled import error: {e}")
    logging.debug("argcomplete module not found. Autocomplete will not work.")

from typing import TYPE_CHECKING

# only used for type checking
# pyright trips up and cannot find amdsmi scripts without it
if TYPE_CHECKING:
    from amdsmi import amdsmi_exception

# Set the environment variable for GPU metrics cache duration
gpu_metrics_cache_ms = os.environ.setdefault("AMDSMI_GPU_METRICS_CACHE_MS", "100")
logging.debug("AMDSMI_GPU_METRICS_CACHE_MS = %sms", gpu_metrics_cache_ms)

# Set the environment variable for ASIC cache duration
asic_info_cache_ms = os.environ.setdefault("AMDSMI_ASIC_INFO_CACHE_MS", "10000")  # 10 seconds
logging.debug("AMDSMI_ASIC_INFO_CACHE_MS = %sms", asic_info_cache_ms)

# Set the environment variable for process info cache duration
process_info_cache_ms = os.environ.setdefault("AMDSMI_PROCESS_INFO_CACHE_MS", "100")
logging.debug("AMDSMI_PROCESS_INFO_CACHE_MS = %sms", process_info_cache_ms)


def _imports_amdsmi(python):
    """Return True if *python* can import the amdsmi library package."""
    import subprocess

    try:
        return (
            subprocess.call(
                [python, "-c", "import amdsmi"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            == 0
        )
    except OSError:
        return False


def _system_python_candidates(search_path="/usr/bin:/usr/local/bin"):
    """System interpreters to try when this one cannot import the library.

    Distro packages install the amdsmi library for the system Python, but the
    amd-smi executable keeps its ``#!/usr/bin/env python3`` shebang, so
    interpreters that shadow ``python3`` on PATH (mise, asdf, pyenv,
    virtualenvs) end up unable to import it. Returns the system ``python3``
    first, then versioned interpreters, newest first. *search_path* exists so
    tests can point the lookup at stub interpreters.
    """
    import os
    import re
    import shutil

    candidates = []
    python3 = shutil.which("python3", path=search_path)
    if python3:
        candidates.append(python3)
    seen = {os.path.realpath(p) for p in candidates}
    pattern = re.compile(r"python3\.\d{1,2}$")
    versioned = []
    for directory in search_path.split(os.pathsep):
        if not os.path.isdir(directory):
            continue
        for name in os.listdir(directory):
            if not pattern.match(name):
                continue
            path = os.path.join(directory, name)
            # Symlink farms (python3.11 -> python3) resolve to an interpreter
            # already queued; dedupe on the resolved path.
            resolved = os.path.realpath(path)
            if resolved in seen:
                continue
            seen.add(resolved)
            versioned.append(path)
    versioned.sort(key=lambda p: int(p.rsplit(".", 1)[1]), reverse=True)
    candidates.extend(versioned)
    return candidates


# amdsmi_init below exits the process with its own ImportError handler, so a
# missing library has to be detected before that import: when this interpreter
# cannot import the amdsmi library (version managers and virtualenvs shadow
# python3 on PATH while the system package manager installed it for the system
# Python), re-exec under a system interpreter that can. AMDSMI_NO_REEXEC=1
# disables the search.
try:
    import amdsmi  # noqa: F401
except ImportError:
    if os.name == "posix" and os.environ.get("AMDSMI_NO_REEXEC") != "1":
        me = os.path.realpath(sys.executable)
        for interp in _system_python_candidates():
            if os.path.realpath(interp) == me:
                continue
            if _imports_amdsmi(interp):
                os.execve(
                    interp,
                    [interp, os.path.abspath(__file__)] + sys.argv[1:],
                    dict(os.environ, AMDSMI_NO_REEXEC="1"),
                )
        print(
            "amd-smi: no system Python interpreter found that can import the "
            "amdsmi library (AMDSMI_NO_REEXEC=1 disables this search)",
            file=sys.stderr,
        )


try:
    from amdsmi_init import *
    from amdsmi_helpers import AMDSMIHelpers
    from amdsmi_commands import AMDSMICommands
    from amdsmi_parser import AMDSMIParser
    from amdsmi_logger import AMDSMILogger
    import amdsmi_cli_exceptions
except ImportError:
    current_path = os.path.dirname(os.path.abspath(__file__))
    cli_files_path = f"{current_path}/../libexec/amdsmi_cli"
    sys.path.append(cli_files_path)
    try:
        from amdsmi_init import *
        from amdsmi_helpers import AMDSMIHelpers
        from amdsmi_commands import AMDSMICommands
        from amdsmi_parser import AMDSMIParser
        from amdsmi_logger import AMDSMILogger
        import amdsmi_cli_exceptions
    except ImportError as e:
        print(f"Unhandled import error: {e}")
        print(f"Unable to import amdsmi_cli files. Check {cli_files_path} if they are present.")
        from amdsmi_cli_exceptions import AmdSmiExitCode

        sys.exit(int(AmdSmiExitCode.IMPORT_ERROR))


def _print_error(e, destination):
    if destination in ["stdout", "json", "csv"]:
        print(e)
    else:
        f = open(destination, "w", encoding="utf-8")
        f.write(e)
        f.close()
        print("Error occurred. Result written to " + str(destination) + " file")


def configure_logging_and_execute(args, amd_smi_commands):
    """
    Configures logging based on the provided arguments and executes the subcommand.

    Args:
        args: Parsed command-line arguments.
        amd_smi_commands: Instance of AMDSMICommands.
    """
    # Remove previous log handlers
    for handler in logging.root.handlers[:]:
        logging.root.removeHandler(handler)

    # To enable debug logs in AMD SMI library:
    #   set RSMI_LOGGING = 1 for logging to files
    #   set RSMI_LOGGING = 2 for logging to stdout
    #   set RSMI_LOGGING = 3 for logging to stdout and files
    #   set RSMI_LOGGING = 0 to disable logging
    # Files will be located in /var/log/amd_smi_lib/AMD-SMI-lib.log*

    # log string with the following format:
    # loglevel | YYYY-MM-DD HH:MM:SS.ms | filename:line | message
    logging_dict = {
        "DEBUG": logging.DEBUG,
        "INFO": logging.INFO,
        "WARNING": logging.WARNING,
        "ERROR": logging.ERROR,
        "CRITICAL": logging.CRITICAL,
    }

    time = "%(asctime)s.%(msecs)03d"
    datefmt = "%Y-%m-%d %H:%M:%S"
    logging.basicConfig(
        format="%(levelname)s | " + time + " | %(filename)s:%(lineno)d | %(message)s",
        level=logging_dict[args.loglevel],
        datefmt=datefmt,
    )

    # Disable traceback for non-debug log levels
    if args.loglevel == "DEBUG":
        sys.tracebacklimit = 10
    else:
        sys.tracebacklimit = -1

    logging.debug(args)

    # Check if --rocm-smi flag is set (top-level flag, not a subcommand)
    if hasattr(args, "rocm_smi") and args.rocm_smi:
        amd_smi_commands.rocm_smi(args)
        return

    # stderr keeps JSON/CSV output parseable
    for note in amd_smi_commands.helpers.get_driver_notes(args):
        print(note, file=sys.stderr)

    # Execute subcommands
    args.func(args)


# Arguments that should preserve case for their (single) next value.
CASE_SENSITIVE_ARGS = [
    "--folder",
    "--file",
    "--gpu",
    "--cpu",
    "--core",
    "--profile",
    "--cper-file",
    "--ampp-activate",
]
CASE_SENSITIVE_PREFIXES = [
    "--folder=",
    "--file=",
    "--gpu=",
    "--cpu=",
    "--core=",
    "--profile=",
    "--cper-file=",
    "--ampp-activate=",
    # --ampp-configure and --power-stabilization-configure are nargs="+",
    # so argparse only accepts a single token in the "--flag=value" form
    # (anything after it becomes an unrecognized positional argument);
    # that lone token can be an `@<path>` replay whose filesystem path is
    # case-sensitive, so it must be preserved exactly like the
    # space-separated form below. See MULTI_VALUE_CASE_SENSITIVE_ARGS.
    "--ampp-configure=",
    "--power-stabilization-configure=",
]
# Arguments whose *entire* remaining value list (nargs="+") must keep case
# -- e.g. --ampp-configure PROFILE_NAME KEY=VALUE [KEY=VALUE ...], where
# PROFILE_NAME is matched exactly and an @<path> value is a case-sensitive
# filesystem path. Unlike CASE_SENSITIVE_ARGS above, this
# must preserve case for *all* following tokens, not just the next one,
# until the next flag (a token starting with "-") or end of argv.
MULTI_VALUE_CASE_SENSITIVE_ARGS = ["--ampp-configure", "--power-stabilization-configure"]


def normalize_argv(argv):
    """Lowercase CLI flags/positionals while preserving case for path/profile values.

    Pure list transformation -- no GPU, parser, or argparse dependency -- so it
    can be unit tested without hardware. See CASE_SENSITIVE_ARGS,
    CASE_SENSITIVE_PREFIXES and MULTI_VALUE_CASE_SENSITIVE_ARGS above for the
    three preservation rules it implements.
    """
    processed_argv = []
    preserve_case_for_next = False
    preserve_case_until_flag = False
    for arg in argv:
        if preserve_case_until_flag and not arg.startswith("-"):
            # Still within the case-sensitive value list of a preceding
            # multi-value flag (e.g. --ampp-configure).
            processed_argv.append(arg)
            continue
        preserve_case_until_flag = False

        if preserve_case_for_next:
            # Preserve case for the next argument value
            processed_argv.append(arg)
            preserve_case_for_next = False
        elif arg in MULTI_VALUE_CASE_SENSITIVE_ARGS:
            # Convert flag to lowercase but preserve case for every value
            # that follows, until the next flag.
            processed_argv.append(arg.lower())
            preserve_case_until_flag = True
        elif arg in CASE_SENSITIVE_ARGS:
            # Convert flag to lowercase but preserve next value
            processed_argv.append(arg.lower())
            preserve_case_for_next = True
        elif any(arg.startswith(prefix) for prefix in CASE_SENSITIVE_PREFIXES):
            # Handle --arg=value format, preserve case for the value part
            for prefix in CASE_SENSITIVE_PREFIXES:
                if arg.startswith(prefix):
                    flag = prefix.rstrip("=")
                    value = arg[len(prefix) :]
                    processed_argv.append(flag.lower() + "=" + value)
                    break
        elif arg.startswith("--") or not arg.startswith("-"):
            # Convert other long options and positional arguments to lowercase
            processed_argv.append(arg.lower())
        else:
            # Preserve case for short options
            processed_argv.append(arg)
    return processed_argv


if __name__ == "__main__":
    # Disable traceback before possible init errors in AMDSMICommands and AMDSMIParser
    copy_argv = str(sys.argv.copy()).upper()
    if "DEBUG" in copy_argv:
        sys.tracebacklimit = 10
    else:
        sys.tracebacklimit = -1

    amd_smi_helpers = AMDSMIHelpers()
    # Device init below can fail before argv is parsed, and it still has to
    # report in the format the user asked for. Neither flag has a short form.
    if "--json" in sys.argv:
        init_format = "json"
    elif "--csv" in sys.argv:
        init_format = "csv"
    else:
        init_format = "human_readable"
    amd_smi_commands = AMDSMICommands(format=init_format, helpers=amd_smi_helpers)
    amd_smi_parser = AMDSMIParser(
        amd_smi_commands.version,
        amd_smi_commands.list_devices,
        amd_smi_commands.static,
        amd_smi_commands.firmware,
        amd_smi_commands.bad_pages,
        amd_smi_commands.metric,
        amd_smi_commands.process,
        amd_smi_commands.profile,
        amd_smi_commands.event,
        amd_smi_commands.topology,
        amd_smi_commands.set_value,
        amd_smi_commands.reset,
        amd_smi_commands.monitor,
        amd_smi_commands.xgmi,
        amd_smi_commands.partition,
        amd_smi_commands.ras,
        amd_smi_commands.node,
        amd_smi_commands.fabric,
        amd_smi_commands.rocm_smi,
        amd_smi_commands.default,
        sys_argv=sys.argv,
        helpers=amd_smi_helpers,
    )
    try:
        argcomplete.autocomplete(amd_smi_parser)
    except NameError:
        logging.debug("argcomplete module not found. Autocomplete will not work.")

    # Store possible subcommands & aliases for later errors
    valid_commands = amd_smi_parser.possible_commands
    valid_commands += ["--help", "-h", "--rocm-smi"]

    # Convert arguments to lowercase, but preserve case for folder/path/profile
    # values (see normalize_argv() above, which owns the actual rules so they
    # can be unit tested independently of GPU hardware).
    sys.argv = normalize_argv(sys.argv)

    try:
        if len(sys.argv) == 1:
            args = amd_smi_parser.parse_args(args=["default"])
        elif sys.tracebacklimit == 10 and (sys.argv[1] == "--loglevel"):
            args = amd_smi_parser.parse_args(args=["default", "--loglevel"] + sys.argv[2:])
        elif sys.argv[1] in valid_commands:
            args = amd_smi_parser.parse_args(args=None)
        else:
            # Raised before args are parsed, so the format comes from sys.argv.
            raise amdsmi_cli_exceptions.AmdSmiInvalidSubcommandException(
                sys.argv[1], amd_smi_helpers.get_output_format()
            )

        # Handle command modifiers before subcommand execution
        # human readable is the default output format
        if hasattr(args, "json") and args.json:
            amd_smi_commands.logger.format = amd_smi_commands.logger.LoggerFormat.json.value
        if hasattr(args, "csv") and args.csv:
            amd_smi_commands.logger.format = amd_smi_commands.logger.LoggerFormat.csv.value
        if hasattr(args, "file") and args.file:
            amd_smi_commands.logger.destination = args.file
        configure_logging_and_execute(args, amd_smi_commands)

        sys.exit(amd_smi_helpers.error_collector.resolve_exit_code())
    except amdsmi_cli_exceptions.AmdSmiException as e:
        _print_error(str(e), amd_smi_commands.logger.destination)
        sys.exit(abs(e.value))
    except amdsmi_exception.AmdSmiLibraryException as e:
        # A library error that escaped the single-device path. Print it, record
        # it as a device failure, and finalize so the exit code matches the
        # multi-device path (the underlying AMDSMI_STATUS_* code).
        exc = amdsmi_cli_exceptions.AmdSmiLibraryErrorException(
            amd_smi_commands.logger.format, e.get_error_code()
        )
        _print_error(str(exc), amd_smi_commands.logger.destination)
        amd_smi_helpers.error_collector.record_library_error(e.get_error_code())
        sys.exit(amd_smi_helpers.error_collector.resolve_exit_code())
    except PermissionError as e:
        command = sys.argv[1] if len(sys.argv) > 1 else ""
        outputformat = amd_smi_commands.logger.format
        exc = amdsmi_cli_exceptions.AmdSmiPermissionDeniedException(command, outputformat)
        _print_error(str(exc), amd_smi_commands.logger.destination)
        sys.exit(abs(exc.value))
