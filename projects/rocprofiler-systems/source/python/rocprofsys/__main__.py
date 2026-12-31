# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT


__author__ = "AMD ROCm"
__copyright__ = "Copyright 2026, Advanced Micro Devices, Inc."
__license__ = "MIT"
__version__ = "@PROJECT_VERSION@"
__maintainer__ = "AMD ROCm"
__status__ = "Development"

""" @file __main__.py
Command line execution for profiler
"""

import argparse
import os
import sys
import traceback

PY3 = sys.version_info[0] >= 3
_ROCPROFSYS_PYTHON_SCRIPT_FILE = None

# Maps a parse_args() destination onto the profiler config attribute it sets.
# '--label' is handled separately since it fans out into three attributes.
_CONFIG_OPTION_MAP = {
    "verbosity": "verbosity",
    "full_filepath": "full_filepath",
    "function_include": "include_functions",
    "function_exclude": "exclude_functions",
    "function_restrict": "restrict_functions",
    "module_include": "include_modules",
    "module_exclude": "exclude_modules",
    "module_restrict": "restrict_modules",
    "trace_c": "trace_c",
    "annotate_trace": "annotate_trace",
}

# Python 3.x compatibility utils: execfile
try:
    execfile  # noqa: B018 probing for the Python 2 builtin
except NameError:
    # Python 3.x doesn't have 'execfile' builtin
    import builtins

    exec_ = builtins.exec

    def execfile(filename, globals=None, locals=None):
        with open(filename, "rb") as f:
            exec_(compile(f.read(), filename, "exec"), globals, locals)


# Conventional shell status for a process ended by SIGINT (128 + 2).
_EXIT_STATUS_INTERRUPTED = 130


def exit_status(exc):
    """Map a SystemExit raised by the profiled script to a process exit status.

    Follows the interpreter's own rules: no code means success, an int is used
    as is, and anything else is printed to stderr and means failure.
    """
    code = exc.code
    if code is None:
        return 0
    if isinstance(code, int):
        return code
    print(code, file=sys.stderr)
    return 1


def find_script(script_name):
    """Find the script.

    If the input is not a file, then $PATH will be searched.
    """
    if os.path.isfile(script_name):
        return script_name
    path = os.getenv("PATH", os.defpath).split(os.pathsep)
    for dir in path:
        if dir == "":
            continue
        fn = os.path.join(dir, script_name)
        if os.path.isfile(fn):
            return fn

    sys.stderr.write(f"Could not find script {script_name}\n")
    raise SystemExit(1)


def parse_args(args=None):
    """Parse the arguments.

    Options that mirror a profiler config setting default to None, meaning
    "not specified on the command line". Callers are responsible for merging
    those against the profiler config's own defaults.
    """

    if args is None:
        args = sys.argv[1:]

    def str2bool(v):
        if isinstance(v, bool):
            return v
        if v.lower() in ("yes", "true", "t", "y", "1"):
            return True
        elif v.lower() in ("no", "false", "f", "n", "0"):
            return False
        else:
            raise argparse.ArgumentTypeError("Boolean value expected.")

    parser = argparse.ArgumentParser(
        "rocprofsys",
        add_help=True,
        allow_abbrev=False,
        epilog=f"usage: {os.path.basename(sys.executable)} -m rocprofsys <ROCPROFSYS_ARGS> -- <SCRIPT> <SCRIPT_ARGS>",
    )
    parser.add_argument(
        "-v",
        "--verbosity",
        type=int,
        default=None,
        help="Logging verbosity",
    )
    parser.add_argument(
        "-b",
        "--builtin",
        action="store_true",
        help=(
            "Put 'profile' in the builtins. Use '@profile' to decorate a single function, "
            "or 'with profile:' to profile a single section of code."
        ),
    )
    parser.add_argument(
        "-c",
        "--config",
        default=None,
        type=str,
        metavar="FILE",
        help="ROCm Systems Profiler configuration file",
    )
    parser.add_argument(
        "-s",
        "--setup",
        default=None,
        metavar="FILE",
        help="Code to execute before the code to profile",
    )
    parser.add_argument(
        "-F",
        "--full-filepath",
        type=str2bool,
        nargs="?",
        metavar="BOOL",
        const=True,
        default=None,
        help="Encode the full function filename (instead of basename)",
    )
    parser.add_argument(
        "--label",
        type=str,
        choices=("args", "file", "line"),
        nargs="*",
        default=None,
        help="Encode the function arguments, filename, and/or line number into the profiling function label",
    )
    parser.add_argument(
        "-I",
        "--function-include",
        type=str,
        nargs="+",
        metavar="FUNC",
        default=None,
        help="Include any entries with these function names",
    )
    parser.add_argument(
        "-E",
        "--function-exclude",
        type=str,
        nargs="+",
        metavar="FUNC",
        default=None,
        help="Filter out any entries with these function names",
    )
    parser.add_argument(
        "-R",
        "--function-restrict",
        type=str,
        nargs="+",
        metavar="FUNC",
        default=None,
        help="Select only entries with these function names",
    )
    parser.add_argument(
        "-MI",
        "--module-include",
        type=str,
        nargs="+",
        metavar="FILE",
        default=None,
        help="Include any entries from these files",
    )
    parser.add_argument(
        "-ME",
        "--module-exclude",
        type=str,
        nargs="+",
        metavar="FILE",
        default=None,
        help="Filter out any entries from these files",
    )
    parser.add_argument(
        "-MR",
        "--module-restrict",
        type=str,
        nargs="+",
        metavar="FILE",
        default=None,
        help="Select only entries from these files",
    )
    parser.add_argument(
        "--trace-c",
        type=str2bool,
        nargs="?",
        metavar="BOOL",
        const=True,
        default=None,
        help="Enable profiling C functions",
    )
    parser.add_argument(
        "-a",
        "--annotate-trace",
        type=str2bool,
        nargs="?",
        metavar="BOOL",
        const=True,
        default=None,
        help="Enable perfetto debug annotations",
    )

    return parser.parse_args(args)


def get_value(env_var, default_value, dtype, arg=None):
    if arg is not None:
        return dtype(arg)
    else:
        val = os.environ.get(env_var)
        if val is None:
            os.environ[env_var] = f"{default_value}"
            return dtype(default_value)
        else:
            return dtype(val)


def run(prof, cmd):
    if len(cmd) == 0:
        return

    progname = cmd[0]
    sys.path.insert(0, os.path.dirname(progname))
    with open(progname, "rb") as fp:
        code = compile(fp.read(), progname, "exec")

    import __main__

    dict = __main__.__dict__
    print(f"code: {type(code).__name__} {code}")
    globs = {
        "__file__": progname,
        "__name__": "__main__",
        "__package__": None,
        "__cached__": None,
        **dict,
    }

    prof.runctx(code, globs, None)


def apply_config_option(config_path):
    """Merge a --config file path into ROCPROFSYS_CONFIG_FILE before loading profiler bindings."""
    if config_path is None:
        return

    # If the environment already has a config file, keep it and append ours so
    # both get read. The native config reader accepts ':' and ';' as
    # separators; strip any trailing one to avoid an empty entry.
    existing_config_file = os.environ.get("ROCPROFSYS_CONFIG_FILE", "").rstrip(":;")
    if existing_config_file:
        os.environ["ROCPROFSYS_CONFIG_FILE"] = (
            existing_config_file + os.pathsep + config_path
        )
    else:
        os.environ["ROCPROFSYS_CONFIG_FILE"] = config_path


def main(main_args=sys.argv):
    """Main function. Returns the exit status of the profiled script."""

    opts = None
    argv = None
    if "--" in main_args:
        _idx = main_args.index("--")
        _argv = main_args[(_idx + 1) :]
        opts = parse_args(main_args[1:_idx])
        argv = _argv
    else:
        if "-h" in main_args or "--help" in main_args:
            opts = parse_args()
        else:
            argv = main_args[1:]
            opts = parse_args([])
            if len(argv) == 0 or not os.path.isfile(argv[0]):
                raise RuntimeError(
                    "Could not determine input script in '{}'. Use '--' before "
                    "the script and its arguments to ensure correct parsing. \nE.g. "
                    "python -m rocprofsys -- ./script.py".format(" ".join(argv))
                )

    # Must happen before any profiler bindings are imported below.
    apply_config_option(opts.config)

    if not argv:
        raise RuntimeError(
            "Could not determine input script. Use '--' before the script and its "
            "arguments to ensure correct parsing. \nE.g. "
            "python -m rocprofsys -- ./script.py"
        )

    if len(argv) > 1:
        if argv[0] == "-m":
            argv = argv[1:]
        elif argv[0] == "-c":
            argv[0] = os.path.basename(sys.executable)
        else:
            while len(argv) > 1 and argv[0].startswith("-"):
                argv = argv[1:]
                if os.path.exists(argv[0]):
                    break

    if argv:
        os.environ["ROCPROFSYS_COMMAND_LINE"] = " ".join(argv)

    from .libpyrocprofsys import initialize

    if os.path.isfile(argv[0]):
        argv[0] = os.path.realpath(argv[0])

    initialize(argv)

    from .libpyrocprofsys.profiler import config as _profiler_config

    # Unset options are None, and leave the config's own default in place.
    for opt_name, config_name in _CONFIG_OPTION_MAP.items():
        value = getattr(opts, opt_name)
        if value is not None:
            setattr(_profiler_config, config_name, value)

    if opts.label is not None:
        _profiler_config.include_args = "args" in opts.label
        _profiler_config.include_line = "line" in opts.label
        _profiler_config.include_filename = "file" in opts.label

    print(f"[rocprofsys]> profiling: {argv}")

    main_args[:] = argv
    if opts.setup is not None:
        # Run some setup code outside of the profiler. This is good for large
        # imports.
        setup_file = find_script(opts.setup)
        __file__ = setup_file
        __name__ = "__main__"
        # Make sure the script's directory is on sys.path
        sys.path.insert(0, os.path.dirname(setup_file))
        ns = locals()
        execfile(setup_file, ns, ns)

    from . import FakeProfiler, Profiler

    script_file = find_script(main_args[0])
    __file__ = script_file
    __name__ = "__main__"
    # Make sure the script's directory is on sys.path
    sys.path.insert(0, os.path.dirname(script_file))

    os.environ["ROCPROFSYS_PYTHON_SCRIPT_FILE"] = script_file

    prof = Profiler()
    fake = FakeProfiler()

    if PY3:
        import builtins
    else:
        import __builtin__ as builtins

    builtins.__dict__["profile"] = prof
    builtins.__dict__["noprofile"] = fake
    builtins.__dict__["trace"] = prof
    builtins.__dict__["notrace"] = fake

    exit_code = 0
    try:
        try:
            if not opts.builtin:
                prof.start()
            execfile_ = execfile
            ns = locals()
            if opts.builtin:
                execfile(script_file, ns, ns)
            else:
                prof.runctx(f"execfile_({script_file!r}, globals())", ns, ns)
        except KeyboardInterrupt:
            exit_code = _EXIT_STATUS_INTERRUPTED
        except SystemExit as e:
            exit_code = exit_status(e)
        finally:
            if not opts.builtin:
                prof.stop()
            del prof
            del fake
    except Exception as e:
        exc_type, exc_value, exc_traceback = sys.exc_info()
        traceback.print_exception(exc_type, exc_value, exc_traceback, limit=10)
        print(f"Exception - {e}")
        exit_code = 1

    return exit_code


if __name__ == "__main__":
    args = sys.argv
    if _ROCPROFSYS_PYTHON_SCRIPT_FILE is None:
        _ROCPROFSYS_PYTHON_SCRIPT_FILE = os.environ.get(
            "ROCPROFSYS_PYTHON_SCRIPT_FILE", None
        )

    if "--" not in args and _ROCPROFSYS_PYTHON_SCRIPT_FILE is not None:
        args = [args[0]] + ["--", _ROCPROFSYS_PYTHON_SCRIPT_FILE] + args[1:]
        os.environ["ROCPROFSYS_USE_PID"] = "ON"

    exit_code = main(args)
    from .libpyrocprofsys import finalize

    finalize()
    sys.exit(exit_code)
