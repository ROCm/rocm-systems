# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""``rocsys profile`` sets what ``rocprof-sys-run`` sets for the same options.

Each case runs both tools with ``-- /usr/bin/env`` and compares the ``ROCPROFSYS_*``
variables the application sees, with booleans and numbers normalized. The cases with
different spellings or values are the intended differences of the rocsys catalog.
"""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

import pytest
from rocprofsys.config import RocprofsysConfig

pytestmark = [pytest.mark.rocsys, pytest.mark.rocprof_binary]

# An application that prints its arguments as "<arg1 arg2 ...>", without reading any.
PRINT_ARGUMENTS = ["/bin/sh", "-c", 'printf "<%s>\\n" "$*"', "sh"]

# Variables the tool writes per process, so the two runs never agree on them.
IGNORED = {"ROCPROFSYS_ROOT_PROCESS"}

# (rocprof-sys-run arguments, rocsys arguments): the same variables.
EQUAL_CASES = [
    pytest.param("--sampling-freq 50", "--sampling-freq 50", id="sampling-freq"),
    pytest.param("-f 50", "--sampling-freq 50", id="f"),
    pytest.param("--cpu 50", "--cpu 50", id="cpu-value"),
    pytest.param("--cpu", "--cpu", id="cpu"),
    pytest.param("--gpu", "--gpu", id="gpu"),
    pytest.param("--gpu=temp,power", "--gpu=temp,power", id="gpu-metrics"),
    pytest.param("-S", "--sample", id="sample"),
    pytest.param("-S realtime", "--sample realtime", id="sample-realtime-timer"),
    pytest.param("--sample-cputime", "--sample-cputime", id="sample-cputime"),
    pytest.param("--sample-realtime", "--sample-realtime", id="sample-realtime"),
    pytest.param("--monochrome", "--monochrome", id="monochrome"),
    pytest.param("--monochrome false", "--monochrome false", id="monochrome-false"),
    pytest.param("-t 0", "--tids 0", id="tids"),
    pytest.param("--trace-periods 0:2", "--trace-periods 0:2", id="trace-periods"),
    pytest.param("--output-format json", "--output-format json", id="json"),
    pytest.param("--output-format text", "--output-format text", id="text"),
    pytest.param(
        "--output-format pftrace rocpd", "--output-format pftrace rocpd", id="formats"
    ),
    pytest.param("--preset balanced", "--preset balanced", id="preset"),
    pytest.param("--preset trace-hpc", "--preset trace-hpc", id="preset-trace-hpc"),
    pytest.param(
        "--preset balanced --output-format pftrace",
        "--preset balanced --output-format pftrace",
        id="preset-and-format",
    ),
    pytest.param(
        "-o out run1", "--output-path out --output-prefix run1", id="output-prefix"
    ),
    pytest.param("--use-kokkosp", "--use-kokkosp", id="use-kokkosp"),
    pytest.param("-c {cfg_a} {cfg_b}", "--config {cfg_a} {cfg_b}", id="config-files"),
]

# (rocprof-sys-run arguments, rocsys arguments, {variable: (run value, rocsys value)}).
INTENDED_DIFFERENCES = [
    pytest.param(
        "--rocm hip_runtime_api",
        "--trace hip_runtime_api",
        {
            f"ROCPROFSYS_USE_{name}": (None, "false")
            for name in ("MPIP", "OMPT", "OPENSHMEM", "RCCLP", "UCX")
        },
        id="trace-turns-off-the-runtimes-it-leaves-out",
    ),
    pytest.param(
        "-t 0 2-4",
        "--tids 0 2-4",
        {"ROCPROFSYS_SAMPLING_TIDS": ("0, 2", "0,2-4")},
        id="tids-keep-ranges",
    ),
    pytest.param(
        "--trace-periods 0:2 3:2",
        "--trace-periods 0:2 3:2",
        {"ROCPROFSYS_TRACE_PERIODS": ("0:2,3:2", "0:2 3:2")},
        id="trace-periods-stay-apart",
    ),
]

# (option as typed, the arguments rocprof-sys-run accepts it with, or None when the
# tool does not have it either): the options rocsys profile does not port, including
# the fork and launcher options and the shorthands it does not spell.
UNPORTED = [
    ("-v 1", "-v 1"),
    ("--verbose 1", "--verbose 1"),
    ("--debug", "--debug"),
    ("--process-duration 1", "--process-duration 1"),
    ("--balanced", "--balanced"),
    ("--profile-only", "--profile-only"),
    ("--detailed", "--detailed"),
    ("--trace-hpc", "--trace-hpc"),
    ("--workload-trace", "--workload-trace"),
    ("--sys-trace", "--sys-trace"),
    ("--runtime-trace", "--runtime-trace"),
    ("--trace-gpu", "--trace-gpu"),
    ("--trace-openmp", "--trace-openmp"),
    ("--profile-mpi", "--profile-mpi"),
    ("--trace-hw-counters", "--trace-hw-counters"),
    ("--mode sampling", "--mode sampling"),
    ("-H", "-H"),
    ("--host", "--host"),
    ("-D", "-D"),
    ("--device", "--device"),
    ("-w 1", "-w 1"),
    ("--wait 1", "--wait 1"),
    ("-d 1", "-d 1"),
    ("--duration 1", "--duration 1"),
    ("--periods 1:1", "--periods 1:1"),
    ("--profile-format text", "-P --profile-format text"),
    ("--use-code-coverage", "--use-code-coverage"),
    ("--sampling-include-inlines", "--sampling-include-inlines"),
    ("--rocm-domains hip_runtime_api", "--rocm-domains hip_runtime_api"),
    ("--hsa-interrupt 0", "--hsa-interrupt 0"),
    ("--merge-perfetto-files", None),
    ("--cpu-freq-enabled", "--cpu-freq-enabled"),
    ("-T", "-T"),
    ("-P", "-P"),
    ("--profile", "--profile"),
    ("-F", "-F"),
    ("--flat-profile", "--flat-profile"),
    ("--use-rocpd", "--use-rocpd"),
    ("--rocm hip", "--rocm hip"),
    ("--parallel mpi", "--parallel mpi"),
    ("-I mpip", "-I mpip"),
    ("--include mpip", "--include mpip"),
    ("-E mpip", "-E mpip"),
    ("--exclude mpip", "--exclude mpip"),
    ("-o out pre", "-o out pre"),
    ("--output out pre", "--output out pre"),
    ("--use-mpip", "--use-mpip"),
    ("--use-rcclp", "--use-rcclp"),
    ("--use-ompt", None),
    ("--use-ucx", "--use-ucx"),
    ("--use-openshmem", "--use-openshmem"),
    ("--fork", "--fork"),
    ("-l mpirun", None),
    ("--launcher mpirun", None),
    ("-f 50", "-f 50"),
    ("--freq 50", None),
    ("-S", "-S"),
    ("-t 0", "-t 0"),
    ("-i", "-i"),
    ("-c a.cfg", None),
    ("-C PAPI_TOT_INS", None),
    ("-G SQ_WAVES", None),
]

# Runtime settings rocprof-sys-run has an option for that rocsys profile has no row for,
# from "Options not ported": --output-format, --trace, or nothing. The causal settings
# (ROCPROFSYS_CAUSAL_*) belong to rocsys causal, and the ROCm operation filters
# (ROCPROFSYS_ROCM_<DOMAIN>_OPERATIONS*) are not in the catalog yet.
UNPORTED_SETTING_PATTERN = re.compile(
    r"ROCPROFSYS_(CAUSAL_.*|ROCM_[A-Z0-9_]+_OPERATIONS(_EXCLUDE|_ANNOTATE_BACKTRACE)?)"
)
UNPORTED_SETTINGS = {
    "ROCPROFSYS_TRACE",
    "ROCPROFSYS_PROFILE",
    "ROCPROFSYS_FLAT_PROFILE",
    "ROCPROFSYS_USE_ROCPD",
    "ROCPROFSYS_ROCM_DOMAINS",
    "ROCPROFSYS_USE_MPIP",
    "ROCPROFSYS_USE_OMPT",
    "ROCPROFSYS_USE_UCX",
    "ROCPROFSYS_USE_OPENSHMEM",
    "ROCPROFSYS_USE_RCCLP",
    "ROCPROFSYS_USE_CAUSAL",
    "ROCPROFSYS_USE_CODE_COVERAGE",
    "ROCPROFSYS_CPU_FREQ_ENABLED",
    "ROCPROFSYS_MODE",
    "ROCPROFSYS_DEBUG",
    "ROCPROFSYS_VERBOSE",
    "ROCPROFSYS_PROCESS_SAMPLING_DURATION",
}


def _normalize(value: str) -> str:
    lowered = value.lower()
    if lowered in ("1", "true", "on", "yes"):
        return "true"
    if lowered in ("0", "false", "off", "no"):
        return "false"
    try:
        return repr(float(value))
    except ValueError:
        return value


def _clean_environment(output: Path) -> dict[str, str]:
    environment = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith("ROCPROFSYS_")
    }
    environment["ROCPROFSYS_LOG_LEVEL"] = "warning"
    environment["ROCPROFSYS_OUTPUT_PATH"] = str(output)
    # A relative output path, as in "-o out", can fall back to this directory. The
    # default, /tmp, is shared with other users.
    environment["ROCPROFSYS_TMPDIR"] = str(output.parent)
    environment["PWD"] = str(output.parent)
    return environment


def _run(
    argv: list[str], command: list[str], output: Path
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [*argv, "--", *command],
        capture_output=True,
        text=True,
        env=_clean_environment(output),
        cwd=output.parent,
        timeout=120,
        check=False,
    )


def _output(argv: list[str], output: Path) -> str:
    return subprocess.run(
        argv,
        capture_output=True,
        text=True,
        env=_clean_environment(output),
        cwd=output.parent,
        check=True,
    ).stdout


def _variables(argv: list[str], output: Path) -> dict[str, str]:
    result = _run(argv, ["/usr/bin/env"], output)
    assert result.returncode == 0, f"{argv}:\n{result.stderr}"
    variables = {}
    for line in result.stdout.splitlines():
        name, separator, value = line.partition("=")
        if separator and name.startswith("ROCPROFSYS_") and name not in IGNORED:
            variables[name] = _normalize(value)
    return variables


def _differences(
    run_variables: dict[str, str], rocsys_variables: dict[str, str]
) -> dict[str, tuple[str | None, str | None]]:
    return {
        name: (run_variables.get(name), rocsys_variables.get(name))
        for name in run_variables.keys() | rocsys_variables.keys()
        if run_variables.get(name) != rocsys_variables.get(name)
    }


def rocsys_rows(help_text: str) -> list[str]:
    """The variables the rows of ``rocsys profile --help=all`` write."""
    return re.findall(r"(?m)^      env: (ROCPROFSYS_[A-Z0-9_]+)$", help_text)


def rocsys_defaults(help_text: str) -> dict[str, str]:
    """Variable to the default ``rocsys profile --help=all`` lists for its row."""
    return {
        name: "" if default == '""' else default
        for name, default in re.findall(
            r"(?m)^      env: (ROCPROFSYS_[A-Z0-9_]+)\n      default: (.*)$", help_text
        )
    }


def runtime_values(settings: str) -> dict[str, str]:
    """Variable to value in ``rocprof-sys-avail --settings --value``."""
    return {
        name: value.strip()
        for name, value in re.findall(
            r"(?m)^\| (ROCPROFSYS_[A-Z0-9_]+)\s*\|([^|]*)\|", settings
        )
    }


@pytest.mark.class_name("rocsys-parity")
class TestRocsysParity:
    """``rocsys profile`` against ``rocprof-sys-run``."""

    @pytest.fixture(autouse=True)
    def _tools(self, rocprof_config: RocprofsysConfig, tmp_path: Path) -> None:
        if not (rocprof_config.rocprofsys_lib_dir / "librocprof-sys-dl.so").is_file():
            pytest.skip("librocprof-sys-dl.so not built")
        self.run_tool = str(rocprof_config.rocprofsys_run)
        self.rocsys = str(rocprof_config.rocprofsys_bin_dir / "rocsys")
        self.avail = str(rocprof_config.rocprofsys_avail)
        self.output = tmp_path / "output"
        self.files = {"cfg_a": tmp_path / "a.cfg", "cfg_b": tmp_path / "b.cfg"}
        for path in self.files.values():
            path.write_text("")

    def _args(self, text: str) -> list[str]:
        return text.format(**self.files).split()

    def _compare(self, run_args: str, rocsys_args: str):
        return _differences(
            _variables([self.run_tool, *self._args(run_args)], self.output),
            _variables([self.rocsys, *self._args(rocsys_args)], self.output),
        )

    @pytest.mark.timeout(240)
    @pytest.mark.parametrize("run_args, rocsys_args", EQUAL_CASES)
    def test_same_variables(self, run_args: str, rocsys_args: str) -> None:
        assert self._compare(run_args, rocsys_args) == {}

    @pytest.mark.timeout(240)
    @pytest.mark.parametrize("run_args, rocsys_args, expected", INTENDED_DIFFERENCES)
    def test_intended_differences(
        self, run_args: str, rocsys_args: str, expected: dict
    ) -> None:
        assert self._compare(run_args, rocsys_args) == expected

    @pytest.mark.timeout(600)
    def test_unported_options_are_refused_and_reach_the_application(self) -> None:
        for option, tool_args in UNPORTED:
            spelling = option.split()[0]
            refused = _run([self.rocsys, *option.split()], ["/bin/true"], self.output)
            assert refused.returncode != 0, option
            assert f"error: unknown option '{spelling}'" in refused.stderr, option
            passed = _run([self.rocsys], [*PRINT_ARGUMENTS, *option.split()], self.output)
            assert passed.returncode == 0, passed.stderr
            assert f"<{option}>" in passed.stdout.splitlines(), option
            if tool_args is not None:
                accepted = _run(
                    [self.run_tool, *tool_args.split()], ["/bin/true"], self.output
                )
                assert accepted.returncode == 0, f"{tool_args}:\n{accepted.stderr}"

    @pytest.mark.timeout(120)
    def test_every_run_option_of_a_setting_has_a_row(self) -> None:
        settings = _output(
            [self.avail, "--settings", "--description", "--advanced"], self.output
        )
        run_help = _output([self.run_tool, "--help=all"], self.output)
        rocsys_help = _output([self.rocsys, "profile", "--help=all"], self.output)
        missing = []
        for name in sorted(set(re.findall(r"(?m)^\| (ROCPROFSYS_[A-Z0-9_]+)", settings))):
            spelling = "--" + name.removeprefix("ROCPROFSYS_").lower().replace("_", "-")
            has_option = re.search(rf"{re.escape(spelling)}\b", run_help)
            unported = name in UNPORTED_SETTINGS or UNPORTED_SETTING_PATTERN.fullmatch(
                name
            )
            if has_option and not unported and name not in rocsys_rows(rocsys_help):
                missing.append(name)
        assert missing == []

    @pytest.mark.timeout(120)
    def test_every_default_is_the_runtimes(self) -> None:
        # Without the variables _clean_environment sets, and without TMPDIR, which
        # replaces the runtime's /tmp, so avail prints the built-in defaults.
        environment = {
            key: value
            for key, value in _clean_environment(self.output).items()
            if not key.startswith("ROCPROFSYS_") and key != "TMPDIR"
        }

        def output(argv: list[str]) -> str:
            return subprocess.run(
                argv, capture_output=True, text=True, env=environment, check=True
            ).stdout

        runtime = runtime_values(
            output([self.avail, "--settings", "--value", "--advanced"])
        )
        defaults = rocsys_defaults(output([self.rocsys, "profile", "--help=all"]))
        assert defaults
        drifted = {
            name: (runtime[name], default)
            for name, default in defaults.items()
            if name in runtime and _normalize(default) != _normalize(runtime[name])
        }
        assert drifted == {}
