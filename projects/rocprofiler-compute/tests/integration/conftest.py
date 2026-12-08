# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

"""Fixtures that drive the rocprof-compute CLI or need a GPU.

Pytest resolves fixtures by directory, so nothing here is visible to
tests/unit/. A unit test that requests one fails at collection, which is the
isolation this layout exists to provide.
"""

import argparse
import functools
import shutil
from importlib.machinery import SourceFileLoader
from pathlib import Path
from typing import FrozenSet, List
from unittest.mock import patch

import common
import pytest
from common import ROOT
from conftest import ProfileModeImportGuard

from argparser import build_parser
from config import analysis_configs_dir, rocprof_compute_home
from rocprof_compute_soc.soc_base import iter_analysis_config_metrics
from tests.integration.common import gpu_soc, inject_mpirun
from utils.mi_gpu_spec import mi_gpu_specs
from utils.utils_common import (
    MEMBW_ANALYSIS_PANEL_ID,
    PC_SAMPLING_BLOCK_IDS,
    ROOFLINE_BLOCK_IDS,
    canonical_config_arch,
)

# Exit code rocprof-compute uses when the SDK reports the GPU firmware is too old.
OUTDATED_FIRMWARE_EXIT_CODE = 3
OUTDATED_FIRMWARE_SKIP_REASON = (
    "GPU firmware on this runner is below the minimum rocprofiler-sdk requires"
)

rocprof_compute_script_path = Path(ROOT) / "src/rocprof-compute"
if not rocprof_compute_script_path.exists():
    rocprof_compute_script_path = Path(ROOT) / "rocprof-compute"
if not rocprof_compute_script_path.exists():
    raise FileNotFoundError("Cannot find rocprof-compute script")
rocprof_compute_script_path = str(rocprof_compute_script_path)

# Profile option dests that choose what is profiled; list_* options don't profile.
# --pc-sampling alone profiles only block 21.
BLOCK_SELECTION_DESTS = {"filter_blocks", "set_selected", "bench_only", "pc_sampling"}


def experimental_gpu_options(gpu_arch: str) -> List[str]:
    """Return ["--experimental"] if the GPU under test is experimental, else []."""
    if gpu_arch in mi_gpu_specs.get_experimental_archs():
        return ["--experimental"]
    return []


@functools.lru_cache(maxsize=None)
def block_selection_options() -> FrozenSet[str]:
    """Return the profile option strings that choose what is profiled or list
    instead of profiling."""
    argv = ["--experimental", "profile"]
    parser = build_parser(
        rocprof_compute_home,
        mi_gpu_specs.get_gpu_series_dict(),
        {"ver_pretty": "rocprof-compute (integration test)"},
        argv,
    )
    modes = next(
        action
        for action in parser._actions
        if isinstance(action, argparse._SubParsersAction)
    )
    return frozenset(
        option
        for action in modes.choices["profile"]._actions
        if action.dest in BLOCK_SELECTION_DESTS or action.dest.startswith("list_")
        for option in action.option_strings
    )


@functools.lru_cache(maxsize=None)
def blocks_without_roofline(gpu_arch: str) -> List[str]:
    """Return the -b values of the blocks a default profile run collects, without
    roofline. PC sampling is left out too, since selecting it turns it on."""
    config_dir = analysis_configs_dir / (canonical_config_arch(gpu_arch) or gpu_arch)
    file_ids = {
        metric.stem_id
        for metric in iter_analysis_config_metrics(
            config_dir, {str(MEMBW_ANALYSIS_PANEL_ID)}
        )
    }
    block_ids = sorted({int(file_id) // 100 for file_id in file_ids})
    return [
        str(block_id)
        for block_id in block_ids
        if str(block_id) not in ROOFLINE_BLOCK_IDS + PC_SAMPLING_BLOCK_IDS
    ]


def run_main_in_process(command_line: List[str]) -> int:
    """Run rocprof-compute main() in the pytest process and return its exit code.

    Stubs set_signal_handlers so tests never change the signal handling of pytest.
    """
    with pytest.raises(SystemExit) as exit_info:
        with patch("sys.argv", command_line):
            rocprof_compute = SourceFileLoader(
                "rocprof-compute", rocprof_compute_script_path
            ).load_module()
            with patch.object(rocprof_compute, "set_signal_handlers", lambda: None):
                rocprof_compute.main()
    return exit_info.value.code


@pytest.fixture(scope="session")
def gpu_soc_info():
    """(arch, series) probed from rocminfo once per session, ('', '') with no GPU."""
    return gpu_soc()


@pytest.fixture(scope="session")
def gpu_arch(gpu_soc_info):
    """GPU architecture string, e.g. 'gfx942'."""
    return gpu_soc_info[0]


@pytest.fixture(scope="session")
def soc(gpu_soc_info):
    """GPU series string, e.g. 'MI300'."""
    return gpu_soc_info[1]


@pytest.fixture
def binary_handler_profile_rocprof_compute(request, gpu_arch):
    """
    Fixture to run rocprof-compute profile command.

    Args:
        config: Test configuration dictionary containing app commands.
        workload_dir: Directory to store profiling output.
        options: Additional command-line options.
        check_success: If True, assert that the command succeeds.
        roof: If False and options select no blocks, add -b with every
            default block except roofline. Options that select block 4
            still collect roofline.
        app_name: Key in config dict for the application command.
        attach_detach_para: Parameters for attach/detach mode.
        skip_app_name: If True, skip adding --name option.
        workload_dir_type: "output_directory" or "default".
        num_ranks: Number of MPI ranks (1 = no MPI, >1 = use mpirun).
        capture_output: If True, capture stdout/stderr and return
            (returncode, stdout, stderr) tuple instead of just returncode.
        stream: If True, echo child output line by line as it is produced
            (requires capture_output).

    Returns:
        If capture_output is False: returncode (int)
        If capture_output is True: (returncode, stdout, stderr) tuple
    """

    def _handler(
        config,
        workload_dir,
        options=[],
        check_success=True,
        roof=False,
        app_name="app_1",
        attach_detach_para=None,
        skip_app_name=False,
        workload_dir_type="output_directory",
        num_ranks=1,
        capture_output=False,
        stream=False,
    ):
        # Skip test if multiple ranks are requested but mpirun is not available
        if num_ranks > 1 and shutil.which("mpirun") is None:
            pytest.skip(f"mpirun not found, skipping {request.node.name}")

        if request.config.getoption("--rocprofiler-sdk-tool-path"):
            options.extend(
                [
                    "--rocprofiler-sdk-tool-path",
                    request.config.getoption("--rocprofiler-sdk-tool-path"),
                ],
            )
        baseline_opts = [
            "rocprof-compute",
            *experimental_gpu_options(gpu_arch),
            "profile",
            "-VVV",
        ]
        if not skip_app_name:
            baseline_opts.extend(["-n", app_name])
        if not roof and block_selection_options().isdisjoint(options):
            baseline_opts.extend(["-b", *blocks_without_roofline(gpu_arch)])

        command_rocprof_compute = baseline_opts + options

        if workload_dir_type == "output_directory":
            command_rocprof_compute = command_rocprof_compute + [
                "--output-directory",
                workload_dir,
            ]

        if not attach_detach_para:
            command_rocprof_compute = (
                command_rocprof_compute + ["--"] + config[app_name]
            )
        else:
            command_rocprof_compute = command_rocprof_compute + [
                "--attach-pid",
                str(attach_detach_para["attach_pid"]),
            ]
            if attach_detach_para["attach-duration-msec"]:
                command_rocprof_compute = command_rocprof_compute + [
                    "--attach-duration-msec",
                    str(attach_detach_para["attach-duration-msec"]),
                ]

        # For multi-rank, use mpirun to run the command
        if num_ranks > 1:
            # Use rocprof_compute_script_path instead of rocprof-compute
            command_rocprof_compute[0] = rocprof_compute_script_path
            command_rocprof_compute = inject_mpirun(command_rocprof_compute, num_ranks)

        # For capture_output or multi-rank, run the command with subprocess
        if capture_output or num_ranks > 1:
            # Use rocprof_compute_script_path instead of rocprof-compute
            if num_ranks == 1:
                command_rocprof_compute[0] = rocprof_compute_script_path

            process = common.run_subprocess(
                command_rocprof_compute,
                capture_output=capture_output,
                stream=stream,
            )

            if process.returncode == OUTDATED_FIRMWARE_EXIT_CODE:
                pytest.skip(OUTDATED_FIRMWARE_SKIP_REASON)

            # Verify run status
            if check_success:
                assert process.returncode == 0

            # Return output tuple if capture_output is enabled
            if capture_output:
                return process.returncode, process.stdout, process.stderr

            return process.returncode

        # Default single-rank mode: call main() directly
        # Guard imports during profile execution (test-time enforcement)
        with ProfileModeImportGuard():
            exit_code = run_main_in_process(command_rocprof_compute)
        if exit_code == OUTDATED_FIRMWARE_EXIT_CODE:
            pytest.skip(OUTDATED_FIRMWARE_SKIP_REASON)
        # verify run status
        if check_success:
            assert exit_code == 0
        return exit_code

    return _handler


@pytest.fixture
def binary_handler_analyze_rocprof_compute(gpu_arch):
    """
    Fixture to run rocprof-compute analyze command.

    Args:
        arguments: Command-line arguments for the analyze command.

    Returns:
        returncode (int): Exit code from the command.
    """

    def _handler(arguments):
        # No import guard needed for analyze mode
        return run_main_in_process([
            "rocprof-compute",
            *experimental_gpu_options(gpu_arch),
            *arguments,
        ])

    return _handler
