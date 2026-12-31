# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

import argparse
import os
import shlex
from pathlib import Path
from typing import Dict, List, Optional, Union

from rocprof_compute_profile.profiler_base import RocProfCompute_Base
from rocprof_compute_soc.soc_base import OmniSoC_Base
from utils.logger import console_debug, console_error, console_log, demarcate
from utils.utils_common import (
    PROFILE_OUTPUT_FORMAT,
    resolve_rocm_library_path,
)
from utils.utils_profile import find_attach_tool_library, pc_sampling_unit


def _ld_preload_value(
    args: argparse.Namespace,
    native_tool_path: Optional[str],
    include_sdk_tool: bool,
) -> str:
    """Join the user's LD_PRELOAD with the libraries the profiler preloads."""
    # Order: [user's existing LD_PRELOAD] : [our profiler libs]
    ld_preload_parts = [
        os.environ.get("LD_PRELOAD"),
        args.rocprofiler_sdk_tool_path if include_sdk_tool else None,
        native_tool_path,
    ]
    if args.trace_ml_api is not None:
        # Without this the marker tier's ROCTX calls bind to legacy
        # libroctx64, which rocprofiler-sdk does not trace.
        ld_preload_parts.append(
            _resolve_sdk_roctx_library(args.rocprofiler_sdk_tool_path)
        )
    return ":".join(part for part in ld_preload_parts if part)


def _resolve_sdk_roctx_library(rocprofiler_sdk_tool_path: str) -> Optional[str]:
    """Locate the rocprofiler-sdk ROCTX library for LD_PRELOAD.

    src/lib/torch_trace_collector links it in CMake, but framework runtimes load
    the legacy libroctx64 first and win the symbol lookup.
    """
    return resolve_rocm_library_path(
        str(
            Path(rocprofiler_sdk_tool_path).parent.parent
            / "librocprofiler-sdk-roctx.so"
        )
    )


class rocprofiler_sdk_profiler(RocProfCompute_Base):
    def __init__(
        self,
        profiling_args: argparse.Namespace,
        profiler_mode: str,
        soc: OmniSoC_Base,
    ) -> None:
        super().__init__(profiling_args, profiler_mode, soc)

    def get_profiler_options(
        self, native_tool_path: Optional[str] = None
    ) -> Dict[str, Union[str, List[str]]]:
        args = self.get_args()
        app_cmd = shlex.split(args.remaining)

        ld_preload_value = _ld_preload_value(
            args, native_tool_path, include_sdk_tool=True
        )

        if native_tool_path:
            # Use native tool to collect counters
            options = {"ROCPROF_COUNTER_COLLECTION": "0"}
            console_log(
                f"Using native counter collection tool: {str(native_tool_path)}"
            )
        else:
            options = {"ROCPROF_COUNTER_COLLECTION": "1"}

        options.update({
            "LD_PRELOAD": ld_preload_value,
            "ROCPROF_KERNEL_TRACE": "1",
            "ROCPROF_OUTPUT_FORMAT": PROFILE_OUTPUT_FORMAT,
            "ROCPROF_OUTPUT_PATH": f"{args.output_directory}/out/pmc_1",
        })

        if args.trace_ml_api is not None:
            # Only one tool traces ROCTX ranges: the native tool when it runs.
            options[
                "ROCPROF_ML_API_TRACE"
                if native_tool_path
                else "ROCPROF_MARKER_API_TRACE"
            ] = "1"

        if args.iteration_multiplexing:
            options.update({
                "ROCPROF_ITERATION_MULTIPLEXING": "1",
            })

        if args.attach_pid:
            # In attach mode, tools are provided using ROCPROF_ATTACH_TOOL_LIBRARY
            # instead of LD_PRELOAD.
            # Attach one tool: the SDK reports loaded kernels only to the first.
            attach_tool = native_tool_path or find_attach_tool_library(args.attach_pid)
            if attach_tool is None:
                console_error(
                    "Cannot find librocprofiler-sdk-tool.so in the ROCm "
                    f"installation of process {args.attach_pid}."
                )
            options.update({
                "ROCPROF_ATTACH_TOOL_LIBRARY": attach_tool,
            })
            options.pop("LD_PRELOAD", None)

            # Try new live attach library first, fall back to old library
            rocprofiler_attach_library_path = resolve_rocm_library_path(
                str(
                    Path(args.rocprofiler_sdk_tool_path).parent.parent
                    / "librocprofiler-sdk-rocattach.so"
                )
            )
            if not Path(rocprofiler_attach_library_path).exists():
                console_debug(
                    f"Latest live attach library not found at "
                    f"{rocprofiler_attach_library_path}, "
                    "searching for legacy live attach library"
                )
                rocprofiler_attach_library_path = resolve_rocm_library_path(
                    str(
                        Path(args.rocprofiler_sdk_tool_path).parent
                        / "librocprofv3-attach.so"
                    )
                )
            if not Path(rocprofiler_attach_library_path).exists():
                console_error(
                    "No live attach library found at "
                    f"{rocprofiler_attach_library_path}."
                )
            options.update({
                "ROCPROF_ATTACH_LIBRARY": rocprofiler_attach_library_path,
                "ROCPROF_ATTACH_PID": args.attach_pid,
                "ROCPROF_ATTACH_OUTPUT_GENERATION_SYNC": "1",
            })

            if args.attach_duration_msec:
                options.update({
                    "ROCPROF_ATTACH_DURATION": args.attach_duration_msec,
                })

        # Kernel filtering
        if args.kernel:
            options["ROCPROF_KERNEL_FILTER_INCLUDE_REGEX"] = "|".join(args.kernel)

        # Kernel iteration filtering
        iterations = []
        # rocprof sdk iteration indexing is inclusive and starts from 1
        if args.kernel_iteration_range:
            for iteration in args.kernel_iteration_range:
                if ":" in iteration:
                    # 4:7 -> 4-7
                    start, end = iteration.split(":")
                    iterations.append(f"{start}-{end}")
                else:
                    # 4 -> 4
                    iterations.append(f"{iteration}")
        if iterations:
            options["ROCPROF_KERNEL_FILTER_RANGE"] = f"[{','.join(iterations)}]"
        if args.attach_pid:
            # An earlier attach leaves its filters set in the process.
            options.setdefault("ROCPROF_KERNEL_FILTER_INCLUDE_REGEX", "")
            options.setdefault("ROCPROF_KERNEL_FILTER_RANGE", "")
            if native_tool_path:
                # The SDK tool may reject an empty value, so it does not get these.
                options.setdefault("ROCPROF_COUNTERS", "")
                options.setdefault("ROCPROF_ITERATION_MULTIPLEXING", "")
                options.setdefault("ROCPROF_PC_SAMPLING_METHOD", "")
                options.setdefault("ROCPROF_PC_SAMPLING_INTERVAL", "")
        else:
            options["APP_CMD"] = app_cmd
        return options

    def get_pc_sampling_profiler_options(
        self, native_tool_path: Optional[str] = None
    ) -> Dict[str, Union[str, List[str]]]:
        args = self.get_args()
        method = args.pc_sampling_method

        options = self.get_profiler_options(native_tool_path=native_tool_path)
        options.update({
            "ROCPROF_OUTPUT_PATH": args.output_directory,
            "ROCPROFILER_PC_SAMPLING_BETA_ENABLED": "1",
            "ROCPROF_PC_SAMPLING_INTERVAL": str(args.pc_sampling_interval),
            "ROCPROF_PC_SAMPLING_METHOD": method,
        })
        if native_tool_path:
            # Only one tool can sample a GPU, so the native tool runs alone.
            if "LD_PRELOAD" in options:
                options["LD_PRELOAD"] = _ld_preload_value(
                    args, native_tool_path, include_sdk_tool=False
                )
            return options

        options.update({
            # no counter collection for pc sampling
            "ROCPROF_COUNTER_COLLECTION": "0",
            "ROCPROF_KERNEL_TRACE": "1",
            "ROCPROF_OUTPUT_FORMAT": "json",
            # %pid% is expanded by rocprofiler-sdk, not by rocprof-compute.
            "ROCPROF_OUTPUT_FILE_NAME": "%pid%_ps_file",
            "ROCPROF_PC_SAMPLING_UNIT": pc_sampling_unit(method),
        })
        return options

    # -----------------------
    # Required child methods
    # -----------------------
    @demarcate
    def pre_processing(self) -> None:
        """Perform any pre-processing steps prior to profiling."""
        super().pre_processing()

    @demarcate
    def run_profiling(self, version: str, prog: str) -> None:
        """Run profiling."""
        # Log profiling options and setup filtering
        super().run_profiling(version, prog)

    @demarcate
    def post_processing(self) -> None:
        """Perform any post-processing steps prior to profiling."""
        super().post_processing()
