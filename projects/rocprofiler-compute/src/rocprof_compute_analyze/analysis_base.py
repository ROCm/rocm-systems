# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

import argparse
import copy
import re
import sys
from abc import abstractmethod
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, TextIO

import pandas as pd

from pc_sampling.instruction_type_comparison import compare_instruction_types
from pc_sampling.pc_samples import (
    WorkloadPcSamples,
    load_pc_samples,
    process_pc_sampling_kernel_traces,
)
from pc_sampling.pc_sampling_analysis import ProcessRecord
from pc_sampling.pc_sampling_csv_export import write_instruction_type_comparison
from rocprof_compute_soc.metric_views.analysis_views import arch_panel_configs
from rocprof_compute_soc.soc_base import OmniSoC_Base
from utils import file_io, parser, schema
from utils.logger import (
    console_debug,
    console_error,
    console_log,
    console_warning,
    demarcate,
)
from utils.metrics.expression import build_metric_value_string
from utils.utils_analysis import validate_workload
from utils.utils_common import (
    ROOFLINE_PANEL_ID,
    get_uuid,
    is_only_pc_sampling,
    validate_roofline_csv,
)

# the build-in config to list kernel names purpose only
TOP_STATS_BUILD_IN_CONFIG: OrderedDict[int, dict[str, Any]] = OrderedDict([
    (
        0,
        {
            "id": 0,
            "title": "Top Kernels",
            "data source": [
                {"raw_csv_table": {"id": 1, "source": "pmc_kernel_top.csv"}}
            ],
        },
    ),
    (
        1,
        {
            "id": 1,
            "title": "Dispatch List",
            "data source": [
                {"raw_csv_table": {"id": 2, "source": "pmc_dispatch_info.csv"}}
            ],
        },
    ),
])


class OmniAnalyze_Base:
    def __init__(self, args: argparse.Namespace) -> None:
        self.__args = args
        self._runs: OrderedDict[str, schema.Workload] = OrderedDict()
        self._arch_configs: dict[str, schema.ArchConfig] = {}
        self._output: Optional[TextIO] = None
        self.__socs: Optional[dict[str, OmniSoC_Base]] = None
        self._analyze_output_name: Optional[str] = None

    def get_args(self) -> argparse.Namespace:
        return self.__args

    def get_profiling_config(self) -> dict[str, Any]:
        return self._profiling_config

    def pc_sampling_collected(self) -> bool:
        """True when the workload was profiled with --pc-sampling."""
        config = getattr(self, "_profiling_config", {})
        return bool(config.get("pc_sampling", False))

    def listable_block_ids(
        self, arch: str, sys_info: pd.Series, workload_dir: str
    ) -> Set[str]:
        """Return the ids of the blocks analyze shows for this workload."""
        arch_configs = self.generate_configs(
            arch, False, None, sys_info, self.get_profiling_config()
        )
        # Metric tables that define no metrics have empty frames even in blocks
        # the workload didn't profile, so only tables with rows count.
        block_ids = {
            str(table_id // 100)
            for table_id, table in arch_configs[arch].dfs.items()
            if not table.empty
        }
        if not validate_roofline_csv(workload_dir)[0]:
            block_ids.discard(str(ROOFLINE_PANEL_ID // 100))
        return block_ids

    def pc_sampling_only(self) -> bool:
        """True when the workload has PC sampling and no counters."""
        config = getattr(self, "_profiling_config", {})
        return is_only_pc_sampling(
            self.pc_sampling_collected(), config.get("filter_blocks", [])
        )

    def analyze_output_name(self) -> str:
        """Return the name of the analyze output files, chosen once per run.

        It is --output-name, or rocprof_compute_<uuid>.
        """
        if self._analyze_output_name is None:
            self._analyze_output_name = (
                self.get_args().output_name or f"rocprof_compute_{get_uuid()}"
            )
        return self._analyze_output_name

    def load_collected_pc_samples(self, workload_path: str) -> WorkloadPcSamples:
        """Return the PC samples of a workload, with no processes when PC
        sampling was not collected."""
        gpu_arch = self._runs[workload_path].sys_info.iloc[0]["gpu_arch"]
        if not self.pc_sampling_collected():
            return WorkloadPcSamples(gpu_arch=gpu_arch, processes=[])
        return load_pc_samples(str(workload_path), gpu_arch)

    def write_pc_sampling_debug_files(
        self, process_records_per_workload: Dict[str, List[ProcessRecord]]
    ) -> None:
        """Write the instruction type comparison of every workload when
        --debug-pc-sampling-instruction-types is given."""
        if not self.get_args().debug_pc_sampling_instruction_types:
            return
        comparison = pd.concat(
            [
                compare_instruction_types(
                    workload_path,
                    process_records,
                    self._runs[workload_path].sys_info.iloc[0]["gpu_arch"],
                )
                for workload_path, process_records in (
                    process_records_per_workload.items()
                )
            ],
            ignore_index=True,
        )
        comparison_path = write_instruction_type_comparison(
            Path(self.analyze_output_name()), comparison
        )
        console_warning("analysis", f"Created file: {comparison_path}")

    def build_pc_sampling_only_workload(
        self,
        workload: schema.Workload,
        dir_path: str,
        args: argparse.Namespace,
        pc_samples: WorkloadPcSamples,
        process_records: List[ProcessRecord],
        pc_sampling_method: Optional[str],
    ) -> None:
        """Build dispatch scaffolding and tables for a run without counters."""
        workload.raw_pmc = process_pc_sampling_kernel_traces(pc_samples.processes)
        workload.raw_pmc = workload.raw_pmc.rename(
            columns={"Dispatch_Id": "Dispatch_ID"}
        )
        kernel_top_df, dispatch_info_df = file_io.create_df_kernel_top_stats(
            df_in=workload.raw_pmc,
            raw_data_dir=str(dir_path),
            filter_gpu_ids=workload.filter_gpu_ids,
            filter_dispatch_ids=workload.filter_dispatch_ids,
            time_unit=args.time_unit,
        )
        workload.dfs[parser.PMC_KERNEL_TOP_TABLE_ID] = kernel_top_df
        workload.dfs[parser.PMC_DISPATCH_INFO_TABLE_ID] = dispatch_info_df
        parser.load_non_mertrics_table(workload, dir_path)
        workload.pc_sampling = parser.load_pc_sampling_data(
            workload,
            process_records,
            pc_sampling_method,
            num_rows=args.pc_sampling_rows,
        )
        parser.nullify_unevaluated_metric_values(workload)

    def membw_analysis_collected(self) -> bool:
        """True when block 30 data was collected during profiling."""
        config = getattr(self, "_profiling_config", {})
        return config.get("membw_analysis", False)

    def set_soc(self, omni_socs: dict[str, OmniSoC_Base]) -> None:
        self.__socs = omni_socs

    def get_socs(self) -> Optional[dict[str, OmniSoC_Base]]:
        return self.__socs

    @demarcate
    def generate_configs(
        self,
        arch: str,
        list_stats: bool,
        filter_metrics: Optional[list[str]],
        sys_info: pd.Series,
        profiling_config: dict[str, Any],
    ) -> dict[str, schema.ArchConfig]:
        ac = schema.ArchConfig()
        if list_stats:
            ac.panel_configs = TOP_STATS_BUILD_IN_CONFIG
        else:
            ac.panel_configs = arch_panel_configs(arch)

        parser.build_dfs(
            arch_configs=ac,
            filter_metrics=filter_metrics,
            sys_info=sys_info,
            profiling_config=profiling_config,
            arch=arch,
        )
        self._arch_configs[arch] = ac
        return self._arch_configs

    @demarcate
    def load_options(self) -> None:
        args = self.get_args()

        for arch_config in self._arch_configs.values():
            build_metric_value_string(arch_config.dfs, arch_config.dfs_type)
        # Error checking for multiple runs and multiple kernel filters
        if args.gpu_kernel and (len(args.path) != len(args.gpu_kernel)):
            if len(args.gpu_kernel) == 1:
                args.gpu_kernel *= len(args.path)
            else:
                console_error(
                    "analysis"
                    "The number of -k/--kernel doesn't match the number of --dir."
                )

    @demarcate
    def initalize_runs(self) -> OrderedDict[str, schema.Workload]:
        args = self.get_args()

        # load required configs
        for path_info in args.path:
            sysinfo_path = path_info[0]
            if sysinfo_path:
                sys_info = pd.read_csv(f"{sysinfo_path}/sysinfo.csv")
                arch = sys_info.iloc[0]["gpu_arch"]
                self.generate_configs(
                    arch,
                    args.list_stats,
                    args.filter_metrics,
                    sys_info.iloc[0],
                    getattr(self, "_profiling_config", {}),
                )

        self.load_options()

        for path_info in args.path:
            w = schema.Workload()
            sysinfo_path = path_info[0]
            if sysinfo_path:
                w.sys_info = pd.read_csv(f"{sysinfo_path}/sysinfo.csv")
                is_valid, error_msg = validate_roofline_csv(sysinfo_path)

                if is_valid:
                    try:
                        roofline_df = pd.read_csv(f"{sysinfo_path}/roofline.csv")
                        w.roofline_peaks = roofline_df
                    except Exception as e:
                        console_error(
                            "roofline",
                            f"Failed to load roofline.csv: {e}",
                            exit=False,
                        )
                        w.roofline_peaks = pd.DataFrame()
                else:
                    console_log(
                        "roofline",
                        f"Roofline analysis skipped: {error_msg}",
                    )
                    w.roofline_peaks = pd.DataFrame()

                arch = w.sys_info.iloc[0]["gpu_arch"]
                socs = self.get_socs()
                if socs and arch in socs:
                    mspec = socs[arch]._mspec
                    if args.specs_correction:
                        w.sys_info = parser.correct_sys_info(
                            mspec, args.specs_correction
                        )
                w.dfs = copy.deepcopy(self._arch_configs[arch].dfs)
                w.dfs_type = self._arch_configs[arch].dfs_type
                self._runs[path_info[0]] = w

        return self._runs

    @demarcate
    def sanitize(self) -> None:
        """Perform sanitization of inputs"""
        args = self.get_args()

        if not args.path:
            console_error("The following arguments are required: -p/--path")

        # verify not accessing parent directories
        if ".." in str(args.path):
            console_error(
                "Access denied. Cannot access parent directories in path (i.e. ../)"
            )

        # ensure absolute path
        seen_paths: set[str] = set()
        seen_workload_names: set[tuple[str, ...]] = set()
        for dir_info in args.path:
            full_path = Path(dir_info[0]).absolute().resolve()
            dir_info[0] = str(full_path)

            if not full_path.is_dir():
                console_error(
                    "analysis", f"Invalid directory {full_path}\nPlease try again."
                )
            # validate profiling data

            if dir_info[0] in seen_paths:
                console_error("analysis", "You cannot provide the same path twice.")
            seen_paths.add(dir_info[0])

            # The pair names the workload's row and its source export folder.
            workload_name = full_path.parts[-2:]
            if workload_name in seen_workload_names:
                console_error(
                    "analysis",
                    f"{full_path} reuses the workload name "
                    f"{'/'.join(workload_name)}. Paths must differ in their "
                    "last two components.",
                )
            seen_workload_names.add(workload_name)

        self._profiling_config: dict[str, Any] = file_io.load_profiling_config(
            args.path[0][0]
        )
        profiling_config = self.get_profiling_config()
        if profiling_config.get("iteration_multiplexing") == "kernel":
            console_error(
                "analysis",
                'This workload was profiled with "--iteration-multiplexing kernel", '
                "which is no longer supported. Profile it again with "
                '"--iteration-multiplexing".',
            )

        for dir_info in args.path:
            if not any([
                profiling_config.get("iteration_multiplexing"),
                self.pc_sampling_only(),
            ]):
                validate_workload(dir_info[0])

        # Ensure analysis output does not overwrite existing files
        if args.output_name:
            if not re.match(r"^[A-Za-z0-9_-]+$", args.output_name):
                console_error(
                    "analysis",
                    "Analysis output file/folder name must "
                    "contain only alphanumeric characters "
                    "or underscores (_), hyphens (-).",
                )

            path_to_check = args.output_name
            if args.output_format in ("txt", "db"):
                path_to_check += f".{args.output_format}"

            if Path(path_to_check).exists():
                console_error(
                    f"Analysis output file/folder {path_to_check} already exists. "
                    "Please choose a different name."
                )

        if profiling_config.get("iteration_multiplexing"):
            console_log(
                "analysis",
                (
                    "Profiling data was collected using iteration multiplexing.\n\t"
                    "Metrics are calculated based on partially available counter data."
                ),
            )

    # ----------------------------------------------------
    # Required methods to be implemented by child classes
    # ----------------------------------------------------
    @abstractmethod
    def pre_processing(self) -> None:
        """Perform initialization prior to analysis."""
        console_debug("analysis", "prepping to do some analysis")
        console_log("analysis", "deriving rocprofiler-compute metrics...")
        args = self.get_args()

        # initalize output file
        if args.output_format == "txt":
            output_filename = f"{self.analyze_output_name()}.txt"
            self._output = open(output_filename, "w+", encoding="utf-8")
            console_warning("analysis", f"Created file: {output_filename}")
        elif args.output_format == "stdout":
            self._output = sys.stdout

        # initalize runs
        self._runs = self.initalize_runs()

        # set filters
        filter_configs = [
            (args.gpu_kernel, "filter_kernel_ids"),
            (args.gpu_id, "filter_gpu_ids"),
            (args.gpu_dispatch_id, "filter_dispatch_ids"),
        ]

        for filter_list, attr_name in filter_configs:
            if not filter_list:
                continue

            # Extend single filter to match all paths
            if len(filter_list) == 1 and len(args.path) > 1:
                filter_list *= len(args.path)

            # Apply filters to workloads
            for path_info, filter_value in zip(args.path, filter_list):
                setattr(self._runs[path_info[0]], attr_name, filter_value)

    @abstractmethod
    def run_analysis(self) -> None:
        """Run analysis."""
        console_debug("analysis", "generating analysis")
