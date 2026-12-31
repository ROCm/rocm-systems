# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

"""Run the ML API trace analysis steps in order for one workload."""

import argparse
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import pandas as pd

from ml_api_tracing.analyze.call_tree import (
    JAX_WORKER_THREADS_NAME,
    UNATTRIBUTED_FOREST_KEY,
    attach_unattributed_dispatches,
    attach_unlocated_trees_by_launcher_thread,
    nest_marker_intervals,
    prune_cpu_only_call_trees,
    record_missing_source_location_errors,
    rollup_node_stats,
    split_unmatched_in_empty_pmap_windows,
    validate_all_markers_nested,
)
from ml_api_tracing.analyze.definitions import CallTreeForest, MlApiTracePair
from ml_api_tracing.analyze.errors import (
    MlApiTraceError,
    UnaccountedKernelError,
    analysis_cli_summary,
    analysis_message,
)
from ml_api_tracing.analyze.operator_patterns import (
    bind_operator_patterns,
    check_backends_traced,
    operator_backend_labels,
    traced_frameworks_from_config,
)
from ml_api_tracing.analyze.pass_matching import (
    apply_parsed_function_columns,
    collapse_matching_markers_across_passes,
    group_marker_pass,
    join_marker_counter_pass,
    unmatched_kernel_rows,
)
from ml_api_tracing.analyze.selection import (
    analyze_dispatch_ids_from_pmc_keys,
    intersect_dispatch_ids,
    intersect_dispatch_ids_by_kernel,
    kernel_ids_from_top,
    select_operators,
)
from ml_api_tracing.analyze.trace_csv import load_ml_api_trace_pairs
from utils import file_io, schema
from utils.logger import console_error, console_log, console_warning, demarcate

ML_API_TRACE_DIAGNOSTICS_NAME = "ml_api_trace_diagnostics.txt"


class MlApiTraceDiagnostics:
    """Write ML API trace issues to the cwd file and print them on the CLI."""

    def __init__(self) -> None:
        self.path = Path.cwd().resolve() / ML_API_TRACE_DIAGNOSTICS_NAME
        self._blocks: List[str] = []
        self._next_id = 0
        self._pending_groups: List[List[MlApiTraceError]] = []
        self._workload_dir = ""
        self._wrote_heading = False

    def start_workload(self, workload_dir: str) -> None:
        """Use workload_dir as the Workload heading for later reports."""
        self._workload_dir = workload_dir
        self._wrote_heading = False

    def clear(self) -> None:
        self.path.unlink(missing_ok=True)

    def _write(self) -> None:
        self.path.write_text("\n\n".join(self._blocks) + "\n", encoding="utf-8")

    def defer_group(self, group: List[MlApiTraceError]) -> None:
        """Hold a warning group until flush_warnings."""
        self._pending_groups.append(group)

    def flush_warnings(self) -> None:
        """Write deferred warning groups in first-seen order."""
        for group in self._pending_groups:
            self.report_group(group, is_fatal=False)
        self._pending_groups = []

    def report(self, error: MlApiTraceError) -> None:
        self.report_group([error], is_fatal=True)

    def report_group(self, group: List[MlApiTraceError], is_fatal: bool) -> None:
        self._next_id += 1
        first = group[0]
        kind = "error" if is_fatal else "warning"
        name = type(first).__name__
        body = "\n".join(analysis_message(error) for error in group)
        indented_body = "\n".join(
            line if line.startswith("\t") else "\t" + line for line in body.splitlines()
        )
        if not self._wrote_heading:
            self._blocks.append(f"Workload: {self._workload_dir}")
            self._wrote_heading = True
        self._blocks.append(f"({self._next_id}) {kind} {name}\n{indented_body}")
        self._write()
        cli_text = (
            f"{name} ({self._next_id}): {analysis_cli_summary(first)}\n"
            f"\tSee {ML_API_TRACE_DIAGNOSTICS_NAME}."
        )
        if is_fatal:
            console_error("analysis", cli_text)
        else:
            console_warning("analysis", cli_text)


@demarcate
def process_ml_api_trace_output(
    workload: schema.Workload,
    workload_dir: str,
    diagnostics: Optional[MlApiTraceDiagnostics] = None,
) -> None:
    """Populate a Workload with the parsed marker rows and the call trees.

    Integrity failures abort analyze; coverage issues are reported as warnings.
    """
    console_log(f"Looking for marker and counter csv files in {workload_dir}")
    if diagnostics is None:
        diagnostics = MlApiTraceDiagnostics()
        diagnostics.clear()
    diagnostics.start_workload(workload_dir)
    try:
        pairs = load_ml_api_trace_pairs(Path(workload_dir))
        if not pairs:
            console_warning(
                "No ROCTX ranges were found. Check that the application opens "
                "ROCTX ranges or runs an ML framework named in '--trace-ml-api'."
            )
            return
        _build_ml_api_call_trees(workload, pairs, diagnostics)
    except MlApiTraceError as error:
        diagnostics.report(error)


def _build_ml_api_call_trees(
    workload: schema.Workload,
    pairs: List[MlApiTracePair],
    diagnostics: MlApiTraceDiagnostics,
) -> None:
    """Match the passes, nest the markers and roll up the kernel stats."""
    joined_passes = [
        join_marker_counter_pass(pair.marker_df, pair.counter_df) for pair in pairs
    ]
    pass_frames = [group_marker_pass(joined) for joined in joined_passes]
    workload.ml_api_trace_df = apply_parsed_function_columns(
        collapse_matching_markers_across_passes(pass_frames)
    )
    forest = nest_marker_intervals(workload.ml_api_trace_df)
    workload.ml_api_call_trees = forest
    _warn_about(forest, attach_unlocated_trees_by_launcher_thread, diagnostics)
    validate_all_markers_nested(workload.ml_api_trace_df, forest)
    prune_cpu_only_call_trees(forest)
    for roots in forest.values():
        for node in roots:
            rollup_node_stats(node)
    _warn_about(forest, record_missing_source_location_errors, diagnostics)
    jax_parts: List[pd.DataFrame] = []
    other_parts: List[pd.DataFrame] = []
    for joined, grouped in zip(joined_passes, pass_frames):
        jax_part, other_part = split_unmatched_in_empty_pmap_windows(
            unmatched_kernel_rows(joined),
            apply_parsed_function_columns(grouped),
        )
        if not jax_part.empty:
            jax_parts.append(jax_part)
        if not other_part.empty:
            other_parts.append(other_part)
    jax_rows = pd.concat(jax_parts, ignore_index=True) if jax_parts else pd.DataFrame()
    other_rows = (
        pd.concat(other_parts, ignore_index=True) if other_parts else pd.DataFrame()
    )
    attach_unattributed_dispatches(forest, other_rows, jax_rows)
    _defer_unattributed_dispatch_warnings(forest, other_rows, jax_rows, diagnostics)
    diagnostics.flush_warnings()


def _defer_unattributed_dispatch_warnings(
    forest: CallTreeForest,
    other_rows: pd.DataFrame,
    jax_rows: pd.DataFrame,
    diagnostics: MlApiTraceDiagnostics,
) -> None:
    """Hold unmatched-kernel warnings from the unattributed tree node."""
    if UNATTRIBUTED_FOREST_KEY not in forest:
        return
    parent = forest[UNATTRIBUTED_FOREST_KEY][0]
    total_ns = 0.0
    for roots in forest.values():
        for root in roots:
            total_ns += root.total_duration_ns
    jax_child = next(
        (child for child in parent.children if child.name == JAX_WORKER_THREADS_NAME),
        None,
    )
    if not jax_rows.empty and jax_child is not None:
        jax_ns = jax_child.total_duration_ns
        percent = 100.0 * jax_ns / total_ns if total_ns > 0 else 0.0
        names = list(dict.fromkeys(str(name) for name in jax_rows["Kernel_Name"]))
        diagnostics.defer_group([
            UnaccountedKernelError(
                len(jax_rows), names, jax_ns, percent, category="jax_worker"
            )
        ])
    if not other_rows.empty:
        other_ns = parent.total_duration_ns
        if jax_child is not None:
            other_ns -= jax_child.total_duration_ns
        percent = 100.0 * other_ns / total_ns if total_ns > 0 else 0.0
        names = list(dict.fromkeys(str(name) for name in other_rows["Kernel_Name"]))
        diagnostics.defer_group([
            UnaccountedKernelError(len(other_rows), names, other_ns, percent)
        ])


def _group_ml_api_issues_by_type(
    issues: List[MlApiTraceError],
) -> List[List[MlApiTraceError]]:
    """Group issues by type in first-seen order, keeping encounter order."""
    groups: List[List[MlApiTraceError]] = []
    index_by_type: Dict[type, int] = {}
    for issue in issues:
        issue_type = type(issue)
        if issue_type not in index_by_type:
            index_by_type[issue_type] = len(groups)
            groups.append([])
        groups[index_by_type[issue_type]].append(issue)
    return groups


def _warn_about(
    forest: CallTreeForest,
    collect_issues: Callable[[CallTreeForest, List[MlApiTraceError]], None],
    diagnostics: MlApiTraceDiagnostics,
) -> None:
    """Run a call_tree step that collects coverage issues for flush_warnings."""
    issues: List[MlApiTraceError] = []
    collect_issues(forest, issues)
    for group in _group_ml_api_issues_by_type(issues):
        diagnostics.defer_group(group)


def validate_operator_trace_options(
    workload_path: str,
    list_operators: Optional[List[str]],
    operator_patterns: Optional[List[str]],
    profiling_config: Dict[str, Any],
) -> Optional[Dict[str, List[str]]]:
    """Bind raw operator patterns to this workload's recorded frameworks.

    Listing takes precedence, including a bare list-all request. Errors name
    the workload path.
    """
    if list_operators is None and operator_patterns is None:
        return None
    traced_frameworks = traced_frameworks_from_config(profiling_config)
    try:
        if list_operators is not None:
            check_backends_traced(list_operators, traced_frameworks)
            return None
        if operator_patterns is not None:
            return bind_operator_patterns(operator_patterns, traced_frameworks)
    except ValueError as error:
        console_error("ml api trace", f"{workload_path}: {error}")
    return None


def apply_operator_filter(workload: schema.Workload, workload_path: str) -> List[Tuple]:
    """Keep only the operators that match workload.operator_patterns.

    Exits with an error when nothing matches or the matches launched no
    dispatches. Returns the PMC keys in their recorded order, each once.
    """
    patterns_by_backend = workload.operator_patterns
    labels = operator_backend_labels(list(patterns_by_backend))
    selected_forest, pmc_group_keys = select_operators(
        workload.ml_api_call_trees, patterns_by_backend
    )
    if not selected_forest:
        pattern_text = ", ".join(
            dict.fromkeys(
                pattern
                for patterns in patterns_by_backend.values()
                for pattern in patterns
            )
        )
        console_error(
            "ml api trace",
            f"{workload_path}: No {labels} operators matched the "
            f"pattern(s): {pattern_text}",
        )
    workload.ml_api_call_trees = selected_forest
    if not pmc_group_keys:
        console_error(
            "ml api trace",
            f"{workload_path}: No {labels} kernel dispatches on the matched operators",
        )
    return pmc_group_keys


def select_operator_dispatches(
    workload: schema.Workload,
    pmc_group_keys: List[Tuple],
    slot_to_id: Dict[Tuple, int],
    backends: List[str],
) -> None:
    """Select the analyze dispatch IDs of the matched operators, within -d."""
    labels = operator_backend_labels(backends)
    try:
        operator_dispatch_ids = analyze_dispatch_ids_from_pmc_keys(
            pmc_group_keys, slot_to_id
        )
    except KeyError as error:
        console_error(
            "ml api trace",
            f"No {labels} analyze dispatch id for pmc group key {error.args[0]}",
        )
        return
    user_dispatch_filter = workload.filter_dispatch_ids
    requested_dispatch_ids, minimum_dispatch_id = _parse_operator_dispatch_filter(
        user_dispatch_filter
    )
    selected_ids = intersect_dispatch_ids(
        operator_dispatch_ids, requested_dispatch_ids, minimum_dispatch_id
    )
    if not selected_ids:
        console_error(
            "ml api trace",
            f"No {labels} dispatches matched the -d filter: {user_dispatch_filter}",
        )
    workload.filter_dispatch_ids = selected_ids
    console_log(
        "ml api trace",
        f"{labels} operator filter selected "
        f"{len(workload.filter_dispatch_ids)} dispatch(es) for metric analysis.",
    )


def apply_sliced_kernel_top(
    workload: schema.Workload,
    kernel_top_df: pd.DataFrame,
    args: argparse.Namespace,
    backends: List[str],
) -> None:
    """Record the kernel ids from the top-kernel table for the operator report.

    If -k is present, restrict workload.filter_dispatch_ids to those kernels.
    """
    labels = operator_backend_labels(backends)
    workload.operator_kernel_ids = kernel_ids_from_top(kernel_top_df)
    if not workload.filter_kernel_ids:
        return
    file_io.validate_kernel_filter_ids(
        workload.filter_kernel_ids, len(kernel_top_df["Kernel_Name"])
    )
    workload.filter_dispatch_ids = intersect_dispatch_ids_by_kernel(
        workload.filter_dispatch_ids,
        workload.raw_pmc,
        kernel_top_df,
        workload.filter_kernel_ids,
    )
    if not workload.filter_dispatch_ids:
        console_error(
            "ml api trace",
            f"No {labels} operators matched the -k filter: {args.gpu_kernel}",
        )


def _parse_operator_dispatch_filter(
    dispatch_filter: Optional[List[Union[str, int]]],
) -> Tuple[Optional[List[int]], Optional[int]]:
    """Interpret the existing explicit-ID or greater-than dispatch grammar."""
    if not dispatch_filter:
        return None, None
    first_filter = str(dispatch_filter[0]).strip()
    if first_filter.startswith(">"):
        return None, int(first_filter[1:].strip())
    return [int(value) for value in dispatch_filter], None
