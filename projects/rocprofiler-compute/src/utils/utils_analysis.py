# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

import re
from collections import ChainMap
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import numpy as np
import pandas as pd

from utils import csv_compression, metric_views, schema
from utils.inject_roctx.constants import (
    KNOWN_ML_API_BACKENDS,
    OPERATOR_BACKENDS,
    USER_REGION_BACKEND,
)
from utils.logger import (
    console_debug,
    console_error,
    console_log,
    console_warning,
    demarcate,
)
from utils.ml_api_trace_errors import (
    KernelSequenceLengthMismatchError,
    LauncherThreadNotFoundError,
    MarkerNotNestedError,
    MissingSourceLocationError,
    MlApiTraceError,
    OverlappingMarkerRangeError,
    PassMarkerMismatchError,
    UnaccountedKernelError,
    UncorrelatedLauncherIntervalError,
)
from utils.utils_common import (
    NATIVE_AGENTS_PREFIX,
    NATIVE_COUNTERS_PREFIX,
    NATIVE_DISPATCH_PREFIX,
    NATIVE_KERNEL_SYMBOLS_PREFIX,
)
from utils.utils_counter_defs import UNIT_COUNTER

NS_TO_MS = 1.0 / 1_000_000.0

# Canonical column-name preference order for Percent of Peak lookups
VALUE_COL_PREFERENCE: tuple[str, ...] = ("Avg", "Value")
PEAK_COL_PREFERENCE: tuple[str, ...] = ("Peak", "Peak (Empirical)")

# The long counter frame both lanes hand to process_rocpd_csv, in the column
# order of results_*.csv.
COUNTER_RESULTS_COLUMNS: List[str] = [
    "GPU_ID",
    "GUID",
    "Correlation_Id",
    "Dispatch_ID",
    "Grid_Size",
    "Workgroup_Size",
    "LDS_Per_Workgroup",
    "Scratch_Per_Workitem",
    "Arch_VGPR",
    "Accum_VGPR",
    "SGPR",
    "Kernel_Name",
    "Start_Timestamp",
    "End_Timestamp",
    "Kernel_ID",
    "Counter_Name",
    "Counter_Value",
]

_NATIVE_ARTIFACT_RE = re.compile(
    rf"^(?P<kind>{NATIVE_COUNTERS_PREFIX}|{NATIVE_DISPATCH_PREFIX}"
    rf"|{NATIVE_KERNEL_SYMBOLS_PREFIX}|{NATIVE_AGENTS_PREFIX})"
    rf"_(?P<fbase>.+)_(?P<pid>\d+)\.csv\.gz$"
)

# Native CSV column names mapped to their results_*.csv names.
_NATIVE_TO_RESULTS_COLUMNS = {
    "gpu_id": "GPU_ID",
    "correlation_id": "Correlation_Id",
    "grid_size": "Grid_Size",
    "workgroup_size": "Workgroup_Size",
    "lds_per_workgroup": "LDS_Per_Workgroup",
    "scratch_per_workitem": "Scratch_Per_Workitem",
    "arch_vgpr": "Arch_VGPR",
    "accum_vgpr": "Accum_VGPR",
    "sgpr": "SGPR",
    "kernel_name": "Kernel_Name",
    "start_timestamp": "Start_Timestamp",
    "end_timestamp": "End_Timestamp",
    "counter_name": "Counter_Name",
    "counter_value": "Counter_Value",
}

# The keys profile mode numbers results_*.csv dispatches and kernels by.
_DISPATCH_ID_KEYS = [
    "PID",
    "Kernel_Name",
    "Grid_Size",
    "Workgroup_Size",
    "LDS_Per_Workgroup",
    "Start_Timestamp",
    "End_Timestamp",
]
_KERNEL_ID_KEYS = ["Kernel_Name", "Grid_Size", "Workgroup_Size", "LDS_Per_Workgroup"]
# process_rocpd_csv merges the passes of one dispatch on these keys.
_MERGE_KEYS = ["Dispatch_ID", *_KERNEL_ID_KEYS]
ARGS_DISPLAY_MAX_ITEMS = 8
ARGS_DISPLAY_MAX_CHARS = 160
ARGS_DISPLAY_MAX_VARIANTS = 5
_STACKED_MARKER_WIRE = re.compile(r":#\d+@")
_FATAL_ML_API_TRACE_ERRORS = (
    KernelSequenceLengthMismatchError,
    MarkerNotNestedError,
    OverlappingMarkerRangeError,
    PassMarkerMismatchError,
)
_REQUIRED_MARKER_COLUMNS = (
    "Function",
    "Thread_Id",
    "Correlation_ID",
    "GUID",
    "Start_Timestamp",
    "End_Timestamp",
)
_REQUIRED_COUNTER_COLUMNS = (
    "Correlation_ID",
    "GUID",
    "Dispatch_ID",
    "Kernel_Name",
    "Grid_Size",
    "Workgroup_Size",
    "LDS_Per_Workgroup",
    "Start_Timestamp",
    "End_Timestamp",
)
_MARKER_DISPATCH_JOIN_KEYS = ("Correlation_ID", "GUID")
_PASS_DROP_COLUMNS = (
    "Correlation_ID",
    "GUID",
    "stitch_key",
    "function_ordinal",
    "_pass_id",
    "_marker_order",
)
_COLLAPSED_MARKER_COLUMNS = (
    "Function",
    "Thread_Id",
    "Start_Timestamp",
    "End_Timestamp",
    "Kernel_Names",
    "Kernel_Start_Timestamps",
    "Kernel_End_Timestamps",
    "Kernel_Pmc_Group_Keys",
)


def get_bw_scale_and_unit(value: float) -> tuple[float, str]:
    """Return the divisor and suffix for a bandwidth value in Bytes/s."""
    if value >= 1e12:
        return 1e12, "TB/s"
    if value >= 1e9:
        return 1e9, "GB/s"
    if value >= 1e6:
        return 1e6, "MB/s"
    if value >= 1e3:
        return 1e3, "KB/s"
    return 1.0, "B/s"


@dataclass
class KernelStats:
    """Aggregated kernel launch stats for one kernel name.

    min_duration_ns and max_duration_ns are None until a dispatch with a
    non-zero duration is observed. pmc_group_keys holds one
    process_rocpd_csv group key per launch of this name.
    """

    launches: int = 0
    total_duration_ns: float = 0.0
    min_duration_ns: Optional[float] = None
    max_duration_ns: Optional[float] = None
    kernel_id: Optional[int] = None
    pmc_group_keys: list[tuple] = field(default_factory=list)


@dataclass
class CallTreeNode:
    """A node in the operator call tree.

    children is the list of child operator nodes. file_name, line_number,
    backend, start_timestamp, end_timestamp, thread_id, and
    launcher_thread_id are optional fields copied from a marker row when set.
    invocation_ids stores marker-start strings for this node. args_invocations
    maps each distinct operator-argument blob to the invocation ids that used
    it.

    Inclusive over this node plus all descendants:
      kernel_launches, total_duration_ms, min/max/mean dispatch stats.
    """

    name: str
    children: list["CallTreeNode"] = field(default_factory=list)
    kernels: dict[str, KernelStats] = field(default_factory=dict)
    kernel_launches: int = 0
    total_duration_ms: float = 0.0
    invocation_ids: set[str] = field(default_factory=set)
    args_invocations: dict[str, set[str]] = field(default_factory=dict)
    min_dispatch_ns: Optional[float] = None
    max_dispatch_ns: Optional[float] = None
    mean_dispatch_ns: Optional[float] = None
    file_name: Optional[str] = None
    line_number: Optional[int] = None
    backend: Optional[str] = None
    start_timestamp: Optional[float] = None
    end_timestamp: Optional[float] = None
    thread_id: Optional[str] = None
    launcher_thread_id: Optional[str] = None

    @property
    def call_count(self) -> int:
        return len(self.invocation_ids)

    @property
    def args_variants(self) -> list[tuple[str, int]]:
        """Distinct operator-argument blobs with call counts, most frequent first."""
        return sorted(
            (
                (args_blob, len(recorded_invocation_ids))
                for args_blob, recorded_invocation_ids in self.args_invocations.items()
            ),
            key=lambda variant: (-variant[1], variant[0]),
        )


@dataclass
class NodeRollup:
    """Inclusive subtree aggregate returned by rollup_node_stats."""

    launches: int
    total_duration_ns: float
    min_dispatch_ns: Optional[float]
    max_dispatch_ns: Optional[float]


@dataclass(frozen=True)
class NativeArtifacts:
    """The four CSVs one process wrote for one counter set."""

    fbase: str
    pid: int
    counters: Path
    dispatch: Path
    kernel_symbols: Path
    agents: Path


def simplify_kernel_name(full_kernel_name: str) -> str:
    """Simplify a kernel name for display by stripping templates and namespaces.

    Strips ``void`` prefix, template parameters, and namespace qualifiers so
    that e.g. ``void at::native::vectorized_elementwise_kernel<4, ...>``
    becomes ``vectorized_elementwise_kernel``.
    """
    name = full_kernel_name.strip()
    if name.startswith("void "):
        name = name[5:]

    if "<" in name:
        main_part = name.split("<")[0]
    elif "(" in name:
        main_part = name.split("(")[0]
    else:
        main_part = name

    if "::" in main_part:
        function_name = main_part.split("::")[-1].strip()
        return function_name if function_name else name.strip()

    return main_part.strip()


def rollup_node_stats(node: CallTreeNode) -> NodeRollup:
    """Bottom-up rollup over this node and all descendants.

    Sets inclusive fields on node: kernel_launches, total_duration_ms,
    min_dispatch_ns, max_dispatch_ns, mean_dispatch_ns.

    Subtrees with no non-zero-duration dispatch leave min/max/mean as None so
    callers can render N/A rather than a misleading 0.
    """
    launches = 0
    total_duration_ns = 0.0
    mins: list[float] = []
    maxes: list[float] = []

    for stats in node.kernels.values():
        launches += stats.launches
        total_duration_ns += stats.total_duration_ns
        if stats.min_duration_ns is not None:
            mins.append(stats.min_duration_ns)
        if stats.max_duration_ns is not None:
            maxes.append(stats.max_duration_ns)

    for child in node.children:
        child_rollup = rollup_node_stats(child)
        launches += child_rollup.launches
        total_duration_ns += child_rollup.total_duration_ns
        if child_rollup.min_dispatch_ns is not None:
            mins.append(child_rollup.min_dispatch_ns)
        if child_rollup.max_dispatch_ns is not None:
            maxes.append(child_rollup.max_dispatch_ns)

    node.kernel_launches = launches
    node.total_duration_ms = total_duration_ns * NS_TO_MS
    node.min_dispatch_ns = min(mins, default=None)
    node.max_dispatch_ns = max(maxes, default=None)
    node.mean_dispatch_ns = total_duration_ns / launches if launches > 0 else None

    return NodeRollup(
        launches=launches,
        total_duration_ns=total_duration_ns,
        min_dispatch_ns=node.min_dispatch_ns,
        max_dispatch_ns=node.max_dispatch_ns,
    )


def iter_call_tree_paths(
    nodes: List[CallTreeNode], parent_path: Tuple[str, ...] = ()
) -> Iterator[Tuple[CallTreeNode, Tuple[str, ...]]]:
    """Yield each node depth-first with its operator path from the root."""
    for node in nodes:
        path = parent_path + (node.name,)
        yield node, path
        yield from iter_call_tree_paths(node.children, path)


def decode_marker_name(name: str) -> str:
    """Decode a percent-encoded marker segment ('%2F' -> '/', '%25' -> '%')."""
    return name.replace("%2F", "/").replace("%25", "%")


def decode_marker_args(args: str) -> str:
    """Decode percent-encoded argument text back to '|', ';', CR, LF, and '%'."""
    return (
        args
        .replace("%7C", "|")
        .replace("%3B", ";")
        .replace("%0D", "\r")
        .replace("%0A", "\n")
        .replace("%25", "%")
    )


def split_operator_args(args_blob: str) -> list[str]:
    """Split a parenthesized operator-args blob into top-level argument tokens."""
    args_text = args_blob.strip()
    if args_text.startswith("(") and args_text.endswith(")"):
        args_text = args_text[1:-1]
    args_text = args_text.strip()
    if not args_text:
        return []

    tokens: list[str] = []
    token_chars: list[str] = []
    depth = 0
    quote_char: Optional[str] = None
    escaped = False
    for char in args_text:
        if quote_char is not None:
            token_chars.append(char)
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == quote_char:
                quote_char = None
        elif char in "'\"":
            quote_char = char
            token_chars.append(char)
        elif char in "([{":
            depth += 1
            token_chars.append(char)
        elif char in ")]}":
            depth = max(depth - 1, 0)
            token_chars.append(char)
        elif char == "," and depth == 0:
            tokens.append("".join(token_chars).strip())
            token_chars = []
        else:
            token_chars.append(char)
    tokens.append("".join(token_chars).strip())
    return [token for token in tokens if token]


def format_operator_args(
    args_blob: str,
    max_items: int = ARGS_DISPLAY_MAX_ITEMS,
    max_chars: int = ARGS_DISPLAY_MAX_CHARS,
) -> str:
    """Render an operator-args blob, truncated to max_items and max_chars."""
    tokens = split_operator_args(args_blob)
    if not tokens:
        return ""

    shown_tokens = tokens[:max_items]
    if len(tokens) > max_items:
        shown_tokens.append("...")
    formatted_args = "(" + ", ".join(shown_tokens) + ")"
    if len(formatted_args) > max_chars:
        kept_length = max(max_chars - 4, 0)
        formatted_args = (formatted_args[:kept_length].rstrip() + "...)")[:max_chars]
    return formatted_args


def _split_name_and_location(first_token: str) -> tuple[str, str, Optional[int]]:
    """Split `{name}:{location}` from the right into name, file, and line."""
    if first_token.endswith(":n/a"):
        return first_token[: -len(":n/a")], "", None
    parts = first_token.rsplit(":", 2)
    if len(parts) == 3:
        operator_name, file_part, line_part = parts
        if file_part and line_part.isdigit():
            return operator_name, Path(file_part).name, int(line_part)
    return first_token, "", None


def parse_marker_function(function_value: object) -> dict[str, Any]:
    """Parse one Function cell into operator, location, backend, ltid, and args."""
    if function_value is None or (
        isinstance(function_value, float) and pd.isna(function_value)
    ):
        raw = ""
    else:
        raw = str(function_value)
    tokens = raw.split("|") if raw else [""]
    first_token = tokens[0]
    operator_name, file_name, line_number = _split_name_and_location(first_token)
    parsed_keys = {
        "ltid": "n/a",
        "args": "n/a",
    }
    backend = USER_REGION_BACKEND
    for token in tokens[1:]:
        if token in KNOWN_ML_API_BACKENDS:
            backend = token
            continue
        if "=" not in token:
            continue
        key, value = token.split("=", 1)
        if key == "args":
            parsed_keys["args"] = decode_marker_args(value)
        elif key in parsed_keys:
            parsed_keys[key] = value
    launcher_thread_id = ""
    if parsed_keys["ltid"] not in ("", "n/a"):
        launcher_thread_id = parsed_keys["ltid"]
    return {
        "Operator_Name": decode_marker_name(operator_name),
        "File_Name": file_name,
        "Line_Number": line_number,
        "Backend": backend,
        "launcher_thread_id": launcher_thread_id,
        "args": parsed_keys["args"],
    }


def _stacked_marker_function_cell(function_value: object) -> Optional[str]:
    """Return the raw cell when it uses legacy stacked wire, else None."""
    if function_value is None or (
        isinstance(function_value, float) and pd.isna(function_value)
    ):
        return None
    raw = str(function_value)
    first_token = raw.split("|", 1)[0] if raw else ""
    if _STACKED_MARKER_WIRE.search(first_token):
        return raw
    return None


def _apply_parsed_function_columns(trace_df: pd.DataFrame) -> pd.DataFrame:
    """Add parse_marker_function columns, keeping Function and Thread_Id."""
    if trace_df.empty:
        return trace_df
    for function_value in trace_df["Function"]:
        stacked_cell = _stacked_marker_function_cell(function_value)
        if stacked_cell is not None:
            console_error(
                "analysis",
                f"Stacked marker wire is not supported: {stacked_cell}",
            )
    parsed_rows = trace_df["Function"].map(parse_marker_function)
    parsed_df = pd.DataFrame(list(parsed_rows), index=trace_df.index)
    return pd.concat([trace_df, parsed_df], axis=1)


def _optional_marker_file_name(value: object) -> Optional[str]:
    if value is None or value == "" or pd.isna(value):
        return None
    return str(value)


def _optional_marker_line_number(value: object) -> Optional[int]:
    if value is None or value == "" or pd.isna(value):
        return None
    return int(value)


def _optional_launcher_thread_id(value: object) -> Optional[str]:
    if value is None or value == "" or pd.isna(value):
        return None
    text = str(value)
    if text == "n/a":
        return None
    return text


def _optional_operator_args_blob(value: object) -> str:
    """Return the operator-args blob, or empty when none were recorded."""
    if value is None or value == "" or pd.isna(value):
        return ""
    args_text = str(value).strip()
    if args_text in ("n/a", "()"):
        return ""
    if not split_operator_args(args_text):
        return ""
    return args_text


def _record_operator_args(
    node: CallTreeNode, args_value: object, invocation_id: str
) -> None:
    """Record the operator-args blob on node for this invocation."""
    args_blob = _optional_operator_args_blob(args_value)
    if not args_blob:
        return
    node.args_invocations.setdefault(args_blob, set()).add(invocation_id)


def _sequence_from_cell(value: object) -> list[object]:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return []
    if isinstance(value, (str, bytes)):
        return [value]
    if isinstance(value, np.ndarray):
        converted = value.tolist()
        return converted if isinstance(converted, list) else [converted]
    if isinstance(value, Sequence):
        return list(value)
    return [value]


def _kernel_stats_from_marker_row(
    row: object,
    errors: Optional[list[MlApiTraceError]] = None,
) -> dict[str, KernelStats]:
    kernel_names = _sequence_from_cell(getattr(row, "Kernel_Names", []))
    kernel_starts = _sequence_from_cell(getattr(row, "Kernel_Start_Timestamps", []))
    kernel_ends = _sequence_from_cell(getattr(row, "Kernel_End_Timestamps", []))
    pmc_group_keys = _sequence_from_cell(getattr(row, "Kernel_Pmc_Group_Keys", []))
    if not (
        len(kernel_names)
        == len(kernel_starts)
        == len(kernel_ends)
        == len(pmc_group_keys)
    ):
        _record_ml_api_trace_error(
            errors,
            KernelSequenceLengthMismatchError(
                operator_name=str(getattr(row, "Operator_Name", "")),
                name_count=len(kernel_names),
                start_count=len(kernel_starts),
                end_count=len(kernel_ends),
            ),
        )
        return {}
    kernels: dict[str, KernelStats] = {}
    for kernel_name, kernel_start, kernel_end, pmc_group_key in zip(
        kernel_names, kernel_starts, kernel_ends, pmc_group_keys
    ):
        duration_ns = 0.0
        try:
            duration_ns = float(kernel_end) - float(kernel_start)
        except (TypeError, ValueError):
            duration_ns = 0.0
        name = str(kernel_name)
        if name not in kernels:
            kernels[name] = KernelStats()
        stats = kernels[name]
        stats.launches += 1
        stats.total_duration_ns += duration_ns
        stats.pmc_group_keys.append(tuple(pmc_group_key))
        if duration_ns > 0:
            if stats.min_duration_ns is None or duration_ns < stats.min_duration_ns:
                stats.min_duration_ns = duration_ns
            if stats.max_duration_ns is None or duration_ns > stats.max_duration_ns:
                stats.max_duration_ns = duration_ns
    return kernels


def _call_tree_node_from_marker_row(
    row: object,
    errors: Optional[list[MlApiTraceError]] = None,
) -> CallTreeNode:
    backend_value = getattr(row, "Backend", None)
    if backend_value is None or (
        isinstance(backend_value, float) and pd.isna(backend_value)
    ):
        backend = None
    else:
        backend = str(backend_value)
    node = CallTreeNode(
        name=str(row.Operator_Name),
        kernels=_kernel_stats_from_marker_row(row, errors),
        file_name=_optional_marker_file_name(getattr(row, "File_Name", "")),
        line_number=_optional_marker_line_number(getattr(row, "Line_Number", "")),
        backend=backend,
        start_timestamp=float(row.Start_Timestamp),
        end_timestamp=float(row.End_Timestamp),
        thread_id=str(getattr(row, "Thread_Id", "")),
        launcher_thread_id=_optional_launcher_thread_id(
            getattr(row, "launcher_thread_id", "")
        ),
    )
    invocation_id = str(row.Start_Timestamp)
    node.invocation_ids.add(invocation_id)
    _record_operator_args(node, getattr(row, "args", ""), invocation_id)
    return node


def _record_ml_api_trace_error(
    errors: Optional[list[MlApiTraceError]], err: MlApiTraceError
) -> None:
    """Append err to errors when collecting.

    With no collector, integrity errors are raised so analyze can exit; coverage
    issues (unmatched kernels, attach/location) are warned and the forest
    continues.
    """
    if errors is not None:
        errors.append(err)
        return
    if isinstance(err, _FATAL_ML_API_TRACE_ERRORS):
        raise err
    console_warning("analysis", str(err))


def _record_overlapping_marker(
    errors: Optional[list[MlApiTraceError]],
    skipped_keys: Optional[set[tuple[str, str]]],
    thread_key: str,
    parent: tuple[CallTreeNode, float, float],
    row: object,
    start: float,
    end: float,
) -> None:
    """Record an overlapping range and add its skip key when collecting skips."""
    parent_node, parent_start, parent_end = parent
    _record_ml_api_trace_error(
        errors,
        OverlappingMarkerRangeError(
            thread_id=thread_key,
            first_name=parent_node.name,
            first_start=parent_start,
            first_end=parent_end,
            second_name=str(row.Operator_Name),
            second_start=start,
            second_end=end,
        ),
    )
    if skipped_keys is not None:
        skipped_keys.add((thread_key, str(row.Start_Timestamp)))


def nest_marker_intervals(
    trace_df: pd.DataFrame,
    errors: Optional[list[MlApiTraceError]] = None,
    skipped_keys: Optional[set[tuple[str, str]]] = None,
) -> dict[str, list[CallTreeNode]]:
    """Nest marker intervals per Thread_Id using timestamp containment.

    Rows are sorted by thread, start time, and descending end time so
    parents are visited before children. The input frame is not mutated.
    Overlapping rows are skipped and recorded in skipped_keys so later nest
    validation does not report them again.
    """
    forest: dict[str, list[CallTreeNode]] = {}
    if trace_df.empty:
        return forest
    ordered = trace_df.sort_values(
        by=["Thread_Id", "Start_Timestamp", "End_Timestamp"],
        ascending=[True, True, False],
        kind="mergesort",
    )
    for thread_id, group in ordered.groupby("Thread_Id", sort=False):
        roots: list[CallTreeNode] = []
        open_ranges: list[tuple[CallTreeNode, float, float]] = []
        thread_key = str(thread_id)
        for row in group.itertuples(index=False):
            start = float(row.Start_Timestamp)
            end = float(row.End_Timestamp)
            while open_ranges and open_ranges[-1][2] <= start:
                open_ranges.pop()
            if open_ranges and end > open_ranges[-1][2]:
                _record_overlapping_marker(
                    errors,
                    skipped_keys,
                    thread_key,
                    open_ranges[-1],
                    row,
                    start,
                    end,
                )
                continue
            node = _call_tree_node_from_marker_row(row, errors)
            if open_ranges:
                open_ranges[-1][0].children.append(node)
            else:
                roots.append(node)
            open_ranges.append((node, start, end))
        forest[thread_key] = roots
    return forest


def _launcher_thread_id_from_tree(node: CallTreeNode) -> Optional[str]:
    if node.launcher_thread_id is not None:
        return node.launcher_thread_id
    for child in node.children:
        found = _launcher_thread_id_from_tree(child)
        if found is not None:
            return found
    return None


def _interval_contains(node: CallTreeNode, start: float, end: float) -> bool:
    if node.start_timestamp is None or node.end_timestamp is None:
        return False
    return node.start_timestamp <= start and end <= node.end_timestamp


def _deepest_containing_node(
    nodes: list[CallTreeNode], start: float, end: float
) -> Optional[CallTreeNode]:
    for node in nodes:
        if not _interval_contains(node, start, end):
            continue
        nested = _deepest_containing_node(node.children, start, end)
        return nested if nested is not None else node
    return None


def attach_unlocated_trees_by_launcher_thread(
    forest: dict[str, list[CallTreeNode]],
    errors: Optional[list[MlApiTraceError]] = None,
) -> None:
    """Stack torch/triton trees with no source onto the autograd launcher thread.

    Roots that cannot be placed stay in the forest. Placement issues are
    coverage warnings, not fatal.
    """
    pending: list[tuple[str, CallTreeNode]] = []
    for thread_id, roots in forest.items():
        for root in roots:
            if root.file_name is not None:
                continue
            if root.backend not in KNOWN_ML_API_BACKENDS:
                continue
            pending.append((thread_id, root))
    for thread_id, root in pending:
        start = float(root.start_timestamp or 0.0)
        end = float(root.end_timestamp or 0.0)
        launcher_thread_id = _launcher_thread_id_from_tree(root)
        if launcher_thread_id is None:
            continue
        launcher_key = str(launcher_thread_id)
        if launcher_key not in forest:
            _record_ml_api_trace_error(
                errors,
                LauncherThreadNotFoundError(
                    operator_name=root.name,
                    thread_id=thread_id,
                    start_timestamp=start,
                    launcher_thread_id=launcher_key,
                ),
            )
            continue
        dest_roots = [node for node in forest[launcher_key] if node is not root]
        parent = _deepest_containing_node(dest_roots, start, end)
        if parent is None:
            _record_ml_api_trace_error(
                errors,
                UncorrelatedLauncherIntervalError(
                    operator_name=root.name,
                    thread_id=thread_id,
                    start_timestamp=start,
                    end_timestamp=end,
                    launcher_thread_id=launcher_key,
                ),
            )
            continue
        parent.children.append(root)
        forest[thread_id] = [node for node in forest[thread_id] if node is not root]
    for thread_id in [tid for tid, roots in forest.items() if not roots]:
        del forest[thread_id]


def _prune_cpu_only_call_tree_node(node: CallTreeNode) -> bool:
    """Drop CPU-only children. True if this node has kernel work."""
    node.children = [
        child for child in node.children if _prune_cpu_only_call_tree_node(child)
    ]
    return bool(node.kernels) or bool(node.children)


def _prune_cpu_only_call_trees(forest: dict[str, list[CallTreeNode]]) -> None:
    """Drop subtrees with no kernel dispatches."""
    for thread_id, roots in list(forest.items()):
        kept_roots = [root for root in roots if _prune_cpu_only_call_tree_node(root)]
        if kept_roots:
            forest[thread_id] = kept_roots
            continue
        del forest[thread_id]


def _record_missing_source_location_errors(
    forest: dict[str, list[CallTreeNode]],
    errors: Optional[list[MlApiTraceError]] = None,
) -> None:
    """Record unlocated roots in KNOWN_ML_API_BACKENDS with no launcher thread."""
    for thread_id, roots in forest.items():
        for root in roots:
            if root.file_name is not None:
                continue
            if root.backend not in KNOWN_ML_API_BACKENDS:
                continue
            if root.launcher_thread_id is not None:
                continue
            _record_ml_api_trace_error(
                errors,
                MissingSourceLocationError(
                    operator_name=root.name,
                    thread_id=thread_id,
                    start_timestamp=float(root.start_timestamp or 0.0),
                ),
            )


def _nested_invocation_keys(
    forest: dict[str, list[CallTreeNode]],
) -> set[tuple[str, str]]:
    """Return (Thread_Id, marker-start) pairs present in the forest."""
    return {
        (node.thread_id or "", invocation_id)
        for roots in forest.values()
        for node, _path in iter_call_tree_paths(roots)
        for invocation_id in node.invocation_ids
    }


def _validate_all_markers_nested(
    trace_df: pd.DataFrame,
    forest: dict[str, list[CallTreeNode]],
    errors: Optional[list[MlApiTraceError]] = None,
    skipped_keys: Optional[set[tuple[str, str]]] = None,
) -> None:
    """Record consolidated marker rows missing from the nested forest."""
    if trace_df.empty:
        return
    nested_keys = _nested_invocation_keys(forest)
    ignored_keys = skipped_keys or set()
    for row in trace_df.itertuples(index=False):
        thread_id = str(row.Thread_Id)
        start_key = str(row.Start_Timestamp)
        if (thread_id, start_key) in ignored_keys:
            continue
        if (thread_id, start_key) not in nested_keys:
            _record_ml_api_trace_error(
                errors,
                MarkerNotNestedError(
                    operator_name=str(row.Operator_Name),
                    thread_id=thread_id,
                    start_timestamp=float(row.Start_Timestamp),
                ),
            )


def clone_call_tree_node(node: CallTreeNode) -> CallTreeNode:
    """Copy a call-tree node's payload; children start empty.

    Kernel stats, invocation ids, and argument variants are new objects.
    Callers attach already-copied children after the clone.
    """
    copied = CallTreeNode(
        name=node.name,
        kernels={
            kernel_name: KernelStats(
                launches=stats.launches,
                total_duration_ns=stats.total_duration_ns,
                min_duration_ns=stats.min_duration_ns,
                max_duration_ns=stats.max_duration_ns,
                kernel_id=stats.kernel_id,
                pmc_group_keys=list(stats.pmc_group_keys),
            )
            for kernel_name, stats in node.kernels.items()
        },
        kernel_launches=node.kernel_launches,
        total_duration_ms=node.total_duration_ms,
        min_dispatch_ns=node.min_dispatch_ns,
        max_dispatch_ns=node.max_dispatch_ns,
        mean_dispatch_ns=node.mean_dispatch_ns,
        file_name=node.file_name,
        line_number=node.line_number,
        backend=node.backend,
        start_timestamp=node.start_timestamp,
        end_timestamp=node.end_timestamp,
        thread_id=node.thread_id,
        launcher_thread_id=node.launcher_thread_id,
    )
    copied.invocation_ids = set(node.invocation_ids)
    copied.args_invocations = {
        args_blob: set(recorded_invocation_ids)
        for args_blob, recorded_invocation_ids in node.args_invocations.items()
    }
    return copied


def _subtree_shape_key(node: CallTreeNode) -> tuple:
    line_number = "" if node.line_number is None else str(node.line_number)
    child_keys = tuple(sorted(_subtree_shape_key(child) for child in node.children))
    kernel_names = tuple(sorted(node.kernels))
    return (
        node.name,
        node.file_name or "",
        line_number,
        node.backend or "",
        kernel_names,
        child_keys,
    )


def _add_kernel_stats(
    destination: dict[str, KernelStats], name: str, stats: KernelStats
) -> None:
    existing = destination.get(name)
    if existing is None:
        destination[name] = KernelStats(
            launches=stats.launches,
            total_duration_ns=stats.total_duration_ns,
            min_duration_ns=stats.min_duration_ns,
            max_duration_ns=stats.max_duration_ns,
            kernel_id=stats.kernel_id,
            pmc_group_keys=list(stats.pmc_group_keys),
        )
        return
    mins = [
        duration
        for duration in (existing.min_duration_ns, stats.min_duration_ns)
        if duration is not None
    ]
    maxes = [
        duration
        for duration in (existing.max_duration_ns, stats.max_duration_ns)
        if duration is not None
    ]
    existing.launches += stats.launches
    existing.total_duration_ns += stats.total_duration_ns
    existing.min_duration_ns = min(mins) if mins else None
    existing.max_duration_ns = max(maxes) if maxes else None
    if existing.kernel_id is None:
        existing.kernel_id = stats.kernel_id
    existing.pmc_group_keys.extend(stats.pmc_group_keys)


def _merge_args_invocations(
    destination: dict[str, set[str]], source: dict[str, set[str]]
) -> None:
    for args_blob, recorded_invocation_ids in source.items():
        destination.setdefault(args_blob, set()).update(recorded_invocation_ids)


def _merge_identical_sibling_group(group: list[CallTreeNode]) -> CallTreeNode:
    first = group[0]
    kernels: dict[str, KernelStats] = {}
    for node in group:
        for kernel_name, stats in node.kernels.items():
            _add_kernel_stats(kernels, kernel_name, stats)
    merged = CallTreeNode(
        name=first.name,
        children=fold_identical_sibling_subtrees([
            child for node in group for child in node.children
        ]),
        kernels=kernels,
        file_name=first.file_name,
        line_number=first.line_number,
        backend=first.backend,
        thread_id=first.thread_id,
        launcher_thread_id=first.launcher_thread_id,
    )
    for node in group:
        merged.invocation_ids.update(node.invocation_ids)
        _merge_args_invocations(merged.args_invocations, node.args_invocations)
    rollup_node_stats(merged)
    return merged


def fold_identical_sibling_subtrees(
    nodes: list[CallTreeNode],
) -> list[CallTreeNode]:
    """Merge siblings that share operator, kernel names, and child shape.

    Returns new nodes sorted by total GPU duration. Does not mutate nodes.
    """
    if not nodes:
        return []
    groups: dict[tuple, list[CallTreeNode]] = {}
    for node in nodes:
        groups.setdefault(_subtree_shape_key(node), []).append(node)
    folded = [_merge_identical_sibling_group(group) for group in groups.values()]
    folded.sort(key=lambda node: node.total_duration_ms, reverse=True)
    return folded


def _clone_operator_subtree(node: CallTreeNode) -> CallTreeNode:
    """Copy a node and every descendant, keeping kernels on each."""
    copied_node = clone_call_tree_node(node)
    copied_node.children = [_clone_operator_subtree(child) for child in node.children]
    return copied_node


def _copy_scoped_operator_node(
    node: CallTreeNode,
    matched_node_ids: set[int],
    inherited_backends: set[str],
) -> Optional[CallTreeNode]:
    """Copy one node, keeping match kernels and in-scope descendant kernels."""
    node_is_match = id(node) in matched_node_ids
    # A matched user region keeps everything inside it.
    if node_is_match and node.backend == USER_REGION_BACKEND:
        copied_region = _clone_operator_subtree(node)
        rollup_node_stats(copied_region)
        return copied_region
    descendant_backends = inherited_backends
    if node_is_match and node.backend is not None:
        descendant_backends = set(inherited_backends)
        descendant_backends.add(node.backend)
    kept_children: list[CallTreeNode] = []
    for child in node.children:
        copied_child = _copy_scoped_operator_node(
            child,
            matched_node_ids,
            descendant_backends,
        )
        if copied_child is not None:
            kept_children.append(copied_child)
    backend_in_scope = node.backend is not None and node.backend in inherited_backends
    keep_kernels = node_is_match or backend_in_scope
    if not keep_kernels and not kept_children:
        return None
    copied_node = clone_call_tree_node(node)
    copied_node.children = kept_children
    if not keep_kernels:
        copied_node.kernels = {}
    rollup_node_stats(copied_node)
    return copied_node


def copy_matched_operator_subtree(
    forest: dict[str, list[CallTreeNode]],
    matched_nodes: list[CallTreeNode],
) -> dict[str, list[CallTreeNode]]:
    """Copy matches, in-scope descendants, and ancestors needed to reach them."""
    matched_node_ids = {id(node) for node in matched_nodes}
    subtree: dict[str, list[CallTreeNode]] = {}
    for thread_id, roots in forest.items():
        kept_roots: list[CallTreeNode] = []
        for root in roots:
            copied_root = _copy_scoped_operator_node(root, matched_node_ids, set())
            if copied_root is not None:
                kept_roots.append(copied_root)
        if kept_roots:
            subtree[thread_id] = kept_roots
    return subtree


def filter_forest_by_backends(
    forest: dict[str, list[CallTreeNode]],
    backends: list[str],
) -> dict[str, list[CallTreeNode]]:
    """Copy the call trees, keeping the nodes of the given backends.

    No backends keeps every node. Other nodes stay only as parents on the way
    to a kept node, without kernels of their own.
    """
    if not backends:
        return forest
    backend_nodes = [
        node
        for roots in forest.values()
        for node, _path in iter_call_tree_paths(roots)
        if node.backend in backends
    ]
    return copy_matched_operator_subtree(forest, backend_nodes)


def traced_frameworks_from_config(profiling_config: dict[str, Any]) -> list[str]:
    """Return the frameworks that --trace-ml-api traced, from profiling_config.yaml."""
    return list(profiling_config.get("trace_ml_api") or [])


def check_backends_traced(backends: list[str], traced_frameworks: list[str]) -> None:
    """Raise ValueError unless the workload traced every given backend.

    User regions are recorded by every --trace-ml-api run.
    """
    if not traced_frameworks:
        raise ValueError(
            "Workload was not profiled with --trace-ml-api. Profile again with "
            "--trace-ml-api to use --list-operators or --operator."
        )
    for backend in backends:
        if backend in KNOWN_ML_API_BACKENDS and backend not in traced_frameworks:
            raise ValueError(
                f"Workload was not profiled with --trace-ml-api {backend}."
            )


def split_backend_prefix(pattern: str) -> tuple[Optional[str], str]:
    """Split 'torch:*conv*' into ('torch', '*conv*').

    A pattern without a prefix returns (None, pattern). The '::' in names such
    as aten::addmm is not a prefix.
    """
    prefix, separator, rest = pattern.partition(":")
    if not separator or rest.startswith(":"):
        return None, pattern
    return prefix, rest or "**"


def bind_operator_patterns(
    patterns: list[str], traced_frameworks: list[str]
) -> dict[str, list[str]]:
    """Group --operator patterns by the backend they match in one workload.

    A pattern without a prefix uses the prefix before it. Before any prefix, it
    matches every traced framework and user regions. No patterns match every
    operator. Raises ValueError for an unknown prefix or an untraced framework.
    """
    patterns_by_backend: dict[str, list[str]] = {}
    backends = [*traced_frameworks, USER_REGION_BACKEND]
    for token in patterns or ["**"]:
        prefix, pattern = split_backend_prefix(token)
        if prefix is not None:
            if prefix not in OPERATOR_BACKENDS:
                raise ValueError(
                    f"Unknown --operator prefix {prefix!r}. "
                    f"Prefixes: {', '.join(OPERATOR_BACKENDS)}"
                )
            backends = [prefix]
        for backend in backends:
            patterns_by_backend.setdefault(backend, []).append(pattern)
    check_backends_traced(list(patterns_by_backend), traced_frameworks)
    return patterns_by_backend


def _node_source_location(node: CallTreeNode) -> str:
    """file:line from the node, or empty when file_name is unset."""
    if not node.file_name:
        return ""
    if node.line_number is None:
        return node.file_name
    return f"{node.file_name}:{node.line_number}"


def _is_nan(value: object) -> bool:
    return isinstance(value, float) and pd.isna(value)


def _aggregate_operator_summary_rows(
    rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Combine per-node rows that share an Operator path across locations."""
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(str(row["Operator"]), []).append(row)

    aggregated: list[dict[str, Any]] = []
    for operator, group in grouped.items():
        locations = {row["Location"] for row in group}
        location = next(iter(locations)) if len(locations) == 1 else ""
        call_values = [row["Calls"] for row in group]
        has_calls = not any(_is_nan(value) for value in call_values)
        calls = float(sum(call_values)) if has_calls else float("nan")
        dispatches = float(sum(row["Dispatches"] for row in group))
        total_gpu = float(sum(row["Total_GPU"] for row in group))
        min_values = [
            row["Min_Dispatch"] for row in group if not _is_nan(row["Min_Dispatch"])
        ]
        max_values = [
            row["Max_Dispatch"] for row in group if not _is_nan(row["Max_Dispatch"])
        ]
        mean_weights = [
            (row["Mean_Per_Dispatch"], row["Dispatches"])
            for row in group
            if not _is_nan(row["Mean_Per_Dispatch"])
        ]
        weight_sum = sum(weight for _, weight in mean_weights)
        if mean_weights and weight_sum:
            mean_dispatch = (
                sum(mean * weight for mean, weight in mean_weights) / weight_sum
            )
        else:
            mean_dispatch = float("nan")
        aggregated.append({
            "Operator": operator,
            "Location": location,
            "Calls": calls,
            "Dispatches": dispatches,
            "Dispatches_Per_Call": (
                dispatches / calls if has_calls and calls else float("nan")
            ),
            "Total_GPU": total_gpu,
            "Pct_Total_GPU": float("nan"),
            "Mean_Per_Call": (
                total_gpu / calls if has_calls and calls else float("nan")
            ),
            "Mean_Per_Dispatch": mean_dispatch,
            "Min_Dispatch": min(min_values) if min_values else float("nan"),
            "Max_Dispatch": max(max_values) if max_values else float("nan"),
        })
    return aggregated


def build_operator_summary(
    call_trees: dict[str, list[CallTreeNode]],
) -> pd.DataFrame:
    """One row per operator path that launched GPU work.

    Rows combine the same path across locations. Times are milliseconds.
    Dispatches and GPU time include callees, so Pct_Total_GPU can exceed 100%.
    Empty input returns an empty frame with the summary columns. Sorted by
    Total_GPU descending, then Operator.
    """
    columns = [
        "Operator",
        "Location",
        "Calls",
        "Dispatches",
        "Dispatches_Per_Call",
        "Total_GPU",
        "Pct_Total_GPU",
        "Mean_Per_Call",
        "Mean_Per_Dispatch",
        "Min_Dispatch",
        "Max_Dispatch",
    ]
    all_roots = [root for roots in call_trees.values() for root in roots]
    rows = [
        _operator_summary_row(node, path)
        for node, path in iter_call_tree_paths(all_roots)
        if node.kernel_launches > 0
    ]

    if not rows:
        return pd.DataFrame(columns=columns)

    rows = _aggregate_operator_summary_rows(rows)
    grand_total_ms = sum(root.total_duration_ms for root in all_roots)
    if grand_total_ms > 0:
        for row in rows:
            row["Pct_Total_GPU"] = 100.0 * row["Total_GPU"] / grand_total_ms

    df = pd.DataFrame(rows, columns=columns)
    return df.sort_values(
        by=["Total_GPU", "Operator"],
        ascending=[False, True],
        ignore_index=True,
    )


def _operator_summary_row(node: CallTreeNode, path: Tuple[str, ...]) -> Dict[str, Any]:
    """Build the build_operator_summary row for one node that launched GPU work."""
    has_calls = len(node.invocation_ids) > 0
    calls = len(node.invocation_ids) if has_calls else float("nan")
    dispatches = node.kernel_launches
    total_gpu_ms = node.total_duration_ms
    return {
        "Operator": "/".join(path),
        "Location": _node_source_location(node),
        "Calls": calls,
        "Dispatches": dispatches,
        "Dispatches_Per_Call": (dispatches / calls if has_calls else float("nan")),
        "Total_GPU": total_gpu_ms,
        "Pct_Total_GPU": float("nan"),
        "Mean_Per_Call": (total_gpu_ms / calls if has_calls else float("nan")),
        "Mean_Per_Dispatch": (
            node.mean_dispatch_ns * NS_TO_MS
            if node.mean_dispatch_ns is not None
            else float("nan")
        ),
        "Min_Dispatch": (
            node.min_dispatch_ns * NS_TO_MS
            if node.min_dispatch_ns is not None
            else float("nan")
        ),
        "Max_Dispatch": (
            node.max_dispatch_ns * NS_TO_MS
            if node.max_dispatch_ns is not None
            else float("nan")
        ),
    }


def _find_ml_api_trace_csv_pairs(workload_dir: Path) -> list[tuple[Path, Path]]:
    """Return (marker, counter) paths for each profiling pass."""
    marker_glob = f"**/ml_api_trace*_marker_api_trace.csv{csv_compression.GZIP_SUFFIX}"
    pairs: list[tuple[Path, Path]] = []
    for marker_path in sorted(workload_dir.glob(marker_glob)):
        marker_csv_name = marker_path.name
        if marker_csv_name.endswith(csv_compression.GZIP_SUFFIX):
            marker_csv_name = marker_csv_name[: -len(csv_compression.GZIP_SUFFIX)]
        counter_csv_name = marker_csv_name.replace(
            "_marker_api_trace.csv", "_counter_collection.csv"
        )
        counter_path = csv_compression.compressed_name(
            marker_path.parent / counter_csv_name
        )
        if counter_path.is_file():
            pairs.append((marker_path, counter_path))
    return pairs


def _rename_column_alias(
    frame: pd.DataFrame, canonical_name: str, alias_name: str
) -> pd.DataFrame:
    """Rename alias_name to canonical_name, or drop the alias when both exist."""
    if alias_name in frame.columns and canonical_name not in frame.columns:
        return frame.rename(columns={alias_name: canonical_name})
    if alias_name in frame.columns:
        return frame.drop(columns=[alias_name])
    return frame


def _load_marker_trace_dataframe(marker_path: Path) -> pd.DataFrame:
    """Load one marker CSV and keep the columns used by later analyze steps."""
    marker_df = _rename_column_alias(
        pd.read_csv(marker_path), "Correlation_ID", "Correlation_Id"
    )
    missing_columns = [
        column for column in _REQUIRED_MARKER_COLUMNS if column not in marker_df.columns
    ]
    if missing_columns:
        console_error(
            "analysis",
            f"Marker CSV {marker_path} is missing required columns {missing_columns}",
        )
    kept_columns = list(_REQUIRED_MARKER_COLUMNS)
    null_columns = [column for column in kept_columns if marker_df[column].isna().any()]
    if null_columns:
        console_error(
            "analysis",
            f"Marker CSV {marker_path} has null values in {null_columns}",
        )
    return marker_df[kept_columns].copy()


def _collapse_counter_dispatches(
    counter_df: pd.DataFrame, counter_path: Path
) -> pd.DataFrame:
    """Collapse long counter rows to one row per GPU dispatch."""
    missing_columns = [
        column
        for column in _REQUIRED_COUNTER_COLUMNS
        if column not in counter_df.columns
    ]
    if missing_columns:
        console_error(
            "analysis",
            f"Counter CSV {counter_path} is missing required columns {missing_columns}",
        )
    null_columns = [
        column
        for column in _REQUIRED_COUNTER_COLUMNS
        if counter_df[column].isna().any()
    ]
    if null_columns:
        console_error(
            "analysis",
            f"Counter CSV {counter_path} has null values in {null_columns}",
        )
    collapsed = (
        counter_df[list(_REQUIRED_COUNTER_COLUMNS)]
        .groupby(["Dispatch_ID", "GUID"], sort=False, dropna=False)
        .first()
        .reset_index()
    )
    return collapsed.rename(
        columns={
            "Start_Timestamp": "Kernel_Start_Timestamp",
            "End_Timestamp": "Kernel_End_Timestamp",
        }
    )


def _outer_join_dispatches_and_markers(
    dispatch_df: pd.DataFrame,
    marker_df: pd.DataFrame,
) -> pd.DataFrame:
    """Full-outer-join unique dispatches with one pass of marker rows."""
    marker_ordered = marker_df.copy()
    marker_ordered["_marker_order"] = range(len(marker_ordered))
    return pd.merge(
        dispatch_df,
        marker_ordered,
        on=list(_MARKER_DISPATCH_JOIN_KEYS),
        how="outer",
    )


def _join_pass_marker_and_counter(pair: schema.MlApiTracePair) -> pd.DataFrame:
    """Load one counter CSV, collapse dispatches, and outer-join markers."""
    counter_df = _rename_column_alias(
        pd.read_csv(pair.counter_path), "Correlation_ID", "Correlation_Id"
    )
    counter_df = _rename_column_alias(counter_df, "Dispatch_ID", "Dispatch_Id")
    dispatch_df = _collapse_counter_dispatches(counter_df, pair.counter_path)
    return _outer_join_dispatches_and_markers(dispatch_df, pair.marker_df)


def _marker_stitch_key(function_value: object) -> str:
    """Function cell with ltid= stripped.

    Kept in the key: name, location, seqNr, tid, ftid, scope, args, backend.
    """
    if function_value is None or (
        isinstance(function_value, float) and pd.isna(function_value)
    ):
        return ""
    return "|".join(
        token
        for token in str(function_value).split("|")
        if not token.startswith("ltid=")
    )


def _add_stitch_key_and_ordinal(pass_frame: pd.DataFrame) -> pd.DataFrame:
    """Add stitch_key and function_ordinal for this pass.

    stitch_key is Function with ltid= removed. function_ordinal is the
    0-based occurrence of that stitch_key in marker order. Collapse matches
    on both.
    """
    if pass_frame.empty:
        result = pass_frame.copy()
        result["stitch_key"] = pd.Series(dtype=str)
        result["function_ordinal"] = pd.Series(dtype=int)
        return result
    ordered = pass_frame
    if "_marker_order" in pass_frame.columns:
        ordered = pass_frame.sort_values("_marker_order", kind="mergesort")
    result = ordered.copy()
    result["stitch_key"] = result["Function"].map(_marker_stitch_key)
    result["function_ordinal"] = result.groupby("stitch_key", sort=False).cumcount()
    return result


def _kernel_names_as_set(names: object) -> frozenset[str]:
    if names is None or (isinstance(names, float) and pd.isna(names)):
        return frozenset()
    return frozenset(str(name) for name in names)


def _record_kernel_name_mismatch_across_passes(
    group: pd.DataFrame,
    stitch_key: object,
    ordinal: object,
    present_ids: list[object],
    errors: Optional[list[MlApiTraceError]],
) -> None:
    """Record PassMarkerMismatchError when Kernel_Names disagree across passes."""
    kernel_name_sets = [
        _kernel_names_as_set(
            group[group["_pass_id"] == pass_id].iloc[0]["Kernel_Names"]
        )
        for pass_id in present_ids
    ]
    if len(set(kernel_name_sets)) != 1:
        _record_ml_api_trace_error(
            errors,
            PassMarkerMismatchError(
                stitch_key=str(stitch_key),
                function_ordinal=int(ordinal),
                disagreeing_values=f"Kernel_Names {list(kernel_name_sets)}",
            ),
        )


def _collapse_matching_markers_across_passes(
    pass_frames: list[pd.DataFrame],
    errors: Optional[list[MlApiTraceError]] = None,
) -> pd.DataFrame:
    """Match operator occurrences across passes and keep the first pass row."""
    if not pass_frames:
        return pd.DataFrame(columns=list(_COLLAPSED_MARKER_COLUMNS))
    labeled_frames = []
    for pass_id, frame in enumerate(pass_frames):
        labeled = frame.copy()
        labeled["_pass_id"] = pass_id
        labeled_frames.append(labeled)
    concatenated = pd.concat(labeled_frames, ignore_index=True)
    if concatenated.empty:
        collapsed = concatenated
    elif len(pass_frames) == 1:
        collapsed = concatenated
    else:
        pass_counts = [len(frame) for frame in pass_frames]
        if len(set(pass_counts)) != 1:
            _record_ml_api_trace_error(
                errors,
                PassMarkerMismatchError(
                    stitch_key="",
                    function_ordinal=None,
                    disagreeing_values=f"per-pass marker counts {pass_counts}",
                ),
            )
        expected_passes = set(range(len(pass_frames)))
        records: list[dict[str, Any]] = []
        grouped = concatenated.groupby(
            ["stitch_key", "function_ordinal"], sort=False, dropna=False
        )
        for (stitch_key, ordinal), group in grouped:
            present_passes = set(group["_pass_id"].tolist())
            missing_passes = sorted(expected_passes - present_passes)
            if missing_passes:
                _record_ml_api_trace_error(
                    errors,
                    PassMarkerMismatchError(
                        stitch_key=str(stitch_key),
                        function_ordinal=int(ordinal),
                        disagreeing_values=f"missing passes {missing_passes}",
                    ),
                )
            present_ids = sorted(present_passes)
            if len(present_ids) > 1:
                _record_kernel_name_mismatch_across_passes(
                    group, stitch_key, ordinal, present_ids, errors
                )
            pass0 = group[group["_pass_id"] == 0]
            first = pass0.iloc[0] if not pass0.empty else group.iloc[0]
            records.append({
                "Function": first["Function"],
                "Thread_Id": first["Thread_Id"],
                "Start_Timestamp": first["Start_Timestamp"],
                "End_Timestamp": first["End_Timestamp"],
                "Kernel_Names": first["Kernel_Names"],
                "Kernel_Start_Timestamps": first["Kernel_Start_Timestamps"],
                "Kernel_End_Timestamps": first["Kernel_End_Timestamps"],
                "Kernel_Pmc_Group_Keys": first["Kernel_Pmc_Group_Keys"],
            })
        collapsed = (
            pd.DataFrame.from_records(records)
            if records
            else pd.DataFrame(columns=list(_COLLAPSED_MARKER_COLUMNS))
        )
    drop_columns = [
        column for column in _PASS_DROP_COLUMNS if column in collapsed.columns
    ]
    if drop_columns:
        collapsed = collapsed.drop(columns=drop_columns)
    return collapsed


def _unmatched_kernel_rows(joined_df: pd.DataFrame) -> pd.DataFrame:
    """Dispatches unmatched on Correlation_ID and GUID."""
    return joined_df[
        joined_df["Kernel_Name"].notna() & joined_df["Function"].isna()
    ].copy()


def _group_kernels_onto_markers(joined_df: pd.DataFrame) -> pd.DataFrame:
    """Collect Kernel_Names for each marker identity in one pass row."""
    if joined_df.empty:
        return joined_df
    ordered = joined_df
    if "_marker_order" in joined_df.columns:
        ordered = joined_df.sort_values("_marker_order", kind="mergesort")
    group_keys = ["Function", "Thread_Id", "Start_Timestamp", "End_Timestamp"]
    records: list[dict[str, Any]] = []
    for _, group in ordered.groupby(group_keys, sort=False, dropna=False):
        first = group.iloc[0]
        kernel_names: list[str] = []
        kernel_starts: list[object] = []
        kernel_ends: list[object] = []
        pmc_group_keys: list[tuple] = []
        for row in group.itertuples(index=False):
            kernel_name = row.Kernel_Name
            if pd.isna(kernel_name):
                continue
            kernel_names.append(str(kernel_name))
            kernel_starts.append(row.Kernel_Start_Timestamp)
            kernel_ends.append(row.Kernel_End_Timestamp)
            pmc_group_keys.append((
                row.Dispatch_ID,
                str(kernel_name),
                row.Grid_Size,
                row.Workgroup_Size,
                row.LDS_Per_Workgroup,
            ))
        record: dict[str, Any] = {
            "Function": first["Function"],
            "Thread_Id": first["Thread_Id"],
            "Start_Timestamp": first["Start_Timestamp"],
            "End_Timestamp": first["End_Timestamp"],
            "Correlation_ID": first["Correlation_ID"],
            "GUID": first["GUID"],
            "Kernel_Names": kernel_names,
            "Kernel_Start_Timestamps": kernel_starts,
            "Kernel_End_Timestamps": kernel_ends,
            "Kernel_Pmc_Group_Keys": pmc_group_keys,
        }
        if "_marker_order" in group.columns:
            record["_marker_order"] = first["_marker_order"]
        records.append(record)
    grouped = pd.DataFrame.from_records(records)
    if "_marker_order" in grouped.columns:
        grouped = grouped.sort_values("_marker_order", kind="mergesort")
    return grouped


@demarcate
def process_ml_api_trace_output(
    workload: schema.Workload,
    workload_dir: str,
) -> None:
    """Load, join, nest, and validate ML API marker rows for operator analyze.

    Integrity failures raise and abort analyze. Coverage issues warn here
    and the call tree is still built.
    """
    console_log(f"Looking for marker and counter csv files in {workload_dir}")
    csv_pairs = _find_ml_api_trace_csv_pairs(Path(workload_dir))
    if not csv_pairs:
        console_warning(
            "No marker files with corresponding counter files found. "
            "Ensure profiling was done with ML API tracing enabled "
            "(e.g., via '--trace-ml-api')."
        )
        workload.ml_api_trace_pairs = []
        return

    workload.ml_api_trace_pairs = [
        schema.MlApiTracePair(
            marker_df=_load_marker_trace_dataframe(marker_path),
            counter_path=counter_path,
        )
        for marker_path, counter_path in csv_pairs
    ]
    try:
        _build_ml_api_call_trees(workload)
    except MlApiTraceError as exc:
        console_error("analysis", str(exc))


def _build_ml_api_call_trees(workload: schema.Workload) -> None:
    """Join, collapse, nest, and attach operator trees for one workload."""
    unmatched_kernel_frames: list[pd.DataFrame] = []
    for pair in workload.ml_api_trace_pairs:
        pair.joined_df = _join_pass_marker_and_counter(pair)
        unmatched_kernel_frames.append(_unmatched_kernel_rows(pair.joined_df))
    workload.unmatched_kernel_frames = unmatched_kernel_frames
    nonempty_unmatched = [frame for frame in unmatched_kernel_frames if not frame.empty]
    if nonempty_unmatched:
        _record_ml_api_trace_error(
            None,
            UnaccountedKernelError(pd.concat(nonempty_unmatched, ignore_index=True)),
        )
    for pair in workload.ml_api_trace_pairs:
        marker_rows = pair.joined_df[pair.joined_df["Function"].notna()].copy()
        marker_rows["Thread_Id"] = marker_rows["Thread_Id"].astype(int)
        pair.joined_df = _add_stitch_key_and_ordinal(
            _group_kernels_onto_markers(marker_rows)
        )
    skipped_keys: set[tuple[str, str]] = set()
    workload.ml_api_trace_df = _apply_parsed_function_columns(
        _collapse_matching_markers_across_passes([
            pair.joined_df for pair in workload.ml_api_trace_pairs
        ])
    )
    workload.ml_api_call_trees = nest_marker_intervals(
        workload.ml_api_trace_df, skipped_keys=skipped_keys
    )
    attach_unlocated_trees_by_launcher_thread(workload.ml_api_call_trees)
    _validate_all_markers_nested(
        workload.ml_api_trace_df,
        workload.ml_api_call_trees,
        skipped_keys=skipped_keys,
    )
    _prune_cpu_only_call_trees(workload.ml_api_call_trees)
    for roots in workload.ml_api_call_trees.values():
        for node in roots:
            rollup_node_stats(node)
    _record_missing_source_location_errors(workload.ml_api_call_trees)


def validate_workload(path: str) -> None:
    """Validate workload directory contains readable, non-empty profiling output."""
    workload_dir = Path(path)
    files_to_check = sorted(
        workload_dir.glob(f"results_*.csv{csv_compression.GZIP_SUFFIX}")
    )

    if not files_to_check:
        console_error("analysis", "No profiling data found.")
        return

    # Validate files are not empty
    for file_path in files_to_check:
        try:
            # read_csv infers gzip from the .gz suffix.
            temp_df = pd.read_csv(file_path)
        except pd.errors.EmptyDataError:
            console_error(
                "profiling",
                f"No counter data in {file_path}.\nProfiling data could be corrupt.",
            )
            return
        except csv_compression.CORRUPT_CSV_ERRORS as e:
            console_error(
                "profiling",
                f"Could not read {file_path}: {e}\n"
                "The file is truncated or corrupt, which a profile run that was "
                "killed mid-write leaves behind.\n"
                "Please re-run 'rocprof-compute profile'.",
            )
            return
        if temp_df.dropna().empty:
            console_error(
                "profiling",
                f"Found empty cells in {file_path}.\nProfiling data could be corrupt.",
            )
            break


def add_unit_counter(df: pd.DataFrame) -> None:
    """Add the UNIT_COUNTER column in place: 1 per dispatch, so SUM == N."""
    df[UNIT_COUNTER] = 1


@demarcate
def impute_counters_iteration_multiplex(
    df: pd.DataFrame,
    workload_dir: Path,
) -> Tuple[pd.DataFrame, Dict[str, ChainMap]]:
    """Fill in the counters each launch did not collect under iteration
    multiplexing.

    Each launch of a kernel collects one pass, in turn. A round is one launch
    of every pass. Returns two things:

    - The imputed frame. Each launch takes its missing counters from the
      other launches of its round.
    - One table per pass. Each launch takes that pass's counters from the one
      launch of its round that collected the pass, so a pass's counters always
      come from one launch.
    """
    # Counter buckets configured for the workload. A kernel needs at least
    # this many dispatches to cover every bucket.
    num_perfmon_files = len(list(workload_dir.glob("perfmon/*.txt"))) + len(
        list(workload_dir.glob("perfmon/pmc_perf_*.yaml"))
    )

    non_counter_column_index = [
        "Dispatch_ID",
        "GPU_ID",
        "Grid_Size",
        "Workgroup_Size",
        "LDS_Per_Workgroup",
        "Scratch_Per_Workitem",
        "Arch_VGPR",
        "Accum_VGPR",
        "SGPR",
        "Kernel_Name",
        "Start_Timestamp",
        "End_Timestamp",
        "Kernel_ID",
    ]

    # Group by unique kernel configurations
    unique_occurences = df.groupby(
        [
            "Kernel_Name",
            "Grid_Size",
            "Workgroup_Size",
            "LDS_Per_Workgroup",
        ],
        as_index=False,
    )

    counter_columns = [col for col in df.columns if col not in non_counter_column_index]
    # Collect imputed groups as dataframes
    group_dfs: list[pd.DataFrame] = []
    # Each pass's counter values, one piece per kernel, keyed by the set of
    # counters the pass collects
    pass_pieces: dict[frozenset[str], list[pd.DataFrame]] = {}

    # Log imputation task summary before processing
    console_debug(
        f"Performing data imputation on {len(df)} dispatches "
        f"across {unique_occurences.ngroups} unique kernel configurations"
    )

    incomplete_kernel_names: set[str] = set()

    for _, group in unique_occurences:
        # Skip imputation entirely for undersampled kernels: nullify
        # counters so metric evaluation excludes them. Non-counter columns
        # are preserved for Top Stats (Block 1) timing.
        if len(group) < num_perfmon_files:
            group_copy = group.copy()
            group_copy[counter_columns] = np.nan
            incomplete_kernel_names.add(group_copy["Kernel_Name"].iloc[0])
            group_dfs.append(group_copy)
            continue

        # Find the passes, in the order the launches collect them
        counter_groups: list[frozenset[str]] = []
        for _, row in group.iterrows():
            # Set of counter column names with non empty values
            cols_frozenset = frozenset(row[counter_columns].dropna().index)
            # If no counters found for this dispatch, continue
            if not cols_frozenset:
                continue
            # Since counter buckets are repeated in round robin fashion,
            # we can stop once we see a repeated bucket
            if cols_frozenset in counter_groups:
                break
            counter_groups.append(cols_frozenset)

        # If no counters found for this group, continue
        if not counter_groups:
            continue

        # Iterate over subgroups of dispatches containing
        # all counters and impute missing values
        # Create subgroup_id column for groupby: 0,0,0,...,1,1,1,...,2,2,2,...
        # Use numpy for vectorized operation
        round_ids = np.arange(len(group)) // len(counter_groups)
        # Which counters each launch collected
        collected = group[counter_columns].notna()
        for counter_group in counter_groups:
            pass_pieces.setdefault(counter_group, []).append(
                _pass_values_by_round(group, collected, counter_group, round_ids)
            )
        group_copy = group.copy()
        group_copy["__subgroup_id"] = round_ids
        # groupby().bfill() automatically excludes the grouping column from result
        group_copy[counter_columns] = (
            group_copy[[*counter_columns, "__subgroup_id"]]
            .groupby("__subgroup_id", group_keys=False)
            .bfill()  # Propagate first valid value backward to start of subgroup
            .ffill()  # Propagate forward to end of subgroup
        )
        group_copy = group_copy.drop(columns=["__subgroup_id"])
        group_dfs.append(group_copy)

    if incomplete_kernel_names:
        _warn_kernels_with_incomplete_coverage(incomplete_kernel_names)

    if not group_dfs:
        return pd.DataFrame(columns=df.columns), {}
    # Pass tables join their pieces by the original row labels, so reset
    # the labels last
    imputed_df = pd.concat(group_dfs)
    merged_df = imputed_df.reset_index(drop=True)
    dispatches = merged_df.drop(columns=counter_columns)
    # A kernel that never collected a pass has empty counters in its table
    pass_tables = {
        f"pass_{number}": ChainMap(
            pd.concat(pieces).reindex(imputed_df.index).reset_index(drop=True),
            dispatches,
        )
        for number, pieces in enumerate(pass_pieces.values())
    }
    return merged_df, pass_tables


def _warn_kernels_with_incomplete_coverage(incomplete_kernel_names: set[str]) -> None:
    """
    Emit a warning listing kernels excluded from metrics due to missing counter data.
    """
    kernel_list = "\n\n".join(
        f"  Kernel {i}: {name}"
        for i, name in enumerate(sorted(incomplete_kernel_names), start=1)
    )
    console_warning(
        "imputation",
        (
            f"Some kernels have missing counter data after imputation and "
            f"have been excluded from metrics calculations:\n\n"
            f"{kernel_list}\n\n"
            f"Execution times for these kernels are still shown in Top Stats.\n"
            f"To get more complete kernel coverage for metrics calculations, "
            f"you may consider:\n"
            f"  - disabling iteration multiplexing to use application replay\n"
            f"  - increasing the number of iterations for these kernels in "
            f"the workload"
        ),
    )


def _pass_values_by_round(
    group: pd.DataFrame,
    collected: pd.DataFrame,
    counter_group: frozenset[str],
    round_ids: np.ndarray,
) -> pd.DataFrame:
    """Give every launch of one kernel the counters of one pass.

    The values come from the launch of the same round that collected exactly
    that pass. A round without such a launch gets empty values.
    """
    columns = sorted(counter_group)
    # Launches whose collected counters are exactly this pass's counters
    collected_this_pass = collected[columns].all(axis=1) & ~collected.drop(
        columns=columns
    ).any(axis=1)
    source = (
        group
        .loc[collected_this_pass, columns]
        .assign(Round=round_ids[collected_this_pass.to_numpy()])
        .drop_duplicates("Round")
    )
    # Copy each round's source values onto every launch of that round
    values = (
        pd
        .DataFrame({"Round": round_ids})
        .merge(source, on="Round", how="left")
        .drop(columns="Round")
    )
    values.index = group.index
    return values


def process_rocpd_csv(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[tuple, int]]:
    """Merge counters across unique dispatches into one row each.

    The dict maps each groupby key to the new 1..N Dispatch_ID, in the
    same order as those ids are assigned.
    """
    if df.empty:
        return df, {}

    capture_context = df.attrs.get("metric_capture")
    data: list[dict[str, Any]] = []
    slot_to_id: dict[tuple, int] = {}

    # Group by unique kernel and merge into a single row
    for group_key, group_df in df.groupby(_MERGE_KEYS):
        row = {
            "GPU_ID": group_df["GPU_ID"].iloc[0],
            "Grid_Size": group_df["Grid_Size"].iloc[0],
            "Workgroup_Size": group_df["Workgroup_Size"].iloc[0],
            "LDS_Per_Workgroup": group_df["LDS_Per_Workgroup"].iloc[0],
            "Scratch_Per_Workitem": group_df["Scratch_Per_Workitem"].iloc[0],
            "Arch_VGPR": group_df["Arch_VGPR"].iloc[0],
            "Accum_VGPR": group_df["Accum_VGPR"].iloc[0],
            "SGPR": group_df["SGPR"].iloc[0],
            "Kernel_Name": group_df["Kernel_Name"].iloc[0],
            "Kernel_ID": group_df["Kernel_ID"].iloc[0],
            "Start_Timestamp": group_df["Start_Timestamp"].iloc[0],
            "End_Timestamp": group_df["End_Timestamp"].iloc[0],
        }
        # Each counter becomes its own column. A counter that several passes
        # collected keeps the value of the first pass.
        first_values = group_df.drop_duplicates("Counter_Name")
        row.update(
            dict(zip(first_values["Counter_Name"], first_values["Counter_Value"]))
        )
        data.append(row)
        slot_to_id[group_key] = len(data)
    df = pd.DataFrame(data)
    # Reset dispatch IDs
    df["Dispatch_ID"] = range(1, len(df) + 1)
    metric_views.annotate_wide_frame(df, capture_context)
    return df, slot_to_id


def split_counters_by_pass(
    counter_rows: pd.DataFrame,
    merged_df: pd.DataFrame,
) -> Dict[str, ChainMap]:
    """Return one table per pass, keyed by Pass_Key.

    Each table has the rows of merged_df, its dispatch columns, and only the
    counters and timestamps that pass collected. A dispatch the pass did not see
    has empty counters there.

    A table is a ChainMap: table[column] reads the pass's own counters and
    timestamps first, then the dispatch columns, which all passes share.
    """
    if counter_rows.empty or "Pass_Key" not in counter_rows.columns:
        return {}
    counter_rows = counter_rows.assign(
        Merged_Row=counter_rows.groupby(_MERGE_KEYS).ngroup()
    )
    counter_names = set(counter_rows["Counter_Name"])
    dispatch_columns = [
        column
        for column in merged_df.columns
        if column not in counter_names
        and column not in ("Start_Timestamp", "End_Timestamp")
    ]
    dispatches = merged_df[dispatch_columns]
    pass_tables: Dict[str, ChainMap] = {}
    for pass_key, rows in counter_rows.groupby("Pass_Key", sort=False):
        counters = rows.pivot_table(
            index="Merged_Row",
            columns="Counter_Name",
            values="Counter_Value",
            aggfunc="first",
        ).reindex(columns=rows["Counter_Name"].unique())
        timestamps = rows.groupby("Merged_Row")[["Start_Timestamp", "End_Timestamp"]]
        pass_counters = timestamps.first().join(counters).reindex(merged_df.index)
        pass_tables[str(pass_key)] = ChainMap(pass_counters, dispatches)
    return pass_tables


def pass_tables_on_rows(
    pass_tables: Dict[str, ChainMap], rows: pd.DataFrame
) -> List[ChainMap]:
    """Return the pass tables cut to the rows of rows, part of the merged table.

    The pass tables share one dispatches table, so it is cut once.
    """
    if not pass_tables:
        return []
    _counters, dispatches = next(iter(pass_tables.values())).maps
    dispatches_on_rows = dispatches.loc[rows.index]
    tables_on_rows = []
    for table in pass_tables.values():
        counters = table.maps[0]
        tables_on_rows.append(ChainMap(counters.loc[rows.index], dispatches_on_rows))
    return tables_on_rows


def find_native_artifacts(workload_dir: Path) -> List[NativeArtifacts]:
    """Return the complete per-pid native artifact sets in workload_dir.

    Sorted by counter set then pid, since ids are numbered in read order. An
    incomplete set cannot be joined, so it is skipped.
    """
    found: Dict[Tuple[str, int], Dict[str, Path]] = {}
    for path in workload_dir.glob(f"*.csv{csv_compression.GZIP_SUFFIX}"):
        match = _NATIVE_ARTIFACT_RE.match(path.name)
        if match is None:
            continue
        key = (match["fbase"], int(match["pid"]))
        found.setdefault(key, {})[match["kind"]] = path

    kinds = {
        NATIVE_COUNTERS_PREFIX,
        NATIVE_DISPATCH_PREFIX,
        NATIVE_KERNEL_SYMBOLS_PREFIX,
        NATIVE_AGENTS_PREFIX,
    }
    artifacts = []
    for (fbase, pid), paths in sorted(found.items()):
        if not kinds <= set(paths):
            continue
        artifacts.append(
            NativeArtifacts(
                fbase=fbase,
                pid=pid,
                counters=paths[NATIVE_COUNTERS_PREFIX],
                dispatch=paths[NATIVE_DISPATCH_PREFIX],
                kernel_symbols=paths[NATIVE_KERNEL_SYMBOLS_PREFIX],
                agents=paths[NATIVE_AGENTS_PREFIX],
            )
        )
    return artifacts


def number_gpus_by_node(agents: pd.DataFrame) -> Dict[int, int]:
    """Map every GPU's node id to a GPU id from 0, in node order."""
    node_ids = sorted({int(node_id) for node_id in agents["node_id"]})
    return {node_id: gpu_id for gpu_id, node_id in enumerate(node_ids)}


def join_native_counters(
    counters: pd.DataFrame,
    dispatches: pd.DataFrame,
    symbols: pd.DataFrame,
    pid: int,
) -> pd.DataFrame:
    """Join one process's native counters to its dispatches and kernel symbols.

    counters holds one total per dispatch and counter. A row whose dispatch or
    kernel symbol is missing is dropped. The pid fills GUID, since the native
    tool has no session uuid and GUID only tells processes apart.
    """
    joined = counters.merge(dispatches, on="dispatch_id", how="inner").merge(
        symbols, on="kernel_id", how="inner"
    )
    return joined.rename(columns=_NATIVE_TO_RESULTS_COLUMNS).assign(GUID=pid, PID=pid)


def assign_native_ids(counter_set: pd.DataFrame) -> pd.DataFrame:
    """Number one counter set's dispatches from 1 and its kernels from 0.

    Rows are sorted by pid, then dispatch_id, so ids follow the order kernels
    were launched, not the order they finished.
    """
    launch_order = counter_set.sort_values(["PID", "dispatch_id"], kind="stable")
    dispatch_groups = launch_order.groupby(_DISPATCH_ID_KEYS, sort=False, dropna=False)
    kernel_groups = launch_order.groupby(_KERNEL_ID_KEYS, sort=False, dropna=False)
    numbered = launch_order.assign(
        Dispatch_ID=dispatch_groups.ngroup() + 1,
        Kernel_ID=kernel_groups.ngroup(),
    )
    return numbered.loc[:, COUNTER_RESULTS_COLUMNS]
