# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

"""ML API call-tree processing, inclusive statistics, and copied views."""

from bisect import bisect_left
from collections.abc import Sequence
from dataclasses import replace
from typing import Dict, FrozenSet, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

from ml_api_tracing.analyze.call_tree_walk import iter_post_order, iter_pre_order
from ml_api_tracing.analyze.definitions import (
    CallTreeForest,
    CallTreeNode,
    KernelStats,
)
from ml_api_tracing.analyze.errors import (
    KernelSequenceLengthMismatchError,
    LauncherThreadNotFoundError,
    MarkerNotNestedError,
    MissingSourceLocationError,
    MlApiTraceError,
    OverlappingMarkerRangeError,
    UncorrelatedLauncherIntervalError,
)
from ml_api_tracing.constants import KNOWN_ML_API_BACKENDS, USER_REGION_BACKEND
from ml_api_tracing.marker_format import split_operator_args
from utils.utils_common import NS_TO_MS

UNATTRIBUTED_DISPATCHES_NAME = "Unattributed Dispatches"
UNATTRIBUTED_FOREST_KEY = "unattributed"
JAX_WORKER_THREADS_NAME = "JAX worker threads"


def rollup_node_stats(node: CallTreeNode) -> None:
    """Set the inclusive totals on this node and all its descendants.

    Min and max stay None without a positive-duration dispatch. Mean is None only
    when there are no launches, and zero-duration launches count towards it.
    """
    for current in iter_post_order([node]):
        _roll_up_from_children(current)


def nest_marker_intervals(
    trace_df: pd.DataFrame,
) -> CallTreeForest:
    """Nest marker intervals per Thread_Id using timestamp containment.

    Rows are sorted by thread, start time, and descending end time so
    parents are visited before children. Overlapping rows raise
    OverlappingMarkerRangeError.
    """
    forest: CallTreeForest = {}
    if trace_df.empty:
        return forest
    ordered = trace_df.sort_values(
        by=["Thread_Id", "Start_Timestamp", "End_Timestamp"],
        ascending=[True, True, False],
        kind="mergesort",
    )
    for thread_id, group in ordered.groupby("Thread_Id", sort=False):
        roots: List[CallTreeNode] = []
        open_ranges: List[Tuple[CallTreeNode, float, float]] = []
        thread_key = str(thread_id)
        for row in group.itertuples(index=False):
            start = float(row.Start_Timestamp)
            end = float(row.End_Timestamp)
            while open_ranges and open_ranges[-1][2] <= start:
                open_ranges.pop()
            if open_ranges and end > open_ranges[-1][2]:
                raise _overlapping_marker_error(
                    thread_key, open_ranges[-1], row, start, end
                )
            node = _call_tree_node_from_marker_row(row)
            if open_ranges:
                open_ranges[-1][0].children.append(node)
            else:
                roots.append(node)
            open_ranges.append((node, start, end))
        forest[thread_key] = roots
    return forest


def attach_unlocated_trees_by_launcher_thread(
    forest: CallTreeForest,
    errors: List[MlApiTraceError],
) -> None:
    """Stack torch/triton trees with no source onto the autograd launcher thread.

    Roots that cannot be placed stay in the forest. Placement issues are
    appended to errors in encounter order; this function does not log.
    """
    pending: List[Tuple[str, CallTreeNode]] = []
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
            errors.append(
                LauncherThreadNotFoundError(
                    operator_name=root.name,
                    thread_id=thread_id,
                    start_timestamp=start,
                    launcher_thread_id=launcher_key,
                )
            )
            continue
        launcher_roots = [node for node in forest[launcher_key] if node is not root]
        parent = _deepest_containing_node(launcher_roots, start, end)
        if parent is None:
            errors.append(
                UncorrelatedLauncherIntervalError(
                    operator_name=root.name,
                    thread_id=thread_id,
                    start_timestamp=start,
                    end_timestamp=end,
                    launcher_thread_id=launcher_key,
                )
            )
            continue
        parent.children.append(root)
        forest[thread_id] = [node for node in forest[thread_id] if node is not root]
    for thread_id in [tid for tid, roots in forest.items() if not roots]:
        del forest[thread_id]


def prune_cpu_only_call_trees(forest: CallTreeForest) -> None:
    """Drop subtrees with no kernel dispatches."""
    for thread_id, roots in list(forest.items()):
        kept_roots = [root for root in roots if _prune_cpu_only_call_tree_node(root)]
        if kept_roots:
            forest[thread_id] = kept_roots
            continue
        del forest[thread_id]


def attach_unattributed_dispatches(
    forest: CallTreeForest,
    unmatched_rows: pd.DataFrame,
    jax_rows: Optional[pd.DataFrame] = None,
) -> None:
    """Add unmatched join-row dispatches under Unattributed Dispatches."""
    if jax_rows is None:
        jax_rows = pd.DataFrame()
    if unmatched_rows.empty and jax_rows.empty:
        return
    node = CallTreeNode(
        name=UNATTRIBUTED_DISPATCHES_NAME,
        kernels=_kernel_stats_from_join_rows(unmatched_rows),
        backend=None,
    )
    if not jax_rows.empty:
        node.children.append(
            CallTreeNode(
                name=JAX_WORKER_THREADS_NAME,
                kernels=_kernel_stats_from_join_rows(jax_rows),
                backend=None,
            )
        )
    rollup_node_stats(node)
    forest[UNATTRIBUTED_FOREST_KEY] = [node]


def split_unmatched_in_empty_pmap_windows(
    unmatched_rows: pd.DataFrame, trace_df: pd.DataFrame
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Split unmatched rows whose GPU start falls in an empty pmap window.

    The first frame is jax.pmap and jax.shard_map worker launches. The second
    is the remaining unmatched rows.
    """
    if unmatched_rows.empty:
        empty = unmatched_rows.copy()
        return empty, empty
    windows = _empty_pmap_shard_map_windows(trace_df)
    jax_flags = [
        _unmatched_start_in_windows(row, windows)
        for row in unmatched_rows.itertuples(index=False)
    ]
    jax_mask = pd.Series(jax_flags, index=unmatched_rows.index)
    return unmatched_rows.loc[jax_mask].copy(), unmatched_rows.loc[~jax_mask].copy()


def record_missing_source_location_errors(
    forest: CallTreeForest,
    errors: List[MlApiTraceError],
) -> None:
    """Append missing-source issues for backend roots without a launcher thread."""
    for thread_id, roots in forest.items():
        for root in roots:
            if root.file_name is not None:
                continue
            if root.backend not in KNOWN_ML_API_BACKENDS:
                continue
            if root.launcher_thread_id is not None:
                continue
            errors.append(
                MissingSourceLocationError(
                    operator_name=root.name,
                    thread_id=thread_id,
                    start_timestamp=float(root.start_timestamp or 0.0),
                )
            )


def validate_all_markers_nested(
    trace_df: pd.DataFrame,
    forest: CallTreeForest,
) -> None:
    """Raise MarkerNotNestedError for a marker row missing from the forest."""
    if trace_df.empty:
        return
    nested_keys = _nested_invocation_keys(forest)
    for row in trace_df.itertuples(index=False):
        thread_id = str(row.Thread_Id)
        start_key = str(row.Start_Timestamp)
        if (thread_id, start_key) not in nested_keys:
            raise MarkerNotNestedError(
                operator_name=str(row.Operator_Name),
                thread_id=thread_id,
                start_timestamp=float(row.Start_Timestamp),
            )


def fold_identical_sibling_subtrees(
    nodes: List[CallTreeNode],
) -> List[CallTreeNode]:
    """Merge sibling subtrees of the same shape, at every level.

    Shape is the operator, location, backend, kernel names and set of child
    shapes. Returns new nodes sorted by total GPU duration; nodes are not mutated.
    """
    shape_of = _subtree_shapes(nodes)
    top = CallTreeNode(name="")
    pending = [(top, nodes)]
    while pending:
        parent, siblings = pending.pop()
        groups: Dict[int, List[CallTreeNode]] = {}
        for sibling in siblings:
            groups.setdefault(shape_of[id(sibling)], []).append(sibling)
        for group in groups.values():
            merged = _merge_group_node(group)
            parent.children.append(merged)
            pending.append((
                merged,
                [child for node in group for child in node.children],
            ))
    for node in iter_post_order([top]):
        node.children.sort(key=lambda child: child.total_duration_ms, reverse=True)
        _roll_up_from_children(node)
    return top.children


def copy_matched_operator_subtree(
    forest: CallTreeForest,
    matched_nodes: List[CallTreeNode],
) -> CallTreeForest:
    """Copy matching operators with the ancestors needed to reach them.

    A framework match keeps its framework's descendant kernels. An independently
    matched backend adds its own descendants. Ancestors keep their metadata and
    child paths, but not their own kernels. A matched user region keeps every
    descendant, including Torch, Triton and nested user regions.
    """
    matched_node_ids = {id(node) for node in matched_nodes}
    copies = _copy_scoped_nodes(
        [root for roots in forest.values() for root in roots], matched_node_ids
    )
    subtree: CallTreeForest = {}
    for thread_id, roots in forest.items():
        kept_roots = [copies[id(root)] for root in roots if id(root) in copies]
        if kept_roots:
            subtree[thread_id] = kept_roots
    return subtree


def _roll_up_from_children(node: CallTreeNode) -> None:
    """Set node's inclusive fields from its kernels and its children's fields.

    The children's fields must already be complete. Kernels are added first,
    then each child in order.
    """
    launches = 0
    total_duration_ns = 0.0
    minimum_durations: List[float] = []
    maximum_durations: List[float] = []

    for stats in node.kernels.values():
        launches += stats.launches
        total_duration_ns += stats.total_duration_ns
        if stats.min_duration_ns is not None:
            minimum_durations.append(stats.min_duration_ns)
        if stats.max_duration_ns is not None:
            maximum_durations.append(stats.max_duration_ns)

    for child in node.children:
        launches += child.kernel_launches
        total_duration_ns += child.total_duration_ns
        if child.min_dispatch_ns is not None:
            minimum_durations.append(child.min_dispatch_ns)
        if child.max_dispatch_ns is not None:
            maximum_durations.append(child.max_dispatch_ns)

    node.kernel_launches = launches
    node.total_duration_ns = total_duration_ns
    node.total_duration_ms = total_duration_ns * NS_TO_MS
    node.min_dispatch_ns = min(minimum_durations, default=None)
    node.max_dispatch_ns = max(maximum_durations, default=None)
    node.mean_dispatch_ns = total_duration_ns / launches if launches > 0 else None


def _optional_marker_file_name(value: object) -> Optional[str]:
    """Return the source file name, using None for missing marker values."""
    if value is None or value == "" or pd.isna(value):
        return None
    return str(value)


def _optional_marker_line_number(value: object) -> Optional[int]:
    """Return the source line number, using None for missing marker values."""
    if value is None or value == "" or pd.isna(value):
        return None
    return int(value)


def _optional_launcher_thread_id(value: object) -> Optional[str]:
    """Return a recorded launcher thread ID, treating 'n/a' as missing."""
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


def _sequence_from_cell(value: object) -> List[object]:
    """Normalize a dispatch-list cell while keeping strings as single values."""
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


def _is_empty_jax_parallel_marker(row: object) -> bool:
    """Tell whether a parsed marker is an empty jax.pmap or jax.shard_map."""
    if str(getattr(row, "Backend", "")) != "jax":
        return False
    name = str(getattr(row, "Operator_Name", ""))
    is_pmap = name == "jax.pmap" or name.startswith("jax.pmap.")
    is_shard_map = name == "jax.shard_map" or name.startswith("jax.shard_map.")
    if not is_pmap and not is_shard_map:
        return False
    return not _sequence_from_cell(getattr(row, "Kernel_Names", []))


def _empty_pmap_shard_map_windows(
    trace_df: pd.DataFrame,
) -> List[Tuple[float, float]]:
    """Collect [start, next-sibling-start) windows for empty pmap markers."""
    windows: List[Tuple[float, float]] = []
    if trace_df.empty:
        return windows
    ordered = trace_df.sort_values(
        by=["Thread_Id", "Start_Timestamp"],
        kind="mergesort",
    )
    for _thread_id, group in ordered.groupby("Thread_Id", sort=False):
        rows = list(group.itertuples(index=False))
        starts = [float(row.Start_Timestamp) for row in rows]
        for index, row in enumerate(rows):
            if not _is_empty_jax_parallel_marker(row):
                continue
            windows.append((
                starts[index],
                _next_start_on_or_after(starts, float(row.End_Timestamp), index),
            ))
    return windows


def _next_start_on_or_after(
    starts: List[float], threshold: float, self_index: int
) -> float:
    """Return the earliest start at or after threshold, skipping this marker."""
    index = bisect_left(starts, threshold)
    if index == self_index:
        index += 1
    if index >= len(starts):
        return float("inf")
    return starts[index]


def _unmatched_start_in_windows(
    row: object, windows: List[Tuple[float, float]]
) -> bool:
    """Tell whether a join-row GPU start falls in any empty-pmap window."""
    try:
        kernel_start = float(row.Kernel_Start_Timestamp)
    except (TypeError, ValueError):
        return False
    for window_start, window_end in windows:
        if window_start <= kernel_start < window_end:
            return True
    return False


def _kernel_stats_from_marker_row(row: object) -> Dict[str, KernelStats]:
    """Aggregate a marker's dispatches by kernel name in their recorded order.

    The parallel name, timestamp and PMC key lists must have equal lengths.
    Timestamp conversion failures use zero duration. Numeric differences remain
    in the total even when negative or nonfinite. Every dispatch counts as a
    launch; only positive durations contribute to minimum and maximum values.
    """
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
        raise KernelSequenceLengthMismatchError(
            operator_name=str(getattr(row, "Operator_Name", "")),
            name_count=len(kernel_names),
            start_count=len(kernel_starts),
            end_count=len(kernel_ends),
        )
    kernels: Dict[str, KernelStats] = {}
    for kernel_name, kernel_start, kernel_end, pmc_group_key in zip(
        kernel_names, kernel_starts, kernel_ends, pmc_group_keys
    ):
        _record_kernel_dispatch(
            kernels, str(kernel_name), kernel_start, kernel_end, pmc_group_key
        )
    return kernels


def _kernel_stats_from_join_rows(rows: pd.DataFrame) -> Dict[str, KernelStats]:
    """Aggregate join-row dispatches by kernel name in row order."""
    kernels: Dict[str, KernelStats] = {}
    if rows.empty:
        return kernels
    for row in rows.itertuples(index=False):
        kernel_name = row.Kernel_Name
        if pd.isna(kernel_name):
            continue
        name = str(kernel_name)
        _record_kernel_dispatch(
            kernels,
            name,
            row.Kernel_Start_Timestamp,
            row.Kernel_End_Timestamp,
            (
                row.Dispatch_ID,
                name,
                row.Grid_Size,
                row.Workgroup_Size,
                row.LDS_Per_Workgroup,
            ),
        )
    return kernels


def _record_kernel_dispatch(
    kernels: Dict[str, KernelStats],
    kernel_name: str,
    kernel_start: object,
    kernel_end: object,
    pmc_group_key: object,
) -> None:
    """Add one kernel launch to the stats for that kernel name."""
    duration_ns = 0.0
    try:
        duration_ns = float(kernel_end) - float(kernel_start)
    except (TypeError, ValueError):
        duration_ns = 0.0
    if kernel_name not in kernels:
        kernels[kernel_name] = KernelStats()
    stats = kernels[kernel_name]
    stats.launches += 1
    stats.total_duration_ns += duration_ns
    stats.pmc_group_keys.append(tuple(pmc_group_key))
    if duration_ns > 0:
        if stats.min_duration_ns is None or duration_ns < stats.min_duration_ns:
            stats.min_duration_ns = duration_ns
        if stats.max_duration_ns is None or duration_ns > stats.max_duration_ns:
            stats.max_duration_ns = duration_ns


def _call_tree_node_from_marker_row(row: object) -> CallTreeNode:
    """Build one call node with its dispatches and available marker metadata."""
    backend_value = getattr(row, "Backend", None)
    if backend_value is None or (
        isinstance(backend_value, float) and pd.isna(backend_value)
    ):
        backend = None
    else:
        backend = str(backend_value)
    node = CallTreeNode(
        name=str(row.Operator_Name),
        kernels=_kernel_stats_from_marker_row(row),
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


def _overlapping_marker_error(
    thread_key: str,
    parent: Tuple[CallTreeNode, float, float],
    row: object,
    start: float,
    end: float,
) -> OverlappingMarkerRangeError:
    """Describe a marker that overlaps its open parent without being contained."""
    parent_node, parent_start, parent_end = parent
    return OverlappingMarkerRangeError(
        thread_id=thread_key,
        first_name=parent_node.name,
        first_start=parent_start,
        first_end=parent_end,
        second_name=str(row.Operator_Name),
        second_start=start,
        second_end=end,
    )


def _launcher_thread_id_from_tree(node: CallTreeNode) -> Optional[str]:
    """Find the first launcher thread ID on this node or its descendants."""
    return next(
        (
            current.launcher_thread_id
            for current in iter_pre_order([node])
            if current.launcher_thread_id is not None
        ),
        None,
    )


def _interval_contains(node: CallTreeNode, start: float, end: float) -> bool:
    """Return whether a complete marker interval contains the supplied interval."""
    if node.start_timestamp is None or node.end_timestamp is None:
        return False
    return node.start_timestamp <= start and end <= node.end_timestamp


def _deepest_containing_node(
    nodes: List[CallTreeNode], start: float, end: float
) -> Optional[CallTreeNode]:
    """Find the innermost marker that contains the worker's start and end times."""
    deepest: Optional[CallTreeNode] = None
    candidates = nodes
    while True:
        container = next(
            (node for node in candidates if _interval_contains(node, start, end)),
            None,
        )
        if container is None:
            return deepest
        deepest = container
        candidates = container.children


def _prune_cpu_only_call_tree_node(node: CallTreeNode) -> bool:
    """Drop CPU-only children. True if this node has kernel work."""
    for current in iter_post_order([node]):
        current.children = [
            child for child in current.children if child.kernels or child.children
        ]
    return bool(node.kernels) or bool(node.children)


def _nested_invocation_keys(
    forest: CallTreeForest,
) -> Set[Tuple[str, str]]:
    """Return (Thread_Id, marker-start) pairs present in the forest."""
    return {
        (node.thread_id or "", invocation_id)
        for roots in forest.values()
        for node in iter_pre_order(roots)
        for invocation_id in node.invocation_ids
    }


def _subtree_shapes(roots: List[CallTreeNode]) -> Dict[int, int]:
    """Map each node's id to a small integer that equal shapes share."""
    shape_ids: Dict[tuple, int] = {}
    shape_of: Dict[int, int] = {}
    for node in iter_post_order(roots):
        line_number = "" if node.line_number is None else str(node.line_number)
        shape = (
            node.name,
            node.file_name or "",
            line_number,
            node.backend or "",
            tuple(sorted(node.kernels)),
            tuple(sorted({shape_of[id(child)] for child in node.children})),
        )
        shape_of[id(node)] = shape_ids.setdefault(shape, len(shape_ids))
    return shape_of


def _add_kernel_stats(
    destination: Dict[str, KernelStats], name: str, stats: KernelStats
) -> None:
    existing = destination.get(name)
    if existing is None:
        destination[name] = KernelStats(
            launches=stats.launches,
            total_duration_ns=stats.total_duration_ns,
            min_duration_ns=stats.min_duration_ns,
            max_duration_ns=stats.max_duration_ns,
            pmc_group_keys=list(stats.pmc_group_keys),
        )
        return
    minimum_durations = [
        duration
        for duration in (existing.min_duration_ns, stats.min_duration_ns)
        if duration is not None
    ]
    maximum_durations = [
        duration
        for duration in (existing.max_duration_ns, stats.max_duration_ns)
        if duration is not None
    ]
    existing.launches += stats.launches
    existing.total_duration_ns += stats.total_duration_ns
    existing.min_duration_ns = min(minimum_durations) if minimum_durations else None
    existing.max_duration_ns = max(maximum_durations) if maximum_durations else None
    existing.pmc_group_keys.extend(stats.pmc_group_keys)


def _merge_args_invocations(
    destination: Dict[str, Set[str]], source: Dict[str, Set[str]]
) -> None:
    for args_blob, recorded_invocation_ids in source.items():
        destination.setdefault(args_blob, set()).update(recorded_invocation_ids)


def _merge_group_node(group: List[CallTreeNode]) -> CallTreeNode:
    """Merge identical siblings into one node without children."""
    first = group[0]
    kernels: Dict[str, KernelStats] = {}
    for node in group:
        for kernel_name, stats in node.kernels.items():
            _add_kernel_stats(kernels, kernel_name, stats)
    merged = CallTreeNode(
        name=first.name,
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
    return merged


def _copy_scoped_nodes(
    roots: List[CallTreeNode], matched_node_ids: Set[int]
) -> Dict[int, CallTreeNode]:
    """Copy the nodes that copy_matched_operator_subtree keeps.

    Returns the copy of each kept root, keyed by the id of the original root.
    The copies carry completed rollups.
    """
    # Top-down: decide which nodes keep their own kernels. A node does when it
    # matches, sits under a matched user region, or has a backend that a matched
    # ancestor brought into scope.
    no_scope: Tuple[FrozenSet[str], bool] = (frozenset(), False)
    scope: Dict[int, Tuple[FrozenSet[str], bool]] = {}
    keeps_kernels: Dict[int, bool] = {}
    for node in iter_pre_order(roots):
        backends_in_scope, under_user_region = scope.pop(id(node), no_scope)
        is_match = id(node) in matched_node_ids
        under_user_region = under_user_region or (
            is_match and node.backend == USER_REGION_BACKEND
        )
        keeps_kernels[id(node)] = (
            is_match or under_user_region or node.backend in backends_in_scope
        )
        if is_match and node.backend is not None:
            backends_in_scope = backends_in_scope | {node.backend}
        if backends_in_scope or under_user_region:
            for child in node.children:
                scope[id(child)] = (backends_in_scope, under_user_region)
    # Bottom-up: copy the kept nodes and roll up the copies. Entries are removed
    # once their parent has used them.
    copies: Dict[int, CallTreeNode] = {}
    for node in iter_post_order(roots):
        kept_children = [
            copies.pop(id(child)) for child in node.children if id(child) in copies
        ]
        keeps = keeps_kernels.pop(id(node))
        if not keeps and not kept_children:
            continue
        copy = replace(
            node, children=kept_children, kernels=node.kernels if keeps else {}
        )
        _roll_up_from_children(copy)
        copies[id(node)] = copy
    return copies
