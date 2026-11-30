# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

"""Unit tests for ML API call-tree processing."""

import sys

import pandas as pd
import pytest

from ml_api_tracing.analyze.call_tree import (
    attach_unlocated_trees_by_launcher_thread,
    copy_matched_operator_subtree,
    fold_identical_sibling_subtrees,
    nest_marker_intervals,
    prune_cpu_only_call_trees,
    record_missing_source_location_errors,
    rollup_node_stats,
    validate_all_markers_nested,
)
from ml_api_tracing.analyze.call_tree_walk import (
    iter_call_tree_paths,
    iter_post_order,
    iter_pre_order,
)
from ml_api_tracing.analyze.definitions import CallTreeNode, KernelStats
from ml_api_tracing.analyze.errors import (
    KernelSequenceLengthMismatchError,
    LauncherThreadNotFoundError,
    MarkerNotNestedError,
    MissingSourceLocationError,
    OverlappingMarkerRangeError,
    UncorrelatedLauncherIntervalError,
)


def parsed_marker_row(
    operator_name,
    start,
    end,
    thread_id=1,
    file_name="",
    line_number="",
    backend="torch",
    kernel_names=None,
    kernel_starts=None,
    kernel_ends=None,
    launcher_thread_id="",
):
    """One already-parsed marker interval for nest_marker_intervals."""
    return {
        "Operator_Name": operator_name,
        "Thread_Id": thread_id,
        "Start_Timestamp": start,
        "End_Timestamp": end,
        "File_Name": file_name,
        "Line_Number": line_number,
        "Backend": backend,
        "Kernel_Names": [] if kernel_names is None else kernel_names,
        "Kernel_Start_Timestamps": [] if kernel_starts is None else kernel_starts,
        "Kernel_End_Timestamps": [] if kernel_ends is None else kernel_ends,
        "launcher_thread_id": launcher_thread_id,
        "Kernel_Pmc_Group_Keys": [],
    }


def leaf_operator(
    name: str,
    start: str,
    duration_ns: float,
    kernel: str = "k",
    file_name: str = "net.py",
    line_number: int = 10,
    backend: str = "torch",
) -> CallTreeNode:
    node = CallTreeNode(
        name=name,
        file_name=file_name,
        line_number=line_number,
        backend=backend,
    )
    node.invocation_ids.add(start)
    node.kernels[kernel] = KernelStats(
        launches=1,
        total_duration_ns=duration_ns,
        min_duration_ns=duration_ns,
        max_duration_ns=duration_ns,
    )
    rollup_node_stats(node)
    return node


def chain_depth(root: CallTreeNode) -> int:
    """Count the nodes on the first-child chain from root down."""
    depth = 1
    while root.children:
        root = root.children[0]
        depth += 1
    return depth


def nested_rows(name, depth, start, end, **options):
    """Marker rows that each sit one time unit inside the previous row."""
    return [
        parsed_marker_row(f"{name}{level}", start + level, end - level, **options)
        for level in range(depth)
    ]


def with_kernel(row, kernel_name, start, end):
    """Give a marker row one kernel dispatch."""
    row["Kernel_Names"] = [kernel_name]
    row["Kernel_Start_Timestamps"] = [start]
    row["Kernel_End_Timestamps"] = [end]
    row["Kernel_Pmc_Group_Keys"] = [("gpu", 1)]
    return row


def test_kernel_stats_length_mismatch_raises():
    trace_df = pd.DataFrame([
        parsed_marker_row(
            "aten::addmm",
            0,
            20,
            kernel_names=["gemm", "add"],
            kernel_starts=[0, 10],
            kernel_ends=[5],
        )
    ])
    with pytest.raises(KernelSequenceLengthMismatchError):
        nest_marker_intervals(trace_df)


def test_nest_marker_intervals_records_operator_args():
    trace_df = pd.DataFrame({
        "Thread_Id": ["1"],
        "Start_Timestamp": [0.0],
        "End_Timestamp": [10.0],
        "Operator_Name": ["aten::mm"],
        "args": ["(self=float32[2x2])"],
    })
    forest = nest_marker_intervals(trace_df)
    node = forest["1"][0]
    assert node.args_invocations == {"(self=float32[2x2])": {"0.0"}}


def test_nest_marker_intervals_skips_unavailable_args():
    trace_df = pd.DataFrame({
        "Thread_Id": ["1"],
        "Start_Timestamp": [0.0],
        "End_Timestamp": [10.0],
        "Operator_Name": ["aten::mm"],
        "args": ["n/a"],
    })
    forest = nest_marker_intervals(trace_df)
    assert forest["1"][0].args_invocations == {}


def test_attach_defers_uncorrelated_interval_and_keeps_worker_root():
    backward = CallTreeNode(
        name="torch.Tensor.backward",
        file_name="simple.py",
        line_number=28,
        backend="torch",
        start_timestamp=0.0,
        end_timestamp=10.0,
    )
    backward.invocation_ids.add("bw")
    child = CallTreeNode(
        name="SumBackward0",
        backend="torch",
        start_timestamp=51.0,
        end_timestamp=59.0,
    )
    child.invocation_ids.add("sum_bw")
    engine = CallTreeNode(
        name="autograd::engine::evaluate_function: SumBackward0",
        backend="torch",
        start_timestamp=50.0,
        end_timestamp=60.0,
        launcher_thread_id="14444",
    )
    engine.invocation_ids.add("eval")
    engine.children = [child]
    forest = {"14444": [backward], "14611": [engine]}
    errors = []
    attach_unlocated_trees_by_launcher_thread(forest, errors)
    assert len(errors) == 1
    assert isinstance(errors[0], UncorrelatedLauncherIntervalError)
    assert engine in forest["14611"]
    assert engine not in backward.children


def test_nest_overlap_raises():
    trace_df = pd.DataFrame({
        "Thread_Id": ["1", "1"],
        "Start_Timestamp": [0.0, 5.0],
        "End_Timestamp": [10.0, 15.0],
        "Operator_Name": ["outer", "overlap"],
    })
    with pytest.raises(OverlappingMarkerRangeError):
        nest_marker_intervals(trace_df)


def test_rollup_leaf_node():
    node = CallTreeNode(name="leaf")
    node.kernels["kern_a"] = KernelStats(launches=2, total_duration_ns=1000.0)
    rollup_node_stats(node)
    assert node.kernel_launches == 2
    assert node.total_duration_ns == 1000.0


def test_rollup_leaf_node_with_no_min_max_returns_none():
    node = CallTreeNode(name="leaf")
    node.kernels["kern"] = KernelStats(launches=1, total_duration_ns=0.0)
    rollup_node_stats(node)
    assert node.min_dispatch_ns is None
    assert node.max_dispatch_ns is None
    assert node.mean_dispatch_ns == 0.0


def test_rollup_leaf_node_with_zero_launches_has_mean_none():
    node = CallTreeNode(name="leaf")
    rollup_node_stats(node)
    assert node.kernel_launches == 0
    assert node.mean_dispatch_ns is None


def test_rollup_propagates_min_max_from_kernel_stats():
    node = CallTreeNode(name="leaf")
    node.kernels["k"] = KernelStats(
        launches=2,
        total_duration_ns=3000.0,
        min_duration_ns=1000.0,
        max_duration_ns=2000.0,
    )
    rollup_node_stats(node)
    assert node.min_dispatch_ns == 1000.0
    assert node.max_dispatch_ns == 2000.0
    assert node.mean_dispatch_ns == 1500.0


def test_nest_marker_intervals_three_deep_with_file_line():
    forest = nest_marker_intervals(
        pd.DataFrame([
            parsed_marker_row(
                "nn.Module.SimpleModel.forward",
                0,
                100,
                file_name="simple_torch_code.py",
                line_number=27,
            ),
            parsed_marker_row(
                "nn.Module.Linear.forward",
                10,
                80,
                file_name="simple_torch_code.py",
                line_number=19,
            ),
            parsed_marker_row("aten::addmm", 20, 70),
        ])
    )
    roots = forest["1"]
    assert len(roots) == 1
    simple = roots[0]
    linear = simple.children[0]
    addmm = linear.children[0]
    assert simple.name == "nn.Module.SimpleModel.forward"
    assert simple.file_name == "simple_torch_code.py"
    assert simple.line_number == 27
    assert linear.name == "nn.Module.Linear.forward"
    assert linear.file_name == "simple_torch_code.py"
    assert linear.line_number == 19
    assert addmm.name == "aten::addmm"
    assert addmm.file_name is None
    assert addmm.line_number is None


def test_nest_marker_intervals_nests_when_child_row_precedes_parent():
    forest = nest_marker_intervals(
        pd.DataFrame([
            parsed_marker_row("aten::addmm", 20, 70),
            parsed_marker_row(
                "nn.Module.Linear.forward",
                10,
                80,
                file_name="simple_torch_code.py",
                line_number=19,
            ),
        ])
    )
    assert forest["1"][0].name == "nn.Module.Linear.forward"
    assert [child.name for child in forest["1"][0].children] == ["aten::addmm"]


def test_nest_marker_intervals_same_start_nests_contained_interval():
    forest = nest_marker_intervals(
        pd.DataFrame([
            parsed_marker_row("outer", 10, 100),
            parsed_marker_row("inner", 10, 40),
        ])
    )
    assert [node.name for node in forest["1"]] == ["outer"]
    assert [child.name for child in forest["1"][0].children] == ["inner"]


def test_nest_marker_intervals_disjoint_linear_siblings():
    forest = nest_marker_intervals(
        pd.DataFrame([
            parsed_marker_row(
                "nn.Module.SimpleModel.forward",
                0,
                200,
                file_name="simple_torch_code.py",
                line_number=27,
            ),
            parsed_marker_row(
                "nn.Module.Linear.forward",
                10,
                80,
                file_name="simple_torch_code.py",
                line_number=19,
            ),
            parsed_marker_row(
                "nn.Module.Linear.forward",
                90,
                160,
                file_name="simple_torch_code.py",
                line_number=19,
            ),
        ])
    )
    siblings = forest["1"][0].children
    assert [child.name for child in siblings] == [
        "nn.Module.Linear.forward",
        "nn.Module.Linear.forward",
    ]
    assert siblings[0].call_count == 1
    assert siblings[1].call_count == 1
    assert siblings[0] is not siblings[1]


def test_nest_marker_intervals_adjacent_ranges_are_siblings():
    forest = nest_marker_intervals(
        pd.DataFrame([
            parsed_marker_row("A", 0, 50, backend="user"),
            parsed_marker_row("B", 50, 80, backend="user"),
        ])
    )
    roots = forest["1"]
    assert [root.name for root in roots] == ["A", "B"]


def test_nest_marker_intervals_tensor_backward_and_autograd_worker():
    forest = nest_marker_intervals(
        pd.DataFrame([
            parsed_marker_row(
                "torch.Tensor.backward",
                0,
                100,
                file_name="simple_torch_code.py",
                line_number=52,
            ),
            parsed_marker_row(
                "autograd::engine::evaluate_function: AddmmBackward0",
                10,
                40,
                thread_id=2,
                launcher_thread_id="1",
            ),
        ])
    )
    assert forest["1"][0].name == "torch.Tensor.backward"
    worker = forest["2"][0]
    assert worker.name == "autograd::engine::evaluate_function: AddmmBackward0"
    errors = []
    attach_unlocated_trees_by_launcher_thread(forest, errors)
    assert errors == []
    assert worker in forest["1"][0].children
    assert "2" not in forest


def test_nest_marker_intervals_user_root_without_file():
    forest = nest_marker_intervals(
        pd.DataFrame([parsed_marker_row("training_loop", 0, 100, backend="user")])
    )
    root = forest["1"][0]
    assert root.name == "training_loop"
    assert root.backend == "user"
    assert root.file_name is None


def test_nest_marker_intervals_torch_root_without_file_stays_unlocated():
    forest = nest_marker_intervals(
        pd.DataFrame([parsed_marker_row("aten::addmm", 0, 50)])
    )
    root = forest["1"][0]
    assert root.name == "aten::addmm"
    assert root.file_name is None
    errors = []
    attach_unlocated_trees_by_launcher_thread(forest, errors)
    assert errors == []
    record_missing_source_location_errors(forest, errors)
    assert len(errors) == 1
    assert isinstance(errors[0], MissingSourceLocationError)
    assert errors[0].operator_name == "aten::addmm"
    assert root in forest["1"]


@pytest.mark.parametrize("kernel_end", [None, 10, 5])
def test_nest_marker_intervals_preserves_nonpositive_and_invalid_durations(kernel_end):
    marker_row = parsed_marker_row(
        "operator",
        0,
        20,
        kernel_names=["gemm"],
        kernel_starts=[10],
        kernel_ends=[kernel_end],
    )
    marker_row["Kernel_Pmc_Group_Keys"] = [("gpu", 1)]

    forest = nest_marker_intervals(pd.DataFrame([marker_row]))

    stats = forest["1"][0].kernels["gemm"]
    assert stats.launches == 1
    assert stats.total_duration_ns == (-5.0 if kernel_end == 5 else 0.0)
    assert stats.min_duration_ns is None
    assert stats.max_duration_ns is None


def test_validate_all_markers_nested_uses_original_worker_thread_after_attachment():
    trace_df = pd.DataFrame([
        parsed_marker_row("parent", 0, 100, file_name="model.py"),
        parsed_marker_row("worker", 10, 20, thread_id=2, launcher_thread_id="1"),
    ])
    forest = nest_marker_intervals(trace_df)
    errors = []
    attach_unlocated_trees_by_launcher_thread(forest, errors)

    validate_all_markers_nested(trace_df, forest)

    assert forest["1"][0].children[0].thread_id == "2"


def test_validate_all_markers_nested_raises_for_marker_missing_from_forest():
    trace_df = pd.DataFrame([parsed_marker_row("lost", 0, 10)])

    with pytest.raises(MarkerNotNestedError):
        validate_all_markers_nested(trace_df, {})


def test_attach_collects_coverage_errors_and_continues_in_forest_order():
    trace_df = pd.DataFrame([
        parsed_marker_row("parent", 0, 10, file_name="model.py"),
        parsed_marker_row(
            "missing-launcher", 1, 5, thread_id=2, launcher_thread_id="9"
        ),
        parsed_marker_row(
            "outside-parent", 20, 30, thread_id=3, launcher_thread_id="1"
        ),
        parsed_marker_row("attached", 1, 5, thread_id=4, launcher_thread_id="1"),
    ])
    forest = nest_marker_intervals(trace_df)
    errors = []

    attach_unlocated_trees_by_launcher_thread(forest, errors)

    assert [type(error) for error in errors] == [
        LauncherThreadNotFoundError,
        UncorrelatedLauncherIntervalError,
    ]
    assert [error.operator_name for error in errors] == [
        "missing-launcher",
        "outside-parent",
    ]
    assert list(forest) == ["1", "2", "3"]
    assert forest["1"][0].children[0].name == "attached"


def test_attach_uses_descendant_launcher_and_deepest_containing_parent():
    trace_df = pd.DataFrame([
        parsed_marker_row("parent", 0, 100, file_name="model.py"),
        parsed_marker_row("inner-parent", 10, 80, file_name="model.py"),
        parsed_marker_row("worker", 20, 40, thread_id=2),
        parsed_marker_row("worker-child", 25, 35, thread_id=2, launcher_thread_id="1"),
    ])
    forest = nest_marker_intervals(trace_df)
    worker = forest["2"][0]
    errors = []

    attach_unlocated_trees_by_launcher_thread(forest, errors)

    assert errors == []
    assert forest["1"][0].children[0].children == [worker]
    assert "2" not in forest


def test_missing_source_collects_backend_roots_in_order():
    forest = {
        "1": [
            CallTreeNode("located", backend="torch", file_name="model.py"),
            CallTreeNode("user", backend="user"),
            CallTreeNode("launcher", backend="torch", launcher_thread_id="2"),
            CallTreeNode("torch", backend="torch", start_timestamp=10),
            CallTreeNode("triton", backend="triton", start_timestamp=20),
        ]
    }
    errors = []

    record_missing_source_location_errors(forest, errors)

    assert [error.operator_name for error in errors] == ["torch", "triton"]
    assert all(isinstance(error, MissingSourceLocationError) for error in errors)
    assert [error.start_timestamp for error in errors] == [10.0, 20.0]
    assert [root.name for root in forest["1"]] == [
        "located",
        "user",
        "launcher",
        "torch",
        "triton",
    ]


def test_prune_cpu_only_call_trees_keeps_ancestors_of_kernel_work():
    gpu_leaf = CallTreeNode("gpu", kernels={"gemm": KernelStats(launches=1)})
    parent = CallTreeNode("parent", children=[CallTreeNode("cpu-child"), gpu_leaf])
    forest = {"1": [CallTreeNode("cpu-root"), parent], "2": [CallTreeNode("cpu")]}

    returned = prune_cpu_only_call_trees(forest)

    assert returned is None
    assert forest == {"1": [parent]}
    assert parent.children == [gpu_leaf]


def test_rollup_includes_children_and_updates_existing_aggregate_fields():
    child = CallTreeNode("child", kernels={"gemm": KernelStats(1, 10.0, 10.0, 10.0)})
    parent = CallTreeNode(
        "parent",
        children=[child],
        kernels={"add": KernelStats(2, 30.0, 5.0, 25.0)},
        kernel_launches=99,
        total_duration_ms=99.0,
    )

    rollup_node_stats(parent)

    assert parent.kernel_launches == 3
    assert parent.total_duration_ns == 40.0
    assert (parent.min_dispatch_ns, parent.max_dispatch_ns) == (5.0, 25.0)
    assert parent.total_duration_ms == pytest.approx(0.00004)
    assert parent.mean_dispatch_ns == pytest.approx(40.0 / 3)
    assert child.kernel_launches == 1


def small_forest():
    """Return roots a and e, where a has children b (with child c) and d."""
    c = CallTreeNode("c")
    b = CallTreeNode("b", children=[c])
    d = CallTreeNode("d")
    a = CallTreeNode("a", children=[b, d])
    return [a, CallTreeNode("e")]


def test_iter_pre_order_visits_parents_before_children_in_sibling_order():
    assert [node.name for node in iter_pre_order(small_forest())] == [
        "a",
        "b",
        "c",
        "d",
        "e",
    ]


def test_iter_post_order_visits_children_before_parents_in_sibling_order():
    assert [node.name for node in iter_post_order(small_forest())] == [
        "c",
        "b",
        "d",
        "a",
        "e",
    ]


def test_iter_post_order_allows_replacing_children_while_iterating():
    roots = small_forest()
    for node in iter_post_order(roots):
        node.children = []
    assert all(not node.children for node in roots)


def test_iter_call_tree_paths_visits_depth_first_in_sibling_order():
    grandchild = CallTreeNode("grandchild")
    child = CallTreeNode("child", children=[grandchild])
    root = CallTreeNode("root", children=[child, CallTreeNode("sibling")])

    walked = list(iter_call_tree_paths([root], ("prefix",)))

    assert [(node.name, path) for node, path in walked] == [
        ("root", ("prefix", "root")),
        ("child", ("prefix", "root", "child")),
        ("grandchild", ("prefix", "root", "child", "grandchild")),
        ("sibling", ("prefix", "root", "sibling")),
    ]


def test_fold_identical_sibling_subtrees_empty():
    assert fold_identical_sibling_subtrees([]) == []


def test_fold_identical_sibling_subtrees_merges_matching_leaves():
    folded = fold_identical_sibling_subtrees([
        leaf_operator("aten::addmm", "1", 2_000_000.0),
        leaf_operator("aten::addmm", "2", 3_000_000.0),
    ])
    assert len(folded) == 1
    node = folded[0]
    assert node.call_count == 2
    assert node.kernels["k"].launches == 2
    assert node.kernels["k"].total_duration_ns == 5_000_000.0
    assert node.kernels["k"].min_duration_ns == 2_000_000.0
    assert node.kernels["k"].max_duration_ns == 3_000_000.0
    assert node.kernel_launches == 2


def test_fold_identical_sibling_subtrees_keeps_different_kernels_apart():
    folded = fold_identical_sibling_subtrees([
        leaf_operator("aten::addmm", "1", 1_000_000.0, kernel="addmm"),
        leaf_operator("aten::addmm", "2", 1_000_000.0, kernel="copy"),
    ])
    assert len(folded) == 2


def test_fold_identical_sibling_subtrees_keeps_different_locations_apart():
    folded = fold_identical_sibling_subtrees([
        leaf_operator("aten::addmm", "1", 1_000_000.0, line_number=10),
        leaf_operator("aten::addmm", "2", 1_000_000.0, line_number=20),
    ])
    assert len(folded) == 2


def test_fold_identical_sibling_subtrees_keeps_different_child_shapes_apart():
    nested = CallTreeNode(
        name="aten::addmm", file_name="net.py", line_number=10, backend="torch"
    )
    nested.invocation_ids.add("1")
    nested.children = [leaf_operator("aten::relu", "1a", 500_000.0)]
    rollup_node_stats(nested)
    folded = fold_identical_sibling_subtrees([
        nested,
        leaf_operator("aten::addmm", "2", 1_000_000.0),
    ])
    assert len(folded) == 2


def test_fold_identical_sibling_subtrees_merges_nested_children():
    parent = CallTreeNode(name="forward", backend="torch")
    parent.invocation_ids.add("0")
    parent.children = [
        leaf_operator("aten::addmm", "1", 1_000_000.0),
        leaf_operator("aten::addmm", "2", 2_000_000.0),
    ]
    rollup_node_stats(parent)
    folded = fold_identical_sibling_subtrees([parent])
    assert len(folded) == 1
    assert folded[0].call_count == 1
    assert len(parent.children) == 2
    assert len(folded[0].children) == 1
    assert folded[0].children[0].call_count == 2
    assert folded[0].children[0].kernels["k"].launches == 2


def test_copy_matched_operator_subtree_keeps_ancestors_and_descendants():
    node_c = leaf_operator("C", "2", 30.0, kernel="c_kernel")
    node_b = leaf_operator("B", "1", 20.0, kernel="b_kernel")
    node_d = leaf_operator("D", "3", 40.0, kernel="d_kernel")
    node_a = leaf_operator("A", "0", 10.0, kernel="a_kernel")
    node_b.children = [node_c]
    node_a.children = [node_b, node_d]
    forest = {"1": [node_a]}

    copied = copy_matched_operator_subtree(forest, [node_b])
    copied_a = copied["1"][0]
    assert copied_a.name == "A"
    assert copied_a.kernels == {}
    assert [child.name for child in copied_a.children] == ["B"]
    assert [child.name for child in copied_a.children[0].children] == ["C"]


def test_fold_merges_siblings_that_differ_only_in_how_often_a_child_repeats():
    def relu(invocation):
        return leaf_operator(
            "relu", invocation, 10.0, kernel="relu_kernel", line_number=52
        )

    def operator(name, invocation, children):
        node = CallTreeNode(
            name, children=children, file_name="net.py", line_number=50, backend="torch"
        )
        node.invocation_ids.add(invocation)
        return node

    first_linear = operator(
        "linear",
        "1",
        [
            operator("conv", "2", [relu("3"), relu("4")]),
            operator("conv", "5", [relu("6")]),
        ],
    )
    second_linear = operator("linear", "7", [operator("conv", "8", [relu("9")])])
    forward = operator("forward", "0", [first_linear, second_linear])
    rollup_node_stats(forward)

    folded = fold_identical_sibling_subtrees([forward])

    (linear,) = folded[0].children
    (conv,) = linear.children
    (merged_relu,) = conv.children
    assert [node.call_count for node in (linear, conv, merged_relu)] == [2, 3, 4]
    assert merged_relu.kernels["relu_kernel"].launches == 4
    assert fold_identical_sibling_subtrees(folded)[0].children[0].call_count == 2


def test_fold_identical_sibling_subtrees_merges_args_variants():
    first = leaf_operator("aten::addmm", "1", 2_000_000.0)
    first.args_invocations["(self=float32[2x2])"] = {"1"}
    second = leaf_operator("aten::addmm", "2", 3_000_000.0)
    second.args_invocations["(self=float32[4x4])"] = {"2"}
    folded = fold_identical_sibling_subtrees([first, second])
    assert len(folded) == 1
    assert folded[0].args_variants == [
        ("(self=float32[2x2])", 1),
        ("(self=float32[4x4])", 1),
    ]
    assert first.args_invocations == {"(self=float32[2x2])": {"1"}}


def test_copy_matched_user_region_keeps_complete_mixed_subtree(
    mixed_user_region_forest,
):
    forest = mixed_user_region_forest
    region, outside = forest["1"][0].children

    selected = copy_matched_operator_subtree(forest, [region])
    unioned = copy_matched_operator_subtree(forest, [region, outside])

    selected_root = selected["1"][0]
    assert selected_root.kernels == {}
    assert [child.name for child in selected_root.children] == ["region1"]
    copied_region = selected_root.children[0]
    assert copied_region == region
    assert copied_region.children[1].children[0].backend == "triton"
    assert (
        copied_region.children[1].children[0].kernels
        == region.children[1].children[0].kernels
    )
    assert [child.name for child in unioned["1"][0].children] == [
        "region1",
        "aten::relu",
    ]
    assert unioned["1"][0].kernel_launches == 6
    assert unioned["1"][0].total_duration_ms == pytest.approx(0.00015)


def test_copy_matched_operator_subtree_keeps_same_backend_descendants_across_bridge():
    descendant = leaf_operator("torch-descendant", "3", 30.0, kernel="descendant")
    bridge = leaf_operator(
        "triton-bridge", "2", 20.0, kernel="bridge", backend="triton"
    )
    bridge.children = [descendant]
    matched = leaf_operator("matched", "1", 10.0, kernel="matched")
    matched.children = [bridge]
    outside = leaf_operator("outside", "4", 40.0, kernel="outside")
    root = leaf_operator("root", "0", 50.0, kernel="root")
    root.children = [matched, outside]
    rollup_node_stats(root)
    forest = {"101": [root]}

    copied = copy_matched_operator_subtree(forest, [matched])

    copied_root = copied["101"][0]
    assert copied_root.kernels == {}
    assert [child.name for child in copied_root.children] == ["matched"]
    copied_match = copied_root.children[0]
    copied_bridge = copied_match.children[0]
    assert list(copied_match.kernels) == ["matched"]
    assert copied_bridge.name == "triton-bridge"
    assert copied_bridge.kernels == {}
    assert list(copied_bridge.children[0].kernels) == ["descendant"]
    assert copied_root.kernel_launches == 2
    assert copied_root.total_duration_ms == pytest.approx(0.00004)


def test_traversals_handle_nesting_deeper_than_the_recursion_limit():
    """Two chains deeper than the recursion limit, joined by launcher attach."""
    depth = sys.getrecursionlimit() + 100
    region = parsed_marker_row(
        "region", -1, 4 * depth + 1, file_name="net.py", backend="user"
    )
    main_chain = nested_rows("op", depth, 0, 4 * depth, file_name="net.py")
    worker_chain = nested_rows("worker", depth, depth, 3 * depth, thread_id=2)
    with_kernel(main_chain[-1], "gemm", 2 * depth, 2 * depth + 1)
    with_kernel(worker_chain[-1], "worker_kernel", 2 * depth, 2 * depth + 1)
    worker_chain[-1]["launcher_thread_id"] = "1"
    trace_df = pd.DataFrame([region, *main_chain, *worker_chain])
    forest = nest_marker_intervals(trace_df)
    errors = []

    attach_unlocated_trees_by_launcher_thread(forest, errors)
    validate_all_markers_nested(trace_df, forest)
    prune_cpu_only_call_trees(forest)
    root = forest["1"][0]
    rollup_node_stats(root)
    twin = copy_matched_operator_subtree(forest, [root])["1"][0]
    folded = fold_identical_sibling_subtrees([root, twin])

    assert errors == []
    assert list(forest) == ["1"]
    assert chain_depth(root) == 2 * depth + 1
    assert root.kernel_launches == 2
    assert len(folded) == 1
    assert chain_depth(folded[0]) == 2 * depth + 1
    assert folded[0].kernel_launches == 4
