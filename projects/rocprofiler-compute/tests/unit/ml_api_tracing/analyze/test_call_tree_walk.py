# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

"""Unit tests for the ML API call-tree walks."""

from ml_api_tracing.analyze.call_tree_walk import (
    iter_call_tree_paths,
    iter_post_order,
    iter_pre_order,
)
from ml_api_tracing.analyze.definitions import CallTreeNode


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
