# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

"""Tests for memory bandwidth summary text and tree activity."""

import pytest

from membw_analysis.models import BottleneckNode, MemBwAnalysisResult
from membw_analysis.summary import (
    ACTIVE_FALLBACK_TEXT,
    active_leaves,
    has_active_nodes,
    status_line,
    status_text,
)


def make_node(state, children=(), node_id="node"):
    return BottleneckNode(
        id=node_id,
        label="Node",
        level="GL1",
        state=state,
        supporting=(),
        children=children,
    )


def make_result(availability="full", reason=None, nodes=(), guidance_blocks=()):
    return MemBwAnalysisResult(
        arch="gfx950",
        availability=availability,
        availability_reason=reason,
        nodes=nodes,
        guidance_blocks=guidance_blocks,
    )


@pytest.mark.parametrize(
    "availability,reason,expected",
    [
        (
            "unavailable",
            None,
            "Memory Bandwidth Analysis: Unavailable (no data).",
        ),
        (
            "unavailable",
            "missing counters",
            "Memory Bandwidth Analysis: Unavailable (missing counters).",
        ),
        (
            "partial",
            "missing: key1",
            "Memory Bandwidth Analysis: Partial data (missing: key1).",
        ),
        (
            "full",
            None,
            "Memory Bandwidth Analysis: No bottlenecks detected (GL1 / GL2 / EA).",
        ),
    ],
)
def test_status_text(availability, reason, expected) -> None:
    assert status_text(make_result(availability, reason)) == expected


def test_indeterminate_roots_are_inconclusive() -> None:
    result = make_result(nodes=(make_node("indeterminate"),))
    assert status_text(result) == (
        "Memory Bandwidth Analysis: Inconclusive (insufficient counter data)."
    )


@pytest.mark.parametrize(
    "nodes,expected",
    [
        pytest.param(
            (make_node("inactive", (make_node("active"),)),),
            True,
            id="active-descendant",
        ),
        pytest.param(
            (make_node("inactive"),),
            False,
            id="inactive-leaf",
        ),
        pytest.param((), False, id="empty-input"),
    ],
)
def test_has_active_nodes(nodes, expected) -> None:
    assert has_active_nodes(nodes) is expected


def test_active_leaves_are_the_deepest_active_nodes_in_tree_order() -> None:
    """An active parent yields only its active children; nodes under an inactive
    parent and indeterminate nodes are never reported."""
    tree = (
        make_node(
            "active",
            (
                make_node("active", node_id="a1"),
                make_node("indeterminate", node_id="a2"),
                make_node("active", node_id="a3"),
            ),
            node_id="a",
        ),
        make_node("inactive", (make_node("active", node_id="b1"),), node_id="b"),
        make_node("active", node_id="c"),
        make_node("indeterminate", node_id="d"),
    )

    assert [node.id for node in active_leaves(tree)] == ["a1", "a3", "c"]


@pytest.mark.parametrize(
    "nodes,guidance_blocks,expected",
    [
        pytest.param(
            (make_node("inactive"),),
            ("text",),
            "Memory Bandwidth Analysis: No bottlenecks detected (GL1 / GL2 / EA).",
            id="no-active-nodes",
        ),
        pytest.param(
            (make_node("active"),), (), ACTIVE_FALLBACK_TEXT, id="no-guidance"
        ),
        pytest.param(
            (make_node("active"),), ("",), ACTIVE_FALLBACK_TEXT, id="empty-guidance"
        ),
        pytest.param((make_node("active"),), ("", "text"), None, id="guidance"),
    ],
)
def test_status_line_replaces_guidance_only_when_there_is_none(
    nodes, guidance_blocks, expected
) -> None:
    """With no active node the status text shows; with active nodes the guidance
    shows, or the fallback when every guidance block is empty."""
    result = make_result(nodes=nodes, guidance_blocks=guidance_blocks)

    assert status_line(result) == expected
