# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

"""Walks over ML API call trees that do not depend on the tree depth."""

from typing import Iterator, List, Tuple

from ml_api_tracing.analyze.definitions import CallTreeNode


def iter_pre_order(roots: List[CallTreeNode]) -> Iterator[CallTreeNode]:
    """Yield every node, parents before children, siblings in order."""
    pending = list(reversed(roots))
    while pending:
        node = pending.pop()
        yield node
        pending.extend(reversed(node.children))


def iter_post_order(roots: List[CallTreeNode]) -> Iterator[CallTreeNode]:
    """Yield every node, children before parents, siblings in order.

    A node's child list is read before the node is yielded, so the caller may
    replace it while iterating.
    """
    pending = [(root, False) for root in reversed(roots)]
    while pending:
        node, children_done = pending.pop()
        if children_done:
            yield node
            continue
        pending.append((node, True))
        pending.extend((child, False) for child in reversed(node.children))


def iter_call_tree_paths(
    nodes: List[CallTreeNode], parent_path: Tuple[str, ...] = ()
) -> Iterator[Tuple[CallTreeNode, Tuple[str, ...]]]:
    """Yield each node in pre-order with its operator path from the root."""
    pending = [(node, parent_path) for node in reversed(nodes)]
    while pending:
        node, node_parent_path = pending.pop()
        path = node_parent_path + (node.name,)
        yield node, path
        pending.extend((child, path) for child in reversed(node.children))
