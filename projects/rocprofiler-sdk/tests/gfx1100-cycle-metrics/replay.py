# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Replay recorded full-cycle inputs against the actual SDK definitions."""

import ast
import operator
from pathlib import Path
from typing import Any, Dict

from ruamel.yaml import YAML

OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}


def load_definitions(path: Path, architecture: str) -> Dict[str, Dict[str, Any]]:
    """Read exactly one definition per counter for the requested architecture."""
    config = YAML(typ="safe").load(path.read_text(encoding="utf-8"))
    result = {}
    for counter in config["rocprofiler-sdk"]["counters"]:
        for definition in counter["definitions"]:
            if architecture in definition["architectures"]:
                if counter["name"] in result:
                    raise ValueError(f"Duplicate definition: {counter['name']}")
                result[counter["name"]] = definition
    return result


def evaluate(expression: str, raw: Dict[str, float]) -> float:
    """Evaluate this fixture's sums/maxima after native instance reduction."""
    return evaluate_node(ast.parse(expression, mode="eval").body, raw)


def evaluate_node(node: ast.AST, raw: Dict[str, float]) -> float:
    """Reject every AST form except arithmetic and the documented reductions."""
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.Name):
        return raw[node.id]
    if isinstance(node, ast.BinOp) and type(node.op) in OPERATORS:
        return OPERATORS[type(node.op)](
            evaluate_node(node.left, raw), evaluate_node(node.right, raw)
        )
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        if node.func.id == "reduce" and len(node.args) == 2:
            counter, reduction = node.args
            if isinstance(counter, ast.Name) and isinstance(reduction, ast.Name):
                if reduction.id in ("sum", "max"):
                    return raw[counter.id]
    raise ValueError(f"Unsupported fixture expression: {ast.dump(node)}")
