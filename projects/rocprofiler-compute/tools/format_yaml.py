#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

"""Write the metric equations of the panel configs, panel collectables and metric
library YAML files in the form that the metric library README describes."""

import argparse
import ast
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import yaml

# =============================================================================
# Configuration - Edit these to accommodate future YAML updates
# =============================================================================

# Path pattern of the panel collectables, whose top-level values are all equations
COLLECTABLES_FILE_PATTERN = "analysis_configs/collectables/"

# Path patterns that contain metric equations to check (substrings matched against path)
EQUATION_FILE_PATTERNS = [
    "analysis_configs/gfx",
    "metric_library/gfx",
    COLLECTABLES_FILE_PATTERN,
]

# Path suffixes to exclude from equation checking
EQUATION_FILE_EXCLUDE_SUFFIXES = [
    "_template.yaml",
]

# Path patterns to skip entirely (substrings matched against path)
SKIP_FILE_PATTERNS = [
    "/build/",
    "profiling_config.yaml",
]

# YAML keys that contain metric equations ("formula" and "peak_empirical" in metric
# library files)
EQUATION_KEYS = {
    "value",
    "avg",
    "min",
    "max",
    "std dev",
    "expr",
    "peak",
    "formula",
    "peak_empirical",
}

# Key of the column titles of a metric_table. The titles use the equation keys, but
# they are not equations.
HEADER_KEY = "header"

# Python names have no $, so a $name variable is read with this prefix.
VARIABLE_PREFIX = "ammolite__"
# Aggregations whose constant factor goes in front of the call, so SUM(x * 2) is
# written 2 * SUM(x).
AGGREGATION_FUNCTIONS = frozenset({"SUM", "MIN", "MAX", "AVG"})
# The text of each operator and how strongly it binds, which decides where an
# equation needs parentheses.
BINARY_OPERATORS = {
    ast.Add: ("+", 1),
    ast.Sub: ("-", 1),
    ast.Mult: ("*", 2),
    ast.Div: ("/", 2),
}
# A number such as 128, 0.5 or 1e9.
NUMBER_RE = re.compile(r"(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?")
# Marks a per-channel template such as TCC_HIT[::_1], which is left as written.
CHANNEL_PLACEHOLDER = "::_"


def normalize_equation(equation: str) -> str:
    """Return a metric equation in the form that the metric library README describes.

    Raises ValueError if the text is not an equation.
    """
    if CHANNEL_PLACEHOLDER in equation:
        return equation
    return _write_equation(_factor_constants(_parse_equation(equation)))


def extract_metric_equations(
    data: Dict[str, Any], path: str = ""
) -> List[Tuple[str, str]]:
    """Return (key path, equation) for each equation in YAML data. Table headers
    are skipped."""
    equations = []

    if isinstance(data, dict):
        for key, value in data.items():
            current_path = f"{path}.{key}" if path else key
            if key == HEADER_KEY:
                continue
            if key in EQUATION_KEYS and isinstance(value, str):
                equations.append((current_path, value))
            elif isinstance(value, dict):
                equations.extend(extract_metric_equations(value, current_path))
            elif isinstance(value, list):
                for i, item in enumerate(value):
                    if isinstance(item, dict):
                        equations.extend(
                            extract_metric_equations(item, f"{current_path}[{i}]")
                        )
    return equations


def file_equations(path: Path, data: Dict[str, Any]) -> List[Tuple[str, str]]:
    """Return (key path, equation) of each equation in the YAML data of a file."""
    if COLLECTABLES_FILE_PATTERN in str(path):
        return [(name, value) for name, value in data.items() if isinstance(value, str)]
    return extract_metric_equations(data)


def check_file(
    path: Path, fix: bool = False, show_diff: bool = False
) -> Tuple[bool, List[str]]:
    """Check a YAML file for formatting issues. Returns (is_valid, issues)."""
    if _should_skip_file(path):
        return True, []

    try:
        with open(path, encoding="utf-8") as f:
            content = f.read()
        data = yaml.safe_load(content)
    except (yaml.YAMLError, OSError, UnicodeDecodeError) as e:
        return False, [f"Failed to parse YAML: {e}"]

    if data is None or not _should_check_equations(path):
        return True, []

    parse_errors = []
    format_issues = []
    fixes = []

    for eq_path, value in file_equations(path, data):
        try:
            normalized = normalize_equation(value)
        except ValueError as e:
            parse_errors.append(f"  {eq_path}: cannot parse equation: {e}\n    {value}")
            continue
        if normalized != value:
            fixes.append((value, normalized))
            format_issues.append(f"  {eq_path}: equation needs normalization")
            if show_diff:
                format_issues.append(f"    - {value}")
                format_issues.append(f"    + {normalized}")

    if fix and fixes:
        with open(path, "w", encoding="utf-8") as f:
            f.write(_apply_fixes(content, fixes))
        format_issues = []

    issues = parse_errors + format_issues
    return not issues, issues


def main() -> int:
    parser = argparse.ArgumentParser(
        description="YAML metric equation formatter for rocprofiler-compute"
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="Check without modifying")
    mode.add_argument("--fix", action="store_true", help="Auto-fix in place")
    mode.add_argument("--diff", action="store_true", help="Show proposed changes")
    parser.add_argument("files", nargs="*", type=Path, help="Files to check")
    parser.add_argument("-v", "--verbose", action="store_true")

    args = parser.parse_args()
    files = args.files or [Path(line.strip()) for line in sys.stdin if line.strip()]

    if not files:
        print("No files to check")
        return 0

    all_valid = True
    total_issues = 0

    for file_path in files:
        if not file_path.exists() or file_path.suffix.lower() not in {".yaml", ".yml"}:
            continue

        is_valid, issues = check_file(file_path, fix=args.fix, show_diff=args.diff)

        if not is_valid:
            all_valid = False
            total_issues += len(issues)
            print(f"{file_path}:")
            for issue in issues:
                print(issue)
        elif args.verbose:
            print(f"{file_path}: OK")

    if not all_valid:
        print(f"\n{total_issues} formatting issue(s) found")
        return 1

    if args.verbose:
        print(f"\nAll {len(files)} files passed format checks")
    return 0


def _should_check_equations(path: Path) -> bool:
    """Return True if the file contains metric equations to check."""
    path_str = str(path)
    for exclude_suffix in EQUATION_FILE_EXCLUDE_SUFFIXES:
        if path_str.endswith(exclude_suffix):
            return False
    for pattern in EQUATION_FILE_PATTERNS:
        if pattern in path_str:
            return True
    return False


def _should_skip_file(path: Path) -> bool:
    """Return True if the file should be skipped entirely."""
    path_str = str(path)
    for pattern in SKIP_FILE_PATTERNS:
        if pattern in path_str:
            return True
    return False


def _apply_fixes(content: str, fixes: List[Tuple[str, str]]) -> str:
    """Replace each original equation with its normalized form in the YAML text."""
    result = content
    for original, normalized in fixes:
        pattern = re.escape(original).replace(r"\ ", r"\s+")
        result = re.sub(pattern, normalized, result, count=1)
    return result


def _parse_equation(equation: str) -> ast.expr:
    """Return the syntax tree of a metric equation. Raises ValueError if the text
    is not an equation."""
    source = " ".join(equation.replace("$", VARIABLE_PREFIX).split())
    try:
        tree = ast.parse(source, mode="eval")
    except SyntaxError as error:
        raise ValueError(f"{error.msg} in {equation!r}") from error
    return _EquationReader(source).visit(tree.body)


def _factor_constants(node: ast.expr) -> ast.expr:
    """Return a copy of the tree with each constant factor of an aggregation in
    front of its call."""
    if isinstance(node, ast.UnaryOp):
        return ast.UnaryOp(node.op, _factor_constants(node.operand))
    if isinstance(node, ast.BinOp):
        return ast.BinOp(
            _factor_constants(node.left), node.op, _factor_constants(node.right)
        )
    if isinstance(node, ast.Call):
        args = [_factor_constants(arg) for arg in node.args]
        return _factor_constant(node.func.id, args)
    return node


def _factor_constant(function: str, args: List[ast.expr]) -> ast.expr:
    """Return the call function(args). SUM(x * 2) becomes 2 * SUM(x), and the same
    for the other aggregations. A number is never negative here, since a minus
    sign is a separate operation, so MIN and MAX keep their meaning."""
    call = ast.Call(ast.Name(function, ast.Load()), args, [])
    if function not in AGGREGATION_FUNCTIONS or len(args) != 1:
        return call
    product = args[0]
    if not isinstance(product, ast.BinOp) or not isinstance(product.op, ast.Mult):
        return call
    for factor, rest in ((product.left, product.right), (product.right, product.left)):
        if isinstance(factor, ast.Constant):
            return ast.BinOp(factor, ast.Mult(), _factor_constant(function, [rest]))
    return call


def _write_equation(
    node: ast.expr, parent_binding: int = 0, is_right: bool = False
) -> str:
    """Write a syntax tree as an equation with only the parentheses it needs.

    An operation needs them when it binds less strongly than its parent. A right
    operand that binds as strongly also keeps them, as in a + (b + c), so the
    order of evaluation stays the same.
    """
    if isinstance(node, ast.Constant):
        return node.text
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.UnaryOp):
        operand_text = _write_equation(node.operand)
        # -(a + b) keeps its parentheses: -a + b is a different equation.
        if isinstance(node.operand, ast.BinOp):
            operand_text = f"({operand_text})"
        return f"-{operand_text}"
    if isinstance(node, ast.BinOp):
        operator, binding = BINARY_OPERATORS[type(node.op)]
        left_text = _write_equation(node.left, binding)
        right_text = _write_equation(node.right, binding, is_right=True)
        operation_text = f"{left_text} {operator} {right_text}"
        if binding < parent_binding or (binding == parent_binding and is_right):
            return f"({operation_text})"
        return operation_text
    args_text = ", ".join(_write_equation(arg) for arg in node.args)
    return f"{node.func.id}({args_text})"


class _EquationReader(ast.NodeTransformer):
    """Check that a Python syntax tree is a metric equation. Give its $name
    variables back their $, and keep the text of each number, such as 1e9."""

    def __init__(self, source: str) -> None:
        self.source = source

    def generic_visit(self, node: ast.AST) -> ast.AST:
        text = ast.get_source_segment(self.source, node).replace(VARIABLE_PREFIX, "$")
        raise ValueError(f"{text!r} is not part of an equation")

    def visit_BinOp(self, node: ast.BinOp) -> ast.BinOp:
        if type(node.op) not in BINARY_OPERATORS:
            return self.generic_visit(node)
        node.left = self.visit(node.left)
        node.right = self.visit(node.right)
        return node

    def visit_UnaryOp(self, node: ast.UnaryOp) -> ast.UnaryOp:
        if not isinstance(node.op, ast.USub):
            return self.generic_visit(node)
        node.operand = self.visit(node.operand)
        return node

    def visit_Call(self, node: ast.Call) -> ast.Call:
        if (
            not isinstance(node.func, ast.Name)
            or VARIABLE_PREFIX in node.func.id
            or node.keywords
            or not node.args
        ):
            return self.generic_visit(node)
        node.args = [self.visit(arg) for arg in node.args]
        return node

    def visit_Name(self, node: ast.Name) -> ast.Name:
        name = node.id
        if name.startswith(VARIABLE_PREFIX):
            name = "$" + name[len(VARIABLE_PREFIX) :]
        # A $ inside a name, as in a$b
        if VARIABLE_PREFIX in name:
            return self.generic_visit(node)
        node.id = name
        return node

    def visit_Constant(self, node: ast.Constant) -> ast.expr:
        text = ast.get_source_segment(self.source, node)
        # Python reads None, True and False as constants, but here they are names.
        if node.value is None or isinstance(node.value, bool):
            return ast.Name(text, ast.Load())
        if not NUMBER_RE.fullmatch(text):
            return self.generic_visit(node)
        node.text = text
        return node


if __name__ == "__main__":
    sys.exit(main())
