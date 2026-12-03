# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

"""AST transformation and expression-building helpers."""

import ast
import re
from typing import Dict, FrozenSet, Set, Union

from utils.logger import console_warning
from utils.utils_common import SUPPORTED_FIELD
from utils.utils_counter_defs import AMMOLITE_VAR_RE, SUPPORTED_DENOM

RAW_PMC_COLUMN_RE = re.compile(r"raw_pmc_df\[['\"]([^'\"]+)['\"]\]")


class InvalidExpressionError(ValueError):
    """Raised when a metric formula contains disallowed AST constructs."""


# ast.Attribute is deliberately omitted — it enables dunder-chain escapes.
ALLOWED_AST_NODES: FrozenSet[type] = frozenset({
    ast.Module,
    ast.Expr,
    ast.Expression,
    ast.Constant,
    ast.Name,
    ast.Tuple,
    ast.List,
    ast.BinOp,
    ast.UnaryOp,
    ast.Compare,
    ast.BoolOp,
    ast.IfExp,
    ast.Call,
    ast.keyword,
    ast.Subscript,
    ast.Slice,
    ast.Load,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.FloorDiv,
    ast.Mod,
    ast.Pow,
    ast.BitOr,
    ast.BitAnd,
    ast.BitXor,
    ast.LShift,
    ast.RShift,
    ast.Invert,
    ast.USub,
    ast.UAdd,
    ast.Not,
    ast.Eq,
    ast.NotEq,
    ast.Lt,
    ast.Gt,
    ast.LtE,
    ast.GtE,
    ast.In,
    ast.NotIn,
    ast.Is,
    ast.IsNot,
    ast.And,
    ast.Or,
})

SUPPORTED_CALL: Dict[str, str] = {
    # If the below has a single arg, like(expr), it is an aggr,
    # in which case it turns into a pandas function.
    # If it has args like a list [], it turns into a Python function.
    "MIN": "to_min",
    "MAX": "to_max",
    # simple aggr
    "AVG": "to_avg",
    "MEDIAN": "to_median",
    "STD": "to_std",
    # functions apply to whole column of df or a single value
    "TO_INT": "to_int",
    "SUM": "to_sum",
    # Support the below with 2 inputs
    "ROUND": "to_round",
    "QUANTILE": "to_quantile",
    "MOD": "to_mod",
    # String concatenation operation
    "CONCAT": "to_concat",
}


class CodeTransformer(ast.NodeTransformer):
    """Python AST visitor to transform user equation strings to df format."""

    def generic_visit(self, node: ast.AST) -> ast.AST:
        if type(node) not in ALLOWED_AST_NODES:
            raise InvalidExpressionError(
                f"Disallowed expression element: {type(node).__name__}"
            )
        return super().generic_visit(node)

    def visit_Call(self, node: ast.Call) -> ast.Call:
        if isinstance(node.func, ast.Name):
            if node.func.id not in SUPPORTED_CALL:
                raise InvalidExpressionError(f"Unsupported call: {node.func.id}")
            self.generic_visit(node)
            node.func.id = SUPPORTED_CALL[node.func.id]
        else:
            self.generic_visit(node)
        return node

    def visit_IfExp(self, node: ast.IfExp) -> ast.Expr:
        self.generic_visit(node)

        if isinstance(node.body, ast.Constant):
            raise InvalidExpressionError(
                "IF body must contain a df['column'] expression, not a literal"
            )

        new_node = ast.Expr(
            value=ast.Call(
                func=ast.Attribute(value=node.body, attr="where", ctx=ast.Load()),
                args=[node.test, node.orelse],
                keywords=[],
            )
        )
        return new_node

    # NB:
    # visit_Name is for replacing HW counter to its df expr. In this way, we
    # could support any HW counter names, which is easier than regex.
    #
    # There are 2 limitations:
    #   - It is not straightforward to support types other than simple column
    #     in df, such as [], (). If we need to support those, have to implement
    #     in correct way or work around.
    #   - The 'raw_pmc_df' is hack code. For other data sources, like wavefront
    #     data,We need to think about template or pass it as a parameter.
    def visit_Name(self, node: ast.Name) -> Union[ast.Name, ast.Subscript]:
        self.generic_visit(node)
        if (not node.id.startswith("ammolite__")) and (not node.id in SUPPORTED_CALL):
            return ast.Subscript(
                value=ast.Name(id="raw_pmc_df", ctx=ast.Load()),
                slice=ast.Constant(value=node.id),
                ctx=ast.Load(),
            )
        return node


def transform_expression(
    ast_node: ast.AST,
    source: str,
) -> bool:
    """Run CodeTransformer on *ast_node*, warning on invalid formulas.

    Returns True on success, False when the expression was rejected.
    """
    transformer = CodeTransformer()
    try:
        transformer.visit(ast_node)
    except InvalidExpressionError as exc:
        console_warning(f"Invalid metric expression '{source}': {exc}")
        return False
    return True


# Eval strings of the valid equations translated so far; invalid ones are not
# stored, so they warn on every call. Analyze translates the same formulas for
# every kernel and pass table, so each is parsed only once.
_EVAL_STRINGS: Dict[str, str] = {}


def build_eval_string(equation: str) -> str:
    """
    Convert user defined equation string to eval executable string.
    For example,
        input:
            100 * SUM(SQ_ACTIVE_INST_SCA) / SUM(GRBM_GUI_ACTIVE * $numCU)
        output:
            100 * to_sum(
                raw_pmc_df["SQ_ACTIVE_INST_SCA"]
            ) / to_sum(
                raw_pmc_df["GRBM_GUI_ACTIVE"] *
                ammolite__numCU
            )
        input:
            SUM(TCC_EA_RDREQ_LEVEL_31) / SUM(TCC_EA_RDREQ_31)
        output:
            to_sum(
                raw_pmc_df["TCC_EA_RDREQ_LEVEL_31"]
            ) / to_sum(
                raw_pmc_df["TCC_EA_RDREQ_31"]
            )
        We can not handle the below for now:
        input:
            AVG(
                (
                    0
                    if (TCC_EA_RDREQ_31 == 0)
                    else (
                        TCC_EA_RDREQ_LEVEL_31 /
                        TCC_EA_RDREQ_31
                    )
                )
            )
        But potential workaround is:
        output:
            to_avg(
                raw_pmc_df["TCC_EA_RDREQ_31"].where(
                    raw_pmc_df["TCC_EA_RDREQ_31"] == 0,
                    raw_pmc_df["TCC_EA_RDREQ_LEVEL_31"] /
                    raw_pmc_df["TCC_EA_RDREQ_31"]
                )
            )
    """
    if not equation:
        return ""

    key = str(equation)
    if key in _EVAL_STRINGS:
        return _EVAL_STRINGS[key]
    equation_string = key

    # build-in variable starts with '$', python can not handle it.
    # replace '$' with 'ammolite__'.
    equation_string = re.sub(r"\$", "ammolite__", equation_string)

    # convert equation string to intermediate expression in df array format
    ast_node = ast.parse(equation_string)
    if not transform_expression(ast_node, equation):
        return ""

    # correct column name/label in df with [], such as TCC_HIT[0],
    # the target is df['TCC_HIT[0]']
    eval_string = re.sub(r"\'\]\[(\d+)\]", r"[\g<1>]']", ast.unparse(ast_node))
    _EVAL_STRINGS[key] = eval_string
    return eval_string


def columns_read(eval_string: str, build_in_vars: Dict[str, str]) -> Set[str]:
    """Return the raw_pmc_df columns an eval string reads. Columns that its
    built-in variables read count too."""
    columns = set(RAW_PMC_COLUMN_RE.findall(eval_string))
    pending = set(AMMOLITE_VAR_RE.findall(eval_string))
    seen: Set[str] = set()
    while pending:
        name = pending.pop()
        seen.add(name)
        if name not in build_in_vars:
            continue
        builtin_string = build_eval_string(build_in_vars[name])
        columns.update(RAW_PMC_COLUMN_RE.findall(builtin_string))
        pending.update(set(AMMOLITE_VAR_RE.findall(builtin_string)) - seen)
    return columns


def update_denominator_string(equation: str, normal_unit: str) -> str:
    """Update $denom in equation with runtime normalization unit."""
    if not equation:
        return ""

    equation_string = str(equation)
    if normal_unit in SUPPORTED_DENOM.keys():
        equation_string = re.sub(
            r"\$denom",
            SUPPORTED_DENOM[normal_unit],
            equation_string,
        )
    return equation_string


def update_normal_unit_string(equation: str, normal_unit: str) -> str:
    """
    Update $normUnit in equation with runtime normalization unit.
    It is string replacement for display only.
    """

    # TODO: We might want to do it for subtitle contains $normUnit
    if not equation:
        return ""

    return re.sub(
        r"\((?P<PREFIX>\w*)\s+\+\s+(\$normUnit\))",
        rf"\g<PREFIX> {re.sub('_', ' ', normal_unit)}",
        str(equation),
    )


def build_metric_value_string(
    dfs: dict,
    dfs_type: dict,
    normal_unit: str,
) -> None:
    """Apply the real eval string to its field in the metric_table df."""
    for table_id, df in dfs.items():
        if dfs_type[table_id] == "metric_table":
            for expr in df.columns:
                if expr in SUPPORTED_FIELD:
                    # NB: apply all build-in before building the whole string
                    df[expr] = df[expr].apply(
                        update_denominator_string,
                        normal_unit=normal_unit,
                    )

                    # NB: there should be a faster way to do with single apply
                    if not df.empty:
                        for i in range(df.shape[0]):
                            row_idx_label = df.index.to_list()[i]
                            if expr.lower() != "alias":
                                df.at[row_idx_label, expr] = build_eval_string(
                                    df.at[row_idx_label, expr],
                                )

                elif expr.lower() == "unit" or expr.lower() == "units":
                    df[expr] = df[expr].apply(
                        update_normal_unit_string,
                        normal_unit=normal_unit,
                    )
