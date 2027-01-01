# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

"""Unit tests for utils/metrics/expression.py."""

import ast
from unittest.mock import patch

import pytest

from utils.metrics.expression import (
    CodeTransformer,
    InvalidExpressionError,
    build_eval_string,
    columns_read,
)

# =============================================================================
# Tests for utils.metrics.expression
# =============================================================================


class TestExpression:
    """Tests for utils.metrics.expression."""

    def test_build_eval_string_returns_empty_for_empty_equation(self):
        """build_eval_string returns the empty string when given an empty equation."""
        assert build_eval_string("") == ""

    def test_visit_call_raises_for_unknown_function(self):
        """CodeTransformer rejects unsupported function calls."""
        tree = ast.parse("UNKNOWN_FUNC(5)")
        transformer = CodeTransformer()
        with pytest.raises(InvalidExpressionError, match="Unsupported call"):
            transformer.visit(tree)

    def test_visit_call_translates_supported_function_to_helper_name(self):
        """CodeTransformer.visit_Call rewrites MIN to the to_min helper name."""
        transformer = CodeTransformer()
        supported_call = ast.Call(
            func=ast.Name(id="MIN", ctx=ast.Load()),
            args=[ast.Constant(value=5)],
            keywords=[],
        )
        result = transformer.visit_Call(supported_call)
        assert result.func.id == "to_min", f"Expected 'to_min', got: {result.func.id}"

    @pytest.mark.parametrize(
        "formula",
        [
            (
                "100 * SUM(SQ_ACTIVE_INST_SCA)"
                " / SUM(ammolite__GRBM_GUI_ACTIVE_PER_XCD"
                " * ammolite__cu_per_gpu)"
            ),
            (
                "TCC_EA_RDREQ_LEVEL_31 / TCC_EA_RDREQ_31"
                " if (TCC_EA_RDREQ_31 != 0) else TCC_EA_RDREQ_31"
            ),
            "ROUND(AVG(4 * SQ_BUSY_CU_CYCLES), 0)",
        ],
    )
    def test_code_transformer_accepts_legitimate_formulas(
        self,
        formula: str,
    ) -> None:
        """CodeTransformer.generic_visit passes for real metric formulas."""
        tree = ast.parse(formula)
        transformer = CodeTransformer()
        transformer.visit(tree)

    @pytest.mark.parametrize(
        "formula, blocked_node",
        [
            ('"".__class__', "Attribute"),
            ("(lambda: 1)()", "Lambda"),
            ("[x for x in (1,)]", "ListComp"),
            ("(x for x in (1,))", "GeneratorExp"),
            ("{x: 1 for x in (1,)}", "DictComp"),
            ("{x for x in (1,)}", "SetComp"),
        ],
    )
    def test_code_transformer_rejects_unsafe_node_types(
        self,
        formula: str,
        blocked_node: str,
    ) -> None:
        """CodeTransformer.generic_visit raises for disallowed AST node types."""
        tree = ast.parse(formula)
        transformer = CodeTransformer()
        with pytest.raises(InvalidExpressionError, match=blocked_node):
            transformer.visit(tree)

    def test_build_eval_string_warns_on_unsafe_formula(self) -> None:
        """build_eval_string warns and returns empty for unsafe formulas."""
        with patch("utils.metrics.expression.console_warning") as mock_warning:
            result = build_eval_string('"".__class__')
        assert result == ""
        assert mock_warning.called


def test_columns_read_follows_built_in_variables():
    """Columns read through nested built-in variables count too."""
    build_in_vars = {
        "numActiveCUs": "SQ_BUSY_CU_CYCLES / $GRBM_GUI_ACTIVE_PER_XCD",
        "GRBM_GUI_ACTIVE_PER_XCD": "GRBM_GUI_ACTIVE / $num_xcd",
    }

    assert columns_read(
        "raw_pmc_df['TCC_HIT[0]'] / ammolite__numActiveCUs", build_in_vars
    ) == {"TCC_HIT[0]", "SQ_BUSY_CU_CYCLES", "GRBM_GUI_ACTIVE"}
