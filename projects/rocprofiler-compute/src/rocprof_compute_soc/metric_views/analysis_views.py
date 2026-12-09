# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

"""Build the panel configs that analyze reads from an arch's metric views and its
metric library."""

import ast
from collections import OrderedDict
from typing import Any, Dict, List, Optional, Union

from rocprof_compute_soc.metric_library.loader import (
    METRIC_LIBRARY_PARENT_ARCH,
    MetricLibrary,
    default_metric_library_dir,
)
from rocprof_compute_soc.metric_views.loader import (
    METRIC_TABLE,
    load_views,
    numbered_view_tables,
    row_label,
)
from utils.logger import console_error
from utils.utils_common import PLACEHOLDER_RANGE_KEY, canonical_config_arch

# Columns that show a row's own formula.
MAIN_COLUMNS = ("avg", "value", "expr")
# Columns that aggregate a row's formula over kernels, with their function.
AGGREGATE_COLUMNS = {"min": "MIN", "max": "MAX", "std dev": "STD"}
# Aggregations that a per-kernel formula drops. MIN and MAX stay, because inside a
# formula they compare values, as in MIN(a, b).
KERNEL_AGGREGATES = ("SUM", "AVG")
# A collectable summed over all dispatches has a partner with this suffix, which
# holds one value per dispatch.
PER_DISPATCH_SUFFIX = "_per_dispatch"
# Table fields that the panel config copies unchanged.
TABLE_CONFIG_KEYS = ("title", "header", "source", "columnwise")
# How panel configs write a missing column value.
NO_VALUE = "None"
# The row "peak" value that shows the measured peak instead of the theoretical one.
EMPIRICAL_PEAK = "empirical"
# Python names have no $, so a $name variable is read with this prefix.
VARIABLE_PREFIX = "ammolite__"


def views_to_panel_configs(
    views: Dict[int, Dict[str, Any]],
    metrics: Dict[str, Dict[str, Any]],
    collectables: Dict[str, Dict[str, Any]],
) -> "OrderedDict[int, Dict[str, Any]]":
    """Return the panel configs of an arch's views.

    Args:
        views: The arch's views (loader.load_views()).
        metrics: The arch's MetricLibrary.metrics.
        collectables: The arch's MetricLibrary.collectables.
    """
    per_dispatch = {
        name: name + PER_DISPATCH_SUFFIX
        for name in collectables
        if name + PER_DISPATCH_SUFFIX in collectables
    }
    return OrderedDict(
        (panel_id, _panel_config(panel_id, views[panel_id], metrics, per_dispatch))
        for panel_id in sorted(views)
    )


def arch_panel_configs(arch: str) -> "OrderedDict[int, Dict[str, Any]]":
    """Return arch's panel configs, built from its views and metric library; exit
    with an error for an arch without a metric library, which has no views."""
    if canonical_config_arch(arch) not in METRIC_LIBRARY_PARENT_ARCH:
        console_error("Unsupported arch")
    library = MetricLibrary.load(default_metric_library_dir(), arch)
    return views_to_panel_configs(
        load_views(arch), library.metrics, library.collectables
    )


def _panel_config(
    panel_id: int,
    view: Dict[str, Any],
    metrics: Dict[str, Dict[str, Any]],
    per_dispatch: Dict[str, str],
) -> Dict[str, Any]:
    return {
        "id": panel_id,
        "title": view["view"],
        "data source": [
            {
                table.get("render", METRIC_TABLE): _table_config(
                    table_id, table, metrics, per_dispatch
                )
            }
            for table_id, table in numbered_view_tables(panel_id, view)
        ],
        "metrics_description": _panel_descriptions(view, metrics),
    }


def _table_config(
    table_id: int,
    table: Dict[str, Any],
    metrics: Dict[str, Dict[str, Any]],
    per_dispatch: Dict[str, str],
) -> Dict[str, Any]:
    table_config = {"id": table_id}
    table_config.update({key: table[key] for key in TABLE_CONFIG_KEYS if key in table})
    if "metrics" not in table:
        return table_config
    columns = [column for column in table["header"] if column != "metric"]
    rows = {
        row_label(row, metrics): _row_values(row, columns, metrics, per_dispatch)
        for row in table["metrics"]
    }
    if PLACEHOLDER_RANGE_KEY in table:
        rows[PLACEHOLDER_RANGE_KEY] = table[PLACEHOLDER_RANGE_KEY]
    table_config["metric"] = rows
    return table_config


def _row_values(
    row: Dict[str, Any],
    columns: List[str],
    metrics: Dict[str, Dict[str, Any]],
    per_dispatch: Dict[str, str],
) -> Dict[str, Any]:
    """Return a row's value in each column, in column order."""
    metric = metrics.get(row.get("metric"))
    values = {}
    for column in columns:
        if column in row.get("values", {}):
            values[column] = row["values"][column]
        elif column in row.get("columns", {}):
            metric_id = row["columns"][column]
            values[column] = metrics[metric_id]["formula"] if metric_id else NO_VALUE
        elif column in MAIN_COLUMNS:
            values[column] = _main_formula(row, metric)
        elif column in AGGREGATE_COLUMNS:
            values[column] = _aggregate(column, metric, per_dispatch)
        elif column == "unit":
            values[column] = metric["unit"] if metric else NO_VALUE
        elif column == "peak":
            values[column] = _peak(row, metric)
        elif column == "pct_of_peak":
            values[column] = row.get("pct_of_peak", True)
        else:
            raise ValueError(f"row {row} has no value for column {column!r}")
    return values


def _main_formula(row: Dict[str, Any], metric: Optional[Dict[str, Any]]) -> str:
    """Return the formula a row shows in its main column, rounded if it asks."""
    if metric is None:
        return NO_VALUE
    if "round" in row:
        return f"ROUND({metric['formula']}, {row['round']})"
    return metric["formula"]


def _aggregate(
    column: str, metric: Optional[Dict[str, Any]], per_dispatch: Dict[str, str]
) -> str:
    """Return the column's aggregate over kernels of the metric's per-kernel
    formula."""
    if metric is None:
        return NO_VALUE
    tree = ast.parse(metric["formula"].replace("$", VARIABLE_PREFIX), mode="eval")
    per_kernel = _PerKernelFormula(per_dispatch).visit(tree.body)
    function = ast.Name(AGGREGATE_COLUMNS[column], ast.Load())
    return ast.unparse(ast.Call(function, [per_kernel], [])).replace(
        VARIABLE_PREFIX, "$"
    )


def _peak(row: Dict[str, Any], metric: Optional[Dict[str, Any]]) -> Union[int, str]:
    """Return the peak a row shows: its metric's theoretical or measured peak."""
    field = "peak_empirical" if row.get("peak") == EMPIRICAL_PEAK else "peak"
    if metric is None or field not in metric:
        return NO_VALUE
    return metric[field]


def _panel_descriptions(
    view: Dict[str, Any], metrics: Dict[str, Dict[str, Any]]
) -> Dict[str, str]:
    """Return the description of each row name, from the first row with that
    name."""
    descriptions: Dict[str, str] = {}
    for table in view["tables"]:
        for row in table.get("metrics", []):
            label = row_label(row, metrics)
            metric = metrics.get(row.get("metric"))
            if label not in descriptions and metric is not None:
                descriptions[label] = metric["description"]
    return descriptions


class _PerKernelFormula(ast.NodeTransformer):
    """Turn a formula into its value per kernel. SUM(x) and AVG(x) become x, and a
    collectable summed over all dispatches becomes its per-dispatch partner."""

    def __init__(self, per_dispatch: Dict[str, str]) -> None:
        self.per_dispatch = per_dispatch

    def visit_Call(self, node: ast.Call) -> ast.expr:
        self.generic_visit(node)
        if node.func.id in KERNEL_AGGREGATES and len(node.args) == 1:
            return node.args[0]
        return node

    def visit_Name(self, node: ast.Name) -> ast.Name:
        name = node.id[len(VARIABLE_PREFIX) :]
        if node.id.startswith(VARIABLE_PREFIX) and name in self.per_dispatch:
            return ast.Name(VARIABLE_PREFIX + self.per_dispatch[name], ast.Load())
        return node
