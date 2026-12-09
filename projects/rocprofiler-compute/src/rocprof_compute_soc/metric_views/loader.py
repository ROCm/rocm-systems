# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

"""Read the metric views of an arch. A view lists the metric library ids that each
table of one panel shows, and how the table shows them. Profile imports this module,
so it uses only the standard library and project code."""

import copy
import re
from collections import OrderedDict
from typing import Any, Dict, Iterator, List, Optional, Set, Tuple, Union

import config
from rocprof_compute_soc.metric_library.loader import METRIC_LIBRARY_PARENT_ARCH
from utils.logger import console_error
from utils.utils_common import (
    INVALID_BLOCK_HINT,
    METRIC_ID_RE,
    PLACEHOLDER_RANGE_KEY,
    canonical_config_arch,
    convert_metric_id_to_panel_info,
    format_table_id,
    load_yaml,
    resolve_block_token,
)

# Kinds of view tables, which are also the data source keys of the panel configs.
METRIC_TABLE = "metric_table"
RAW_CSV_TABLE = "raw_csv_table"
# The per-channel table size that the machine's number of L2 channels sets.
TOTAL_L2_CHANNELS = "$total_l2_chan"
# A view file is named after its panel id, e.g. 0300_memory_chart.yaml.
VIEW_FILE_RE = re.compile(r"^(\d\d00)_[a-z0-9_]+\.yaml$")
# The views that every arch shows, by panel id. They show the workload's CSV files,
# not metrics.
BUILT_IN_VIEWS: Dict[int, Dict[str, Any]] = {
    0: {
        "view": "Top Stats",
        "alias": "topstats",
        "tables": [
            {
                "render": RAW_CSV_TABLE,
                "title": "Top Kernels",
                "source": "pmc_kernel_top.csv",
            },
            {
                "render": RAW_CSV_TABLE,
                "title": "Dispatch List",
                "source": "pmc_dispatch_info.csv",
            },
        ],
    },
    100: {
        "view": "System Info",
        "alias": "sysinfo",
        "tables": [
            {
                "render": RAW_CSV_TABLE,
                "title": "System Info",
                "source": "sysinfo.csv",
                "columnwise": True,
            }
        ],
    },
}


def load_views(arch: str) -> "OrderedDict[int, Dict[str, Any]]":
    """Return the views of arch, built-in ones included, sorted by panel id."""
    views = copy.deepcopy(BUILT_IN_VIEWS)
    arch_dir = config.metric_views_dir / canonical_config_arch(arch)
    for path in sorted(arch_dir.glob("*.yaml")):
        match = VIEW_FILE_RE.match(path.name)
        if match is None:
            raise ValueError(
                f"{path}: a view file is named after its panel id, "
                "e.g. 0300_memory_chart.yaml"
            )
        views[int(match.group(1))] = load_yaml(path)
    return OrderedDict(sorted(views.items()))


def numbered_view_tables(
    panel_id: int, view: Dict[str, Any]
) -> Iterator[Tuple[int, Dict[str, Any]]]:
    """Yield each table of a view with its table id: the panel id plus the table's
    position."""
    for index, table in enumerate(view["tables"]):
        yield panel_id + index + 1, table


def iter_view_rows(
    views: Dict[int, Dict[str, Any]],
) -> Iterator[Tuple[str, Dict[str, Any]]]:
    """Yield each metric table row of the views with its numeric id, such as
    "18.2.3"."""
    for panel_id, view in views.items():
        for table_id, table in numbered_view_tables(panel_id, view):
            if table.get("render", METRIC_TABLE) != METRIC_TABLE:
                continue
            for index, row in enumerate(table["metrics"]):
                yield f"{format_table_id(table_id)}.{index}", row


def view_metric_ids(views: Dict[int, Dict[str, Any]]) -> List[str]:
    """Return the metric ids that the views show, once each, in view order."""
    return list(
        dict.fromkeys(
            metric_id
            for _, row in iter_view_rows(views)
            for metric_id in row_metric_ids(row)
        )
    )


def row_metric_ids(row: Dict[str, Any]) -> List[str]:
    """Return the metric ids a row shows: its metric, or the metric of each
    column."""
    if "metric" in row:
        return [row["metric"]]
    return [metric_id for metric_id in row.get("columns", {}).values() if metric_id]


def row_label(row: Dict[str, Any], metrics: Dict[str, Dict[str, Any]]) -> str:
    """Return the name a row shows: its label, or its metric's name.

    A row with a metric per column has no single metric name, so it needs a label.
    """
    if "label" in row:
        return row["label"]
    return metrics[row["metric"]]["name"]


def metric_details(
    views: Dict[int, Dict[str, Any]],
    metrics: Dict[str, Dict[str, Any]],
    sys_info: Optional[Dict[str, Any]],
) -> Dict[str, Tuple[str, str, str]]:
    """Map the block, table and metric ids of the views to (name, unit,
    description). Without sys_info, per-channel tables have no metrics.

    Args:
        views: The arch's views (load_views()).
        metrics: The arch's MetricLibrary.metrics.
        sys_info: The machine's specs, which give the number of channels.
    """
    details = {}
    for panel_id, view in views.items():
        details[str(panel_id // 100)] = (view["view"], "", "")
        for table_id, table in numbered_view_tables(panel_id, view):
            if table.get("render", METRIC_TABLE) == METRIC_TABLE:
                details.update(_table_details(table_id, table, metrics, sys_info))
    return details


def get_arch_panel_id_to_alias(arch: str) -> Dict[str, str]:
    """Return panel number -> -b alias of arch's views, "" for a view without one;
    {} for an arch without a metric library, which has no views."""
    if canonical_config_arch(arch) not in METRIC_LIBRARY_PARENT_ARCH:
        return {}
    return {
        str(panel_id // 100): view.get("alias") or ""
        for panel_id, view in load_views(arch).items()
    }


def get_arch_alias_to_panel_id(arch: str) -> Dict[str, str]:
    """Return -b alias -> panel number, for the panels that have an alias."""
    return {
        alias: pid for pid, alias in get_arch_panel_id_to_alias(arch).items() if alias
    }


def convert_filter_blocks_to_panel_ids(
    filter_blocks: List[str], arch: Optional[str] = None
) -> Set[int]:
    """Inverse of convert_metric_id_to_panel_info: map metric ids like
    "2" or "11.1" to the set of file_id integers (e.g. {200, 1100}).
    Tokens that are not metric ids are looked up as panel aliases (e.g.
    "lds", "roofline") for the given arch.
    """
    alias_map: dict[str, str] = (
        get_arch_alias_to_panel_id(arch)
        if arch and any(not METRIC_ID_RE.match(str(bid)) for bid in filter_blocks)
        else {}
    )
    resolved: set[int] = set()
    for bid in filter_blocks:
        metric_id = resolve_block_token(str(bid), alias_map)
        if metric_id is None:
            console_error(f"Invalid --block value {str(bid)!r}.{INVALID_BLOCK_HINT}")
        resolved.add(int(convert_metric_id_to_panel_info(metric_id)[0]))
    return resolved


def _table_details(
    table_id: int,
    table: Dict[str, Any],
    metrics: Dict[str, Dict[str, Any]],
    sys_info: Optional[Dict[str, Any]],
) -> Dict[str, Tuple[str, str, str]]:
    """Map the id of a metric table and of each of its metrics to (name, unit,
    description)."""
    table_key = format_table_id(table_id)
    details = {table_key: (table["title"], "", "")}
    for index, (name, row) in enumerate(_named_rows(table, metrics, sys_info)):
        metric = metrics.get(row.get("metric"))
        unit = ""
        if "unit" in table["header"] and metric is not None:
            unit = row.get("values", {}).get("unit", metric["unit"])
        description = " ".join(metric["description"].split()) if metric else ""
        details[f"{table_key}.{index}"] = (name, unit, description)
    return details


def _named_rows(
    table: Dict[str, Any],
    metrics: Dict[str, Dict[str, Any]],
    sys_info: Optional[Dict[str, Any]],
) -> List[Tuple[str, Dict[str, Any]]]:
    """Return each row of a metric table with the name it shows. A per-channel
    table has a row for each channel, and none without sys_info."""
    rows = [(row_label(row, metrics), row) for row in table["metrics"]]
    channels = table.get(PLACEHOLDER_RANGE_KEY)
    if channels is None:
        return rows
    if sys_info is None:
        return []
    return [
        (name.replace(placeholder, str(channel)), row)
        for placeholder, count in channels.items()
        for name, row in rows
        for channel in range(_channel_count(count, sys_info))
    ]


def _channel_count(count: Union[int, str], sys_info: Dict[str, Any]) -> int:
    """Return the number of channels of a per-channel table: a number, or the
    machine's number of L2 channels."""
    if isinstance(count, int):
        return count
    if count != TOTAL_L2_CHANNELS:
        console_error(f'Built-in var "{count}" is not supported')
    return int(sys_info["total_l2_chan"])
