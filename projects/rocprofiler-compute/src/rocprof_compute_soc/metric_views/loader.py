# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

"""Read the metric views of an arch. A view lists the metric library ids that each
table of one panel shows, and how the table shows them."""

import copy
import re
from collections import OrderedDict
from typing import Any, Dict, Iterator, List, Tuple

import config
from utils.utils_common import canonical_config_arch, format_table_id, load_yaml

# Kinds of view tables, which are also the data source keys of the panel configs.
METRIC_TABLE = "metric_table"
RAW_CSV_TABLE = "raw_csv_table"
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


def row_metric_ids(row: Dict[str, Any]) -> List[str]:
    """Return the metric ids a row shows: its metric, or the metric of each
    column."""
    if "metric" in row:
        return [row["metric"]]
    return [metric_id for metric_id in row.get("columns", {}).values() if metric_id]
