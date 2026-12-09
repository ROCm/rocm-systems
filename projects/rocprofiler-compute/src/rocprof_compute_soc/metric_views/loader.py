# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

"""Read the metric views of an arch. A view lists the metric library ids that each
table of one panel shows, and how the table shows them. Profile imports this module,
so it uses only the standard library and project code."""

import copy
import re
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Set, Tuple, Union

import config
from rocprof_compute_soc.metric_library.loader import METRIC_LIBRARY_PARENT_ARCH
from utils.logger import console_error, console_warning
from utils.utils_common import (
    INVALID_BLOCK_HINT,
    METRIC_ID_RE,
    METRIC_LIBRARY_ID_RE,
    PLACEHOLDER_RANGE_KEY,
    ROOFLINE_PANEL_ID,
    canonical_config_arch,
    convert_metric_id_to_panel_info,
    format_block_id,
    format_table_id,
    load_yaml,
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


def iter_view_metrics(
    views: Dict[int, Dict[str, Any]],
) -> Iterator[Tuple[str, Dict[str, Any]]]:
    """Yield each metric of the views with its metric view id, such as 18.2.3."""
    for table_id, table in iter_metric_tables(views):
        for index, entry in enumerate(table["metrics"]):
            yield f"{format_table_id(table_id)}.{index}", entry


def iter_metric_tables(
    views: Dict[int, Dict[str, Any]],
) -> Iterator[Tuple[int, Dict[str, Any]]]:
    """Yield each metric table of an arch's views with its table id."""
    for panel_id, view in views.items():
        for table_id, table in numbered_view_tables(panel_id, view):
            if table.get("render", METRIC_TABLE) == METRIC_TABLE:
                yield table_id, table


def view_metric_ids(views: Dict[int, Dict[str, Any]]) -> List[str]:
    """Return the metric library ids that the views show, once each, in view
    order."""
    return list(dict.fromkeys(entry["metric"] for _, entry in iter_view_metrics(views)))


def metric_label(entry: Dict[str, Any], metrics: Dict[str, Dict[str, Any]]) -> str:
    """Return the name a metric shows: its label, or its name in the library."""
    if "label" in entry:
        return entry["label"]
    return metrics[entry["metric"]]["name"]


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
    return dict(MetricIdMap.for_arch(arch).panel_aliases)


def get_arch_alias_to_panel_id(arch: str) -> Dict[str, str]:
    """Return -b alias -> panel number, for the panels that have an alias."""
    return {
        alias: pid for pid, alias in get_arch_panel_id_to_alias(arch).items() if alias
    }


def check_block_args(block_args: List[str], arch: str) -> None:
    """Check the -b arguments of a command. An unknown metric id or alias is an
    error. A metric view id of a metric is deprecated and gets a warning."""
    id_map = MetricIdMap.for_arch(arch)
    aliases = get_arch_alias_to_panel_id(arch)
    for arg in map(str, block_args):
        if METRIC_LIBRARY_ID_RE.match(arg):
            if not id_map.view_ids(arg):
                console_error(
                    f"Unknown metric id {arg!r} for {canonical_config_arch(arch)}."
                    f"{INVALID_BLOCK_HINT}"
                )
        elif not METRIC_ID_RE.match(arg):
            if arg not in aliases:
                console_error(f"Invalid --block value {arg!r}.{INVALID_BLOCK_HINT}")
        elif not id_map.is_view_id(arg):
            console_warning(f"Skipping {arg}: not in the {arch} metric views")
        elif arg.count(".") == 2:
            console_warning(
                f"Metric view id {arg!r} is deprecated. "
                f"Use metric id {id_map.library_id(arg)!r} instead."
            )


def selected_library_ids(block_args: List[str], arch: str) -> List[str]:
    """Return the metric library ids that -b arguments select, once each. A metric
    id selects itself, and a block, table or metric view id or a block alias selects
    the metrics it holds."""
    id_map = MetricIdMap.for_arch(arch)
    aliases = get_arch_alias_to_panel_id(arch)
    library_ids: List[str] = []
    for arg in map(str, block_args):
        view_id = aliases.get(arg, arg)
        if METRIC_LIBRARY_ID_RE.match(arg):
            library_ids.append(arg)
        elif METRIC_ID_RE.match(view_id):
            library_ids.extend(id_map.library_ids(view_id))
    return list(dict.fromkeys(library_ids))


def selected_view_ids(block_args: List[str], arch: Optional[str]) -> List[str]:
    """Return the metric view ids that -b arguments select. A metric id selects
    each metric that shows it, and a block alias selects its block. Arguments
    that select nothing are left out, and without an arch only metric view ids
    select."""
    aliases = get_arch_alias_to_panel_id(arch) if arch else {}
    view_ids: List[str] = []
    for arg in map(str, block_args):
        if METRIC_LIBRARY_ID_RE.match(arg):
            if arch:
                view_ids.extend(MetricIdMap.for_arch(arch).view_ids(arg))
        elif arg in aliases:
            view_ids.append(aliases[arg])
        elif METRIC_ID_RE.match(arg):
            view_ids.append(arg)
    return view_ids


def selected_panel_ids(block_args: List[str], arch: Optional[str]) -> Set[int]:
    """Return the panel ids that -b arguments select, such as {200, 1100}."""
    if not block_args:
        return set()
    return {
        int(convert_metric_id_to_panel_info(view_id)[0])
        for view_id in selected_view_ids(block_args, arch)
    }


def selects_roofline(block_args: Optional[List[str]], arch: Optional[str]) -> bool:
    """Return True if -b selects nothing, which means every block, or selects the
    roofline block."""
    return not block_args or ROOFLINE_PANEL_ID in selected_panel_ids(block_args, arch)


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
    rows = [(metric_label(row, metrics), row) for row in table["metrics"]]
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


def _normalized_view_id(view_id: str) -> str:
    """Return a metric view id without leading zeros, such as 4.1.7 for 04.1.7."""
    return ".".join(str(int(part)) for part in view_id.split("."))


class MetricIdMap:
    """The metric view ids of an arch and the metric library id of each metric.

    A metric view id names a block such as 18, a table such as 18.4 or a metric such
    as 18.4.0 by its place in the metric views. Metric view ids are deprecated.
    for_arch() builds the map of each arch once.
    """

    _by_arch: Dict[Tuple[Optional[str], Path], "MetricIdMap"] = {}

    def __init__(self, views: Dict[int, Dict[str, Any]]) -> None:
        self.panel_aliases = {
            format_block_id(panel_id): view.get("alias") or ""
            for panel_id, view in views.items()
        }
        self._view_ids = set(self.panel_aliases)
        # Metric view id of each metric -> its metric library id
        self._library_id_of: Dict[str, str] = {}
        # Metric library id -> the metric view ids that show it
        self._view_ids_of: Dict[str, List[str]] = {}
        # Tables that analyze repeats for each channel. Each shows one metric.
        self._per_channel_tables: Set[str] = set()
        for table_id, table in iter_metric_tables(views):
            table_view_id = format_table_id(table_id)
            self._view_ids.add(table_view_id)
            if PLACEHOLDER_RANGE_KEY in table:
                self._per_channel_tables.add(table_view_id)
            for index, entry in enumerate(table["metrics"]):
                view_id = f"{table_view_id}.{index}"
                self._view_ids.add(view_id)
                self._library_id_of[view_id] = entry["metric"]
                # A per-channel metric is shown by its whole table
                shown_by = (
                    table_view_id
                    if table_view_id in self._per_channel_tables
                    else view_id
                )
                self._view_ids_of.setdefault(entry["metric"], []).append(shown_by)

    @classmethod
    def for_arch(cls, arch: str) -> "MetricIdMap":
        """Return the map of arch, built from its metric views on first use."""
        key = (canonical_config_arch(arch), config.metric_views_dir)
        if key not in cls._by_arch:
            cls._by_arch[key] = cls(load_views(arch))
        return cls._by_arch[key]

    def library_id(self, view_id: str) -> Optional[str]:
        """Return the metric library id of a metric view id of a metric, or None.
        Each channel of a per-channel table shows the metric of its table."""
        table_view_id, _, _ = _normalized_view_id(view_id).rpartition(".")
        if table_view_id in self._per_channel_tables:
            return self._library_id_of[f"{table_view_id}.0"]
        return self._library_id_of.get(_normalized_view_id(view_id))

    def library_ids(self, view_id: str) -> List[str]:
        """Return the metric library ids of a block, table or metric view id, once
        each, in view order."""
        view_id = _normalized_view_id(view_id)
        if self.library_id(view_id) is not None:
            return [self.library_id(view_id)]
        return list(
            dict.fromkeys(
                library_id
                for metric_view_id, library_id in self._library_id_of.items()
                if metric_view_id.startswith(view_id + ".")
            )
        )

    def view_ids(self, library_id: str) -> List[str]:
        """Return the metric view ids that show a metric library id, in view
        order."""
        return list(self._view_ids_of.get(library_id, []))

    def is_view_id(self, view_id: str) -> bool:
        """Return True if the metric views have this block, table or metric."""
        return (
            _normalized_view_id(view_id) in self._view_ids
            or self.library_id(view_id) is not None
        )
