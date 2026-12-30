# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

"""Write the metric description files of an arch from its views and metric library.

The staging file (metric_descriptions/<arch>.yaml) holds each metric's library text
(plain), the text the docs show (rst) and its unit. An rst that differs from plain was
edited by hand, and a sync keeps it. The docs file
(docs/data/metrics/<arch>_metrics.yaml) gets only rst and unit. Both files group the
metrics by view title, table title and metric name.
"""

from pathlib import Path
from typing import Any, Dict, Tuple

import yaml
from ruamel.yaml import YAML

from rocprof_compute_soc.metric_library.loader import (
    MetricLibrary,
    default_metric_library_dir,
)
from rocprof_compute_soc.metric_views.loader import load_views, metric_details

STAGING_DIR = Path(__file__).resolve().parent / "metric_descriptions"
DOCS_DIR = Path(__file__).resolve().parents[2] / "docs" / "data" / "metrics"
# Writes the description files with their quotes and without wrapping long lines.
ROUND_TRIP_YAML = YAML(typ="rt")
ROUND_TRIP_YAML.preserve_quotes = True
ROUND_TRIP_YAML.width = 4096
ROUND_TRIP_YAML.indent(mapping=2, sequence=2, offset=0)


def sync_arch(arch: str, staging_dir: Path, docs_dir: Path) -> None:
    """Write the staging and docs files of an arch from its views and metric library."""
    library = MetricLibrary.load(default_metric_library_dir(), arch)
    details = metric_details(load_views(arch), library.metrics)
    staging_file = staging_dir / f"{arch}.yaml"
    staged = {}
    if staging_file.exists():
        staged = yaml.safe_load(staging_file.read_text(encoding="utf-8")) or {}
    descriptions = describe_metrics(details, staged)
    docs = {
        view_title: {
            table_title: {
                name: {key: value for key, value in entry.items() if key != "plain"}
                for name, entry in metrics.items()
            }
            for table_title, metrics in tables.items()
        }
        for view_title, tables in descriptions.items()
    }
    _save_yaml(descriptions, staging_file)
    _save_yaml(docs, docs_dir / f"{arch}_metrics.yaml")


def describe_metrics(
    details: Dict[str, Tuple[str, str, str]],
    staged: Dict[str, Dict[str, Dict[str, Dict[str, Any]]]],
) -> Dict[str, Dict[str, Dict[str, Dict[str, str]]]]:
    """Return the plain text, rst and unit of each metric, by view title, table title
    and metric name. A metric keeps its hand-edited rst from the staging file.

    Args:
        details: The arch's metric_details(): name, unit and description by id.
        staged: The staging file: the plain text and rst of the last sync.
    """
    descriptions: Dict[str, Dict[str, Dict[str, Dict[str, str]]]] = {}
    for metric_id, (name, unit, plain) in details.items():
        # A view id (block) or a table id (block.table) is not a metric.
        if metric_id.count(".") != 2:
            continue
        table_id = metric_id.rpartition(".")[0]
        view_title = details[table_id.partition(".")[0]][0]
        table_title = details[table_id][0]
        metrics = descriptions.setdefault(view_title, {}).setdefault(table_title, {})
        if name in metrics:
            raise ValueError(
                f"{view_title}, {table_title}: two metrics are named {name!r}"
            )
        entry = {"plain": plain, "rst": plain}
        previous = staged.get(view_title, {}).get(table_title, {}).get(name)
        if previous and previous["rst"] != previous["plain"]:
            entry["rst"] = previous["rst"]
        if unit:
            entry["unit"] = unit
        metrics[name] = entry
    return descriptions


def _save_yaml(data: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        ROUND_TRIP_YAML.dump(data, f)
