# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

"""Unit tests for metric_views/loader.py: reading the view files of an arch."""

import pytest

import config
from rocprof_compute_soc.metric_views import loader

# A view file with a metric table and a table with a metric per column.
VIEW_TEXT = """\
view: Compute
tables:
- title: Pipeline
  header:
    metric: Metric
    avg: Avg
  metrics:
  - metric: toy.ipc
  - metric: toy.busy
- title: Per Channel
  header:
    metric: Metric
    read: Read
    write: Write
  metrics:
  - label: Channel ::_1
    columns:
      read: toy.rd
      write: null
"""


# Made-up views with a raw CSV table, a metric table and a per-channel table.
LISTED_VIEWS = {
    0: {
        "view": "Top Stats",
        "tables": [{"render": "raw_csv_table", "title": "Top Kernels"}],
    },
    1100: {
        "view": "Compute",
        "tables": [
            {
                "title": "Pipeline",
                "header": {"metric": "Metric", "avg": "Avg", "unit": "Unit"},
                "metrics": [
                    {"metric": "toy.ipc"},
                    {"label": "Read Rate", "metric": "toy.rd"},
                ],
            },
            {
                "title": "Per Channel",
                "header": {"metric": "Metric", "read": "Read"},
                "placeholder_range": {"::_1": "$total_l2_chan"},
                "metrics": [{"label": "Channel ::_1", "columns": {"read": "toy.rd"}}],
            },
        ],
    },
}
# Library metrics of LISTED_VIEWS.
LISTED_METRICS = {
    "toy.ipc": {
        "name": "IPC",
        "unit": "Instr/cycle",
        "description": "Instructions\n  per cycle.",
    },
    "toy.rd": {"name": "Read", "unit": "GB/s", "description": "Read bandwidth."},
}


def write_view(views_dir, file_name):
    """Write VIEW_TEXT as a gfx942 view file under views_dir."""
    path = views_dir / "gfx942" / file_name
    path.parent.mkdir(parents=True)
    path.write_text(VIEW_TEXT, encoding="utf-8")


def test_load_views_numbers_rows_by_position(tmp_path, monkeypatch):
    """The built-in views come first, the file name gives the panel id, and a row
    id is its table's position and its own."""
    monkeypatch.setattr(config, "metric_views_dir", tmp_path)
    write_view(tmp_path, "1100_compute.yaml")

    views = loader.load_views("gfx942")

    assert list(views) == [0, 100, 1100]
    assert [
        (row_id, loader.row_metric_ids(row))
        for row_id, row in loader.iter_view_rows(views)
    ] == [
        ("11.1.0", ["toy.ipc"]),
        ("11.1.1", ["toy.busy"]),
        ("11.2.0", ["toy.rd"]),
    ]


def test_load_views_rejects_a_file_name_without_a_panel_id(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "metric_views_dir", tmp_path)
    write_view(tmp_path, "compute.yaml")

    with pytest.raises(ValueError, match="named after its panel id"):
        loader.load_views("gfx942")


def test_get_arch_alias_to_panel_id_maps_view_aliases_to_block_ids(monkeypatch):
    """A view without an alias has none, and an arch without a metric library has
    no aliases."""
    views = {0: {"alias": "topstats"}, 1100: {"alias": "pipe"}, 1200: {}}
    monkeypatch.setattr(loader, "load_views", lambda arch: views)

    assert loader.get_arch_alias_to_panel_id("gfx942") == {
        "topstats": "0",
        "pipe": "11",
    }
    assert loader.get_arch_alias_to_panel_id("gfx000") == {}


def test_metric_details_lists_blocks_tables_and_metrics():
    """A metric shows its label or library name, the library unit when the table
    has a unit column, and a one-line description. Without sys_info, a per-channel
    table lists no metrics."""
    assert loader.metric_details(LISTED_VIEWS, LISTED_METRICS, None) == {
        "0": ("Top Stats", "", ""),
        "11": ("Compute", "", ""),
        "11.1": ("Pipeline", "", ""),
        "11.1.0": ("IPC", "Instr/cycle", "Instructions per cycle."),
        "11.1.1": ("Read Rate", "GB/s", "Read bandwidth."),
        "11.2": ("Per Channel", "", ""),
    }


def test_metric_details_lists_a_metric_per_channel_with_sys_info():
    details = loader.metric_details(LISTED_VIEWS, LISTED_METRICS, {"total_l2_chan": 2})

    channels = {key: value for key, value in details.items() if key.startswith("11.2.")}
    assert channels == {
        "11.2.0": ("Channel 0", "", ""),
        "11.2.1": ("Channel 1", "", ""),
    }
