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
