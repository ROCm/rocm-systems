# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

"""Unit tests for metric_views/loader.py: reading the view files of an arch."""

import common
import pytest

import config
from rocprof_compute_soc.metric_views import loader

# A view file with a metric table and a per-channel table.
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
    expr: Expression
  metrics:
  - metric: toy.rd
    label: Channel ::_1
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
                "metrics": [{"label": "Channel ::_1", "metric": "toy.rd"}],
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
    """The built-in views come first, the file name gives the panel id, and a metric
    view id is the position of the table and of the metric."""
    monkeypatch.setattr(config, "metric_views_dir", tmp_path)
    write_view(tmp_path, "1100_compute.yaml")

    views = loader.load_views("gfx942")

    assert list(views) == [0, 100, 1100]
    assert [
        (view_id, entry["metric"]) for view_id, entry in loader.iter_view_metrics(views)
    ] == [
        ("11.1.0", "toy.ipc"),
        ("11.1.1", "toy.busy"),
        ("11.2.0", "toy.rd"),
    ]


def test_load_views_rejects_a_file_name_without_a_panel_id(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "metric_views_dir", tmp_path)
    write_view(tmp_path, "compute.yaml")

    with pytest.raises(ValueError, match="named after its panel id"):
        loader.load_views("gfx942")


def test_get_arch_alias_to_panel_id_maps_view_aliases_to_block_ids(monkeypatch):
    """A view without an alias has none, and an arch without a metric library has
    no aliases."""
    views = {
        0: {"alias": "topstats", "tables": []},
        1100: {"alias": "pipe", "tables": []},
        1200: {"tables": []},
    }
    common.use_views(monkeypatch, views)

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
        "11.2.0": ("Channel 0", "", "Read bandwidth."),
        "11.2.1": ("Channel 1", "", "Read bandwidth."),
    }


@pytest.mark.parametrize(
    ("block_args", "selects"),
    [
        pytest.param(None, True, id="none"),
        pytest.param([], True, id="empty"),
        pytest.param(["4"], True, id="block_4"),
        pytest.param(["4.1"], True, id="table"),
        pytest.param(["roof"], True, id="alias"),
        pytest.param(["toy.bw"], True, id="metric_only_roofline_shows"),
        pytest.param(["toy.flops"], True, id="metric_roofline_also_shows"),
        pytest.param(["2.1.1"], False, id="metric_view_id_of_another_block"),
        pytest.param(["2", "sol"], False, id="no_roofline"),
        pytest.param(["40"], False, id="block_40"),
    ],
)
def test_roofline_selection(monkeypatch, block_args, selects):
    common.use_toy_views(monkeypatch)
    assert loader.selects_roofline(block_args, "gfx942") is selects


@pytest.mark.parametrize(
    ("block_args", "panel_ids"),
    [
        (["30"], {3000}),
        (["30.1"], {3000}),
        (["30.1.0"], {3000}),
        (["membw"], {3000}),
        (["toy.stall"], {3000}),
        (["toy.busy"], {200, 1100}),
        (["2.1.5", "cu"], {200, 1100}),
        (["toy.none", "bogus"], set()),
    ],
)
def test_selected_panel_ids_skip_unknown_ids(monkeypatch, block_args, panel_ids):
    """A metric view id selects its panel even when the metric views no longer
    have it, and unknown metric ids and aliases select nothing."""
    common.use_toy_views(monkeypatch)
    assert loader.selected_panel_ids(block_args, "gfx942") == panel_ids


def test_metric_id_map_maps_both_ways(monkeypatch):
    """A metric view id may have leading zeros, and each channel of a per-channel
    table shows the metric of its table."""
    common.use_toy_views(monkeypatch)
    id_map = loader.MetricIdMap.for_arch("gfx942")
    assert id_map.library_ids("02.1") == ["toy.busy", "toy.flops"]
    assert id_map.library_id("18.2.7") == "toy.chan_rd"
    assert id_map.view_ids("toy.flops") == ["2.1.1", "4.1.1"]
    assert id_map.view_ids("toy.chan_rd") == ["18.2"]


def test_selected_view_ids(monkeypatch):
    common.use_toy_views(monkeypatch)
    block_args = ["toy.flops", "sol", "11.1.0", "bogus"]
    assert loader.selected_view_ids(block_args, "gfx942") == [
        "2.1.1",
        "4.1.1",
        "2",
        "11.1.0",
    ]


def test_selected_library_ids(monkeypatch):
    common.use_toy_views(monkeypatch)
    block_args = ["11", "2.1.1", "sol", "toy.busy", "18.2.3"]
    assert loader.selected_library_ids(block_args, "gfx942") == [
        "toy.busy",
        "toy.unit_avg",
        "toy.unit_max",
        "toy.flops",
        "toy.chan_rd",
    ]


def test_unknown_metric_id_names_the_id_and_arch(monkeypatch):
    common.use_toy_views(monkeypatch, "gfx1151")
    error = common.patch_console(
        monkeypatch, "rocprof_compute_soc.metric_views.loader", "error"
    )["error"]
    loader.check_block_args(["sol", "toy.busy", "toy.none"], "gfx1151")
    message = error.call_args.args[0]
    assert "'toy.none'" in message and "gfx115x" in message


def test_metric_view_ids_of_metrics_are_deprecated(monkeypatch):
    """Block and table ids are not deprecated. A metric view id of a metric is,
    also for one channel of a per-channel table."""
    common.use_toy_views(monkeypatch)
    warning = common.patch_console(
        monkeypatch, "rocprof_compute_soc.metric_views.loader", "warning"
    )
    loader.check_block_args(["11", "11.2", "2.1.1", "18.2.5", "sol"], "gfx942")
    assert [call.args[0] for call in warning["warning"].call_args_list] == [
        "Metric view id '2.1.1' is deprecated. Use metric id 'toy.flops' instead.",
        "Metric view id '18.2.5' is deprecated. Use metric id 'toy.chan_rd' instead.",
    ]
