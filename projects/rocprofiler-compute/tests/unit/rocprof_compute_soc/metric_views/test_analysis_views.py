# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

"""Unit tests for metric_views/analysis_views.py: the panel config of a view."""

from rocprof_compute_soc.metric_views.analysis_views import views_to_panel_configs

# A view with a row for each display field.
FIELDS_VIEW = {
    "view": "Pipeline",
    "tables": [
        {
            "title": "Pipeline Statistics",
            "header": {
                "metric": "Metric",
                "avg": "Avg",
                "min": "Min",
                "max": "Max",
                "unit": "Unit",
            },
            "metrics": [{"metric": "toy.ipc"}],
        },
        {
            "title": "Speed of Light",
            "header": {
                "metric": "Metric",
                "value": "Value",
                "peak": "Peak",
                "pct_of_peak": "Pct of Peak",
            },
            "metrics": [
                {
                    "metric": "toy.busy",
                    "round": 2,
                    "peak": "empirical",
                    "pct_of_peak": False,
                }
            ],
        },
        {
            "title": "Fabric",
            "header": {"metric": "Metric", "xfer": "Xfer", "read": "Read"},
            "metrics": [
                {
                    "label": "HBM",
                    "values": {"xfer": "HBM"},
                    "columns": {"read": "toy.rd"},
                }
            ],
        },
    ],
}
FIELDS_METRICS = {
    "toy.ipc": {
        "name": "IPC",
        "formula": "SUM($insts) / AVG(CYCLES)",
        "unit": "Instructions per Cycle",
        "description": "Instructions per cycle.",
    },
    "toy.busy": {
        "name": "Busy",
        "formula": "100 * BUSY / CYCLES",
        "unit": "Percent",
        "description": "Busy cycles.",
        "peak": 100,
        "peak_empirical": "$Busy_empirical_peak",
    },
    "toy.rd": {
        "name": "Read",
        "formula": "RD",
        "unit": "Bytes",
        "description": "Bytes read.",
    },
}
# $insts sums over all dispatches; insts_per_dispatch holds it per dispatch.
FIELDS_COLLECTABLES = {
    "insts": {"formula": "SUM(INSTS)"},
    "insts_per_dispatch": {"formula": "INSTS"},
}
# A view with a CSV table and a per-channel metric table, and the library metrics
# it shows.
TOY_VIEW = {
    "view": "L2 Cache (per Channel)",
    "alias": "l2_per_channel",
    "tables": [
        {
            "render": "raw_csv_table",
            "title": "System Info",
            "source": "sysinfo.csv",
            "columnwise": True,
        },
        {
            "title": "L2 Cache Hit Rate (Percent)",
            "header": {"metric": "Metric", "expr": "Expression"},
            "placeholder_range": {"::_1": "$total_l2_chan"},
            "metrics": [
                {"metric": "l2.chan_hit_rate", "label": "Channel ::_1"},
                {"metric": "l2.chan_util"},
            ],
        },
    ],
}
TOY_METRICS = {
    "l2.chan_hit_rate": {
        "name": "L2 Hit Rate",
        "formula": "TCC_HIT[::_1]",
        "unit": "Percent",
        "description": "Hit rate of one channel.",
    },
    "l2.chan_util": {
        "name": "L2 Utilization",
        "formula": "TCC_BUSY[::_1]",
        "unit": "Percent",
        "description": "Busy cycles of one channel.",
    },
}


def test_rows_show_their_metric_as_the_view_asks():
    """Each display field of a view row changes what its panel config row shows.
    Min and Max take the formula per kernel: without SUM and AVG, and with the
    per-dispatch partner of a summed collectable."""
    panel = views_to_panel_configs(
        {1100: FIELDS_VIEW}, FIELDS_METRICS, FIELDS_COLLECTABLES
    )[1100]

    rows = [source["metric_table"]["metric"] for source in panel["data source"]]
    assert rows == [
        {
            "IPC": {
                "avg": "SUM($insts) / AVG(CYCLES)",
                "min": "MIN($insts_per_dispatch / CYCLES)",
                "max": "MAX($insts_per_dispatch / CYCLES)",
                "unit": "Instructions per Cycle",
            }
        },
        {
            "Busy": {
                "value": "ROUND(100 * BUSY / CYCLES, 2)",
                "peak": "$Busy_empirical_peak",
                "pct_of_peak": False,
            }
        },
        {"HBM": {"xfer": "HBM", "read": "RD"}},
    ]


def test_panel_configs_keep_the_view_structure():
    """A view becomes a panel config: panel id from the file prefix, table ids from
    their position, table settings as the view gives them, one row per view row
    named by its label or its metric's name, and each row's library description."""
    panels = views_to_panel_configs({1800: TOY_VIEW}, TOY_METRICS, {})

    assert panels == {
        1800: {
            "id": 1800,
            "title": "L2 Cache (per Channel)",
            "data source": [
                {
                    "raw_csv_table": {
                        "id": 1801,
                        "title": "System Info",
                        "source": "sysinfo.csv",
                        "columnwise": True,
                    }
                },
                {
                    "metric_table": {
                        "id": 1802,
                        "title": "L2 Cache Hit Rate (Percent)",
                        "header": {"metric": "Metric", "expr": "Expression"},
                        "metric": {
                            "Channel ::_1": {"expr": "TCC_HIT[::_1]"},
                            "L2 Utilization": {"expr": "TCC_BUSY[::_1]"},
                            "placeholder_range": {"::_1": "$total_l2_chan"},
                        },
                    }
                },
            ],
            "metrics_description": {
                "Channel ::_1": "Hit rate of one channel.",
                "L2 Utilization": "Busy cycles of one channel.",
            },
        }
    }
