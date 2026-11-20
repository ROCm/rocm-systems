# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

"""Unit tests for utils.parser.build_dfs, apply_filters, apply_kernel_filter,
load_pc_sampling_data, correct_sys_info, utils_analysis filter resolution, and
utils_common.expand_placeholder_ranges."""

import logging
from collections import ChainMap, OrderedDict
from types import SimpleNamespace
from typing import Any, List

import common
import pandas as pd
import pytest

from pc_sampling.pc_samples import pc_samples_from_sdk_json
from rocprof_compute_soc.metric_views.analysis_views import arch_panel_configs
from rocprof_compute_soc.metric_views.loader import MetricIdMap
from utils import schema
from utils.metrics.expression import build_metric_value_string
from utils.parser import (
    apply_filters,
    apply_kernel_filter,
    build_dfs,
    correct_sys_info,
    evaluate_kernel_tables,
    load_pc_sampling_data,
)
from utils.specs import MachineSpecsCDNA
from utils.utils_common import (
    convert_metric_id_to_panel_info,
    expand_placeholder_ranges,
)

EMPTY_SDK_TOOL_DATA = {
    "metadata": {"pid": 1},
    "buffer_records": {
        "pc_sample_stochastic": [],
        "pc_sample_host_trap": [],
        "kernel_dispatch": [],
    },
    "strings": {"pc_sample_instructions": [], "pc_sample_comments": []},
    "agents": [],
}

# =============================================================================
# Helpers to build in-memory panel configs
# =============================================================================


def _metric_panel(
    panel_id: int,
    table_id: int,
    metrics: dict[str, dict[str, str]],
    title: str = "Test Panel",
) -> dict[str, Any]:
    """Build a minimal panel with a single metric_table data source."""
    return {
        "id": panel_id,
        "title": title,
        "data source": [
            {
                "metric_table": {
                    "id": table_id,
                    "title": f"Table {table_id}",
                    "header": {"metric": "Metric", "value": "Avg"},
                    "metric": metrics,
                }
            }
        ],
    }


def _raw_csv_panel(panel_id: int, table_id: int, source: str) -> dict[str, Any]:
    return {
        "id": panel_id,
        "title": "Raw CSV Panel",
        "data source": [{"raw_csv_table": {"id": table_id, "source": source}}],
    }


def _make_arch_config(panels: list[tuple[int, dict[str, Any]]]) -> schema.ArchConfig:
    ac = schema.ArchConfig()
    ac.panel_configs = OrderedDict(panels)
    return ac


def _tables_of_view_ids(view_ids: List[str]) -> List[int]:
    """Return the table config ids of metric view ids, e.g. [202] for ["2.2.7"]."""
    return sorted({convert_metric_id_to_panel_info(view_id)[1] for view_id in view_ids})


def _sys_info() -> dict[str, Any]:
    return {"total_l2_chan": 4}


def make_mi350_machine_specs(monkeypatch: pytest.MonkeyPatch) -> MachineSpecsCDNA:
    """MI350 (gfx950) specs, trimmed to the fields the correction tests assert.

    get_class_members() warns once per spec left unset, so the warning is
    silenced here instead of populating every field to keep the output quiet.
    """
    common.patch_console(monkeypatch, "utils.specs", "warning")
    return MachineSpecsCDNA(
        command="./tests/vcopy -n 1048576 -b 256 -i 3",
        ip_blocks="SQ|LDS|SQC|TA|TD|TCP|TCC|SPI|CPC|CPF|roofline",
        gpu_model="MI350",
        gpu_arch="gfx950",
        cu_per_gpu="256",
        total_l2_chan="128",
        num_xcd="8",
    )


# =============================================================================
# build_dfs
# =============================================================================


def _two_block_config() -> schema.ArchConfig:
    """Config with data_source-0 (1), system panel (100), block 2, block 11."""
    return _make_arch_config([
        (0, _raw_csv_panel(0, 1, "kernel_top.csv")),
        (100, _raw_csv_panel(100, 101, "sysinfo.csv")),
        (
            200,
            _metric_panel(
                200,
                201,
                metrics={
                    "M1": {"value": "AVG(COUNTER_A)"},
                    "M2": {"value": "AVG(COUNTER_B)"},
                },
            ),
        ),
        (
            1100,
            _metric_panel(
                1100,
                1101,
                metrics={"X1": {"value": "AVG(COUNTER_C)"}},
            ),
        ),
    ])


class TestBuildDfs:
    def test_no_filter_builds_all_metrics(self):
        ac = _two_block_config()
        build_dfs(ac, filter_metrics=None, sys_info=_sys_info(), profiling_config={})

        assert set(ac.dfs.keys()) == {1, 101, 201, 1101}
        assert len(ac.dfs[201]) == 2
        assert len(ac.dfs[1101]) == 1

    def test_filter_metrics_overrides_profiling_filter_blocks(self):
        ac = _two_block_config()
        build_dfs(
            ac,
            filter_metrics=["2"],
            sys_info=_sys_info(),
            profiling_config={"filter_blocks": ["11"]},  # ignored
        )

        # filter_metrics wins -> block 200 present, block 1100 absent.
        assert set(ac.dfs.keys()) == {1, 101, 201}
        assert len(ac.dfs[201]) == 2

    def test_profiling_filter_blocks_keeps_only_matching_block(self):
        ac = _two_block_config()
        build_dfs(
            ac,
            filter_metrics=None,
            sys_info=_sys_info(),
            profiling_config={"filter_blocks": ["11"]},
        )

        # System panel always present; block 1100 in filter; block 200 dropped.
        assert set(ac.dfs.keys()) == {1, 101, 1101}

    @pytest.mark.parametrize(
        ("filter_blocks", "table_ids"),
        [
            (["11", "compute.dropped_metric"], {1, 101, 1101}),
            (["compute.dropped_metric"], {1, 101, 201, 1101}),
        ],
    )
    def test_saved_metric_id_the_views_dropped_is_skipped(
        self, filter_blocks, table_ids
    ):
        """A saved -b argument that the gfx942 metric views don't show is skipped
        silently, so a selection with nothing left selects every block."""
        ac = _two_block_config()
        build_dfs(
            ac,
            filter_metrics=None,
            sys_info=_sys_info(),
            profiling_config={"filter_blocks": filter_blocks},
            arch="gfx942",
        )

        assert set(ac.dfs.keys()) == table_ids

    def test_system_panels_and_data_source_zero_always_present(self):
        ac = _two_block_config()
        build_dfs(
            ac,
            filter_metrics=None,
            sys_info=_sys_info(),
            profiling_config={"filter_blocks": ["99"]},  # excludes blocks 2 and 11
        )

        # data_source 0 and system panel survive; M-blocks filtered out.
        assert set(ac.dfs.keys()) == {1, 101}

    def test_placeholder_range_entries_are_expanded(self):
        # Use an integer range value so we don't depend on sys_info plumbing here.
        metrics: dict[str, Any] = {
            "Channel_::_1": {"value": "AVG(TCC_HIT[::_1])"},
            "placeholder_range": {"::_1": 3},
        }
        ac = _make_arch_config([
            (1800, _metric_panel(1800, 1801, metrics=metrics)),
        ])
        build_dfs(ac, filter_metrics=None, sys_info=_sys_info(), profiling_config={})

        df = ac.dfs[1801]
        # Three expanded rows: Channel_0, Channel_1, Channel_2
        assert len(df) == 3
        assert set(df["Metric"]) == {"Channel_0", "Channel_1", "Channel_2"}

    @pytest.mark.parametrize(
        ("filter_metrics", "profiling_config"),
        [(["2.1.0"], {}), (None, {"filter_blocks": ["2.1.0"]})],
    )
    def test_metric_level_filter_drops_siblings_keeps_headers(
        self, filter_metrics, profiling_config
    ):
        """Only metric 2.1.0 stays, for analyze -b 2.1.0 and for a saved profile
        -b 2.1.0."""
        ac = _two_block_config()
        build_dfs(
            ac,
            filter_metrics=filter_metrics,
            sys_info=_sys_info(),
            profiling_config=profiling_config,
        )

        df = ac.dfs[201]
        # Headers preserved
        assert list(df.columns) == ["Metric_ID", "Metric", "Avg"]
        # Only the matching metric remains
        assert list(df["Metric"]) == ["M1"]

    def test_metric_id_filter_keeps_each_metric_that_shows_it(self):
        """On the shipped gfx942 metric views, -b compute.salu_util keeps that metric
        in each table that shows it, and -b l2.chan_rd keeps every channel."""
        id_map = MetricIdMap.for_arch("gfx942")
        for metric_id, channels in (("compute.salu_util", 1), ("l2.chan_rd", 4)):
            ac = schema.ArchConfig()
            ac.panel_configs = arch_panel_configs("gfx942")
            build_dfs(
                ac,
                filter_metrics=[metric_id],
                sys_info=_sys_info(),
                profiling_config={},
                arch="gfx942",
            )
            tables = _tables_of_view_ids(id_map.view_ids(metric_id))
            assert tables, metric_id
            for table in tables:
                assert list(ac.dfs[table]["Metric_ID"]) == [metric_id] * channels

    def test_analyze_of_set_workload_matches_block_option(self, monkeypatch):
        """Analyze after profile --set shows the same metrics as analyze --block with
        the same metric library ids, and prints no warning."""
        warning = common.patch_console(
            monkeypatch, "rocprof_compute_soc.metric_views.loader", "warning"
        )
        saved_arch_config, typed_arch_config = schema.ArchConfig(), schema.ArchConfig()
        for arch_config, filter_metrics, profiling_config in (
            (saved_arch_config, None, {"filter_blocks": ["compute.salu_util"]}),
            (typed_arch_config, ["compute.salu_util"], {}),
        ):
            arch_config.panel_configs = arch_panel_configs("gfx942")
            build_dfs(
                arch_config,
                filter_metrics=filter_metrics,
                sys_info=_sys_info(),
                profiling_config=profiling_config,
                arch="gfx942",
            )
        table_ids = _tables_of_view_ids(
            MetricIdMap.for_arch("gfx942").view_ids("compute.salu_util")
        )
        assert all(len(saved_arch_config.dfs[table_id]) == 1 for table_id in table_ids)
        assert {
            table_id: df.to_dict() for table_id, df in saved_arch_config.dfs.items()
        } == {table_id: df.to_dict() for table_id, df in typed_arch_config.dfs.items()}
        assert warning["warning"].call_count == 0

    def test_whole_block_filter_keeps_every_metric_in_block(self):
        ac = _two_block_config()
        build_dfs(ac, filter_metrics=["2"], sys_info=_sys_info(), profiling_config={})

        df = ac.dfs[201]
        assert list(df["Metric"]) == ["M1", "M2"]

    def test_profile_side_alias_resolves_to_panel_id(self, monkeypatch):
        monkeypatch.setattr(
            "rocprof_compute_soc.metric_views.loader.get_arch_alias_to_panel_id",
            lambda arch: {"lds": "11"},
        )
        ac = _two_block_config()
        build_dfs(
            ac,
            filter_metrics=None,
            sys_info=_sys_info(),
            profiling_config={"filter_blocks": ["lds"]},
            arch="gfx942",
        )
        assert set(ac.dfs.keys()) == {1, 101, 1101}

    def test_analyze_side_alias_resolves_to_panel_id(self, monkeypatch):
        monkeypatch.setattr(
            "rocprof_compute_soc.metric_views.loader.get_arch_alias_to_panel_id",
            lambda arch: {"lds": "11"},
        )
        ac = _two_block_config()
        build_dfs(
            ac,
            filter_metrics=["lds"],
            sys_info=_sys_info(),
            profiling_config={"filter_blocks": ["2"]},  # ignored
            arch="gfx942",
        )
        assert set(ac.dfs.keys()) == {1, 101, 1101}

    def test_analyze_mixed_numeric_and_alias_filter(self, monkeypatch):
        monkeypatch.setattr(
            "rocprof_compute_soc.metric_views.loader.get_arch_alias_to_panel_id",
            lambda arch: {"lds": "11"},
        )
        ac = _two_block_config()
        build_dfs(
            ac,
            filter_metrics=["2.1.0", "lds"],
            sys_info=_sys_info(),
            profiling_config={},
            arch="gfx942",
        )
        # Numeric token keeps only M1 in block 2; alias keeps block 11.
        assert set(ac.dfs.keys()) == {1, 101, 201, 1101}
        assert list(ac.dfs[201]["Metric"]) == ["M1"]
        assert list(ac.dfs[1101]["Metric"]) == ["X1"]

    def test_expressions_only_for_built_metrics(self):
        ac = _make_arch_config([
            (
                200,
                _metric_panel(
                    200,
                    201,
                    metrics={
                        "Kept": {"value": "AVG(COUNTER_KEPT)"},
                        "Dropped": {"value": "AVG(COUNTER_DROPPED)"},
                    },
                ),
            ),
        ])
        build_dfs(
            ac, filter_metrics=["2.1.0"], sys_info=_sys_info(), profiling_config={}
        )

        assert ac.dfs_expressions[201] == ["AVG(COUNTER_KEPT)"]

    @pytest.mark.parametrize(
        "profiling_config,expected_table_ids",
        [
            pytest.param({"membw_analysis": True}, {201, 3001}, id="collected"),
            pytest.param({"membw_analysis": False}, {201}, id="not_collected"),
            pytest.param({}, {201}, id="absent_from_config"),
        ],
    )
    def test_block_30_built_only_when_membw_analysis_collected(
        self, profiling_config, expected_table_ids
    ):
        ac = _make_arch_config([
            (200, _metric_panel(200, 201, metrics={"M1": {"value": "AVG(COUNTER_A)"}})),
            (
                3000,
                _metric_panel(3000, 3001, metrics={"BW": {"value": "AVG(TCC_HIT)"}}),
            ),
        ])
        build_dfs(
            ac,
            filter_metrics=None,
            sys_info=_sys_info(),
            profiling_config=profiling_config,
        )

        assert set(ac.dfs.keys()) == expected_table_ids

    def test_filter_block_3_does_not_auto_include_block_30(self):
        ac = _make_arch_config([
            (300, _metric_panel(300, 301, metrics={"MC": {"value": "AVG(MEM)"}})),
            (3000, _metric_panel(3000, 3001, metrics={"BW": {"value": "AVG(TCC)"}})),
        ])
        build_dfs(
            ac,
            filter_metrics=["3"],
            sys_info=_sys_info(),
            profiling_config={"membw_analysis": True},
        )

        assert 301 in ac.dfs
        assert 3001 not in ac.dfs

    def test_no_auto_inject_when_filter_excludes_block_3(self):
        ac = _make_arch_config([
            (200, _metric_panel(200, 201, metrics={"M1": {"value": "AVG(COUNTER_A)"}})),
            (3000, _metric_panel(3000, 3001, metrics={"BW": {"value": "AVG(TCC)"}})),
        ])
        build_dfs(
            ac,
            filter_metrics=["2"],
            sys_info=_sys_info(),
            profiling_config={"membw_analysis": True},
        )

        assert 201 in ac.dfs
        assert 3001 not in ac.dfs

    def test_alias_filter_does_not_auto_include_block_30(self, monkeypatch):
        monkeypatch.setattr(
            "rocprof_compute_soc.metric_views.loader.get_arch_alias_to_panel_id",
            lambda arch: {"memchart": "3"},
        )
        ac = _make_arch_config([
            (300, _metric_panel(300, 301, metrics={"MC": {"value": "AVG(MEM)"}})),
            (3000, _metric_panel(3000, 3001, metrics={"BW": {"value": "AVG(TCC)"}})),
        ])
        build_dfs(
            ac,
            filter_metrics=["memchart"],
            sys_info=_sys_info(),
            profiling_config={"membw_analysis": True},
            arch="gfx950",
        )

        assert 301 in ac.dfs
        assert 3001 not in ac.dfs


# =============================================================================
# expand_placeholder_ranges
# =============================================================================


def _placeholder_panel(range_value: Any) -> OrderedDict[int, dict[str, Any]]:
    metrics: dict[str, Any] = {
        "Channel_::_1": {"value": "AVG(TCC_HIT[::_1])"},
        "placeholder_range": {"::_1": range_value},
    }
    return OrderedDict([(1800, _metric_panel(1800, 1801, metrics=metrics))])


class TestExpandPlaceholderRanges:
    def test_integer_placeholder_value_expands_n_times(self):
        configs = _placeholder_panel(3)
        result = expand_placeholder_ranges(configs, _sys_info())

        expanded = result[1800]["data source"][0]["metric_table"]["metric"]
        assert list(expanded) == ["Channel_0", "Channel_1", "Channel_2"]

    def test_total_l2_chan_resolves_from_sys_info(self):
        configs = _placeholder_panel("$total_l2_chan")
        result = expand_placeholder_ranges(configs, {"total_l2_chan": 4})

        expanded = result[1800]["data source"][0]["metric_table"]["metric"]
        assert list(expanded) == [
            "Channel_0",
            "Channel_1",
            "Channel_2",
            "Channel_3",
        ]

    def test_unsupported_builtin_var_exits(self):
        configs = _placeholder_panel("$unsupported")
        with pytest.raises(SystemExit):
            expand_placeholder_ranges(configs, _sys_info())

    def test_key_prefix_with_space_survives_expansion(self):
        """
        Panel 18 labels its rows "Channel 0", "Channel 1", ... by carrying
        the literal prefix on the placeholder key. Only the placeholder token
        is substituted; the space-bearing prefix must come through intact."""
        metrics: dict[str, Any] = {
            "Channel ::_1": {"expr": "AVG(TCC_HIT[::_1])"},
            "placeholder_range": {"::_1": "$total_l2_chan"},
        }
        configs = OrderedDict([(1800, _metric_panel(1800, 1802, metrics=metrics))])

        result = expand_placeholder_ranges(configs, {"total_l2_chan": 3})

        expanded = result[1800]["data source"][0]["metric_table"]["metric"]
        assert list(expanded) == ["Channel 0", "Channel 1", "Channel 2"]
        assert expanded["Channel 2"] == {"expr": "AVG(TCC_HIT[2])"}

    def test_none_sys_info_clears_metric_dict(self):
        configs = _placeholder_panel(3)
        result = expand_placeholder_ranges(configs, None)

        expanded = result[1800]["data source"][0]["metric_table"]["metric"]
        assert expanded == {}


# =============================================================================
# Tests for utils.parser.apply_filters
# =============================================================================


def _filter_workload() -> SimpleNamespace:
    """Workload stub exposing raw_pmc and filter attributes for apply_filters."""
    return SimpleNamespace(
        dfs={
            1: pd.DataFrame({
                "Kernel_Name": ["vecCopy", "vecAdd", "vecMul"],
                "Selected": ["", "", ""],
            })
        },
        raw_pmc=pd.DataFrame({
            "GPU_ID": [0, 0, 1, 1],
            "Kernel_Name": ["vecCopy", "vecAdd", "vecCopy", "vecMul"],
            "Dispatch_ID": [1, 2, 3, 4],
        }),
        filter_gpu_ids=None,
        filter_kernel_ids=None,
        filter_dispatch_ids=None,
    )


def record_and_exit_stub():
    """Return a calls list and a stub that records its args, then raises SystemExit."""
    calls = []

    def stub(*args, **_kwargs):
        calls.append(args)
        raise SystemExit(1)

    return calls, stub


def _kernel_filter_workload() -> SimpleNamespace:
    """Workload stub with dfs populated for apply_kernel_filter tests."""
    return SimpleNamespace(
        dfs={
            1: pd.DataFrame({
                "Kernel_Name": ["kernel_a", "kernel_b", "kernel_c"],
                "Count": [2, 1, 1],
                "Sum(ns)": [900, 800, 200],
                "Selected": ["", "", ""],
            }),
            2: pd.DataFrame({
                "Dispatch_ID": [1, 2, 3, 4],
                "Kernel_Name": ["kernel_a", "kernel_b", "kernel_a", "kernel_c"],
                "GPU_ID": [0, 0, 1, 0],
            }),
        },
        filter_kernel_ids=[],
        filter_dispatch_ids=None,
    )


def _flat_raw_df() -> pd.DataFrame:
    """Flat single-index raw_pmc DataFrame for apply_kernel_filter tests."""
    return pd.DataFrame({
        "Kernel_Name": ["kernel_a", "kernel_b", "kernel_a", "kernel_c"],
        "GPU_ID": [0, 0, 1, 0],
        "Dispatch_ID": [1, 2, 3, 4],
    })


class TestApplyFilters:
    """Tests for utils.parser.apply_filters."""

    def test_gpu_string_filter(self) -> None:
        """A string GPU filter keeps only matching rows."""
        workload = _filter_workload()
        workload.filter_gpu_ids = "0"
        assert len(apply_filters(workload, False)) == 2

    def test_dispatch_id_filter(self) -> None:
        """A dispatch-ID filter keeps only matching rows."""
        workload = _filter_workload()
        workload.filter_dispatch_ids = ["1", "2"]
        filtered = apply_filters(workload, False)
        assert list(filtered["Dispatch_ID"]) == [1, 2]
        assert list(filtered["Kernel_Name"]) == ["vecCopy", "vecAdd"]

    def test_dispatch_id_filter_matches_column_not_row_label(self) -> None:
        """A dispatch-ID filter reads the column even when the index disagrees."""
        workload = _filter_workload()
        workload.raw_pmc.index = [30, 31, 32, 33]
        workload.filter_dispatch_ids = ["2"]
        filtered = apply_filters(workload, False)
        assert list(filtered["Dispatch_ID"]) == [2]
        assert list(filtered["Kernel_Name"]) == ["vecAdd"]

    def test_unknown_dispatch_id_errors(self, monkeypatch) -> None:
        """Dispatch 0 and other IDs absent from the column exit with a range hint."""
        error_calls, record_and_exit = record_and_exit_stub()
        common.patch_console(
            monkeypatch, "utils.parser", "error", error=record_and_exit
        )
        workload = _filter_workload()
        workload.filter_dispatch_ids = ["0"]
        with pytest.raises(SystemExit):
            apply_filters(workload, False)
        assert "0 is an invalid dispatch id" in str(error_calls[0])
        assert "from 1 to 4" in str(error_calls[0])

    def test_dispatch_greater_than_zero_keeps_all(self) -> None:
        """'> 0' skips nothing and keeps every dispatch."""
        workload = _filter_workload()
        workload.filter_dispatch_ids = [">0"]
        filtered = apply_filters(workload, False)
        assert list(filtered["Dispatch_ID"]) == [1, 2, 3, 4]

    def test_dispatch_greater_than_dispatch_count_keeps_none(self) -> None:
        """'> n' where n is the number of dispatches skips all of them."""
        workload = _filter_workload()
        workload.filter_dispatch_ids = [">4"]
        assert apply_filters(workload, False).empty

    def test_dispatch_greater_than_threshold_keeps_sparse_ids(self) -> None:
        """'> n' compares against dispatch ids, not the dispatch count."""
        workload = _filter_workload()
        workload.raw_pmc = pd.DataFrame({
            "GPU_ID": [0, 0],
            "Kernel_Name": ["vecCopy", "vecAdd"],
            "Dispatch_ID": [1, 6],
        })
        workload.filter_dispatch_ids = [">4"]
        filtered = apply_filters(workload, False)
        assert list(filtered["Dispatch_ID"]) == [6]

    def test_dispatch_greater_than_highest_id_errors(self, monkeypatch) -> None:
        """'> n' past the highest dispatch id exits with a range hint."""
        error_calls, record_and_exit = record_and_exit_stub()
        common.patch_console(
            monkeypatch, "utils.parser", "error", error=record_and_exit
        )
        workload = _filter_workload()
        workload.filter_dispatch_ids = [">5"]
        with pytest.raises(SystemExit):
            apply_filters(workload, False)
        assert ">5 is an invalid dispatch id" in str(error_calls[0])
        assert "from 1 to 4" in str(error_calls[0])

    def test_dispatch_filter_without_dispatches_errors(self, monkeypatch) -> None:
        """A dispatch filter on a workload with no dispatches exits."""
        error_calls, record_and_exit = record_and_exit_stub()
        common.patch_console(
            monkeypatch, "utils.parser", "error", error=record_and_exit
        )
        workload = _filter_workload()
        workload.raw_pmc = workload.raw_pmc.iloc[0:0]
        workload.filter_dispatch_ids = [">0"]
        with pytest.raises(SystemExit):
            apply_filters(workload, False)
        assert "This workload has no dispatches." in str(error_calls[0])

    def test_gpu_integer_list_filter(self) -> None:
        """A GPU filter given as a list of integers keeps all matching rows."""
        workload = _filter_workload()
        workload.filter_gpu_ids = [0, 1]
        assert len(apply_filters(workload, False)) == 4

    @pytest.mark.parametrize("dispatch_id", ["2", ">2"])
    def test_combined_filters_keep_kernel_scoped_dispatch_error(
        self, monkeypatch, dispatch_id
    ) -> None:
        error_calls, record_and_exit = record_and_exit_stub()
        common.patch_console(
            monkeypatch, "utils.parser", "error", error=record_and_exit
        )
        workload = _filter_workload()
        workload.filter_gpu_ids = "0"
        workload.filter_kernel_ids = [0]
        workload.filter_dispatch_ids = [dispatch_id]

        with pytest.raises(SystemExit):
            apply_filters(workload, False)

        assert error_calls == [
            (
                "analysis",
                f"{dispatch_id} is an invalid dispatch id. "
                "Dispatch ids run from 1 to 1.",
            )
        ]

    @pytest.mark.parametrize(
        "gpu_ids,dispatch_ids,kernel_ids,expected_rows,expected_index",
        [
            (
                None,
                None,
                None,
                [
                    (0, "vecCopy", 1),
                    (0, "vecAdd", 2),
                    (1, "vecCopy", 3),
                    (1, "vecMul", 4),
                ],
                [0, 1, 2, 3],
            ),
            (
                "0",
                None,
                None,
                [(0, "vecCopy", 1), (0, "vecAdd", 2)],
                [0, 1],
            ),
            (
                None,
                ["1", "3"],
                None,
                [(0, "vecCopy", 1), (1, "vecCopy", 3)],
                [0, 2],
            ),
            (
                None,
                None,
                [0],
                [(0, "vecCopy", 1), (1, "vecCopy", 3)],
                [0, 2],
            ),
            (
                "0",
                ["1"],
                [0],
                [(0, "vecCopy", 1)],
                [0],
            ),
            (
                [0, 1],
                ["1", "3"],
                [0],
                [(0, "vecCopy", 1), (1, "vecCopy", 3)],
                [0, 2],
            ),
        ],
    )
    def test_apply_filters_matches_expected_rows(
        self,
        gpu_ids,
        dispatch_ids,
        kernel_ids,
        expected_rows,
        expected_index,
    ) -> None:
        workload = _filter_workload()
        workload.filter_gpu_ids = gpu_ids
        workload.filter_dispatch_ids = dispatch_ids
        workload.filter_kernel_ids = kernel_ids

        filtered = apply_filters(workload, False)
        columns = ["GPU_ID", "Kernel_Name", "Dispatch_ID"]
        expected = pd.DataFrame(
            expected_rows,
            columns=columns,
            index=expected_index,
        )

        pd.testing.assert_frame_equal(filtered, expected)


class TestApplyKernelFilter:
    """Tests for utils.parser.apply_kernel_filter."""

    def test_integer_ids_select_and_mark(self) -> None:
        """Integer kernel IDs filter rows and set the Selected marker."""
        workload = _kernel_filter_workload()
        workload.filter_kernel_ids = [0]
        result_df = apply_kernel_filter(_flat_raw_df(), workload)

        assert len(result_df) == 2
        assert all(result_df["Kernel_Name"] == "kernel_a")
        assert workload.dfs[1].loc[0, "Selected"] == "*"

    def test_multiple_integer_ids(self) -> None:
        """Multiple integer kernel IDs keep the union of matching rows."""
        workload = _kernel_filter_workload()
        workload.filter_kernel_ids = [0, 1]
        result_df = apply_kernel_filter(_flat_raw_df(), workload)
        assert len(result_df) == 3

    @pytest.mark.parametrize("kernel_id", [99, -1])
    def test_invalid_id_errors(self, kernel_id) -> None:
        """An out-of-range kernel ID exits instead of indexing the top stats table."""
        workload = _kernel_filter_workload()
        workload.filter_kernel_ids = [kernel_id]
        with pytest.raises(SystemExit):
            apply_kernel_filter(_flat_raw_df(), workload)


# =============================================================================
# Tests for load_pc_sampling_data
# =============================================================================


def _kernel_top_workload() -> SimpleNamespace:
    """Workload stub with dfs[1] populated for load_pc_sampling_data tests."""
    return SimpleNamespace(
        filter_kernel_ids=[],
        dfs={
            1: pd.DataFrame({
                "Kernel_Name": ["kernel_a", "kernel_b", "kernel_c"],
                "Count": [2, 1, 1],
                "Sum(ns)": [900, 800, 200],
            }),
        },
    )


def test_load_pc_sampling_data_missing_or_empty_sources_return_empty() -> None:
    """Absent PC samples and a workload without processes yield empty frames."""
    workload = SimpleNamespace(filter_kernel_ids=[])

    assert load_pc_sampling_data(workload, None, "stochastic").empty
    assert load_pc_sampling_data(workload, [], "stochastic").empty

    workload.filter_kernel_ids = [0, 1, 2]
    assert load_pc_sampling_data(workload, None, "stochastic").empty
    assert load_pc_sampling_data(workload, [], "stochastic").empty


def test_load_pc_sampling_data_out_of_bounds_kernel_warns(monkeypatch) -> None:
    """An out-of-bounds kernel index warns and returns empty."""
    mock_warning = common.patch_console(monkeypatch, "utils.parser", "warning")[
        "warning"
    ]
    workload = _kernel_top_workload()
    pc_samples = [pc_samples_from_sdk_json(EMPTY_SDK_TOOL_DATA, [])]

    workload.filter_kernel_ids = [99]
    result = load_pc_sampling_data(workload, pc_samples, "stochastic")

    mock_warning.assert_called()
    call_args_str = str(mock_warning.call_args)
    assert "out of bounds" in call_args_str or "99" in call_args_str
    assert result.empty


# =============================================================================
# Tests for correct_sys_info (analyze --specs-correction)
# =============================================================================


class TestCorrectSysInfo:
    """--specs-correction parsing, spec overrides, and error handling."""

    def test_single_pair_overrides_spec(self, monkeypatch) -> None:
        """One name:value pair updates the spec object and the returned frame."""
        mspec = make_mi350_machine_specs(monkeypatch)
        sys_info = correct_sys_info(mspec, ["num_xcd:4"])

        assert mspec.num_xcd == "4"
        assert len(sys_info) == 1
        assert sys_info["num_xcd"].item() == "4"

    def test_multiple_pairs_override_every_spec(self, monkeypatch) -> None:
        """Every pair is applied."""
        mspec = make_mi350_machine_specs(monkeypatch)
        sys_info = correct_sys_info(mspec, ["num_xcd:4", "cu_per_gpu:64"])

        assert sys_info["num_xcd"].item() == "4"
        assert sys_info["cu_per_gpu"].item() == "64"

    def test_surrounding_whitespace_is_stripped(self, monkeypatch) -> None:
        """Spaces around names and values do not break the override."""
        sys_info = correct_sys_info(
            make_mi350_machine_specs(monkeypatch), [" num_xcd : 4 ", "cu_per_gpu:64"]
        )

        assert sys_info["num_xcd"].item() == "4"
        assert sys_info["cu_per_gpu"].item() == "64"

    def test_untouched_specs_are_preserved(self, monkeypatch) -> None:
        """
        Specs that were not corrected survive the rebuild of sys_info.

        analysis_base.initalize_runs() reads sys_info["ip_blocks"] straight
        after the correction, so dropping columns here would break analysis.
        """
        mspec = make_mi350_machine_specs(monkeypatch)
        sys_info = correct_sys_info(mspec, ["num_xcd:4"])

        assert sys_info["ip_blocks"].item().startswith("SQ|LDS|")
        assert sys_info["gpu_arch"].item() == "gfx950"
        assert sys_info["gpu_model"].item() == "MI350"
        assert sys_info["total_l2_chan"].item() == "128"

    @pytest.mark.parametrize(
        "pair",
        ["not_a_spec:1", "num_xcd", "num_xcd:4,cu_per_gpu:64"],
        ids=["unknown_name", "no_colon", "comma_separated_pairs"],
    )
    def test_invalid_pair_errors_and_exits(self, monkeypatch, pair) -> None:
        """A pair without exactly one ':' or with an unknown name aborts."""
        error_calls = []

        def record_and_exit(*args, **_kwargs):
            error_calls.append(args)
            raise SystemExit(1)

        common.patch_console(
            monkeypatch, "utils.parser", "error", error=record_and_exit
        )

        with pytest.raises(SystemExit):
            correct_sys_info(make_mi350_machine_specs(monkeypatch), [pair])

        assert pair in str(error_calls[0])
        assert "sysinfo.csv" in str(error_calls[0])


def test_evaluate_kernel_tables_evaluates_each_kernel_on_its_own_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each top kernel is evaluated once, on its own dispatches; -k picks kernels."""
    calls = []

    def record_eval_metric(dfs, dfs_type, expressions, sys_info, peaks, pmc, **kwargs):
        calls.append((
            sorted(dfs),
            pmc.index.tolist(),
            [table.maps[0].index.tolist() for table in kwargs["pass_tables"]],
        ))

    monkeypatch.setattr("utils.parser.eval_metric", record_eval_metric)
    arch_config = _two_block_config()
    build_dfs(
        arch_config, filter_metrics=None, sys_info=_sys_info(), profiling_config={}
    )
    # Kernel "c" has no dispatches, and the dispatches of "a" and "b" interleave
    pmc = pd.DataFrame({"Kernel_Name": ["a", "b", "a", "b"]}, index=[10, 11, 12, 13])
    workload = schema.Workload()
    workload.dfs = {1: pd.DataFrame({"Kernel_Name": ["b", "a", "c"]})}
    workload.filter_kernel_ids = []
    workload.sys_info = pd.DataFrame([_sys_info()])
    # A pass table reads its own counters, then the dispatch columns all passes share
    workload.pass_tables = {"pass_1": ChainMap(pmc[[]].copy(), pmc.copy())}

    evaluated = evaluate_kernel_tables(arch_config, workload, pmc, [201, 999])

    assert [(kernel_id, kernel.name) for kernel_id, kernel in evaluated.items()] == [
        (0, "b"),
        (1, "a"),
    ]
    assert calls == [
        ([201], [11, 13], [[11, 13]]),
        ([201], [10, 12], [[10, 12]]),
    ]

    calls.clear()
    workload.filter_kernel_ids = [1]

    assert list(evaluate_kernel_tables(arch_config, workload, pmc, [201])) == [1]
    assert calls == [([201], [10, 12], [[10, 12]])]


def test_evaluate_kernel_tables_logs_missing_inputs_at_debug_level(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The workload's evaluation already warned about missing counters and system
    values, so evaluating each kernel again logs them at debug level only."""
    arch_config = _two_block_config()
    build_dfs(
        arch_config, filter_metrics=None, sys_info=_sys_info(), profiling_config={}
    )
    build_metric_value_string(arch_config.dfs, arch_config.dfs_type)
    # The dispatches lack COUNTER_A and COUNTER_B, and sysinfo lacks cur_mclk and others
    pmc = pd.DataFrame({"Kernel_Name": ["a", "a"]})
    workload = schema.Workload()
    workload.dfs = {1: pd.DataFrame({"Kernel_Name": ["a"]})}
    workload.filter_kernel_ids = []
    workload.sys_info = pd.DataFrame([{**_sys_info(), "gpu_arch": "gfx950"}])
    workload.pass_tables = {}

    with caplog.at_level(logging.DEBUG):
        evaluated = evaluate_kernel_tables(arch_config, workload, pmc, [201])

    assert evaluated[0].tables[201]["Avg"].tolist() == ["N/A", "N/A"]
    debug = [r.getMessage() for r in caplog.records if r.levelno == logging.DEBUG]
    assert any("KeyError: 'COUNTER_A'" in message for message in debug)
    assert any("cur_mclk is not available" in message for message in debug)
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
