# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

"""Integration test: real YAML spec -> extract -> evaluate -> guidance.

Tests the full pipeline with the actual gfx950 tree spec to catch
regressions when the spec, extraction, or evaluation logic changes.
"""

import common
import pandas as pd
import pytest

from membw_analysis import engine
from membw_analysis.engine import evaluate_membw_tree, run_membw_analysis
from membw_analysis.metric_extract import extract_membw_metrics
from membw_analysis.tree_spec import collect_metric_keys, load_tree_spec


def collect_node_states(nodes):
    """Flatten all node states into a dict."""
    result = {}
    for node in nodes:
        result[node.id] = node.state
        result.update(collect_node_states(node.children))
    return result


class TestFullPipeline:
    """End-to-end tests using the real gfx950 tree spec."""

    @pytest.fixture()
    def gfx950_spec(self):
        return load_tree_spec("gfx950")

    def test_utcl1_hbm_workload(self, gfx950_spec):
        """UTCL1 stall + HBM BW bound active, rest correctly inactive."""
        metric_keys = collect_metric_keys(gfx950_spec)
        dfs = common.membw_panel_dfs(common.UTCL1_HBM_WORKLOAD)
        extraction = extract_membw_metrics(dfs, metric_keys)

        assert extraction.availability == "full"

        result = evaluate_membw_tree(
            gfx950_spec,
            extraction.values,
            "gfx950",
            extraction.availability,
            extraction.availability_reason,
            metric_units=extraction.units,
        )
        states = collect_node_states(result.nodes)

        assert states["gl1_tcp_stall"] == "active"
        assert states["gl1_tcp_utcl1_stall"] == "active"
        assert states["gl1_tcp_other_stall"] == "inactive"
        assert states["gl1_vmem_stall"] == "inactive"
        assert states["gl2_hbm_bw_bound"] == "active"
        assert states["gl2_hbm_bw_read"] == "active"
        assert states["gl2_hbm_bw_other"] == "inactive"

        assert len(result.guidance_blocks) > 0
        guidance_text = "\n".join(result.guidance_blocks)
        assert "UTCL1" in guidance_text
        assert "HBM" in guidance_text

    def test_balanced_pressure_triggers_catch_all(self, gfx950_spec):
        """Balanced read/write pressure fires catch-all children."""
        balanced = dict(common.UTCL1_HBM_WORKLOAD)
        balanced["L2 Memory BW Bound - Combined Credit Pressure"] = 12.0
        balanced["L2 Memory BW Bound - Read Credit Pressure"] = 6.0
        balanced["L2 Memory BW Bound - Write Credit Pressure"] = 6.0

        metric_keys = collect_metric_keys(gfx950_spec)
        dfs = common.membw_panel_dfs(balanced)
        extraction = extract_membw_metrics(dfs, metric_keys)

        result = evaluate_membw_tree(
            gfx950_spec,
            extraction.values,
            "gfx950",
            extraction.availability,
            extraction.availability_reason,
            metric_units=extraction.units,
        )
        states = collect_node_states(result.nodes)

        assert states["gl2_hbm_bw_bound"] == "active"
        assert states["gl2_hbm_bw_read"] == "inactive"
        assert states["gl2_hbm_bw_write"] == "inactive"
        assert states["gl2_hbm_bw_other"] == "active"

        guidance_text = "\n".join(result.guidance_blocks)
        assert "balanced" in guidance_text.lower()

    def test_all_below_threshold(self, gfx950_spec):
        """No bottlenecks when all metrics are well below thresholds."""
        low_values = {k: 1.0 for k in common.UTCL1_HBM_WORKLOAD}
        low_values["L2 Cache Efficiency"] = 90.0

        metric_keys = collect_metric_keys(gfx950_spec)
        dfs = common.membw_panel_dfs(low_values)
        extraction = extract_membw_metrics(dfs, metric_keys)

        result = evaluate_membw_tree(
            gfx950_spec, extraction.values, "gfx950", "full", None
        )
        states = collect_node_states(result.nodes)
        assert all(s != "active" for s in states.values())
        assert len(result.guidance_blocks) == 0

    def test_all_metrics_none(self, gfx950_spec):
        """All root nodes indeterminate when all metrics are None."""
        none_values = {k: None for k in common.UTCL1_HBM_WORKLOAD}

        result = evaluate_membw_tree(gfx950_spec, none_values, "gfx950", "full", None)
        for root in result.nodes:
            assert root.state == "indeterminate"
        assert len(result.guidance_blocks) == 0

    def test_partial_availability(self, gfx950_spec):
        """Pipeline handles partial data gracefully."""
        metric_keys = collect_metric_keys(gfx950_spec)
        dfs = {3001: common.membw_panel_dfs(common.UTCL1_HBM_WORKLOAD)[3001]}
        extraction = extract_membw_metrics(dfs, metric_keys)

        assert extraction.availability == "partial"

        result = evaluate_membw_tree(
            gfx950_spec,
            extraction.values,
            "gfx950",
            extraction.availability,
            extraction.availability_reason,
        )
        states = collect_node_states(result.nodes)
        assert states["gl1_tcp_stall"] == "active"
        assert states["gl2_back_pressure"] == "indeterminate"


class TestRunMembwAnalysis:
    """Tests for the entry point the analyze pipeline calls."""

    def test_end_to_end_from_panel_dfs(self):
        """Chains extraction, spec loading, and evaluation into one result."""
        result = run_membw_analysis(
            common.membw_panel_dfs(common.UTCL1_HBM_WORKLOAD), "gfx950"
        )

        assert result is not None
        assert result.arch == "gfx950"
        assert result.availability == "full"

        states = collect_node_states(result.nodes)
        assert states["gl1_tcp_stall"] == "active"
        assert states["gl1_tcp_utcl1_stall"] == "active"
        assert states["gl2_hbm_bw_bound"] == "active"

        guidance_text = "\n".join(result.guidance_blocks)
        assert "UTCL1" in guidance_text

    def test_returns_none_without_membw_tables(self):
        """Tables outside MEMBW_TABLE_IDS do not trigger analysis."""
        unrelated_df = pd.DataFrame({"Metric": ["Other"], "Avg": [1.0]})

        assert run_membw_analysis({}, "gfx950") is None
        assert run_membw_analysis({1701: unrelated_df}, "gfx950") is None

    def test_returns_none_for_arch_without_tree_spec(self, monkeypatch):
        """An arch with no tree spec warns and skips instead of failing."""
        warnings = []
        monkeypatch.setattr(
            engine,
            "console_warning",
            lambda *argv, **kwargs: warnings.append(argv),
        )

        result = run_membw_analysis(
            common.membw_panel_dfs(common.UTCL1_HBM_WORKLOAD), "gfx900"
        )

        assert result is None
        assert any("gfx900" in str(argv) for argv in warnings)
