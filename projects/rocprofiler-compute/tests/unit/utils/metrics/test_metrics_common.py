# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

"""Unit tests for utils.metrics.common."""

from unittest.mock import patch

import pandas as pd

from utils.metrics.common import ValuDualIssueDetector, dual_issue_candidates


class TestValuDualIssueDetector:
    """Tests for utils.metrics.common.ValuDualIssueDetector."""

    def test_check_skips_non_candidate_metric(self):
        """Non-VALU metric names never trigger a warning, even when over peak."""
        detector = ValuDualIssueDetector(gpu_arch="gfx942", raw_pmc_df=pd.DataFrame())
        with patch("utils.metrics.common.console_warning") as console_warning_mock:
            detector.check("IPC", value=10.0, peak=5.0)
        console_warning_mock.assert_not_called()

    def test_check_skips_when_value_below_peak(self):
        """Candidate metric does not warn when value is within peak."""
        detector = ValuDualIssueDetector(gpu_arch="gfx942", raw_pmc_df=pd.DataFrame())
        with patch("utils.metrics.common.console_warning") as console_warning_mock:
            detector.check("VALU Utilization", value=80.0, peak=100.0)
        console_warning_mock.assert_not_called()

    def test_check_skips_when_peak_not_positive(self):
        """A non-positive or missing row peak never warns."""
        detector = ValuDualIssueDetector(gpu_arch="gfx942", raw_pmc_df=pd.DataFrame())
        with patch("utils.metrics.common.console_warning") as console_warning_mock:
            detector.check("VALU FLOPs (F64)", value=10.0, peak=0.0)
            detector.check("VALU FLOPs (F64)", value=10.0, peak=-1.0)
            detector.check("VALU FLOPs (F64)", value=10.0, peak="N/A")
        console_warning_mock.assert_not_called()

    def test_check_emits_valu_utilization_warning_above_peak(self):
        """VALU Utilization above 100 emits the dual-issue warning on any arch, though
        its percentage row shows no peak."""
        detector = ValuDualIssueDetector(gpu_arch="gfx942", raw_pmc_df=pd.DataFrame())
        with patch("utils.metrics.common.console_warning") as console_warning_mock:
            detector.check("VALU Utilization", value=150.0, peak=None)
        console_warning_mock.assert_called_once()
        msg = console_warning_mock.call_args.args[0]
        assert "VALU Utilization can go up to 200%" in msg
        assert ValuDualIssueDetector.faq_url in msg
        assert "SQ_ACTIVE_INST_VALU2" not in msg

    def test_check_emits_valu_flops_warning_above_peak(self):
        """VALU FLOPs (F64) above peak emits the FLOPs-flavored warning."""
        detector = ValuDualIssueDetector(gpu_arch="gfx942", raw_pmc_df=pd.DataFrame())
        with patch("utils.metrics.common.console_warning") as console_warning_mock:
            detector.check("VALU FLOPs (F64)", value=600.0, peak=400.0)
        console_warning_mock.assert_called_once()
        msg = console_warning_mock.call_args.args[0]
        assert "VALU FLOPs can exceed the peak value" in msg
        assert ValuDualIssueDetector.faq_url in msg
        assert "SQ_ACTIVE_INST_VALU2" not in msg

    def test_check_appends_valu2_suffix_on_gfx950(self):
        """gfx950 with non-zero SQ_ACTIVE_INST_VALU2 appends the confirmation."""
        raw_pmc_df = pd.DataFrame({"SQ_ACTIVE_INST_VALU2": [0, 1, 2]})
        detector = ValuDualIssueDetector(gpu_arch="gfx950", raw_pmc_df=raw_pmc_df)
        with patch("utils.metrics.common.console_warning") as console_warning_mock:
            detector.check("VALU Utilization", value=150.0, peak=100.0)
        msg = console_warning_mock.call_args.args[0]
        assert "Dual-issue activity detected via SQ_ACTIVE_INST_VALU2 counter" in msg

    def test_check_omits_valu2_suffix_when_counter_sum_zero(self):
        """gfx950 with all-zero SQ_ACTIVE_INST_VALU2 omits the confirmation."""
        raw_pmc_df = pd.DataFrame({"SQ_ACTIVE_INST_VALU2": [0, 0, 0]})
        detector = ValuDualIssueDetector(gpu_arch="gfx950", raw_pmc_df=raw_pmc_df)
        with patch("utils.metrics.common.console_warning") as console_warning_mock:
            detector.check("VALU Utilization", value=150.0, peak=100.0)
        msg = console_warning_mock.call_args.args[0]
        assert "SQ_ACTIVE_INST_VALU2" not in msg

    def test_check_omits_valu2_suffix_when_counter_absent(self):
        """gfx950 without SQ_ACTIVE_INST_VALU2 column omits the confirmation."""
        detector = ValuDualIssueDetector(gpu_arch="gfx950", raw_pmc_df=pd.DataFrame())
        with patch("utils.metrics.common.console_warning") as console_warning_mock:
            detector.check("VALU Utilization", value=150.0, peak=100.0)
        msg = console_warning_mock.call_args.args[0]
        assert "SQ_ACTIVE_INST_VALU2" not in msg

    def test_check_omits_valu2_suffix_on_non_gfx950(self):
        """Non-gfx950 archs never append the SQ_ACTIVE_INST_VALU2 suffix."""
        raw_pmc_df = pd.DataFrame({"SQ_ACTIVE_INST_VALU2": [1, 2, 3]})
        detector = ValuDualIssueDetector(gpu_arch="gfx942", raw_pmc_df=raw_pmc_df)
        with patch("utils.metrics.common.console_warning") as console_warning_mock:
            detector.check("VALU Utilization", value=150.0, peak=100.0)
        msg = console_warning_mock.call_args.args[0]
        assert "SQ_ACTIVE_INST_VALU2" not in msg

    def test_check_emits_counter_issue_warning_above_2x_peak(self):
        """VALU Utilization above 2x peak emits the counter-issue warning."""
        detector = ValuDualIssueDetector(gpu_arch="gfx942", raw_pmc_df=pd.DataFrame())
        with patch("utils.metrics.common.console_warning") as console_warning_mock:
            detector.check("VALU Utilization", value=250.0, peak=100.0)
        msg = console_warning_mock.call_args.args[0]
        assert "exceeds twice the theoretical peak" in msg
        assert "raw performance counters" in msg
        assert "can go up to 200%" not in msg
        assert ValuDualIssueDetector.faq_url not in msg

    def test_check_emits_dual_issue_warning_at_exactly_2x_peak(self):
        """value == 2 * peak stays in the dual-issue tier (not counter-issue)."""
        detector = ValuDualIssueDetector(gpu_arch="gfx942", raw_pmc_df=pd.DataFrame())
        with patch("utils.metrics.common.console_warning") as console_warning_mock:
            detector.check("VALU Utilization", value=200.0, peak=100.0)
        msg = console_warning_mock.call_args.args[0]
        assert "VALU Utilization can go up to 200%" in msg
        assert "exceeds twice" not in msg

    def test_check_counter_issue_warning_for_valu_flops(self):
        """VALU FLOPs above 2x peak emits the FLOPs-flavored counter-issue warning."""
        detector = ValuDualIssueDetector(gpu_arch="gfx942", raw_pmc_df=pd.DataFrame())
        with patch("utils.metrics.common.console_warning") as console_warning_mock:
            detector.check("VALU FLOPs (F64)", value=1000.0, peak=400.0)
        msg = console_warning_mock.call_args.args[0]
        assert "VALU FLOPs exceeds twice the theoretical peak" in msg
        assert "raw performance counters" in msg


def test_dual_issue_candidates_reads_metric_tables_with_a_peak():
    """Only metric tables with a peak column are scanned, so a table without one (as
    Pipeline Statistics) doesn't repeat the warning; Peak (Empirical) wins over Peak."""
    with_both = pd.DataFrame({
        "Metric": ["VALU FLOPs (F64)", "IPC"],
        "Value": [1.0, 1.0],
        "Peak": [2.0, 2.0],
        "Peak (Empirical)": [3.0, 3.0],
    })
    no_peak = pd.DataFrame({"Metric": ["VALU Utilization"], "Value": [150.0]})
    csv_table = pd.DataFrame({
        "Metric": ["VALU Utilization"],
        "Value": [150.0],
        "Peak": [1.0],
    })
    dfs = {1: with_both, 2: no_peak, 3: csv_table}
    dfs_type = {1: "metric_table", 2: "metric_table", 3: "raw_csv_table"}
    assert [
        (index, row["Metric"], peak_col)
        for index, row, peak_col in dual_issue_candidates(dfs, dfs_type)
    ] == [(0, "VALU FLOPs (F64)", "Peak (Empirical)")]
