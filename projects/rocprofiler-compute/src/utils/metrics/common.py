# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

"""Helpers that analyze and the analysis database share: the VALU dual-issue check
and reading table values as numbers."""

import builtins
from typing import Any, Dict, Iterator, Optional, Tuple

import pandas as pd

from utils.logger import console_warning

# numpy's C-level warning machinery lazily imports using the caller's frame
# globals, so an empty __builtins__ raises KeyError: '__import__' instead of
# warning. Exposing __import__ alone keeps every other builtin (open, exec,
# getattr, ...) out of metric expressions.
EVAL_BUILTINS: Dict[str, Any] = {"__import__": builtins.__import__}


def safe_float(value: object) -> Optional[float]:
    """Return value as a float, or None if it is missing or not a number."""
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def dual_issue_candidates(
    dfs: Dict[int, pd.DataFrame], dfs_type: Dict[int, str]
) -> Iterator[Tuple[Any, pd.Series, str]]:
    """Yield (index, metric, peak column) for each ValuDualIssueDetector candidate
    metric in a metric table with a peak column."""
    for df_id, df in dfs.items():
        if dfs_type.get(df_id) != "metric_table":
            continue
        if "Metric" not in df.columns or "Value" not in df.columns:
            continue
        peak_column = next(
            (column for column in ("Peak (Empirical)", "Peak") if column in df.columns),
            None,
        )
        if peak_column is None:
            continue
        for index, metric in df.iterrows():
            if metric.get("Metric", "") in ValuDualIssueDetector.candidate_metrics:
                yield index, metric, peak_column


class ValuDualIssueDetector:
    """Per-workload detector for VALU metrics exceeding theoretical peak.

    - check() emits a dual-issue warning above peak and a counter-issue
      warning above 2x peak on any arch.
    - On gfx950 a non-zero SQ_ACTIVE_INST_VALU2 sum suffixes the dual-issue
      message with hardware confirmation.
    """

    # The fixed peak of each candidate metric, or None to read the peak its table
    # shows. VALU Utilization is a percentage of busy cycles, so its peak is always 100.
    candidate_metrics: Dict[str, Optional[float]] = {
        "VALU Utilization": 100.0,
        "VALU FLOPs (F64)": None,
    }
    faq_url = (
        "https://rocm.docs.amd.com/projects/"
        "rocprofiler-compute/en/latest/reference/"
        "faq.html#why-does-valu-utilization-exceed-"
        "the-theoretical-peak"
    )

    def __init__(self, gpu_arch: str, raw_pmc_df: pd.DataFrame) -> None:
        self._dual_issue_confirmed = (
            gpu_arch == "gfx950"
            and "SQ_ACTIVE_INST_VALU2" in raw_pmc_df.columns
            and float(raw_pmc_df["SQ_ACTIVE_INST_VALU2"].sum()) > 0
        )

    def check(self, metric_name: str, value: object, peak: object) -> None:
        """Warn about dual issue when value is above the peak, and about the
        counters when it is above twice the peak. A metric without a fixed peak uses
        the value in the Peak column of its table. A value or peak that is not a
        number skips the check."""
        if metric_name not in self.candidate_metrics:
            return
        measured = safe_float(value)
        peak_value = self.candidate_metrics[metric_name] or safe_float(peak)
        if measured is None or peak_value is None or not (0 < peak_value < measured):
            return
        if measured > 2 * peak_value:
            console_warning(self._build_counter_issue_warning(metric_name))
        else:
            console_warning(self._build_warning(metric_name))

    def _build_counter_issue_warning(self, metric_name: str) -> str:
        if metric_name == "VALU Utilization":
            return (
                "VALU Utilization exceeds twice the theoretical peak, "
                "indicating an issue in raw performance counters."
            )
        return (
            "VALU FLOPs exceeds twice the theoretical peak, "
            "indicating an issue in raw performance counters."
        )

    def _build_warning(self, metric_name: str) -> str:
        if metric_name == "VALU Utilization":
            msg = (
                "VALU Utilization can go up to 200% "
                "because CU can dual-issue instructions. "
                f"See {self.faq_url} for more information."
            )
        else:
            msg = (
                "VALU FLOPs can exceed the peak value "
                "because these instructions can be "
                "dual-issued in specific circumstances. "
                f"See {self.faq_url} for more information."
            )
        if self._dual_issue_confirmed:
            msg += " (Dual-issue activity detected via SQ_ACTIVE_INST_VALU2 counter)"
        return msg
