# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT
"""Analyze-only capture views; profile provenance remains stdlib-only."""

import json
from typing import Any, Dict, List, Optional

import pandas as pd

from utils.metric_contracts import CONTRACTS


def analysis_rows(rows: pd.DataFrame) -> pd.DataFrame:
    """Mask analysis-only TA values and retain originals as auxiliary counters."""
    context = rows.attrs.get("metric_capture")
    if not context or context["architecture"] != "gfx1100":
        return rows
    if context["analysis_scope"] != "kernel":
        return rows
    records = []
    for row in rows.to_dict("records"):
        contract = CONTRACTS.get(row["Counter_Name"])
        if contract and not contract[2]:
            capture = dict(row)
            capture["Counter_Name"] = "Capture_" + row["Counter_Name"]
            records.append(capture)
            row["Counter_Value"] = float("nan")
        records.append(row)
    result = rows.__class__(records)
    result.attrs.update(rows.attrs)
    return result


def annotate_wide_frame(frame: pd.DataFrame, context: Optional[Dict[str, Any]]) -> None:
    """Keep provenance and labels in exported columns as well as frame metadata."""
    if not context or context["architecture"] != "gfx1100":
        return
    frame.attrs["metric_capture"] = context
    frame["Metric_Capture_Mode"] = context["capture_mode"]
    frame["Metric_Analysis_Scope"] = context["analysis_scope"]
    frame["Metric_Capture_Origin"] = context["capture_origin"]
    frame["Metric_Labels"] = json.dumps({name: c[0] for name, c in CONTRACTS.items()})


def contract_rows(frame: pd.DataFrame) -> List[Dict[str, Any]]:
    """Expose the same interpretation in human-readable and database exports."""
    context = frame.attrs.get("metric_capture")
    if not context or context["architecture"] != "gfx1100":
        return []
    records = []
    for row in frame.to_dict("records"):
        for name, (display, unit, windowed) in CONTRACTS.items():
            if name not in row:
                continue
            status = "scope_declared"
            if context["capture_mode"] == "unknown":
                status = "unverified_capture"
            if not windowed:
                status = "capture_only_unwindowed"
                if context["analysis_scope"] == "kernel":
                    status = "not_reported_as_kernel_metric"
            records.append({
                "Dispatch_ID": row.get("Dispatch_ID"),
                "Counter_Name": name,
                "Metric_Display_Name": display,
                "Metric_Unit": unit,
                "Counter_Value": row[name],
                "Capture_Counter_Value": row.get("Capture_" + name, row[name]),
                "Metric_Interpretation_Status": status,
                "Metric_Capture_Mode": context["capture_mode"],
            })
    return records
