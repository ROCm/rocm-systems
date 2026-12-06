# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT
"""Original data, analysis masks and capture fields survive merge and export."""

import json
import sqlite3
from pathlib import Path

import pandas as pd
import pytest

from utils import file_io, metric_contracts, metric_views


def make_workload(path: Path, mode="dispatch", scope="kernel"):
    context = metric_contracts.capture_context("gfx1100", mode, scope)
    metric_contracts.write_context(path, context)
    rows = pd.DataFrame({
        "Counter_Name": [
            "MeanOccupancyPerActiveCU",
            "MemUnitBusy",
            "TA_TA_BUSY",
            "SQ_WAVES",
        ],
        "Counter_Value": [4.0, 60.0, 500.0, 4.0],
    })
    for name, value in {
        "GPU_ID": 3,
        "Dispatch_ID": 1,
        "Kernel_Name": "scope_control",
        "Kernel_ID": 1,
        "Grid_Size": 128,
        "Workgroup_Size": 128,
        "LDS_Per_Workgroup": 0,
        "Scratch_Per_Workitem": 0,
        "Arch_VGPR": 16,
        "Accum_VGPR": 0,
        "SGPR": 16,
        "Start_Timestamp": 100,
        "End_Timestamp": 200,
    }.items():
        rows[name] = value
    file = path / "results_pmc_perf_0.csv.gz"
    rows.to_csv(file, index=False)
    return file


def test_native_values_remain_original_and_analysis_only_is_masked(tmp_path: Path):
    file = make_workload(tmp_path)
    original = file.read_bytes()
    raw = file_io._read_counter_rows(tmp_path).set_index("Counter_Name")
    assert raw.loc["MemUnitBusy", "Counter_Value"] == 60.0
    merged, passes = file_io.create_df_pmc(str(tmp_path), 0)
    assert file.read_bytes() == original
    assert pd.isna(merged.loc[0, "MemUnitBusy"])
    assert merged.loc[0, "Capture_MemUnitBusy"] == 60.0
    assert pd.isna(passes["pmc_perf_0"]["MemUnitBusy"].iloc[0])
    assert passes["pmc_perf_0"]["Capture_MemUnitBusy"].iloc[0] == 60.0
    assert merged.loc[0, "MeanOccupancyPerActiveCU"] == 4.0
    labels = json.loads(merged.loc[0, "Metric_Labels"])
    assert labels["MeanOccupancyPerActiveCU"] == "MeanOccupancyPerActiveWGP"


def test_capture_values_and_provenance_survive_csv_and_sqlite(tmp_path: Path):
    make_workload(tmp_path)
    merged, _passes = file_io.create_df_pmc(str(tmp_path), 0)
    merged.to_csv(tmp_path / "wide.csv", index=False)
    restored = pd.read_csv(tmp_path / "wide.csv")
    assert pd.isna(restored.loc[0, "MemUnitBusy"])
    assert restored.loc[0, "Capture_MemUnitBusy"] == 60.0
    with sqlite3.connect(tmp_path / "scope.sqlite") as connection:
        merged.to_sql("counter_export", connection, index=False)
        result = connection.execute(
            "SELECT MemUnitBusy, Capture_MemUnitBusy, Metric_Capture_Mode "
            "FROM counter_export"
        ).fetchone()
    assert result == (None, 60.0, "dispatch")
    presentation = metric_views.contract_rows(merged)
    memory = next(r for r in presentation if r["Counter_Name"] == "MemUnitBusy")
    assert memory["Capture_Counter_Value"] == 60.0
    assert memory["Metric_Display_Name"] == "MaxTABusyPercentInCapture"
    assert memory["Metric_Interpretation_Status"] == "not_reported_as_kernel_metric"


def test_agent_capture_remains_available_in_capture_scope(tmp_path: Path):
    make_workload(tmp_path, "agent", "capture")
    merged, _passes = file_io.create_df_pmc(str(tmp_path), 0)
    assert merged.loc[0, "MemUnitBusy"] == 60.0
    assert merged.loc[0, "Metric_Analysis_Scope"] == "capture"


def test_false_agent_kernel_metadata_is_rejected_before_reading(tmp_path: Path):
    make_workload(tmp_path)
    metadata = json.loads((tmp_path / metric_contracts.CAPTURE_FILE).read_text())
    metadata["capture_mode"] = "agent"
    (tmp_path / metric_contracts.CAPTURE_FILE).write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="requires dispatch"):
        file_io.create_df_pmc(str(tmp_path), 0)
