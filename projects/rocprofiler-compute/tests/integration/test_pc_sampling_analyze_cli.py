# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

"""Integration tests for the analyze CLI on PC sampling workloads."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import List, NamedTuple, Optional, Tuple

import common
import pandas as pd
import pytest

from tests.integration import common as integration_common

# Source paths recorded in the fixture workloads' code object metadata.
VCOPY_SOURCE = "/app/projects/rocprofiler-compute/sample/vcopy.cpp"
HIP_RUNTIME_SOURCE = (
    "/rocm-venv/lib/python3.12/site-packages/_rocm_sdk_devel/include/hip/"
    "amd_detail/amd_hip_runtime.h"
)


class StoredPcSamplingWorkload(NamedTuple):
    """A stored PC sampling workload and the values analyze reads from it."""

    path: str
    sampled_line_count: int
    sample_total: int
    pid: int
    source_of_offset_8192: str
    source_of_offset_8256: str
    source_line_counts: List[Tuple[str, int]]
    referenced_source_lines: List[Tuple[str, Optional[int], Optional[str]]]


# The SDK tool wrote the first workload and the native tool the second, from
# separate runs, so their samples and the source line numbers differ.
STORED_WORKLOADS = [
    StoredPcSamplingWorkload(
        path="tests/workloads/vcopy_pc_sampling_only/MI350",
        sampled_line_count=19,
        sample_total=857,
        pid=698961,
        source_of_offset_8192=(
            f"{HIP_RUNTIME_SOURCE}:258 -> {HIP_RUNTIME_SOURCE}:317 -> {VCOPY_SOURCE}:36"
        ),
        source_of_offset_8256=(
            f"{HIP_RUNTIME_SOURCE}:? -> {HIP_RUNTIME_SOURCE}:308 -> {VCOPY_SOURCE}:36"
        ),
        source_line_counts=[(VCOPY_SOURCE, 227), (HIP_RUNTIME_SOURCE, 414)],
        referenced_source_lines=[
            (VCOPY_SOURCE, 36, "    int id = blockIdx.x*blockDim.x+threadIdx."),
            (VCOPY_SOURCE, 37, "    if (id < n)"),
            (VCOPY_SOURCE, 38, "      c[id] = a[id];"),
            (VCOPY_SOURCE, 39, "}"),
            (HIP_RUNTIME_SOURCE, None, None),
            (HIP_RUNTIME_SOURCE, 253, "__DEVICE__ unsigned int __hip_get_block_idx_x"),
            (HIP_RUNTIME_SOURCE, 258, "__DEVICE__ unsigned int __hip_get_block_dim_x"),
            (HIP_RUNTIME_SOURCE, 308, "  __HIP_DEVICE_BUILTIN(x, __hip_get_block_idx"),
            (HIP_RUNTIME_SOURCE, 317, "  __HIP_DEVICE_BUILTIN_INTERNAL(x, __hip_get_"),
        ],
    ),
    StoredPcSamplingWorkload(
        path="tests/workloads/vcopy_pc_sampling_only_native_tool/MI350",
        sampled_line_count=17,
        sample_total=855,
        pid=1141715,
        source_of_offset_8192=(
            f"{HIP_RUNTIME_SOURCE}:260 -> {HIP_RUNTIME_SOURCE}:319 -> {VCOPY_SOURCE}:42"
        ),
        source_of_offset_8256=(
            f"{HIP_RUNTIME_SOURCE}:? -> {HIP_RUNTIME_SOURCE}:310 -> {VCOPY_SOURCE}:42"
        ),
        source_line_counts=[(VCOPY_SOURCE, 233), (HIP_RUNTIME_SOURCE, 437)],
        referenced_source_lines=[
            (VCOPY_SOURCE, 42, "    int id = blockIdx.x*blockDim.x+threadIdx."),
            (VCOPY_SOURCE, 43, "    if (id < n)"),
            (VCOPY_SOURCE, 44, "      c[id] = a[id];"),
            (VCOPY_SOURCE, 45, "}"),
            (HIP_RUNTIME_SOURCE, None, None),
            (HIP_RUNTIME_SOURCE, 256, "__DEVICE__ unsigned int __hip_get_block_idx_x"),
            (HIP_RUNTIME_SOURCE, 260, "__DEVICE__ unsigned int __hip_get_block_dim_x"),
            (HIP_RUNTIME_SOURCE, 310, "  __HIP_DEVICE_BUILTIN(x, __hip_get_block_idx"),
            (HIP_RUNTIME_SOURCE, 319, "  __HIP_DEVICE_BUILTIN_INTERNAL(x, __hip_get_"),
        ],
    ),
]

parametrize_stored_workloads = pytest.mark.parametrize(
    "stored_workload",
    STORED_WORKLOADS,
    ids=["sdk_tool_json", "native_tool"],
)


# ═══════════════════════════════════════════════════════════════
# PC sampling analyze integration tests
# ═══════════════════════════════════════════════════════════════


@parametrize_stored_workloads
def test_pc_sampling_analyze_basic(
    binary_handler_analyze_rocprof_compute,
    capsys,
    stored_workload,
) -> None:
    """Run analyze on block 21 with default options and verify exit code 0."""
    workload_dir = integration_common.setup_workload_dir(stored_workload.path)
    code = binary_handler_analyze_rocprof_compute([
        "analyze",
        "--path",
        workload_dir,
        "--block",
        "21",
    ])
    assert code == 0
    captured = capsys.readouterr()
    assert "0.1 Top Kernels" in captured.out
    assert "0.2 Dispatch List" in captured.out

    common.clean_output_dir(True, workload_dir)


@parametrize_stored_workloads
def test_pc_sampling_analyze_kernel_filter(
    binary_handler_analyze_rocprof_compute,
    capsys,
    stored_workload,
) -> None:
    """Run analyze on block 21 with a single-kernel filter and verify exit code 0."""
    workload_dir = integration_common.setup_workload_dir(stored_workload.path)
    code = binary_handler_analyze_rocprof_compute([
        "analyze",
        "--path",
        workload_dir,
        "--block",
        "21",
        "--kernel",
        "0",
    ])
    assert code == 0
    captured = capsys.readouterr()
    assert "0.1 Top Kernels" in captured.out
    assert "0.2 Dispatch List" in captured.out
    assert "21. PC Sampling" in captured.out
    pc_sampling_output = captured.out.split("21. PC Sampling", maxsplit=1)[1]
    assert "issue_count" in pc_sampling_output
    assert "stall_count" in pc_sampling_output

    common.clean_output_dir(True, workload_dir)


@parametrize_stored_workloads
def test_pc_sampling_analyze_database_output(
    binary_handler_analyze_rocprof_compute,
    monkeypatch,
    stored_workload,
) -> None:
    """Preserve sampled rows, ISA attribution, and dispatches in database output."""
    workload_dir = Path(
        integration_common.setup_workload_dir(stored_workload.path)
    ).resolve()
    db_name = "pc_sampling_db_test"
    db_path = workload_dir / f"{db_name}.db"
    # --output-name rejects path separators, so run from inside the workload
    # dir to keep the db there; clean_output_dir then removes it with the dir.
    monkeypatch.chdir(workload_dir)
    try:
        code = binary_handler_analyze_rocprof_compute([
            "analyze",
            "--path",
            str(workload_dir),
            "--block",
            "21",
            "--output-format",
            "db",
            "--output-name",
            db_name,
        ])
        assert code == 0
        assert db_path.is_file()
        conn = sqlite3.connect(str(db_path))
        try:
            counts = {
                table: conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
                for table in (
                    "compute_code_object_store",
                    "compute_instruction_line",
                    "compute_pc_sample_state",
                    "compute_instruction_sample",
                )
            }
            line_count = counts["compute_instruction_line"]
            # The state table also holds source line states; count instruction
            # states only.
            state_count = conn.execute(
                "SELECT COUNT(*) FROM compute_pc_sample_state "
                "WHERE instruction_uuid IS NOT NULL"
            ).fetchone()[0]
            state_total = conn.execute(
                "SELECT SUM(total_count) FROM compute_pc_sample_state "
                "WHERE instruction_uuid IS NOT NULL"
            ).fetchone()[0]
            inst_sample_total = conn.execute(
                "SELECT SUM(count) FROM compute_instruction_sample"
            ).fetchone()[0]
            # Only dispatched kernels' ISA is stored, so every line is attributed.
            attributed = conn.execute(
                "SELECT COUNT(*) FROM compute_instruction_line il "
                "JOIN compute_kernel_symbol ks "
                "ON il.kernel_symbol_uuid = ks.kernel_symbol_uuid "
                "JOIN compute_kernel k ON ks.kernel_uuid = k.kernel_uuid"
            ).fetchone()[0]
            db_pc_sampling = pd.read_sql_query(
                "SELECT kernel_name, count, "
                "issue_count, stall_count, "
                "wave_occupancy_percent, active_thread_percent, stall_reason "
                "FROM compute_pc_sampling_summary_view "
                "ORDER BY kernel_name",
                conn,
            )
            db_isa = integration_common.read_per_kernel_isa_rows(conn)
            # Derived wave metrics live on the state table; the summary view
            # does not carry them.
            db_wave_metrics = pd.read_sql_query(
                "SELECT active_thread_percent, wave_occupancy_percent "
                "FROM compute_pc_sample_state WHERE instruction_uuid IS NOT NULL",
                conn,
            )
            pc_sampling_views = conn.execute(
                "SELECT name FROM sqlite_master "
                "WHERE type = 'view' AND name LIKE 'compute_pc_sampling%' "
                "ORDER BY name"
            ).fetchall()
            db_dispatch_count = conn.execute(
                "SELECT dispatch_count FROM compute_kernel_view"
            ).fetchone()[0]
            db_code_object_process_ids = conn.execute(
                "SELECT DISTINCT pid FROM compute_code_object_store"
            ).fetchall()
            db_source_line_counts = conn.execute(
                "SELECT file_path, COUNT(*) FROM compute_source_lines_view "
                "GROUP BY file_path ORDER BY file_path"
            ).fetchall()
            # Content is clipped: these are long header lines.
            db_referenced_source_lines = conn.execute(
                "SELECT f.file_path, l.line_number, substr(l.content, 1, 45) "
                "FROM compute_instruction_source_line isl "
                "JOIN compute_source_line l "
                "ON l.source_line_uuid = isl.source_line_uuid "
                "JOIN compute_source_file f "
                "ON f.source_file_uuid = l.source_file_uuid "
                "GROUP BY f.file_path, l.line_number "
                "ORDER BY f.file_path, l.line_number"
            ).fetchall()
        finally:
            conn.close()
        assert counts["compute_code_object_store"] > 0
        # Only sampled offsets carry a sample state; the dispatched kernels' full
        # disassembly is added as extra lines, so lines outnumber states.
        assert state_count == stored_workload.sampled_line_count
        assert line_count == 20
        # Un-dispatched ISA is never stored, so no line is left un-attributed.
        assert attributed == line_count
        # inst_type is a per-sample class, so its counts sum to the sample total.
        assert state_total == stored_workload.sample_total
        assert inst_sample_total == state_total
        assert len(db_pc_sampling) == 1
        assert db_pc_sampling["count"].sum() == stored_workload.sample_total
        # The static type is filled from the disassembly, so every sampled line
        # of a real workload carries one.
        sampled_isa = db_isa[db_isa["count"].notna()]
        assert len(sampled_isa) == state_count
        assert sampled_isa["instruction_type"].notna().all()
        assert len(db_wave_metrics) == state_count
        # Every sample in this workload carries a full wave64 mask
        # (0xFFFFFFFFFFFFFFFF) against sysinfo wave_size 64, so each line is
        # exactly 100% active. This pins the popcount against mask precision loss.
        assert (db_wave_metrics["active_thread_percent"] == 100.0).all()
        # wave_cnt varies per sample (4..32) against max_waves_per_cu 32, so
        # occupancy differs per line; assert only that it is populated and sane.
        assert db_wave_metrics["wave_occupancy_percent"].notna().all()
        assert (
            db_wave_metrics["wave_occupancy_percent"]
            .between(0, 100, inclusive="right")
            .all()
        )
        assert pc_sampling_views == [("compute_pc_sampling_summary_view",)]
        assert db_dispatch_count == 3
        assert db_code_object_process_ids == [(stored_workload.pid,)]
        # The chain is rebuilt innermost first.
        assert (
            db_isa.loc[db_isa["offset"] == 8192, "source"].item()
            == stored_workload.source_of_offset_8192
        )
        assert (
            db_isa.loc[db_isa["offset"] == 8256, "source"].item()
            == stored_workload.source_of_offset_8256
        )
        # Each file is stored whole, plus one null-line row for the ":?" frame.
        assert db_source_line_counts == stored_workload.source_line_counts
        assert db_referenced_source_lines == stored_workload.referenced_source_lines
    finally:
        common.clean_output_dir(True, str(workload_dir))


@parametrize_stored_workloads
def test_pc_sampling_analyze_csv_output(
    binary_handler_analyze_rocprof_compute,
    monkeypatch,
    stored_workload,
) -> None:
    """Preserve PC sampling totals and dispatch counts in CSV output."""
    workload_dir = Path(
        integration_common.setup_workload_dir(stored_workload.path)
    ).resolve()
    csv_name = "pc_sampling_csv_test"
    monkeypatch.chdir(workload_dir)
    try:
        code = binary_handler_analyze_rocprof_compute([
            "analyze",
            "--path",
            str(workload_dir),
            "--block",
            "21",
            "--output-format",
            "csv",
            "--output-name",
            csv_name,
        ])
        assert code == 0

        csv_dir = workload_dir / csv_name
        summary_csv = csv_dir / "pc_sampling_summary.csv"
        assert summary_csv.is_file()
        csv_pc_sampling = pd.read_csv(summary_csv)
        csv_kernel = pd.read_csv(csv_dir / "kernel.csv")
        assert len(csv_pc_sampling) == 1
        assert csv_pc_sampling["count"].sum() == stored_workload.sample_total
        assert csv_pc_sampling["active_thread_percent"].eq(100.0).all()
        assert csv_pc_sampling["wave_occupancy_percent"].gt(0).all()
        assert csv_pc_sampling["wave_occupancy_percent"].le(100).all()
        assert csv_kernel.iloc[0]["dispatch_count"] == 3
        csv_source_lines = pd.read_csv(csv_dir / "source_lines.csv")
        assert set(csv_source_lines["file_path"]) == {
            VCOPY_SOURCE,
            HIP_RUNTIME_SOURCE,
        }
        # Every sampling row must resolve to a kernel the kernel view exposes.
        assert set(csv_pc_sampling["kernel_uuid"]) <= set(csv_kernel["kernel_uuid"])
    finally:
        common.clean_output_dir(True, str(workload_dir))


@parametrize_stored_workloads
def test_pc_sampling_analyze_list_stats(
    binary_handler_analyze_rocprof_compute,
    capsys,
    stored_workload,
) -> None:
    """
    Run analyze with --list-stats on a PC sampling workload
    and verify exit code 0.
    """
    workload_dir = integration_common.setup_workload_dir(stored_workload.path)
    try:
        code = binary_handler_analyze_rocprof_compute([
            "analyze",
            "--path",
            workload_dir,
            "--list-stats",
        ])
        assert code == 0
        captured = capsys.readouterr()
        assert "Detected Kernels" in captured.out
        assert "Dispatch list" in captured.out
    finally:
        common.clean_output_dir(True, workload_dir)
