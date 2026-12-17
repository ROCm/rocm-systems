# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

import csv
import sqlite3
from pathlib import Path
from typing import Callable, List, Mapping, Set

import common
import pandas as pd
import pytest

from pc_sampling.pc_sampling_csv_export import INSTRUCTION_TYPE_COMPARISON_FILE_NAME
from pc_sampling.per_kernel_isa_export import PER_KERNEL_DIRECTORY_NAME
from pc_sampling.per_source_line_export import SOURCE_LINE_FILE_SUFFIX
from tests.integration import common as integration_common

config = {}
config["app_1"] = ["./tests/vcopy", "-n", "1048576", "-b", "256", "-i", "3"]
config["app_mat_mul_max"] = ["./tests/mat_mul_max"]
config["app_conjugate_gradient"] = ["./tests/conjugate_gradient/conjugate_gradient"]
config["cleanup"] = True

num_devices = 1

CG_KERNEL_NAMES = frozenset({"kernel_spmv_csr", "kernel_cg_update_reduce"})
CG_SOURCE_FILE_NAMES = frozenset({"cg_spmv.hip", "cg_update.hip"})
# The per-kernel PC sampling columns of stochastic sampling
STOCHASTIC_KERNEL_COLUMNS = (
    "issue_count",
    "stall_count",
    "hole_percent",
    "active_percent",
    "hotspot_percent",
    "valu_active_percent",
    "matrix_active_percent",
)
PERCENT_COLUMNS = ["Hole percent", "Active percent", "Hotspot percent"]
DEBUG_OUTPUT_NAME = "pc_sampling_debug"
CODE_OBJECT_INFO_SUFFIX = "_code_obj_info.json"
PC_SAMPLES_PREFIX = "pc_samples_pc_sampling_"
PC_SAMPLES_SUFFIX = ".csv.gz"


def pc_sampling_file_pids(file_names: Set[str], suffix: str) -> Set[int]:
    """Return the numeric PID prefixes of the files ending in ``suffix``."""
    prefixes = [
        file_name[: -len(suffix)]
        for file_name in file_names
        if file_name.endswith(suffix)
    ]
    assert all(prefix.isdigit() for prefix in prefixes), (
        f"expected numeric PID prefixes on *{suffix}, got {prefixes}"
    )
    process_ids = {int(prefix) for prefix in prefixes}
    assert len(process_ids) == len(prefixes), f"expected unique PIDs, got {prefixes}"
    return process_ids


def _assert_pc_sampling_files(
    workload_dir: str, file_dict: Mapping[str, object], expected_count: int = 1
) -> None:
    """Assert the PID-prefixed samples and code-object files of the native tool."""
    file_names = set(file_dict)
    code_object_files = [
        file_name
        for file_name in file_names
        if file_name.endswith(CODE_OBJECT_INFO_SUFFIX)
    ]
    assert len(code_object_files) == expected_count, (
        f"expected {expected_count} *{CODE_OBJECT_INFO_SUFFIX}, got {code_object_files}"
    )
    sample_pids = {
        int(path.name[len(PC_SAMPLES_PREFIX) : -len(PC_SAMPLES_SUFFIX)])
        for path in Path(workload_dir).glob(f"{PC_SAMPLES_PREFIX}*{PC_SAMPLES_SUFFIX}")
    }
    assert len(sample_pids) == expected_count, (
        f"expected {expected_count} {PC_SAMPLES_PREFIX}*, got {sample_pids}"
    )

    assert sample_pids == pc_sampling_file_pids(file_names, CODE_OBJECT_INFO_SUFFIX)

    # No results JSON: the native tool samples alone.
    remaining = file_names - set(code_object_files)
    assert remaining == {"sysinfo.csv"}


def assert_stochastic_database(database_path: Path) -> None:
    """Check the PC sampling tables and views of a stochastic analysis database."""
    connection = sqlite3.connect(str(database_path))
    try:
        instruction_states = pd.read_sql_query(
            "SELECT s.total_count, s.active_thread_percent, s.wave_occupancy_percent, "
            "s.hole_percent, s.active_percent, s.hotspot_percent, "
            "t.text AS hardware_instruction_type "
            "FROM compute_pc_sample_state s "
            "LEFT JOIN compute_hardware_instruction_type_lookup t "
            "ON s.hardware_instruction_type_uuid "
            "= t.hardware_instruction_type_lookup_uuid "
            "WHERE s.instruction_uuid IS NOT NULL",
            connection,
        )
        source_line_states = pd.read_sql_query(
            "SELECT hotspot_percent, hardware_instruction_type_uuid "
            "FROM compute_pc_sample_state WHERE source_line_uuid IS NOT NULL",
            connection,
        )
        kernel_states = pd.read_sql_query(
            "SELECT hotspot_percent, active_percent, valu_active_percent, "
            "matrix_active_percent "
            "FROM compute_pc_sample_state WHERE kernel_uuid IS NOT NULL",
            connection,
        )
        instruction_sample_total = connection.execute(
            "SELECT SUM(count) FROM compute_instruction_sample"
        ).fetchone()[0]
        summary = pd.read_sql_query(
            "SELECT * FROM compute_pc_sampling_summary_view", connection
        )
        isa_rows = integration_common.read_per_kernel_isa_rows(connection)
        line_count = connection.execute(
            "SELECT COUNT(*) FROM compute_instruction_line"
        ).fetchone()[0]
        attributed_line_count = connection.execute(
            "SELECT COUNT(*) FROM compute_instruction_line il "
            "JOIN compute_kernel_symbol ks "
            "ON il.kernel_symbol_uuid = ks.kernel_symbol_uuid "
            "JOIN compute_kernel k ON ks.kernel_uuid = k.kernel_uuid"
        ).fetchone()[0]
        pc_sampling_views = connection.execute(
            "SELECT name FROM sqlite_master "
            "WHERE type = 'view' AND name LIKE 'compute_pc_sampling%' "
            "ORDER BY name"
        ).fetchall()
        captured_source_paths = [
            file_path
            for (file_path,) in connection.execute(
                "SELECT file_path FROM compute_source_file "
                "WHERE md5_checksum IS NOT NULL"
            )
        ]
    finally:
        connection.close()

    sample_total = instruction_states["total_count"].sum()
    # inst_type is a per-sample class, so its counts sum to the sample total.
    assert instruction_sample_total == sample_total
    assert summary["count"].sum() == sample_total
    # Only dispatched kernels' ISA is stored, so every line is attributed.
    assert attributed_line_count == line_count
    # The static type is filled from the disassembly, so every sampled line of a
    # real workload carries one.
    sampled_isa_rows = isa_rows[isa_rows["count"].notna()]
    assert sampled_isa_rows["instruction_type"].notna().all()
    assert sampled_isa_rows["hardware_instruction_type"].notna().any()
    # A scalar instruction can run while every lane is off.
    assert instruction_states["active_thread_percent"].between(0, 100).all()
    assert (
        instruction_states["wave_occupancy_percent"]
        .between(0, 100, inclusive="right")
        .all()
    )
    # Every percent is a share of all samples of the workload.
    assert instruction_states["hotspot_percent"].sum() == pytest.approx(100)
    assert summary["hotspot_percent"].sum() == pytest.approx(100)
    assert (
        instruction_states["hole_percent"] + instruction_states["active_percent"]
        <= instruction_states["hotspot_percent"] * (1 + 1e-9)
    ).all()
    assert (
        summary["valu_active_percent"] + summary["matrix_active_percent"]
        <= summary["active_percent"] * (1 + 1e-9)
    ).all()
    # Every kernel has a row, and the kernels together cover all samples.
    assert not kernel_states.empty
    assert kernel_states["hotspot_percent"].sum() == pytest.approx(100)
    assert (
        kernel_states["valu_active_percent"] + kernel_states["matrix_active_percent"]
        <= kernel_states["active_percent"] * (1 + 1e-9)
    ).all()
    assert source_line_states["hotspot_percent"].notna().any()
    assert source_line_states["hardware_instruction_type_uuid"].isna().all()
    assert pc_sampling_views == [("compute_pc_sampling_summary_view",)]
    # The CG kernels are built with debug info, so their sources are captured.
    assert CG_SOURCE_FILE_NAMES <= {Path(path).name for path in captured_source_paths}


def assert_stochastic_terminal_output(
    analyze: Callable[[List[str]], int],
    workload_path: Path,
    capsys: pytest.CaptureFixture,
) -> None:
    """Check the terminal output of analyze on a stochastic workload.

    Analyze runs from inside the workload folder, so the debug output folder
    lands there.
    """
    capsys.readouterr()
    assert (
        analyze([
            "analyze",
            "--path",
            str(workload_path),
            "--debug-pc-sampling-instruction-types",
            "--output-name",
            DEBUG_OUTPUT_NAME,
        ])
        == 0
    )
    output = capsys.readouterr().out
    assert "0.1 Top Kernels" in output
    assert "0.2 Dispatch List" in output
    pc_sampling_output = output.split("PC Sampling", maxsplit=1)[1]
    for column in STOCHASTIC_KERNEL_COLUMNS:
        assert column in pc_sampling_output
    instruction_types = pd.read_csv(
        workload_path / DEBUG_OUTPUT_NAME / INSTRUCTION_TYPE_COMPARISON_FILE_NAME
    )
    assert instruction_types["workload"].notna().all()
    assert instruction_types["hardware_instruction_type"].notna().all()

    assert analyze(["analyze", "--path", str(workload_path), "--kernel", "0"]) == 0
    pc_sampling_output = capsys.readouterr().out.split("PC Sampling", maxsplit=1)[1]
    for column in STOCHASTIC_KERNEL_COLUMNS:
        assert column in pc_sampling_output

    assert analyze(["analyze", "--path", str(workload_path), "--list-stats"]) == 0
    output = capsys.readouterr().out
    assert "Detected Kernels" in output
    assert "Dispatch list" in output


def assert_stochastic_csv_output(
    analyze: Callable[[List[str]], int], workload_path: Path, csv_name: str
) -> None:
    """Check the CSV output of analyze on a stochastic workload.

    Analyze runs from inside the workload folder, so the output lands there.
    """
    assert (
        analyze([
            "analyze",
            "--path",
            str(workload_path),
            "--output-format",
            "csv",
            "--output-name",
            csv_name,
        ])
        == 0
    )
    csv_path = workload_path / csv_name
    summary = pd.read_csv(csv_path / "pc_sampling_summary.csv")
    kernels = pd.read_csv(csv_path / "kernel.csv")
    source_files = pd.read_csv(csv_path / "source_lines.csv").drop_duplicates(
        "file_path"
    )
    # Every sampling row must resolve to a kernel the kernel view exposes.
    assert set(summary["kernel_uuid"]) <= set(kernels["kernel_uuid"])
    assert (kernels["dispatch_count"] > 0).all()
    # The CSV values are not rounded, so the kernels sum to 100.
    assert summary["hotspot_percent"].sum() == pytest.approx(100)
    assert summary["active_thread_percent"].between(0, 100, inclusive="right").all()

    # The export folder is named after the last two folders of the workload path.
    export_path = (
        csv_path
        / PER_KERNEL_DIRECTORY_NAME
        / workload_path.parent.name
        / workload_path.name
    )
    # Each captured source file is exported under its capture-host path, with
    # its per-source-line file beside it.
    captured_sources = [
        Path(file_path).relative_to("/")
        for file_path in source_files.loc[
            source_files["md5_checksum"].notna(), "file_path"
        ]
    ]
    assert set(common.read_binary_file_tree(export_path / "source")) == {
        *captured_sources,
        *(
            source.with_name(f"{source.name}{SOURCE_LINE_FILE_SUFFIX}")
            for source in captured_sources
        ),
    }
    for source in captured_sources:
        if source.name not in CG_SOURCE_FILE_NAMES:
            continue
        source_line_counts = pd.read_csv(
            export_path
            / "source"
            / source.with_name(f"{source.name}{SOURCE_LINE_FILE_SUFFIX}")
        )
        assert source_line_counts["Hotspot percent"].gt(0).any()

    # Each CG kernel has an ISA folder named by its short name and its uuid.
    cg_kernels = kernels[kernels["kernel_name"].isin(CG_KERNEL_NAMES)]
    isa_paths = sorted(export_path.rglob("isa_*.csv"))
    assert {
        f"{kernel.short_name}_uuid_{kernel.kernel_uuid}"
        for kernel in cg_kernels.itertuples()
    } <= {isa_path.parent.name for isa_path in isa_paths}
    for isa_path in isa_paths:
        with isa_path.open(newline="", encoding="utf-8") as isa_file:
            header, *rows = list(csv.reader(isa_file))
        assert header[:5] == [
            "Instruction line number",
            "Code object offset",
            "Instruction line",
            "Instruction type",
            "Hardware instruction type",
        ]
        assert set(PERCENT_COLUMNS) <= set(header)
        assert header[-3:] == ["Source", "Code object id", "Pid"]
        assert [row[0] for row in rows] == [
            str(line_number) for line_number in range(1, len(rows) + 1)
        ]


def test_pc_sampling_host_trap(
    binary_handler_profile_rocprof_compute, monkeypatch, soc
):
    """
    Test that PC sampling works with --pc-sampling-method host_trap.
    """
    integration_common.require_pc_sampling_gpu(soc)
    monkeypatch.setenv("ROCPROF", "rocprofiler-sdk")

    options = [
        "--experimental",
        "--pc-sampling",
        "--pc-sampling-method",
        "host_trap",
    ]

    workload_dir = common.get_output_dir()

    code, stdout, stderr = binary_handler_profile_rocprof_compute(
        config,
        workload_dir,
        options,
        check_success=False,
        capture_output=True,
        stream=True,
        roof=False,
        app_name="app_mat_mul_max",
    )

    integration_common.skip_if_pc_sampling_unsupported(stdout, stderr, workload_dir)

    assert code == 0
    file_dict = integration_common.check_non_pmc_files(workload_dir, num_devices, 1)
    _assert_pc_sampling_files(workload_dir, file_dict)

    common.clean_output_dir(config["cleanup"], workload_dir)


def test_pc_sampling_stochastic(
    binary_handler_profile_rocprof_compute, monkeypatch, soc
):
    """
    Test that PC sampling works with --pc-sampling-method stochastic.
    """
    integration_common.require_pc_sampling_gpu(soc, is_stochastic=True)
    monkeypatch.setenv("ROCPROF", "rocprofiler-sdk")

    options = [
        "--experimental",
        "--pc-sampling",
        "--pc-sampling-method",
        "stochastic",
    ]

    workload_dir = common.get_output_dir()

    code, stdout, stderr = binary_handler_profile_rocprof_compute(
        config,
        workload_dir,
        options,
        check_success=False,
        capture_output=True,
        stream=True,
        roof=False,
        app_name="app_mat_mul_max",
    )

    integration_common.skip_if_pc_sampling_unsupported(stdout, stderr, workload_dir)

    assert code == 0
    file_dict = integration_common.check_non_pmc_files(workload_dir, num_devices, 1)
    _assert_pc_sampling_files(workload_dir, file_dict)

    common.clean_output_dir(config["cleanup"], workload_dir)


@pytest.mark.parametrize("sampling_method", ["host_trap", "stochastic"])
def test_multiprocess_pc_sampling_distinct_code_objects(
    binary_handler_profile_rocprof_compute,
    binary_handler_analyze_rocprof_compute,
    capsys,
    monkeypatch,
    sampling_method,
    soc,
):
    """Assert each process keeps its own code-object ID for the same kernel.

    The workload runs both kernels in two processes, in opposite order. HIP
    assigns code-object IDs on first launch, so a kernel gets a different ID in
    each process and one ID names a different kernel in each. Analyze has to key
    on (pid, code object) throughout, never on the ID alone, or it would both
    split one kernel and merge two.
    """
    integration_common.require_pc_sampling_gpu(
        soc, is_stochastic=sampling_method == "stochastic"
    )
    monkeypatch.setenv("ROCPROF", "rocprofiler-sdk")

    options = [
        "--experimental",
        "--pc-sampling",
        "--pc-sampling-method",
        sampling_method,
    ]
    workload_dir = common.get_output_dir(param_id=sampling_method)

    code, stdout, stderr = binary_handler_profile_rocprof_compute(
        config,
        workload_dir,
        options,
        check_success=False,
        capture_output=True,
        stream=True,
        roof=False,
        app_name="app_conjugate_gradient",
    )

    integration_common.skip_if_pc_sampling_unsupported(stdout, stderr, workload_dir)

    assert code == 0
    file_dict = integration_common.check_non_pmc_files(workload_dir, num_devices, 1)
    _assert_pc_sampling_files(workload_dir, file_dict, expected_count=2)

    # --output-name forbids path separators, so the db lands in the cwd; run
    # from the workload dir to keep it there for clean_output_dir to remove.
    workload_path = Path(workload_dir).resolve()
    database_name = f"cg_code_objects_{sampling_method}"
    monkeypatch.chdir(workload_path)
    code = binary_handler_analyze_rocprof_compute([
        "analyze",
        "--path",
        str(workload_path),
        "--output-format",
        "db",
        "--output-name",
        database_name,
    ])
    assert code == 0

    database_path = workload_path / f"{database_name}.db"
    assert database_path.is_file()
    # Only CSV output exports the per-kernel files.
    assert not (workload_path / database_name / PER_KERNEL_DIRECTORY_NAME).exists()
    connection = sqlite3.connect(str(database_path))
    try:
        summary_kernel_names = pd.read_sql_query(
            "SELECT kernel_name FROM compute_pc_sampling_summary_view", connection
        )["kernel_name"]
        isa_rows = integration_common.read_per_kernel_isa_rows(connection)
        kernels = pd.read_sql_query(
            "SELECT kernel_uuid, kernel_name FROM compute_kernel_view", connection
        )
    finally:
        connection.close()

    # The summary merges both processes into one row per kernel.
    assert sorted(
        name for name in summary_kernel_names if name in CG_KERNEL_NAMES
    ) == sorted(CG_KERNEL_NAMES)

    # The HIP runtime's own code object is sampled too; only the CG kernels are
    # the subject here.
    samples = isa_rows[isa_rows["count"].notna()].merge(kernels, on="kernel_uuid")
    cg_samples = samples[samples["kernel_name"].isin(CG_KERNEL_NAMES)]
    assert set(cg_samples["kernel_name"]) == CG_KERNEL_NAMES

    per_kernel = cg_samples.groupby("kernel_name").agg(
        processes=("pid", "nunique"), code_objects=("code_object_id", "nunique")
    )
    assert (per_kernel["processes"] == 2).all()
    assert (per_kernel["code_objects"] == 2).all()

    # The reverse hazard: each ID names a different kernel in the two processes.
    assert (cg_samples.groupby("code_object_id")["kernel_name"].nunique() == 2).all()

    if sampling_method == "stochastic":
        assert_stochastic_database(database_path)
        assert_stochastic_terminal_output(
            binary_handler_analyze_rocprof_compute, workload_path, capsys
        )
        assert_stochastic_csv_output(
            binary_handler_analyze_rocprof_compute,
            workload_path,
            f"cg_code_objects_{sampling_method}_csv",
        )

    common.clean_output_dir(config["cleanup"], str(workload_path))


def test_multi_rank_pc_sampling_only(
    binary_handler_profile_rocprof_compute, monkeypatch, soc
):
    """
    Test that no multi-rank warning is printed when running with only
    --pc-sampling (PC sampling only mode requires a single pass) with multi-rank.
    """
    integration_common.require_pc_sampling_gpu(soc)
    monkeypatch.setenv("ROCPROF", "rocprofiler-sdk")

    monkeypatch.setenv("OMPI_COMM_WORLD_RANK", "0")
    monkeypatch.setenv("OMPI_COMM_WORLD_SIZE", "2")

    workload_dir = common.get_output_dir()

    options = [
        "--experimental",
        "--pc-sampling",
        "--pc-sampling-method",
        "host_trap",
    ]

    _, stdout, stderr = binary_handler_profile_rocprof_compute(
        config,
        workload_dir,
        options,
        app_name="app_1",
        capture_output=True,
        stream=True,
        check_success=False,
    )

    integration_common.skip_if_pc_sampling_unsupported(stdout, stderr, workload_dir)

    output = stdout + stderr
    assert "Multi-rank application detected" not in output

    common.clean_output_dir(config["cleanup"], workload_dir)


def test_multi_rank_warning_pc_sampling_with_counters(
    binary_handler_profile_rocprof_compute, monkeypatch, soc
):
    """
    Test that a multi-rank warning is printed when running with --pc-sampling
    and a block (PC sampling with counters mode requires multiple passes)
    with multi-rank.
    """
    integration_common.require_pc_sampling_gpu(soc)
    monkeypatch.setenv("ROCPROF", "rocprofiler-sdk")

    monkeypatch.setenv("OMPI_COMM_WORLD_RANK", "0")
    monkeypatch.setenv("OMPI_COMM_WORLD_SIZE", "2")

    workload_dir = common.get_output_dir()

    options = [
        "--experimental",
        "--pc-sampling",
        "--block",
        "2",
        "--pc-sampling-method",
        "host_trap",
    ]

    _, stdout, stderr = binary_handler_profile_rocprof_compute(
        config,
        workload_dir,
        options,
        app_name="app_1",
        capture_output=True,
        stream=True,
        check_success=False,
    )

    integration_common.skip_if_pc_sampling_unsupported(stdout, stderr, workload_dir)

    output = stdout + stderr
    assert "Multi-rank application detected" in output
    assert "Application replay mode" in output
    assert "--iteration-multiplexing" in output
    assert "--block" not in output
    assert "--set" in output

    common.clean_output_dir(config["cleanup"], workload_dir)


def test_pc_sampling_profile_then_analyze(
    binary_handler_profile_rocprof_compute,
    binary_handler_analyze_rocprof_compute,
    capsys,
    monkeypatch,
    soc,
):
    """
    End-to-end: profile with PC sampling (host_trap), then
    run analysis on the profiling output.
    """
    integration_common.require_pc_sampling_gpu(soc)
    monkeypatch.setenv("ROCPROF", "rocprofiler-sdk")

    options = [
        "--experimental",
        "--pc-sampling",
        "--pc-sampling-method",
        "host_trap",
    ]

    workload_dir = common.get_output_dir()

    code, stdout, stderr = binary_handler_profile_rocprof_compute(
        config,
        workload_dir,
        options,
        check_success=False,
        capture_output=True,
        stream=True,
        roof=False,
        app_name="app_mat_mul_max",
    )

    integration_common.skip_if_pc_sampling_unsupported(stdout, stderr, workload_dir)

    assert code == 0
    file_dict = integration_common.check_non_pmc_files(workload_dir, num_devices, 1)
    _assert_pc_sampling_files(workload_dir, file_dict)

    code = binary_handler_analyze_rocprof_compute(
        [
            "analyze",
            "--path",
            workload_dir,
        ],
    )
    assert code == 0

    captured = capsys.readouterr()
    assert "0.1 Top Kernels" in captured.out
    assert "0.2 Dispatch List" in captured.out

    workload_path = Path(workload_dir)

    kernel_top_csv = workload_path / "pmc_kernel_top.csv"
    assert kernel_top_csv.exists()
    kernel_top_header = kernel_top_csv.read_text().splitlines()[0]
    assert "Kernel_Name" in kernel_top_header
    assert "Count" in kernel_top_header
    assert "Percent" in kernel_top_header

    dispatch_info_csv = workload_path / "pmc_dispatch_info.csv"
    assert dispatch_info_csv.exists()
    dispatch_info_header = dispatch_info_csv.read_text().splitlines()[0]
    assert "Dispatch_ID" in dispatch_info_header
    assert "Kernel_Name" in dispatch_info_header
    assert "GPU_ID" in dispatch_info_header

    code = binary_handler_analyze_rocprof_compute(
        [
            "analyze",
            "--path",
            workload_dir,
            "--kernel",
            "0",
        ],
    )
    assert code == 0

    captured = capsys.readouterr()
    assert "0.1 Top Kernels" in captured.out
    assert "0.2 Dispatch List" in captured.out
    assert "PC Sampling" in captured.out

    common.clean_output_dir(config["cleanup"], workload_dir)


def test_pc_sampling_with_sol_block(
    binary_handler_profile_rocprof_compute,
    binary_handler_analyze_rocprof_compute,
    capsys,
    monkeypatch,
    soc,
):
    """
    PC sampling with counter collection (--pc-sampling --block 2): profiling
    produces the expected artifacts and analyze renders both counter and PC
    sampling panels.
    """
    integration_common.require_pc_sampling_gpu(soc)
    monkeypatch.setenv("ROCPROF", "rocprofiler-sdk")

    options = [
        "--experimental",
        "--pc-sampling",
        "--block",
        "2",
        "--pc-sampling-method",
        "host_trap",
    ]

    workload_dir = common.get_output_dir()

    code, stdout, stderr = binary_handler_profile_rocprof_compute(
        config,
        workload_dir,
        options,
        check_success=False,
        capture_output=True,
        stream=True,
        roof=False,
        app_name="app_mat_mul_max",
    )

    integration_common.skip_if_pc_sampling_unsupported(stdout, stderr, workload_dir)

    assert code == 0
    file_dict = integration_common.check_csv_files(workload_dir, num_devices, 1)
    _assert_pc_sampling_files(workload_dir, file_dict)

    assert common.check_file_pattern(
        "pc_sampling: true", f"{workload_dir}/profiling_config.yaml"
    )
    assert common.check_file_pattern("- '2'", f"{workload_dir}/profiling_config.yaml")

    # Analyze with a single kernel so the detailed PC sampling table renders.
    code = binary_handler_analyze_rocprof_compute(
        [
            "analyze",
            "--path",
            workload_dir,
            "--kernel",
            "0",
        ],
    )
    assert code == 0

    captured = capsys.readouterr()
    assert "2.1 GPU Speed-of-Light" in captured.out
    assert "PC Sampling" in captured.out
    # A PC sampling column header only renders when the table has rows.
    assert "active_thread_percent" in captured.out

    common.clean_output_dir(config["cleanup"], workload_dir)
