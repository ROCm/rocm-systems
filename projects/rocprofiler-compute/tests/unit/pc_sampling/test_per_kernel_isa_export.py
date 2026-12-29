# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

"""Unit tests for per_kernel_isa_export.py."""

import csv
from pathlib import Path

from pc_sampling.pc_sampling_csv_export import IsaLineLocation
from pc_sampling.per_kernel_isa_export import (
    _resolve_isa_export_path,
    _write_per_kernel_isa_files,
    export_per_kernel_isa_files,
)


def make_isa_row(
    kernel_uuid=1,
    short_name="vecCopy",
    code_object_id=5,
    pid=42,
    instruction_uuid=100,
    offset=0x10,
    instruction="v_mov",
    instruction_type=None,
    hardware_instruction_type=None,
    total_count=3,
    issue_count=2,
    stall_count=1,
    stall_reason_counts=(),
    source="/s/a.cpp:1",
    workload_name="vector_copy",
    workload_sub_name="MI300X_A1",
):
    """Build one row as the per-kernel ISA select returns it."""
    return (
        workload_name,
        workload_sub_name,
        kernel_uuid,
        short_name,
        code_object_id,
        pid,
        instruction_uuid,
        offset,
        instruction,
        instruction_type,
        hardware_instruction_type,
        total_count,
        issue_count,
        stall_count,
        None,
        None,
        None,
        None,
        None,
        *stall_reason_counts,
        source,
        code_object_id,
        pid,
    )


def read_exported_rows(export_path):
    """Return one exported file as a list of string rows."""
    with export_path.open(newline="", encoding="utf-8") as export_file:
        return list(csv.reader(export_file))


def test_resolve_isa_export_path_names_kernel_code_object_and_process():
    """One kernel's ISA is filed by short name and uuid, then by object and process."""
    export_path = _resolve_isa_export_path(
        Path("/results/per_kernel_pc_sampling"),
        ("vector_copy", "MI300X_A1", 7, "vecCopy_2", 5, 42),
    )

    assert export_path == Path(
        "/results/per_kernel_pc_sampling/vector_copy/MI300X_A1"
        "/vecCopy_2_uuid_7/isa_code_object_id_5_pid_42.csv"
    )


def test_write_per_kernel_isa_files_places_stall_reasons_between_counts_and_source(
    tmp_path,
):
    """The reasons a workload observed become columns of their own."""
    _write_per_kernel_isa_files(
        tmp_path,
        iter([make_isa_row(stall_reason_counts=(None, 1))]),
        ["NONE", "WAITCNT"],
        {},
    )

    header = read_exported_rows(
        tmp_path
        / "vector_copy"
        / "MI300X_A1"
        / "vecCopy_uuid_1"
        / "isa_code_object_id_5_pid_42.csv"
    )[0]
    assert header == [
        "Instruction line number",
        "Code object offset",
        "Instruction line",
        "Instruction type",
        "Hardware instruction type",
        "Total count",
        "Issue count",
        "Stall count",
        "Wave occupancy percent",
        "Active thread percent",
        "Hole percent",
        "Active percent",
        "Hotspot percent",
        "Stall NONE",
        "Stall WAITCNT",
        "Source",
        "Code object id",
        "Pid",
    ]


def test_write_per_kernel_isa_files_opens_one_file_per_grouping_key(tmp_path):
    """A kernel spanning code objects and processes lands in separate files."""
    isa_rows = [
        make_isa_row(kernel_uuid=1, code_object_id=5, pid=42),
        make_isa_row(kernel_uuid=1, code_object_id=6, pid=42),
        make_isa_row(kernel_uuid=1, code_object_id=6, pid=43),
        make_isa_row(kernel_uuid=2, code_object_id=6, pid=43),
    ]

    file_count = _write_per_kernel_isa_files(tmp_path, iter(isa_rows), [], {})

    assert file_count == 4
    assert sorted(
        str(export_path.relative_to(tmp_path))
        for export_path in tmp_path.rglob("*.csv")
    ) == [
        "vector_copy/MI300X_A1/vecCopy_uuid_1/isa_code_object_id_5_pid_42.csv",
        "vector_copy/MI300X_A1/vecCopy_uuid_1/isa_code_object_id_6_pid_42.csv",
        "vector_copy/MI300X_A1/vecCopy_uuid_1/isa_code_object_id_6_pid_43.csv",
        "vector_copy/MI300X_A1/vecCopy_uuid_2/isa_code_object_id_6_pid_43.csv",
    ]


def test_write_per_kernel_isa_files_numbers_instruction_lines_per_file(tmp_path):
    """Line numbers count the file's own lines, not the kernel's.

    The location of each instruction is recorded with the same numbers.
    """
    isa_rows = [
        make_isa_row(code_object_id=5, instruction_uuid=100, offset=0x10),
        make_isa_row(code_object_id=5, instruction_uuid=101, offset=0x14),
        make_isa_row(code_object_id=6, instruction_uuid=102, offset=0x20),
    ]
    isa_line_locations = {}

    _write_per_kernel_isa_files(tmp_path, iter(isa_rows), [], isa_line_locations)

    workload_directory = tmp_path / "vector_copy" / "MI300X_A1" / "vecCopy_uuid_1"
    first_rows = read_exported_rows(
        workload_directory / "isa_code_object_id_5_pid_42.csv"
    )
    second_rows = read_exported_rows(
        workload_directory / "isa_code_object_id_6_pid_42.csv"
    )

    assert [row[0] for row in first_rows[1:]] == ["1", "2"]
    assert [row[0] for row in second_rows[1:]] == ["1"]
    assert isa_line_locations == {
        100: IsaLineLocation(Path("vecCopy_uuid_1/isa_code_object_id_5_pid_42.csv"), 1),
        101: IsaLineLocation(Path("vecCopy_uuid_1/isa_code_object_id_5_pid_42.csv"), 2),
        102: IsaLineLocation(Path("vecCopy_uuid_1/isa_code_object_id_6_pid_42.csv"), 1),
    }


def test_write_per_kernel_isa_files_leaves_unsampled_counts_empty(tmp_path):
    """A disassembled line no sample landed on carries no counts."""
    isa_rows = [
        make_isa_row(
            offset=0x10,
            total_count=None,
            issue_count=None,
            stall_count=None,
            stall_reason_counts=(None,),
            source=None,
        ),
        make_isa_row(offset=0x14, stall_reason_counts=(4,)),
    ]

    _write_per_kernel_isa_files(tmp_path, iter(isa_rows), ["WAITCNT"], {})

    exported_rows = read_exported_rows(
        tmp_path
        / "vector_copy"
        / "MI300X_A1"
        / "vecCopy_uuid_1"
        / "isa_code_object_id_5_pid_42.csv"
    )
    assert exported_rows[1] == [
        "1",
        "16",
        "v_mov",
        "",
        "",
        "",
        "",
        "",
        "",
        "",
        "",
        "",
        "",
        "",
        "",
        "5",
        "42",
    ]
    assert exported_rows[2][5:8] == ["3", "2", "1"]
    assert exported_rows[2][13] == "4"


def test_write_per_kernel_isa_files_writes_nothing_without_rows(tmp_path):
    """A workload with no instruction lines leaves no folder behind."""
    file_count = _write_per_kernel_isa_files(tmp_path / "per_kernel", iter([]), [], {})

    assert file_count == 0
    assert not (tmp_path / "per_kernel").exists()


def test_export_per_kernel_isa_files_returns_the_folder_it_wrote(tmp_path):
    """The export folder is returned so the source lands beside the ISA."""
    per_kernel_directory = export_per_kernel_isa_files(tmp_path, []).directory

    assert per_kernel_directory == tmp_path / "per_kernel_pc_sampling"
    assert not per_kernel_directory.exists()
