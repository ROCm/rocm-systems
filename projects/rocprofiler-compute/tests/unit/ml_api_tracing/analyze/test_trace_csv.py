# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

"""Unit tests for reading ML API trace CSV files."""

import common
import pandas as pd
import pytest

from ml_api_tracing.analyze.errors import MlApiTraceInputError
from ml_api_tracing.analyze.trace_csv import (
    load_counter_trace_dataframe,
    load_ml_api_trace_pairs,
)

MARKER_COLUMNS = [
    "Function",
    "Thread_Id",
    "Correlation_ID",
    "GUID",
    "Start_Timestamp",
    "End_Timestamp",
]
COUNTER_COLUMNS = [
    "Correlation_ID",
    "GUID",
    "Dispatch_ID",
    "Kernel_Name",
    "Grid_Size",
    "Workgroup_Size",
    "LDS_Per_Workgroup",
    "Start_Timestamp",
    "End_Timestamp",
]


NATIVE_PID = 100


def write_native_process(workload_dir, fbase, dispatches, markers=None):
    """Write one process's native CSVs.

    dispatches are (dispatch_id, correlation_id, start, end), each with two
    counters. markers are (tid, correlation_id, start, end, message).
    """
    common.write_gzip_csv(
        workload_dir / f"counters_{fbase}_{NATIVE_PID}.csv.gz",
        "dispatch_id,counter_id,counter_name,counter_value\n"
        + "".join(
            f"{dispatch[0]},1,SQ_WAVES,4\n{dispatch[0]},2,SQ_BUSY_CYCLES,9\n"
            for dispatch in dispatches
        ),
    )
    common.write_gzip_csv(
        workload_dir / f"dispatch_{fbase}_{NATIVE_PID}.csv.gz",
        "dispatch_id,gpu_id,kernel_id,grid_size,workgroup_size,lds_per_workgroup,"
        "scratch_per_workitem,start_timestamp,end_timestamp,correlation_id\n"
        + "".join(
            f"{dispatch_id},0,7,256,64,0,0,{start},{end},{correlation_id}\n"
            for dispatch_id, correlation_id, start, end in dispatches
        ),
    )
    common.write_gzip_csv(
        workload_dir / f"kernel_symbols_{fbase}_{NATIVE_PID}.csv.gz",
        "kernel_id,kernel_name,kernel_short_name,arch_vgpr,accum_vgpr,sgpr\n"
        "7,kernel_a,kernel_a,8,0,16\n",
    )
    common.write_gzip_csv(
        workload_dir / f"agents_{fbase}_{NATIVE_PID}.csv.gz",
        'node_id,name,product_name\n0,"gfx942","AMD Instinct MI300X"\n',
    )
    if markers is None:
        return
    common.write_gzip_csv(
        workload_dir / f"markers_{fbase}_{NATIVE_PID}.csv.gz",
        "tid,correlation_id,start_timestamp,end_timestamp,message\n"
        + "".join(
            f'{tid},{correlation_id},{start},{end},"{message}"\n'
            for tid, correlation_id, start, end, message in markers
        ),
    )


def pass_csv_path(workload_dir, pass_id, kind):
    suffix = "marker_api_trace" if kind == "marker" else "counter_collection"
    return workload_dir / f"ml_api_trace_pmc_perf_{pass_id}_{suffix}.csv.gz"


def read_pass_csv(workload_dir, kind):
    if kind == "marker":
        return load_ml_api_trace_pairs(workload_dir)[0].marker_df
    return load_counter_trace_dataframe(pass_csv_path(workload_dir, 0, kind))


def test_load_pairs_uses_lexical_paths_and_sibling_counter_files(
    tmp_path, write_ml_api_pass, linear_marker_row, counter_row
):
    for subdirectory, pass_id, correlation in [("b", 1, 1), ("a", 2, 2), ("a", 10, 10)]:
        write_ml_api_pass(
            tmp_path / subdirectory,
            pass_id,
            [linear_marker_row(correlation, 0, 100)],
            [counter_row(correlation, "kernel", 10, 20)],
        )

    pairs = load_ml_api_trace_pairs(tmp_path)

    assert [pair.marker_df["Correlation_ID"].iloc[0] for pair in pairs] == [10, 2, 1]
    assert [pair.counter_df["Correlation_ID"].iloc[0] for pair in pairs] == [10, 2, 1]


def test_load_pairs_prefers_native_markers_and_dispatches(
    tmp_path, write_ml_api_pass, linear_marker_row, counter_row
):
    write_ml_api_pass(
        tmp_path, 0, [linear_marker_row(1, 0, 100)], [counter_row(1, "kernel", 10, 20)]
    )
    write_native_process(
        tmp_path,
        "pmc_perf_0",
        dispatches=[(1, 7, 20, 30)],
        markers=[(4, 8, 15, 50, "inner"), (4, 7, 10, 100, "outer")],
    )

    pairs = load_ml_api_trace_pairs(tmp_path)

    assert len(pairs) == 1
    pd.testing.assert_frame_equal(
        pairs[0].marker_df,
        pd.DataFrame(
            [
                ["outer", 4, 7, NATIVE_PID, 10, 100],
                ["inner", 4, 8, NATIVE_PID, 15, 50],
            ],
            columns=MARKER_COLUMNS,
        ),
    )
    pd.testing.assert_frame_equal(
        pairs[0].counter_df,
        pd.DataFrame(
            [[7, NATIVE_PID, 1, "kernel_a", 256, 64, 0, 20, 30]],
            columns=COUNTER_COLUMNS,
        ),
    )


def test_load_pairs_skips_a_native_pass_without_markers(tmp_path):
    write_native_process(tmp_path, "pmc_perf_0", dispatches=[(1, 5, 20, 30)])
    write_native_process(
        tmp_path,
        "pmc_perf_1",
        dispatches=[(1, 7, 20, 30)],
        markers=[(4, 7, 10, 100, "outer")],
    )

    pairs = load_ml_api_trace_pairs(tmp_path)

    assert [pair.counter_df["Correlation_ID"].tolist() for pair in pairs] == [[7]]


def test_load_pairs_reads_the_rocpd_conversion_without_native_markers(
    tmp_path, write_ml_api_pass, linear_marker_row, counter_row, guid
):
    write_native_process(tmp_path, "pmc_perf_0", dispatches=[(1, 7, 20, 30)])
    write_ml_api_pass(
        tmp_path, 0, [linear_marker_row(1, 0, 100)], [counter_row(1, "kernel", 10, 20)]
    )

    pairs = load_ml_api_trace_pairs(tmp_path)

    assert [pair.marker_df["GUID"].tolist() for pair in pairs] == [[guid]]


def test_load_counter_csv_keeps_one_row_per_dispatch(
    tmp_path, write_ml_api_pass, linear_marker_row, counter_row
):
    write_ml_api_pass(
        tmp_path,
        0,
        [linear_marker_row(1, 0, 100)],
        [
            counter_row(1, "kernel", 10, 20, counter_name="SQ_WAVES"),
            counter_row(1, "kernel", 10, 20, counter_name="SQ_BUSY_CYCLES"),
        ],
    )

    counter_df = load_counter_trace_dataframe(pass_csv_path(tmp_path, 0, "counter"))

    assert len(counter_df) == 1


def test_load_pairs_skips_missing_or_plain_counter_and_plain_marker(tmp_path):
    for marker_name, counter_name in [
        ("ml_api_trace_a_marker_api_trace.csv.gz", None),
        (
            "ml_api_trace_b_marker_api_trace.csv.gz",
            "ml_api_trace_b_counter_collection.csv",
        ),
        (
            "ml_api_trace_c_marker_api_trace.csv",
            "ml_api_trace_c_counter_collection.csv.gz",
        ),
    ]:
        (tmp_path / marker_name).touch()
        if counter_name is not None:
            (tmp_path / counter_name).touch()

    assert load_ml_api_trace_pairs(tmp_path) == []


@pytest.mark.parametrize("kind", ["marker", "counter"])
@pytest.mark.parametrize("alias_only", [False, True])
def test_load_csv_normalizes_aliases_and_preserves_projection_dtypes(
    tmp_path, write_ml_api_pass, linear_marker_row, counter_row, kind, alias_only
):
    marker = linear_marker_row(7, 10, 100, thread_id=42)
    counter = counter_row(7, "kernel", 20, 30, dispatch_id=9)
    target = marker if kind == "marker" else counter
    aliases = [("Correlation_ID", "Correlation_Id")]
    if kind == "counter":
        aliases.append(("Dispatch_ID", "Dispatch_Id"))
    for canonical, alias in aliases:
        target[alias] = target.pop(canonical) if alias_only else 999
    target["Ignored"] = None
    write_ml_api_pass(tmp_path, 0, [marker], [counter])
    expected = pd.DataFrame([
        linear_marker_row(7, 10, 100, thread_id=42)
        if kind == "marker"
        else counter_row(7, "kernel", 20, 30, dispatch_id=9)
    ])[MARKER_COLUMNS if kind == "marker" else COUNTER_COLUMNS]

    loaded = read_pass_csv(tmp_path, kind)

    pd.testing.assert_frame_equal(loaded, expected)


@pytest.mark.parametrize(
    ("kind", "failure", "detail"),
    [
        ("marker", "missing", "is missing required columns ['GUID']"),
        ("counter", "null", "has null values in ['Kernel_Name']"),
    ],
)
def test_load_csv_reports_required_column_errors(
    tmp_path, write_ml_api_pass, linear_marker_row, counter_row, kind, failure, detail
):
    marker = linear_marker_row(1, 0, 100)
    counter = counter_row(1, "kernel", 10, 20)
    if failure == "missing":
        del marker["GUID"]
    else:
        counter["Kernel_Name"] = None
    write_ml_api_pass(tmp_path, 0, [marker], [counter])

    with pytest.raises(MlApiTraceInputError) as excinfo:
        read_pass_csv(tmp_path, kind)

    assert str(excinfo.value) == (
        f"{kind.capitalize()} CSV {pass_csv_path(tmp_path, 0, kind)} {detail}"
    )


def test_load_pairs_keeps_header_only_discovered_pair(tmp_path):
    marker_path = pass_csv_path(tmp_path, 0, "marker")
    counter_path = pass_csv_path(tmp_path, 0, "counter")
    pd.DataFrame(columns=MARKER_COLUMNS).to_csv(
        marker_path, index=False, compression="gzip"
    )
    pd.DataFrame(columns=COUNTER_COLUMNS).to_csv(
        counter_path, index=False, compression="gzip"
    )

    pairs = load_ml_api_trace_pairs(tmp_path)
    counter_df = load_counter_trace_dataframe(counter_path)

    assert len(pairs) == 1
    pd.testing.assert_frame_equal(
        pairs[0].marker_df, pd.DataFrame(columns=MARKER_COLUMNS)
    )
    pd.testing.assert_frame_equal(counter_df, pd.DataFrame(columns=COUNTER_COLUMNS))
