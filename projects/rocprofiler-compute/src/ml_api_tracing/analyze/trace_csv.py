# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

"""CSV input boundary for ML API tracing analysis."""

from pathlib import Path
from typing import List, Tuple

import pandas as pd

from ml_api_tracing.analyze.definitions import MlApiTracePair
from ml_api_tracing.analyze.errors import MlApiTraceInputError
from utils import csv_compression, file_io, utils_analysis

_REQUIRED_MARKER_COLUMNS = (
    "Function",
    "Thread_Id",
    "Correlation_ID",
    "GUID",
    "Start_Timestamp",
    "End_Timestamp",
)
_REQUIRED_COUNTER_COLUMNS = (
    "Correlation_ID",
    "GUID",
    "Dispatch_ID",
    "Kernel_Name",
    "Grid_Size",
    "Workgroup_Size",
    "LDS_Per_Workgroup",
    "Start_Timestamp",
    "End_Timestamp",
)
# Column names of the native tool's markers CSV mapped to their marker frame names.
_NATIVE_TOOL_MARKER_COLUMNS = {
    "tid": "Thread_Id",
    "correlation_id": "Correlation_ID",
    "start_timestamp": "Start_Timestamp",
    "end_timestamp": "End_Timestamp",
    "message": "Function",
}


def load_ml_api_trace_pairs(workload_dir: Path) -> List[MlApiTracePair]:
    """Load the markers and dispatches of every profiling pass.

    Native tool output is used when it holds markers. The rocpd conversion is
    read otherwise. The two are never mixed. The PC sampling pass has no
    counters to join, so it is left out.
    """
    native_tool_artifacts = [
        artifact
        for artifact in utils_analysis.find_native_artifacts(workload_dir)
        if artifact.counters is not None
    ]
    if not any(artifact.markers is not None for artifact in native_tool_artifacts):
        return [
            MlApiTracePair(
                marker_df=_load_marker_trace_dataframe(marker_path),
                counter_df=load_counter_trace_dataframe(counter_path),
            )
            for marker_path, counter_path in _find_ml_api_trace_csv_pairs(workload_dir)
        ]

    pairs: List[MlApiTracePair] = []
    for fbase in sorted({artifact.fbase for artifact in native_tool_artifacts}):
        pass_artifacts = [
            artifact for artifact in native_tool_artifacts if artifact.fbase == fbase
        ]
        marker_frames = [
            _read_native_tool_marker_csv(artifact.pid, artifact.markers)
            for artifact in pass_artifacts
            if artifact.markers is not None
        ]
        # A pass without ranges keeps an empty marker table, so analyze still
        # checks its kernels and compares it with the other passes.
        marker_df = (
            pd.concat(marker_frames, ignore_index=True)
            if marker_frames
            else pd.DataFrame(columns=list(_REQUIRED_MARKER_COLUMNS))
        )
        counter_rows = file_io.read_native_counter_rows(workload_dir, pass_artifacts)
        pairs.append(
            MlApiTracePair(
                marker_df=marker_df,
                counter_df=_normalize_counter_trace_dataframe(
                    counter_rows, f"from the native tool for pass {fbase}"
                ),
            )
        )
    return pairs


def load_counter_trace_dataframe(counter_path: Path) -> pd.DataFrame:
    """Read the columns needed to match one pass of counter dispatches."""
    return _normalize_counter_trace_dataframe(
        pd.read_csv(counter_path), str(counter_path)
    )


def _read_native_tool_marker_csv(pid: int, marker_path: Path) -> pd.DataFrame:
    """Read the markers that the native tool wrote for one process. The pid
    fills GUID, as it does for the counters from the native tool."""
    marker_df = (
        pd
        # An empty range name stays an empty string rather than a missing value.
        .read_csv(marker_path, dtype={"message": str}, keep_default_na=False)
        .rename(columns=_NATIVE_TOOL_MARKER_COLUMNS)
        .assign(GUID=pid)
        # The tool writes ranges as they close; analyze expects them by start.
        .sort_values("Start_Timestamp", kind="stable")
    )
    return _required_trace_columns(
        marker_df, _REQUIRED_MARKER_COLUMNS, f"Marker CSV {marker_path}"
    )


def _find_ml_api_trace_csv_pairs(workload_dir: Path) -> List[Tuple[Path, Path]]:
    """Return sibling gzip marker/counter paths in lexical marker order."""
    marker_glob = f"**/ml_api_trace*_marker_api_trace.csv{csv_compression.GZIP_SUFFIX}"
    pairs: List[Tuple[Path, Path]] = []
    for marker_path in sorted(workload_dir.glob(marker_glob)):
        marker_csv_name = marker_path.name
        if marker_csv_name.endswith(csv_compression.GZIP_SUFFIX):
            marker_csv_name = marker_csv_name[: -len(csv_compression.GZIP_SUFFIX)]
        counter_csv_name = marker_csv_name.replace(
            "_marker_api_trace.csv", "_counter_collection.csv"
        )
        counter_path = csv_compression.compressed_name(
            marker_path.parent / counter_csv_name
        )
        if counter_path.is_file():
            pairs.append((marker_path, counter_path))
    return pairs


def _load_marker_trace_dataframe(marker_path: Path) -> pd.DataFrame:
    """Read the columns needed to process one pass of marker intervals."""
    return _normalize_marker_trace_dataframe(pd.read_csv(marker_path), str(marker_path))


def _normalize_marker_trace_dataframe(
    marker_df: pd.DataFrame, source_name: str
) -> pd.DataFrame:
    """Copy the required marker columns with a canonical correlation ID name."""
    marker_df = _rename_column_alias(marker_df, "Correlation_ID", "Correlation_Id")
    return _required_trace_columns(
        marker_df, _REQUIRED_MARKER_COLUMNS, f"Marker CSV {source_name}"
    ).copy()


def _normalize_counter_trace_dataframe(
    counter_df: pd.DataFrame, source_name: str
) -> pd.DataFrame:
    """Select required counter columns after normalizing supported ID aliases.

    Counter rows repeat each dispatch once per counter, and matching needs each
    dispatch once, so only its first row is kept.
    """
    counter_df = _rename_column_alias(counter_df, "Correlation_ID", "Correlation_Id")
    counter_df = _rename_column_alias(counter_df, "Dispatch_ID", "Dispatch_Id")
    return _required_trace_columns(
        counter_df, _REQUIRED_COUNTER_COLUMNS, f"Counter CSV {source_name}"
    ).drop_duplicates(["Dispatch_ID", "GUID"], ignore_index=True)


def _required_trace_columns(
    frame: pd.DataFrame, required_columns: Tuple[str, ...], source_label: str
) -> pd.DataFrame:
    """Select the required columns or report missing and null input fields."""
    missing_columns = [
        column for column in required_columns if column not in frame.columns
    ]
    if missing_columns:
        raise MlApiTraceInputError(
            "missing_columns",
            source_label=source_label,
            columns=missing_columns,
        )
    kept_columns = list(required_columns)
    null_columns = [column for column in kept_columns if frame[column].isna().any()]
    if null_columns:
        raise MlApiTraceInputError(
            "null_values",
            source_label=source_label,
            columns=null_columns,
        )
    return frame[kept_columns]


def _rename_column_alias(
    frame: pd.DataFrame, canonical_name: str, alias_name: str
) -> pd.DataFrame:
    """Rename alias_name to canonical_name, or drop the alias when both exist."""
    if alias_name in frame.columns and canonical_name not in frame.columns:
        return frame.rename(columns={alias_name: canonical_name})
    if alias_name in frame.columns:
        return frame.drop(columns=[alias_name])
    return frame
