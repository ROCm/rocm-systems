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
# Native markers CSV column names mapped to their marker frame names.
_NATIVE_MARKER_COLUMNS = {
    "tid": "Thread_Id",
    "correlation_id": "Correlation_ID",
    "start_timestamp": "Start_Timestamp",
    "end_timestamp": "End_Timestamp",
    "message": "Function",
}


def load_ml_api_trace_pairs(workload_dir: Path) -> List[MlApiTracePair]:
    """Load the markers and dispatches of every profiling pass.

    Native tool output is used when it holds markers. The rocpd conversion is
    read otherwise. The two are never mixed.
    """
    native_artifacts = utils_analysis.find_native_artifacts(workload_dir)
    if any(artifact.markers is not None for artifact in native_artifacts):
        return _load_native_pairs(workload_dir, native_artifacts)
    return [
        MlApiTracePair(
            marker_df=_load_marker_trace_dataframe(marker_path),
            counter_df=load_counter_trace_dataframe(counter_path),
        )
        for marker_path, counter_path in _find_ml_api_trace_csv_pairs(workload_dir)
    ]


def load_counter_trace_dataframe(counter_path: Path) -> pd.DataFrame:
    """Read the columns needed to match one pass of counter dispatches."""
    return _unique_dispatches(
        _normalize_counter_trace_dataframe(pd.read_csv(counter_path), str(counter_path))
    )


def _load_native_pairs(
    workload_dir: Path, native_artifacts: List[utils_analysis.NativeArtifacts]
) -> List[MlApiTracePair]:
    """Pair the native markers of each pass with that pass's native dispatches,
    in lexical pass order."""
    pairs: List[MlApiTracePair] = []
    for fbase in sorted({artifact.fbase for artifact in native_artifacts}):
        pass_artifacts = [
            artifact for artifact in native_artifacts if artifact.fbase == fbase
        ]
        marker_frames = [
            _read_native_marker_csv(artifact.pid, artifact.markers)
            for artifact in pass_artifacts
            if artifact.markers is not None
        ]
        if not marker_frames:
            continue
        counter_rows = file_io.read_native_counter_rows(workload_dir, pass_artifacts)
        pairs.append(
            MlApiTracePair(
                marker_df=pd.concat(marker_frames, ignore_index=True),
                counter_df=_unique_dispatches(
                    _normalize_counter_trace_dataframe(
                        counter_rows, f"Native counter CSVs of {fbase}"
                    )
                ),
            )
        )
    return pairs


def _read_native_marker_csv(pid: int, marker_path: Path) -> pd.DataFrame:
    """Read one process's native markers. The pid fills GUID, as it does for the
    native counters."""
    marker_df = (
        pd
        .read_csv(marker_path, dtype={"message": str})
        .rename(columns=_NATIVE_MARKER_COLUMNS)
        .assign(GUID=pid)
        # The tool writes ranges as they close; analyze expects them by start.
        .sort_values("Start_Timestamp", kind="stable")
    )
    return _required_trace_columns(
        marker_df, _REQUIRED_MARKER_COLUMNS, f"Marker CSV {marker_path}"
    )


def _unique_dispatches(counter_df: pd.DataFrame) -> pd.DataFrame:
    """Keep the first row of each dispatch. Counter rows repeat the dispatch
    once per counter, and matching needs the dispatch only once."""
    return counter_df.drop_duplicates(["Dispatch_ID", "GUID"], ignore_index=True)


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
    """Select required counter columns after normalizing supported ID aliases."""
    counter_df = _rename_column_alias(counter_df, "Correlation_ID", "Correlation_Id")
    counter_df = _rename_column_alias(counter_df, "Dispatch_ID", "Dispatch_Id")
    return _required_trace_columns(
        counter_df, _REQUIRED_COUNTER_COLUMNS, f"Counter CSV {source_name}"
    )


def _required_trace_columns(
    frame: pd.DataFrame, required_columns: Tuple[str, ...], source_label: str
) -> pd.DataFrame:
    """Select the required columns or report missing and null input fields."""
    missing_columns = [
        column for column in required_columns if column not in frame.columns
    ]
    if missing_columns:
        raise MlApiTraceInputError(
            f"{source_label} is missing required columns {missing_columns}"
        )
    kept_columns = list(required_columns)
    null_columns = [column for column in kept_columns if frame[column].isna().any()]
    if null_columns:
        raise MlApiTraceInputError(f"{source_label} has null values in {null_columns}")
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
