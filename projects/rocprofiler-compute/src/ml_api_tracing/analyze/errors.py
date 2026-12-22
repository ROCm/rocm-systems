# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

"""ML API trace analysis errors."""

from typing import List

_UNMATCHED_KERNEL_NAME_PREVIEW = 10
_SAME_WORK_IN_EVERY_RUN = (
    "Every profiling run must launch the same operators and kernels"
)
_WITH_ITERATION_MULTIPLEXING = (
    "with --iteration-multiplexing, which collects all counters in one run."
)
_ML_API_TRACE_DOCS = (
    "See: https://rocm.docs.amd.com/projects/rocprofiler-compute/en/latest/"
    "how-to/profile/mode.html#ml-api-trace"
)


def _format_pass_mismatch_message(first_pass_launched_extra: bool) -> str:
    """Say that the profiling runs differ and how to profile again."""
    if first_pass_launched_extra:
        lines = [
            f"{_SAME_WORK_IN_EVERY_RUN}, but the first run launched extra ones.",
            "A cold compilation cache can cause this, for example on the first "
            "torch.compile or JAX call.",
            "Run the workload once, then profile it again.",
            f"Or profile again {_WITH_ITERATION_MULTIPLEXING}",
        ]
    else:
        lines = [
            f"{_SAME_WORK_IN_EVERY_RUN}, but these runs differ.",
            f"Profile again {_WITH_ITERATION_MULTIPLEXING}",
        ]
    lines.append(_ML_API_TRACE_DOCS)
    return "\n\t".join(lines)


def _format_unmatched_kernel_message(count: int, kernel_names: List[str]) -> str:
    """Summarize unmatched dispatches with a bounded list of kernel names."""
    preview = ", ".join(kernel_names[:_UNMATCHED_KERNEL_NAME_PREVIEW])
    if len(kernel_names) > _UNMATCHED_KERNEL_NAME_PREVIEW:
        return (
            f"{count} unmatched dispatches; first "
            f"{_UNMATCHED_KERNEL_NAME_PREVIEW} Kernel_Names: {preview}"
        )
    if preview:
        return f"{count} unmatched dispatches; Kernel_Names: {preview}"
    return f"{count} unmatched dispatches"


class MlApiTraceError(Exception):
    """Base class for ML API trace analyze failures."""


class FatalMlApiTraceError(MlApiTraceError):
    """A trace integrity error that stops analyze. Other trace errors only warn."""


class MlApiTraceInputError(FatalMlApiTraceError):
    """Invalid trace columns, null values, or unsupported marker wire."""


class UnaccountedKernelError(MlApiTraceError):
    """Dispatch unmatched on Correlation_ID and GUID."""

    def __init__(self, unmatched_count: int, kernel_names: List[str]) -> None:
        self.unmatched_count = unmatched_count
        self.kernel_names = kernel_names
        super().__init__(
            _format_unmatched_kernel_message(unmatched_count, kernel_names)
        )


class PassMarkerMismatchError(FatalMlApiTraceError):
    """Operator calls or kernel-name sets disagree across profiling passes."""

    def __init__(self, first_pass_launched_extra: bool) -> None:
        self.first_pass_launched_extra = first_pass_launched_extra
        super().__init__(_format_pass_mismatch_message(first_pass_launched_extra))


class LauncherThreadNotFoundError(MlApiTraceError):
    """No call-tree thread matches the unlocated tree's launcher_thread_id."""

    def __init__(
        self,
        operator_name: str,
        thread_id: str,
        start_timestamp: float,
        launcher_thread_id: str,
    ) -> None:
        self.operator_name = operator_name
        self.thread_id = thread_id
        self.start_timestamp = start_timestamp
        self.launcher_thread_id = launcher_thread_id
        super().__init__(
            "Launcher thread not found for "
            f"Operator_Name={operator_name} Thread_Id={thread_id} "
            f"Start_Timestamp={start_timestamp} "
            f"launcher_thread_id={launcher_thread_id}"
        )


class UncorrelatedLauncherIntervalError(MlApiTraceError):
    """The launcher thread exists but no marker interval contains this tree."""

    def __init__(
        self,
        operator_name: str,
        thread_id: str,
        start_timestamp: float,
        end_timestamp: float,
        launcher_thread_id: str,
    ) -> None:
        self.operator_name = operator_name
        self.thread_id = thread_id
        self.start_timestamp = start_timestamp
        self.end_timestamp = end_timestamp
        self.launcher_thread_id = launcher_thread_id
        super().__init__(
            "Uncorrelated launcher interval for "
            f"Operator_Name={operator_name} Thread_Id={thread_id} "
            f"Start_Timestamp={start_timestamp} "
            f"End_Timestamp={end_timestamp} "
            f"launcher_thread_id={launcher_thread_id}"
        )


class OverlappingMarkerRangeError(FatalMlApiTraceError):
    """Two markers on the same Thread_Id overlap and neither contains the other."""

    def __init__(
        self,
        thread_id: str,
        first_name: str,
        first_start: float,
        first_end: float,
        second_name: str,
        second_start: float,
        second_end: float,
    ) -> None:
        self.thread_id = thread_id
        self.first_name = first_name
        self.first_start = first_start
        self.first_end = first_end
        self.second_name = second_name
        self.second_start = second_start
        self.second_end = second_end
        super().__init__(
            "Overlapping marker ranges on "
            f"Thread_Id={thread_id}: "
            f"{first_name} [{first_start}, {first_end}] and "
            f"{second_name} [{second_start}, {second_end}]"
        )


class MissingSourceLocationError(MlApiTraceError):
    """Unlocated root in KNOWN_ML_API_BACKENDS with no launcher thread."""

    def __init__(
        self,
        operator_name: str,
        thread_id: str,
        start_timestamp: float,
    ) -> None:
        self.operator_name = operator_name
        self.thread_id = thread_id
        self.start_timestamp = start_timestamp
        super().__init__(
            "Missing source location for "
            f"Operator_Name={operator_name} Thread_Id={thread_id} "
            f"Start_Timestamp={start_timestamp}"
        )


class KernelSequenceLengthMismatchError(FatalMlApiTraceError):
    """Kernel name and timestamp lists on one marker row have unequal lengths."""

    def __init__(
        self,
        operator_name: str,
        name_count: int,
        start_count: int,
        end_count: int,
    ) -> None:
        self.operator_name = operator_name
        self.name_count = name_count
        self.start_count = start_count
        self.end_count = end_count
        super().__init__(
            "Kernel name and timestamp lists have unequal lengths for "
            f"Operator_Name={operator_name} names={name_count} "
            f"starts={start_count} ends={end_count}"
        )


class MarkerNotNestedError(FatalMlApiTraceError):
    """A consolidated marker row is missing from the nested call forest."""

    def __init__(
        self,
        operator_name: str,
        thread_id: str,
        start_timestamp: float,
    ) -> None:
        self.operator_name = operator_name
        self.thread_id = thread_id
        self.start_timestamp = start_timestamp
        super().__init__(
            "Marker was not nested for "
            f"Operator_Name={operator_name} Thread_Id={thread_id} "
            f"Start_Timestamp={start_timestamp}"
        )


def analysis_message(error: MlApiTraceError) -> str:
    """Return the user-facing analysis text for an ML API trace error."""
    return str(error)
