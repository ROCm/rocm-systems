# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

"""ML API trace analysis errors."""

from typing import FrozenSet, List, Optional

from utils.utils_common import NS_TO_MS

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


def _only_first_pass_has_extra(per_run_values: List[object]) -> bool:
    """Tell whether the first run has more than the later runs, which all agree.

    More is a larger operator count or a proper superset of kernel names. Telling
    the odd run apart needs at least two later runs.
    """
    first_run_value, *later_run_values = per_run_values
    return (
        len(later_run_values) >= 2
        and len(set(later_run_values)) == 1
        and later_run_values[0] < first_run_value
    )


def _kernel_names_lines(kernel_names: List[str]) -> List[str]:
    """Return a Kernel_Names header and one name per line, nested under the parent."""
    if not kernel_names:
        return []
    return ["\tKernel_Names:", *(f"\t\t{name}" for name in kernel_names)]


def _pass_run_kernel_name_lines(heading: str, names: FrozenSet[str]) -> List[str]:
    """List kernels for one profiling run under a single heading."""
    if not names:
        return [f"{heading}: none."]
    return [f"{heading}:", *(f"\t{name}" for name in sorted(names))]


def _format_pass_mismatch_message(
    first_pass_launched_extra: bool,
    pass_counts: Optional[List[int]] = None,
    missing_passes: Optional[List[int]] = None,
    kernel_name_sets: Optional[List[FrozenSet[str]]] = None,
) -> str:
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
    if pass_counts is not None:
        for index, count in enumerate(pass_counts, start=1):
            lines.append(f"Profiling run {index} launched {count} operators.")
    if missing_passes is not None:
        run_numbers = [pass_id + 1 for pass_id in missing_passes]
        if len(run_numbers) == 1:
            lines.append(f"An operator is missing from profiling run {run_numbers[0]}.")
        else:
            listed = ", ".join(str(number) for number in run_numbers)
            lines.append(f"An operator is missing from profiling runs {listed}.")
    if kernel_name_sets is not None:
        later_sets = kernel_name_sets[1:]
        if later_sets and len(set(later_sets)) == 1:
            lines.extend(
                _pass_run_kernel_name_lines(
                    "Kernels launched in the first run", kernel_name_sets[0]
                )
            )
            lines.extend(
                _pass_run_kernel_name_lines(
                    "Kernels launched in later runs", later_sets[0]
                )
            )
        else:
            for index, names in enumerate(kernel_name_sets, start=1):
                lines.extend(
                    _pass_run_kernel_name_lines(
                        f"Kernels launched in run {index}", names
                    )
                )
    lines.append(_ML_API_TRACE_DOCS)
    return "\n\t".join(lines)


def _format_unmatched_kernel_message(
    count: int,
    kernel_names: List[str],
    total_duration_ns: float,
    percent_of_gpu: float,
    category: str,
) -> str:
    """Summarize unmatched dispatches with duration, percent, and kernel names."""
    duration_ms = total_duration_ns * NS_TO_MS
    if category == "jax_worker":
        lines = [
            (
                f"{count} dispatches launched from JAX worker threads were not "
                "attributed to an operator; total duration "
                f"{duration_ms:.2f} ms; {percent_of_gpu:.1f}% of GPU kernel time."
            ),
            (
                "This is a known JAX attribution gap; no immediate user action "
                "is required."
            ),
            *_kernel_names_lines(kernel_names),
        ]
        return "\n\t".join(lines)
    lines = [
        (
            f"{count} unmatched dispatches; total duration {duration_ms:.2f} ms; "
            f"{percent_of_gpu:.1f}% of GPU kernel time."
        ),
        *_kernel_names_lines(kernel_names),
    ]
    return "\n\t".join(lines)


def _exception_detail(**fields: object) -> str:
    """Join stored fields as name=value extra detail."""
    parts: List[str] = []
    for name, value in fields.items():
        if value is None or value == "" or value == []:
            continue
        parts.append(f"{name}={value!r}")
    return ", ".join(parts)


class MlApiTraceError(Exception):
    """Base class for ML API trace analyze failures."""


class FatalMlApiTraceError(MlApiTraceError):
    """A trace integrity error that stops analyze. Other trace errors only warn."""


class MlApiTraceInputError(FatalMlApiTraceError):
    """Invalid trace columns, null values, or unsupported marker wire."""

    def __init__(
        self,
        reason: str,
        source_label: str = "",
        columns: Optional[List[str]] = None,
        stacked_cell: str = "",
    ) -> None:
        self.reason = reason
        self.source_label = source_label
        self.columns = columns
        self.stacked_cell = stacked_cell
        super().__init__(
            _exception_detail(
                reason=reason,
                source_label=source_label,
                columns=columns,
                stacked_cell=stacked_cell,
            )
        )


class UnaccountedKernelError(MlApiTraceError):
    """Dispatch unmatched on Correlation_ID and GUID."""

    def __init__(
        self,
        unmatched_count: int,
        kernel_names: List[str],
        total_duration_ns: float = 0.0,
        percent_of_gpu: float = 0.0,
        category: str = "unmatched",
    ) -> None:
        self.unmatched_count = unmatched_count
        self.kernel_names = kernel_names
        self.total_duration_ns = total_duration_ns
        self.percent_of_gpu = percent_of_gpu
        self.category = category
        super().__init__(
            _exception_detail(
                unmatched_count=unmatched_count,
                kernel_names=kernel_names,
                total_duration_ns=total_duration_ns,
                percent_of_gpu=percent_of_gpu,
                category=category,
            )
        )


class PassMarkerMismatchError(FatalMlApiTraceError):
    """Operator calls or kernel-name sets disagree across profiling passes."""

    def __init__(
        self,
        pass_counts: Optional[List[int]] = None,
        missing_passes: Optional[List[int]] = None,
        kernel_name_sets: Optional[List[FrozenSet[str]]] = None,
    ) -> None:
        self.pass_counts = pass_counts
        self.missing_passes = missing_passes
        self.kernel_name_sets = kernel_name_sets
        super().__init__(
            _exception_detail(
                pass_counts=pass_counts,
                missing_passes=missing_passes,
                kernel_name_sets=kernel_name_sets,
            )
        )

    @property
    def first_pass_launched_extra(self) -> bool:
        """Tell whether the first profiling run launched extra operators or kernels."""
        if self.pass_counts is not None:
            return _only_first_pass_has_extra(self.pass_counts)
        if self.kernel_name_sets is not None:
            return _only_first_pass_has_extra(self.kernel_name_sets)
        return False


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
            _exception_detail(
                operator_name=operator_name,
                thread_id=thread_id,
                start_timestamp=start_timestamp,
                launcher_thread_id=launcher_thread_id,
            )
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
            _exception_detail(
                operator_name=operator_name,
                thread_id=thread_id,
                start_timestamp=start_timestamp,
                end_timestamp=end_timestamp,
                launcher_thread_id=launcher_thread_id,
            )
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
            _exception_detail(
                thread_id=thread_id,
                first_name=first_name,
                first_start=first_start,
                first_end=first_end,
                second_name=second_name,
                second_start=second_start,
                second_end=second_end,
            )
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
            _exception_detail(
                operator_name=operator_name,
                thread_id=thread_id,
                start_timestamp=start_timestamp,
            )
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
            _exception_detail(
                operator_name=operator_name,
                name_count=name_count,
                start_count=start_count,
                end_count=end_count,
            )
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
            _exception_detail(
                operator_name=operator_name,
                thread_id=thread_id,
                start_timestamp=start_timestamp,
            )
        )


def analysis_message(error: MlApiTraceError) -> str:
    """Return the user-facing analysis text for an ML API trace error."""
    if isinstance(error, PassMarkerMismatchError):
        return _format_pass_mismatch_message(
            error.first_pass_launched_extra,
            pass_counts=error.pass_counts,
            missing_passes=error.missing_passes,
            kernel_name_sets=error.kernel_name_sets,
        )
    if isinstance(error, MlApiTraceInputError):
        if error.reason == "missing_columns":
            return f"{error.source_label} is missing required columns {error.columns}"
        if error.reason == "null_values":
            return f"{error.source_label} has null values in {error.columns}"
        if error.reason == "stacked_wire":
            return f"Stacked marker wire is not supported: {error.stacked_cell}"
    if isinstance(error, OverlappingMarkerRangeError):
        return (
            f"Overlapping marker ranges on Thread_Id={error.thread_id}: "
            f"{error.first_name} [{error.first_start}, {error.first_end}] and "
            f"{error.second_name} [{error.second_start}, {error.second_end}]"
        )
    if isinstance(error, KernelSequenceLengthMismatchError):
        return (
            "Kernel name and timestamp lists have unequal lengths for "
            f"Operator_Name={error.operator_name} names={error.name_count} "
            f"starts={error.start_count} ends={error.end_count}"
        )
    if isinstance(error, MarkerNotNestedError):
        return (
            f"Marker was not nested for Operator_Name={error.operator_name} "
            f"Thread_Id={error.thread_id} Start_Timestamp={error.start_timestamp}"
        )
    if isinstance(error, UnaccountedKernelError):
        return _format_unmatched_kernel_message(
            error.unmatched_count,
            error.kernel_names,
            error.total_duration_ns,
            error.percent_of_gpu,
            error.category,
        )
    if isinstance(error, LauncherThreadNotFoundError):
        return (
            "Launcher thread not found for "
            f"Operator_Name={error.operator_name} Thread_Id={error.thread_id} "
            f"Start_Timestamp={error.start_timestamp} "
            f"launcher_thread_id={error.launcher_thread_id}"
        )
    if isinstance(error, UncorrelatedLauncherIntervalError):
        return (
            "Uncorrelated launcher interval for "
            f"Operator_Name={error.operator_name} Thread_Id={error.thread_id} "
            f"Start_Timestamp={error.start_timestamp} "
            f"End_Timestamp={error.end_timestamp} "
            f"launcher_thread_id={error.launcher_thread_id}"
        )
    if isinstance(error, MissingSourceLocationError):
        return (
            "Missing source location for operator "
            f"{error.operator_name} on thread {error.thread_id} "
            f"at {error.start_timestamp}."
        )
    raise TypeError(f"no analysis message for {type(error).__name__}")


def analysis_cli_summary(error: MlApiTraceError) -> str:
    """Return the short CLI sentence for an ML API trace error."""
    if isinstance(error, PassMarkerMismatchError):
        if error.first_pass_launched_extra:
            return "The first profiling run launched extra operators or kernels."
        return "The profiling runs of this workload differ."
    if isinstance(error, MlApiTraceInputError):
        return "The ML API trace CSV is invalid."
    if isinstance(error, OverlappingMarkerRangeError):
        return "Operator markers overlap on one thread."
    if isinstance(error, KernelSequenceLengthMismatchError):
        return "Kernel name and timestamp lists on one operator have unequal lengths."
    if isinstance(error, MarkerNotNestedError):
        return "An operator marker is missing from the call tree."
    if isinstance(error, UnaccountedKernelError):
        duration_ms = error.total_duration_ns * NS_TO_MS
        if error.category == "jax_worker":
            return (
                f"{error.unmatched_count} kernel dispatches from JAX worker "
                "threads are a known attribution gap "
                f"({duration_ms:.2f} ms, {error.percent_of_gpu:.1f}% of GPU time)."
            )
        return (
            f"{error.unmatched_count} kernel dispatches have no operator "
            f"marker ({duration_ms:.2f} ms, {error.percent_of_gpu:.1f}% of GPU time)."
        )
    if isinstance(error, LauncherThreadNotFoundError):
        return "The operator launcher thread was not found."
    if isinstance(error, UncorrelatedLauncherIntervalError):
        return "An operator interval does not fit on the launcher thread."
    if isinstance(error, MissingSourceLocationError):
        return "Some operators have no source location."
    raise TypeError(f"no analysis message for {type(error).__name__}")
