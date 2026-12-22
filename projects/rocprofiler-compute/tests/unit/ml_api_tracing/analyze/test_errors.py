# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

"""Unit tests for ML API trace analysis error messages."""

from ml_api_tracing.analyze.errors import (
    PassMarkerMismatchError,
    UnaccountedKernelError,
)

ML_API_TRACE_DOCS = (
    "See: https://rocm.docs.amd.com/projects/rocprofiler-compute/en/latest/"
    "how-to/profile/mode.html#ml-api-trace"
)


def test_pass_marker_mismatch_error_suggests_iteration_multiplexing():
    error = PassMarkerMismatchError(first_pass_launched_extra=False)
    assert str(error) == (
        "Every profiling run must launch the same operators and kernels, "
        "but these runs differ.\n\t"
        "Profile again with --iteration-multiplexing, which collects all "
        "counters in one run.\n\t" + ML_API_TRACE_DOCS
    )


def test_pass_marker_mismatch_error_suggests_warming_the_compilation_cache():
    error = PassMarkerMismatchError(first_pass_launched_extra=True)
    assert str(error) == (
        "Every profiling run must launch the same operators and kernels, "
        "but the first run launched extra ones.\n\t"
        "A cold compilation cache can cause this, for example on the first "
        "torch.compile or JAX call.\n\t"
        "Run the workload once, then profile it again.\n\t"
        "Or profile again with --iteration-multiplexing, which collects all "
        "counters in one run.\n\t" + ML_API_TRACE_DOCS
    )


def test_unaccounted_kernel_error_lists_the_first_ten_kernel_names():
    kernel_names = ["z", "a", "k8", "k7", "k6", "k5", "k4", "k3", "k2", "k1", "k0"]
    error = UnaccountedKernelError(12, kernel_names)
    assert str(error) == (
        "12 unmatched dispatches; first 10 Kernel_Names: "
        "z, a, k8, k7, k6, k5, k4, k3, k2, k1"
    )
