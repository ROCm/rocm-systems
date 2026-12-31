# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

"""Unit tests for ML API trace analysis error messages."""

from ml_api_tracing.analyze.errors import (
    UnaccountedKernelError,
    analysis_cli_summary,
    analysis_message,
)


def test_unaccounted_kernel_error_lists_every_kernel_name():
    kernel_names = ["z", "a", "k8", "k7", "k6", "k5", "k4", "k3", "k2", "k1", "k0"]
    error = UnaccountedKernelError(
        12,
        kernel_names,
        total_duration_ns=1_500_000.0,
        percent_of_gpu=3.2,
    )
    message = analysis_message(error)
    cli = analysis_cli_summary(error)

    assert error.category == "unmatched"
    assert "12 unmatched dispatches" in message
    assert "1.50 ms" in message
    assert "3.2% of GPU kernel time" in message
    assert "Kernel_Names:" in message
    assert ", " not in message
    message_lines = [line.strip() for line in message.splitlines()]
    for name in kernel_names:
        assert name in message_lines
    assert cli == (
        "12 kernel dispatches have no operator marker (1.50 ms, 3.2% of GPU time)."
    )
    assert "unmatched_count=12" in str(error)
