# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT
"""Capture provenance must be explicit and must survive counter merging."""

from pathlib import Path

import pytest

from utils import metric_contracts


@pytest.mark.parametrize("mode", ["agent", "unknown"])
def test_non_dispatch_capture_cannot_claim_kernel_scope(mode):
    with pytest.raises(ValueError, match="requires dispatch"):
        metric_contracts.capture_context("gfx1100", mode, "kernel")


@pytest.mark.parametrize("value", [True, "true", "1", 1])
def test_sdk_collection_service_is_the_dispatch_provenance(value):
    context = metric_contracts.profiler_context(
        "gfx1100", "rocprofiler-sdk", {"ROCPROF_COUNTER_COLLECTION": value}
    )
    assert context["capture_mode"] == "dispatch"
    assert context["capture_origin"] == "sdk_counter_collection"


def test_missing_service_flag_is_not_inferred_as_dispatch():
    context = metric_contracts.profiler_context("gfx1100", "rocprofiler-sdk", {})
    assert context["capture_mode"] == "unknown"
    assert context["analysis_scope"] == "capture"


def test_rocprofv3_input_records_the_specific_backend():
    context = metric_contracts.profiler_context(
        "gfx1100", "rocprofv3", ["-i", "pmc.yaml"]
    )
    assert context["capture_origin"] == "rocprofv3_pmc_input"


def test_scope_roundtrip_and_mixed_directory_rejection(tmp_path: Path):
    context = metric_contracts.capture_context("gfx1100", "dispatch", "kernel")
    metric_contracts.write_context(tmp_path, context)
    assert metric_contracts.read_context(tmp_path) == context
    with pytest.raises(ValueError, match="Cannot mix"):
        metric_contracts.write_context(
            tmp_path, metric_contracts.capture_context("gfx1100", "agent", "capture")
        )


def test_legacy_workload_has_no_fabricated_context(tmp_path: Path):
    assert metric_contracts.read_context(tmp_path) is None
