# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

"""Unit tests for pc_sample_metrics.py."""

from typing import List, Optional

import common
import pandas as pd
import pytest

from pc_sampling.pc_sample_metrics import add_sample_metrics
from pc_sampling.pc_samples import (
    ISSUE_BIT_COLUMNS,
    SAMPLE_COLUMNS,
    SAMPLE_DTYPES,
    STALL_BIT_COLUMNS,
    PcSamples,
    WorkloadPcSamples,
)

METRICS_MODULE = "pc_sampling.pc_sample_metrics"
STOCHASTIC_ONLY_COLUMNS = [
    "wave_issued",
    "wave_count",
    "stall_reason",
    "sdk_instruction_type",
    *ISSUE_BIT_COLUMNS.values(),
    *STALL_BIT_COLUMNS.values(),
]


def make_sample(
    offset: int = 0x10,
    sdk_instruction_type: str = "VALU",
    wave_count: int = 4,
    wave_issued: int = 1,
    stall_reason: Optional[str] = None,
    issued_pipelines: tuple = (),
) -> dict:
    """Build one stochastic sample. The stall bits are all clear."""
    sample = {
        "code_object_id": 1,
        "code_object_offset": offset,
        "dispatch_id": 0,
        "kernel_id": 7,
        "wave_issued": wave_issued,
        "exec_mask": 0xFF,
        "wave_count": wave_count,
        "stall_reason": stall_reason,
        "sdk_instruction_type": sdk_instruction_type,
    }
    for pipeline, column in ISSUE_BIT_COLUMNS.items():
        sample[column] = pipeline in issued_pipelines
    for column in STALL_BIT_COLUMNS.values():
        sample[column] = False
    return sample


def make_host_trap_sample(offset: int = 0x10) -> dict:
    """Build one host trap sample, which has no stochastic fields."""
    sample = make_sample(offset)
    sample.update(dict.fromkeys(STOCHASTIC_ONLY_COLUMNS))
    return sample


def make_workload(gpu_arch: str, samples: List[dict]) -> WorkloadPcSamples:
    """Build a workload of one process with the given samples."""
    frame = pd.DataFrame(samples, columns=SAMPLE_COLUMNS).astype({
        **SAMPLE_DTYPES,
        "kernel_id": "Int64",
    })
    return WorkloadPcSamples(
        gpu_arch=gpu_arch,
        processes=[
            PcSamples(
                pid=1,
                samples=frame,
                dispatches=pd.DataFrame(),
                kernels=pd.DataFrame(),
                load_bases={},
                instructions={},
                disassemblies=[],
            )
        ],
    )


def sample_metrics(gpu_arch: str, samples: List[dict]) -> pd.DataFrame:
    """Return the samples of the only process, with the metric columns added."""
    return add_sample_metrics(make_workload(gpu_arch, samples)).processes[0].samples


@pytest.mark.parametrize(
    "sdk_instruction_types, expected_pipeline",
    [
        pytest.param(["TEX", "TEX", "VALU"], "VMEM_TEX", id="reported-most-often"),
        pytest.param(
            ["NO_INST", "NO_INST", "NO_INST", "LDS"], "LDS", id="no-inst-is-ignored"
        ),
        pytest.param(
            ["SCALAR", "MATRIX"], "MATRIX", id="tie-goes-to-the-name-sorting-first"
        ),
        pytest.param(["NO_INST", "NO_INST"], None, id="none-reported"),
    ],
)
def test_instruction_execution_pipeline_is_the_one_reported_most_often(
    sdk_instruction_types, expected_pipeline
):
    samples = sample_metrics(
        "gfx942",
        [make_sample(sdk_instruction_type=t) for t in sdk_instruction_types],
    )

    pipelines = samples["execution_pipeline"]
    reported = pipelines.astype(object).where(pipelines.notna(), None)
    assert reported.tolist() == [expected_pipeline] * len(samples)


def test_stochastic_samples_get_their_wave_counts():
    samples = sample_metrics(
        "gfx942",
        [
            make_sample(wave_count=4, wave_issued=1, issued_pipelines=("VALU",)),
            make_sample(
                wave_count=3, wave_issued=0, stall_reason="WAITCNT", offset=0x14
            ),
        ],
    )

    assert samples["hotspot_waves"].tolist() == [4, 3]
    assert samples["active_waves"].tolist() == [4, 0]
    assert samples["hole_waves"].tolist() == [0, 3]
    assert samples["sample_waves"].tolist() == [4, 3]


def test_host_trap_sample_counts_once_and_has_no_wave_counts():
    samples = sample_metrics("gfx942", [make_host_trap_sample()])

    assert samples["sample_waves"].tolist() == [1]
    wave_counts = samples[["hotspot_waves", "active_waves", "hole_waves"]]
    assert wave_counts.isna().all(axis=None)


def test_gpu_without_a_sample_classifier_warns_once_and_skips_classification(
    monkeypatch,
):
    warning = common.patch_console(monkeypatch, METRICS_MODULE, "warning")["warning"]

    samples = sample_metrics(
        "gfx90a",
        [
            make_sample(wave_count=4, wave_issued=1),
            make_sample(wave_count=3, wave_issued=0, offset=0x14),
        ],
    )

    warning.assert_called_once()
    assert samples[["hole_waves", "execution_pipeline"]].isna().all(axis=None)
    assert samples["hotspot_waves"].tolist() == [4, 3]
    assert samples["active_waves"].tolist() == [4, 0]


def test_unmapped_sdk_instruction_type_warns_once_and_classifies_every_sample(
    monkeypatch,
):
    warning = common.patch_console(monkeypatch, METRICS_MODULE, "warning")["warning"]

    samples = sample_metrics(
        "gfx942",
        [make_sample(sdk_instruction_type="NONE"), make_sample()],
    )

    warning.assert_called_once()
    assert "NONE (1)" in warning.call_args.args[0]
    assert samples["execution_pipeline"].tolist() == ["VALU", "VALU"]
    assert samples["hole_waves"].notna().all()
