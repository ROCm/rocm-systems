# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

"""Classify the stochastic PC samples of gfx942 and gfx950.

Each sample is latency, issued or indeterminate, from the decision tree in
section 2.2 of the PC sampling metric derivation whitepaper.
"""

from typing import Dict, Optional

import numpy as np
import pandas as pd

# The raw type of a sample whose wave was not ready to issue
NO_INSTRUCTION = "NO_INST"
ARBITER_NOT_WIN = "ARBITER_NOT_WIN"

# The pipeline of every raw type that a sample can carry. NO_INST has none.
PIPELINE_BY_RAW_TYPE: Dict[str, Optional[str]] = {
    "VALU": "VALU",
    "MATRIX": "MATRIX",
    "SCALAR": "SCALAR",
    "TEX": "VMEM_TEX",
    "LDS": "LDS",
    "FLAT": "FLAT",
    "MESSAGE": "MISC",
    "BARRIER": "MISC",
    "BRANCH_TAKEN": "MISC",
    "BRANCH_NOT_TAKEN": "MISC",
    "JUMP": "MISC",
    "OTHER": "MISC",
    NO_INSTRUCTION: None,
}

# The pipelines with an issue bit and a stall bit in every sample
ARBITER_PIPELINES = ("VALU", "MATRIX", "LDS", "SCALAR", "VMEM_TEX", "FLAT", "MISC")


def classify_samples(samples: pd.DataFrame) -> pd.DataFrame:
    """Return the class of each sample as the columns is_latency, is_issued and
    is_indeterminate.

    samples holds hardware_instruction_type, which is missing for the
    pseudo-pipeline NONE, and raw_type and stall_reason without their SDK
    prefixes. It also holds the issue and stall bits of every arbiter pipeline.
    """
    pipelines = samples["hardware_instruction_type"]
    has_pipeline = pipelines.notna().to_numpy()
    own_issue = _own_pipeline_bit(samples, pipelines, "issue")
    own_stall = _own_pipeline_bit(samples, pipelines, "stall")
    # Some pipeline accepted an instruction from a wave of the SIMD.
    any_pipeline_issued = np.logical_or.reduce([
        _arbiter_bit(samples, "issue", pipeline)
        & ~_arbiter_bit(samples, "stall", pipeline)
        for pipeline in ARBITER_PIPELINES
    ])
    # The wave of the sample may not be to blame when its pipeline stalled.
    blame_unknown = _equals(samples["raw_type"], NO_INSTRUCTION) | _equals(
        samples["stall_reason"], ARBITER_NOT_WIN
    )

    is_issued = np.where(has_pipeline, own_issue & ~own_stall, any_pipeline_issued)
    is_indeterminate = has_pipeline & own_issue & own_stall & blame_unknown
    return pd.DataFrame(
        {
            "is_latency": ~is_issued & ~is_indeterminate,
            "is_issued": is_issued,
            "is_indeterminate": is_indeterminate,
        },
        index=samples.index,
    )


def _arbiter_bit(samples: pd.DataFrame, state: str, pipeline: str) -> np.ndarray:
    """Return the issue or stall bit of one pipeline for every sample."""
    # The columns are named after the fields of the SDK snapshot.
    return samples[f"arb_state_{state}_{pipeline.lower()}"].to_numpy(dtype=bool)


def _own_pipeline_bit(
    samples: pd.DataFrame, pipelines: pd.Series, state: str
) -> np.ndarray:
    """Return the issue or stall bit of the pipeline of each sample's instruction."""
    own_bit = np.zeros(len(samples), dtype=bool)
    for pipeline in ARBITER_PIPELINES:
        own_bit |= _equals(pipelines, pipeline) & _arbiter_bit(samples, state, pipeline)
    return own_bit


def _equals(values: pd.Series, value: str) -> np.ndarray:
    """Return where values equal value. A missing value equals nothing."""
    return values.eq(value).fillna(False).to_numpy(dtype=bool)
