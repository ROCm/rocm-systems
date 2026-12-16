# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

"""Register the stochastic sample classifier of each GPU architecture.

Only the samples of a registered architecture get hole, active and hotspot
percents.
"""

from typing import Callable, Dict, NamedTuple, Optional

import pandas as pd

from pc_sampling import gfx942_sample_classifier


class SampleClassifier(NamedTuple):
    """Reads the stochastic PC samples of one GPU architecture."""

    # The pipeline of every raw type that a sample can carry
    pipeline_by_raw_type: Dict[str, Optional[str]]
    # Returns the class of each sample as boolean columns
    classify_samples: Callable[[pd.DataFrame], pd.DataFrame]


GFX942_SAMPLE_CLASSIFIER = SampleClassifier(
    pipeline_by_raw_type=gfx942_sample_classifier.PIPELINE_BY_RAW_TYPE,
    classify_samples=gfx942_sample_classifier.classify_samples,
)

SAMPLE_CLASSIFIER_BY_ARCH: Dict[str, SampleClassifier] = {
    "gfx942": GFX942_SAMPLE_CLASSIFIER,
    "gfx950": GFX942_SAMPLE_CLASSIFIER,
}
