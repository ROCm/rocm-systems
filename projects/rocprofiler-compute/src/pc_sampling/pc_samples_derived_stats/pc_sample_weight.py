# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

"""Weight of each PC sample."""

import pandas as pd


class PCSampleWeight:
    """Weight of each PC sample, the share of the wave slots it saw occupied."""

    def __init__(self, max_occupancy: int) -> None:
        if max_occupancy <= 0:
            msg = f"max_occupancy must be positive, got {max_occupancy}"
            raise ValueError(msg)
        self.max_occupancy = max_occupancy

    def calculate(self, wave_counts: pd.Series) -> pd.Series:
        """Return the wave count of each sample divided by the maximum occupancy."""
        return (wave_counts / self.max_occupancy).astype("Float64")
