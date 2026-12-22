# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

"""Integration test for the counter values of the native tool without
librocprofiler-sdk-tool.so."""

import os
import subprocess
from pathlib import Path

import pandas as pd
import pytest

from config import rocprof_compute_home
from tests.integration.common import config
from utils.native_tool_finder import NativeToolFinder


def read_native_tool_csv(output_dir: Path, suffix: str) -> pd.DataFrame:
    """Read the only native tool output file whose name ends in suffix."""
    (csv_file,) = output_dir.glob(f"*{suffix}")
    return pd.read_csv(csv_file)


def test_wave_count_matches_the_dispatch_size(tmp_path: Path, gpu_arch: str) -> None:
    """SQ_WAVES is read per WGP, so its sum is exact only when every active WGP is
    read once. This matters on GPUs with disabled WGPs, such as gfx1151."""
    if not gpu_arch:
        pytest.skip("No GPU found")

    native_tool = NativeToolFinder(Path(rocprof_compute_home)).get_artifact_path()
    env = {
        **os.environ,
        "LD_PRELOAD": str(native_tool),
        "ROCPROF_COUNTERS": "pmc: SQ_WAVES",
        "ROCPROF_OUTPUT_PATH": str(tmp_path),
    }
    subprocess.run(config["app_1"], env=env, check=True)

    counters = read_native_tool_csv(tmp_path, "_native_counter_collection.csv.gz")
    dispatches = read_native_tool_csv(tmp_path, "_dispatch.csv.gz")
    waves = counters.groupby("dispatch_id")["counter_value"].sum()
    work_items_per_wave = 64 if gpu_arch.startswith("gfx9") else 32
    expected_waves = (
        dispatches.set_index("dispatch_id")["grid_size"] / work_items_per_wave
    )

    assert len(expected_waves) == 3
    assert waves.to_dict() == expected_waves.to_dict()
