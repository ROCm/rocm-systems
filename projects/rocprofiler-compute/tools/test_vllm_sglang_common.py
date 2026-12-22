# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

"""Tests for the vLLM and SGLang profiling scripts. They need a GPU and vLLM.

Run from the project directory:
python3 -m pytest tools/test_vllm_sglang_common.py
"""

import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from vllm_sglang_common import FRAMEWORK_MISSING_EXIT_CODE  # noqa: E402

PROFILE_VLLM_OFFLINE = (
    Path(__file__).resolve().parent / "vllm_framework" / "profile_vllm_offline.py"
)


def test_profile_vllm_offline() -> None:
    with tempfile.TemporaryDirectory() as working_directory:
        completed = subprocess.run(
            [sys.executable, str(PROFILE_VLLM_OFFLINE)],
            cwd=working_directory,
            check=False,
        )
    if completed.returncode == FRAMEWORK_MISSING_EXIT_CODE:
        pytest.skip("vLLM is not installed")
    assert completed.returncode == 0
