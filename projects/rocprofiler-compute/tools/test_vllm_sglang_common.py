# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

"""Tests for the vLLM and SGLang profiling scripts. They need a GPU and vLLM or SGLang.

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

TOOLS_DIRECTORY = Path(__file__).resolve().parent


def run_profiling_script(script: str, framework: str) -> None:
    """Run a profiling script under tools/. Skip when framework is not installed."""
    with tempfile.TemporaryDirectory() as working_directory:
        completed = subprocess.run(
            [sys.executable, str(TOOLS_DIRECTORY / script)],
            cwd=working_directory,
            check=False,
        )
    if completed.returncode == FRAMEWORK_MISSING_EXIT_CODE:
        pytest.skip(f"{framework} is not installed")
    assert completed.returncode == 0


def test_profile_vllm_offline() -> None:
    run_profiling_script("vllm_framework/profile_vllm_offline.py", "vLLM")


def test_profile_vllm_online() -> None:
    run_profiling_script("vllm_framework/profile_vllm_online.py", "vLLM")


def test_profile_sglang_offline() -> None:
    run_profiling_script("sglang_framework/profile_sglang_offline.py", "SGLang")


def test_profile_sglang_online() -> None:
    run_profiling_script("sglang_framework/profile_sglang_online.py", "SGLang")
