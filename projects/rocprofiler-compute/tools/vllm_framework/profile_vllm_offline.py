#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

"""Profile a whole run of the vLLM inference sample, then analyze the workload."""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vllm_sglang_common import profile_offline, require_framework

MULTIPROCESSING_VARIABLE = "VLLM_ENABLE_V1_MULTIPROCESSING"
PROFILE_VLLM_DOCS = (
    "https://rocm.docs.amd.com/projects/rocprofiler-compute/en/latest/"
    "how-to/profile/mode.html#profile-vllm-workloads"
)


def main() -> None:
    require_framework("vllm")
    _require_single_process_vllm()
    profile_offline("vllm_offline", "vllm_framework/vllm_inference.py")


def _require_single_process_vllm() -> None:
    """Turn vLLM multiprocessing off when unset. Stop when the user turned it on."""
    os.environ.setdefault(MULTIPROCESSING_VARIABLE, "0")
    if os.environ[MULTIPROCESSING_VARIABLE] == "0":
        return
    sys.exit(
        f"Unset {MULTIPROCESSING_VARIABLE} or set it to 0. With vLLM multiprocessing"
        f" on, the profile has no counter data. See {PROFILE_VLLM_DOCS}"
    )


if __name__ == "__main__":
    main()
