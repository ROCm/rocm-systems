#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

"""Profile a whole run of the SGLang inference sample, then analyze the workload."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vllm_sglang_common import profile_offline, require_framework

if __name__ == "__main__":
    require_framework("sglang")
    profile_offline("sglang_offline", "sglang_framework/sglang_inference.py")
