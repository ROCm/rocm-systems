#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

"""Profile the vLLM server sample during a client run, then analyze the workload."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vllm_sglang_common import profile_online, require_framework

if __name__ == "__main__":
    require_framework("vllm")
    profile_online(
        "vllm_online", "vllm_framework/vllm_server.py", "vllm_framework/vllm_client.py"
    )
