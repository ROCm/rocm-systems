# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

"""Settings that the vLLM inference, server and client samples share."""

MODEL = "Qwen/Qwen3-Coder-30B-A3B-Instruct"
HOST = "127.0.0.1"
PORT = 8000
TENSOR_PARALLEL_SIZE = 1
MAX_MODEL_LEN = 4096
GPU_MEMORY_UTILIZATION = 0.9
ENFORCE_EAGER = True
MAX_NEW_TOKENS = 128
PROMPTS = [
    "Explain PC sampling in one paragraph.",
    "What is the difference between roofline analysis and kernel tracing?",
    "Why does a GPU kernel become memory-bandwidth bound?",
    "How does a profiler attribute time to a HIP kernel launch?",
    "When should eager mode be used instead of CUDA graphs?",
]
