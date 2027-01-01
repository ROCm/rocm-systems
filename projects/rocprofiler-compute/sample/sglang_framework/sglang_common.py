# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

"""Settings that the SGLang inference, server and client samples share."""

MODEL = "Qwen/Qwen3-Coder-30B-A3B-Instruct"
HOST = "127.0.0.1"
PORT = 8000
TENSOR_PARALLEL_SIZE = 1
CONTEXT_LENGTH = 4096
MEM_FRACTION_STATIC = 0.5
DISABLE_CUDA_GRAPH = True
MAX_NEW_TOKENS = 128
PROMPTS = [
    "Explain tensor parallelism in LLM serving in two sentences.",
    "Why disable CUDA graphs when attaching a GPU profiler to a HIP kernel?",
    "What is the difference between prefill and decode in LLM inference?",
    "How does a wavefront on a CDNA GPU differ from a CUDA warp?",
    "When is a matrix-multiply kernel compute-bound instead of memory-bound?",
]
