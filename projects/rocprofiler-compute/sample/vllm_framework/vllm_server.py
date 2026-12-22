# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

"""Run a vLLM server. The server replaces this process, so it keeps its pid."""

import os

from vllm_common import (
    ENFORCE_EAGER,
    GPU_MEMORY_UTILIZATION,
    HOST,
    MAX_MODEL_LEN,
    MODEL,
    PORT,
    TENSOR_PARALLEL_SIZE,
)


def main() -> None:
    command = [
        "vllm",
        "serve",
        MODEL,
        "--host",
        HOST,
        "--port",
        str(PORT),
        "--tensor-parallel-size",
        str(TENSOR_PARALLEL_SIZE),
        "--max-model-len",
        str(MAX_MODEL_LEN),
        "--gpu-memory-utilization",
        str(GPU_MEMORY_UTILIZATION),
    ]
    if ENFORCE_EAGER:
        command.append("--enforce-eager")
    os.execvp(command[0], command)


if __name__ == "__main__":
    main()
