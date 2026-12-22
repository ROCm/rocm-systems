# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

"""Run an SGLang server. The server replaces this process, so it keeps its pid."""

import os
import sys

from sglang_common import (
    CONTEXT_LENGTH,
    DISABLE_CUDA_GRAPH,
    HOST,
    MEM_FRACTION_STATIC,
    MODEL,
    PORT,
    TENSOR_PARALLEL_SIZE,
)


def main() -> None:
    command = [
        sys.executable,
        "-m",
        "sglang.launch_server",
        "--model-path",
        MODEL,
        "--host",
        HOST,
        "--port",
        str(PORT),
        "--tp-size",
        str(TENSOR_PARALLEL_SIZE),
        "--context-length",
        str(CONTEXT_LENGTH),
        "--mem-fraction-static",
        str(MEM_FRACTION_STATIC),
    ]
    if DISABLE_CUDA_GRAPH:
        command.append("--disable-cuda-graph")
    os.execv(sys.executable, command)


if __name__ == "__main__":
    main()
