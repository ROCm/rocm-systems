# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

"""Offline vLLM inference: one warmup prompt, then the sample prompts."""

import time

from vllm import LLM, SamplingParams
from vllm_common import (
    ENFORCE_EAGER,
    GPU_MEMORY_UTILIZATION,
    MAX_MODEL_LEN,
    MAX_NEW_TOKENS,
    MODEL,
    PROMPTS,
    TENSOR_PARALLEL_SIZE,
)


def main() -> None:
    llm = LLM(
        model=MODEL,
        max_model_len=MAX_MODEL_LEN,
        gpu_memory_utilization=GPU_MEMORY_UTILIZATION,
        enforce_eager=ENFORCE_EAGER,
        tensor_parallel_size=TENSOR_PARALLEL_SIZE,
    )
    params = SamplingParams(temperature=0.0, max_tokens=MAX_NEW_TOKENS)
    llm.generate(["warmup"], params)

    start = time.perf_counter()
    outputs = llm.generate(PROMPTS, params)
    print(f"Latency: {time.perf_counter() - start:.3f}s")
    for prompt, output in zip(PROMPTS, outputs):
        print(f"\nQ: {prompt}")
        print(output.outputs[0].text)


if __name__ == "__main__":
    main()
