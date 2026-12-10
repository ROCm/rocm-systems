# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

import os
import time

from vllm import LLM, SamplingParams


def main():
    model = os.environ.get(
        "MODEL",
        "Qwen/Qwen3-Coder-30B-A3B-Instruct",
    )
    tensor_parallel_size = int(os.environ.get("GPUS", "1"))

    print(f"Loading model: {model}")
    print(
        "VLLM_ENABLE_V1_MULTIPROCESSING:",
        os.environ.get("VLLM_ENABLE_V1_MULTIPROCESSING", "unset"),
    )
    print(f"Tensor parallel size: {tensor_parallel_size}")

    params = SamplingParams(
        temperature=0.0,
        max_tokens=128,
    )

    llm = LLM(
        model=model,
        max_model_len=4096,
        gpu_memory_utilization=0.9,
        enforce_eager=True,
        tensor_parallel_size=tensor_parallel_size,
    )

    llm.generate(["warmup"], params)

    prompts = [
        "Explain PC sampling in one paragraph.",
        "What is the difference between roofline analysis and kernel tracing?",
        "Why does a GPU kernel become memory-bandwidth bound?",
        "How does a profiler attribute time to a HIP kernel launch?",
        "When should eager mode be used instead of CUDA graphs?",
    ]

    start = time.perf_counter()
    outputs = llm.generate(prompts, params)
    elapsed = time.perf_counter() - start

    print(f"Latency: {elapsed:.3f}s")
    for prompt, result in zip(prompts, outputs):
        print(f"\nQ: {prompt}")
        print(result.outputs[0].text)


if __name__ == "__main__":
    main()
