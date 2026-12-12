# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

import argparse
import os
import time

from vllm import LLM, SamplingParams

DEFAULT_MODEL = "Qwen/Qwen3-Coder-30B-A3B-Instruct"


def is_local_model(path):
    return os.path.isdir(path) and os.path.isfile(os.path.join(path, "config.json"))


def resolve_model(model, weights):
    if weights:
        if is_local_model(weights):
            return weights
        name = os.path.basename(weights.rstrip("/"))
        local_dir = os.path.join(os.environ.get("HF_HOME", "/models"), name)
        if name != "hub" and is_local_model(local_dir):
            return local_dir
    if is_local_model(model):
        return model
    name = os.path.basename(model.rstrip("/"))
    local_dir = os.path.join(os.environ.get("HF_HOME", "/models"), name)
    if name != "hub" and is_local_model(local_dir):
        return local_dir
    return model


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--model-weights", default="")
    parser.add_argument("--gpus", type=int, default=1)
    return parser.parse_args()


def main():
    args = parse_args()
    model = resolve_model(args.model, args.model_weights.strip())
    tensor_parallel_size = args.gpus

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
