# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

import argparse
import os
import time

from vllm import LLM, SamplingParams

DEFAULT_MODEL = "Qwen/Qwen3-Coder-30B-A3B-Instruct"


def load_framework_env(path="/opt/framework.env"):
    if not os.path.isfile(path):
        return
    with open(path, encoding="utf-8") as env_file:
        for raw in env_file:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            key, separator, value = line.partition("=")
            if not separator:
                continue
            os.environ.setdefault(key.strip(), value)


def env_flag(name):
    value = os.environ.get(name)
    if value is None or value == "1":
        return 1
    return 0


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
    load_framework_env()
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=os.environ.get("MODEL", DEFAULT_MODEL))
    parser.add_argument("--model-weights", default=os.environ.get("MODEL_WEIGHTS", ""))
    parser.add_argument("--gpus", type=int, default=int(os.environ.get("GPUS", "1")))
    parser.add_argument(
        "--max-model-len",
        type=int,
        default=int(os.environ.get("MAX_MODEL_LEN", "4096")),
    )
    parser.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=float(os.environ.get("GPU_MEMORY_UTILIZATION", "0.9")),
    )
    parser.add_argument(
        "--enforce-eager",
        type=int,
        choices=(0, 1),
        default=env_flag("ENFORCE_EAGER"),
    )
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
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        enforce_eager=bool(args.enforce_eager),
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
