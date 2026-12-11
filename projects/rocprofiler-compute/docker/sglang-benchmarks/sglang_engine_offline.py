# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

"""Finite offline inference; TP workers are cleaned up on normal completion."""

import argparse
import os

import sglang as sgl
from sglang.srt.managers.io_struct import ShutdownReq
from sglang.srt.managers.tokenizer_manager import wait_for_schedulers_to_exit

DEFAULT_MODEL = "Qwen/Qwen3-Coder-30B-A3B-Instruct"

PROMPTS = [
    "Explain tensor parallelism in LLM serving in two sentences.",
    "Why disable CUDA graphs when attaching a GPU profiler to a HIP kernel?",
    "What is the difference between prefill and decode in LLM inference?",
    "How does a wavefront on a CDNA GPU differ from a CUDA warp?",
    "When is a matrix-multiply kernel compute-bound instead of memory-bound?",
]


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


def stop_schedulers(engine):
    """Let the scheduler processes exit on their own so a profiler can write its output.

    engine.shutdown() sends SIGKILL to the children, which skips the profiler's exit
    handler in each of them. A ShutdownReq makes each scheduler leave its event loop
    and return normally.
    """
    manager = engine.tokenizer_manager
    manager._subprocess_watchdog.stop()
    manager._dispatch_to_scheduler(ShutdownReq())
    wait_for_schedulers_to_exit()


def main():
    args = parse_args()
    model = resolve_model(args.model, args.model_weights.strip())
    engine = sgl.Engine(
        model_path=model,
        tp_size=args.gpus,
        context_length=4096,
        mem_fraction_static=0.5,
        disable_cuda_graph=True,
    )
    try:
        outputs = engine.generate(
            PROMPTS,
            {"temperature": 0.0, "max_new_tokens": 128},
        )
        if isinstance(outputs, dict):
            outputs = [outputs]
        for prompt, result in zip(PROMPTS, outputs):
            print(f"\nQ: {prompt}", flush=True)
            print(result["text"], flush=True)
    finally:
        stop_schedulers(engine)
        engine.shutdown()


if __name__ == "__main__":
    main()
