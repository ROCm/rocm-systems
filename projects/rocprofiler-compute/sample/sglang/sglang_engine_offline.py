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
        "--context-length",
        type=int,
        default=int(os.environ.get("CONTEXT_LENGTH", "4096")),
    )
    parser.add_argument(
        "--mem-fraction-static",
        type=float,
        default=float(os.environ.get("MEM_FRACTION_STATIC", "0.5")),
    )
    parser.add_argument(
        "--disable-cuda-graph",
        type=int,
        choices=(0, 1),
        default=env_flag("DISABLE_CUDA_GRAPH"),
    )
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
        context_length=args.context_length,
        mem_fraction_static=args.mem_fraction_static,
        disable_cuda_graph=bool(args.disable_cuda_graph),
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
