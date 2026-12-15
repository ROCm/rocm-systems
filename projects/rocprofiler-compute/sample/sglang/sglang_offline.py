# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

"""Finite offline inference on SGLang ModelRunner in this process."""

import argparse
import os
from array import array

from sglang.benchmark.one_batch import (
    _init_process_global_configs,
    load_model,
)
from sglang.srt.entrypoints.engine import _set_envs_and_config
from sglang.srt.managers.req import Req
from sglang.srt.runtime_context import SpawnRanks, publish, spawn_world_rank
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.server_args import PortArgs, ServerArgs

DEFAULT_MODEL = "Qwen/Qwen3-Coder-30B-A3B-Instruct"
MAX_NEW_TOKENS = 128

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


def load_in_process_runner(model_path, args):
    server_args = ServerArgs(
        model_path=model_path,
        tp_size=1,
        context_length=args.context_length,
        mem_fraction_static=args.mem_fraction_static,
        disable_cuda_graph=bool(args.disable_cuda_graph),
        log_level="error",
    )
    server_args.resolve_once()
    _set_envs_and_config(server_args)
    port_args = PortArgs.init_new(server_args)
    publish(
        server_args,
        role="scheduler",
        ranks=SpawnRanks(
            world_rank=spawn_world_rank(server_args, tp_rank=0, pp_rank=0),
            gpu_id=0,
        ),
    )
    _init_process_global_configs()
    return load_model(server_args, port_args, gpu_id=0, tp_rank=0)


def generate_completions(model_runner, tokenizer, prompts, max_new_tokens):
    sampling_params = SamplingParams(
        temperature=0,
        max_new_tokens=max_new_tokens,
    )
    input_ids = []
    requests = []
    for index, prompt in enumerate(prompts):
        prompt_ids = tokenizer.encode(prompt)
        input_ids.append(prompt_ids)
        request = Req(
            rid=str(index),
            origin_input_text=prompt,
            origin_input_ids=array("q", prompt_ids),
            sampling_params=sampling_params,
        )
        request.full_untruncated_fill_ids = request.origin_input_ids
        request.logprob_start_len = -1
        request.extend_end = len(request.origin_input_ids)
        requests.append(request)

    next_token_ids, _, batch = model_runner.extend(requests)
    output_ids = [
        prompt_ids + [int(token_id)]
        for prompt_ids, token_id in zip(input_ids, next_token_ids)
    ]
    for _ in range(max_new_tokens - 1):
        next_token_ids, _ = model_runner.decode(next_token_ids, batch)
        for index, token_id in enumerate(next_token_ids.tolist()):
            output_ids[index].append(int(token_id))
    model_runner.cleanup(batch)

    completions = []
    for prompt_ids, generated_ids in zip(input_ids, output_ids):
        new_tokens = generated_ids[len(prompt_ids) :]
        completions.append(tokenizer.decode(new_tokens, skip_special_tokens=True))
    return completions


def main():
    args = parse_args()
    if args.gpus != 1:
        raise SystemExit("in-process SGLang requires --gpus 1")
    model = resolve_model(args.model, args.model_weights.strip())
    model_runner, tokenizer = load_in_process_runner(model, args)
    completions = generate_completions(
        model_runner,
        tokenizer,
        PROMPTS,
        MAX_NEW_TOKENS,
    )
    for prompt, completion in zip(PROMPTS, completions):
        print(f"\nQ: {prompt}", flush=True)
        print(completion, flush=True)


if __name__ == "__main__":
    main()
