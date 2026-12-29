# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

"""Offline SGLang inference: one warmup prompt, then the sample prompts.

The model runs in this process, so a profiler can collect its counters. sgl.Engine
would run it in a scheduler child process.
"""

import itertools
import time
from typing import Any, Iterable, List, Set, Tuple

from sglang.benchmark import model_batch
from sglang.srt.entrypoints.engine import _set_envs_and_config
from sglang.srt.server_args import PortArgs, ServerArgs
from sglang_common import (
    CONTEXT_LENGTH,
    DISABLE_CUDA_GRAPH,
    MAX_NEW_TOKENS,
    MEM_FRACTION_STATIC,
    MODEL,
    PROMPTS,
)


def main() -> None:
    model_runner, tokenizer = _load_model()
    _generate(model_runner, tokenizer, ["warmup"])

    start = time.perf_counter()
    answers = _generate(model_runner, tokenizer, PROMPTS)
    print(f"Latency: {time.perf_counter() - start:.3f}s", flush=True)
    for prompt, answer in zip(PROMPTS, answers):
        print(f"\nQ: {prompt}", flush=True)
        print(answer, flush=True)


def _load_model() -> Tuple[Any, Any]:
    """Load the model on one GPU and return its runner and tokenizer."""
    server_args = ServerArgs(
        model_path=MODEL,
        # SGLang needs one process per GPU.
        tp_size=1,
        context_length=CONTEXT_LENGTH,
        mem_fraction_static=MEM_FRACTION_STATIC,
        disable_cuda_graph=DISABLE_CUDA_GRAPH,
    )
    server_args.resolve_once()
    _set_envs_and_config(server_args)
    model_runner, tokenizer, _ = model_batch._load_rank_model(
        server_args,
        PortArgs.init_new(server_args),
        gpu_id=0,
        tp_rank=0,
        set_cpu_affinity=False,
    )
    return model_runner, tokenizer


def _generate(model_runner: Any, tokenizer: Any, prompts: List[str]) -> List[str]:
    """Answer all prompts in one batch. An answer has at most MAX_NEW_TOKENS tokens."""
    model_runner.clear()
    requests = model_batch.prepare_synthetic_inputs_for_latency_test(
        batch_size=len(prompts),
        input_len=0,
        custom_inputs=[tokenizer.encode(prompt) for prompt in prompts],
        output_len=MAX_NEW_TOKENS,
    )
    next_tokens, _, batch = model_runner.extend(requests)
    generated_tokens = [next_tokens.tolist()]
    for _ in range(MAX_NEW_TOKENS - 1):
        next_tokens, _ = model_runner.decode(next_tokens, batch)
        generated_tokens.append(next_tokens.tolist())
    model_runner.cleanup(batch)

    end_tokens = model_runner.torch_runner.model_config.hf_eos_token_id
    return [
        tokenizer.decode(
            _cut_at_end_token(answer_tokens, end_tokens), skip_special_tokens=True
        )
        for answer_tokens in zip(*generated_tokens)
    ]


def _cut_at_end_token(tokens: Iterable[int], end_tokens: Set[int]) -> List[int]:
    """Return the tokens before the first end-of-text token."""
    return list(itertools.takewhile(lambda token: token not in end_tokens, tokens))


if __name__ == "__main__":
    main()
