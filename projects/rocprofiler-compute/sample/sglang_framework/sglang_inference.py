# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

"""Offline SGLang inference: one warmup prompt, then the sample prompts."""

import time

import sglang as sgl
from sglang.srt.managers.io_struct import ShutdownReq
from sglang.srt.managers.tokenizer_manager import wait_for_schedulers_to_exit
from sglang_common import (
    CONTEXT_LENGTH,
    DISABLE_CUDA_GRAPH,
    MAX_NEW_TOKENS,
    MEM_FRACTION_STATIC,
    MODEL,
    PROMPTS,
    TENSOR_PARALLEL_SIZE,
)

SAMPLING_PARAMS = {"temperature": 0.0, "max_new_tokens": MAX_NEW_TOKENS}


def main() -> None:
    engine = sgl.Engine(
        model_path=MODEL,
        tp_size=TENSOR_PARALLEL_SIZE,
        context_length=CONTEXT_LENGTH,
        mem_fraction_static=MEM_FRACTION_STATIC,
        disable_cuda_graph=DISABLE_CUDA_GRAPH,
    )
    try:
        engine.generate(["warmup"], SAMPLING_PARAMS)
        start = time.perf_counter()
        outputs = engine.generate(PROMPTS, SAMPLING_PARAMS)
        print(f"Latency: {time.perf_counter() - start:.3f}s", flush=True)
        for prompt, output in zip(PROMPTS, outputs):
            print(f"\nQ: {prompt}", flush=True)
            print(output["text"], flush=True)
    finally:
        _shutdown_engine(engine)


def _shutdown_engine(engine: sgl.Engine) -> None:
    try:
        _stop_schedulers(engine)
    finally:
        engine.shutdown()


def _stop_schedulers(engine: sgl.Engine) -> None:
    """Let the scheduler processes exit on their own so a profiler can write its output.

    engine.shutdown() sends SIGKILL to the children, which skips the profiler's exit
    handler in each of them. A ShutdownReq makes each scheduler leave its event loop
    and return normally.
    """
    manager = engine.tokenizer_manager
    manager._subprocess_watchdog.stop()
    manager._dispatch_to_scheduler(ShutdownReq())
    wait_for_schedulers_to_exit()


if __name__ == "__main__":
    main()
