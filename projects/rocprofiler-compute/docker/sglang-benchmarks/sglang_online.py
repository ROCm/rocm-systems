# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

"""Finite online inference against a child sglang.launch_server process."""

import argparse
import json
import os
import subprocess
import time
import urllib.error
import urllib.request

PROMPT = "Explain roofline analysis in one paragraph."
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
    parser.add_argument("--port", default="8000")
    return parser.parse_args()


def main():
    args = parse_args()
    model = resolve_model(args.model, args.model_weights.strip())
    port = args.port
    tensor_parallel_size = str(args.gpus)
    base = f"http://127.0.0.1:{port}"

    print(f"Loading model: {model}")
    print(f"Tensor parallel size: {tensor_parallel_size}")

    server = subprocess.Popen([
        "python",
        "-m",
        "sglang.launch_server",
        "--model-path",
        model,
        "--host",
        "127.0.0.1",
        "--port",
        port,
        "--tp-size",
        tensor_parallel_size,
        "--context-length",
        "4096",
        "--mem-fraction-static",
        "0.5",
        "--disable-cuda-graph",
    ])
    try:
        wait_until_ready(f"{base}/health", server)
        generate(base, model, "warmup")
        start = time.perf_counter()
        text = generate(base, model, PROMPT)
        elapsed = time.perf_counter() - start
        print(f"Latency: {elapsed:.3f}s")
        print(text)
    finally:
        server.terminate()
        try:
            server.wait(timeout=30)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait()


def wait_until_ready(url, server):
    deadline = time.perf_counter() + 1800
    while time.perf_counter() < deadline:
        if server.poll() is not None:
            raise RuntimeError(
                f"sglang.launch_server exited with status {server.returncode}"
            )
        try:
            with urllib.request.urlopen(url, timeout=2) as response:
                if response.status == 200:
                    return
        except (urllib.error.URLError, TimeoutError):
            time.sleep(2)
    raise TimeoutError("sglang.launch_server did not become ready")


def generate(base, model, prompt):
    body = json.dumps({
        "model": model,
        "prompt": prompt,
        "temperature": 0,
        "max_tokens": 128,
    }).encode()
    request = urllib.request.Request(
        f"{base}/v1/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=600) as response:
        payload = json.load(response)
    return payload["choices"][0]["text"]


if __name__ == "__main__":
    main()
