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
    parser.add_argument("--port", default=os.environ.get("PORT", "8000"))
    return parser.parse_args()


def main():
    args = parse_args()
    model = resolve_model(args.model, args.model_weights.strip())
    port = args.port
    tensor_parallel_size = str(args.gpus)
    base = f"http://127.0.0.1:{port}"

    print(f"Loading model: {model}")
    print(f"Tensor parallel size: {tensor_parallel_size}")

    command = [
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
        str(args.context_length),
        "--mem-fraction-static",
        str(args.mem_fraction_static),
    ]
    if args.disable_cuda_graph:
        command.append("--disable-cuda-graph")
    server = subprocess.Popen(command)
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
