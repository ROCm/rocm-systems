# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

"""Send the sample prompts to the SGLang server sample and print the answers."""

import json
import time
import urllib.request
from typing import List

from sglang_common import HOST, MAX_NEW_TOKENS, MODEL, PORT, PROMPTS

BASE_URL = f"http://{HOST}:{PORT}"
# The first server start downloads the model.
READY_TIMEOUT_SECONDS = 1800
POLL_INTERVAL_SECONDS = 2
REQUEST_TIMEOUT_SECONDS = 600


def main() -> None:
    _wait_until_ready()
    start = time.perf_counter()
    answers = _complete(PROMPTS)
    print(f"Latency: {time.perf_counter() - start:.3f}s")
    for prompt, answer in zip(PROMPTS, answers):
        print(f"\nQ: {prompt}")
        print(answer)


def _wait_until_ready() -> None:
    """Poll the health endpoint until the server answers."""
    deadline = time.monotonic() + READY_TIMEOUT_SECONDS
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(
                f"{BASE_URL}/health", timeout=POLL_INTERVAL_SECONDS
            ):
                return
        except OSError:
            time.sleep(POLL_INTERVAL_SECONDS)
    raise TimeoutError(f"The server at {BASE_URL} is not ready.")


def _complete(prompts: List[str]) -> List[str]:
    """Send all prompts in one request, so the server batches them."""
    body = json.dumps({
        "model": MODEL,
        "prompt": prompts,
        "temperature": 0,
        "max_tokens": MAX_NEW_TOKENS,
    }).encode()
    request = urllib.request.Request(
        f"{BASE_URL}/v1/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_SECONDS) as response:
        choices = json.load(response)["choices"]
    return [choice["text"] for choice in sorted(choices, key=lambda c: c["index"])]


if __name__ == "__main__":
    main()
