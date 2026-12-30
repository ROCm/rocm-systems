#!/usr/bin/env python3
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Check that a failed dispatch terminates the server with its client attached."""

import argparse
from contextlib import ExitStack
import importlib.util
from pathlib import Path
import subprocess
import sys
import tempfile

SCRIPT = Path(__file__).parents[2] / "scripts" / "bench-vfio-user.py"
SPEC = importlib.util.spec_from_file_location("bench_vfio_user", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
BENCH = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = BENCH
SPEC.loader.exec_module(BENCH)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rocjitsu", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--clang", required=True)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="rj-v-") as tmp, ExitStack() as cleanup:
        code = BENCH.build_code_object(args.clang, "gfx1250", Path(tmp))
        variant = BENCH.Variant("gpu", args.rocjitsu, args.config)
        server = BENCH.Server(variant, Path(tmp), ready_timeout=60)
        cleanup.callback(server.stop)
        client = BENCH.VfioUserClient(server.socket_path)
        cleanup.callback(client.close)
        device = BENCH.Device(client, 4 << 20)
        cleanup.callback(device.close)
        device.load(code)
        noop = code.kernels["noop"]
        descriptor = device.code_off + noop.kd_offset
        # kernel_code_entry_byte_offset is signed and relative to the descriptor.
        entry = descriptor + device.get(descriptor + 16, "<q")
        device.put(entry, "<I", 0xBFFF0000)  # Invalid gfx1250 instruction.
        device.enqueue(noop, BENCH.WORKGROUP, b"")
        device.posted_doorbells = True
        device.kick()

        # A disconnect or SIGTERM here would mask a stuck serving loop.
        try:
            status = server.process.wait(timeout=10)
        except subprocess.TimeoutExpired as error:
            raise RuntimeError(
                f"Connected server did not exit after a decode failure\n{server.log.read_text()}"
            ) from error
        log = server.log.read_text()
        if status != 1 or not any(
            "simulation engine stopped while serving" in line
            and "could not decode instruction" in line
            and "bfff0000" in line.lower()
            for line in log.splitlines()
        ):
            raise RuntimeError(
                f"Expected engine decode failure, got server exit {status}\n{log}"
            )


if __name__ == "__main__":
    main()
