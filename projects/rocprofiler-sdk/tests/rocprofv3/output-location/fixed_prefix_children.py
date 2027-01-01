# SPDX-License-Identifier: MIT
import sqlite3
import subprocess
import sys
import tempfile
from pathlib import Path


def launch_workers(binary):
    for _ in range(2):
        subprocess.run([binary, "1", "1"], check=True)


def check_children(profiler, binary, prefix):
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(
            [
                profiler,
                "--kernel-trace",
                "-d",
                tmp,
                "-o",
                prefix,
                "--",
                sys.executable,
                __file__,
                binary,
            ],
            check=True,
        )
        pids = set()
        for path in Path(tmp).glob("*.db"):
            with sqlite3.connect(path) as db:
                pids.update(
                    pid for (pid,) in db.execute("select distinct pid from kernels")
                )
        if len(pids) != 2:
            raise AssertionError(f"Expected kernels from both workers, found PIDs {pids}")


if __name__ == "__main__":
    if len(sys.argv) == 2:
        launch_workers(sys.argv[1])
    else:
        for prefix in ("run", "run_%hostname%", "run_%pid%"):
            check_children(*sys.argv[1:], prefix)
