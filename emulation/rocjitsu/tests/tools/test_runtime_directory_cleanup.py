# Copyright (c) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

import os
from pathlib import Path
import subprocess
import sys
import tempfile


def exit_with_open_kfd(status):
    os.open("/dev/kfd", os.O_RDWR)
    root = Path("runtime").absolute()
    trees = [*root.glob("rocjitsu_topology_*"), *root.glob("rocjitsu_drm_*")]
    assert len(trees) == 2 and all(path.is_dir() for path in trees), trees

    # The child inherits the interposer state and exits while the owner is alive.
    pid = os.fork()
    if pid == 0:
        sys.exit(0)
    assert os.waitpid(pid, 0) == (pid, 0)
    assert all(path.is_dir() for path in trees), trees

    # The original runtime directory was relative to the launch directory.
    os.chdir("/")
    sys.exit(status)


def main():
    launcher, config = (Path(arg).resolve() for arg in sys.argv[1:])
    script = Path(__file__).resolve()
    for status in (0, 23):
        with tempfile.TemporaryDirectory(prefix="rj-cleanup-") as directory:
            root = Path(directory)
            (root / "runtime").mkdir()
            marker = root / "runtime" / "keep.txt"
            marker.write_text("unrelated", encoding="utf-8")
            result = subprocess.run(
                [
                    launcher,
                    "--config",
                    config,
                    "--cpu-thread-budget",
                    "2",
                    "--",
                    sys.executable,
                    script,
                    "--child",
                    str(status),
                ],
                cwd=root,
                env={**os.environ, "ROCJITSU_RUNTIME_DIR": "runtime"},
                check=False,
            )
            assert result.returncode == status, result
            remaining = sorted((root / "runtime").glob("rocjitsu_*"))
            assert not remaining, remaining
            assert marker.read_text(encoding="utf-8") == "unrelated"


if __name__ == "__main__":
    if sys.argv[1] == "--child":
        exit_with_open_kfd(int(sys.argv[2]))
    main()
