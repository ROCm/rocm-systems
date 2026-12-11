#!/usr/bin/env python3
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Check hardware digests during the existing Guitar Hero corpus runs."""

import hashlib
import os
from pathlib import Path
import subprocess
import sys


# SHA-256 of the complete native --dump-digests stdout, including all three
# seeds. For these cases the native streams were identical for 1 and 7 groups.
HARDWARE_DIGESTS = {
    "gfx942": {
        "guitar_hero_cdna3": "8c413f07ea98fde386fde2772cdaa43945d7c66eb3fbd411763ecd481802af89",
    },
    "gfx950": {
        "guitar_hero_cdna4": "794ad4f128c669b078cb16c84e0076f71144e46a2fab7fdb1b4ea0562979af5a",
    },
    "gfx1100": {
        "guitar_hero_rdna3": "57e37ede81a19d4e3890fa12797272a1777ffea1afa4f7558b99a40085b4961d",
        "guitar_hero_rdna3_wave64": "a13959ee5c83337209b137796d7f14118c823fdf046d92e9c7c79c75077b8eaa",
    },
    "gfx1201": {
        "guitar_hero": "bacfdff078467f7a4bf9d972cfd2b54a73d1ec63598133bd4736255d9124acbd",
        "guitar_hero_wave64": "e74f6cafc160c141e16262c9c77e6ef5b8eca7d934b41625b976b4115aee8546",
    },
}

GROUPS = ("1", "7")


def capture_path(directory: Path, case: str, groups: str) -> Path:
    return directory / f"{case}-groups-{groups}.digests"


def main(target: str, artifact_directory: str, *launcher: str) -> int:
    expected = HARDWARE_DIGESTS.get(target, {})
    directory = Path(artifact_directory)

    if not launcher:
        # Pytest can pass when a case has been removed or skipped. Require a
        # capture for every case in the first pass, even if pytest passed.
        missing = [
            capture_path(directory, case, groups)
            for case in expected
            for groups in GROUPS
            if not capture_path(directory, case, groups).is_file()
        ]
        for path in missing:
            print(f"Missing Guitar Hero digest capture: {path}", file=sys.stderr)
        return int(bool(missing))

    separator = launcher.index("--")
    case = Path(launcher[separator + 1]).name
    if case not in expected:
        os.execvp(launcher[0], launcher)

    test_args = launcher[separator + 2 :]
    if len(test_args) != 2 or test_args[0] != "--groups" or test_args[1] not in GROUPS:
        print(f"Unexpected Guitar Hero runner arguments: {test_args}", file=sys.stderr)
        return 1

    path = capture_path(directory, case, test_args[1])
    command = (*launcher[:separator], "--bit-exact", *launcher[separator:], "--dump-digests")
    with path.open("xb") as output:
        result = subprocess.run(
            command,
            stdout=output,
            check=False,
            env={**os.environ, "HSA_ENABLE_DXG_DETECTION": "0"},
        )
    if result.returncode:
        return result.returncode if result.returncode > 0 else 128 - result.returncode

    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != expected[case]:
        print(
            f"Guitar Hero digest mismatch for {target} {case} with {test_args[1]} workgroups.\n"
            f"Expected {expected[case]}, got {actual}. See {path}.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
