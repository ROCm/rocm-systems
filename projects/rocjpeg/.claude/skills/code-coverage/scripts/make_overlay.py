#!/usr/bin/env python3
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Symlink-mirror a ROCm install into an overlay prefix, leaving out every rocDecode/rocJPEG path.

Directories become real directories and files become symlinks, so `cmake --install --prefix <overlay>`
writes real files next to the links and never writes through into the system ROCm install.
Usage: make_overlay.py <rocm_root> <overlay>
"""

import os
import re
import sys

SKIP = re.compile(r"rocdecode|rocjpeg", re.I)


def main(src, dst):
    if os.path.exists(dst):
        sys.exit(f"{dst} already exists")
    n = 0
    for root, dirs, files in os.walk(src):
        rel = os.path.relpath(root, src)
        out = os.path.join(dst, rel) if rel != "." else dst
        os.makedirs(out, exist_ok=True)
        keep = []
        for d in dirs:
            p = os.path.join(root, d)
            if SKIP.search(d):
                continue
            if os.path.islink(p):
                os.symlink(os.readlink(p), os.path.join(out, d))
            else:
                keep.append(d)
        dirs[:] = keep
        for f in files:
            if SKIP.search(f):
                continue
            p = os.path.join(root, f)
            os.symlink(os.readlink(p) if os.path.islink(p) else p, os.path.join(out, f))
            n += 1
    print(f"overlay {dst}: {n} file links")


if __name__ == "__main__":
    main(*sys.argv[1:3])
