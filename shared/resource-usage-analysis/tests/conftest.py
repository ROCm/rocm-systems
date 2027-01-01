###############################################################################
# Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT
###############################################################################
"""Shared helpers for the resource-usage-analysis tests.

Run from shared/resource-usage-analysis/ (see README.md, "Development"):
    python3 -m pytest
"""

from __future__ import annotations

import csv
import os
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parent.parent
FIXTURES = Path(__file__).resolve().parent / "fixtures"

# The tools import each other as top-level modules.
sys.path.insert(0, str(TOOLS))

import resource_usage_to_csv  # noqa: E402


def llvm_tool(name: str) -> str | None:
    """A ROCm LLVM tool, found as the tools find it, or None."""
    return resource_usage_to_csv.find_llvm_tool(name)


def run_tool(script: str, *args: str | Path) -> subprocess.CompletedProcess[str]:
    """Run one of the tools as a script, the way resource_usage_compare.sh
    does, and return the finished process, its stdout/stderr as text: UTF-8,
    as the tools write it, every byte and '\\r' kept (text=True would turn
    each '\\r' into '\\n'). A text argument goes in UTF-8, as the tools take
    it, whatever locale the tests run in; a Path as the file system has it."""
    p = subprocess.run(
        [sys.executable, str(TOOLS / script), *map(_argument, args)],
        capture_output=True,
        check=False,
    )
    return subprocess.CompletedProcess(
        p.args,
        p.returncode,
        p.stdout.decode("utf-8", errors="surrogateescape"),
        p.stderr.decode("utf-8", errors="surrogateescape"),
    )


def _argument(arg: str | Path) -> bytes:
    if isinstance(arg, Path):
        return os.fsencode(arg)
    return arg.encode("utf-8", errors="surrogateescape")


def read_csv(path: Path) -> list[dict[str, str]]:
    with open(path, encoding="utf-8", errors="surrogateescape", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict[str, str]]) -> Path:
    """Rows -> a CSV with resource_usage_to_csv.py's columns ("" for any
    column a row doesn't set), as the tools write it (U+DCXX is the byte XX)."""
    fields = resource_usage_to_csv.FIELDS
    with open(path, "w", encoding="utf-8", errors="surrogateescape", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in fields})
    return path


def non_utf8_env() -> dict[str, str]:
    """The environment with a locale whose encoding is not UTF-8 (ISO 8859),
    for a test that the tools do not depend on it; skips without one. Without
    PYTHONUTF8 and PYTHONIOENCODING, which would override the locale."""
    return _locale_env(lambda n: ".iso8859" in n, "an ISO 8859")


def utf8_env() -> dict[str, str]:
    """non_utf8_env() with a UTF-8 locale (not C or POSIX), whatever the
    tests run in."""
    return _locale_env(lambda n: n.endswith((".utf8", ".utf-8")), "a UTF-8")


def _locale_env(wanted: Callable[[str], bool], what: str) -> dict[str, str]:
    if not shutil.which("locale"):
        pytest.skip("no `locale` to list the locales")
    p = subprocess.run(["locale", "-a"], capture_output=True, text=True, check=False)
    loc = next((n for n in p.stdout.split() if wanted(n.lower())), None)
    if loc is None:
        pytest.skip(f"no {what} locale installed")
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("PYTHONUTF8", "PYTHONIOENCODING")
    }
    env["LC_ALL"] = loc
    return env


# The tests that compile with ROCm clang.
needs_rocm = pytest.mark.skipif(
    not all(
        llvm_tool(t)
        for t in ("clang++", "ld.lld", "llvm-as", "llvm-dis", "llvm-objdump")
    ),
    reason="needs ROCm LLVM tools (set ROCM_PATH)",
)


@pytest.fixture(scope="module")
def sample_bitcode(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """sample.hip as device bitcode; skips when the clang++ found is not a
    ROCm one (e.g. a distribution clang without the HIP headers)."""
    clang = llvm_tool("clang++")
    assert clang is not None
    out = tmp_path_factory.mktemp("bc") / "sample.bc"
    p = subprocess.run(
        [
            clang,
            *("-x", "hip", "-fgpu-rdc", "--offload-device-only"),
            *("--offload-arch=gfx950", "-O3", "-gline-tables-only"),
            *("-c", "-emit-llvm", str(FIXTURES / "sample.hip"), "-o", str(out)),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if p.returncode != 0:
        pytest.skip(f"{clang} cannot compile HIP for gfx950: {p.stderr[-500:]}")
    return out


@pytest.fixture(scope="module")
def rocm_clang(sample_bitcode: Path) -> str:
    """The clang++ the tools use, which sample_bitcode found to be a ROCm one."""
    clang = llvm_tool("clang++")
    assert clang is not None
    return clang


def compile_ir(clang: str, tmp_path: Path, ir: str, *args: str) -> Path:
    """ir, compiled for gfx950 with args (e.g. -c, -S, -emit-llvm) -> the
    output."""
    ll, out = tmp_path / "in.ll", tmp_path / "out"
    ll.write_text(ir, encoding="utf-8")
    subprocess.run(
        [clang, "-x", "ir", "--target=amdgcn-amd-amdhsa", "-mcpu=gfx950"]
        + [*args, str(ll), "-o", str(out)],
        check=True,
        capture_output=True,
    )
    return out
