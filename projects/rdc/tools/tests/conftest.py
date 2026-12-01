# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT
"""Shared fixtures of the DME sync tooling tests (run from any directory with pytest)."""

from __future__ import annotations

import functools
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parents[1]
REPO = TOOLS.parents[2]
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(TOOLS / "tests"))

import s2  # noqa: E402

from dme_sync import common as c  # noqa: E402
from dme_sync import gates, runner  # noqa: E402


@functools.lru_cache(maxsize=None)
def can_build_tests() -> bool:
    """g++, gtest and libcap are there (the G7/G10 compile and test steps need them)."""
    if shutil.which("g++") is None or shutil.which("nm") is None:
        return False
    with tempfile.TemporaryDirectory() as d:
        src = Path(d) / "t.cc"
        src.write_text("#include <gtest/gtest.h>\n#include <sys/capability.h>\nTEST(A, B) {}\n")
        p = subprocess.run(
            ["g++", "-std=c++17", str(src), "-o", str(Path(d) / "t"), "-lgtest_main", "-lgtest"]
            + ["-lpthread", "-lcap"],
            capture_output=True,
            check=False,
        )
        return p.returncode == 0


def has_rocm_headers() -> bool:
    return Path("/opt/rocm/include/rocprofiler-sdk").is_dir()


needs_build = pytest.mark.skipif(not can_build_tests(), reason="needs g++, gtest and libcap-dev")


def fmt_bin() -> Path | None:
    p = os.environ.get("FMT_BIN")
    return Path(p) if p and (Path(p) / "clang-format").exists() else None


def dme_dir() -> Path | None:
    p = os.environ.get("DME_DIR")
    return Path(p) if p and Path(p).is_dir() else None


class S2Case:
    """A sandbox base without one field and the restored head (what a good agent writes)."""

    def __init__(self, slug: str, root: Path):
        self.slug = slug
        self.field = s2.FIELDS[slug]
        self.base, self.head, self.scratch = root / "base", root / "head", root / "scratch"
        self.scratch.mkdir(parents=True, exist_ok=True)
        if not self.base.exists():
            s2.copy_tree(REPO, self.base)
            s2.remove_field(self.base, slug)
        self.agent = s2.restore_field(REPO, self.base, self.head, slug)

    def fresh_head(self, root: Path) -> Path:
        """A writable copy of the head for a mutation."""
        dst = root / "head"
        if dst.exists():
            shutil.rmtree(dst)
        s2.copy_tree(self.head, dst)
        return dst

    def ctx(self, head: Path | None = None, summary: dict | None = None, run: bool = False):
        head = head or self.head
        r = (
            runner.Runner(self.base, head, Path(tempfile.mkdtemp(dir=self.scratch)))
            if run
            else None
        )
        return gates.Ctx(
            base=self.base,
            head=head,
            handled=[self.field["dme"]],
            explicit=True,
            summary=summary if summary is not None else self.agent,
            runner=r,
        )


@pytest.fixture(scope="session")
def s2_cases(tmp_path_factory):
    cache: dict[str, S2Case] = {}

    def get(slug: str) -> S2Case:
        if slug not in cache:
            cache[slug] = S2Case(slug, tmp_path_factory.mktemp(f"s2-{slug}"))
        return cache[slug]

    return get


def edit(root: Path, rel: str, old: str, new: str, count: int = 1) -> None:
    p = root / rel
    text = p.read_text()
    assert text.count(old) >= 1, f"{rel}: anchor not found: {old[:80]!r}"
    p.write_text(text.replace(old, new, count))


__all__ = ["REPO", "TOOLS", "S2Case", "c", "edit", "needs_build", "fmt_bin", "dme_dir"]
