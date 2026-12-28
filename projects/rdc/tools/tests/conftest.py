# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT
"""Shared fixtures of the DME sync tooling tests (run from any directory with pytest)."""

from __future__ import annotations

import functools
import os
import re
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


# On CI (pr-check) nothing may skip: a missing tool must fail the job, not hide tests.
ON_CI = os.environ.get("CI") == "true"
needs_build = pytest.mark.skipif(
    not can_build_tests() and not ON_CI, reason="needs g++, gtest and libcap-dev"
)


def fmt_bin() -> Path | None:
    p = os.environ.get("FMT_BIN")
    return Path(p) if p and (Path(p) / "clang-format").exists() else None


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


NO_GH = "tests may not run the real gh; use the fake_gh fixture of test_publish.py"


@pytest.fixture(scope="session", autouse=True)
def no_real_gh(tmp_path_factory):
    """Keeps every test off GitHub: the gh first on PATH fails, and any other gh finds no
    token and an empty login. A test that reaches gh without fake_gh then fails, rather than
    acting with the login of the developer who runs it."""
    bin_dir = tmp_path_factory.mktemp("no_gh")
    gh = bin_dir / "gh"
    gh.write_text(f"#!/bin/sh\necho '{NO_GH}' >&2\nexit 4\n")
    gh.chmod(0o755)
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
        mp.setenv("GH_CONFIG_DIR", str(tmp_path_factory.mktemp("no_gh_config")))
        for name in ("GH_TOKEN", "GITHUB_TOKEN", "GH_ENTERPRISE_TOKEN", "GITHUB_ENTERPRISE_TOKEN"):
            mp.delenv(name, raising=False)
        yield


ANCHOR_HINT = (
    "A test of the DME sync tooling edits this file at that text; if an RDC change moved the "
    "text, update the anchor in projects/rdc/tools/tests."
)


def edit(root: Path, rel: str, old: str, new: str, count: int = 1) -> None:
    """Replaces old with new in root/rel. If old is not there as written, the one text that
    differs from it only in the widths of its runs of spaces and tabs (as when clang-format
    realigns comments) stands in for it, and also for the old that starts or ends new (text
    added after or before the anchor); any other copy of old in new stays as written. Then a
    new that holds old only inside it is refused."""
    p = root / rel
    text = p.read_text()
    if old not in text:
        pattern = r"[ \t]+".join(re.escape(part) for part in re.split(r"[ \t]+", old))
        forms = set(re.findall(pattern, text))
        assert forms, f"{rel}: anchor not found: {old[:80]!r}. {ANCHOR_HINT}"
        assert len(forms) == 1, f"{rel}: anchor matches {len(forms)} texts: {old[:80]!r}"
        (form,) = forms
        if new.startswith(old):
            new = form + new[len(old) :]
        elif new.endswith(old):
            new = new[: len(new) - len(old)] + form
        else:
            assert old not in new, f"{rel}: the anchor is inside the new text: {old[:80]!r}"
        old = form
    p.write_text(text.replace(old, new, count))


__all__ = ["REPO", "TOOLS", "ON_CI", "S2Case", "c", "edit", "needs_build", "fmt_bin"]
