# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT
"""Agent-job helpers that run without root: safe read-back, the agent tree, decisions, packaging."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from conftest import c

from dme_sync import driver, sandbox

REL = "projects/rdc/include/rdc/rdc.h"


def test_read_back_refuses_links_and_odd_files(tmp_path):
    root = tmp_path / "t"
    (root / "projects/rdc/include/rdc").mkdir(parents=True)
    target = tmp_path / "secret"
    target.write_text("s")
    (root / REL).symlink_to(target)
    with pytest.raises(OSError):
        sandbox.read_back(root, REL)
    (root / REL).unlink()
    (root / REL).write_text("ok")
    os.link(root / REL, tmp_path / "hard")
    with pytest.raises(c.StepError):
        sandbox.read_back(root, REL)
    (tmp_path / "hard").unlink()
    assert sandbox.read_back(root, REL) == b"ok"
    os.rename(root / "projects/rdc/include", tmp_path / "inc")
    (root / "projects/rdc/include").symlink_to(tmp_path / "inc")
    with pytest.raises(OSError):
        sandbox.read_back(root, REL)


def test_agent_tree_drops_links_and_agent_config(tmp_path):
    canon = tmp_path / "canon"
    (canon / "projects/rdc/.claude").mkdir(parents=True)
    (canon / "projects/rdc/.claude/settings.json").write_text("{}")
    (canon / "projects/rdc/a.txt").write_text("a")
    (canon / "projects/rdc/link").symlink_to("/etc/passwd")
    tree = tmp_path / "tree"
    sandbox.make_agent_tree(canon, tree, os.getuid())
    assert (tree / "projects/rdc/a.txt").read_text() == "a"
    assert (
        not (tree / "projects/rdc/link").exists() and not (tree / "projects/rdc/link").is_symlink()
    )
    assert not (tree / "projects/rdc/.claude").exists()
    (canon / "projects/rdc/.env").write_text("X=1")
    with pytest.raises(c.StepError):
        sandbox.make_agent_tree(canon, tree, os.getuid())


def test_clean_decisions_keeps_only_well_formed_values():
    raw = {
        "metrics": [
            {
                "dme": "GPU_A",
                "decision": "implement",
                "rdc_field": "RDC_FI_GPU_A; rm -rf /",
                "reference_field": "RDC_FI_POWER_USAGE",
                "source": {"kind": "shell", "api_or_counter": "amdsmi_get_x"},
                "units": {"dme": "W\n<b>", "rdc": "uW"},
                "evidence": "see https://x.example\n@user",
                "test": "GpuAIsRead",
            },
            "not a dict",
        ]
    }
    (d,) = driver.clean_decisions(raw)
    assert d["rdc_field"] is None and d["source"]["kind"] is None
    assert d["source"]["api_or_counter"] == "amdsmi_get_x" and d["test"] == "GpuAIsRead"
    assert "\n" not in d["units"]["dme"] and "<" not in d["units"]["dme"]
    assert "://" not in d["evidence"] and "@" not in d["evidence"]


def summary(**kw):
    s = {
        "outcome": "pr",
        "held": False,
        "dry_run": True,
        "base_ref": "develop",
        "base_sha": "0123456789abcdef0123456789abcdef01234567",
        "dme_sha": "fedcba9876543210fedcba9876543210fedcba98",
        "handled": ["GPU_A"],
        "drift16": c.drift16(["GPU_A"]),
        "decisions": [],
        "gates": {},
        "notes": [],
    }
    s.update(kw)
    return s


def layout_with_trees(tmp_path: Path, head_text: str) -> driver.Layout:
    layout = driver.Layout(tmp_path / "run")
    for side, text in (("base", "a\n"), ("canon", head_text)):
        for rel in c.ALLOWED:
            p = getattr(layout, side) / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(text if rel == REL else "x\n")
    return layout


def test_package_names_the_artifact_after_the_patch(tmp_path):
    layout = layout_with_trees(tmp_path, "a\nb\n")
    s = summary()
    name, out = driver.package(layout, s, "123", "2")
    digest = (out / "patch.sha256").read_text().strip()
    assert name == f"rdc-dme-sync-123-2-{digest[:16]}" and s["patch_sha16"] == digest[:16]
    assert c.sha256_bytes((out / "patch.diff").read_bytes()) == digest
    assert json.loads((out / "summary.json").read_text())["outcome"] == "pr"


def test_package_drops_a_patch_the_secret_scan_matches(tmp_path):
    layout = layout_with_trees(tmp_path, "a\n" + "ab12" * 8 + "\n")
    s = summary()
    name, out = driver.package(layout, s, "123", "1")
    assert name == "rdc-dme-sync-123-1-nopatch" and s["outcome"] == "gates_failed"
    assert not (out / "patch.diff").exists()


def test_package_without_a_patch(tmp_path):
    layout = layout_with_trees(tmp_path, "a\n")
    name, out = driver.package(layout, summary(outcome="gateway_error"), "9", "1")
    assert name == "rdc-dme-sync-9-1-nopatch" and sorted(p.name for p in out.iterdir()) == [
        "summary.json"
    ]
