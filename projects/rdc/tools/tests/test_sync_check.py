# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT
"""The sync check's removed-metric rule and the PR check (drift a PR introduces)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from conftest import REPO, TOOLS

CLI = TOOLS / "dme_rdc_sync_agent.py"
CHECK = TOOLS / "dme_rdc_metric_sync_check.py"
HEADER = "projects/rdc/include/rdc/rdc.h"
MAPPING = "projects/rdc/tools/dme_rdc_metric_mapping.json"


def dme(tmp_path: Path, names: list[str]) -> Path:
    d = tmp_path / "dme"
    (d / "pkg").mkdir(parents=True)
    rows = "\n".join(f"\tGPUMetricField_{n} GPUMetricField = {i}" for i, n in enumerate(names))
    (d / "pkg/exporterconfig.pb.go").write_text(f"package x\n\nconst (\n{rows}\n)\n")
    return d


def tree(tmp_path: Path, name: str, rows: list[dict]) -> Path:
    root = tmp_path / name
    (root / HEADER).parent.mkdir(parents=True)
    (root / MAPPING).parent.mkdir(parents=True)
    (root / HEADER).write_text((REPO / HEADER).read_text())
    (root / MAPPING).write_text(json.dumps({"_description": "x", "mappings": rows}, indent=2))
    return root


def row(dme_name, status="mapped", rdc="RDC_FI_GPU_TEMP", **kw):
    r = {"dme": dme_name, "rdc": rdc if status == "mapped" else None, "status": status}
    r.update(kw)
    return r


def sync_check(root: Path, dme_dir: Path, out: Path) -> int:
    return subprocess.run(
        [
            sys.executable,
            str(CHECK),
            "--rdc-header",
            str(root / HEADER),
            "--mapping",
            str(root / MAPPING),
        ]
        + ["--dme-path", str(dme_dir), "--output", str(out)],
        capture_output=True,
        text=True,
        check=False,
    ).returncode


def test_sync_check_reports_mapped_metrics_dme_dropped(tmp_path):
    d = dme(tmp_path, ["GPU_A"])
    root = tree(tmp_path, "t", [row("GPU_A"), row("GPU_GONE")])
    out = tmp_path / "r.json"
    assert sync_check(root, d, out) == 1
    assert json.loads(out.read_text())["removed_dme_metrics"] == ["GPU_GONE"]
    root = tree(tmp_path, "u", [row("GPU_A")])
    assert sync_check(root, d, tmp_path / "s.json") == 0


def test_the_repository_mapping_passes_against_its_dme_names(tmp_path):
    rows = json.loads((REPO / MAPPING).read_text())["mappings"]
    d = dme(tmp_path, [r["dme"] for r in rows])
    out = tmp_path / "r.json"
    assert sync_check(REPO, d, out) == 0
    rep = json.loads(out.read_text())
    assert rep["removed_dme_metrics"] == [] and rep["unmapped_dme_metrics"] == []
    assert rep["stale_mappings"] == []


def pr_check(tmp_path, base_rows, head_rows, dme_names):
    d = dme(tmp_path, dme_names)
    base, head = tree(tmp_path, "base", base_rows), tree(tmp_path, "head", head_rows)
    if head_rows is None:
        (head / MAPPING).write_text("{not json")
    p = subprocess.run(
        [sys.executable, str(CLI), "pr-check", "--base", str(base), "--head", str(head)]
        + ["--dme", str(d), "--sync-check", str(CHECK)],
        capture_output=True,
        text=True,
        env={"PATH": "/usr/bin:/bin"},
        check=False,
    )
    return p.returncode, p.stdout


def test_pr_check_ignores_drift_the_base_already_has(tmp_path):
    rc, out = pr_check(tmp_path, [row("GPU_A")], [row("GPU_A")], ["GPU_A", "GPU_NEW"])
    assert rc == 0, out
    assert "unmapped_dme_metrics 1" in out


def test_pr_check_fails_on_drift_the_pr_introduces(tmp_path):
    rc, out = pr_check(tmp_path, [row("GPU_A"), row("GPU_B")], [row("GPU_A")], ["GPU_A", "GPU_B"])
    assert rc == 1 and "GPU_B" in out
    rc, out = pr_check(tmp_path / "2", [row("GPU_A")], [row("GPU_A"), row("GPU_X")], ["GPU_A"])
    assert rc == 1 and "removed_dme_metrics: GPU_X" in out


def test_pr_check_fails_on_errors_that_name_no_metric(tmp_path):
    rc, out = pr_check(tmp_path, [row("GPU_A")], [row("GPU_A"), row("GPU_A")], ["GPU_A"])
    assert rc == 1 and "repeats" in out
    rc, out = pr_check(tmp_path / "2", [row("GPU_A")], [row("GPU_A", status="maybe")], ["GPU_A"])
    assert rc == 1 and "invalid status" in out
    rc, out = pr_check(tmp_path / "3", [row("GPU_A")], None, ["GPU_A"])
    assert rc == 1 and "not JSON" in out


def test_pr_check_prints_odd_names_by_count_only(tmp_path):
    rc, out = pr_check(tmp_path, [row("GPU_A")], [row("GPU_A"), row("GPU_$(x)")], ["GPU_A"])
    assert rc == 1 and "$(x)" not in out and "other names" in out


def test_sync_check_refuses_a_dme_tree_without_metrics(tmp_path):
    root = tree(tmp_path, "t", [row("GPU_A")])
    empty = tmp_path / "empty"
    (empty / "pkg").mkdir(parents=True)
    out = tmp_path / "r.json"
    assert sync_check(root, empty, out) == 2 and not out.exists()
