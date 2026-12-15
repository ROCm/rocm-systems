# Copyright (c) 2026 - present Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Helpers every step relies on: sanitizer, secret scan, outputs, markers, JSON extraction."""

from __future__ import annotations

import pytest
from conftest import c


def test_sanitize_keeps_a_neutral_one_line_subset():
    s = c.sanitize("see https://evil.example/x and www.x.y\n@someone <b>`rm`</b> #1 [x](y)", 200)
    assert "://" not in s and "www." not in s
    assert "\n" not in s
    for ch in "@<>`#[]":
        assert ch not in s
    assert len(c.sanitize("a" * 1000, 50)) <= 50


def test_secret_scan_positive_controls():
    assert c.secret_hits("x " + "ab12" * 8 + " y") == 1  # 32 hex characters
    assert c.secret_hits("header Ocp-Apim-Subscription-Key: v") >= 1
    assert c.secret_hits("key sk-ant-api03-xyz") == 1
    assert c.secret_hits("uses LSTT_GITHUB_AGENTS") == 1
    assert c.secret_hits("plain text, deadbeef, 0123456789abcdef") == 0


def test_secret_scan_allows_only_the_named_commit_ids():
    sha = "0123456789abcdef0123456789abcdef01234567"
    other = "fedcba9876543210fedcba9876543210fedcba98"
    assert c.secret_hits(f"base {sha}") == 1
    assert c.secret_hits(f"base {sha}", allow=(sha,)) == 0
    assert c.secret_hits(f"base {sha} and {other}", allow=(sha,)) == 1
    assert c.secret_hits("x" + "a" * 64, allow=("a" * 64,)) == 1  # not a 40-hex id: not allowed


def test_emit_writes_checked_outputs(tmp_path, monkeypatch):
    out = tmp_path / "out"
    monkeypatch.setenv("GITHUB_OUTPUT", str(out))
    c.emit("held", "true")
    c.emit("base_ref", "users/x/rdc-dme-sync-sandbox-a1")
    c.emit("metrics", "GPU_A,PCIE_B")
    assert (
        out.read_text()
        == "held=true\nbase_ref=users/x/rdc-dme-sync-sandbox-a1\nmetrics=GPU_A,PCIE_B\n"
    )


@pytest.mark.parametrize(
    "name,value",
    [
        ("held", "true\nx=y"),
        ("held", "true\n"),
        ("held", "yes"),
        ("base_ref", "main"),
        ("base_ref", "users/x/other"),
        ("metrics", "GPU_A,gpu_b"),
        ("metrics", ",".join(f"GPU_{i}" for i in range(9))),
        ("branch", "automation/rdc-dme-sync-1; rm"),
        ("not_an_output", "x"),
    ],
)
def test_emit_refuses_values_outside_their_pattern(name, value, tmp_path, monkeypatch):
    monkeypatch.setenv("GITHUB_OUTPUT", str(tmp_path / "out"))
    with pytest.raises(c.StepError):
        c.emit(name, value)
    assert not (tmp_path / "out").exists()


def test_reviewers_default_to_adam360x_and_dmitrii_galantsev():
    assert c.reviewers(None) == ["adam360x", "dmitrii-galantsev"]
    for blank in ("", " ", ","):
        assert c.reviewers(blank) == ["adam360x", "dmitrii-galantsev"]
    assert c.reviewers("alice, bob") == ["alice", "bob"]
    assert c.reviewers("a b,c d e f") == ["a", "b", "c", "d", "e"]


def test_drift16_and_markers():
    a = c.drift16(["GPU_B", "GPU_A"])
    assert a == c.drift16(["GPU_A", "GPU_B"]) and len(a) == 16
    assert a != c.drift16(["GPU_A"])
    m = c.parse_marker("text\n" + c.issue_marker(["GPU_A"], "develop", "held", "2026-12-01"))
    assert m == {
        "drift": c.drift16(["GPU_A"]),
        "base": "develop",
        "outcome": "held",
        "at": "2026-12-01",
    }
    m = c.parse_marker(c.pr_marker(["GPU_A"], "users/x/rdc-dme-sync-sandbox-s"))
    assert m["base"] == "users/x/rdc-dme-sync-sandbox-s" and m["outcome"] is None
    assert c.parse_marker("<!-- rdc-dme-sync drift=XYZ base=develop -->") is None


def test_extract_json_refuses_deep_nesting_as_a_step_error():
    with pytest.raises(c.StepError, match="nested too deeply"):
        c.extract_json('{"a": ' + "[" * 100000 + "]" * 100000 + "}")


def test_extract_json_from_the_final_message():
    assert c.extract_json('Done.\n```json\n{"metrics": [], "notes": ""}\n```') == {
        "metrics": [],
        "notes": "",
    }
    assert c.extract_json('{"metrics": [1]}') == {"metrics": [1]}
    with pytest.raises(c.StepError):
        c.extract_json("no json here")
