# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT
"""The workflow's own rules, the npm lockfile and the formatter pins."""

from __future__ import annotations

import json
import re

import pytest
from conftest import REPO, TOOLS

yaml = pytest.importorskip("yaml")

WORKFLOW = REPO / ".github/workflows/rdc-dme-sync-check.yml"
TEXT = WORKFLOW.read_text()
DATA = yaml.safe_load(TEXT)
ON = DATA.get("on", DATA.get(True))  # PyYAML reads the key `on` as True
JOBS = DATA["jobs"]


def steps():
    for job_name, job in JOBS.items():
        for step in job.get("steps", []):
            yield job_name, step


def test_triggers():
    assert set(ON) == {"schedule", "workflow_dispatch", "pull_request"}
    for banned in ("pull_request_target", "workflow_run", "push", "issue_comment"):
        assert banned not in ON


def test_permissions_are_empty_at_the_top_and_declared_per_job():
    assert DATA["permissions"] == {}
    for name, job in JOBS.items():
        assert "permissions" in job, name
    assert JOBS["agent"]["permissions"] == {}


def test_no_expressions_in_run_scripts():
    for job, step in steps():
        assert "${{" not in step.get("run", ""), f"{job}: {step.get('name')}"


def test_actions_are_pinned_by_commit():
    for _job, step in steps():
        if "uses" in step:
            assert re.fullmatch(r"[\w.-]+/[\w.-]+@[0-9a-f]{40}", step["uses"]), step["uses"]


def test_secret_use():
    for banned in ("secrets: inherit", "toJSON(secrets)", "secrets["):
        assert banned not in TEXT
    holders = [
        (j, s.get("name")) for j, s in steps() if "secrets.LSTT_GITHUB_AGENTS" in json.dumps(s)
    ]
    assert holders == [("agent", "Start the gateway proxy")]
    assert TEXT.count("secrets.LSTT_GITHUB_AGENTS") == 1
    app = [
        (j, s.get("name"))
        for j, s in steps()
        if "APP_PRIVATE_KEY" in json.dumps(s) or "APP_ID" in json.dumps(s)
    ]
    assert app == [("publish", "Mint the PR token")]
    token_users = [s.get("name") for _, s in steps() if "steps.app.outputs.token" in json.dumps(s)]
    assert token_users == ["Open the draft PR"]


def test_the_agent_job_runs_in_a_container_with_a_time_limit():
    agent = JOBS["agent"]
    assert "container" in agent and agent["timeout-minutes"] <= 170
    assert agent["concurrency"]["cancel-in-progress"] is False
    assert "options" not in str(agent["container"])


def test_no_auto_merge_or_review_anywhere():
    texts = [TEXT] + [p.read_text() for p in TOOLS.rglob("*.py") if "tests" not in p.parts]
    for t in texts:
        for banned in (
            "gh pr review",
            "gh pr merge",
            "gh pr ready",
            "/reviews",
            "enablePullRequestAutoMerge",
        ):
            assert banned not in t
        assert not re.search(r"\s--auto\b", t)
    assert "--allow-local-upstream" not in TEXT


def test_lockfile_is_integrity_pinned_to_the_npm_registry():
    pkg = json.loads((TOOLS / "agent/package.json").read_text())
    lock = json.loads((TOOLS / "agent/package-lock.json").read_text())
    pinned = pkg["dependencies"]["@anthropic-ai/claude-code"]
    assert re.fullmatch(r"\d+\.\d+\.\d+", pinned)
    packages = {k: v for k, v in lock["packages"].items() if k}
    assert packages["node_modules/@anthropic-ai/claude-code"]["version"] == pinned
    for name, meta in packages.items():
        assert meta.get("integrity", "").startswith("sha512-"), name
        assert meta.get("resolved", "").startswith("https://registry.npmjs.org/"), name


def test_formatter_pins_match_pre_commit_and_carry_hashes():
    hooks = yaml.safe_load((REPO / "projects/rdc/.pre-commit-config.yaml").read_text())
    revs = {r["repo"].rsplit("/", 1)[-1]: r["rev"].lstrip("v") for r in hooks["repos"]}
    want = {
        "clang-format": revs["mirrors-clang-format"],
        "ruff": revs["ruff-pre-commit"],
        "codespell": revs["codespell"],
    }
    req = (TOOLS / "agent/requirements-format.txt").read_text()
    got = dict(re.findall(r"^([a-z-]+)==(\S+) \\$", req, re.M))
    assert got == want
    assert len(re.findall(r"--hash=sha256:[0-9a-f]{64}", req)) >= len(want)
