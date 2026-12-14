# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT
"""The workflow's own rules, the npm lockfile and the formatter pins."""

from __future__ import annotations

import json
import re

import yaml  # noqa: E402 - python3-yaml; the lint must never skip
from conftest import REPO, TOOLS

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


def test_the_target_is_checked_out_only_from_fixed_refs():
    target = [s for s in JOBS["check"]["steps"] if s.get("with", {}).get("path") == "target"]
    assert {s["with"]["ref"]: s["if"] for s in target} == {
        "develop": "steps.resolve.outputs.base_ref == 'develop'",
        "${{ github.sha }}": "steps.resolve.outputs.base_ref != 'develop'",
    }
    a, b = ({k: v for k, v in s["with"].items() if k != "ref"} for s in target)
    assert a == b
    for job, step in steps():
        if step.get("uses", "").startswith("actions/checkout@"):
            assert "steps." not in str(step.get("with", {}).get("ref", "")), job


def test_publish_knows_whether_the_agent_job_succeeded_in_this_attempt():
    prep = [s for s in JOBS["publish"]["steps"] if s.get("id") == "prep"]
    assert [s["env"].get("AGENT_RESULT") for s in prep] == ["${{ needs.agent.result }}"]


def test_the_publish_job_keeps_no_token_in_its_checkouts():
    for step in JOBS["publish"]["steps"]:
        if step.get("uses", "").startswith("actions/checkout@"):
            assert step["with"].get("persist-credentials") is False, step.get("name")


def test_publish_runs_git_without_the_github_tokens(monkeypatch):
    from dme_sync import publish

    monkeypatch.setenv("GH_TOKEN", "x")
    monkeypatch.setenv("GITHUB_TOKEN", "y")
    env = publish.git_env({"GIT_AUTHOR_NAME": "a"})
    assert "GH_TOKEN" not in env and "GITHUB_TOKEN" not in env and env["GIT_AUTHOR_NAME"] == "a"


def test_publish_runs_git_and_commit_without_the_github_tokens(monkeypatch, tmp_path):
    import subprocess

    from dme_sync import publish

    monkeypatch.setenv("GH_TOKEN", "x")
    monkeypatch.setenv("GITHUB_TOKEN", "y")
    envs = []

    def run(argv, **kw):
        envs.append(kw.get("env"))
        return subprocess.CompletedProcess(argv, 0, "", "")

    monkeypatch.setattr(publish.subprocess, "run", run)
    publish.git(tmp_path, "status")
    publish.commit(tmp_path, "title", "url")
    assert len(envs) == 2
    assert all(e is not None and not {"GH_TOKEN", "GITHUB_TOKEN"} & set(e) for e in envs)
    assert envs[1]["GIT_AUTHOR_NAME"] == "github-actions[bot]"


def test_the_push_credential_helper_reads_the_token_from_the_environment(tmp_path):
    import os
    import subprocess

    # The token is not on the command line: git asks the helper, which echoes GH_TOKEN.
    helpers = set(re.findall(r"-c '(credential\.helper=![^']*)'", TEXT))
    assert len(helpers) == 1 and TEXT.count("-c credential.helper= ") == 2
    (helper,) = helpers
    env = {
        "PATH": os.environ["PATH"],
        "HOME": str(tmp_path),
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_TERMINAL_PROMPT": "0",
        "GH_TOKEN": "tok-123",
    }
    p = subprocess.run(
        ["git", "-c", "credential.helper=", "-c", helper, "credential", "fill"],
        input="protocol=https\nhost=github.com\n\n",
        capture_output=True,
        text=True,
        env=env,
        timeout=30,
        check=True,
    )
    assert "username=x-access-token\n" in p.stdout and "password=tok-123\n" in p.stdout
    assert "tok-123" not in helper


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
    container = agent["container"]
    assert "@sha256:" in container["image"]
    assert container["options"] == "--memory=32g --memory-swap=32g --pids-limit=8192"


def test_the_cleanup_kills_both_sandbox_users():
    from dme_sync import sandbox

    script = "\n".join(step.get("run", "") for _, step in steps())
    killed = {int(u) for u in re.findall(r"pkill -9 -u (\d+)", script)}
    assert killed == {sandbox.AGENT_UID, sandbox.GATE_UID}


def test_the_self_test_walks_every_action_the_agent_job_runs():
    from dme_sync import sandbox

    used = {s["uses"].split("@")[0] for s in JOBS["agent"]["steps"] if "uses" in s}
    assert used == {f"actions/{a}" for a in sandbox.ACTIONS}


def test_the_plan_and_the_publish_read_the_same_auto_publish_variable():
    for job in ("check", "publish"):
        env = {
            **JOBS[job].get("env", {}),
            **{k: v for s in JOBS[job]["steps"] for k, v in (s.get("env") or {}).items()},
        }
        assert env.get("AUTO_PUBLISH") == "${{ vars.RDC_DME_SYNC_AUTO_PUBLISH }}", job


def test_the_workflow_matches_the_tools_constants():
    from dme_sync import common as c

    assert ON["workflow_dispatch"]["inputs"]["model"]["options"] == list(c.MODELS)
    assert f"--model {c.HAIKU}" in TEXT
    # The agent's container is RDC CI's.
    image = re.search(r"RDC_DOCKER_IMAGE \|\| '([^']+)'", TEXT).group(1)
    ci = (REPO / ".github/workflows/rdc-ci.yml").read_text()
    assert f"RDC_DOCKER_IMAGE || '{image}'" in ci
    # The prompt lists the characters G1b and G2 allow.
    allowed = re.search(r"\[A-Za-z0-9 ([^\]]*)\]", c.REASON_CHARS.pattern).group(1)
    prompt = (TOOLS / "dme_rdc_sync_agent_prompt.md").read_text()
    assert prompt.count(f"`{allowed}`") == 2
    assert f"these {len(c.ALLOWED)} existing files" in (TOOLS / "README.md").read_text()


def test_the_pr_trigger_covers_what_the_agent_edits_and_the_gates_build():
    import fnmatch

    from dme_sync import common as c
    from dme_sync import gates, runner

    paths = ON["pull_request"]["paths"]
    needed = set(c.ALLOWED) - {c.CHANGELOG}
    needed |= set(gates.G7_TUS.values()) | {c.AMDSMI_HEADER, c.GOLDEN}
    # What G10 and G11 build the unit tests from, and the file that lists it.
    sources = runner.unit_test_sources(REPO / c.RDC)
    for rel in ("RdcPartitionImpl.cc", "RdcSmiDiagnosticImpl.cc", "RdcTelemetryModule.cc"):
        assert f"rdc_libs/rdc/src/{rel}" in sources
    needed |= {f"{c.RDC}/{s}" for s in sources} | {f"{c.RDC}/{runner.UNIT_TEST_CMAKE}"}
    needed |= {
        f"{c.RDC}/rdc_libs/bootstrap/src/RdcBootStrap.cc",
        f"{c.RDC}/.clang-format",
        f"{c.RDC}/pyproject.toml",
    }
    missing = [f for f in sorted(needed) if not any(fnmatch.fnmatch(f, p) for p in paths)]
    assert missing == []
    assert not any(fnmatch.fnmatch(c.CHANGELOG, p) for p in paths)


def test_runs_of_one_target_wait_for_each_other():
    conc = DATA["concurrency"]
    assert "github.event.pull_request.number" in conc["group"]
    assert "github.ref_name" in conc["group"] and "'develop'" in conc["group"]
    assert conc["cancel-in-progress"] == "${{ github.event_name == 'pull_request' }}"
    # A job group named like the workflow group deadlocks; the job groups must differ.
    for name, job in JOBS.items():
        if "concurrency" in job:
            assert not job["concurrency"]["group"].startswith("rdc-dme-sync-pr-"), name
            assert job["concurrency"]["group"].split("${{")[0] != "rdc-dme-sync-", name


def test_hosted_jobs_pin_the_runner_image():
    assert "ubuntu-latest" not in TEXT
    hosted = [j["runs-on"] for j in JOBS.values() if "vars." not in str(j["runs-on"])]
    assert hosted and set(hosted) == {"ubuntu-24.04"}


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


def cli_calls():
    """(job, step id, subcommand, flags) of each dme_rdc_sync_agent.py call in the workflow."""
    for job, step in steps():
        script = step.get("run", "").replace("\\\n", " ")
        for m in re.finditer(r"dme_rdc_sync_agent\.py\"? (\S+)([^\n]*)", script):
            yield job, step.get("id"), m.group(1), re.findall(r"(--[a-z-]+)", m.group(2))


def test_the_conditions_that_decide_what_gets_published():
    # A change here changes when the agent runs, a PR is opened, a pushed branch is deleted or
    # the tracking issue is closed: review it as such.
    assert JOBS["agent"]["if"] == "needs.check.outputs.run_agent == 'true'"
    assert JOBS["publish"]["needs"] == ["check", "agent"]
    assert JOBS["publish"]["if"] == (
        "!cancelled() && needs.check.result == 'success' && needs.check.outputs.publish == 'true'"
        " && needs.agent.result != 'cancelled'"
    )
    assert JOBS["tidy"]["if"] == (
        "needs.check.result == 'success' && needs.check.outputs.tidy == 'true'"
    )
    delete = [
        s
        for s in JOBS["publish"]["steps"]
        if s.get("name") == "Delete the branch if no PR stays open"
    ]
    assert [s["if"] for s in delete] == [
        "failure() && steps.push.outcome == 'success'"
        " && (steps.pr.outputs.number == '' || steps.check_pr.outputs.closed == 'true')"
    ]


def test_the_workflow_calls_the_cli_with_flags_it_has():
    import dme_rdc_sync_agent as cli

    parser = cli.build_parser()
    subs = next(a for a in parser._actions if a.dest == "cmd").choices
    calls = list(cli_calls())
    assert {sub for _, _, sub, _ in calls} >= {
        "resolve",
        "plan",
        "run",
        "publish",
        "assert-pr",
        "tidy",
        "pr-check",
    }
    for job, _, sub, flags in calls:
        known = {o for a in subs[sub]._actions for o in a.option_strings}
        assert set(flags) <= known, (job, sub, set(flags) - known)


def test_every_step_output_the_workflow_reads_is_one_the_tools_write():
    from dme_sync import common as c

    written_by = {
        "resolve": set(c._OUTPUT_RES),
        "plan": set(c._OUTPUT_RES),
        "run": set(c._OUTPUT_RES),
        "prep": set(c._OUTPUT_RES),
        "check_pr": set(c._OUTPUT_RES),
        "pr": {"number"},
        "app": {"token"},
    }
    for step_id, name in re.findall(r"steps\.(\w+)\.outputs\.(\w+)", TEXT):
        assert name in written_by.get(step_id, set()), (step_id, name)
    check_outputs = JOBS["check"]["outputs"]
    for name in re.findall(r"needs\.check\.outputs\.(\w+)", TEXT):
        assert name in check_outputs, name
    for name, expr in check_outputs.items():
        assert expr == f"${{{{ steps.plan.outputs.{name} }}}}" and name in c._OUTPUT_RES, name


def test_the_plan_emits_only_declared_outputs(tmp_path, monkeypatch):
    from dme_sync import plan

    monkeypatch.setenv("GITHUB_OUTPUT", str(tmp_path / "out"))
    env = {"GITHUB_EVENT_NAME": "schedule", "GITHUB_REF_NAME": "develop", "GITHUB_RUN_ID": "1"}
    inputs = plan.resolve(env)
    result = plan.compute(
        inputs, {"unmapped_dme_metrics": ["GPU_A"]}, {"GPU_A"}, {}, {"open_prs": []}
    )
    plan.emit_all(inputs, result, "0" * 40, "1" * 40)
    names = {ln.split("=", 1)[0] for ln in (tmp_path / "out").read_text().splitlines()}
    used = set(re.findall(r"steps\.plan\.outputs\.(\w+)", TEXT))
    assert used <= names
