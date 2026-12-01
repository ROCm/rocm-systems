# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT
"""The publish job: outcome rules, PR and issue text, patch re-checks on a git tree, GitHub calls."""

from __future__ import annotations

import json
import os
import stat
import subprocess
import sys

import pytest
import s2
from conftest import c

from dme_sync import driver, plan, publish

REPO = "ROCm/rocm-systems"
SHA = "0123456789abcdef0123456789abcdef01234567"


@pytest.mark.parametrize(
    "summary,agent_path,pr_allowed,auto,want",
    [
        (None, True, True, True, "agent_failed"),
        ({"outcome": "weird"}, True, True, True, "agent_failed"),
        ({"outcome": "pr", "held": False}, True, True, True, "pr"),
        ({"outcome": "pr"}, True, True, True, "held"),  # a missing held counts as held
        ({"outcome": "pr", "held": "no"}, True, True, True, "held"),
        ({"outcome": "pr", "held": False}, True, False, True, "held"),
        ({"outcome": "pr", "held": False}, True, True, False, "held"),
        ({"outcome": "held", "held": True}, True, True, True, "held"),
        ({"outcome": "gates_failed", "held": False}, True, True, True, "gates_failed"),
        (
            {"outcome": "held", "held": True},
            False,
            True,
            False,
            "pr",
        ),  # publish_from: the human read it
        ({"outcome": "all_missing"}, False, True, True, "all_missing"),
    ],
)
def test_effective_outcome(summary, agent_path, pr_allowed, auto, want):
    assert publish.effective_outcome(summary, agent_path, pr_allowed, auto) == want


def summary_for(decisions, **kw):
    s = {
        "outcome": "pr",
        "held": False,
        "dry_run": True,
        "base_ref": "develop",
        "base_sha": SHA,
        "handled": [d["dme"] for d in decisions],
        "decisions": decisions,
        "gates": {"G1": {"ok": True, "errors": [], "notes": []}},
        "model": "Claude-Opus-5-5",
        "rounds": 1,
        "turns": 10,
        "requests": [20],
        "cost_usd": 3.5,
        "cost_known": True,
        "patch_sha16": "0123456789abcdef",
        "notes": [],
    }
    s.update(kw)
    return s


IMPLEMENT = {
    "dme": "GPU_A",
    "decision": "implement",
    "rdc_field": "RDC_FI_GPU_A",
    "source": {"kind": "direct", "api_or_counter": "amdsmi_get_x"},
    "units": {"dme": "W", "rdc": "uW"},
    "evidence": "see https://x.example <script>",
}
MAP = {
    "dme": "GPU_B",
    "decision": "map",
    "rdc_field": "RDC_FI_GPU_TEMP",
    "source": {},
    "units": {},
    "evidence": "same",
}


def test_titles():
    assert (
        publish.pr_title(summary_for([IMPLEMENT]))
        == "feat(rdc): add the DME metric field RDC_FI_GPU_A"
    )
    assert publish.pr_title(summary_for([MAP])) == "chore(rdc): update the DME metric mapping"
    many = [dict(IMPLEMENT, rdc_field=f"RDC_FI_GPU_LONG_NAME_{i}") for i in range(4)]
    assert publish.pr_title(summary_for(many)) == "feat(rdc): add 4 DME metric fields"


def test_pr_body_has_the_marker_checklist_and_no_raw_agent_text():
    plan_data = {
        "handled": ["GPU_A"],
        "base_ref": "develop",
        "base_sha": SHA,
        "other_drift": ["GPU_Z"],
        "deferred": [],
    }
    body = publish.pr_body(
        summary_for([IMPLEMENT], files=[s2.FAKE]),
        plan_data,
        "https://github.com/x/actions/runs/1",
        42,
        "",
    )
    assert c.parse_marker(body) == {
        "drift": c.drift16(["GPU_A"]),
        "base": "develop",
        "outcome": None,
        "at": None,
    }
    assert "Closes #42" in body and "untrusted" in body
    assert "- [ ] RDC CI is green; then mark this PR ready" in body
    assert "<script>" not in body and "https://x.example" not in body
    assert "fake amd-smi changed" in body and "GPU_Z" in body
    assert c.secret_hits(body, allow=(SHA,)) == 0


def test_held_issue_tells_how_to_publish():
    plan_data = {
        "handled": ["GPU_A"],
        "base_ref": "users/x/rdc-dme-sync-sandbox-a",
        "ref_name": "users/x/rdc-dme-sync-sandbox-a",
    }
    body = publish.issue_body(
        "held", summary_for([IMPLEMENT], held=True), plan_data, "u", "555", "2026-12-01"
    )
    assert (
        "--ref users/x/rdc-dme-sync-sandbox-a -f publish_run_id=555 -f publish_patch_sha=0123456789abcdef -f base=run-ref"
        in body
    )
    assert c.parse_marker(body)["outcome"] == "held"
    body = publish.issue_body(
        "held",
        summary_for([IMPLEMENT], held=False, dry_run=False),
        dict(plan_data, ref_name="x; rm -rf"),
        "u",
        "5",
        "2026-12-01",
    )
    assert "cannot be published" in body and "rm -rf" not in body
    assert publish.issue_title("held", "users/x/rdc-dme-sync-sandbox-a").startswith("[sandbox ")


# --- patch re-check on a git tree --------------------------------------------------------
def git(root, *args):
    subprocess.run(["git", *args], cwd=root, check=True, capture_output=True)


@pytest.fixture
def target(s2_cases, tmp_path):
    case = s2_cases("energy")
    root = tmp_path / "target"
    s2.copy_tree(case.base, root)
    git(root, "init", "-q", "-b", "main")
    git(root, "-c", "user.name=t", "-c", "user.email=t@x", "add", "-A")
    git(root, "-c", "user.name=t", "-c", "user.email=t@x", "commit", "-q", "-m", "base")
    sha = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True
    ).stdout.strip()
    patch = driver.unified_patch(case.base, case.head).encode()
    summ = summary_for(driver.clean_decisions(case.agent))
    summ["handled"] = [case.field["dme"]]
    return case, root, sha, patch, summ


def test_prepare_applies_and_regates_the_patch(target, tmp_path):
    case, root, sha, patch, summ = target
    files = publish.prepare(root, tmp_path / "work", summ, patch, sha, [case.field["dme"]])
    assert files == sorted(set(publish.patch_files(patch.decode())))
    publish.commit(
        root, "feat(rdc): add the DME metric field RDC_FI_GPU_ENERGY", "https://x/runs/1"
    )
    log = subprocess.run(
        ["git", "log", "-1", "--format=%an%n%B"], cwd=root, capture_output=True, text=True
    ).stdout
    assert log.startswith("github-actions[bot]") and "Signed-off-by: github-actions[bot]" in log


def test_prepare_rejects_patches_outside_the_allowlist_or_on_another_base(target, tmp_path):
    case, root, sha, patch, summ = target
    evil = (
        patch
        + b"diff --git a/projects/rdc/CMakeLists.txt b/projects/rdc/CMakeLists.txt\n--- a/projects/rdc/CMakeLists.txt\n+++ b/projects/rdc/CMakeLists.txt\n@@ -1 +1,2 @@\n x\n+y\n"
    )
    with pytest.raises(c.StepError):
        publish.prepare(root, tmp_path / "w1", summ, evil, sha, [case.field["dme"]])
    with pytest.raises(c.StepError):
        publish.prepare(root, tmp_path / "w2", summ, patch, "f" * 40, [case.field["dme"]])
    secret = patch.replace(b"+// The energy counter", b"+// " + b"ab" * 16 + b" The energy counter")
    with pytest.raises(c.StepError):
        publish.prepare(root, tmp_path / "w3", summ, secret, sha, [case.field["dme"]])


# --- GitHub calls through a fake gh -----------------------------------------------------
FAKE_GH = r"""#!/usr/bin/env python3
import json, os, sys
state = json.load(open(os.environ["FAKE_GH_STATE"]))
args = sys.argv[1:]
method = args[args.index("-X") + 1] if "-X" in args else "GET"
path = [a for a in args if a.startswith("repos/")][0]
data = json.load(sys.stdin) if "--input" in args else None
state.setdefault("calls", []).append([method, path, data])
json.dump(state, open(os.environ["FAKE_GH_STATE"], "w"))
for key, value in state.get("responses", {}).items():
    if path.startswith(key) and method == value.get("method", "GET"):
        if "file" in value:
            sys.stdout.buffer.write(open(value["file"], "rb").read())
        else:
            print(json.dumps(value["body"]))
        sys.exit(0)
print("{}")
"""


@pytest.fixture
def fake_gh(tmp_path, monkeypatch):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    gh = bin_dir / "gh"
    gh.write_text(FAKE_GH.replace("#!/usr/bin/env python3", "#!" + sys.executable))
    gh.chmod(gh.stat().st_mode | stat.S_IEXEC)
    state = tmp_path / "gh.json"
    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ['PATH']}")
    monkeypatch.setenv("FAKE_GH_STATE", str(state))

    def set_responses(responses):
        state.write_text(json.dumps({"responses": responses}))

    def calls():
        return json.loads(state.read_text())["calls"]

    return set_responses, calls


def issue(number, outcome, base="develop", author=plan.ISSUE_BOT):
    return {
        "number": number,
        "user": {"login": author},
        "body": c.issue_marker(["GPU_A"], base, outcome, "2026-11-01"),
    }


def test_upsert_creates_then_updates_and_comments_only_on_a_new_outcome(fake_gh):
    set_responses, calls = fake_gh
    set_responses(
        {
            f"repos/{REPO}/issues?state=open": {"body": []},
            f"repos/{REPO}/issues": {"method": "POST", "body": {"number": 7}},
        }
    )
    assert publish.upsert_issue(REPO, "develop", "gates_failed", "body") == 7
    assert [m for m, *_ in calls()] == ["GET", "POST"]
    set_responses(
        {
            f"repos/{REPO}/issues?state=open": {
                "body": [issue(7, "gates_failed"), issue(8, "held", author="mallory")]
            }
        }
    )
    publish.upsert_issue(REPO, "develop", "gates_failed", "body")
    assert [(m, p.rsplit("/", 1)[-1]) for m, p, _ in calls()] == [
        ("GET", "issues?state=open&labels=rdc-dme-sync&per_page=100"),
        ("PATCH", "7"),
    ]
    set_responses({f"repos/{REPO}/issues?state=open": {"body": [issue(7, "gates_failed")]}})
    publish.upsert_issue(REPO, "develop", "held", "body")
    assert [m for m, *_ in calls()] == ["GET", "PATCH", "POST"]


def test_tracking_issue_ignores_other_authors_and_bases(fake_gh):
    set_responses, _ = fake_gh
    set_responses(
        {
            f"repos/{REPO}/issues?state=open": {
                "body": [
                    issue(1, "held", author="someone"),
                    issue(2, "held", base="users/x/rdc-dme-sync-sandbox-a"),
                ]
            }
        }
    )
    assert plan.tracking_issue(REPO, "develop") is None
    assert plan.tracking_issue(REPO, "users/x/rdc-dme-sync-sandbox-a")["number"] == 2


def test_assert_pr_checks_what_was_opened(fake_gh):
    set_responses, _ = fake_gh
    pr = {
        "base": {"ref": "develop"},
        "draft": True,
        "head": {"repo": {"full_name": REPO}, "ref": "automation/rdc-dme-sync-1", "sha": SHA},
        "user": {"login": plan.BOT},
    }
    set_responses(
        {
            f"repos/{REPO}/pulls/5/files": {"body": [{"filename": "a"}]},
            f"repos/{REPO}/pulls/5": {"body": pr},
        }
    )
    assert publish.assert_pr(REPO, 5, "develop", "automation/rdc-dme-sync-1", SHA, ["a"]) == []
    bad = dict(pr, draft=False, user={"login": "someone"})
    set_responses(
        {
            f"repos/{REPO}/pulls/5/files": {"body": [{"filename": "a"}, {"filename": "b"}]},
            f"repos/{REPO}/pulls/5": {"body": bad},
        }
    )
    assert set(publish.assert_pr(REPO, 5, "develop", "automation/rdc-dme-sync-1", SHA, ["a"])) == {
        "not a draft",
        "author",
        "changed files",
    }


def test_source_run_checks(fake_gh, monkeypatch, tmp_path):
    set_responses, _ = fake_gh
    inputs = {
        "ref_name": "users/x/rdc-dme-sync-sandbox-a",
        "sha": SHA,
        "base_ref": "users/x/rdc-dme-sync-sandbox-a",
    }
    run = {
        "path": plan.WORKFLOW_PATH,
        "event": "workflow_dispatch",
        "conclusion": "success",
        "created_at": "2099-01-01T00:00:00Z",
        "head_branch": inputs["ref_name"],
        "head_sha": SHA,
    }
    monkeypatch.setattr(plan, "same_trusted_trees", lambda root, a, b: True)
    for change, why in [
        ({"path": ".github/workflows/other.yml"}, "not a run of this workflow"),
        ({"event": "push"}, "not a scheduled or dispatched run"),
        ({"conclusion": "failure"}, "did not succeed"),
        ({"head_branch": "develop"}, "another branch"),
        ({"created_at": "2020-01-01T00:00:00Z"}, "older than 14 days"),
    ]:
        set_responses({f"repos/{REPO}/actions/runs/9": {"body": dict(run, **change)}})
        res = plan.source_run(REPO, "9", "0123456789abcdef", inputs, tmp_path)
        assert not res["ok"] and why in res["why"]
    set_responses(
        {
            f"repos/{REPO}/actions/runs/9/artifacts": {
                "body": {"artifacts": [{"name": "rdc-dme-sync-9-1-ffffffffffffffff", "id": 1}]}
            },
            f"repos/{REPO}/actions/runs/9": {"body": run},
        }
    )
    res = plan.source_run(REPO, "9", "0123456789abcdef", inputs, tmp_path)
    assert not res["ok"] and "no artifact" in res["why"]


def test_source_run_takes_the_newest_attempt_and_checks_its_summary(fake_gh, monkeypatch, tmp_path):
    import io
    import zipfile

    set_responses, _ = fake_gh
    monkeypatch.setattr(plan, "same_trusted_trees", lambda root, a, b: True)
    inputs = {
        "ref_name": "users/x/rdc-dme-sync-sandbox-a",
        "sha": SHA,
        "base_ref": "users/x/rdc-dme-sync-sandbox-a",
    }
    run = {
        "path": plan.WORKFLOW_PATH,
        "event": "workflow_dispatch",
        "conclusion": "success",
        "created_at": "2099-01-01T00:00:00Z",
        "head_branch": inputs["ref_name"],
        "head_sha": SHA,
    }
    patch = b"diff --git a/x b/x\n"
    sha16 = c.sha256_bytes(patch)[:16]

    def artifact(summary, name):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            z.writestr("patch.diff", patch)
            z.writestr("summary.json", json.dumps(summary))
        f = tmp_path / name
        f.write_bytes(buf.getvalue())
        return str(f)

    good = {
        "dry_run": True,
        "held": False,
        "outcome": "pr",
        "base_ref": inputs["base_ref"],
        "handled": ["GPU_A"],
    }
    arts = [
        {"name": f"rdc-dme-sync-9-1-{sha16}", "id": 11, "size_in_bytes": 99},
        {"name": f"rdc-dme-sync-9-2-{sha16}", "id": 12, "size_in_bytes": 99},
    ]

    def respond(summary):
        set_responses(
            {
                f"repos/{REPO}/actions/artifacts/12/zip": {"file": artifact(summary, "a.zip")},
                f"repos/{REPO}/actions/runs/9/artifacts": {"body": {"artifacts": arts}},
                f"repos/{REPO}/actions/runs/9": {"body": run},
            }
        )

    respond(good)
    res = plan.source_run(REPO, "9", sha16, inputs, tmp_path)
    assert res["ok"] and res["artifact_id"] == 12
    assert not plan.source_run(REPO, "9", "f" * 16, inputs, tmp_path)["ok"]
    respond(dict(good, dry_run=False, held=False))
    assert (
        "neither a dry run nor held" in plan.source_run(REPO, "9", sha16, inputs, tmp_path)["why"]
    )
    respond(dict(good, dry_run=False, held=True))
    assert plan.source_run(REPO, "9", sha16, inputs, tmp_path)["ok"]
    respond(dict(good, base_ref="develop"))
    assert "another base" in plan.source_run(REPO, "9", sha16, inputs, tmp_path)["why"]
    respond(dict(good, outcome="gates_failed"))
    assert not plan.source_run(REPO, "9", sha16, inputs, tmp_path)["ok"]
