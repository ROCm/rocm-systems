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
    other = publish.pr_body(
        summary_for([IMPLEMENT]),
        plan_data,
        "https://github.com/x/actions/runs/1",
        42,
        "",
        closes=False,
    )
    assert "Refs #42" in other and "Closes #42" not in other


def test_pr_body_shows_the_full_evidence_and_shared_counters():
    long = "DME gpuagent_gpu_metrics.go:2898 sets it " + "x" * 400 + " end"
    prof = dict(
        IMPLEMENT,
        dme="GPU_PROF_FETCH_SIZE",
        rdc_field="RDC_FI_PROF_FETCH_SIZE",
        source={"kind": "profiler", "api_or_counter": "FETCH_SIZE"},
        evidence=long,
    )
    summary = summary_for(
        [prof],
        shared_counters={"RDC_FI_PROF_FETCH_SIZE": ["FETCH_SIZE", ["RDC_FI_PROF_EVAL_MEM_R_BW"]]},
    )
    plan_data = {"handled": ["GPU_PROF_FETCH_SIZE"], "base_ref": "develop", "base_sha": SHA}
    body = publish.pr_body(summary, plan_data, "https://github.com/x/actions/runs/1", None, "")
    assert "x" * 400 + " end" in body
    assert (
        "watched alone and together with RDC_FI_PROF_EVAL_MEM_R_BW "
        "(they read the same counter FETCH_SIZE)"
    ) in body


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
    summ["base_sha"] = sha
    summ["files_sha256"] = {
        rel: c.sha256_bytes((case.head / rel).read_bytes())
        for rel in c.ALLOWED
        if (case.head / rel).read_bytes() != (case.base / rel).read_bytes()
    }
    return case, root, sha, patch, summ


def test_the_gate_list_says_what_did_not_run():
    lines = publish._gates(
        {
            "gates": {
                "G1": {"ok": False, "errors": ["x: not one of the files"], "notes": []},
                "G10": {"ok": True, "errors": [], "notes": ["not run: the static checks failed"]},
                "G11": {"ok": True, "errors": [], "notes": []},
            }
        }
    )
    assert lines == [
        "- G1: FAIL (x: not one of the files)",
        "- G10: not run (not run: the static checks failed)",
        "- G11: pass",
    ]


def test_prepare_applies_and_regates_the_patch(target, tmp_path):
    case, root, sha, patch, summ = target
    files = publish.prepare(root, tmp_path / "work", summ, patch, sha, [case.field["dme"]])
    assert files == sorted(set(publish.patch_files(patch.decode())))
    assert not list((tmp_path / "work").glob("*.diff"))  # git apply read it from stdin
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


def test_prepare_refuses_files_that_differ_from_the_gated_ones(target, tmp_path):
    case, root, sha, patch, summ = target
    rel = sorted(summ["files_sha256"])[0]
    wrong = dict(summ, files_sha256=dict(summ["files_sha256"], **{rel: "0" * 64}))
    with pytest.raises(c.StepError, match="differs from the one the gates passed"):
        publish.prepare(root, tmp_path / "w1", wrong, patch, sha, [case.field["dme"]])
    git(root, "reset", "-q", "--hard")
    missing = dict(summ, files_sha256={})
    with pytest.raises(c.StepError, match="does not list the gated files"):
        publish.prepare(root, tmp_path / "w2", missing, patch, sha, [case.field["dme"]])


def test_prepare_on_a_moved_base_skips_the_hash_check(target, tmp_path):
    case, root, sha, patch, summ = target
    log = root / s2.CHANGELOG
    log.write_text(log.read_text() + "\nA later develop commit.\n")
    git(root, "-c", "user.name=t", "-c", "user.email=t@x", "commit", "-qam", "later")
    moved = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True
    ).stdout.strip()
    files = publish.prepare(root, tmp_path / "w", summ, patch, moved, [case.field["dme"]])
    assert s2.CHANGELOG in files


# --- GitHub calls through a fake gh -----------------------------------------------------
FAKE_GH = r"""#!/usr/bin/env python3
import json, os, sys
state = json.load(open(os.environ["FAKE_GH_STATE"]))
args = sys.argv[1:]
method = args[args.index("-X") + 1] if "-X" in args else "GET"
path = [a for a in args if a.startswith(("repos/", "search/"))][0]
data = json.load(sys.stdin) if "--input" in args else None
state.setdefault("calls", []).append([method, path, data])
json.dump(state, open(os.environ["FAKE_GH_STATE"], "w"))
# The longest matching key wins, so pulls/5/files is not served pulls/5's answer.
for key, value in sorted(state.get("responses", {}).items(), key=lambda kv: -len(kv[0])):
    if path.startswith(key) and method == value.get("method", "GET"):
        if value.get("fail"):
            sys.exit(1)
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


def bot_pr(number, base="develop", merged=False, closed_at=None, ref=None):
    return {
        "number": number,
        "user": {"login": plan.BOT},
        "head": {"ref": ref or f"{c.BRANCH_PREFIX}{number}-1"},
        "base": {"ref": base},
        "merged_at": "2026-01-01T00:00:00Z" if merged else None,
        "closed_at": closed_at,
        "body": "",
    }


def test_bot_prs_finds_a_pr_beyond_the_first_page_of_the_list(fake_gh):
    set_responses, calls = fake_gh
    set_responses(
        {
            f"repos/{REPO}/pulls?state=open": {"body": [bot_pr(1, ref="other/branch")]},
            "search/issues": {
                "body": {
                    "items": [
                        {"number": 7, "title": "feat(rdc): add the DME metric field RDC_FI_A"},
                        {"number": 8, "title": "chore(rdc): update the DME metric mapping"},
                    ]
                }
            },
            f"repos/{REPO}/pulls/7": {"body": bot_pr(7)},
            f"repos/{REPO}/pulls/8": {"body": bot_pr(8, base="users/x/elsewhere")},
        }
    )
    assert [p["number"] for p in plan.bot_prs(REPO, "develop", "open")] == [7]
    query = next(p for m, p, _ in calls() if p.startswith("search/"))
    assert "author%3Aapp%2Fsystems-assistant" in query and "is%3Aopen" in query


def test_bot_prs_refuses_incomplete_search_results_and_skips_other_automation(fake_gh):
    set_responses, calls = fake_gh
    set_responses(
        {
            f"repos/{REPO}/pulls?state=open": {"body": []},
            "search/issues": {"body": {"incomplete_results": True, "items": []}},
        }
    )
    with pytest.raises(c.StepError, match="incomplete"):
        plan.bot_prs(REPO, "develop", "open")
    set_responses(
        {
            f"repos/{REPO}/pulls?state=open": {"body": []},
            "search/issues": {
                "body": {"items": [{"number": 3, "title": "Update TheRock reference to (abc)"}]}
            },
        }
    )
    assert plan.bot_prs(REPO, "develop", "open") == []
    assert not any(p.endswith("/pulls/3") for _, p, _ in calls())
    # A person renamed this workflow's PR; its label still marks it.
    set_responses(
        {
            f"repos/{REPO}/pulls?state=open": {"body": []},
            "search/issues": {
                "body": {
                    "items": [
                        {
                            "number": 4,
                            "title": "RDC: energy field",
                            "labels": [{"name": "rdc-dme-sync"}],
                        }
                    ]
                }
            },
            f"repos/{REPO}/pulls/4": {"body": bot_pr(4)},
        }
    )
    assert [p["number"] for p in plan.bot_prs(REPO, "develop", "open")] == [4]


def test_bot_prs_takes_every_unmerged_closed_pr_newest_first(fake_gh):
    set_responses, calls = fake_gh
    title = "feat(rdc): add the DME metric field RDC_FI_A"
    items = [
        {"number": 5, "title": title, "closed_at": "2026-11-05", "pull_request": {}},
        {
            "number": 9,
            "title": title,
            "closed_at": "2026-11-09",
            "pull_request": {"merged_at": "x"},
        },
        {"number": 6, "title": title, "closed_at": "2026-11-06", "pull_request": {}},
    ]
    set_responses(
        {
            f"repos/{REPO}/pulls?state=closed": {"body": []},
            "search/issues": {"body": {"items": items}},
            f"repos/{REPO}/pulls/6": {"body": bot_pr(6, closed_at="2026-11-06")},
            f"repos/{REPO}/pulls/5": {"body": bot_pr(5, closed_at="2026-11-05")},
        }
    )
    assert [p["number"] for p in plan.bot_prs(REPO, "develop", "closed")] == [6, 5]
    assert not any(p.endswith("/pulls/9") for _, p, _ in calls())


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


def test_the_issue_keeps_the_markers_of_other_live_drift_sets():
    old = "\n".join(
        [
            c.issue_marker(["GPU_A"], "develop", "all_missing", "2026-11-20"),
            c.issue_marker(["GPU_B"], "develop", "held", "2026-11-25"),
            c.issue_marker(["GPU_C"], "develop", "gates_failed", "2026-10-01"),
            c.issue_marker(["GPU_D"], "users/x/rdc-dme-sync-sandbox-s", "held", "2026-11-25"),
            c.issue_marker(["GPU_E"], "develop", "gateway_error", "2026-11-30"),
            c.issue_marker(["GPU_F"], "develop", "held", "2026-11-10"),
            c.issue_marker(["GPU_G"], "develop", "held", "2026-11-26"),
        ]
    )
    body = "text\n" + c.issue_marker(["GPU_B"], "develop", "gates_failed", "2026-12-02") + "\n"
    out = publish.carry_markers(old, body)
    marks = c.parse_markers(out)
    # The new marker stays first. Dropped: GPU_B's old one (replaced), GPU_C's and GPU_F's
    # (past their windows), GPU_D's (another base), GPU_E's (no skip rule reads it).
    assert [(m["drift"], m["outcome"]) for m in marks] == [
        (c.drift16(["GPU_B"]), "gates_failed"),
        (c.drift16(["GPU_A"]), "all_missing"),
        (c.drift16(["GPU_G"]), "held"),
    ]
    assert c.parse_marker(out)["outcome"] == "gates_failed"
    assert publish.carry_markers(None, body) == body


def test_carried_markers_keep_their_windows_and_a_bounded_count():
    import datetime as dt

    day = dt.date(2026, 12, 2)

    def mark(names, outcome, age):
        at = (day - dt.timedelta(days=age)).isoformat()
        return c.issue_marker(names, "develop", outcome, at)

    body = "text\n" + mark(["GPU_Z"], "held", 0) + "\n"
    old = "\n".join(
        [
            mark(["GPU_A"], "gates_failed", 27),
            mark(["GPU_B"], "gates_failed", 28),
            mark(["GPU_C"], "held", 13),
            mark(["GPU_D"], "held", 14),
            mark(["GPU_E"], "all_missing", -1),
        ]
    )
    kept = [m["drift"] for m in c.parse_markers(publish.carry_markers(old, body))[1:]]
    assert kept == [c.drift16(["GPU_A"]), c.drift16(["GPU_C"])]
    # The first ones kept are the newest: a body's own marker comes before the ones it carries.
    many = "\n".join(mark([f"GPU_{i:03d}"], "gates_failed", 1) for i in range(60))
    kept = [m["drift"] for m in c.parse_markers(publish.carry_markers(many, body))[1:]]
    assert kept == [c.drift16([f"GPU_{i:03d}"]) for i in range(publish.MAX_CARRIED)]
    # Three runs in a row: each issue body keeps the earlier sets' markers, newest first.
    first = publish.carry_markers(None, "a\n" + mark(["GPU_A"], "gates_failed", 2) + "\n")
    second = publish.carry_markers(first, "b\n" + mark(["GPU_B"], "gates_failed", 1) + "\n")
    third = publish.carry_markers(second, "c\n" + mark(["GPU_C"], "held", 0) + "\n")
    assert [m["drift"] for m in c.parse_markers(third)] == [
        c.drift16(["GPU_C"]),
        c.drift16(["GPU_B"]),
        c.drift16(["GPU_A"]),
    ]


def test_upsert_keeps_the_markers_of_other_live_sets(fake_gh):
    set_responses, calls = fake_gh
    other = c.issue_marker(["GPU_B"], "develop", "gates_failed", "2026-11-30")
    existing = {"number": 7, "user": {"login": plan.ISSUE_BOT}, "body": "old\n" + other + "\n"}
    set_responses({f"repos/{REPO}/issues?state=open": {"body": [existing]}})
    body = "new\n" + c.issue_marker(["GPU_A"], "develop", "held", "2026-12-01") + "\n"
    publish.upsert_issue(REPO, "develop", "held", body)
    assert [d["body"] for m, _, d in calls() if m == "PATCH"] == [body + other + "\n"]


def test_the_issue_lists_the_drift_sets_to_pass_in_metrics():
    names = [f"GPU_M{i:03d}" for i in range(19)]
    plan_data = {
        "handled": names[8:16],
        "deferred": names[:8] + names[16:],
        "drift_names": names,
        "base_ref": "develop",
    }
    body = publish.issue_body("gates_failed", None, plan_data, "u", "5", "2026-12-01")
    for k, s in enumerate((names[:8], names[8:16], names[16:]), 1):
        assert f"\n{k}. `{','.join(s)}`\n" in body
    one = dict(plan_data, drift_names=names[:8])
    assert "Drift sets" not in publish.issue_body("held", None, one, "u", "5", "2026-12-01")
    many = [f"GPU_M{i:03d}" for i in range(8 * (publish.MAX_SETS + 2))]
    body = publish.issue_body(
        "held", None, dict(plan_data, drift_names=many), "u", "5", "2026-12-01"
    )
    assert f"\n{publish.MAX_SETS}. `" in body and f"\n{publish.MAX_SETS + 1}. `" not in body
    assert "Not shown: 2 more." in body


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


def assert_pr_args(tmp_path):
    import dme_rdc_sync_agent as cli

    files = tmp_path / "files.json"
    files.write_text(json.dumps(["a"]))
    return cli.build_parser().parse_args(
        ["assert-pr", "--number", "5", "--base", "develop", "--branch"]
        + ["automation/rdc-dme-sync-1", "--head-sha", SHA, "--files", str(files)]
    )


def opened_pr(**changes):
    pr = {
        "base": {"ref": "develop"},
        "draft": True,
        "head": {"repo": {"full_name": REPO}, "ref": "automation/rdc-dme-sync-1", "sha": SHA},
        "user": {"login": plan.BOT},
        "body": "Proposed change.\n" + c.pr_marker(["GPU_A"], "develop") + "\n",
    }
    pr.update(changes)
    return pr


def test_assert_pr_closes_a_pr_that_is_not_what_was_published(fake_gh, tmp_path, monkeypatch):
    set_responses, calls = fake_gh
    monkeypatch.setenv("GITHUB_REPOSITORY", REPO)
    set_responses(
        {
            f"repos/{REPO}/pulls/5/files": {"body": [{"filename": "a"}]},
            f"repos/{REPO}/pulls/5": {"body": opened_pr(draft=False)},
        }
    )
    monkeypatch.setenv("GITHUB_OUTPUT", str(tmp_path / "out"))
    args = assert_pr_args(tmp_path)
    with pytest.raises(c.StepError, match="not what was published: not a draft"):
        args.fn(args)
    # The workflow then deletes the pushed branch: no PR stays open on it.
    assert (tmp_path / "out").read_text() == "closed=true\n"
    # Closed without its marker, so the closed-unmerged rule does not hide the drift.
    assert [[m, p, d] for m, p, d in calls() if m != "GET"] == [
        [
            "PATCH",
            f"repos/{REPO}/pulls/5",
            {
                "state": "closed",
                "body": "Proposed change.\n<!-- rdc-dme-sync: closed by its own check -->\n",
            },
        ]
    ]


def test_assert_pr_labels_the_pr_and_tells_the_tracking_issue(
    fake_gh, tmp_path, monkeypatch, capsys
):
    set_responses, calls = fake_gh
    monkeypatch.setenv("GITHUB_REPOSITORY", REPO)
    monkeypatch.setenv("REVIEWERS", "alice, bob")
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(tmp_path / "summary"))
    set_responses(
        {
            f"repos/{REPO}/pulls/5/files": {"body": [{"filename": "a"}]},
            f"repos/{REPO}/pulls/5/requested_reviewers": {"method": "POST", "fail": True},
            f"repos/{REPO}/pulls/5": {"body": opened_pr()},
            f"repos/{REPO}/issues?state=open": {"body": [issue(7, "held")]},
        }
    )
    args = assert_pr_args(tmp_path)
    assert args.fn(args) == 0
    posts = [[p, d] for m, p, d in calls() if m == "POST"]
    assert posts == [
        [f"repos/{REPO}/issues/5/labels", {"labels": ["rdc", plan.LABEL]}],
        [
            f"repos/{REPO}/issues/7/comments",
            {"body": "Draft PR #5 proposes a change for the drift set it lists."},
        ],
        [f"repos/{REPO}/pulls/5/requested_reviewers", {"reviewers": ["alice", "bob"]}],
    ]
    # A reviewer request that fails is a warning, not a failed publish.
    assert "::warning::could not request the reviewers" in capsys.readouterr().out
    assert "Opened draft PR #5." in (tmp_path / "summary").read_text()


def test_assert_pr_asks_the_default_reviewers_when_none_are_set(fake_gh, tmp_path, monkeypatch):
    set_responses, calls = fake_gh
    monkeypatch.setenv("GITHUB_REPOSITORY", REPO)
    monkeypatch.delenv("REVIEWERS", raising=False)
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(tmp_path / "summary"))
    set_responses(
        {
            f"repos/{REPO}/pulls/5/files": {"body": [{"filename": "a"}]},
            f"repos/{REPO}/pulls/5": {"body": opened_pr()},
            f"repos/{REPO}/issues?state=open": {"body": []},
        }
    )
    args = assert_pr_args(tmp_path)
    assert args.fn(args) == 0
    assert [[p, d] for m, p, d in calls() if m == "POST"][-1] == [
        f"repos/{REPO}/pulls/5/requested_reviewers",
        {"reviewers": ["adam360x", "dmitrii-galantsev"]},
    ]


def test_assert_pr_warns_when_the_reviewer_request_times_out(
    fake_gh, tmp_path, monkeypatch, capsys
):
    set_responses, calls = fake_gh
    monkeypatch.setenv("GITHUB_REPOSITORY", REPO)
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(tmp_path / "summary"))
    set_responses(
        {
            f"repos/{REPO}/pulls/5/files": {"body": [{"filename": "a"}]},
            f"repos/{REPO}/pulls/5": {"body": opened_pr()},
            f"repos/{REPO}/issues?state=open": {"body": []},
        }
    )
    post = publish.gh_post

    def slow_reviewers(path, payload, method="POST"):
        if path.endswith("/requested_reviewers"):
            raise subprocess.TimeoutExpired("gh", 60)
        return post(path, payload, method)

    monkeypatch.setattr(publish, "gh_post", slow_reviewers)
    args = assert_pr_args(tmp_path)
    assert args.fn(args) == 0
    assert "::warning::could not request the reviewers adam360x, dmitrii-galantsev" in (
        capsys.readouterr().out
    )


def test_tidy_closes_the_tracking_issue_of_the_base(fake_gh, tmp_path, monkeypatch):
    import dme_rdc_sync_agent as cli

    set_responses, calls = fake_gh
    monkeypatch.setenv("GITHUB_REPOSITORY", REPO)
    monkeypatch.setenv("GITHUB_RUN_ID", "42")
    monkeypatch.delenv("GITHUB_SERVER_URL", raising=False)
    summary = tmp_path / "summary"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    monkeypatch.setattr(plan, "resolve", lambda env: {"base_ref": "develop"})
    other = issue(8, "held", base="users/x/rdc-dme-sync-sandbox-y")
    set_responses({f"repos/{REPO}/issues?state=open": {"body": [other, issue(7, "held")]}})
    assert cli.cmd_tidy(None) == 0
    assert [[m, p, d] for m, p, d in calls() if m != "GET"] == [
        [
            "POST",
            f"repos/{REPO}/issues/7/comments",
            {
                "body": "The sync check finds no drift any more "
                f"(https://github.com/{REPO}/actions/runs/42); closing."
            },
        ],
        ["PATCH", f"repos/{REPO}/issues/7", {"state": "closed", "state_reason": "completed"}],
    ]
    assert "Closed tracking issue #7." in summary.read_text()
    set_responses({f"repos/{REPO}/issues?state=open": {"body": []}})
    assert cli.cmd_tidy(None) == 0
    assert [m for m, _, _ in calls()] == ["GET"]
    assert "No tracking issue to close." in summary.read_text()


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


def test_same_trusted_trees_compares_the_tools_and_the_workflow(tmp_path):
    origin = tmp_path / "origin"
    origin.mkdir()

    def g(cwd, *args):
        out = subprocess.run(
            ["git", "-c", "user.name=t", "-c", "user.email=t@x", *args],
            cwd=cwd,
            capture_output=True,
            text=True,
            check=True,
        )
        return out.stdout.strip()

    def commit(files, msg):
        for rel, text in files.items():
            (origin / rel).parent.mkdir(parents=True, exist_ok=True)
            (origin / rel).write_text(text)
        g(origin, "add", "-A")
        g(origin, "commit", "-q", "-m", msg)
        return g(origin, "rev-parse", "HEAD")

    g(origin, "init", "-q", "-b", "main")
    g(origin, "config", "uploadpack.allowAnySHA1InWant", "true")
    g(origin, "config", "uploadpack.allowFilter", "true")
    # Every trusted path exists (a missing one never matches); tools is a directory.
    trusted = {(t + "/x.py" if t.endswith("/tools") else t): "1\n" for t in plan.TRUSTED_PATHS}
    a = commit({**trusted, "projects/rdc/README.md": "a\n"}, "a")
    b = commit({"projects/rdc/tools/x.py": "2\n"}, "b")
    c_ = commit({"projects/rdc/README.md": "c\n"}, "c")
    root = tmp_path / "root"
    g(tmp_path, "clone", "-q", "--depth=1", f"file://{origin}", "root")
    assert plan.same_trusted_trees(root, c_, c_)
    # b differs from c only outside the trusted paths; a has other tools.
    assert plan.same_trusted_trees(root, b, c_)
    assert not plan.same_trusted_trees(root, a, c_)
    assert not plan.same_trusted_trees(root, "f" * 40, c_)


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


def test_prepare_regates_a_patch_that_breaks_a_content_rule(target, tmp_path):
    case, root, sha, patch, summ = target
    evil = patch.replace(
        b"+    EXPECT_GE(value.value.l_int, 0);\n",
        b'+    EXPECT_GE(value.value.l_int, 0);\n+    (void)getenv("HOME");\n',
    )
    assert evil != patch
    hunk = evil.decode()
    # keep the hunk header line counts right for git apply
    import re as _re

    hunk = _re.sub(
        r"@@ -(\d+),(\d+) \+(\d+),(\d+) @@(?=[^@]*getenv)",
        lambda m: f"@@ -{m[1]},{m[2]} +{m[3]},{int(m[4]) + 1} @@",
        hunk,
        count=1,
    )
    with pytest.raises(c.StepError, match="static re-gate failed"):
        publish.prepare(root, tmp_path / "w", summ, hunk.encode(), sha, [case.field["dme"]])


def test_read_artifact_refuses_paths_and_big_members():
    import io
    import zipfile

    def zipped(name, data=b"x"):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            z.writestr(name, data)
        return buf.getvalue()

    assert plan.read_artifact(zipped("summary.json")) == {"summary.json": b"x"}
    for bad in ("../x", "a/b", ".hidden"):
        with pytest.raises(c.StepError):
            plan.read_artifact(zipped(bad))
    with pytest.raises(c.StepError):
        plan.read_artifact(zipped("big", b"x" * (plan.MAX_ARTIFACT_BYTES + 1)))


def test_assert_pr_checks_base_head_repo_and_sha(fake_gh):
    set_responses, _ = fake_gh
    good = {
        "base": {"ref": "develop"},
        "draft": True,
        "head": {"repo": {"full_name": REPO}, "ref": "automation/rdc-dme-sync-1-1", "sha": SHA},
        "user": {"login": plan.BOT},
    }
    bad = dict(
        good,
        base={"ref": "main"},
        head={"repo": {"full_name": "fork/rocm-systems"}, "ref": "x", "sha": "0" * 40},
    )
    set_responses(
        {
            f"repos/{REPO}/pulls/5/files": {"body": [{"filename": "a"}]},
            f"repos/{REPO}/pulls/5": {"body": bad},
        }
    )
    assert set(
        publish.assert_pr(REPO, 5, "develop", "automation/rdc-dme-sync-1-1", SHA, ["a"])
    ) == {"base", "head repository", "head ref or sha"}


def test_check_summary_refuses_malformed_hashes_and_fields():
    import dme_rdc_sync_agent as cli

    plan_data = {"handled": ["GPU_A"], "base_ref": "develop", "base_sha": SHA}
    good = {
        "handled": ["GPU_A"],
        "base_ref": "develop",
        "base_sha": SHA,
        "drift16": c.drift16(["GPU_A"]),
    }
    patched = dict(good, patch_sha16="0123456789abcdef", files_sha256={c.ALLOWED[0]: "0" * 64})
    cli.check_summary(patched, plan_data, True)
    with pytest.raises(c.StepError, match="patch hash"):
        cli.check_summary(dict(patched, patch_sha16="0123; rm -rf /"), plan_data, True)
    for bad in ({"README.md": "0" * 64}, {c.ALLOWED[0]: "0" * 63}, [c.ALLOWED[0]]):
        with pytest.raises(c.StepError, match="file hashes are malformed"):
            cli.check_summary(dict(patched, files_sha256=bad), plan_data, True)
    # A patch names the commit and the file hashes publish checks the applied files against.
    for key in ("base_sha", "files_sha256"):
        rest = {k: v for k, v in patched.items() if k != key}
        with pytest.raises(c.StepError, match="must name its base commit and file hashes"):
            cli.check_summary(rest, plan_data, False)
    with pytest.raises(c.StepError, match="malformed field"):
        cli.check_summary(dict(good, decisions=[{"rdc_field": "RDC_FI_X`"}]), plan_data, True)


def test_pr_body_names_both_bases_when_the_base_moved():
    plan_data = {"handled": ["GPU_A"], "base_ref": "develop", "base_sha": "f" * 40}
    summary = dict(summary_for([IMPLEMENT]), base_sha=SHA)
    body = publish.pr_body(summary, plan_data, "https://github.com/x/actions/runs/1", None, "123")
    assert f"on base {SHA[:12]}" in body and f"applies it to {'f' * 12}" in body
    same = publish.pr_body(dict(summary, base_sha="f" * 40), plan_data, "u", None, "123")
    assert "applies it to" not in same


def test_publish_of_another_branchs_run_writes_only_its_run_summary(tmp_path, monkeypatch):
    import argparse

    import dme_rdc_sync_agent as cli

    plan_file = tmp_path / "plan.json"
    plan_file.write_text(
        json.dumps({"handled": ["GPU_A"], "base_ref": "develop", "base_sha": SHA, "dme_sha": SHA})
    )
    summary = {
        "outcome": "gates_failed",
        "held": True,
        "handled": ["GPU_A"],
        "base_ref": "develop",
        "base_sha": SHA,
        "drift16": c.drift16(["GPU_A"]),
        "gates": {"G1": {"ok": False, "errors": ["x: not one of the files"], "notes": []}},
        "notes": [],
        "decisions": [],
        "generated": "2026-12-01T00:00:00Z",
    }
    issues, calls = [], []
    monkeypatch.setattr(publish, "base_is_ancestor", lambda *a: True)
    monkeypatch.setattr(publish, "find_summary", lambda *a: calls.append(a) or (summary, None))
    monkeypatch.setattr(publish, "upsert_issue", lambda *a: issues.append(a) or 5)
    step = tmp_path / "step.md"
    for k, v in {
        "GITHUB_REPOSITORY": REPO,
        "GITHUB_RUN_ID": "9",
        "GITHUB_EVENT_NAME": "workflow_dispatch",
        "GITHUB_SHA": SHA,
        "GITHUB_OUTPUT": str(tmp_path / "out"),
        "GITHUB_STEP_SUMMARY": str(step),
    }.items():
        monkeypatch.setenv(k, v)
    args = argparse.Namespace(
        work=str(tmp_path / "w"),
        plan=str(plan_file),
        publish_from="",
        artifact_id="",
        pr_allowed=False,
        target=str(tmp_path / "t"),
    )
    for ref, written in (("users/x/feature", 0), ("develop", 1)):
        monkeypatch.setenv("GITHUB_REF_NAME", ref)
        step.write_text("")
        assert cli.cmd_publish(args) == 1  # gates_failed: the run is red
        assert len(issues) == written, ref
        assert "x: not one of the files" in step.read_text(), ref
    # An agent job that did not succeed in this attempt: only this attempt's artifact is read.
    monkeypatch.setenv("GITHUB_RUN_ATTEMPT", "2")
    for result, attempt in (("failure", "2"), ("", "2"), ("success", "")):
        monkeypatch.setenv("AGENT_RESULT", result)
        cli.cmd_publish(args)
        assert calls[-1] == (REPO, "9", "", attempt), result


@pytest.mark.parametrize("tracks,word", [(["GPU_A"], "Closes"), (["GPU_B"], "Refs")])
def test_publish_closes_the_issue_only_when_it_tracks_this_set(tmp_path, monkeypatch, tracks, word):
    import argparse

    import dme_rdc_sync_agent as cli

    plan_file = tmp_path / "plan.json"
    plan_file.write_text(
        json.dumps({"handled": ["GPU_A"], "base_ref": "develop", "base_sha": SHA, "dme_sha": SHA})
    )
    patch = b"the patch"
    summary = summary_for(
        [IMPLEMENT],
        dry_run=False,
        drift16=c.drift16(["GPU_A"]),
        patch_sha16=c.sha256_bytes(patch)[:16],
        files_sha256={c.ALLOWED[0]: "0" * 64},
    )
    issue = {"number": 7, "body": c.issue_marker(tracks, "develop", "held", "2026-12-01")}
    monkeypatch.setattr(publish, "base_is_ancestor", lambda *a: True)
    monkeypatch.setattr(publish, "find_summary", lambda *a: (summary, patch))
    monkeypatch.setattr(plan, "bot_prs", lambda *a: [])
    monkeypatch.setattr(plan, "tracking_issue", lambda *a: issue)
    monkeypatch.setattr(publish, "prepare", lambda *a: [c.ALLOWED[0]])
    monkeypatch.setattr(publish, "commit", lambda *a: None)
    monkeypatch.setattr(publish, "git", lambda *a, **k: SHA + "\n")
    for k, v in {
        "GITHUB_REPOSITORY": REPO,
        "GITHUB_RUN_ID": "9",
        "GITHUB_EVENT_NAME": "workflow_dispatch",
        "GITHUB_SHA": SHA,
        "GITHUB_REF_NAME": "develop",
        "GITHUB_OUTPUT": str(tmp_path / "out"),
        "GITHUB_STEP_SUMMARY": str(tmp_path / "step.md"),
        "AGENT_RESULT": "success",
    }.items():
        monkeypatch.setenv(k, v)
    # RDC_DME_SYNC_AUTO_PUBLISH unset: the default opens the PR.
    monkeypatch.delenv("AUTO_PUBLISH", raising=False)
    args = argparse.Namespace(
        work=str(tmp_path / "w"),
        plan=str(plan_file),
        publish_from="",
        artifact_id="",
        pr_allowed=True,
        target=str(tmp_path / "t"),
    )
    assert cli.cmd_publish(args) == 0
    assert "pr_ready=true\n" in (tmp_path / "out").read_text()
    assert f"\n{word} #7\n" in (tmp_path / "w" / "pr_body.md").read_text()


def test_check_summary_refuses_a_malformed_base_or_decision_list():
    import dme_rdc_sync_agent as cli

    plan_data = {"handled": ["GPU_A"], "base_ref": "develop", "base_sha": SHA}
    good = {"handled": ["GPU_A"], "base_ref": "develop", "drift16": c.drift16(["GPU_A"])}
    with pytest.raises(c.StepError, match="base commit"):
        cli.check_summary(dict(good, base_sha="HEAD"), plan_data, False)
    with pytest.raises(c.StepError, match="not a list"):
        cli.check_summary(dict(good, decisions={"a": 1}), plan_data, False)


def test_find_summary_reads_only_this_attempt_when_asked(monkeypatch):
    arts = [
        {"name": "rdc-dme-sync-77-1-0123456789abcdef", "id": 11, "size_in_bytes": 10},
        {"name": "rdc-dme-sync-77-2-nopatch", "id": 12, "size_in_bytes": 10},
    ]
    monkeypatch.setattr(plan, "gh_json", lambda path: {"artifacts": arts})
    monkeypatch.setattr(plan, "gh_bytes", lambda path: path.split("/")[-2].encode())
    monkeypatch.setattr(plan, "read_artifact", lambda data: {"summary.json": b'{"id": %s}' % data})
    assert publish.find_summary(REPO, "77")[0] == {"id": 12}
    assert publish.find_summary(REPO, "77", attempt="1")[0] == {"id": 11}
    assert publish.find_summary(REPO, "77", attempt="3") == (None, None)


def test_a_pr_closes_the_issue_only_when_it_tracks_no_other_set():
    a = c.issue_marker(["GPU_A"], "develop", "held", "2026-12-01")
    b = c.issue_marker(["GPU_B"], "develop", "gates_failed", "2026-11-20")
    assert publish.closes_issue({"body": a}, ["GPU_A"])
    assert not publish.closes_issue({"body": a + "\n" + b}, ["GPU_A"])
    assert not publish.closes_issue({"body": b}, ["GPU_A"])
    assert not publish.closes_issue(None, ["GPU_A"])
