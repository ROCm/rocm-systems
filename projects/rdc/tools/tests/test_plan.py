# Copyright (c) 2026 - present Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The check job's input rules, truth table, skip rules and the PR-time drift comparison."""

from __future__ import annotations

import datetime as dt
import json

import pytest
from conftest import c

from dme_sync import plan

SHA = "0123456789abcdef0123456789abcdef01234567"
TODAY = dt.date(2026, 12, 1)


def env(**kw):
    base = {
        "GITHUB_EVENT_NAME": "workflow_dispatch",
        "GITHUB_REF_NAME": "develop",
        "GITHUB_SHA": SHA,
        "GITHUB_RUN_ID": "100",
        "GITHUB_RUN_ATTEMPT": "1",
        "GITHUB_REPOSITORY": "ROCm/rocm-systems",
    }
    base.update({k: v for k, v in kw.items()})
    return base


def test_resolve_schedule_ignores_inputs():
    i = plan.resolve(env(GITHUB_EVENT_NAME="schedule", INPUT_DRY_RUN="true", INPUT_METRICS="GPU_X"))
    assert (i["dry_run"], i["metric_list"], i["base_ref"], i["model"]) == (
        False,
        [],
        "develop",
        "Claude-Opus-5-5",
    )


def test_resolve_with_an_empty_environment_fails():
    with pytest.raises(c.StepError):
        plan.resolve({})


@pytest.mark.parametrize(
    "kw",
    [
        {"INPUT_MODEL": "gpt-x"},
        {"INPUT_BASE": "main"},
        {"INPUT_BASE": "run-ref", "GITHUB_REF_NAME": "users/x/feature"},
        {"INPUT_PUBLISH_RUN_ID": "12a", "INPUT_PUBLISH_PATCH_SHA": "0123456789abcdef"},
        {"INPUT_PUBLISH_RUN_ID": "12", "INPUT_PUBLISH_PATCH_SHA": ""},
        {"INPUT_PUBLISH_RUN_ID": "12", "INPUT_PUBLISH_PATCH_SHA": "0123456789abcde"},
        {"INPUT_PUBLISH_RUN_ID": "12", "INPUT_PUBLISH_PATCH_SHA": "0123456789ABCDEF"},
        {"INPUT_PUBLISH_PATCH_SHA": "0123456789abcdef"},
        {
            "INPUT_PUBLISH_RUN_ID": "12",
            "INPUT_PUBLISH_PATCH_SHA": "0123456789abcdef",
            "INPUT_DRY_RUN": "true",
        },
        {
            "INPUT_PUBLISH_RUN_ID": "12",
            "INPUT_PUBLISH_PATCH_SHA": "0123456789abcdef",
            "INPUT_METRICS": "GPU_A",
        },
        {"INPUT_METRICS": ",".join(f"GPU_{i}" for i in range(9))},
        {"INPUT_METRICS": "GPU_A,gpu_b"},
        {"INPUT_METRICS": "GPU_A,GPU_A"},
    ],
)
def test_resolve_rejects(kw):
    with pytest.raises(c.StepError):
        plan.resolve(env(**kw))


def test_resolve_run_ref_only_from_a_sandbox_branch():
    i = plan.resolve(
        env(INPUT_BASE="run-ref", GITHUB_REF_NAME="users/a.b/rdc-dme-sync-sandbox-jpeg")
    )
    assert i["base_ref"] == "users/a.b/rdc-dme-sync-sandbox-jpeg"


def report(unmapped=(), stale=(), removed=()):
    return {
        "unmapped_dme_metrics": list(unmapped),
        "stale_mappings": [{"dme": s, "rdc": "RDC_FI_X", "issue": "x"} for s in stale],
        "removed_dme_metrics": list(removed),
    }


def compute(inputs_kw=None, rep=None, state=None, dme=None, rows=None):
    inputs = plan.resolve(env(**(inputs_kw or {})))
    return plan.compute(
        inputs,
        rep if rep is not None else report(["GPU_A"]),
        dme if dme is not None else {"GPU_A", "GPU_B"},
        rows or {},
        state or {"open_prs": [], "closed_prs": [], "issue": None},
        today=TODAY,
    )


def test_truth_table_agent_path():
    # Unset opens PRs: held mode is opt-in.
    p = compute()
    assert (p["run_agent"], p["publish"], p["pr_allowed"], p["held"]) == (True, True, True, False)
    p = compute({"AUTO_PUBLISH": "true"})
    assert (p["run_agent"], p["publish"], p["pr_allowed"], p["held"], p["tidy"]) == (
        True,
        True,
        True,
        False,
        False,
    )
    p = compute({"INPUT_DRY_RUN": "true"})
    assert (p["run_agent"], p["publish"], p["pr_allowed"], p["tidy"]) == (True, False, False, False)
    p = compute({"AUTO_PUBLISH": "false"})
    assert (p["run_agent"], p["publish"], p["pr_allowed"], p["held"]) == (True, True, False, True)
    # Another branch's tools against develop: held. A sandbox run against itself: not held.
    p = compute({"GITHUB_REF_NAME": "users/a.b/feature"})
    assert (p["run_agent"], p["publish"], p["pr_allowed"], p["held"]) == (True, True, False, True)
    p = compute(
        {
            "INPUT_BASE": "run-ref",
            "GITHUB_REF_NAME": "users/a.b/rdc-dme-sync-sandbox-jpeg",
            "AUTO_PUBLISH": "true",
        }
    )
    assert (p["pr_allowed"], p["held"]) == (True, False)
    # Nor does such a run close develop's tracking issue.
    assert compute({"GITHUB_REF_NAME": "users/a.b/feature"}, rep=report())["tidy"] is False
    assert compute(rep=report())["tidy"] is True
    # Unset or `true` opens PRs; `false` holds, and so does a typo.
    for value, held in (
        ("", False),
        ("TRUE", False),
        ("false", True),
        ("FALSE", True),
        (" false ", True),
        ("no", True),
        ("yes", True),
    ):
        assert compute({"AUTO_PUBLISH": value})["held"] is held, value
    p = compute(rep=report())
    assert (p["run_agent"], p["publish"], p["tidy"], p["drift"]) == (False, False, True, False)
    p = compute({"INPUT_DRY_RUN": "true"}, rep=report())
    assert p["tidy"] is False


def test_handled_set_is_the_first_eight_sorted_names():
    names = [f"GPU_M{i:02d}" for i in range(11)]
    p = compute(rep=report(unmapped=names[5:], stale=names[:3], removed=names[3:5]), dme=set(names))
    assert p["handled"] == names[:8] and p["deferred"] == names[8:]
    assert p["drift16"] == c.drift16(names[:8])


def test_a_held_back_set_does_not_starve_the_names_after_it():
    names = [f"GPU_M{i:02d}" for i in range(10)]
    first, second = names[:8], names[8:]
    at = (TODAY - dt.timedelta(days=12)).isoformat()
    rep = report(unmapped=names)

    def state(*markers, closed=()):
        body = "\n".join(c.issue_marker(m, "develop", o, at) for m, o in markers)
        return {"open_prs": [], "closed_prs": list(closed), "issue": {"body": body}}

    p = compute(rep=rep, dme=set(names), state=state((first, "all_missing")))
    assert (p["handled"], p["deferred"], p["skip_reason"]) == (second, first, "")
    assert p["run_agent"] is True
    # Both sets held back: the first one is reported as skipped.
    p = compute(
        rep=rep, dme=set(names), state=state((second, "gates_failed"), (first, "all_missing"))
    )
    assert (p["handled"], p["skip_reason"], p["run_agent"]) == (first, "same_outcome", False)
    # Any closed bot PR counts, not only the newest.
    closed = [{"body": c.pr_marker(second, "develop")}, {"body": c.pr_marker(first, "develop")}]
    p = compute(rep=rep, dme=set(names), state=state(closed=closed))
    assert (p["handled"], p["skip_reason"]) == (first, "closed_unmerged")
    # A held set keeps its turn: its issue holds the publish command.
    p = compute(rep=rep, dme=set(names), state=state((first, "held")))
    assert (p["handled"], p["skip_reason"], p["run_agent"]) == (first, "held", False)
    # force takes the first set; an open PR holds every set.
    p = compute({"INPUT_FORCE": "true"}, rep=rep, dme=set(names), state=state((first, "held")))
    assert (p["handled"], p["skip_reason"]) == (first, "")
    p = compute(rep=rep, dme=set(names), state={"open_prs": [{}], "closed_prs": [], "issue": None})
    assert (p["handled"], p["skip_reason"]) == (first, "open_pr")


def test_odd_names_count_as_drift_but_are_never_handled():
    p = compute(rep=report(unmapped=["GPU_A", "gpu-$(x)"]))
    assert p["handled"] == ["GPU_A"] and p["odd_names"] == 1
    p = compute(rep=report(unmapped=["bad name"]))
    assert (
        p["drift"] is True and p["handled"] == [] and p["run_agent"] is False and p["tidy"] is False
    )


def test_explicit_metrics_must_be_dme_metrics_or_dropped_rows():
    p = compute({"INPUT_METRICS": "GPU_B"}, rep=report(["GPU_A"]))
    assert p["handled"] == ["GPU_B"] and p["other_drift"] == ["GPU_A"]
    p = compute({"INPUT_METRICS": "GPU_GONE"}, rows={"GPU_GONE": {"status": "mapped"}})
    assert p["handled"] == ["GPU_GONE"]
    with pytest.raises(c.StepError):
        compute({"INPUT_METRICS": "GPU_NOWHERE"})


def pr(body, merged=False):
    return {"body": body, "merged_at": "x" if merged else None, "closed_at": "2026-11-01T00:00:00Z"}


def test_skip_rules():
    marker = c.pr_marker(["GPU_A"], "develop")
    assert (
        compute(state={"open_prs": [pr(marker)], "closed_prs": [], "issue": None})["skip_reason"]
        == "open_pr"
    )
    s = {"open_prs": [], "closed_prs": [pr(marker)], "issue": None}
    assert compute(state=s)["skip_reason"] == "closed_unmerged"
    s = {"open_prs": [], "closed_prs": [pr("no marker")], "issue": None}
    assert compute(state=s)["skip_reason"] == ""
    s = {"open_prs": [], "closed_prs": [pr(c.pr_marker(["GPU_B"], "develop"))], "issue": None}
    assert compute(state=s)["skip_reason"] == ""
    # force reruns a closed or failed drift set, but never opens a second PR
    forced = compute({"INPUT_FORCE": "true"}, state={"open_prs": [], "closed_prs": [pr(marker)]})
    assert forced["run_agent"] is True and forced["skip_reason"] == ""
    forced = compute({"INPUT_FORCE": "true"}, state={"open_prs": [pr(marker)]})
    assert forced["run_agent"] is False and forced["skip_reason"] == "open_pr"


@pytest.mark.parametrize(
    "outcome,days,skipped",
    [
        ("gates_failed", 27, "same_outcome"),
        ("gates_failed", 28, ""),
        ("all_missing", 3, "same_outcome"),
        ("held", 13, "held"),
        ("held", 14, ""),
        ("gateway_error", 1, ""),
        ("sandbox_error", 1, ""),
        # Dated after today: no run wrote it.
        ("gates_failed", -1, ""),
        ("held", -1, ""),
    ],
)
def test_issue_marker_retry_windows(outcome, days, skipped):
    at = (TODAY - dt.timedelta(days=days)).isoformat()
    issue = {"body": c.issue_marker(["GPU_A"], "develop", outcome, at)}
    p = compute(state={"open_prs": [], "closed_prs": [], "issue": issue})
    assert p["skip_reason"] == skipped
    assert p["run_agent"] is (not skipped)


def test_publish_from_path():
    kw = {
        "INPUT_PUBLISH_RUN_ID": "77",
        "INPUT_PUBLISH_PATCH_SHA": "0123456789abcdef",
        "AUTO_PUBLISH": "false",
    }
    src = {"ok": True, "artifact_id": 9, "summary": {"handled": ["GPU_A"]}}
    p = compute(kw, state={"open_prs": [], "closed_prs": [], "issue": None, "source": src})
    assert (p["run_agent"], p["publish"], p["pr_allowed"], p["publish_from"]) == (
        False,
        True,
        True,
        "77",
    )
    assert p["publish_from_artifact_id"] == "9" and p["tidy"] is False
    p = compute(kw, state={"open_prs": [pr("x")], "issue": None, "source": src})
    assert (p["publish"], p["skip_reason"]) == (False, "open_pr")
    with pytest.raises(c.StepError):
        compute(kw, state={"open_prs": [], "source": {"ok": False, "why": "the patch differs"}})


def test_mapping_errors_name_no_metric():
    ok = '{"mappings": [{"dme": "GPU_A", "status": "mapped", "rdc": "RDC_FI_A"}]}'
    assert plan.mapping_errors(ok) == []
    for rdc in ("", None, 7):
        row = {"dme": "GPU_A", "status": "mapped", "rdc": rdc}
        assert plan.mapping_errors(json.dumps({"mappings": [row]})) == [
            "mapping row 0 is mapped to no RDC field"
        ]
    assert plan.mapping_errors(json.dumps({"mappings": [{"dme": "GPU_A", "status": "mapped"}]}))
    assert plan.mapping_errors("{") and "not JSON" in plan.mapping_errors("{")[0]
    errs = plan.mapping_errors(
        json.dumps(
            {
                "mappings": [
                    {"dme": "GPU_A", "status": "maybe"},
                    {"dme": "GPU_A", "status": "mapped", "rdc": "RDC_FI_A"},
                    {},
                ]
            }
        )
    )
    assert len(errs) == 3


def test_introduced_drift_compares_by_name_per_category():
    base = report(unmapped=["GPU_A"], stale=["GPU_S"])
    head = report(unmapped=["GPU_A", "GPU_B"], stale=["GPU_S"], removed=["GPU_R"])
    assert plan.introduced_drift(base, head) == {
        "unmapped_dme_metrics": ["GPU_B"],
        "stale_mappings": [],
        "removed_dme_metrics": ["GPU_R"],
    }
    assert not any(plan.introduced_drift(head, base).values())
