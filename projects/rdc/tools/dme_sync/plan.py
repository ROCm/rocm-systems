# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT
"""What a run does: inputs, drift, skip rules and the job outputs (the `check` job)."""

from __future__ import annotations

import datetime as dt
import io
import json
import os
import re
import subprocess
import urllib.parse
import zipfile
from pathlib import Path

from . import common as c

WORKFLOW_PATH = ".github/workflows/rdc-dme-sync-check.yml"
BOT = "systems-assistant[bot]"
ISSUE_BOT = "github-actions[bot]"
LABEL = "rdc-dme-sync"
TRUSTED_PATHS = (
    WORKFLOW_PATH,
    "projects/rdc/tools",
    "projects/rdc/.clang-format",
    "projects/rdc/.codespellrc",
    "projects/rdc/pyproject.toml",
)
MAX_ARTIFACT_BYTES = 8 * 1024 * 1024
FAILED_RETRY_DAYS = 28
HELD_RETRY_DAYS = 14


def resolve(env: dict) -> dict:
    """Normalized inputs; a scheduled run has none."""

    def flag(name: str) -> bool:
        return env.get(name, "").strip().lower() == "true"

    event = env.get("GITHUB_EVENT_NAME", "")
    if event not in ("schedule", "workflow_dispatch"):
        raise c.StepError(f"unexpected event {event!r}")
    dispatch = event == "workflow_dispatch"
    inputs = {
        "event": event,
        "metrics": env.get("INPUT_METRICS", "").strip() if dispatch else "",
        "dry_run": flag("INPUT_DRY_RUN") if dispatch else False,
        "model": (env.get("INPUT_MODEL", "").strip() if dispatch else "")
        or env.get("DEFAULT_MODEL", "")
        or c.MODELS[0],
        "force": flag("INPUT_FORCE") if dispatch else False,
        "base": (env.get("INPUT_BASE", "").strip() if dispatch else "") or "develop",
        "publish_run_id": env.get("INPUT_PUBLISH_RUN_ID", "").strip() if dispatch else "",
        "publish_patch_sha": env.get("INPUT_PUBLISH_PATCH_SHA", "").strip() if dispatch else "",
        "ref_name": env.get("GITHUB_REF_NAME", ""),
        "sha": env.get("GITHUB_SHA", ""),
        "run_id": env.get("GITHUB_RUN_ID", ""),
        "run_attempt": env.get("GITHUB_RUN_ATTEMPT", "1"),
        "repo": env.get("GITHUB_REPOSITORY", ""),
        "auto_publish": c.auto_publish(env.get("AUTO_PUBLISH")),
    }
    if inputs["model"] not in c.MODELS:
        raise c.StepError("model must be one of " + ", ".join(c.MODELS))
    if inputs["base"] not in ("develop", "run-ref"):
        raise c.StepError("base must be develop or run-ref")
    if inputs["base"] == "run-ref":
        if not c.SANDBOX_REF_RE.fullmatch(inputs["ref_name"]):
            raise c.StepError(
                "base run-ref is only for users/<name>/rdc-dme-sync-sandbox-<slug> branches"
            )
        inputs["base_ref"] = inputs["ref_name"]
    else:
        inputs["base_ref"] = "develop"
    if inputs["publish_run_id"]:
        if not c.RUN_ID_RE.fullmatch(inputs["publish_run_id"]):
            raise c.StepError("publish_run_id must be a run id (digits)")
        if not c.SHA16_RE.fullmatch(inputs["publish_patch_sha"]):
            raise c.StepError(
                "publish_patch_sha must be the 16 lowercase hex characters the source run printed"
            )
        if inputs["dry_run"]:
            raise c.StepError("publish_run_id and dry_run cannot be combined")
        if inputs["metrics"]:
            raise c.StepError("publish_run_id and metrics cannot be combined")
    elif inputs["publish_patch_sha"]:
        raise c.StepError("publish_patch_sha needs publish_run_id")
    metrics = [m.strip() for m in inputs["metrics"].split(",") if m.strip()]
    if len(metrics) > c.MAX_METRICS:
        raise c.StepError(f"at most {c.MAX_METRICS} metrics per run")
    bad = [m for m in metrics if not c.METRIC_RE.fullmatch(m)]
    if bad:
        raise c.StepError(f"{len(bad)} metric name(s) are not GPU_*/PCIE_* names")
    if len(set(metrics)) != len(metrics):
        raise c.StepError("a metric is listed twice")
    inputs["metric_list"] = metrics
    return inputs


STATUSES = ("mapped", "missing", "skipped")
DRIFT_KEYS = ("unmapped_dme_metrics", "stale_mappings", "removed_dme_metrics")


def mapping_errors(text: str) -> list[str]:
    """Mapping errors that name no drift metric; they fail a PR whatever its base has."""
    try:
        data = json.loads(text)
    except json.JSONDecodeError as e:
        return [f"the mapping is not JSON ({e.msg}, line {e.lineno})"]
    rows = data.get("mappings") if isinstance(data, dict) else None
    if not isinstance(rows, list):
        return ["the mapping has no mappings list"]
    errors, seen = [], set()
    for i, row in enumerate(rows):
        if not isinstance(row, dict) or not isinstance(row.get("dme"), str):
            errors.append(f"mapping row {i} has no dme name")
            continue
        if row.get("status") not in STATUSES:
            errors.append(f"mapping row {i} has an invalid status")
        elif row["status"] == "mapped" and not (isinstance(row.get("rdc"), str) and row["rdc"]):
            # The stale-field check skips an empty field, so the row would track nothing.
            errors.append(f"mapping row {i} is mapped to no RDC field")
        if row["dme"] in seen:
            errors.append(f"mapping row {i} repeats a metric")
        seen.add(row["dme"])
    return errors


def report_names(report: dict, key: str) -> set[str]:
    return {x.get("dme") if isinstance(x, dict) else x for x in report.get(key) or []}


def introduced_drift(base: dict, head: dict) -> dict[str, list[str]]:
    """Per drift category, the metric names the head reports and the base does not."""
    return {k: sorted(report_names(head, k) - report_names(base, k)) for k in DRIFT_KEYS}


def drift_names(report: dict) -> tuple[list[str], int]:
    names = set(report.get("unmapped_dme_metrics") or [])
    names |= {s.get("dme") for s in report.get("stale_mappings") or [] if isinstance(s, dict)}
    names |= set(report.get("removed_dme_metrics") or [])
    good = sorted(n for n in names if isinstance(n, str) and c.METRIC_RE.fullmatch(n))
    return good, len(names) - len(good)


def compute(
    inputs: dict,
    report: dict,
    dme_metrics: set[str],
    mapped_rows: dict,
    state: dict,
    today: dt.date | None = None,
) -> dict:
    """The plan: pure function of the inputs, the sync report and the GitHub state."""
    today = today or dt.date.today()
    names, odd = drift_names(report)
    removed = set(report.get("removed_dme_metrics") or [])
    plan = {
        "base_ref": inputs["base_ref"],
        "drift": bool(names) or odd > 0,
        "drift_names": names,
        "odd_names": odd,
        "handled": [],
        "deferred": [],
        "other_drift": [],
        "skip_reason": "",
        "publish_from": "",
        "publish_from_artifact_id": "",
    }
    if inputs["publish_run_id"]:
        source = state.get("source") or {}
        if not source.get("ok"):
            raise c.StepError(
                "publish_run_id: " + source.get("why", "the source run cannot be published")
            )
        if state.get("open_prs"):
            plan["skip_reason"] = "open_pr"
        else:
            plan["publish_from"] = inputs["publish_run_id"]
            plan["publish_from_artifact_id"] = str(source["artifact_id"])
            plan["handled"] = source["summary"]["handled"]
    elif inputs["metric_list"]:
        for m in inputs["metric_list"]:
            if m not in dme_metrics and m not in removed and m not in mapped_rows:
                raise c.StepError(f"{m}: neither a DME metric nor a mapped row DME dropped")
        plan["handled"] = list(inputs["metric_list"])
        plan["other_drift"] = [n for n in names if n not in plan["handled"]]
    else:
        # A set of MAX_METRICS names that failed or whose PR was closed does not starve the names
        # after it: the run moves on to the next set. A held set keeps its turn (its issue holds
        # the publish command), and an open PR holds every set.
        batches = [names[i : i + c.MAX_METRICS] for i in range(0, len(names), c.MAX_METRICS)]
        chosen = batches[0] if batches else []
        if not inputs["force"]:
            for batch in batches:
                probe = {"drift16": c.drift16(batch), "base_ref": inputs["base_ref"]}
                if skip_reason(probe, state, today) not in ("same_outcome", "closed_unmerged"):
                    chosen = batch
                    break
        plan["handled"] = chosen
        plan["deferred"] = [n for n in names if n not in chosen]
    marker = c.drift16(plan["handled"]) if plan["handled"] else ""
    plan["drift16"] = marker
    if plan["handled"] and not inputs["publish_run_id"]:
        why = skip_reason(plan, state, today)
        # force reruns a closed, failed or held drift set; it never opens a second PR.
        plan["skip_reason"] = why if (why == "open_pr" or not inputs["force"]) else ""
    run_agent = bool(plan["handled"]) and not inputs["publish_run_id"] and not plan["skip_reason"]
    publish_from = bool(plan["publish_from"])
    # A run of another branch's tools against develop never publishes by itself, and leaves
    # develop's tracking issue (its skip markers) alone.
    foreign = inputs["base_ref"] == "develop" and inputs["ref_name"] != "develop"
    held = not inputs["auto_publish"] or foreign
    plan.update(
        run_agent=run_agent,
        held=held,
        publish=(run_agent and not inputs["dry_run"]) or publish_from,
        pr_allowed=publish_from or (run_agent and not inputs["dry_run"] and not held),
        tidy=not inputs["dry_run"]
        and not plan["drift"]
        and not run_agent
        and not inputs["publish_run_id"]
        and not foreign,
    )
    return plan


def skip_reason(plan: dict, state: dict, today: dt.date) -> str:
    if state.get("open_prs"):
        return "open_pr"
    for pr in state.get("closed_prs") or []:
        m = c.parse_marker(pr.get("body"))
        if m and m["drift"] == plan["drift16"] and m["base"] == plan["base_ref"]:
            return "closed_unmerged"
    issue = state.get("issue") or {}
    for m in c.parse_markers(issue.get("body")):
        if m["drift"] == plan["drift16"] and m.get("outcome") and m.get("at"):
            try:
                age = (today - dt.date.fromisoformat(m["at"])).days
            except ValueError:
                age = 10**6
            # Runs date their markers in UTC, never after today: a later date holds nothing back.
            if m["outcome"] in ("all_missing", "gates_failed") and 0 <= age < FAILED_RETRY_DAYS:
                return "same_outcome"
            if m["outcome"] == "held" and 0 <= age < HELD_RETRY_DAYS:
                return "held"
    return ""


# ---------------------------------------------------------------------------
# GitHub state (gh api with the job's read-only GITHUB_TOKEN)
# ---------------------------------------------------------------------------
def gh_json(path: str, timeout: int = 60):
    proc = subprocess.run(
        ["gh", "api", "-H", "Accept: application/vnd.github+json", path],
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    if proc.returncode != 0:
        raise c.StepError(f"GitHub API call failed: {path.split('?')[0]}")
    return json.loads(proc.stdout)


def gh_bytes(path: str, timeout: int = 120) -> bytes:
    proc = subprocess.run(["gh", "api", path], capture_output=True, timeout=timeout, check=False)
    if proc.returncode != 0:
        raise c.StepError(f"GitHub API call failed: {path.split('?')[0]}")
    return proc.stdout


def _ours(pr: dict, base: str) -> bool:
    return (
        (pr.get("user") or {}).get("login") == BOT
        and (pr.get("head") or {}).get("ref", "").startswith(c.BRANCH_PREFIX)
        and (pr.get("base") or {}).get("ref") == base
    )


def bot_prs(repo: str, base: str, state: str) -> list[dict]:
    """This workflow's PRs against base. The pulls list returns at most 100 PRs and develop has
    hundreds open, so search finds the rest: every open PR of the app, and its closed PRs with
    the label (every unmerged one: each drift set has its own). The newest page of the list
    covers PRs the search index does not have yet."""
    found = {}
    recent = (
        f"repos/{repo}/pulls?state={state}&base={base}&per_page=100&sort=updated&direction=desc"
    )
    for p in gh_json(recent):
        if _ours(p, base):
            found[p["number"]] = p
    q = f"repo:{repo} is:pr is:{state} base:{base} author:app/{BOT.removesuffix('[bot]')}"
    if state == "closed":
        q += f" label:{LABEL}"
    items: list[dict] = []
    for page in range(1, 11):
        query = urllib.parse.urlencode({"q": q, "per_page": 100, "page": page})
        res = gh_json(f"search/issues?{query}")
        if res.get("incomplete_results"):
            raise c.StepError("the PR search returned incomplete results; try again")
        batch = res.get("items") or []
        items += batch
        if len(batch) < 100:
            break
    # The app opens other automation PRs too: an open one is this workflow's if it has its title
    # (publish.pr_title) or its label (a person may rename it). The closed query asks for the label.
    if state != "closed":
        items = [
            i
            for i in items
            if re.match(r"(feat|fix|chore)\(rdc\): ", str(i.get("title") or ""))
            or LABEL in {str((x or {}).get("name")) for x in i.get("labels") or []}
        ]
    if state == "closed":
        items = [i for i in items if not (i.get("pull_request") or {}).get("merged_at")]
        items.sort(key=lambda i: i.get("closed_at") or "", reverse=True)
    for item in items:
        if item.get("number") in found:
            continue
        p = gh_json(f"repos/{repo}/pulls/{int(item['number'])}")
        if _ours(p, base):
            found[p["number"]] = p
    out = list(found.values())
    if state == "closed":
        out = [p for p in out if not p.get("merged_at")]
        out.sort(key=lambda p: p.get("closed_at") or "", reverse=True)
    return out


def tracking_issue(repo: str, base: str) -> dict | None:
    issues = gh_json(f"repos/{repo}/issues?state=open&labels={LABEL}&per_page=100")
    for i in issues:
        if (i.get("user") or {}).get("login") != ISSUE_BOT or i.get("pull_request"):
            continue
        m = c.parse_marker(i.get("body"))
        if m and m["base"] == base:
            return i
    return None


def read_artifact(data: bytes) -> dict:
    """{name: bytes} of an artifact zip, refusing anything but flat, small members."""
    out = {}
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        total = 0
        for info in z.infolist():
            if "/" in info.filename or "\\" in info.filename or info.filename.startswith("."):
                raise c.StepError("artifact holds unexpected paths")
            total += info.file_size
            if total > MAX_ARTIFACT_BYTES:
                raise c.StepError("artifact too large")
            out[info.filename] = z.read(info)
    return out


def source_run(repo: str, run_id: str, patch_sha: str, inputs: dict, tools_root: Path) -> dict:
    """Checks a publish_run_id source run; returns {ok, why} or {ok, artifact_id, summary}."""
    run = gh_json(f"repos/{repo}/actions/runs/{run_id}")
    if run.get("path") != WORKFLOW_PATH:
        return {"ok": False, "why": "not a run of this workflow"}
    if run.get("event") not in ("schedule", "workflow_dispatch"):
        return {"ok": False, "why": "not a scheduled or dispatched run"}
    if run.get("conclusion") != "success":
        return {"ok": False, "why": "the source run did not succeed"}
    created = dt.datetime.fromisoformat(
        run.get("created_at", "1970-01-01T00:00:00Z").replace("Z", "+00:00")
    )
    if dt.datetime.now(dt.timezone.utc) - created > dt.timedelta(days=14):
        return {"ok": False, "why": "the source run is older than 14 days"}
    if run.get("head_branch") != inputs["ref_name"]:
        return {"ok": False, "why": "the source run ran on another branch"}
    head_sha = run.get("head_sha", "")
    if not c.SHA40_RE.fullmatch(head_sha) or not same_trusted_trees(
        tools_root, head_sha, inputs["sha"]
    ):
        return {"ok": False, "why": "the source run used different workflow or tools files"}
    arts = gh_json(f"repos/{repo}/actions/runs/{run_id}/artifacts?per_page=100").get(
        "artifacts", []
    )
    pattern = re.compile(rf"^rdc-dme-sync-{run_id}-([0-9]+)-{patch_sha}$")
    matches = [
        (int(pattern.match(a["name"]).group(1)), a)
        for a in arts
        if pattern.match(a.get("name", "")) and not a.get("expired")
    ]
    if not matches:
        return {"ok": False, "why": "no artifact of that run carries that patch"}
    _, art = max(matches, key=lambda x: x[0])
    if int(art.get("size_in_bytes", 0)) > MAX_ARTIFACT_BYTES:
        return {"ok": False, "why": "artifact too large"}
    files = read_artifact(gh_bytes(f"repos/{repo}/actions/artifacts/{art['id']}/zip"))
    patch, summary_raw = files.get("patch.diff"), files.get("summary.json")
    if patch is None or summary_raw is None:
        return {"ok": False, "why": "the artifact has no patch"}
    if c.sha256_bytes(patch)[:16] != patch_sha:
        return {"ok": False, "why": "the patch differs from the one you read"}
    summary = json.loads(summary_raw)
    held = summary.get("held")
    if not (summary.get("dry_run") is True or held is True or not isinstance(held, bool)):
        return {"ok": False, "why": "the source run was neither a dry run nor held"}
    if summary.get("outcome") not in ("pr", "held"):
        return {"ok": False, "why": "the source run did not end with a patch"}
    if summary.get("base_ref") != inputs["base_ref"]:
        return {"ok": False, "why": "the source run targeted another base"}
    handled = summary.get("handled")
    if not isinstance(handled, list) or not all(
        isinstance(m, str) and c.METRIC_RE.fullmatch(m) for m in handled
    ):
        return {"ok": False, "why": "the source summary is malformed"}
    return {"ok": True, "artifact_id": int(art["id"]), "summary": summary}


def same_trusted_trees(root: Path, a: str, b: str) -> bool:
    def git(*args):
        return subprocess.run(
            ["git", *args], cwd=root, capture_output=True, text=True, timeout=300, check=False
        )

    if a != b:
        if (
            git("fetch", "--depth=1", "--no-tags", "--filter=blob:none", "origin", a).returncode
            != 0
        ):
            return False
    for path in TRUSTED_PATHS:
        x, y = git("rev-parse", f"{a}:{path}"), git("rev-parse", f"{b}:{path}")
        if x.returncode != 0 or y.returncode != 0 or x.stdout.strip() != y.stdout.strip():
            return False
    return True


def gather(inputs: dict, tools_root: Path) -> dict:
    repo, base = inputs["repo"], inputs["base_ref"]
    state = {
        "open_prs": bot_prs(repo, base, "open"),
        "closed_prs": bot_prs(repo, base, "closed"),
        "issue": tracking_issue(repo, base),
    }
    if inputs["publish_run_id"]:
        state["source"] = source_run(
            repo, inputs["publish_run_id"], inputs["publish_patch_sha"], inputs, tools_root
        )
    return state


def emit_all(inputs: dict, plan: dict, base_sha: str, dme_sha: str) -> None:
    b = lambda v: "true" if v else "false"  # noqa: E731
    c.emit("run_agent", b(plan["run_agent"]))
    c.emit("publish", b(plan["publish"]))
    c.emit("pr_allowed", b(plan["pr_allowed"]))
    c.emit("held", b(plan["held"]))
    c.emit("tidy", b(plan["tidy"]))
    c.emit("dry_run", b(inputs["dry_run"]))
    c.emit("base_ref", plan["base_ref"])
    c.emit("base_sha", base_sha)
    c.emit("dme_sha", dme_sha)
    c.emit("model", inputs["model"])
    c.emit("metrics", ",".join(plan["handled"]))
    c.emit("publish_from", plan["publish_from"])
    c.emit("publish_from_artifact_id", plan["publish_from_artifact_id"])
    c.emit("plan_artifact_name", f"dme-sync-plan-{inputs['run_id']}-{inputs['run_attempt']}")


def job_summary(lines: list[str]) -> None:
    path = os.environ.get("GITHUB_STEP_SUMMARY")
    text = "\n".join(lines) + "\n"
    if path:
        with open(path, "a", encoding="utf-8") as f:
            f.write(text)
    else:
        print(text)
