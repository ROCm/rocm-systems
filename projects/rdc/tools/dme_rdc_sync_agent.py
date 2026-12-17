#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT
"""Steps of the RDC-DME metric sync workflow (.github/workflows/rdc-dme-sync-check.yml).

    resolve   the check job's first step: validate the inputs, output the target branch
    plan      the check job: inputs, drift, skip rules -> job outputs and the plan artifact
    pr-check  pull requests: fail only on DME sync drift the PR introduces
    run       the agent job (root, in the job container): rounds of the agent + gates -> artifact
    validate  run the gates on two trees (local use and tests)
    publish   the publish job: re-check and commit the patch, write the PR or the tracking issue
    assert-pr the publish job, after the PR is opened: check what was opened
    tidy      close the tracking issue when there is no drift

See README.md next to this file.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from dme_sync import common as c  # noqa: E402
from dme_sync import gates, plan, publish  # noqa: E402


def bool_arg(value: str) -> bool:
    if value not in ("true", "false"):
        raise argparse.ArgumentTypeError("true or false")
    return value == "true"


def cmd_resolve(args) -> int:
    inputs = plan.resolve(os.environ)
    c.emit("base_ref", inputs["base_ref"])
    return 0


def cmd_pr_check(args) -> int:
    sync = c.load_sync_check(Path(args.sync_check))
    head_root, base_root, dme = Path(args.head), Path(args.base), Path(args.dme)
    errors = plan.mapping_errors((head_root / c.MAPPING).read_text())
    reports = {}
    for side, root in (("base", base_root), ("head", head_root)):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "report.json"
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    sync.run_check(root / c.HEADER, root / c.MAPPING, dme, out)
                reports[side] = json.loads(out.read_text())
            except Exception as e:  # noqa: BLE001 - any failure of the tool on that tree
                if side == "head":
                    errors.append(f"the sync check failed on this PR's tree ({type(e).__name__})")
                reports[side] = {}
    new = plan.introduced_drift(reports["base"], reports["head"])
    lines = ["## RDC-DME metric sync: PR check", ""]
    for key, names in new.items():
        shown = [n for n in names if c.METRIC_RE.fullmatch(n or "")]
        if names:
            other = len(names) - len(shown)
            lines.append(
                f"- new {key}: {', '.join(shown) or '-'}"
                + (f" (+{other} other names)" if other else "")
            )
    before = {k: len(plan.report_names(reports["base"], k)) for k in plan.DRIFT_KEYS}
    lines.append(
        "- drift the base already has: " + ", ".join(f"{k} {n}" for k, n in before.items())
    )
    if not reports["base"]:
        lines.append("- note: the sync check could not run on the base, so all drift counts as new")
    lines += [f"- error: {e}" for e in errors]
    plan.job_summary(lines)
    print("\n".join(lines))
    if errors or any(new.values()):
        raise c.StepError(
            "this PR introduces DME sync drift or mapping errors (see the job summary)"
        )
    return 0


def cmd_plan(args) -> int:
    inputs = plan.resolve(os.environ)
    report = json.loads(Path(args.report).read_text())
    sync = c.load_sync_check(Path(args.sync_check))
    dme_metrics = set(sync.parse_dme_metrics_from_go(Path(args.dme)))
    rows = gates.mapping_rows((Path(args.target) / c.MAPPING).read_text())
    state = (
        plan.gather(inputs, Path(args.tools))
        if not args.offline
        else json.loads(Path(args.offline).read_text())
    )
    result = plan.compute(inputs, report, dme_metrics, rows, state)
    if result["odd_names"] and not result["handled"]:
        raise c.StepError(
            f"{result['odd_names']} drifted DME name(s) are not GPU_*/PCIE_* names: map them by hand"
        )
    base_sha = args.base_sha
    if not c.SHA40_RE.fullmatch(base_sha) or not c.SHA40_RE.fullmatch(args.dme_sha):
        raise c.StepError("base_sha and dme_sha must be full commit ids")
    plan.emit_all(inputs, result, base_sha, args.dme_sha)
    out = {
        k: result[k]
        for k in (
            "base_ref",
            "handled",
            "deferred",
            "other_drift",
            "drift_names",
            "drift",
            "drift16",
            "skip_reason",
            "publish_from",
            "held",
        )
    }
    out.update(
        base_sha=base_sha,
        dme_sha=args.dme_sha,
        model=inputs["model"],
        dry_run=inputs["dry_run"],
        event=inputs["event"],
        ref_name=inputs["ref_name"] if c.REF_RE.fullmatch(inputs["ref_name"]) else "",
        odd_names=result["odd_names"],
    )
    Path(args.out).write_text(json.dumps(out, indent=2) + "\n")
    plan.job_summary(
        [
            "## RDC-DME metric sync: plan",
            "",
            f"- base: {result['base_ref']} ({base_sha[:12]}), DME {args.dme_sha[:12]}",
            f"- drift: {len(result['drift_names'])} metric(s)"
            + (f", {result['odd_names']} unusual name(s)" if result["odd_names"] else ""),
            f"- handled this run: {', '.join(result['handled']) or 'none'}",
            f"- deferred: {len(result['deferred'])}; other drift: {len(result['other_drift'])}",
            f"- agent: {'runs' if result['run_agent'] else 'skipped'}"
            + (f" ({result['skip_reason']})" if result["skip_reason"] else ""),
            f"- publish: {result['publish']}, PR allowed: {result['pr_allowed']}, held: {result['held']}",
        ]
    )
    return 0


def cmd_run(args) -> int:
    from dme_sync import driver

    layout = driver.Layout(Path(args.run))
    metrics = [m for m in args.metrics.split(",") if m]
    if (
        not metrics
        or len(metrics) > c.MAX_METRICS
        or not all(c.METRIC_RE.fullmatch(m) for m in metrics)
    ):
        raise c.StepError("metrics must be 1-8 GPU_*/PCIE_* names")
    try:
        summary = driver.run(
            layout,
            metrics,
            args.model,
            args.port,
            args.proxy_pid,
            args.base_ref,
            args.base_sha,
            args.dme_sha,
            args.dry_run,
            args.held,
            job_start=args.job_start,
        )
    except Exception as e:  # noqa: BLE001 - every failure still ends in a summary
        internal = not isinstance(e, c.StepError)
        if internal:
            # Only the log says where it failed; the workflow prints this inside a
            # stop-commands window, so no line of it acts as a workflow command.
            traceback.print_exc()
        summary = {
            "outcome": "agent_failed" if internal else "sandbox_error",
            "held": True,
            "dry_run": args.dry_run,
            "base_ref": args.base_ref,
            "base_sha": args.base_sha,
            "dme_sha": args.dme_sha,
            "handled": metrics,
            "drift16": c.drift16(metrics),
            "notes": [
                f"internal error: {type(e).__name__}" if internal else c.sanitize(str(e), 200)
            ],
            "decisions": [],
            "gates": {},
        }
    name, out = driver.package(layout, summary, args.run_id, args.attempt)
    c.emit("outcome", summary["outcome"])
    c.emit("held", "true" if summary.get("held") else "false")
    c.emit("artifact_name", name)
    c.emit("artifact_dir", str(out))
    plan.job_summary(
        [
            "## RDC-DME metric sync: agent",
            "",
            f"- outcome: **{summary['outcome']}**" + (" (held)" if summary.get("held") else ""),
            f"- patch: {summary.get('patch_sha16', 'none')}",
            f"- rounds {summary.get('rounds', 0)}, turns {summary.get('turns', 0)}, requests {summary.get('requests', [])}"
            f", cost {summary.get('cost_usd', 0)} USD"
            + ("" if summary.get("cost_known") else " (not reported)"),
            *[
                f"- gate {k}: {'pass' if v['ok'] else 'FAIL'}"
                for k, v in (summary.get("gates") or {}).items()
            ],
            *[f"- note: {n}" for n in summary.get("notes") or []],
        ]
    )
    return 0


def cmd_validate(args) -> int:
    from dme_sync import driver, runner

    summary = json.loads(Path(args.summary).read_text()) if args.summary else None
    run = (
        runner.Runner(Path(args.base), Path(args.head), Path(args.scratch))
        if args.scratch
        else None
    )
    ctx = gates.Ctx(
        base=Path(args.base),
        head=Path(args.head),
        handled=args.metrics.split(","),
        summary=summary,
        runner=run,
    )
    only = tuple(args.only.split(",")) if args.only else None
    # G4 compares the change's enumerator values with the base header's, as the agent job does.
    wants_g4 = run is not None and (only is None or "G4" in only)
    base_values = driver.base_enum_values(Path(args.base), Path(args.scratch)) if wants_g4 else None
    res = gates.validate(ctx, only=only, base_values=base_values)
    if "G4" in res and base_values is None:
        res["G4"]["notes"].append("the base header's values were not read: pass --scratch")
    print(json.dumps(res, indent=2))
    return 0 if all(r["ok"] for r in res.values()) else 1


def check_summary(summary: dict, plan_data: dict, agent_path: bool) -> None:
    """The summary belongs to this plan: its metrics, its base and a marker that matches them."""
    handled = plan_data.get("handled") or []
    if summary.get("handled") != handled or not all(
        isinstance(m, str) and c.METRIC_RE.fullmatch(m) for m in handled
    ):
        raise c.StepError("the summary handles other metrics than the plan")
    if summary.get("base_ref") != plan_data.get("base_ref"):
        raise c.StepError("the summary was made for another base")
    if agent_path and summary.get("base_sha") != plan_data.get("base_sha"):
        raise c.StepError("the summary was made for another base commit")
    drift = str(summary.get("drift16") or "")
    if not c.SHA16_RE.fullmatch(drift) or drift != c.drift16(handled):
        raise c.StepError("the summary's drift marker does not match its metrics")
    sha16 = summary.get("patch_sha16")
    if sha16 is not None and not (isinstance(sha16, str) and c.SHA16_RE.fullmatch(sha16)):
        raise c.StepError("the summary's patch hash is malformed")
    hashes = summary.get("files_sha256")
    if hashes is not None and not (
        isinstance(hashes, dict)
        and all(
            k in c.ALLOWED and isinstance(v, str) and c.SHA64_RE.fullmatch(v)
            for k, v in hashes.items()
        )
    ):
        raise c.StepError("the summary's file hashes are malformed")
    base_sha = summary.get("base_sha")
    if base_sha is not None and not (isinstance(base_sha, str) and c.SHA40_RE.fullmatch(base_sha)):
        raise c.StepError("the summary's base commit is malformed")
    # prepare() checks the applied files against these hashes on the commit the gates ran on.
    if sha16 is not None and (base_sha is None or hashes is None):
        raise c.StepError("the summary of a patch must name its base commit and file hashes")
    decisions = summary.get("decisions") or []
    if not isinstance(decisions, list):
        raise c.StepError("the summary's decisions are not a list")
    for d in decisions:
        name = d.get("rdc_field") if isinstance(d, dict) else "?"
        if name is not None and not (isinstance(name, str) and c.FIELD_RE.fullmatch(name)):
            raise c.StepError("a decision names a malformed field")


def cmd_publish(args) -> int:
    env = os.environ
    repo, run_id = env["GITHUB_REPOSITORY"], env["GITHUB_RUN_ID"]
    attempt = env.get("GITHUB_RUN_ATTEMPT", "1")
    run_url = f"{env.get('GITHUB_SERVER_URL', 'https://github.com')}/{repo}/actions/runs/{run_id}"
    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    plan_data = json.loads(Path(args.plan).read_text())
    inputs = plan.resolve(env)
    base = inputs["base_ref"]
    if base != plan_data.get("base_ref"):
        raise c.StepError("the plan's base differs from this run's base")
    if not publish.base_is_ancestor(repo, plan_data.get("base_sha", ""), base):
        raise c.StepError("base_sha is not on the base branch")
    publish_from = args.publish_from
    agent_path = not publish_from
    # An agent job that did not succeed in this attempt leaves an earlier attempt's artifact
    # behind: only one it reused (success) may be read from an earlier attempt.
    attempt_only = attempt if agent_path and env.get("AGENT_RESULT") != "success" else ""
    summary, patch = publish.find_summary(
        repo, publish_from or run_id, args.artifact_id if publish_from else "", attempt_only
    )
    outcome = publish.effective_outcome(
        summary, agent_path, args.pr_allowed, c.auto_publish(env.get("AUTO_PUBLISH"))
    )
    if summary is not None:
        check_summary(summary, plan_data, agent_path)
    outputs = {"outcome": outcome, "base": base}
    shas = (plan_data.get("base_sha", ""), plan_data.get("dme_sha", ""))
    if outcome == "pr":
        if not args.pr_allowed:
            raise c.StepError("a PR is not allowed for this run")
        if patch is None or summary.get("patch_sha16") != c.sha256_bytes(patch)[:16]:
            raise c.StepError("the patch does not match its summary")
        if publish_from and c.sha256_bytes(patch)[:16] != inputs["publish_patch_sha"]:
            raise c.StepError("the patch differs from the one you read")
        if plan.bot_prs(repo, base, "open"):
            plan.job_summary(["A bot PR for this base opened meanwhile; nothing published."])
            outputs["outcome"] = "skipped"
        else:
            target = Path(args.target)
            handled = plan_data.get("handled") or []
            files = publish.prepare(target, work, summary, patch, plan_data["base_sha"], handled)
            summary["files"] = files
            title = publish.pr_title(summary)
            publish.commit(target, title, run_url)
            issue = plan.tracking_issue(repo, base)
            body = publish.pr_body(
                summary,
                plan_data,
                run_url,
                int(issue["number"]) if issue else None,
                publish_from,
                closes=publish.closes_issue(issue, handled),
            )
            if c.secret_hits(title + body, allow=shas):
                raise c.StepError("the secret scan matched the PR text")
            (work / "pr_title.txt").write_text(title + "\n")
            (work / "pr_body.md").write_text(body)
            (work / "pr_files.json").write_text(json.dumps(files))
            outputs.update(
                pr_ready="true",
                branch=f"{c.BRANCH_PREFIX}{run_id}-{attempt}",
                head_sha=publish.git(target, "rev-parse", "HEAD").strip(),
            )
            plan.job_summary([f"Draft PR prepared: {title} ({len(files)} files)"])
    else:
        at = str((summary or {}).get("generated") or "")[:10]
        at = at if re.fullmatch(r"\d{4}-\d{2}-\d{2}", at) else publish.today()
        body = publish.issue_body(outcome, summary, plan_data, run_url, publish_from or run_id, at)
        if c.secret_hits(body, allow=shas):
            raise c.StepError("the secret scan matched the issue text")
        lines = body.splitlines()
        # Another branch's tools against develop report only here, not in develop's tracking
        # issue and its markers.
        if not (base == "develop" and inputs["ref_name"] != "develop"):
            number = publish.upsert_issue(repo, base, outcome, body)
            lines = [f"Tracking issue #{number}: {publish.OUTCOME_TEXT.get(outcome, outcome)}", ""]
            lines += body.splitlines()
        # The run keeps what it reported, after a later run rewrites the issue.
        plan.job_summary(lines)
    for k, v in outputs.items():
        c.emit(k, v)
    # The run is red unless it opened a PR, held a patch for a human, or found one open already.
    return 0 if outputs["outcome"] in ("pr", "held", "skipped") else 1


def cmd_assert_pr(args) -> int:
    env = os.environ
    repo = env["GITHUB_REPOSITORY"]
    files = json.loads(Path(args.files).read_text())
    problems = publish.assert_pr(repo, args.number, args.base, args.branch, args.head_sha, files)
    if problems:
        # Close it without its marker, so the closed-unmerged rule does not hide the drift.
        pr = plan.gh_json(f"repos/{repo}/pulls/{args.number}")
        body = c.MARKER_RE.sub(
            "<!-- rdc-dme-sync: closed by its own check -->", pr.get("body") or ""
        )
        publish.gh_post(
            f"repos/{repo}/pulls/{args.number}", {"state": "closed", "body": body}, method="PATCH"
        )
        c.emit("closed", "true")
        raise c.StepError("the opened PR is not what was published: " + ", ".join(problems))
    publish.gh_post(f"repos/{repo}/issues/{args.number}/labels", {"labels": ["rdc", plan.LABEL]})
    issue = plan.tracking_issue(repo, args.base)
    if issue:
        publish.gh_post(
            f"repos/{repo}/issues/{issue['number']}/comments",
            {"body": f"Draft PR #{args.number} proposes a change for the drift set it lists."},
        )
    reviewers = c.reviewers(env.get("REVIEWERS"))
    try:
        publish.gh_post(
            f"repos/{repo}/pulls/{args.number}/requested_reviewers", {"reviewers": reviewers}
        )
    except (c.StepError, subprocess.TimeoutExpired, ValueError):
        # The PR is open by now: a reviewer request that fails is a warning, not a failed publish.
        print("::warning::could not request the reviewers " + ", ".join(reviewers))
    plan.job_summary([f"Opened draft PR #{args.number}."])
    return 0


def cmd_tidy(args) -> int:
    env = os.environ
    repo, run_id = env["GITHUB_REPOSITORY"], env["GITHUB_RUN_ID"]
    run_url = f"{env.get('GITHUB_SERVER_URL', 'https://github.com')}/{repo}/actions/runs/{run_id}"
    inputs = plan.resolve(env)
    number = publish.close_issue(repo, inputs["base_ref"], run_url)
    plan.job_summary(
        [f"Closed tracking issue #{number}." if number else "No tracking issue to close."]
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("resolve")
    p.set_defaults(fn=cmd_resolve)
    p = sub.add_parser("pr-check")
    p.add_argument("--base", required=True)
    p.add_argument("--head", required=True)
    p.add_argument("--dme", required=True)
    p.add_argument("--sync-check", required=True)
    p.set_defaults(fn=cmd_pr_check)
    p = sub.add_parser("plan")
    p.add_argument("--report", required=True)
    p.add_argument("--dme", required=True)
    p.add_argument("--target", required=True)
    p.add_argument("--tools", required=True)
    p.add_argument("--sync-check", required=True)
    p.add_argument("--base-sha", required=True)
    p.add_argument("--dme-sha", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--offline", help="a JSON file with the GitHub state (tests)")
    p.set_defaults(fn=cmd_plan)
    p = sub.add_parser("run")
    p.add_argument("--run", required=True)
    p.add_argument("--metrics", required=True)
    p.add_argument("--model", required=True, choices=c.MODELS)
    p.add_argument("--port", required=True, type=int)
    p.add_argument("--proxy-pid", required=True, type=int)
    p.add_argument("--base-ref", required=True)
    p.add_argument("--base-sha", required=True)
    p.add_argument("--dme-sha", required=True)
    p.add_argument("--dry-run", required=True, type=bool_arg)
    p.add_argument("--held", required=True, type=bool_arg)
    p.add_argument("--run-id", required=True)
    p.add_argument("--attempt", required=True)
    p.add_argument("--job-start", type=float, default=None, help="epoch seconds the job started")
    p.set_defaults(fn=cmd_run)
    p = sub.add_parser("validate")
    p.add_argument("--base", required=True)
    p.add_argument("--head", required=True)
    p.add_argument("--metrics", required=True)
    p.add_argument("--summary")
    p.add_argument("--scratch", help="run the compile/test gates as the current user here")
    p.add_argument("--only")
    p.set_defaults(fn=cmd_validate)
    p = sub.add_parser("publish")
    p.add_argument("--target", required=True)
    p.add_argument("--work", required=True)
    p.add_argument("--plan", required=True)
    p.add_argument("--publish-from", default="")
    p.add_argument("--artifact-id", default="")
    p.add_argument("--pr-allowed", required=True, type=bool_arg)
    p.set_defaults(fn=cmd_publish)
    p = sub.add_parser("assert-pr")
    p.add_argument("--number", required=True, type=int)
    p.add_argument("--base", required=True)
    p.add_argument("--branch", required=True)
    p.add_argument("--head-sha", required=True)
    p.add_argument("--files", required=True)
    p.set_defaults(fn=cmd_assert_pr)
    p = sub.add_parser("tidy")
    p.set_defaults(fn=cmd_tidy)
    return ap


def main() -> int:
    args = build_parser().parse_args()
    try:
        return args.fn(args)
    except c.StepError as e:
        print(f"::error::{c.sanitize(str(e), 300)}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
