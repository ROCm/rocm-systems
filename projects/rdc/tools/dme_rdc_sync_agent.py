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
import importlib.util
import io
import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from dme_sync import common as c  # noqa: E402
from dme_sync import gates, plan, publish  # noqa: E402


def load_sync_check(path: Path):
    spec = importlib.util.spec_from_file_location("dme_rdc_metric_sync_check", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def bool_arg(value: str) -> bool:
    if value not in ("true", "false"):
        raise argparse.ArgumentTypeError("true or false")
    return value == "true"


def cmd_resolve(args) -> int:
    inputs = plan.resolve(os.environ)
    c.emit("base_ref", inputs["base_ref"])
    return 0


def cmd_pr_check(args) -> int:
    sync = load_sync_check(Path(args.sync_check))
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
    sync = load_sync_check(Path(args.sync_check))
    dme_metrics = set(sync.parse_dme_metrics_from_go(Path(args.dme)))
    rows = gates.mapping_rows((Path(args.target) / c.MAPPING).read_text())
    state = (
        plan.gather(inputs, Path(args.tools))
        if not args.offline
        else json.loads(Path(args.offline).read_text())
    )
    result = plan.compute(inputs, report, dme_metrics, rows, state)
    base_sha = args.base_sha
    if not c.SHA40_RE.match(base_sha) or not c.SHA40_RE.match(args.dme_sha):
        raise c.StepError("base_sha and dme_sha must be full commit ids")
    plan.emit_all(inputs, result, base_sha, args.dme_sha)
    out = {
        k: result[k]
        for k in (
            "base_ref",
            "handled",
            "deferred",
            "other_drift",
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
        or not all(c.METRIC_RE.match(m) for m in metrics)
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
        )
    except Exception as e:  # noqa: BLE001 - every failure still ends in a summary
        internal = not isinstance(e, c.StepError)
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
    from dme_sync import runner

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
        explicit=True,
        summary=summary,
        runner=run,
    )
    only = tuple(args.only.split(",")) if args.only else None
    res = gates.validate(ctx, only=only)
    print(json.dumps(res, indent=2))
    return 0 if all(r["ok"] for r in res.values()) else 1


def cmd_publish(args) -> int:
    env = os.environ
    repo, run_id = env["GITHUB_REPOSITORY"], env["GITHUB_RUN_ID"]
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
    summary, patch = publish.find_summary(
        repo, publish_from or run_id, args.artifact_id if publish_from else ""
    )
    outcome = publish.effective_outcome(
        summary, agent_path, args.pr_allowed, env.get("AUTO_PUBLISH", "").strip().lower() != "false"
    )
    handled = plan_data.get("handled") or []
    if summary and summary.get("handled") != handled:
        raise c.StepError("the summary handles other metrics than the plan")
    outputs = {"outcome": outcome, "base": base}
    shas = (plan_data.get("base_sha", ""), plan_data.get("dme_sha", ""))
    if outcome == "pr":
        if not args.pr_allowed:
            raise c.StepError("a PR is not allowed for this run")
        if patch is None or summary.get("patch_sha16") != c.sha256_bytes(patch)[:16]:
            raise c.StepError("the patch does not match its summary")
        if publish_from and c.sha256_bytes(patch)[:16] != inputs["publish_patch_sha"]:
            raise c.StepError("the patch differs from the one you read")
        state = {"open_prs": plan.bot_prs(repo, base, "open"), "closed_prs": [], "issue": None}
        if state["open_prs"]:
            plan.job_summary(["A bot PR for this base opened meanwhile; nothing published."])
            outputs["outcome"] = "skipped"
        else:
            target = Path(args.target)
            files = publish.prepare(target, work, summary, patch, plan_data["base_sha"], handled)
            summary["files"] = files
            title = publish.pr_title(summary)
            publish.commit(target, title, run_url)
            issue = plan.tracking_issue(repo, base)
            body = publish.pr_body(
                summary, plan_data, run_url, int(issue["number"]) if issue else None, publish_from
            )
            if c.secret_hits(title + body, allow=shas):
                raise c.StepError("the secret scan matched the PR text")
            (work / "pr_title.txt").write_text(title + "\n")
            (work / "pr_body.md").write_text(body)
            (work / "pr_files.json").write_text(json.dumps(files))
            outputs.update(
                pr_ready="true",
                branch=f"{c.BRANCH_PREFIX}{run_id}",
                head_sha=publish.git(target, "rev-parse", "HEAD").strip(),
            )
    else:
        body = publish.issue_body(
            outcome, summary, plan_data, run_url, publish_from or run_id, publish.today()
        )
        if c.secret_hits(body, allow=shas):
            raise c.StepError("the secret scan matched the issue text")
        number = publish.upsert_issue(repo, base, outcome, body)
        plan.job_summary(
            [f"Tracking issue #{number}: {publish.OUTCOME_TEXT.get(outcome, outcome)}"]
        )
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
        publish.gh_post(f"repos/{repo}/pulls/{args.number}", {"state": "closed"}, method="PATCH")
        raise c.StepError("the opened PR is not what was published: " + ", ".join(problems))
    publish.gh_post(f"repos/{repo}/issues/{args.number}/labels", {"labels": ["rdc", plan.LABEL]})
    issue = plan.tracking_issue(repo, args.base)
    if issue:
        publish.gh_post(
            f"repos/{repo}/issues/{issue['number']}/comments",
            {"body": f"Draft PR #{args.number} proposes a change for these metrics."},
        )
    reviewers = [r for r in env.get("REVIEWERS", "").replace(",", " ").split() if r]
    if reviewers:
        publish.gh_post(
            f"repos/{repo}/pulls/{args.number}/requested_reviewers", {"reviewers": reviewers[:5]}
        )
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


def main() -> int:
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
    args = ap.parse_args()
    try:
        return args.fn(args)
    except c.StepError as e:
        print(f"::error::{c.sanitize(str(e), 300)}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
