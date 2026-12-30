# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT
"""The publish job: re-check the agent's patch, commit it, and write the PR or the tracking issue.

Runs on a GitHub-hosted runner with the trusted tools of github.sha. Nothing from the
patch is ever executed here; the static gates read it as data.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

from . import common as c
from . import gates, plan

TITLE_MAX = 72
MAX_CARRIED = 50  # markers of other drift sets the tracking issue keeps
MAX_SETS = 20  # drift sets the tracking issue lists


def git_env(extra: dict | None = None) -> dict:
    """The environment git runs with here: without the step's GitHub tokens."""
    env = {k: v for k, v in os.environ.items() if k not in ("GH_TOKEN", "GITHUB_TOKEN")}
    return {**env, **(extra or {})}


def git(
    root: Path, *args: str, check: bool = True, env: dict | None = None, stdin: str | None = None
) -> str:
    p = subprocess.run(
        ["git", *args],
        cwd=root,
        input=stdin,
        capture_output=True,
        encoding="utf-8",
        timeout=300,
        env=git_env(env),
        check=False,
    )
    if check and p.returncode != 0:
        raise c.StepError(f"git {args[0]} failed")
    return p.stdout


def find_summary(
    repo: str, run_id: str, artifact_id: str = "", attempt: str = ""
) -> tuple[dict | None, bytes | None]:
    """(summary, patch) of this run's agent artifact (newest attempt, or only the given attempt)
    or of a given artifact id."""
    if not artifact_id:
        arts = plan.gh_json(f"repos/{repo}/actions/runs/{run_id}/artifacts?per_page=100").get(
            "artifacts", []
        )
        pattern = re.compile(rf"^rdc-dme-sync-{run_id}-([0-9]+)-([0-9a-f]{{16}}|nopatch)$")
        found = [
            (int(pattern.match(a["name"]).group(1)), a)
            for a in arts
            if pattern.match(a.get("name", ""))
            and (not attempt or pattern.match(a["name"]).group(1) == attempt)
        ]
        if not found:
            return None, None
        _, art = max(found, key=lambda x: x[0])
        if int(art.get("size_in_bytes", 0)) > plan.MAX_ARTIFACT_BYTES:
            raise c.StepError("artifact too large")
        artifact_id = str(art["id"])
    files = plan.read_artifact(plan.gh_bytes(f"repos/{repo}/actions/artifacts/{artifact_id}/zip"))
    raw = files.get("summary.json")
    if raw is None or len(raw) > 512 * 1024:
        return None, None
    summary = json.loads(raw)
    if not isinstance(summary, dict):
        return None, None
    return summary, files.get("patch.diff")


def effective_outcome(
    summary: dict | None, agent_path: bool, pr_allowed: bool, auto_publish_now: bool
) -> str:
    if summary is None:
        return "agent_failed"
    outcome = summary.get("outcome")
    if outcome not in (
        "pr",
        "held",
        "all_missing",
        "gates_failed",
        "gateway_error",
        "sandbox_error",
        "agent_failed",
    ):
        return "agent_failed"
    if not agent_path:
        return "pr" if outcome in ("pr", "held") else outcome
    held = summary.get("held")
    held = True if not isinstance(held, bool) else held
    if outcome in ("pr", "held") and (held or not pr_allowed or not auto_publish_now):
        return "held"
    return outcome


def base_is_ancestor(repo: str, base_sha: str, base: str) -> bool:
    """True if base_sha is the base branch's head or one of its ancestors."""
    if not c.SHA40_RE.fullmatch(base_sha):
        return False
    data = plan.gh_json(f"repos/{repo}/compare/{base_sha}...{base}")
    return data.get("status") in ("ahead", "identical")


def copy_side(src: Path, dst: Path) -> None:
    for rel in ("projects/rdc", "projects/amdsmi/include"):
        if (src / rel).exists():
            shutil.copytree(
                src / rel,
                dst / rel,
                symlinks=True,
                ignore=shutil.ignore_patterns(".git", "__pycache__"),
            )


def patch_files(patch: str) -> list[str]:
    return sorted(set(re.findall(r"^diff --git a/(\S+) b/\1$", patch, re.MULTILINE)))


def prepare(
    target: Path, work: Path, summary: dict, patch: bytes, base_sha: str, handled: list[str]
) -> list[str]:
    """Re-gates the patch on the target checkout (at base_sha) and commits it. Returns its files."""
    if not c.SHA40_RE.fullmatch(base_sha) or git(target, "rev-parse", "HEAD").strip() != base_sha:
        raise c.StepError("the target checkout is not at base_sha")
    if len(patch) > c.MAX_FILE_BYTES:
        raise c.StepError("patch too large")
    text = patch.decode("utf-8")
    files = patch_files(text)
    if not files or any(f not in c.ALLOWED for f in files):
        raise c.StepError("the patch touches files the agent may not edit")
    if c.secret_hits(text):
        raise c.StepError("the secret scan matched the patch")
    base = work / "base"
    copy_side(target, base)
    args = ["apply", "--index", "--whitespace=nowarn"] + [f"--include={f}" for f in c.ALLOWED]
    git(target, *args, "-", stdin=text)
    staged = sorted(x for x in git(target, "diff", "--cached", "--name-only").split("\n") if x)
    if staged != files:
        raise c.StepError("the applied change differs from the patch's file list")
    head = work / "head"
    copy_side(target, head)
    ctx = gates.Ctx(
        base=base,
        head=head,
        handled=handled,
        summary={"metrics": summary.get("decisions") or [], "notes": ""},
    )
    results = gates.validate(ctx, only=gates.STATIC)
    failed = {k: v["errors"] for k, v in results.items() if not v["ok"]}
    if failed:
        raise c.StepError("static re-gate failed: " + c.sanitize(json.dumps(failed), 400))
    # On the base the gates ran on, the applied files must be the ones they passed. A held patch
    # published after develop moved lands on other files, so only the re-gate above applies.
    if summary.get("base_sha") == base_sha:
        hashes = summary.get("files_sha256")
        if not isinstance(hashes, dict) or sorted(hashes) != files:
            raise c.StepError("the summary does not list the gated files")
        for rel in files:
            if c.sha256_bytes((target / rel).read_bytes()) != hashes[rel]:
                raise c.StepError(f"{rel}: the applied file differs from the one the gates passed")
    return files


def commit(target: Path, title: str, run_url: str) -> None:
    ident = {
        "GIT_AUTHOR_NAME": "github-actions[bot]",
        "GIT_AUTHOR_EMAIL": "41898282+github-actions[bot]@users.noreply.github.com",
        "GIT_COMMITTER_NAME": "github-actions[bot]",
        "GIT_COMMITTER_EMAIL": "41898282+github-actions[bot]@users.noreply.github.com",
    }
    msg = (
        f"{title}\n\nProposed by the RDC DME sync agent: {run_url}\n\n"
        "Signed-off-by: github-actions[bot] <41898282+github-actions[bot]@users.noreply.github.com>\n"
    )
    p = subprocess.run(
        ["git", "commit", "-q", "-F", "-"],
        cwd=target,
        input=msg,
        text=True,
        capture_output=True,
        env=git_env(ident),
        timeout=120,
        check=False,
    )
    if p.returncode != 0:
        raise c.StepError("git commit failed")


# ---------------------------------------------------------------------------
# Text
# ---------------------------------------------------------------------------
def pr_title(summary: dict) -> str:
    new = [
        d["rdc_field"]
        for d in summary.get("decisions") or []
        if d.get("decision") == "implement" and d.get("rdc_field")
    ]
    if new:
        title = (
            "feat(rdc): add the DME metric field" + ("s " if len(new) > 1 else " ") + ", ".join(new)
        )
        if len(title) > TITLE_MAX:
            title = f"feat(rdc): add {len(new)} DME metric fields"
        return title
    return "chore(rdc): update the DME metric mapping"


def _int(value) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else 0


def _num(value) -> float:
    return round(float(value), 2) if isinstance(value, (int, float)) and value >= 0 else 0.0


def _table(summary: dict) -> list[str]:
    rows = [
        "| DME metric | Decision | RDC field | Source | Units (DME / RDC) | Evidence |",
        "|---|---|---|---|---|---|",
    ]
    for d in summary.get("decisions") or []:
        src = d.get("source") or {}
        units = d.get("units") or {}
        rows.append(
            "| {} | {} | {} | {} | {} | {} |".format(
                c.sanitize(d.get("dme"), 100) or "?",
                c.sanitize(d.get("decision"), 20) or "?",
                c.sanitize(d.get("rdc_field"), 80) or "-",
                c.sanitize(f"{src.get('kind') or '-'}: {src.get('api_or_counter') or '-'}", 100),
                c.sanitize(f"{units.get('dme') or '-'} / {units.get('rdc') or '-'}", 70),
                "below" if d.get("evidence") else "-",
            )
        )
    evidence = [
        f"- **{c.sanitize(d.get('dme'), 100)}**: {c.sanitize(d.get('evidence'), 1000)}"
        for d in summary.get("decisions") or []
        if d.get("evidence")
    ]
    return rows + (["", "Evidence:", "", *evidence] if evidence else [])


def _gates(summary: dict) -> list[str]:
    out = []
    for name, res in (summary.get("gates") or {}).items():
        notes = [str(n) for n in res.get("notes") or []]
        if not res.get("ok"):
            mark, shown = "FAIL", res.get("errors") or []
        elif any(n.startswith("not run") for n in notes):
            mark, shown = "not run", notes
        else:
            mark, shown = "pass", notes
        extra = "; ".join(c.sanitize(e, 160) for e in shown[:3])
        out.append(f"- {c.sanitize(name, 10)}: {mark}" + (f" ({extra})" if extra else ""))
    return out


def closes_issue(issue: dict | None, handled: list[str]) -> bool:
    """Whether the PR for handled may close the tracking issue: only when every marker in it is
    for this drift set, so merging it drops no other set's retry markers."""
    marks = c.parse_markers((issue or {}).get("body"))
    return bool(marks) and all(m["drift"] == c.drift16(handled) for m in marks)


def pr_body(
    summary: dict,
    plan_data: dict,
    run_url: str,
    issue: int | None,
    publish_from: str,
    closes: bool = True,
) -> str:
    handled = plan_data.get("handled") or summary.get("handled") or []
    lines = [
        "This draft PR was opened by the RDC DME sync workflow. An AI agent wrote the change; review the "
        "added code as untrusted before marking it ready.",
        "",
        f"Run: {run_url}",
        "",
        "## Metrics",
        "",
        *_table(summary),
        "",
        "## Checks before this PR",
        "",
        *_gates(summary),
        "",
        f"Model {c.sanitize(summary.get('model'), 40)}, {_int(summary.get('rounds'))} round(s), "
        f"{_int(summary.get('turns'))} turn(s), requests per round "
        f"{[_int(n) for n in summary.get('requests') or []][:5]}, "
        f"cost {_num(summary.get('cost_usd'))} USD"
        + ("" if summary.get("cost_known") else " (not reported)")
        + ".",
        "",
        "Before this PR the workflow ran gates G1-G11 on the change (see the README of "
        "projects/rdc/tools); the publish step ran the file checks again on the patch.",
        "Read every hunk outside the new case blocks with care: G11 compares the existing "
        "fields' reads only for the values and calls its fakes produce.",
    ]
    profiler = [
        d["rdc_field"]
        for d in summary.get("decisions") or []
        if d.get("decision") == "implement" and (d.get("source") or {}).get("kind") == "profiler"
    ]
    needs = summary.get("needs_validation") or []
    shared = summary.get("shared_counters") or {}
    if profiler:
        lines += ["", "## Needs hardware validation", ""]
        for n in profiler:
            line = f"- {c.sanitize(n, 80)}: profiler field, no CI test; check it on hardware"
            counter, others = (shared.get(n) or ["", []])[:2]
            if counter and isinstance(others, list):
                line += (
                    f", watched alone and together with {c.sanitize(', '.join(map(str, others)), 200)}"
                    f" (they read the same counter {c.sanitize(counter, 60)})"
                )
            lines.append(line)
    if needs:
        lines += ["", "## Needs validation", ""]
        lines += [
            f"- {c.sanitize(n, 80)}: G10 could not confirm that its test checks the field "
            "(see the G10 line above)"
            for n in needs
        ]
    files = summary.get("files") or []
    if any(f.startswith(f"{c.RDC}/tests/fake_amdsmi/") for f in files):
        lines += [
            "",
            "The fake amd-smi changed: the Python fake-GPU tests were not run before this PR; RDC CI "
            "runs them.",
        ]
    if publish_from:
        ran_on = str(summary.get("base_sha") or "")[:12]
        now_on = str(plan_data.get("base_sha") or "")[:12]
        lines += [
            "",
            f"Published from run {c.sanitize(publish_from, 20)} after a human read its patch; the "
            f"compile and test checks ran in that run, on base {c.sanitize(ran_on, 12) or '-'}."
            + (
                f" This PR applies it to {c.sanitize(now_on, 12)}; RDC CI tests that."
                if now_on and now_on != ran_on
                else ""
            ),
        ]
    if any("knob check" in n for n in summary.get("notes") or []):
        lines += [
            "",
            "This run was held because the target's tests/unit/test_field_values.cc lacks the "
            "with_fake knob check (RDC_FAKE_LOG, RDC_FAKE_ARM) that the tooling PR adds; a person read "
            "the patch before it was published.",
        ]
    other = plan_data.get("other_drift") or []
    deferred = plan_data.get("deferred") or []
    if other or deferred:
        lines += ["", "## Not handled by this PR", ""]
        if other:
            lines.append(f"- Other drift ({len(other)}): {', '.join(other[:20])}")
        if deferred:
            lines.append(f"- Deferred to a later run ({len(deferred)}): {', '.join(deferred[:20])}")
    lines += [
        "",
        "## Review checklist",
        "",
        "- [ ] Every mapping decision matches what DME reports (meaning, unit, scope)",
        "- [ ] The added code and tests do only what the field needs",
        "- [ ] RDC CI is green; then mark this PR ready",
        "",
        f"The agent could edit only {len(c.ALLOWED)} files (see projects/rdc/tools/README.md); a metric that needs more is "
        "left missing for a person.",
    ]
    if issue:
        # An issue that reports another drift set stays open for it.
        lines += ["", f"{'Closes' if closes else 'Refs'} #{issue}"]
    lines += [
        "",
        c.pr_marker(handled, plan_data.get("base_ref") or summary.get("base_ref", "develop")),
    ]
    return "\n".join(lines) + "\n"


OUTCOME_TEXT = {
    "pr": "a draft PR is open",
    "held": "a patch is ready but was not published automatically",
    "all_missing": "no RDC source was found for any of the metrics",
    "gates_failed": "the agent's change did not pass the checks",
    "gateway_error": "the LLM gateway did not answer",
    "sandbox_error": "the agent's sandbox could not be set up or kept (its self-test, a base that does not build, or a process or file that outlived its step)",
    "agent_failed": "the agent job failed before it produced a result",
}


def issue_body(
    outcome: str, summary: dict | None, plan_data: dict, run_url: str, run_id: str, today: str
) -> str:
    handled = plan_data.get("handled") or []
    base = plan_data.get("base_ref", "develop")
    ref = plan_data.get("ref_name") or ""
    ref = ref if c.REF_RE.fullmatch(ref) else "<the branch of the run above>"
    lines = [
        f"The RDC DME sync workflow found DME metrics RDC does not track, and {OUTCOME_TEXT.get(outcome, outcome)}.",
        "",
        f"Last run: {run_url}",
        "",
        "## Metrics",
        "",
        *[f"- {m}" for m in handled],
    ]
    if summary:
        if summary.get("decisions"):
            lines += ["", "## Agent decisions", "", *_table(summary)]
        if summary.get("gates"):
            lines += ["", "## Checks", "", *_gates(summary)]
        for r in summary.get("missing_reasons") or []:
            lines.append(f"- {c.sanitize(r.get('dme'), 100)}: {c.sanitize(r.get('reason'), 200)}")
        notes = [c.sanitize(n, 200) for n in summary.get("notes") or []]
        if notes:
            lines += ["", "## Notes", "", *[f"- {n}" for n in notes]]
    if outcome == "held" and summary and summary.get("patch_sha16"):
        lines += [
            "",
            "To open the PR after reading the patch (artifact of the run above):",
            "",
            f"    gh workflow run rdc-dme-sync-check.yml --ref {ref} -f publish_run_id={run_id} "
            f"-f publish_patch_sha={summary['patch_sha16']}"
            + ("" if base == "develop" else " -f base=run-ref"),
        ]
        if summary.get("dry_run") is not True and summary.get("held") is not True:
            lines += [
                "",
                "This run was downgraded to held while it ran, so its patch cannot be published; "
                "re-run in held mode.",
            ]
    other = plan_data.get("other_drift") or []
    deferred = plan_data.get("deferred") or []
    if other or deferred:
        lines += ["", f"Other drift: {len(other)}; deferred: {len(deferred)}."]
    names = [n for n in plan_data.get("drift_names") or [] if c.METRIC_RE.fullmatch(str(n))]
    sets = [names[i : i + c.MAX_METRICS] for i in range(0, len(names), c.MAX_METRICS)]
    if len(sets) > 1:
        lines += [
            "",
            "## Drift sets",
            "",
            "The drift sets as of this run. A run takes the first set that no failed or "
            "closed-PR rule holds back; to run another with `force`, pass its names in `metrics`:",
            "",
            *[f"{k}. `{','.join(s)}`" for k, s in enumerate(sets[:MAX_SETS], 1)],
        ]
        if len(sets) > MAX_SETS:
            lines += ["", f"Not shown: {len(sets) - MAX_SETS} more."]
    lines += ["", c.issue_marker(handled, base, outcome, today)]
    return "\n".join(lines) + "\n"


def issue_title(outcome: str, base: str) -> str:
    title = f"[RDC] DME metric sync: {OUTCOME_TEXT.get(outcome, outcome)}"
    return f"[sandbox {base}] {title}" if base != "develop" else title


def carry_markers(old_body: str | None, body: str) -> str:
    """body plus the markers of other drift sets in old_body that a skip rule still reads (a
    failed set for FAILED_RETRY_DAYS, a held one for HELD_RETRY_DAYS), so the next run does not
    go back to a set it moved past."""
    new = c.parse_marker(body)
    try:
        today = dt.date.fromisoformat((new or {}).get("at") or "")
    except ValueError:
        return body
    kept = []
    for m in c.parse_markers(old_body):
        if m["drift"] == new["drift"] or m["base"] != new["base"] or not m.get("at"):
            continue
        try:
            age = (today - dt.date.fromisoformat(m["at"])).days
        except ValueError:
            continue
        window = {
            "all_missing": plan.FAILED_RETRY_DAYS,
            "gates_failed": plan.FAILED_RETRY_DAYS,
            "held": plan.HELD_RETRY_DAYS,
        }.get(m.get("outcome") or "", 0)
        if 0 <= age < window and m["text"] not in kept:
            kept.append(m["text"])
    # A body's own marker comes before the ones it carries, so the first ones kept are the newest.
    return body + "".join(f"{t}\n" for t in kept[:MAX_CARRIED])


def upsert_issue(repo: str, base: str, outcome: str, body: str) -> int:
    existing = plan.tracking_issue(repo, base)
    title = issue_title(outcome, base)
    body = carry_markers((existing or {}).get("body"), body)
    if existing is None:
        out = gh_post(
            f"repos/{repo}/issues", {"title": title, "body": body, "labels": [plan.LABEL]}
        )
        return int(out["number"])
    number = int(existing["number"])
    old = c.parse_marker(existing.get("body")) or {}
    gh_post(f"repos/{repo}/issues/{number}", {"title": title, "body": body}, method="PATCH")
    if old.get("outcome") != outcome:
        gh_post(
            f"repos/{repo}/issues/{number}/comments",
            {"body": f"The outcome is now: {OUTCOME_TEXT.get(outcome, outcome)}."},
        )
    return number


def close_issue(repo: str, base: str, run_url: str) -> int | None:
    existing = plan.tracking_issue(repo, base)
    if existing is None:
        return None
    number = int(existing["number"])
    gh_post(
        f"repos/{repo}/issues/{number}/comments",
        {"body": f"The sync check finds no drift any more ({run_url}); closing."},
    )
    gh_post(
        f"repos/{repo}/issues/{number}",
        {"state": "closed", "state_reason": "completed"},
        method="PATCH",
    )
    return number


def gh_post(path: str, payload: dict, method: str = "POST") -> dict:
    p = subprocess.run(
        [
            "gh",
            "api",
            "-X",
            method,
            "-H",
            "Accept: application/vnd.github+json",
            path,
            "--input",
            "-",
        ],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    if p.returncode != 0:
        raise c.StepError(f"GitHub API call failed: {method} {path.split('?')[0]}")
    return json.loads(p.stdout or "{}")


def assert_pr(
    repo: str, number: int, base: str, branch: str, head_sha: str, files: list[str]
) -> list[str]:
    pr = plan.gh_json(f"repos/{repo}/pulls/{number}")
    problems = []
    if (pr.get("base") or {}).get("ref") != base:
        problems.append("base")
    if not pr.get("draft"):
        problems.append("not a draft")
    head = pr.get("head") or {}
    if (head.get("repo") or {}).get("full_name") != repo:
        problems.append("head repository")
    if head.get("ref") != branch or head.get("sha") != head_sha:
        problems.append("head ref or sha")
    if (pr.get("user") or {}).get("login") != plan.BOT:
        problems.append("author")
    got = sorted(
        f["filename"] for f in plan.gh_json(f"repos/{repo}/pulls/{number}/files?per_page=100")
    )
    if got != sorted(files):
        problems.append("changed files")
    return problems


def today() -> str:
    return dt.date.today().isoformat()
