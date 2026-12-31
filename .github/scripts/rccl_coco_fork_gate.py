#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Steps of the fork gate: ask for approval, authorize a comment, post a check, read it back.

Those workflows run on ``pull_request_target`` and ``issue_comment``, so they
run from the base branch with a write token. They never check out fork code.
The only fork data they use are the PR number, the head sha and the text of a
comment. All come in through the environment, and all are checked here before
anything uses them.

Subcommands, each reading its inputs from the environment:

* ``request``: after a push to a fork pull request, replace the comment of the
  bot with a new one. It names the head commit and holds the line
  ``/run-coco <sha>`` for a member of the team @ROCm/rccl-leads to copy.
* ``supersede``: cancel the cluster runs that were started for an older commit
  of that pull request.
* ``authorize``: a comment holds ``/run-coco <sha>``, the sha is the head of the
  open fork pull request, the person who commented is a member of the team
  @ROCm/rccl-leads, and the repository is not frozen. Any other comment is
  skipped. A member who names an old sha, or a person who is not a member,
  gets a comment with the reason and the step fails. A failed read fails the
  step. The team read uses an app token (TEAM_TOKEN) that no other step sees.
* ``report``: post the check "RCCL coco (approved)" on the sha that was
  authorized.
* ``rerun``: re-run the failed jobs of the fork's own rccl-coco-pr.yml run for
  that sha, so its "RCCL PR gate" job reads the new check.
* ``approved``: run by that gate job, with its read-only token. It passes only
  when the sha has a successful "RCCL coco (approved)" check that the
  GitHub Actions app created.

Only one "RCCL PR gate" exists per run attempt, so the check of the fork
workflow has a different name. A fork can edit its own pull_request workflow
files, so the gate job of a fork is only as safe as GitHub's setting for
approving fork workflow runs.
"""

from __future__ import annotations

import json
import os
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Callable, Mapping

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from ci_utils import set_github_output

# The comment that approves a run: this word, a space and the full head sha.
COMMAND = "/run-coco"
COMMAND_LINE = re.compile(re.escape(COMMAND) + r" ([0-9a-f]{40})")
# Hidden text that marks the comment of the bot, so the next push can replace it.
REQUEST_MARKER = "<!-- rccl-coco-fork-request -->"
BOT_LOGIN = "github-actions[bot]"
# The same list as `branches:` of the pull_request_target trigger in rccl-coco-pr-fork.yml.
BASE_BRANCHES = ("develop", "main", "rccl-develop", "rccl_develop", "rocprofiler-compute-develop")
FORK_WORKFLOW = "rccl-coco-pr-fork.yml"
# The pages of comments to read; 1000 comments on one fork pull request is not real.
COMMENT_PAGES = 10

# The check that the fork workflow posts. The pr-gate job of rccl-coco-pr.yml
# reads it back for a fork pull request.
APPROVED_CHECK_NAME = "RCCL coco (approved)"
APPROVED_CHECK_APP = "github-actions"
GATE_WORKFLOW = "rccl-coco-pr.yml"

GUIDE = "projects/rccl/docs/dev/coco-fork-pr-approval.md"

# Who may approve: the members of this team of the repository's organization.
TEAM_SLUG = "rccl-leads"
TEAM_MENTION = "@ROCm/rccl-leads"

PR_NUMBER = re.compile(r"^[1-9][0-9]{0,9}$")
HEAD_SHA = re.compile(r"^[0-9a-f]{40}$")
REPO = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
LOGIN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,38}(\[bot\])?$")
RUN_ID = re.compile(r"^[0-9]{1,20}$")

Request = Callable[[str, str, "Mapping[str, object] | None"], "dict | None"]


def parse_pr_number(text: str) -> str:
    if not PR_NUMBER.fullmatch(text):
        raise ValueError("The pull request number is not a number.")
    return text


def parse_head_sha(text: str) -> str:
    if not HEAD_SHA.fullmatch(text.lower()):
        raise ValueError("The head commit is not a 40-hex sha.")
    return text.lower()


def parse_repo(text: str) -> str:
    if not REPO.fullmatch(text):
        raise ValueError("The repository is not owner/name.")
    return text


def parse_login(text: str) -> str:
    if not LOGIN.fullmatch(text):
        raise ValueError("The sender is not a GitHub login.")
    return text


def check_conclusion(*results: str) -> str:
    """The check conclusion for the job results: cancelled, success or failure."""
    if "cancelled" in results:
        return "cancelled"
    if results and all(result == "success" for result in results):
        return "success"
    return "failure"


def find_approval(check_runs: object, sha: str) -> bool:
    """True when *check_runs* holds the approval check, done and green, for *sha*.

    The input is the "check_runs" list of the REST answer. Anything that is not
    exactly the check of the fork workflow on this sha does not count: another
    name, another sha, a run that has not finished, another app.
    """
    if not isinstance(check_runs, list):
        return False
    for run in check_runs:
        if not isinstance(run, dict):
            continue
        app = run.get("app")
        slug = app.get("slug") if isinstance(app, dict) else None
        if (
            run.get("name") == APPROVED_CHECK_NAME
            and run.get("head_sha") == sha
            and run.get("status") == "completed"
            and run.get("conclusion") == "success"
            and slug == APPROVED_CHECK_APP
        ):
            return True
    return False


def newest_run(runs: object, sha: str) -> "dict | None":
    """The newest pull_request run for *sha*, or None."""
    if not isinstance(runs, list):
        return None
    mine = [
        run
        for run in runs
        if isinstance(run, dict)
        and run.get("head_sha") == sha
        and run.get("event") == "pull_request"
        and isinstance(run.get("id"), int)
    ]
    return max(mine, key=lambda run: (run.get("run_number") or 0, run["id"]), default=None)


def check_run_payload(
    *, sha: str, conclusion: str, details_url: str, run_summary: str
) -> dict:
    return {
        "name": APPROVED_CHECK_NAME,
        "head_sha": sha,
        "status": "completed",
        "conclusion": conclusion,
        "details_url": details_url,
        "output": {
            "title": f"coco {conclusion} on the clusters",
            "summary": run_summary,
        },
    }


def api_request(
    method: str,
    url: str,
    body: Mapping[str, object] | None = None,
    token_env: str = "GH_TOKEN",
):
    token = os.environ.get(token_env, "")
    if not token:
        raise RuntimeError(f"{token_env} is not set.")
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(
        url,
        data=data,
        method=method,
        headers={
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {token}",
            "X-GitHub-Api-Version": "2022-11-28",
        },
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        text = response.read()
    return json.loads(text) if text else None


class ReadError(Exception):
    """GitHub could not be read: the answer is neither yes nor no."""


class Rejected(Exception):
    """A comment that must not start a run; the text is the reason."""


def run_title(number: str) -> str:
    """The start of the name of a run that a comment starts (``run-name`` of the workflow).

    The workflow adds ``: `` and the text of the comment, so the title holds the
    sha that the comment approves.
    """
    return f"coco fork run for PR #{number}"


def run_sha(title: object, number: str) -> "str | None":
    """The sha that the comment of a run named *title* approves, else None.
    A title without the sha gives None, and the run is kept. This holds for the
    "comment on" title of a plain comment too. If GitHub flattens the newlines
    in run names, a multi-line comment gives no sha and its run is kept, which
    is the safe side.
    """
    prefix = f"{run_title(number)}: "
    if not isinstance(title, str) or not title.startswith(prefix):
        return None
    return parse_command(title[len(prefix) :])


def parse_command(body: str) -> "str | None":
    """The sha of a comment whose first line is exactly ``/run-coco <sha>``, else None."""
    lines = body.strip().splitlines()
    match = COMMAND_LINE.fullmatch(lines[0].strip()) if lines else None
    return match.group(1) if match else None


def request_body(sha: str) -> str:
    """The comment of the bot: why coco did not run, and the line to copy."""
    return (
        f"{REQUEST_MARKER}\n"
        "coco does not run from a fork pull request by itself.\n\n"
        f"Commit: `{sha}`\n\n"
        f"A member of `{TEAM_MENTION}` who has read the changes at this commit "
        "starts coco on it. Post this line as a comment:\n\n"
        f"```\n{COMMAND} {sha}\n```\n\n"
        "A push replaces this comment. A line for an older commit does nothing. "
        f"Guide: {GUIDE}\n"
    )


def list_pages(request: Request, url: str) -> list:
    """All items of a paginated list answer, up to COMMENT_PAGES pages."""
    items: list = []
    for page in range(1, COMMENT_PAGES + 1):
        answer = request("GET", f"{url}{'&' if '?' in url else '?'}per_page=100&page={page}", None)
        if not isinstance(answer, list):
            raise ReadError("unexpected answer")
        items.extend(answer)
        if len(answer) < 100:
            break
    return items


def post_request(repo: str, number: str, sha: str, request: Request = api_request) -> None:
    """Delete the old comment of the bot and post a new one for *sha*."""
    base = f"https://api.github.com/repos/{repo}/issues"
    for comment in list_pages(request, f"{base}/{number}/comments"):
        user = (comment or {}).get("user") or {}
        body = (comment or {}).get("body") or ""
        if user.get("login") == BOT_LOGIN and REQUEST_MARKER in body:
            try:
                request("DELETE", f"{base}/comments/{comment['id']}", None)
            except urllib.error.HTTPError as exc:
                if exc.code != 404:
                    raise
    request("POST", f"{base}/{number}/comments", {"body": request_body(sha)})


def supersede(repo: str, number: str, own_run_id: str, request: Request = api_request) -> int:
    """Cancel the unfinished approved runs of this pull request for another commit.

    The head is read now, so a late job of an older push cannot cancel the run
    that was approved for a newer head. A run whose commit is unknown is kept.
    Return how many runs were cancelled.
    """
    pull = request("GET", f"https://api.github.com/repos/{repo}/pulls/{number}", None)
    head = str(((pull or {}).get("head") or {}).get("sha") or "").lower()
    if not HEAD_SHA.fullmatch(head):
        raise ValueError("The head commit is not a 40-hex sha.")
    cancelled = 0
    for status in ("queued", "in_progress", "waiting"):
        url = (
            f"https://api.github.com/repos/{repo}/actions/workflows/{FORK_WORKFLOW}"
            f"/runs?status={status}&per_page=100"
        )
        runs = (request("GET", url, None) or {}).get("workflow_runs")
        for run in runs if isinstance(runs, list) else []:
            if not isinstance(run, dict) or str(run.get("id")) == own_run_id:
                continue
            approved = run_sha(run.get("display_title"), number)
            if approved is not None and approved != head:
                try:
                    request(
                        "POST",
                        f"https://api.github.com/repos/{repo}/actions/runs/{run['id']}/cancel",
                        None,
                    )
                    cancelled += 1
                except urllib.error.HTTPError as exc:
                    if exc.code not in (404, 409):
                        raise
    return cancelled


def team_api_request(method: str, url: str, body: Mapping[str, object] | None):
    return api_request(method, url, body, token_env="TEAM_TOKEN")


def is_team_member(
    org: str, login: str, team_request: Request = team_api_request
) -> bool:
    """True when *login* is an active member of the team.

    A 404 and any other membership state, such as pending, mean not a member.
    Any other failure raises ``ReadError``.
    """
    url = (
        f"https://api.github.com/orgs/{org}/teams/{TEAM_SLUG}/memberships/"
        f"{urllib.parse.quote(login, safe='')}"
    )
    try:
        answer = team_request("GET", url, None)
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return False
        raise ReadError(f"HTTP {exc.code}") from exc
    except (urllib.error.URLError, OSError, ValueError, RuntimeError) as exc:
        raise ReadError(type(exc).__name__) from exc
    return isinstance(answer, dict) and answer.get("state") == "active"


def authorize(
    *,
    repo: str,
    number: str,
    body: str,
    sender: str,
    frozen: str,
    request: Request = api_request,
    team_request: Request = team_api_request,
) -> "str | None":
    """Return the sha to run, None for a comment to skip, or raise ``Rejected``.

    A comment without the line, a closed pull request, a pull request that is
    not from a fork and a base branch that is not listed are all skipped.
    Raises ``ReadError`` when GitHub cannot be read.
    """
    repo, number, sender = parse_repo(repo), parse_pr_number(number), parse_login(sender)
    sha = parse_command(body)
    if sha is None:
        return None
    try:
        pr = request("GET", f"https://api.github.com/repos/{repo}/pulls/{number}", None)
    except (urllib.error.URLError, OSError, ValueError, RuntimeError) as exc:
        raise ReadError(type(exc).__name__) from exc
    pr = pr if isinstance(pr, dict) else {}
    head = pr.get("head") if isinstance(pr.get("head"), dict) else {}
    head_repo = head.get("repo") if isinstance(head.get("repo"), dict) else {}
    base = pr.get("base") if isinstance(pr.get("base"), dict) else {}
    if pr.get("state") != "open" or head_repo.get("fork") is not True:
        return None
    if base.get("ref") not in BASE_BRANCHES:
        return None
    if frozen:
        raise Rejected(
            f"RCCL pull requests are frozen: {frozen} coco does not run from a fork now."
        )
    if not is_team_member(repo.split("/")[0], sender, team_request):
        raise Rejected(
            f"{sender} is not a member of {TEAM_MENTION}. A member of "
            f"{TEAM_MENTION} posts the line after reading the changes. Guide: {GUIDE}"
        )
    if head.get("sha") != sha:
        raise Rejected(
            f"The pull request head is now {str(head.get('sha'))[:12]}, not "
            f"{sha[:12]}. Read the new changes, then post the line from the "
            f"newest comment of the bot. Guide: {GUIDE}"
        )
    return sha


def rerun_gate(repo: str, sha: str, request: Request = api_request) -> str:
    """Re-run the failed jobs of the fork's gate run; return what happened.

    A missing run, a run that is still going and a refusal from GitHub are
    reported, not raised: the check is already posted and the team member can
    re-run the failed jobs by hand.
    """
    url = (
        f"https://api.github.com/repos/{repo}/actions/workflows/{GATE_WORKFLOW}"
        f"/runs?head_sha={sha}&event=pull_request&per_page=30"
    )
    runs = (request("GET", url, None) or {}).get("workflow_runs")
    run = newest_run(runs, sha)
    if run is None:
        return "No rccl-coco-pr.yml run exists for this commit yet. It reads the check when it starts."
    if run.get("status") != "completed":
        return f"Run {run['id']} is still going. Re-run its failed jobs when it ends."
    if run.get("conclusion") != "failure":
        return (
            f"Run {run['id']} ended as {run.get('conclusion')!r}, not 'failure'. "
            "Not re-running it."
        )
    try:
        request("POST", f"https://api.github.com/repos/{repo}/actions/runs/{run['id']}/rerun-failed-jobs", None)
    except urllib.error.HTTPError as exc:
        if exc.code in (403, 409, 422):
            return f"GitHub did not re-run run {run['id']} (HTTP {exc.code}). Re-run its failed jobs by hand."
        raise
    return f"Re-ran the failed jobs of run {run['id']}."


def write_summary(sha: str) -> None:
    """Show the commit that will run: the one the comment named."""
    path = os.environ.get("GITHUB_STEP_SUMMARY", "")
    text = f"### Commit to run\n\n`{sha}`\n\nThe comment named this commit, and it is the head.\n"
    if path:
        with open(path, "a", encoding="utf-8") as summary:
            summary.write(text)
    print(f"::notice::coco will run commit {sha}.")


def run_authorize() -> None:
    env = os.environ
    try:
        sha = authorize(
            repo=env.get("REPO", ""),
            number=env.get("PR_NUMBER", ""),
            body=env.get("COMMENT_BODY", ""),
            sender=env.get("SENDER", ""),
            frozen=env.get("FREEZE", ""),
            request=api_request,
            team_request=team_api_request,
        )
    except ValueError as exc:
        print(f"::error::{exc}")
        raise SystemExit(1) from exc
    except Rejected as exc:
        print(f"::error::{exc}")
        try:
            api_request(
                "POST",
                f"https://api.github.com/repos/{env['REPO']}/issues/{env['PR_NUMBER']}/comments",
                {"body": f"{exc}"},
            )
        except (urllib.error.URLError, OSError, ValueError) as post_exc:
            print(f"::warning::Could not post the reason: {type(post_exc).__name__}.")
        raise SystemExit(1) from exc
    except ReadError as exc:
        print(f"::error::Could not read from GitHub: {exc}; re-run this job.")
        raise SystemExit(1) from exc
    if sha is None:
        set_github_output({"proceed": "false"})
        print("This comment does not start a run.")
        return
    set_github_output({"proceed": "true", "sha": sha, "number": env["PR_NUMBER"]})
    write_summary(sha)


def run_request() -> None:
    env = os.environ
    try:
        repo = parse_repo(env.get("REPO", ""))
        number = parse_pr_number(env.get("PR_NUMBER", ""))
        sha = parse_head_sha(env.get("HEAD_SHA", ""))
        post_request(repo, number, sha)
    except (ValueError, ReadError, urllib.error.URLError, OSError) as exc:
        print(f"::error::Could not post the request comment: {exc}")
        raise SystemExit(1) from exc
    print(f"Posted the request comment for {sha}.")


def run_supersede() -> None:
    env = os.environ
    try:
        repo = parse_repo(env.get("REPO", ""))
        number = parse_pr_number(env.get("PR_NUMBER", ""))
        count = supersede(repo, number, env.get("RUN_ID", ""))
    except (ValueError, urllib.error.URLError, OSError) as exc:
        print(f"::error::Could not cancel the older runs: {exc}")
        raise SystemExit(1) from exc
    print(f"Cancelled {count} older run(s) of pull request {number}.")


def run_report() -> None:
    env = os.environ
    try:
        repo = parse_repo(env.get("REPO", ""))
        sha = parse_head_sha(env.get("HEAD_SHA", ""))
        run_id = env.get("RUN_ID", "")
        if not RUN_ID.fullmatch(run_id):
            raise ValueError("The run id is not a number.")
    except ValueError as exc:
        print(f"::error::{exc}")
        raise SystemExit(1) from exc
    conclusion = check_conclusion(env.get("SETUP_RESULT", ""), env.get("RUN_RESULT", ""))
    payload = check_run_payload(
        sha=sha,
        conclusion=conclusion,
        details_url=f"https://github.com/{repo}/actions/runs/{run_id}",
        run_summary=(
            f"Commit: {sha}\n\n"
            f"coco ran from a {COMMAND} comment. The cluster jobs are in "
            "the linked run. The member of the team who posted it named this commit."
        ),
    )
    api_request("POST", f"https://api.github.com/repos/{repo}/check-runs", payload)
    print(f"Posted the check {APPROVED_CHECK_NAME!r}: {conclusion}.")


def run_rerun() -> None:
    env = os.environ
    try:
        repo = parse_repo(env.get("REPO", ""))
        sha = parse_head_sha(env.get("HEAD_SHA", ""))
    except ValueError as exc:
        print(f"::error::{exc}")
        raise SystemExit(1) from exc
    print(f"::notice::{rerun_gate(repo, sha)}")


def run_approved() -> None:
    env = os.environ
    try:
        repo = parse_repo(env.get("REPO", ""))
        sha = parse_head_sha(env.get("HEAD_SHA", ""))
    except ValueError as exc:
        print(f"::error::{exc}")
        raise SystemExit(1) from exc
    name = urllib.parse.quote(APPROVED_CHECK_NAME, safe="")
    url = f"https://api.github.com/repos/{repo}/commits/{sha}/check-runs?check_name={name}&per_page=100"
    try:
        runs = (api_request("GET", url) or {}).get("check_runs")
    except urllib.error.HTTPError as exc:
        print(f"::error::Could not read the check runs: HTTP {exc.code}; re-run this job.")
        raise SystemExit(1) from exc
    except (urllib.error.URLError, OSError, ValueError) as exc:
        print(
            f"::error::Could not read the check runs: {type(exc).__name__}; "
            "re-run this job."
        )
        raise SystemExit(1) from exc
    if find_approval(runs, sha):
        print(f"{APPROVED_CHECK_NAME} passed on {sha}.")
        return
    print(
        "::error::coco does not run from a fork pull request by itself. A member of "
        f"{TEAM_MENTION} starts it by posting the line from the comment of the bot "
        f"after reading the changes. Guide: {GUIDE}"
    )
    raise SystemExit(1)


COMMANDS = {
    "rerun": run_rerun,
    "approved": run_approved,
    "authorize": run_authorize,
    "request": run_request,
    "supersede": run_supersede,
    "report": run_report,
}


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1 or argv[0] not in COMMANDS:
        raise SystemExit(f"usage: rccl_coco_fork_gate.py {{{'|'.join(COMMANDS)}}}")
    COMMANDS[argv[0]]()


if __name__ == "__main__":
    main()
