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
  @ROCm/rccl-leads, and the repository is not frozen. A comment that does not
  start with the command, and a pull request that is not an open fork pull
  request to a listed base, are skipped. Every other refusal, and a failed
  read, gets a comment with the reason and fails the step. The team read uses
  an app token (TEAM_TOKEN) that no other step sees.
* ``start``: right after authorize, post the check "RCCL coco (approved)" on
  that sha as in progress, with a link to the run, and show the same status in
  the comment of the bot.
* ``report``: finish that check with the result of the cluster jobs (or post
  it, if ``start`` did not), and show the result in the comment of the bot.
* ``rerun``: re-run the failed jobs of the fork's own rccl-coco-pr.yml run for
  that sha, so its "RCCL PR gate" job reads the check again. It runs once at
  the start of the approved run and once at its end.
* ``approved``: run by that gate job, with its read-only token. It passes only
  when the sha has a successful "RCCL coco (approved)" check that the
  GitHub Actions app created. While that check is in progress it waits, and
  shows a link to the run. A failed check, or no check, fails the job with the
  reason.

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
import time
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

# The gate job waits this long for an approved run that is still going. The job
# timeout in rccl-coco-pr.yml is longer. A run that takes more is re-run by the
# fork workflow when it ends.
DEFAULT_WAIT_MINUTES = 300
POLL_SECONDS = 120
# Read errors in a row that the wait of the gate job puts up with.
MAX_READ_ERRORS = 3

GUIDE = "projects/rccl/docs/dev/coco-fork-pr-approval.md"
GUIDE_URL = f"https://github.com/ROCm/rocm-systems/blob/develop/{GUIDE}"
GUIDE_LINK = f"[Guide]({GUIDE_URL})"

# Who may approve: the members of this team of the repository's organization.
TEAM_SLUG = "rccl-leads"
TEAM_MENTION = "@ROCm/rccl-leads"
# The team in a comment that must not notify it. Only the request mentions it.
TEAM_QUIET = f"`{TEAM_MENTION}`"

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


def approval_state(check_runs: object, sha: str) -> "tuple[str, dict | None]":
    """What the approval check of *sha* says: ``(state, check)``.

    The input is the "check_runs" list of the REST answer. Only a check that
    is exactly the one of the fork workflow counts: this name, this sha, this
    app. The newest such check decides. The states are ``approved`` (done and
    green), ``running`` (not done), ``failed`` (done, not green) and
    ``missing`` (no such check).
    """
    mine = []
    if isinstance(check_runs, list):
        for run in check_runs:
            if not isinstance(run, dict):
                continue
            app = run.get("app")
            slug = app.get("slug") if isinstance(app, dict) else None
            if (
                run.get("name") == APPROVED_CHECK_NAME
                and run.get("head_sha") == sha
                and slug == APPROVED_CHECK_APP
            ):
                mine.append(run)
    if not mine:
        return "missing", None
    check = max(mine, key=lambda run: run["id"] if isinstance(run.get("id"), int) else 0)
    if check.get("status") != "completed":
        return "running", check
    if check.get("conclusion") == "success":
        return "approved", check
    return "failed", check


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


def start_payload(*, sha: str, details_url: str, approver: str) -> dict:
    """The check, posted as in progress when the approved run starts."""
    return {
        "name": APPROVED_CHECK_NAME,
        "head_sha": sha,
        "status": "in_progress",
        "details_url": details_url,
        "output": {
            "title": "coco is running on the clusters",
            "summary": (
                f"Commit: {sha}\n\n"
                f"{approver} approved this commit. The RCCL PR gate waits for "
                "this check. The cluster jobs are in the linked run. They can "
                "wait in the queue of a cluster before they start."
            ),
        },
    }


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
    """A comment that must not start a run; the text is the reason.

    A reason with a *marker* is given once on a pull request: the marker
    starts the reply, so a repeated line finds it and gets no second reply.
    """

    def __init__(self, text: str, marker: str = "") -> None:
        super().__init__(text)
        self.marker = marker


# Hidden text that starts the reply to a person who is not a member; {} is the login.
NOT_A_MEMBER_MARKER = "<!-- rccl-coco-fork-not-a-member {} -->"
# Hidden text that starts the reply to a line for a commit whose run is live; {} is the run id.
RUN_LIVE_MARKER = "<!-- rccl-coco-fork-run-live {} -->"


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


def asks_for_a_run(body: str) -> bool:
    """True when the comment starts with the command, as the `if:` of the workflow tests.

    GitHub's ``startsWith`` ignores case.
    """
    return body.lower().startswith(f"{COMMAND} ")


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


def post_comment(request: Request, repo: str, number: str, body: str) -> None:
    request("POST", f"https://api.github.com/repos/{repo}/issues/{number}/comments", {"body": body})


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


def check_runs_url(repo: str, sha: str) -> str:
    """The list of approval checks of *sha*. ``filter=all``: the default hides an unfinished check."""
    name = urllib.parse.quote(APPROVED_CHECK_NAME, safe="")
    return (
        f"https://api.github.com/repos/{repo}/commits/{sha}/check-runs"
        f"?check_name={name}&filter=all&per_page=100"
    )


def run_url(repo: str, run_id: str) -> str:
    return f"https://github.com/{repo}/actions/runs/{run_id}"


def read_check_runs(request: Request, repo: str, sha: str) -> object:
    """The "check_runs" list of the approval checks of *sha*; ReadError when GitHub cannot be read."""
    try:
        answer = request("GET", check_runs_url(repo, sha), None)
    except urllib.error.HTTPError as exc:
        raise ReadError(f"HTTP {exc.code}") from exc
    except (urllib.error.URLError, OSError, ValueError, RuntimeError) as exc:
        raise ReadError(type(exc).__name__) from exc
    if not isinstance(answer, dict):
        raise ReadError("unexpected answer")
    return answer.get("check_runs")


# A run in one of these states can still start its cluster jobs and finish its check.
LIVE_RUN_STATUSES = frozenset(["queued", "in_progress", "waiting", "pending", "requested"])


def live_run(request: Request, repo: str, details_url: object) -> "str | None":
    """The id of the run that *details_url* links to, when that run has not ended.

    None when the link is not a run of this repository, the run ended, or the
    run cannot be read: a check that stays in progress after its run ended
    must not block a new run.
    """
    match = re.fullmatch(re.escape(run_url(repo, "")) + r"([0-9]{1,20})", str(details_url))
    if not match:
        return None
    try:
        run = request("GET", f"https://api.github.com/repos/{repo}/actions/runs/{match.group(1)}", None)
    except (urllib.error.URLError, OSError, ValueError, RuntimeError) as exc:
        print(f"::warning::Could not read run {match.group(1)} ({type(exc).__name__}), so the line is accepted.")
        return None
    return match.group(1) if isinstance(run, dict) and run.get("status") in LIVE_RUN_STATUSES else None


def status_body(sha: str, state: str, url: str, approver: str) -> str:
    """The comment of the bot after approval: what the run for *sha* is doing.

    *state* is ``running``, ``success``, ``failure`` or ``cancelled``.
    """
    head = f"{REQUEST_MARKER}\nCommit: `{sha}`\n\n"
    if state == "running":
        return (
            f"{head}Approved by {approver}. coco is running on the clusters: {url}\n\n"
            "The check \"RCCL PR gate\" waits for it and turns green or red when "
            "it ends. A cluster can queue the jobs for an hour or more before "
            "they start. If the gate is still red after the run ends, re-run "
            "its failed jobs. A push cancels this run and replaces this comment.\n"
        )
    if state == "success":
        return (
            f"{head}coco passed on this commit: {url}\n\n"
            "The check \"RCCL PR gate\" turns green when it reads this result. "
            "A push replaces this comment.\n"
        )
    reason = "was cancelled" if state == "cancelled" else "did not pass"
    return (
        f"{head}coco {reason} on this commit: {url}\n\n"
        f"To run it again on the same commit, a member of `{TEAM_MENTION}` posts "
        f"this line as a comment:\n\n```\n{COMMAND} {sha}\n```\n\n"
        "A push replaces this comment.\n"
    )


def update_status(repo: str, number: str, sha: str, body: str, request: Request = api_request) -> bool:
    """Replace the text of the bot comment for *sha*; return True when it was replaced.

    A comment that names another commit is left alone: a push posted a newer
    one, and a late job of an older run must not write over it.
    """
    base = f"https://api.github.com/repos/{repo}/issues"
    for comment in list_pages(request, f"{base}/{number}/comments"):
        user = (comment or {}).get("user") or {}
        text = (comment or {}).get("body") or ""
        if user.get("login") == BOT_LOGIN and REQUEST_MARKER in text and f"`{sha}`" in text:
            request("PATCH", f"{base}/comments/{comment['id']}", {"body": body})
            return True
    return False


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

    A comment that does not start with the command, a closed pull request, a
    pull request that is not from a fork and a base branch that is not listed
    are all skipped. A comment that starts with the command but has no exact
    line is rejected. Raises ``ReadError`` when GitHub cannot be read.
    """
    repo, number, sender = parse_repo(repo), parse_pr_number(number), parse_login(sender)
    sha = parse_command(body)
    if sha is None and not asks_for_a_run(body):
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
            "coco did not start, because RCCL pull requests are frozen. "
            f"Reason: {frozen}\n\nPost the line again after the freeze ends."
        )
    if not is_team_member(repo.split("/")[0], sender, team_request):
        raise Rejected(
            f"coco did not start. Only a member of {TEAM_QUIET} can start coco, "
            f"and {sender} is not a member.\n\n**Author:** you do not have to post "
            "the line. A member of that team posts it after reading the changes. "
            f"{GUIDE_LINK}",
            NOT_A_MEMBER_MARKER.format(sender),
        )
    if sha is None:
        raise Rejected(
            "coco did not start. The first line of the comment must be exactly "
            f"`{COMMAND} <the full 40-character sha of the head>`. Copy the line "
            f"from the newest comment of the bot. {GUIDE_LINK}"
        )
    if head.get("sha") != sha:
        raise Rejected(
            f"coco did not start. The pull request head is now "
            f"`{str(head.get('sha'))[:12]}`, not `{sha[:12]}`. Read the new changes. "
            f"Then post the line from the newest comment of the bot. {GUIDE_LINK}"
        )
    state, check = approval_state(read_check_runs(request, repo, sha), sha)
    if state == "approved":
        raise Rejected(
            f"coco already passed on `{sha[:12]}`: {(check or {}).get('details_url')}. "
            "There is nothing to run. After a push, the new commit needs a new line."
        )
    run_id = live_run(request, repo, check.get("details_url")) if state == "running" and check else None
    if run_id:
        raise Rejected(
            f"coco did not start, because coco already runs on `{sha[:12]}`: "
            f"{run_url(repo, run_id)}. Wait for that run to end, or cancel it. "
            "Then post the line again if coco must run again.",
            RUN_LIVE_MARKER.format(run_id),
        )
    return sha


RERUN_WAIT_TRIES = 10
RERUN_WAIT_SECONDS = 30


def rerun_gate(
    repo: str,
    sha: str,
    request: Request = api_request,
    sleep: "Callable[[float], None] | None" = None,
) -> str:
    """Re-run the failed jobs of the fork's gate run; return what happened.

    A gate run that is still going gets a few minutes to end: its gate job is
    short when no check waits for it. A missing run, a run that is still going
    after that and a refusal from GitHub are reported, not raised: the check
    is already posted and the team member can re-run the failed jobs by hand.
    """
    sleep = sleep or time.sleep
    url = (
        f"https://api.github.com/repos/{repo}/actions/workflows/{GATE_WORKFLOW}"
        f"/runs?head_sha={sha}&event=pull_request&per_page=30"
    )
    run = None
    for attempt in range(RERUN_WAIT_TRIES):
        runs = (request("GET", url, None) or {}).get("workflow_runs")
        run = newest_run(runs, sha)
        if run is None:
            return "No rccl-coco-pr.yml run exists for this commit yet. It reads the check when it starts."
        if run.get("status") == "completed":
            break
        if attempt + 1 < RERUN_WAIT_TRIES:
            sleep(RERUN_WAIT_SECONDS)
    assert run is not None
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


def reply(env: Mapping[str, str], text: str) -> None:
    """Post *text* as a new comment on the pull request. A failure is a warning only."""
    try:
        post_comment(api_request, env["REPO"], env["PR_NUMBER"], text)
    except (urllib.error.URLError, OSError, ValueError, RuntimeError) as exc:
        print(f"::warning::Could not post the reason: {type(exc).__name__}.")


def told_before(env: Mapping[str, str], marker: str) -> bool:
    """True when a comment of the bot on the pull request starts with *marker*.

    A failed read counts as no: the bot replies again rather than not at all.
    """
    url = f"https://api.github.com/repos/{env['REPO']}/issues/{env['PR_NUMBER']}/comments"
    try:
        comments = list_pages(api_request, url)
    except (ReadError, urllib.error.URLError, OSError, ValueError, RuntimeError):
        return False
    return any(
        ((comment or {}).get("user") or {}).get("login") == BOT_LOGIN
        and str((comment or {}).get("body") or "").startswith(marker)
        for comment in comments
    )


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
        if not exc.marker:
            reply(env, str(exc))
        elif told_before(env, exc.marker):
            # One reply for each reason, however often the line is posted.
            print("The bot already gave this reason on this pull request.")
        else:
            reply(env, f"{exc.marker}\n{exc}")
        raise SystemExit(1) from exc
    except ReadError as exc:
        print(f"::error::Could not read from GitHub ({exc}), so coco did not start.")
        reply(env, "coco did not start, because GitHub could not be read. Post the line again.")
        raise SystemExit(1) from exc
    if sha is None:
        set_github_output({"proceed": "false"})
        print("This comment does not start a run.")
        return
    set_github_output(
        {"proceed": "true", "sha": sha, "number": env["PR_NUMBER"], "approver": env["SENDER"]}
    )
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


def parse_run_env(env: Mapping[str, str]) -> "tuple[str, str, str]":
    """The repository, the authorized sha and the run id; ValueError when one is bad."""
    repo = parse_repo(env.get("REPO", ""))
    sha = parse_head_sha(env.get("HEAD_SHA", ""))
    run_id = env.get("RUN_ID", "")
    if not RUN_ID.fullmatch(run_id):
        raise ValueError("The run id is not a number.")
    return repo, sha, run_id


def show_status(env: Mapping[str, str], repo: str, sha: str, state: str, url: str) -> None:
    """Put the state of the run in the comment of the bot. A failure is a warning only."""
    try:
        number = parse_pr_number(env.get("PR_NUMBER", ""))
        approver = parse_login(env.get("APPROVER", ""))
        shown = update_status(
            repo, number, sha, status_body(sha, state, url, approver), api_request
        )
    except (ValueError, ReadError, urllib.error.URLError, OSError) as exc:
        print(f"::warning::Could not update the comment of the bot: {exc}")
        return
    if not shown:
        print("The comment of the bot names another commit, so it was left alone.")


def run_start() -> None:
    env = os.environ
    try:
        repo, sha, run_id = parse_run_env(env)
        approver = parse_login(env.get("APPROVER", ""))
    except ValueError as exc:
        print(f"::error::{exc}")
        raise SystemExit(1) from exc
    url = run_url(repo, run_id)
    check = api_request(
        "POST",
        f"https://api.github.com/repos/{repo}/check-runs",
        start_payload(sha=sha, details_url=url, approver=approver),
    )
    check_id = (check or {}).get("id")
    if not isinstance(check_id, int):
        print("::error::GitHub did not return the id of the check.")
        raise SystemExit(1)
    set_github_output({"check_id": str(check_id)})
    print(f"Posted the check {APPROVED_CHECK_NAME!r} as in progress: {url}")
    show_status(env, repo, sha, "running", url)


def run_report() -> None:
    env = os.environ
    try:
        repo, sha, run_id = parse_run_env(env)
        check_id = env.get("CHECK_ID", "")
        if check_id and not RUN_ID.fullmatch(check_id):
            raise ValueError("The check id is not a number.")
    except ValueError as exc:
        print(f"::error::{exc}")
        raise SystemExit(1) from exc
    conclusion = check_conclusion(env.get("SETUP_RESULT", ""), env.get("RUN_RESULT", ""))
    url = run_url(repo, run_id)
    payload = check_run_payload(
        sha=sha,
        conclusion=conclusion,
        details_url=url,
        run_summary=(
            f"Commit: {sha}\n\n"
            f"coco ran from a {COMMAND} comment. The cluster jobs are in "
            "the linked run. The member of the team who posted it named this commit."
        ),
    )
    if check_id:
        # The check that `start` posted: finish it. The sha is already on it.
        payload.pop("head_sha")
        api_request("PATCH", f"https://api.github.com/repos/{repo}/check-runs/{check_id}", payload)
    else:
        api_request("POST", f"https://api.github.com/repos/{repo}/check-runs", payload)
    print(f"Posted the check {APPROVED_CHECK_NAME!r}: {conclusion}.")
    show_status(env, repo, sha, conclusion, url)


def run_rerun() -> None:
    env = os.environ
    try:
        repo = parse_repo(env.get("REPO", ""))
        sha = parse_head_sha(env.get("HEAD_SHA", ""))
    except ValueError as exc:
        print(f"::error::{exc}")
        raise SystemExit(1) from exc
    result = rerun_gate(repo, sha)
    level = "warning" if "Re-run its failed jobs" in result or "by hand" in result else "notice"
    print(f"::{level}::{result}")


def say_to_summary(text: str) -> None:
    """Add a line to the job summary of the gate job."""
    path = os.environ.get("GITHUB_STEP_SUMMARY", "")
    if path:
        with open(path, "a", encoding="utf-8") as summary:
            summary.write(text + "\n")


NOT_APPROVED = (
    "coco does not run from a fork pull request by itself. A member of "
    f"{TEAM_MENTION} starts it by posting the line from the comment of the bot "
    "after reading the changes. This job then starts again and waits for the "
    f"run. Guide: {GUIDE}"
)


def wait_for_approval(
    fetch: "Callable[[], object]",
    sha: str,
    *,
    max_wait: float,
    interval: float = POLL_SECONDS,
    sleep: "Callable[[float], None] | None" = None,
    clock: "Callable[[], float] | None" = None,
    say: "Callable[[str], None]" = print,
) -> "tuple[str, dict | None]":
    """Read the approval check until it is done, or *max_wait* seconds pass.

    Return ``(state, check)`` as ``approval_state`` does. A run that is still
    going when the time ends gives ``("running", check)``. More than
    MAX_READ_ERRORS read errors in a row raise ``ReadError``.
    """
    sleep = sleep or time.sleep
    clock = clock or time.monotonic
    started = clock()
    errors = 0
    shown = False
    check: "dict | None" = None
    while True:
        try:
            state, check = approval_state(fetch(), sha)
            errors = 0
        except ReadError as exc:
            errors += 1
            if errors > MAX_READ_ERRORS:
                raise
            say(f"::warning::Could not read the check runs ({exc}); trying again.")
            state = "running"
        if state != "running":
            return state, check
        elapsed = clock() - started
        if elapsed >= max_wait:
            return state, check
        if check is not None:
            if shown:
                say(f"Still running after {int(elapsed // 60)} min: {check.get('details_url')}")
            else:
                say(
                    f"::notice::{APPROVED_CHECK_NAME} is running: "
                    f"{check.get('details_url')}. This job waits for it."
                )
                shown = True
        sleep(interval)


def run_approved() -> None:
    env = os.environ
    try:
        repo = parse_repo(env.get("REPO", ""))
        sha = parse_head_sha(env.get("HEAD_SHA", ""))
        wait = float(env.get("APPROVAL_WAIT_MINUTES") or DEFAULT_WAIT_MINUTES) * 60
    except ValueError as exc:
        print(f"::error::{exc}")
        raise SystemExit(1) from exc
    try:
        state, check = wait_for_approval(lambda: read_check_runs(api_request, repo, sha), sha, max_wait=wait)
    except ReadError as exc:
        print(f"::error::Could not read the check runs: {exc}; re-run this job.")
        raise SystemExit(1) from exc
    link = (check or {}).get("details_url")
    if state == "approved":
        say_to_summary(f"coco passed on `{sha}`: {link}")
        print(f"{APPROVED_CHECK_NAME} passed on {sha}.")
        return
    if state == "running":
        print(
            f"::error::coco is still running after {int(wait // 60)} min: {link}. "
            "This job restarts when that run ends. Re-run it by hand if it does not."
        )
    elif state == "failed":
        verb = "was cancelled" if (check or {}).get("conclusion") == "cancelled" else "did not pass"
        print(
            f"::error::coco {verb} on this commit: {link}. A member of "
            f"{TEAM_MENTION} posts the line again to run it again on the same "
            "commit. A push needs a new line."
        )
    else:
        say_to_summary("Waiting for a member of the team to approve this commit.")
        print(f"::error::{NOT_APPROVED}")
    raise SystemExit(1)


COMMANDS = {
    "start": run_start,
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
