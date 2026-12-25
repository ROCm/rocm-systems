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

* ``request``: after a push to a fork pull request that changes RCCL, replace
  the comment of the bot with a new one. It tells the author that they have
  nothing to do, and asks the team @ROCm/rccl-leads to post the line
  ``/run-coco <sha>``. It notifies the team only when the team is a requested
  reviewer. A pull request that changes no RCCL path gets no comment.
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
  it, if ``start`` did not). Then replace the comment of the bot with a new
  comment that gives the result and each job that failed, so that GitHub
  sends a notification.
* ``rerun``: re-run the failed jobs of the fork's own rccl-coco-pr.yml run for
  that sha, so its "RCCL PR gate" job reads the check again. It runs once at
  the start of the approved run and once at its end. When GitHub holds that
  run for a click on "Approve workflows to run", a second comment of the bot
  says so.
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
from rccl_coco_matrix import PR_CLUSTERS
from rccl_detect_coco_changes import touches_coco

# The comment that approves a run: this word, a space and the full head sha.
COMMAND = "/run-coco"
COMMAND_LINE = re.compile(re.escape(COMMAND) + r" ([0-9a-f]{40})")
# Hidden text that marks the comment of the bot, so the next push can replace it.
REQUEST_MARKER = "<!-- rccl-coco-fork-request -->"
# Hidden text that marks the comment that asks for "Approve workflows to run".
HELD_MARKER = "<!-- rccl-coco-fork-held -->"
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

# What an approved run did: the conclusion and the title of its check.
OUTCOMES = {
    "passed": ("success", "coco passed"),
    "failed": ("failure", "coco failed"),
    "cancelled": ("cancelled", "coco was cancelled"),
    "not_started": ("failure", "coco did not start"),
}
START_TITLE = "coco started. Cluster jobs can wait in a queue."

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


def run_outcome(start: str, setup: str, run: str) -> str:
    """The key of OUTCOMES for the results of the jobs start, setup and run.

    The cluster jobs run only after start and setup. If one of the two did not
    succeed, coco did not start, which is not a result of the change.
    """
    if "cancelled" in (start, setup, run):
        return "cancelled"
    if start != "success" or setup != "success":
        return "not_started"
    return "passed" if run == "success" else "failed"


def check_outcome(check: "dict | None") -> str:
    """The key of OUTCOMES that a finished approval check shows."""
    check = check or {}
    if check.get("conclusion") == "success":
        return "passed"
    if check.get("conclusion") == "cancelled":
        return "cancelled"
    output = check.get("output")
    title = output.get("title") if isinstance(output, dict) else None
    return "not_started" if title == OUTCOMES["not_started"][1] else "failed"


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
            "title": START_TITLE,
            "summary": (
                f"Commit: {sha}\n\n"
                f"Approved by {approver}. The check \"RCCL PR gate\" waits for this "
                "check. The linked run holds the cluster jobs."
            ),
        },
    }


def check_run_payload(
    *, sha: str, outcome: str, details_url: str, approver: str, failures: "list[str]"
) -> dict:
    """The finished check. *failures* are the lines of ``describe_failures``."""
    conclusion, title = OUTCOMES[outcome]
    detail = (
        "\n".join(failures)
        if failures
        else "Open the linked run to see the result of each cluster."
    )
    return {
        "name": APPROVED_CHECK_NAME,
        "head_sha": sha,
        "status": "completed",
        "conclusion": conclusion,
        "details_url": details_url,
        "output": {
            "title": title,
            "summary": f"Commit: {sha}\n\nApproved by {approver}.\n\n{detail}",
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


def command_block(sha: str) -> str:
    return f"```\n{COMMAND} {sha}\n```"


NOT_A_REVIEWER = (
    f"**The team {TEAM_QUIET} has no open review request on this pull request, "
    "so this comment did not notify it.** Someone with write access must request "
    "a review from the team, again if the team already reviewed. GitHub then "
    "notifies the team.\n\n"
)


def request_body(sha: str, notify: bool = True) -> str:
    """The comment of the bot: who must act, and the line to copy.

    With *notify*, this is the only comment that mentions the team without
    backticks, so that the team gets a notification.
    """
    team = TEAM_MENTION if notify else TEAM_QUIET
    return (
        f"{REQUEST_MARKER}\n"
        "**Author:** you do not have to do anything. Do not post the line "
        "below. Only a member of the team below can start coco.\n\n"
        f"**{team}:** one of you must start coco on this pull request. "
        "Read the changes at this commit. Then post this line as a comment:\n\n"
        f"{command_block(sha)}\n\n"
        f"{'' if notify else NOT_A_REVIEWER}"
        "coco did not run by itself, because this pull request comes from a "
        "fork. A fork gets no secrets.\n\n"
        f"Commit: `{sha}`\n\n"
        "If the checks show \"Approve workflows to run\", someone with write "
        "access must also click it. If nobody clicks it, the check \"RCCL PR "
        "gate\" cannot start.\n\n"
        "A push replaces this comment. A line for an older commit does nothing. "
        f"{GUIDE_LINK}\n"
    )


def held_body(sha: str) -> str:
    """The comment of the bot when GitHub holds the fork's own workflow run."""
    return (
        f"{HELD_MARKER}\n"
        "**Someone with write access must click \"Approve workflows to run\" "
        "on this pull request.**\n\n"
        "GitHub holds the checks of this pull request. Until somebody clicks "
        "the button, the check \"RCCL PR gate\" cannot start and cannot read "
        "the coco result. Then it starts by itself. The author cannot click it.\n\n"
        f"Commit: `{sha}`\n"
    )


def list_pages(request: Request, url: str, pages: int = COMMENT_PAGES) -> list:
    """All items of a paginated list answer, up to *pages* pages."""
    items: list = []
    for page in range(1, pages + 1):
        answer = request("GET", f"{url}{'&' if '?' in url else '?'}per_page=100&page={page}", None)
        if not isinstance(answer, list):
            raise ReadError("unexpected answer")
        items.extend(answer)
        if len(answer) < 100:
            break
    return items


def bot_comments(
    request: Request, repo: str, number: str, markers: "tuple[str, ...]", sha: str = ""
) -> list:
    """The comments of the bot that hold one of *markers*, and name *sha* when it is given."""
    url = f"https://api.github.com/repos/{repo}/issues/{number}/comments"
    found = []
    for comment in list_pages(request, url):
        user = (comment or {}).get("user") or {}
        text = (comment or {}).get("body") or ""
        if (
            user.get("login") == BOT_LOGIN
            # At the start only: a comment can quote fork text that holds a marker.
            and any(text.startswith(marker) for marker in markers)
            and (not sha or f"`{sha}`" in text)
        ):
            found.append(comment)
    return found


def delete_comments(request: Request, repo: str, comments: list) -> None:
    for comment in comments:
        try:
            request("DELETE", f"https://api.github.com/repos/{repo}/issues/comments/{comment['id']}", None)
        except urllib.error.HTTPError as exc:
            if exc.code != 404:
                raise


def post_comment(request: Request, repo: str, number: str, body: str) -> None:
    request("POST", f"https://api.github.com/repos/{repo}/issues/{number}/comments", {"body": body})


def request_team(
    changed_files: "list[str] | None", requested_teams: "list[str]", base_branch: str
) -> "bool | None":
    """Whether the request comment notifies the team, or None for no request comment.

    A pull request that changes no RCCL path (the same rule as the change
    filter of the RCCL PR gate) gets no comment: its gate passes without
    coco. ``changed_files`` is None when the list is not complete; that pull
    request gets a comment. The comment notifies the team only when the team
    is already a requested reviewer.
    """
    if changed_files is not None and not touches_coco(changed_files, base_branch):
        return None
    return TEAM_SLUG in requested_teams


# The files API lists at most 3000 files, 100 on a page.
FILE_PAGES = 30


def read_request_inputs(
    repo: str, number: str, request: Request
) -> "tuple[list[str] | None, list[str], str]":
    """The changed paths, the slugs of the requested teams and the base branch of the pull request.

    A renamed file counts at its old path too, as in the change filter of the
    gate. The paths are None when the files API stops at its limit.
    """
    pull = request("GET", f"https://api.github.com/repos/{repo}/pulls/{number}", None)
    if not isinstance(pull, dict):
        raise ReadError("unexpected answer")
    teams = [
        team.get("slug")
        for team in pull.get("requested_teams") or []
        if isinstance(team, dict)
    ]
    base = pull.get("base") if isinstance(pull.get("base"), dict) else {}
    entries = list_pages(request, f"https://api.github.com/repos/{repo}/pulls/{number}/files", FILE_PAGES)
    paths = [
        entry[key]
        for entry in entries
        for key in ("filename", "previous_filename")
        if isinstance(entry, dict) and isinstance(entry.get(key), str)
    ]
    complete = len(entries) < FILE_PAGES * 100
    return paths if complete else None, teams, str(base.get("ref") or "")


def post_request(repo: str, number: str, sha: str, request: Request = api_request) -> bool:
    """Post a new request for *sha* and delete the old comments of the bot.

    Return False when the pull request changes no RCCL path, so no request is posted.
    """
    notify = request_team(*read_request_inputs(repo, number, request))
    old = bot_comments(request, repo, number, (REQUEST_MARKER, HELD_MARKER))
    # Post first: if the post fails, the old line stays.
    if notify is not None:
        post_comment(request, repo, number, request_body(sha, notify))
    delete_comments(request, repo, old)
    return notify is not None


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


STUCK_CHECK = (
    "**The check \"RCCL coco (approved)\" did not get this result.** So the check "
    "\"RCCL PR gate\" cannot read it. Someone with write access opens the run "
    "and clicks \"Re-run failed jobs\"."
)
NO_REPORTS = (
    "**The bot could not post the coco report of each cluster.** Open the run "
    "and read the summary of each cluster job."
)


def status_body(
    sha: str,
    state: str,
    url: str,
    approver: str,
    failures: "list[str] | None" = None,
    warnings: "list[str] | None" = None,
) -> str:
    """The comment of the bot after approval: what the run for *sha* is doing.

    *state* is ``running`` or a key of OUTCOMES. *failures* are the lines of
    ``describe_failures``. *warnings* are paragraphs such as STUCK_CHECK and
    NO_REPORTS, for a part of the run that did not reach the pull request.
    """
    head = f"{REQUEST_MARKER}\n"
    tail = f"Commit: `{sha}`. Approved by {approver}. A push replaces this comment.\n"
    if state == "running":
        return (
            f"{head}**coco started** on the clusters: {url}\n\n"
            "The cluster jobs can wait in a queue for an hour or more. The check "
            "\"RCCL PR gate\" waits for coco, then turns green or red. The author "
            "does not have to do anything. A push cancels this run.\n\n"
            f"{tail}"
        )
    parts = [f"{head}**{OUTCOMES[state][1]}** on this commit: {url}"]
    if failures:
        parts.append("What did not pass:\n\n" + "\n".join(failures))
    again = f"a member of {TEAM_QUIET} posts this line"
    block = command_block(sha)
    if state == "passed":
        parts.append(
            "The check \"RCCL PR gate\" turns green in a few minutes. If it stays "
            "red, someone with write access opens the \"RCCL coco PR\" run of this "
            "pull request and clicks \"Re-run failed jobs\"."
        )
    elif state == "failed":
        parts.append(
            "The bot posted the coco report of each cluster above, if coco wrote "
            "one. If the change caused the failure, the author pushes a fix. If a "
            f"cluster caused it, {again} to run coco again on this commit:\n\n{block}"
        )
    elif state == "not_started":
        parts.append(
            "The cluster jobs did not run, so this is not a result of the change. "
            f"To try again, {again}:\n\n{block}"
        )
    else:
        parts.append(f"The run stopped before it ended. To try again, {again}:\n\n{block}")
    parts.extend(warnings or [])
    parts.append(tail)
    return "\n\n".join(parts)


def status_comments(request: Request, repo: str, number: str, sha: str) -> "list | None":
    """The comments of the bot for *sha*, or None when the bot must post nothing.

    With no comment of the bot at all (none posted, deleted, or too far back
    to read), the list is empty and the caller posts a new comment. None, with
    a log line that says why, in two cases:

    * The comments of the bot name only another commit: a push posted them,
      and a late job of an older run must not write over them.
    * The bot has no comment and *sha* is no longer the head: a push that
      changes no RCCL path deletes the request, posts none, and cancels this
      run, which must then post nothing.
    """
    comments = bot_comments(request, repo, number, (REQUEST_MARKER,))
    mine = [comment for comment in comments if f"`{sha}`" in (comment.get("body") or "")]
    if mine:
        return mine
    if comments:
        print("The comment of the bot names another commit, so it was left alone.")
        return None
    pull = request("GET", f"https://api.github.com/repos/{repo}/pulls/{number}", None)
    if not isinstance(pull, dict):
        raise ReadError("unexpected answer")
    head = (pull.get("head") or {}).get("sha")
    if head != sha:
        print(
            f"::notice::This run is for commit {sha[:12]}, but the head of the pull request is now "
            f"{str(head)[:12]}. The bot posts no comment for an older commit."
        )
        return None
    return []


def update_status(repo: str, number: str, sha: str, body: str, request: Request = api_request) -> bool:
    """Put *body* in the bot comment for *sha*; return False when it was left alone.

    It edits the comment, or posts a new one when the bot has none. An edit
    sends no notification.
    """
    old = status_comments(request, repo, number, sha)
    if old is None:
        return False
    if old:
        request("PATCH", f"https://api.github.com/repos/{repo}/issues/comments/{old[0]['id']}", {"body": body})
    else:
        post_comment(request, repo, number, body)
    return True


def repost_status(repo: str, number: str, sha: str, body: str, request: Request = api_request) -> bool:
    """Post *body* as a new comment and delete the bot comment for *sha*.

    A new comment sends a notification. Return False when it was left alone,
    by the same rule as ``update_status``.
    """
    old = status_comments(request, repo, number, sha)
    if old is None:
        return False
    # Post first: if the post fails, the old comment stays.
    post_comment(request, repo, number, body)
    delete_comments(request, repo, old)
    return True


def show_held(repo: str, number: str, sha: str, held: bool, request: Request = api_request) -> None:
    """Post the "Approve workflows to run" comment for *sha* once, or delete it when GitHub no longer holds the run."""
    old = bot_comments(request, repo, number, (HELD_MARKER,), sha)
    if held and not old:
        post_comment(request, repo, number, held_body(sha))
    elif not held:
        delete_comments(request, repo, old)


# The job conclusions that the result comment lists, and how it says them.
BAD_JOB = {"failure": "failed", "cancelled": "was cancelled", "timed_out": "timed out"}
# The jobs of rccl-coco-pr-fork.yml that the result names: the cluster jobs
# ("Ruby / ruby64-rccl-pr-smoke"), and `start` and `setup`, which must pass
# before the cluster jobs start. The other jobs only talk to GitHub.
COCO_JOBS = frozenset(
    ["Show the run on the pull request", "Setup"]
    + [f"{cluster['name']} / {cluster['prefix']}-rccl-pr-smoke" for cluster in PR_CLUSTERS]
)
# Annotation text that says nothing more than the failed step does.
NOISE = re.compile(r"^Process completed with exit code \d+\.$")
MAX_ERRORS_PER_JOB = 3
MAX_ERROR_CHARS = 300


def quote(text: str) -> str:
    """*text* as one inline code span: no Markdown, no mention, no link, no marker."""
    flat = " ".join(str(text).replace("`", "'").replace("<!--", "").split())
    if len(flat) > MAX_ERROR_CHARS:
        flat = flat[: MAX_ERROR_CHARS - 3] + "..."
    return f"`{flat}`"


def describe_failures(repo: str, run_id: str, request: Request = api_request) -> "list[str]":
    """One Markdown line for each coco job of this run that failed or was cancelled.

    The coco jobs are the cluster jobs and the two jobs they wait for (COCO_JOBS).
    The line names the job (the cluster and the coco job), the step that
    failed, the first error annotations and the link to the log of the job.
    The annotation text can come from the fork's code, so it is quoted.
    """
    answer = request("GET", f"https://api.github.com/repos/{repo}/actions/runs/{run_id}/jobs?per_page=100", None)
    jobs = answer.get("jobs") if isinstance(answer, dict) else None
    lines = []
    for job in jobs if isinstance(jobs, list) else []:
        verb = BAD_JOB.get(job.get("conclusion")) if isinstance(job, dict) else None
        if verb is None or job.get("name") not in COCO_JOBS:
            continue
        steps = [
            step.get("name")
            for step in job.get("steps") or []
            if isinstance(step, dict) and step.get("conclusion") in BAD_JOB
        ]
        line = f"- **{job.get('name')}** {verb}"
        if steps:
            line += f" in the step \"{steps[0]}\""
        line += "."
        if isinstance(job.get("id"), int):
            # The id of a job is also the id of its check run.
            try:
                notes = request("GET", f"https://api.github.com/repos/{repo}/check-runs/{job['id']}/annotations", None)
            except (urllib.error.URLError, OSError, ValueError):
                notes = None
            errors = [
                note.get("message")
                for note in (notes if isinstance(notes, list) else [])
                if isinstance(note, dict)
                and note.get("annotation_level") == "failure"
                and not NOISE.match(str(note.get("message")))
            ][:MAX_ERRORS_PER_JOB]
            if errors:
                line += " Errors: " + ", ".join(quote(error) for error in errors)
        if isinstance(job.get("html_url"), str) and job["html_url"].startswith(f"https://github.com/{repo}/"):
            line += f" [Log of the job]({job['html_url']})"
        lines.append(line)
    return lines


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
    number: str,
    sha: str,
    request: Request = api_request,
    sleep: "Callable[[float], None] | None" = None,
) -> "tuple[str, str, bool]":
    """Re-run the failed jobs of the fork's gate run, when it failed or was cancelled.

    Return ``(level, message, held)``: the annotation level, what happened, and
    True when GitHub holds the run for a click on "Approve workflows to run".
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
            return (
                "notice",
                "No rccl-coco-pr.yml run exists for this commit yet. It reads the check when it starts.",
                False,
            )
        if run.get("status") == "completed":
            break
        if attempt + 1 < RERUN_WAIT_TRIES:
            sleep(RERUN_WAIT_SECONDS)
    assert run is not None
    if run.get("status") != "completed":
        return "warning", f"Run {run['id']} is still going. Re-run its failed jobs when it ends.", False
    if run.get("conclusion") == "action_required":
        return (
            "warning",
            f"GitHub holds run {run['id']}. Someone with write access must click "
            "\"Approve workflows to run\" on the pull request.",
            True,
        )
    # A manual run of the same workflow shares the concurrency group and cancels
    # the waiting gate run, so a cancelled run is re-run as a failed one is,
    # unless the re-run would cancel a live run in turn.
    if run.get("conclusion") not in ("failure", "cancelled"):
        return (
            "notice",
            f"Run {run['id']} ended as {run.get('conclusion')!r}, not 'failure' or 'cancelled'. "
            "Not re-running it.",
            False,
        )
    if run.get("conclusion") == "cancelled":
        blocked = cancelled_rerun_blocked(request, repo, number, sha)
        if blocked:
            return (*blocked, False)
    try:
        request("POST", f"https://api.github.com/repos/{repo}/actions/runs/{run['id']}/rerun-failed-jobs", None)
    except urllib.error.HTTPError as exc:
        if exc.code in (403, 409, 422):
            return (
                "warning",
                f"GitHub did not re-run run {run['id']} (HTTP {exc.code}). Re-run its failed jobs by hand.",
                False,
            )
        raise
    return "notice", f"Re-ran the failed jobs of run {run['id']}, which ended as {run.get('conclusion')!r}.", False


def cancelled_rerun_blocked(request: Request, repo: str, number: str, sha: str) -> "tuple[str, str] | None":
    """Why a cancelled gate run must not be re-run now, as ``(level, message)``; None when it may be.

    The re-run joins the concurrency group of the pull request, which cancels
    a run in progress: a manual run, or the gate run of a newer commit. The
    run list does not tell which pull request a manual run is for, so any live
    run of the workflow blocks.
    """
    base = f"https://api.github.com/repos/{repo}"
    unreadable = (
        "warning",
        f"Could not read the pull request or the live runs of {GATE_WORKFLOW}, so the gate was "
        "not re-run. Re-run it by hand when no run of that workflow is live.",
    )
    try:
        pull = request("GET", f"{base}/pulls/{number}", None)
        if not isinstance(pull, dict):
            return unreadable
        if (pull.get("head") or {}).get("sha") != sha:
            return "notice", f"{sha[:12]} is no longer the head of the pull request, so its gate run was not re-run."
        lists = [
            request("GET", f"{base}/actions/workflows/{GATE_WORKFLOW}/runs?status={status}&per_page=1", None)
            for status in ("in_progress", "queued")
        ]
    except (urllib.error.URLError, OSError, ValueError, RuntimeError):
        return unreadable
    if not all(isinstance(answer, dict) and isinstance(answer.get("workflow_runs"), list) for answer in lists):
        return unreadable
    if any(answer["workflow_runs"] for answer in lists):
        return "warning", "A run of this workflow is live, so the gate was not re-run. Re-run it by hand when that run ends."
    return None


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
        posted = post_request(repo, number, sha)
    except (ValueError, ReadError, urllib.error.URLError, OSError) as exc:
        print(f"::error::Could not post the request comment: {exc}")
        raise SystemExit(1) from exc
    if posted:
        print(f"Posted the request comment for {sha}.")
    else:
        print("This pull request changes no RCCL path, so coco is not needed and no request comment was posted.")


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


def show_status(
    env: Mapping[str, str],
    repo: str,
    sha: str,
    body: str,
    show: "Callable[[str, str, str, str, Request], bool]" = update_status,
) -> None:
    """Put *body* in the comment of the bot with *show*. A failure is a warning only."""
    try:
        show(repo, parse_pr_number(env.get("PR_NUMBER", "")), sha, body, api_request)
    except (ValueError, ReadError, urllib.error.URLError, OSError) as exc:
        print(f"::warning::Could not update the comment of the bot: {exc}")


def run_start() -> None:
    env = os.environ
    try:
        repo, sha, run_id = parse_run_env(env)
        approver = parse_login(env.get("APPROVER", ""))
    except ValueError as exc:
        print(f"::error::{exc}")
        raise SystemExit(1) from exc
    url = run_url(repo, run_id)
    try:
        check = api_request(
            "POST",
            f"https://api.github.com/repos/{repo}/check-runs",
            start_payload(sha=sha, details_url=url, approver=approver),
        )
    except (urllib.error.URLError, OSError, ValueError) as exc:
        print(f"::error::Could not post the check {APPROVED_CHECK_NAME!r} ({exc}), so coco does not start.")
        raise SystemExit(1) from exc
    check_id = (check or {}).get("id")
    if not isinstance(check_id, int):
        print("::error::GitHub did not return the id of the check, so coco does not start.")
        raise SystemExit(1)
    set_github_output({"check_id": str(check_id)})
    print(f"Posted the check {APPROVED_CHECK_NAME!r} as in progress: {url}")
    show_status(env, repo, sha, status_body(sha, "running", url, approver))


def run_report() -> None:
    env = os.environ
    try:
        repo, sha, run_id = parse_run_env(env)
        approver = parse_login(env.get("APPROVER", ""))
        check_id = env.get("CHECK_ID", "")
        if check_id and not RUN_ID.fullmatch(check_id):
            raise ValueError("The check id is not a number.")
    except ValueError as exc:
        print(f"::error::{exc}")
        raise SystemExit(1) from exc
    outcome = run_outcome(
        env.get("START_RESULT", ""), env.get("SETUP_RESULT", ""), env.get("RUN_RESULT", "")
    )
    url = run_url(repo, run_id)
    failures: "list[str]" = []
    if outcome != "passed":
        try:
            failures = describe_failures(repo, run_id, api_request)
        except (urllib.error.URLError, OSError, ValueError) as exc:
            print(f"::warning::Could not read the jobs of this run: {exc}")
    payload = check_run_payload(
        sha=sha, outcome=outcome, details_url=url, approver=approver, failures=failures
    )
    # The summaries job runs only after a good setup; "skipped" is normal.
    warnings = [NO_REPORTS] if env.get("COMMENT_RESULT", "") in ("failure", "cancelled") else []
    check_done = True
    try:
        if check_id:
            # The check that `start` posted: finish it. The sha is already on it.
            payload.pop("head_sha")
            api_request("PATCH", f"https://api.github.com/repos/{repo}/check-runs/{check_id}", payload)
        else:
            api_request("POST", f"https://api.github.com/repos/{repo}/check-runs", payload)
        print(f"Posted the check {APPROVED_CHECK_NAME!r}: {OUTCOMES[outcome][1]}.")
    except (urllib.error.URLError, OSError, ValueError) as exc:
        print(
            f"::error::Could not finish the check {APPROVED_CHECK_NAME!r} ({exc}). "
            "Re-run the failed jobs of this run."
        )
        check_done = False
        warnings.append(STUCK_CHECK)
    body = status_body(sha, outcome, url, approver, failures, warnings)
    show_status(env, repo, sha, body, repost_status)
    if not check_done:
        raise SystemExit(1)


def run_rerun() -> None:
    env = os.environ
    try:
        repo = parse_repo(env.get("REPO", ""))
        sha = parse_head_sha(env.get("HEAD_SHA", ""))
        number = parse_pr_number(env.get("PR_NUMBER", ""))
    except ValueError as exc:
        print(f"::error::{exc}")
        raise SystemExit(1) from exc
    try:
        level, message, held = rerun_gate(repo, number, sha, api_request)
    except (urllib.error.URLError, OSError, ValueError) as exc:
        print(f"::warning::Could not re-run the fork gate ({exc}). Re-run its failed jobs by hand.")
        return
    print(f"::{level}::{message}")
    try:
        show_held(repo, number, sha, held, api_request)
    except (ReadError, urllib.error.URLError, OSError, ValueError) as exc:
        print(f"::warning::Could not update the comment about \"Approve workflows to run\": {exc}")


def say_to_summary(text: str) -> None:
    """Add a line to the job summary of the gate job."""
    path = os.environ.get("GITHUB_STEP_SUMMARY", "")
    if path:
        with open(path, "a", encoding="utf-8") as summary:
            summary.write(text + "\n")


NOT_APPROVED = (
    "coco did not run. This pull request comes from a fork, so a member of "
    f"{TEAM_MENTION} must start coco. The member reads the changes and posts the "
    "line from the comment of the bot. The author does not have to do anything. "
    f"Then this check starts again and waits for coco. Guide: {GUIDE_URL}"
)

# The error of the gate job for each outcome that is not a pass. Annotations
# show plain text, so the team name has no backticks here; it notifies nobody.
GATE_ERRORS = {
    "failed": (
        "The comment of the bot says which cluster failed. If the change caused "
        "the failure, the author pushes a fix. If a cluster caused it, a member "
        f"of {TEAM_MENTION} posts the line again."
    ),
    "cancelled": f"To try again, a member of {TEAM_MENTION} posts the line again.",
    "not_started": (
        "The comment of the bot says which job failed. The cluster jobs did not "
        f"run. To try again, a member of {TEAM_MENTION} posts the line again."
    ),
}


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
        print(f"::error::Could not read the check runs ({exc}). Someone with write access must re-run this job.")
        say_to_summary("Could not read the coco result. Someone with write access must re-run this job.")
        raise SystemExit(1) from exc
    link = (check or {}).get("details_url")
    if state == "approved":
        say_to_summary(f"coco passed on `{sha}`: {link}")
        print(f"{APPROVED_CHECK_NAME} passed on {sha}.")
        return
    if state == "running":
        message = (
            f"coco did not end in {int(wait // 60)} min: {link}. When the run ends, "
            "the workflow starts this check again. If the run ended and this check "
            "did not start again, someone with write access opens the run and "
            "clicks \"Re-run failed jobs\"."
        )
    elif state == "failed":
        outcome = check_outcome(check)
        message = f"{OUTCOMES[outcome][1]} on this commit: {link}. {GATE_ERRORS[outcome]}"
    else:
        message = NOT_APPROVED
    say_to_summary(message)
    print(f"::error::{message}")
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
