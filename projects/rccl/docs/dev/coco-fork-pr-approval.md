# Run coco on a pull request from a fork

This guide is for the members of the GitHub team `@ROCm/rccl-leads`.

A pull request from a fork gets no secret from GitHub, so the normal coco
gate cannot run for it. A bot posts a comment on the pull request. The
comment holds one line. A member of `@ROCm/rccl-leads` posts that line as a
comment, after reading the changes. That starts coco on the cluster. The runs
use the permanent coco install on Ruby and OCI. See
`coco-permanent-install.md` in this folder.

## What you see on a fork pull request

- A comment of `github-actions[bot]` tells the author that they have nothing
  to do. It names the head commit and shows this line in a code block:

  ```text
  /run-coco <the full sha of the head commit>
  ```

- The comment mentions `@ROCm/rccl-leads` so that the team gets a
  notification, but only when the pull request has an open review request
  for the team. Otherwise it writes the team name in code format and asks
  someone with write access to request a review from the team. GitHub
  notifies the team when the request is made. After the team reviews,
  GitHub closes the request, so a later push needs a new request.
- A fork pull request that changes no RCCL path gets no comment. Its "RCCL
  PR gate" passes without coco. The rule for RCCL paths is the change filter
  of the gate, `rccl_detect_coco_changes.py`. GitHub lists only 3000 changed
  files, so a pull request with 3000 or more changed files always gets the
  comment.

- The check "RCCL PR gate" is red until a member posts the line. Its message
  starts with "coco did not run".
- A fork pull request can need two different approvals:
  - "Expected" and "Waiting for status to be reported" on "RCCL PR gate"
    mean that GitHub holds the workflows of the pull request. Someone with
    write access must click "Approve workflows to run". The line does not
    do this.
  - A red "RCCL PR gate" means that nobody posted the line yet.

## Steps

1. Open the pull request.
2. Open the "Files changed" tab. Read all changes. Read `.github/` and any
   workflow or script with extra care. See "What an approved run can reach".
3. Copy the line from the code block of the bot comment. Use the copy button
   of the block.
4. Post it as a new comment on the pull request. The first line of the
   comment must be exactly that line.
5. The pull request now shows the run. The check "RCCL coco (approved)"
   is in progress and links to the run "coco fork run for PR #<number>". The
   comment of the bot says who approved and links to the same run. The
   summary of the "Authorize" job shows the commit that will run.
6. The check "RCCL PR gate" starts again and waits. It shows as running in
   the checks list, and its log links to the run. A cluster can queue the jobs
   for an hour or more before they start.
7. When the cluster jobs end, the bot posts the coco report of each cluster,
   as for any other pull request. Then the check "RCCL coco (approved)" gets
   the result. The bot deletes its comment and posts a new one with the
   result, so the people on the pull request get a notification.
8. The result is one of "coco passed", "coco failed", "coco was cancelled"
   or "coco did not start". For each cluster job that did not pass, the
   comment gives the cluster and coco job, the step, the errors and a link to
   the log. An error such as "The test pass (ruby64-rccl-pr-smoke) of coco
   failed" names the pass. If coco did not start, the comment names the
   "Setup" or "Show the run on the pull request" job that failed. If the bot
   could not post the reports, the comment says so.
9. The gate turns green if coco passed, red if it did not.

In the reports of a fork pull request, the bot puts a zero-width space after
each "@". Text from the fork's code, such as a test message, then cannot
notify a person or a team. The errors in the result comment are in code
format for the same reason.

If coco failed because of the change, the author pushes a fix. If a cluster
caused it, or coco did not start, the comment of the bot offers the line
again. Post it to run the same commit again. A push needs a new line.

If GitHub holds the fork's own workflows, the bot posts a second comment:
"Someone with write access must click "Approve workflows to run"". Click it.
Then the gate starts and reads the result. The bot deletes that comment when
GitHub no longer holds the workflows.

If the gate did not start again for another reason (the notice in the
"Restart the fork gate" job says why), open the fork's "RCCL coco PR" run and
click "Re-run failed jobs". The gate waits for up to 5 hours. A run that
takes more makes the gate fail. The workflow then starts the gate again when
the run ends.

A manual run of "RCCL coco PR" for a fork pull request cancels the waiting
gate run, because both use the same concurrency group. The workflow starts a
cancelled gate run again, as it does a failed one, but only when its commit
is still the head and no run of "RCCL coco PR" is live. A new start would
cancel that live run. In that case the "Restart the fork gate" job gives a
warning: when the live run ends, open the fork's "RCCL coco PR" run and
click "Re-run failed jobs".

A fork pull request whose last push came before this wait existed has an old
gate job. It does not wait. It turns green after the run ends, when the
workflow starts it again. A new push, or closing and reopening the pull
request, gives it the new gate job.

## What the workflow checks

The workflow runs when a comment starts with `/run-coco `. It checks:

- The pull request is open, comes from a fork, and targets a listed base
  branch. If not, the comment is skipped.
- `RCCL_PR_FREEZE` is not set.
- The person who commented is an active member of `@ROCm/rccl-leads`. This
  holds even for a person with write access or admin rights. If not, the bot
  comments the reason and the run fails.
- The first line is exactly `/run-coco` and the full 40-character sha. If
  not, the bot comments the reason and the run fails.
- The commit has not passed already. If the check "RCCL coco (approved)" is
  green for it, the bot comments the link and the run fails. A commit that
  failed or was cancelled may run again.
- No approved run of the commit is still queued or running. If one is, the
  bot comments the link of that run once, and the run fails. Wait for that
  run to end, or cancel it. A check that stays in progress after its run
  ended does not block the line.
- The sha in the line is the head commit now. If the fork pushed after you
  copied the line, the bot comments that the head moved and the run fails.
  Read the new changes and copy the line from the newest comment of the bot.

If the workflow cannot read GitHub, the bot comments that coco did not start,
and the run fails. Post the line again.

## Things to know

- Every push to a fork pull request that changes RCCL makes the bot delete
  its old comment and post a new one for the new head. A line for an older
  commit does nothing. When the team has an open review request, every push
  sends a notification to the team. The other comments of the bot write the
  team name in code format, so they do not notify the team.
- The bot reads the open review requests at the push. If someone requests
  a review from the team later, the comment does not change until the next
  push.
- A push also cancels the runs that were started for the older commit.
- The check "RCCL coco (approved)" belongs to one commit. A later commit has
  no such check.
- The gate job waits on a GitHub-hosted runner. It does not use a cluster
  runner.
- The comment ignores draft state. It also skips the change detection of the
  normal gate. The comment always runs the cluster jobs. This is intended.
- Editing a comment does not start a run. Post a new comment.
- "Re-run failed jobs" on the "RCCL coco PR (fork)" run reuses the old
  authorization. It does not check the person again.
- The workflow file `rccl-coco-pr-fork.yml` must exist on the default branch
  of the repository. Both events run from the default branch, and GitHub does
  not start the workflow from any other branch.

## Read before you paste the line

The line says that you read the changes at that commit. Check these before
you paste it:

- Changes under `.github/`, install scripts, `CMakeLists.txt`, and anything
  that runs at build time or test time.
- New files that download or run code from the network.
- Changes to the test configs and the coco job files.
- Reading the diff of the head commit, not only the first commit of the
  pull request.

## What an approved run can reach

The cluster builds and runs the fork's code as the runner user. That user
can read its own files, the permanent coco install, and the cluster `env`
file. That file holds a revocable coco API token and no database URL. With
the token, fork code can write false results to coco. Revoke the token on the
API Tokens page of coco if you suspect misuse. The run gets no GitHub secret.

The fork's code runs as the user that owns the install. It can write to the
install, to the home directory of that user and to the job workspace. The
runners keep these files between jobs. Later pull request, scheduled and
TheRock jobs on the same runner start with them.
A later pull request run that uses the install has the database URL
(`RCCL_COCO_DB_URL`) and the Hugging Face token (`HF_TOKEN`) in its
environment. The install checks (commit and `git status`) catch accidents and
naive tampering, not a determined attacker. A separate runner user for fork
runs is the structural fix. It is not part of this change.

The protection is your review before you paste the line. The workflow runs
from the default branch, so a fork cannot edit it. It never checks out the
fork's code on its own runner.

## GitHub's own approval setting is a separate control

The gate "RCCL PR gate" of a fork pull request comes from the fork's own
copy of `rccl-coco-pr.yml`, and a fork can edit that file. GitHub has a
repository setting, "Approval for running fork pull request workflows from
contributors". It decides if the workflows that a fork edits itself need a
click on "Approve workflows to run". That setting is the only control on
those files. The comment does not change it and does not click that button.
Keep it on "Require approval for all external contributors". The gate does
not check where the "RCCL coco (approved)" check came from beyond its
app, because the fork controls its own gate job anyway.

## When the gate is red with "coco did not run"

That is the normal state of a fork pull request that nobody approved.
Review the changes and post the line from the bot comment.

## When nothing happens after you post the line

1. Open the Actions tab and the workflow "RCCL coco PR (fork)". Find the run
   "coco fork run for PR #<number>" that started after your comment.
2. No run: the comment did not start with `/run-coco `, or the workflow file
   is not on the default branch.
3. A run with a green "Authorize" job and skipped later jobs: the pull
   request is closed, does not come from a fork, or targets a branch that is
   not listed.
4. A red "Authorize" job: read its error. The bot also posted the reason as a
   comment, once for each person or run. The reasons are: not a member of
   the team, the line is not exact, the head moved, the commit already
   passed, a run of the commit is still going, the repository is frozen, or
   GitHub could not be read. For the last one, post the line again.
5. A green run but a red "RCCL PR gate": the fork's own gate run did not read
   the new check. Open the fork's "RCCL coco PR" run and click "Re-run failed
   jobs".
6. A run whose jobs stay queued: the cluster has no free runner. The check
   "RCCL coco (approved)" stays in progress and the gate waits. Nothing is
   wrong. Open the run and look at which cluster job waits.

## When a cluster job says "no permanent coco install"

The cluster has no usable permanent coco install. A fork run cannot check
out coco without a GitHub secret, so it stops.

1. Tell the person who runs the cluster installs which cluster the message
   names.
2. That person installs coco on that cluster (the `coco-clusters` tool).
3. Re-run the failed jobs of the "RCCL coco PR (fork)" run.
