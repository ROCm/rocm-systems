# RDC tools: DME metric sync

These tools keep RDC's fields in step with the metrics that AMD Device Metrics
Exporter (DME) publishes. All of them run from
`.github/workflows/rdc-dme-sync-check.yml`.

| File | Purpose |
|---|---|
| `dme_rdc_metric_mapping.json` | One row per DME metric: the RDC field it maps to, or why it stays `missing` or `skipped`. |
| `dme_rdc_metric_sync_check.py` | Compares DME, the mapping and `rdc.h`. Reports new DME metrics, rows whose RDC field is gone, and rows whose DME metric is gone. |
| `dme_rdc_sync_agent.py` | The workflow's steps (`resolve`, `plan`, `pr-check`, `run`, `publish`, `assert-pr`, `tidy`) and a local `validate`. |
| `dme_rdc_sync_agent_prompt.md` | The agent's task. |
| `dme_rdc_llm_proxy.py` | The local proxy that holds the gateway key for the agent. |
| `dme_sync/` | Gates, sandbox, planning and publishing code. |
| `agent/` | The pinned Claude Code (`package.json` and `package-lock.json`) and the hash-pinned formatters (`requirements-format.txt`). |
| `tests/` | Tests of all of the above. The `pr-check` job runs them. |

## What the workflow does

- **On a pull request** that touches these tools, the workflow, a file the
  agent may edit (except `CHANGELOG.md`), or a file the gates and tests read or
  build (see `paths:` in the workflow), the `pr-check` job runs. It fails on
  drift that the PR introduces or on a mapping that no longer parses, and it
  runs `tests/` (15 to 30 minutes). A failure there can mean the PR changed
  code the tools rely on; the test's message names the file to update. It
  reads DME's default branch, so a change in DME's layout turns it red until
  the tools are updated.
- **Every Monday at 09:23 UTC, and on dispatch,** the `check` job compares DME
  with the mapping. Drift is a DME metric the mapping does not list, a row
  whose RDC field is gone, or a row for a metric DME dropped. An AI agent
  handles up to 8 drifted metrics in a sandbox. For each one it maps the metric
  to an existing field, implements a new field (with code and a unit test),
  records why the metric stays missing, or removes the row of a dropped metric.
- Trusted gates check the agent's change (see the next section). If the change
  passes, the workflow opens a **draft PR** from `systems-assistant[bot]` for
  people to review. With `RDC_DME_SYNC_AUTO_PUBLISH=false` it holds the patch
  instead: a person reads it and publishes it with `publish_run_id`. When the
  agent ran and no PR opened, the workflow opens or updates **one tracking
  issue** per base branch (label `rdc-dme-sync`): it gives the command that
  publishes a held patch, or says why there is nothing to publish. A dry run,
  a run a bot PR overtook, and another branch's tools run against develop
  leave the issue alone.
- When no drift is left, the tracking issue is closed.
- A run is red when it ends without a PR, a held patch or a skip; the tracking
  issue says why. A dry run publishes nothing and files no issue, and it
  stays green whatever the outcome (also `gateway_error` or `agent_failed`):
  read its job summary. A run that ends in
  `gateway_error`, `sandbox_error` or `agent_failed` sets no skip rule, so the
  next run tries again.
- A run handles at most 8 drifted metrics, in name order. The skip rules below
  apply to such a set: when the first 8 failed or their PR was closed, the run
  takes the next 8, so a set that keeps failing does not starve the metrics
  after it. A held set keeps its turn: the sets after it wait while it is
  held, and after 14 days a run makes a fresh patch for it. The tracking
  issue keeps a marker per set for 28 days (14 for a held one), and at most
  50 markers of other sets: past that the oldest go, and their sets may run
  again sooner. A set is a
  position in the sorted list, so a newly drifted metric shifts the sets
  after it, and the skip rules treat a shifted set as new.
- The agent does not run while one of these is true:
  - any bot PR for that base branch is open (`force` does not change this);
  - a bot PR for the same drift set closed without merging (this rule does
    not expire);
  - the tracking issue shows that the same drift set failed the gates or
    found nothing, less than 28 days ago;
  - the tracking issue shows a held patch for the same drift set, less than
    14 days ago.

  Use `force` to run anyway in the last three cases. It takes the first 8; for
  a later set, also pass its names in `metrics` (the tracking issue lists the
  sets). Close or merge an open bot PR to let scheduled runs work again.
- Runs for one target wait for each other: while a run is queued or running,
  a later one (a `publish_run_id` dispatch too) waits, and a newer one replaces
  a waiting one.
- A run of another branch's tools against develop is always held and does
  not touch develop's tracking issue; its run summary has the result and the
  publish command.

## What the agent may change

The agent can edit only these 11 existing files under `projects/rdc/`:

- `include/rdc/rdc.h`
- `common/rdc_field.data`
- `rdc_libs/rdc/src/RdcMetricFetcherImpl.cc`
- `rdc_libs/rdc/src/RdcSmiLib.cc`
- `rdc_libs/rdc_modules/rdc_rocp/RdcRocpFields.cc`
- `python_binding/rdc_bootstrap.py`
- `tools/dme_rdc_metric_mapping.json`
- `CHANGELOG.md`
- `tests/fake_amdsmi/fake_amdsmi.cc`
- `tests/fake_amdsmi/fake_values.inc`
- `tests/unit/test_field_values.cc`

The agent cannot do the following. A metric that needs one of them stays
`missing`, with a reason, for a person to handle:

- add new files;
- add new `#include`s;
- change a struct outside these files;
- change the build.

The gates run before anything is published:

| Gate | Checks |
|---|---|
| G1 | Only those files changed, the change stays within the size limits, and it adds no line breaks other than `\n` (CR, form feed, U+2028 and the like), which the patch could not carry. |
| G1b | Per-file content rules. For example, only enumerator rows inside `rdc_field_t`, and fake changes only inside `amdsmi_*` functions. No preprocessor lines, C-style casts to anything but `void` or an arithmetic type, `static_cast` or `dynamic_cast` to a pointer other than `void*`, casts to the `void*` handle and function pointer types, type aliases (`typedef`, `using X =`), `decltype`, `typeof` and other `__` names, `union`, templates, `new` and `delete`, `bit_cast`, member types that can name a pointer (`::type`, `::pointer`, `::iterator`), casts through template arguments that spell a pointer, reference, array or function type, file or process calls, state kept between calls (static locals other than `static constexpr`, `thread_local`, atomics, the fetcher's data members), code under `#ifdef ENABLE_ESMI_LIB` (the gates do not build it), or other risky tokens. Fake knobs that name files are refused. |
| G2 | The mapping keeps its style, and each reason is specific. |
| G3 | The sync check no longer reports the handled metrics. |
| G4 | No existing enumerator moves. New enumerators are appended and match `rdc_bootstrap.py`. |
| G5 | Each new field is described, served and wired like its reference field. Only new fields gain rows, profiler entries or list entries, and the fetcher names each new field in code. |
| G6 | The fake supports each newly called `amdsmi_get_*`, each new reading is named in a new test (`Gpu0::NAME` in its code), and each new test reads its field. |
| G7 | Each changed source file compiles (a change to `fake_values.inc` or `rdc_field.data` compiles the files that include it). New code calls nothing new beyond `amdsmi_get_*` and a short allowlist, and no function gains a reference to file, process or network calls. |
| G8 | The CHANGELOG has one entry for the new fields. |
| G9 | The agent's summary matches the change. |
| G10 | The unit tests pass, each new test runs (it may not skip or disable itself) and passes on its own, and each new test fails against the unchanged fetcher and when the fake readings it names change (`DMESYNC_FAKE_SHIFT`). A new test must name the reading (`Gpu0::NAME`) when the fake sets, through `V()`, a struct member that the field's own fetcher code reads (its table row, or a `case` branch that serves no other field); otherwise (a reading that grows with time, or a block shared with other fields) a field whose tests name no reading is listed under Needs validation. A test counts for a field when its code (not a string or comment) names the field and one of the field's readings: the readings the fake sets for the struct members or calls the field's own fetcher code reads. Any other field no test counts for, such as one whose readings G10 cannot find, is listed under Needs validation. The changed-readings run changes, per test, the readings of one field it counts for (another run for each further field), or all the readings it names when it counts for none. G10 cannot prove that the comparison that fails reads the field's value: read the new tests. |
| G11 | Every existing field reads the same with the base fetcher and fake as with the changed ones: on 4 and 8 GPUs, 2 GPUs of 4 partitions and 1 GPU of 8; with the fetcher's getters returning "not available" values, writing nothing, or failing; and with failing GPU metrics. One entity past the last is read too, one at a time and in a bulk fetch, and the new fields are read first, so state they leave behind shows. A value that changes between two base runs (a counter) must keep the statuses and type of one of them; when the two runs agree on those and the value is a number, it must also stay within their range, give or take 2 plus a tenth of the range. A first read that is the same in both base runs but differs from the first base run's second read (a read that warms up) may also show the change's own second read, as when a new field starts that read earlier. The first read of a field the fetcher reads asynchronously (PCIe throughput) may show the read still running or its result; the second read is compared. |

The compile and test gates (G4, G7, G10, G11) run only after the file checks
pass, and G10 and G11 only after G4 and G7 pass. G3 runs unless G1 fails, which stops every later gate. The publish job runs the file checks (G1, G1b, G2, G5, G6, G8, G9) again
on the patch before it commits it. On the commit the agent job gated, it also
refuses the patch unless each applied file has the SHA-256 that job recorded
for the file the gates passed (a summary that has a patch must name both). A
held patch published with `publish_run_id` after develop moved lands on newer
files: only the file checks apply then, and
the compile and test gates ran on the older base.

These checks are heuristics, not a sandbox. Review a bot PR as untrusted code.

The agent job runs in a container capped at 32 GB of memory and 8192
processes. The runner's network is not restricted: code the gates compile and
run could reach what the runner reaches if it got past G1b and G7.

## Running it

```sh
# Dry run: the agent and the gates run, nothing is written to the repository.
gh workflow run rdc-dme-sync-check.yml --ref develop -f dry_run=true

# Handle exactly these DME metrics (at most 8).
gh workflow run rdc-dme-sync-check.yml --ref develop -f metrics=GPU_A,GPU_B

# Publish the patch of an earlier dry or held run, after reading it in that
# run's artifact. Use the 16 hex characters the run printed. The run must be
# on the same branch and use the same workflow and tools files.
gh workflow run rdc-dme-sync-check.yml --ref develop \
  -f publish_run_id=<run id> -f publish_patch_sha=<16 hex>
```

Inputs:

| Input | Meaning |
|---|---|
| `metrics` | Comma-separated DME metric names to handle. |
| `dry_run` | Write nothing to the repository. |
| `model` | `Claude-Opus-5-5` (default), `Claude-Opus-5` or `Claude-Sonnet-5-5`. |
| `force` | Run even when a skip rule applies. |
| `base` | `run-ref` targets the branch you dispatch from. It is accepted only from `users/<name>/rdc-dme-sync-sandbox-<slug>` branches, for testing. |
| `publish_run_id`, `publish_patch_sha` | Publish an earlier run's patch, as shown above. |

To stop the workflow, disable it: `gh workflow disable rdc-dme-sync-check.yml`
(or Actions > RDC-DME Metric Sync Check > Disable workflow). That stops
`pr-check` too. Held mode stops PRs, not the agent.

### Outcomes

| Outcome | Meaning | What to do |
|---|---|---|
| `pr` | A draft PR opened (a dry run stops before it: its summary shows what it would publish). | Review it (see below). |
| `held` | The patch passed and waits for a person. | Read the patch in the run's artifact, then publish it as shown above. For a fresh patch on today's develop instead, rerun with `force` (and the set's names in `metrics` when it is not the first 8: the tracking issue lists them). |
| `all_missing` | Every metric stays `missing`: the agent found no way to serve any of them. Nothing to publish. | Read the reasons in the tracking issue; the run tries again after 28 days. |
| `gates_failed` | The change failed the gates in every round the run had time and budget for, and the gateway answered at least one round. | The tracking issue lists the last errors. |
| `gateway_error` | The gateway refused or did not answer (in the preflight, or in every round). | Check the key and `RDC_DME_SYNC_GATEWAY_URL`. |
| `sandbox_error` | The job could not set up or keep its sandbox: the self-test found something the agent users could change or read, the base's tests do not build, or a confined user's process or file outlived its step. | The run's notes name it; fix the runner or the tools. |
| `agent_failed` | The agent job failed before it produced a result: the toolchain install (an unreachable package mirror, for example), the CLI or the driver (no round got an answer, and in at least one no request reached the gateway), or too little time or budget was left to start round 1. | Read the agent job's log. |
| `skipped` | A skip rule applied, or a bot PR opened meanwhile. | Nothing; for a closed-PR, failed or held rule, rerun with `force` (and the set's names in `metrics` when it is not the first 8: the tracking issue lists them). |

A red `check` job with "map them by hand" means DME has metric names that are
not `GPU_*` or `PCIE_*`: add their rows to the mapping yourself.

Each run keeps the sync report for 7 days, and the plan and the agent result
(summary, patch) for 14 days, as artifacts.

To run the tests (Python 3.10 or later, g++, binutils, gtest and libcap
headers, and the pinned formatters in a venv):

```sh
python3 -m venv /tmp/fmt && /tmp/fmt/bin/pip install --require-hashes --no-deps \
  -r projects/rdc/tools/agent/requirements-format.txt
cd projects/rdc/tools && FMT_BIN=/tmp/fmt/bin python3 -m pytest -q tests
```

To check the gates on two trees locally (as the current user, without the
sandbox), for example to reproduce a `gates_failed` run from its artifact:

```sh
python3 projects/rdc/tools/dme_rdc_sync_agent.py validate --base <base tree> \
  --head <edited tree> --metrics GPU_A --summary agent.json --scratch /tmp/gates
```

## Configuration

| Name | Kind | Use |
|---|---|---|
| `LSTT_GITHUB_AGENTS` | secret | The LLM gateway key. Only the proxy-start step reads it. The agent never sees it. |
| `APP_ID`, `APP_PRIVATE_KEY` | secrets | The app that opens the PR. Its token is minted with pull-requests write only. |
| `RDC_DME_SYNC_AUTO_PUBLISH` | variable | Unset or `true`: the workflow opens draft PRs itself. `false`, or any other value, = held mode: it opens no PR, and the tracking issue gives the `publish_run_id` command for a person to run after reading the patch. A run of another branch against develop is always held. |
| `RDC_DME_SYNC_MODEL` | variable | Model for scheduled runs. |
| `RDC_DME_SYNC_RUNNER` | variable | Runner label for the agent job (default `lstt-ci-runner`, which can reach the gateway). |
| `RDC_DME_SYNC_GATEWAY_URL` | variable | Gateway URL (https, `*.amd.com`, port 443). |
| `RDC_DME_SYNC_REVIEWERS` | variable | Up to 5 users to request a review from on each PR. Unset or blank: `adam360x` and `dmitrii-galantsev`. |
| `RDC_DOCKER_IMAGE` | variable | Job container (default: the RDC CI image, pinned by digest). |

Before the first run: set the three secrets; install the app on the repository
with pull-requests write; check that `RDC_DME_SYNC_RUNNER` runners can reach
the gateway; check that the `rdc-dme-sync` label exists (the PRs and the
tracking issue carry it).

Cost per run is bounded by 3 rounds, 600 gateway requests (250 per round) and
150 minutes; the 60 USD cap applies only when the CLI can price the model.
In testing, runs that reached the agent cost 1.70 to 9.11 USD. Over time the
bound is the weekly schedule plus dispatches, so set a spend limit on the
gateway key.

## How the agent job is confined

- The job runs in the RDC CI container.
- The gateway key goes only to a local proxy. The proxy runs as root with an
  empty environment and adds the key to each request. It forwards only the two
  message endpoints, only for the chosen model and Haiku (Claude Code sends
  the requests of its Haiku setting there; the preflight checks that both
  answer, so a Haiku outage ends the run as `gateway_error`), and only while the
  current round's token matches. It caps the number of requests, the bytes, the
  number of concurrent calls and its own lifetime.
- The agent (Claude Code with Read, Glob, Grep, and Edit on the 11 files) runs
  as `rdcagent` (uid 61420). Compiles and tests run as `rdcgate` (uid 61421).
  Both have no capabilities and no supplementary groups.
- A self-test checks that neither user can do any of these: read the proxy's
  environment, read the token or the proxy's state, reach the Docker socket,
  or write or own the runner's command files, the job's work directories, or
  their parents (a sticky parent such as `/tmp` only if they own it or the
  child). It also checks that they own nothing, and that nothing is writable
  by everyone, in what later root steps run or read: the actions this job
  uses, the runner's externals, `/github/workflow`, the Node.js install, and
  git's config in the job's home.
- Every process of those users has limits: 512 processes, 256 MB per file,
  CPU time, and 8 GB of memory for gate steps. The process limit counts per
  uid on the host, so other containers on the runner that use those uids share
  it.
- Files come back from the agent only through checks that do not follow links,
  and only the 11 files.
- A run has at most 3 rounds. The agent job stops itself after 150 minutes; the
  job's own limit is 170 minutes. The cost cap is 60 USD per run. That cap is
  nominal if the CLI cannot price the gateway's models; the job summary says so.
- If the agent job is cancelled or hits the hard timeout, nothing is published.

## Reviewing a bot PR

1. Read the added code as untrusted. In particular, check the new tests and
   the fake changes.
2. Check each mapping decision against DME's source: meaning, unit, and XCC or
   device scope.
3. Wait for RDC CI to pass, then mark the PR ready. The workflow never marks
   PRs ready, approves or merges them.

The RDC code owners (`/projects/rdc/` in `.github/CODEOWNERS`) review bot PRs
like any other RDC change.

## Maintenance

- **Raising the Claude Code pin:**
  1. Update the version in `agent/package.json`.
  2. Run `npm install --package-lock-only --ignore-scripts` in `agent/`.
  3. Check that the CLI still has every flag the driver uses (`--bare`,
     `--tools`, `--allowedTools`, `--permission-mode dontAsk`,
     `--setting-sources`, `--add-dir`, `--resume`).
  4. Run a dry run.
- **Raising a formatter:** change `.pre-commit-config.yaml` and
  `agent/requirements-format.txt` together, with the new wheel's sha256. A
  test checks that the two agree.
- **Rotating the key:** update the `LSTT_GITHUB_AGENTS` secret. Nothing else
  stores it.
- **Changing the app:** update `BOT` in `dme_sync/plan.py`, or the skip rules
  no longer see the bot's PRs.
- **Changing the unit-test build:** the gates build `rdc_field_values_tests`
  from the sources and link options `tests/unit/CMakeLists.txt` gives it. If
  they use a form `dme_sync/runner.py` does not read (`unit_test_sources`
  reads `${SRC_DIR}/` and `${PROJECT_SOURCE_DIR}/` `.cc` words,
  `unit_test_link_options` reads `LINKER:--wrap=` options), update it, or
  every run stops with `sandbox_error` ("the field-value tests do not build
  on the base"). In `tests/unit/test_field_values.cc`, a test that arms the
  fake's rules through a file (`RDC_FAKE_ARM`) uses `with_armed_fake`, and a
  test that reads the fake's call log (`RDC_FAKE_LOG`) passes the log to
  `with_logged_fake` or `with_armed_fake`: `with_fake` must keep refusing the
  file knobs (`RDC_FAKE_ARM`, `RDC_FAKE_LOG`, `RDC_FAKE_EVENT_HOLD`), because
  the agent's tests may call it.
- **An RDC change that fails `pr-check`'s tests:** some of the tooling's
  tests read RDC's sources, so a change to the fetcher, the fake or
  `tests/unit/test_field_values.cc` can fail them. Their messages say what to
  update: `kKnobs` in `test_field_values.cc`, `DANGEROUS_BASE_FUNCTIONS` in
  `dme_sync/gates.py` (the base functions that already reference file,
  process or network calls), or an anchor in the tooling's `tests/`. An
  anchor whose text changed only in its spaces still matches.
- **Runner offline:** the agent job waits in the queue, and later runs for
  the same target wait behind it (up to a day, then GitHub cancels it). A
  newer run can replace a pending one; the next scheduled run picks the drift
  up again.
- **After a change to the workflow or tools merges:** run
  `gh workflow run rdc-dme-sync-check.yml --ref develop -f dry_run=true`.

## Residual risks

- **Anyone with write access to the repository** can read its secrets from a
  branch workflow. That includes `LSTT_GITHUB_AGENTS` and `APP_PRIVATE_KEY`.
  The app's key can mint a token that bypasses develop's rules. An environment
  limited to develop would close this.
- **A bot PR runs agent-written code in RDC CI** before a person reads
  it. Those jobs run as root on `lstt-ci-runner`, with the Docker socket, and
  TheRock CI also compiles the PR. The gates above are the boundary. They do
  not stop address arithmetic or memory bugs in new code, and the cast rules
  are lexical: a pointer can still be formed from an integer without a cast
  the gates see (for example through `memcpy` or another byte copy, or a
  pointer type a library header names that the gates do not know). Code that
  gets past them gets the runner: the gateway key while an agent job runs
  there, and every other secret that runner holds.

  Held mode (`RDC_DME_SYNC_AUTO_PUBLISH=false`; off by default) closes this:
  every PR then goes through a person who reads the patch first. Other
  mitigations: a gateway-side spend limit, and rotating the key.
- **The agent users can reach the network** inside AMD. The proxy's caps bound
  how much they can use the gateway.
- **G11 samples; it does not prove.** A change that only costs time (an extra
  amd-smi call), or that shows only at a GPU or partition index of 9 or more,
  after more than two reads of a field, more than 1.5 s into a run, or at
  values the fakes never produce, passes it. The PR's diff shows it to the
  reviewer.
- **The self-test does not walk what other jobs left on the runner**: the
  workspace, the runner's temp directory and the caches in the job's home. No
  later step of this job reads them. Code the gates run is model-written and
  runs as a confined user, so it could change entries there that everyone may
  write, and a later job that trusts such an entry (a shared compiler cache,
  for example) could be affected. Runner owners should keep those caches
  writable only by their owners.
- **Agent code run by the gates can fill the runner's disk** while it runs
  (up to 240 s per step and 15 minutes of gates per round, 256 MB per file);
  what it leaves is deleted after each step.
