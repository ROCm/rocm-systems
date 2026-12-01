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

- **On a pull request** that touches `rdc.h`, `rdc_field.data`, these tools or
  the workflow, the `pr-check` job runs. It fails only on drift that the PR
  introduces, or on a mapping that no longer parses. It also runs `tests/`.
- **Every Monday at 09:23 UTC, and on dispatch,** the `check` job compares DME
  with the mapping. If DME has metrics that RDC does not track, an AI agent
  handles up to 8 of them in a sandbox. For each metric it maps the metric to
  an existing field, implements a new field (with code and a unit test), or
  records why the metric stays missing.
- Trusted gates check the agent's change (see the next section). If the change
  passes, the workflow opens a **draft PR** from `systems-assistant[bot]`. If
  there is nothing to publish, it opens or updates **one tracking issue** per
  base branch (label `rdc-dme-sync`) that says why.
- When no drift is left, the tracking issue is closed.
- The workflow does not rerun the agent on the same drift while one of these
  is true:
  - a bot PR for that drift is open;
  - a bot PR for that drift was closed without merging;
  - the last run failed or found nothing, less than 28 days ago;
  - a patch is held, less than 14 days ago.

  Use `force` to rerun anyway.

## What the agent may change

The agent can edit only these 11 existing files under `projects/rdc/`:

- `include/rdc/rdc.h`
- `common/rdc_field.data`
- `rdc_libs/rdc/src/RdcMetricFetcherImpl.cc`
- `rdc_libs/rdc/src/RdcSmiLib.cc`
- `rdc_libs/rdc_modules/rdc_rocp/RdcRocpBase.cc`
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
| G1 | Only those files changed, and the change stays within the size limits. |
| G1b | Per-file content rules. For example, only enumerator rows inside `rdc_field_t`, and fake changes only inside `amdsmi_*` functions. No preprocessor lines, casts to pointers, file or process calls, or other risky tokens. Fake knobs that name files are refused. |
| G2 | The mapping keeps its style, and each reason is specific. |
| G3 | The sync check no longer reports the handled metrics. |
| G4 | No existing enumerator moves. New enumerators are appended and match `rdc_bootstrap.py`. |
| G5 | Each new field is described, served and wired like its reference field. |
| G6 | The fake supports each newly called `amdsmi_get_*`, and each new reading is asserted. |
| G7 | The six affected source files compile. New code calls nothing new beyond `amdsmi_get_*` and a short allowlist, and no function gains a reference to file, process or network calls. |
| G8 | The CHANGELOG has one entry for the new fields. |
| G9 | The agent's summary matches the change. |
| G10 | The unit tests pass. Each new test fails against the unchanged fetcher. |

These checks are heuristics, not a sandbox. Review a bot PR as untrusted code.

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

To check the gates on two trees locally (as the current user, without the
sandbox):

```sh
python3 projects/rdc/tools/dme_rdc_sync_agent.py validate --base <base tree> \
  --head <edited tree> --metrics GPU_A --summary agent.json --scratch /tmp/gates
```

## Configuration

| Name | Kind | Use |
|---|---|---|
| `LSTT_GITHUB_AGENTS` | secret | The LLM gateway key. Only the proxy-start step reads it. The agent never sees it. |
| `APP_ID`, `APP_PRIVATE_KEY` | secrets | The app that opens the PR. Its token is minted with pull-requests write only. |
| `RDC_DME_SYNC_AUTO_PUBLISH` | variable | `false` = held mode: the workflow opens no PR. The tracking issue gives the `publish_run_id` command for a person to run after reading the patch. |
| `RDC_DME_SYNC_MODEL` | variable | Model for scheduled runs. |
| `RDC_DME_SYNC_RUNNER` | variable | Runner label for the agent job (default `lstt-ci-runner`, which can reach the gateway). |
| `RDC_DME_SYNC_GATEWAY_URL` | variable | Gateway URL (https, `*.amd.com`, port 443). |
| `RDC_DME_SYNC_REVIEWERS` | variable | Users to request a review from on each PR. |
| `RDC_DOCKER_IMAGE` | variable | Job container (default: the RDC CI image, pinned by digest). |

## How the agent job is confined

- The job runs in the RDC CI container.
- The gateway key goes only to a local proxy. The proxy runs as root with an
  empty environment and adds the key to each request. It forwards only the two
  message endpoints, only for the chosen model and Haiku, and only while the
  current round's token matches. It caps the number of requests, the bytes, the
  number of concurrent calls and its own lifetime.
- The agent (Claude Code with Read, Glob, Grep, and Edit on the 11 files) runs
  as `rdcagent` (uid 61420). Compiles and tests run as `rdcgate` (uid 61421).
  Both have no capabilities and no supplementary groups.
- A self-test proves that neither user can do any of these: read the proxy's
  environment, read the token or the proxy's state, or reach the Docker socket.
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
- **Runner offline:** the agent job waits in the queue. A newer run can
  replace a pending one; the next scheduled run picks the drift up again.
- **After a change to the workflow or tools merges:** run
  `gh workflow run rdc-dme-sync-check.yml --ref develop -f dry_run=true`.

## Residual risks

- **Anyone with write access to the repository** can read its secrets from a
  branch workflow. That includes `LSTT_GITHUB_AGENTS` and `APP_PRIVATE_KEY`.
  The app's key can mint a token that bypasses develop's rules. An environment
  limited to develop would close this.
- **A scheduled PR runs agent-written code in RDC CI** before a person reads
  it. Those jobs run as root on `lstt-ci-runner`, with the Docker socket. The
  gates above are the boundary. They do not stop address arithmetic or memory
  bugs in new code.

  Held mode (`RDC_DME_SYNC_AUTO_PUBLISH=false`) closes this: every PR then
  goes through a person who reads the patch first. Other mitigations: a
  gateway-side spend limit, and rotating the key.
- **The agent users can reach the network** inside AMD. The proxy's caps bound
  how much they can use the gateway.
