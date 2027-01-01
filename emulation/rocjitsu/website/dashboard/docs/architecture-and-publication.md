# Website, data, and publication

## Source map

Paths below are relative to `emulation/rocjitsu/website/dashboard/`.

```text
src/main.jsx → src/App.jsx             # start React; coordinate loading and pages
src/components/                       # pages, charts, tables, pickers
src/hooks/useDashboardState.js         # filters, selections, URL/history state
src/data/dashboardData.js             # fetch publication JSON
src/data/dashboardDataAdapter.js      # adapt corpus runs and derive memory-only sets
src/data/runSchema.js                 # corpus version and configuration identity
src/data/selectors.js                  # derive chart/comparison data
src/config/metadata.json              # bundled repository/Beta/canonical-branch settings
scripts/process-dashboard-data.mjs     # local-only consumer inspection
vite.config.js                        # build assets and select the data source
```

This is a static React website. The browser fetches JSON and computes the displayed comparisons; there is no dashboard application server in production.

## Website deployment versus data publication

These are separate workflows and Git branches:

| What | Repository-root workflow | Destination |
| --- | --- | --- |
| Website HTML/JS/CSS | `.github/workflows/rocjitsu-publish-website.yml` | `gh-pages:rocjitsu-dashboard/` |
| Benchmark JSON | `.github/workflows/rocjitsu-benchmarks.yml` | `gh-pages-rocjitsu:rocjitsu-dashboard/data/` |

Website publication checks current `develop` against the last published source revision, verifies/builds changed sites, then publishes dashboard `dist/`. Manual publication also requires `develop`. Production assets do not contain benchmark fixtures or measurements. Keep fixture JSON out of both publication destinations. Updating bundled settings requires a website rebuild; publishing new measurements does not.

```text
Website URL:
https://rocm.github.io/rocm-systems/rocjitsu-dashboard/

Production JSON base URL:
https://raw.githubusercontent.com/ROCm/rocm-systems/refs/heads/gh-pages-rocjitsu/rocjitsu-dashboard/data/
```

The base URL comes from `scripts/dashboard-data-source.mjs`; `src/data/publishedDataUrls.js` constructs the index URL. Fixture/local-data modes use `./data/`: fixtures come from `tests/fixtures/data/`, or `DASHBOARD_DATA_DIR` supplies a local directory.

## Data and browser loading

Bundled `src/config/metadata.json` contains repository URL, Beta flag and canonical
branch, not a producer schema version. The data root contains only an index and
corpus run documents. Each run embeds flat measurements and definitions; there
are no external catalog resources.

```text
Fetch index.json → fetch indexed runs → strict JSON parsing
  → adapt corpus schema 1 and derive first-occurrence configuration membership
  → existing selectors → UI
```

Unindexed files are not scanned. The mutable index bypasses cache; immutable runs
can use cache. Reload All cache-busts requests without changing source values.
Failures of required identity/path/core inputs are visible data errors. Optional
metadata does not gate the dataset. The [corpus raw-run schema](https://github.com/ROCm/rocjitsu-test-corpus/blob/develop/benchmarks/raw-run-schema.md)
owns the input format. Nullish provenance values display as an em dash (`—`) in metadata tables;
source nulls stay unchanged. Missing or unusable commit dates disable dependent
chronology without replacing them with execution time. Download JSON preserves
the full parsed `{index,runs}`, including ordered samples, exit codes and
diagnostics, independently of filters.

Until the user chooses a scope, filters select every target, thread policy and
suite except suites whose workloads all record a `plugin_profile`, such as
`Race Detector`. Overview totals and their 1W eligibility therefore follow the
plain emulator; selecting the suite adds its workloads to them.
Branch runs starts its suite filter from the same default suites, so its
configuration matrix also compares the plain emulator until the suite is
selected.

To view race timings in Overview, select `Race Detector`. If the range includes
runs from before `performance-v3`, also choose `performance-v3` under
**Benchmark set**, because **Shared benchmarks** keeps only workloads that every
benchmark set in the range contains. When `Race Detector` is the only selected
suite, rows without race workloads, such as `gfx1100` and `single`, show no
data and do not affect which runs 1W plots.

## Preparing and publishing measurements

See [Benchmark recipes](benchmark-recipes.md) for the v1/v2/v3 workload tables and
per-target default/single enablement.

The benchmark workflow runs on relevant develop pushes, opt-in pull requests, or manual dispatch, not a scheduled trigger. It invokes the corpus `performance-v3.toml` manifest once with all four target configs and no target, case, or thread-policy selector, using the manifest's sampling defaults. The selected corpus revision is defined by `CORPUS_SHA` in the [benchmark workflow](../../../../../.github/workflows/rocjitsu-benchmarks.yml). This configuration does not establish native or hosted execution acceptance. The runner selects supported combinations and checkpoints one consolidated `run.json`, alongside per-target/policy diagnostics.

For manual runs, **Use workflow from** selects the branch and workflow/tooling revision. The optional `source_commit` accepts a full SHA or an unambiguous 7–40 hexadecimal prefix from that branch's history; blank snapshots the selected branch tip once before preparation. Short prefixes resolve to a full SHA before ancestry validation or checkout; unknown, ambiguous and out-of-branch commits fail. Benchmark checkout, build checks and runner attribution use that immutable source SHA, which may be older than the workflow SHA. Automatic develop pushes measure the event SHA even if develop moves afterward. The optional `pull_request_number` is metadata only: for a side branch it must identify an open same-repository PR from that branch, with the selected commit in its head history. Stacked PRs targeting another same-repository branch are supported. The early metadata job records the selected source commit's merge-base with a frozen develop tip, regardless of the PR's target branch. Develop runs reject PR metadata, record the measured commit's first parent as `publication.source.base` on `develop`, and omit PR metadata.

Selected measurement commits must contain `b38e78f1b7cb0f45904fcac3680cdf072ceecd7c` (PR #12245, `--cpu-thread-budget`) in their Git ancestry; the boundary commit itself is allowed. Source resolution rejects commits outside this supported history before benchmark preparation. This is a theoretical required-feature floor, not a guarantee that every later commit can run every benchmark. Commit dates do not determine eligibility. The source resolver validates compatibility immediately after resolving the exact measurement SHA, before looking up base or PR metadata.

### Representative target configurations

The suite covers gfx targets using one representative configuration per target; it is not intended to cover every product model or preserve a fixed product profile across source revisions. The configuration selects a concrete device profile for running the suite, rather than defining the gfx target itself. This keeps the selection simple without adding product-specific benchmark variants. Sharing a gfx target does not make different device profiles equivalent: profile changes can affect library kernel selection and measured results.

Workflow environment constants select the filenames: gfx950 uses `gfx950_mi350x_kmd.json` (the runner also accepts the former filename in historical checkouts), gfx1250 uses `gfx1250_mi455x.json`, gfx1100 uses `gfx1100_w7900.json`, and gfx1201 uses `gfx1201_r9700.json`. The runner reads these files from the selected measurement checkout, not the workflow-tooling checkout.

`run.json` does not directly record the selected input configuration filename. To trace the selection, use `publication.workflow_commit_sha` to inspect the workflow's target-to-filename mapping, then `provenance.rocjitsu.rocjitsu_commit_sha` to inspect that file under `emulation/rocjitsu/configs/` in the measured source tree. These revisions identify the selected base configuration; the corpus runner additionally applies the suite's execution policies when preparing each run.

### Pull-request benchmarking

For PR runs, add **`rocjitsu-presubmit-benchmarks`** to an open same-repository PR, including a stacked PR targeting another branch. Like the fuzz opt-in, only adding this label or pushing new commits while it remains triggers benchmarking; adding an unrelated label does not. The PR must touch `emulation/rocjitsu/**`, the benchmark workflow, or its reporting helper/tests under `.github/scripts/`. Fork PRs and workflows outside `ROCm/rocm-systems` are excluded. Removing the label prevents subsequent commit-triggered runs but does not cancel an already queued or running attempt.

PR changes to the corpus pin or runner output must remain compatible with the deployed dashboard before publishing to the shared dataset. The pin prevents upstream drift, but the metadata checks do not enforce consumer compatibility; incompatible published runs remain indexed and can make the dashboard reject the dataset.

PR runs measure the event's exact head SHA and branch, not GitHub's synthetic merge commit or a later branch tip. The resolver checks the PR association and records the measured commit's merge-base with a frozen develop tip. Results publish automatically into the dashboard's side-branch dataset with PR metadata and `publication.trigger = auto`. Workflow tooling still comes from the triggering workflow revision (the PR merge revision), recorded separately from the measured head SHA; this opt-in permits same-repository PR code on the benchmark runner. Only the publication job receives repository contents write access. Existing publication serialization and immutable-run checks are unchanged.

Newly scheduled PR benchmark jobs replace pending work and cancel an in-progress benchmark for the same PR. Different PRs, develop pushes and manual runs remain independent. This concurrency applies only to the benchmark job: already published results remain immutable, and publication for a completed benchmark continues even when another PR commit arrives. The publisher retains its existing serialized queue.

An explicit rerun of an older PR workflow uses that run's original commit/event context. It is not automatically upgraded to the current PR head. Concurrency does not compare workflow run numbers or commit recency: an older event's benchmark can enter the group after the current head's benchmark and cancel it. This can happen between two ordinary pushes, even on the first attempt for both, as well as when rerunning an old workflow. Earlier event SHAs and obsolete reruns are not blocked; cancellation is reported instead. Before retrying, check whether a benchmark for the current PR head is already active; if so, let it finish. Otherwise, open the workflow run whose selected SHA matches the current PR head and rerun its benchmark (and dependent publication/reporting jobs), not the old workflow. If there is no run for the current head, remove and re-add `rocjitsu-presubmit-benchmarks` to request a new run. Check the selected SHA before retrying; re-adding the label does not update an old run.

After a PR benchmark job finishes or is cancelled, a separate reporting job waits for publication and creates or updates one GitHub Actions presubmit report comment for the PR. Later attempts update the same marker-owned comment. Reporting jobs serialize comment updates; workflow run number and attempt prevent an older report from replacing a newer one, including cancellations. This ordering compares against the existing comment, not the latest PR head or running workflows. Existing comments without a run-identity marker are rejected and left untouched.

The bot report is a lightweight summary of published runs. Its calculations can differ from the dashboard's. It starts with a performance overview: candidate, latest develop reference, and 1W reference commits, followed by durations and speedups per target/thread policy. References use only runs completed before the candidate's `execution_summary.timestamp` (measurement start), so report-only reruns cannot select later measurements. Latest develop is selected by completion time. The 1W reference uses a seven UTC commit-day window, catalog-intersection cohorts, and the first fully eligible run in that historical snapshot.

Each overview row uses one shared benchmark-ID set across the candidate and available references. Matched/union coverage makes excluded workloads visible. Durations sum per-benchmark medians; a failed or invalid matched result makes its run's total unavailable. Missing references, empty intersections, and unavailable speedups show `N/A`. Speedup is reference duration divided by candidate duration. This overview is separate from the exact recorded-base comparison below it.

The report labels the benchmark job status separately from publication, links the benchmark execution attempt when recorded (otherwise the reporting attempt), and summarizes completed benchmarks, failures, and timeouts. Its ordering marker still uses the reporting attempt. The separate recorded-base comparison requires an indexed, published develop run for the exact commit recorded in `publication.source.base`; another develop revision is not substituted. For develop measurements, that base is the measured commit's first parent; for side branches, it is the recorded merge-base. When a base result exists, the summary shows each run's sample and warmup counts, counts by target and thread policy within or outside a ±3% median-duration band, up to five largest observed changes, and warnings about changed inputs. Input-change warnings are limited to the recorded-base comparison. Container hostname changes are excluded from those warnings; other machine inputs and the runner's machine label remain part of the comparison. The comparison link pins both runs and their target, suite, and thread-policy scope. Without a published base result or comparable timings, the summary says the timing comparison is unavailable. When the exact base is unavailable, it also explains that the general Dashboard link chooses its own reference and may compare against an earlier develop run.

After publication, summary generation writes `summary.json` to the publication diagnostics artifact. The reporting job downloads the artifact named by the publisher and checks that the summary matches the published run ID and measured commit. Summary generation and download are best effort: missing or invalid summaries leave the published measurements available and produce a dashboard-only fallback. The dashboard link uses the publisher's immutable run ID, so report-only reruns retain the original measurement even when the reporting attempt changes. Failed, skipped, or cancelled publication uses a branch-only link and explicitly says results were not published. Successful publication without a run ID fails reporting.

Develop push runs also report on a PR when exactly one associated merged PR targets this repository's develop branch and has the measured SHA as its merge commit. These post-merge reports use a separate comment marker for that commit and link to develop results, preserving the presubmit comment. No additional label is needed for reporting. Setup/build failures and cancelled benchmarks can receive reports; skipped benchmarks, failed source-metadata resolution, and manual runs do not. The reporting job uses `always()`, but whole-workflow cancellation or force termination can still prevent a report. Only reporting receives `pull-requests: write`; it does not publish data or modify repository contents.

Manual `publish_results` defaults to true and applies to both develop and side-branch workflows. The input warns that side-branch runs use side-branch workflow tooling. Disable publishing for artifact-only tests. Automatic develop pushes still publish normally. Before artifact upload, result JSON records the workflow SHA in the existing `publication.workflow_commit_sha` field, including when publishing is disabled. Preparation tooling and publication validation come from the workflow revision, so selecting an older source commit does not select older orchestration code. Publication retains the measured SHA in raw provenance and the workflow SHA in `publication.workflow_commit_sha`; source branch/message/base/PR describe the selected benchmark source.

### Isolated preparation before measurement

The workflow creates a fresh owned `${RUNNER_TEMP}/rocjitsu-benchmark-${GITHUB_RUN_ID}-${GITHUB_RUN_ATTEMPT}`. `emulation/rocjitsu/scripts/prepare-benchmarks.py` keeps its fresh venv, builds, wheelhouse, generated artifacts, logs and workload/build caches there, outside the runner-owned results directory. Source checkouts, package-download caches and compiler-cache entries persist through explicit runner bind mounts; their paths, ownership and provisioning requirements are documented in [benchmark runner setup](../../../docs/benchmark-runner-setup.md#persistent-setup-storage). It rejects reused attempts, mismatched ownership and symbolic directory paths; cleanup removes only the verified owned attempt. Source checkouts remain unchanged and are checked before and after preparation phases.

Preparation uses Python 3.12, the corpus's exact SDK/benchmark requirement pins, and the immutable `TENSILE_SHA` and `NANOBIND_SHA` revisions defined once in the benchmark workflow environment. Checkouts, helper source checks and artifact provenance consume those same values. The pinned uv executable creates an unseeded Python 3.12 venv, installs dependencies and runs package list/check diagnostics against its explicit Python; no pip bootstrap or pip cache is used. Dependency resolution records explicit indexes, reports and stdlib `importlib.metadata` package inventories while constraining the benchmark pins. Before builds, preflight requires CMake ≥3.25.2, SDK HIP/LLVMObjectYAML/ROCmCMakeBuildTools, ZLIB and OpenMP. A noneditable rocisa wheel uses an external backend build directory and the discovered installed `nanobind_DIR`; `uv build --wheel --no-index --no-build-isolation --no-create-gitignore` uses the preinstalled build dependencies, SDK compiler and backend settings. Only the exact built wheel is installed into the owned venv through an SHA-256 requirements receipt enforced by `uv pip install --require-hashes --no-index --no-deps`, without bytecode compilation. uv's direct-URL metadata identifies the noneditable wheel URL but need not contain an archive hash; import checks separately retain actual extension/library hashes and venv/loader guards. Native adapter and host-test builds instead use the separately pinned disconnected nanobind source. The ROCISA wheel build uses 16 workers; other legacy native builds retain Ninja's default parallelism. Legacy artifact generation separately retains its `CpuThreads=4` limit.

The explicit `ROCISA_BACKEND=native` and four SDK loader directories (`lib`, `lib/rocm_sysdeps/lib`, `lib/llvm/lib`, `lib/host-math/lib`) are retained. Those SDK directories come first, followed by incoming nonempty `LD_LIBRARY_PATH` entries as fallbacks, with stable deduplication and no empty segments. This preserves setup-python's own library path across child processes and Actions environment exports; `LD_PRELOAD`, `PYTHONHOME` and `PYTHONPATH` remain stripped. A fresh owned-venv subprocess checks `import ctypes, joblib` after loader setup and before builds, under the workflow's benchmark job limit. This smoke is not a substitute for exact CI-runtime or generation acceptance. Preparation commands use an owned **writable** controlled working directory, not a source checkout or a read-only empty directory: the native capability probe can emit implicit `a.out`. Only that regular assembler-output filename is permitted there; foreign loader files reject. No upstream/ELF/compiler patch or speculative `GPU_TARGETS` rewrite is made. Wheel import checks record exact extension/library hashes, installed-wheel origin and loader mappings; this does not establish portable relocatability of the upstream wheel.

The workflow defines the corpus-relative recipe once in `BENCHMARK_MANIFEST` (currently `benchmarks/suites/performance-v3.toml`). After **Install benchmark dependencies** and **Build rocjitsu** (which also builds the plugin libraries that the recipe's cases name), one **Prepare benchmark providers** Actions step invokes seven owned-venv Python commands serially: `rocisa`, `tensilelite-build`, `tensilelite-generate`, `tensile-build`, `tensile-generate`, `llama-build`, `gluon-verify`. Each keeps its own command logs, timing and `phase-<CLI-name>.json` receipt and requires successful completion of its predecessor. Bash error handling stops at the first failed command; suite admission requires both job success and the grouped `providers` step outcome to be successful. The five inventory-consuming phases (`tensilelite-generate` through `gluon-verify`) each require `--manifest`, using the same value as `benchmarks.runner --manifest`; dependencies, rocjitsu, rocisa, tensilelite-build, early diagnostics and cleanup do not require it. The helper has no recipe default and accepts only a contained regular `.toml` file under the corpus checkout, rejecting absolute/traversal paths and symbolic files or ancestors. It follows the manifest's `extends` chain of sibling `.toml` files with the same checks, rejects cycles, and places inherited cases first. The replaced coarse CLI phase names are not aliases.

The helper validates every manifest-selected variant against the pinned corpus `CANDIDATES` literal dictionary and prepares only those variants (currently four), using the exact selected shapes/targets, upstream template hashes and generator `CpuThreads=4`. Unused supported variants do not require preparation; empty selections and unsupported declarations reject clearly. It strips inherited `HCC_AMDGPU_TARGET` and sets that variable only in each generator's copied child environment, using the validated target for that variant. This suppresses the installed HIPCC's demonstrated implicit enumeration path without hard-coding a global gfx950 or leaking a target to unrelated preparation commands or later workflow steps. Command receipts record the effective target, not the whole inherited environment. It validates artifact/configuration hashes and provenance before exporting `PYTHON`, SDK/source paths, `TENSILE_CANDIDATE_ARTIFACTS` and `TENSILE_CANDIDATE_RUNNER`. Failed preparation prevents the measured suite; cases are never dropped and stale artifacts are never reused. Generator threads do not set simulator runtime policy. Local intercepted tests verify orchestration and rejection predicates, **not actual dependency installation, native generation, kernel execution or hosted acceptance**.

After `rocisa` builds, installs and verifies the current source wheel, `tensilelite-build` builds the adapter and host tests; `tensilelite-generate` generates and validates selected legacy artifacts. The following four phases prepare additional providers without replacing TensileLite. `FULL_TENSILE_SOURCE`/`FULL_TENSILE_SHA` select a separate exact-pin rocm-libraries checkout containing `shared/tensile`; `LLAMA_SOURCE`/`LLAMA_SHA` select a separate llama.cpp checkout. All configured source roots participate in clean/exact-pin checks before and after preparation and diagnostics, and the new roots must remain external to owned scratch in either containment direction. No source cleanup or patching is attempted.

`tensile-build` installs full-Tensile Python requirements from the pinned source under the existing benchmark constraints. The host adapter requires the distro MessagePack C++/CMake packages and Boost headers. Its CMake build uses the owned SDK compiler/prefix and only `full_tensile_runner`, with 16 build workers. `tensile-generate` generates and validates artifacts; every selected target/variant is checked against the corpus provider's fixed `CASES` parameters before generation; unused cells are not generated. The provider performs explicit-ISA, one-worker offline generation without a GPU/client/tuning loop. Exact cell/file inventories, hashes, source pin, fixed parameters and generator hash/thread provenance are checked before exporting `FULL_TENSILE_ARTIFACTS` and `FULL_TENSILE_RUNNER`.

For selected llama workloads, `llama-build` invokes the provider to build a fresh owned HIP tree with explicit RDNA architectures, 16 workers and ccache disabled, using the same SDK. It requires CMake ≥3.28 and the pinned SDK's hipBLAS/rocBLAS dependencies. Preparation checks the adjacent receipt's schema, upstream source path/pin, HIP backend, both RDNA targets and adapter-source hash against the current corpus `runner.cpp` before exporting `ROCJITSU_LLAMA_BINARY` for `llama_bounded_ops`. The corpus wrapper repeats the adapter-source freshness check before execution; neither check attests executable bytes or loaded libraries. `gluon-verify` runs selected Gluon workloads through the provider's `--upstream` source/license/extraction verification and retain its receipt, not a separate Gluon package installation. Both provider CLIs and the full-Tensile generator run through the existing owned command/log/process-group mechanism. Each provider exports its environment paths only after its own artifact/binary or receipt validation, package-pin checks and final source checks pass; a later provider failure still blocks the suite. Unselected optional providers skip builds/generation/verification commands but retain prerequisite, manifest, pin, package and source validation. The final `gluon-verify` phase writes `reports/providers-ready.json` after these checks. Preparation diagnostics also retain bounded new build/configure logs and cell receipts. These are orchestration guarantees, not native GPU, simulator or hosted CI acceptance; publication format and delivery gates remain unchanged.

The workflow is the timeout authority. The benchmark job has a 240-minute ceiling including setup/preparation, the performance suite and diagnostics. The performance step has a 180-minute cap for all sequential cases, including cold compilation, initialization and CPU output validation; publishing remains a separate job with its existing 30-minute cap. This is not a strict 240-minute workflow-wide wall-clock limit: source metadata, queueing and container overhead are not guaranteed by the benchmark timer. Preparation steps have no separate caps, and the Python helper has no internal phase, command, import or diagnostic timers; standalone invocations have no helper-enforced time limit. Diagnostics, uploads and cleanup also have no separate step caps; the only configured limits are the benchmark job's 240 minutes, the performance step's 180 minutes and the publisher job's 30 minutes. Their `always()` guards are retained, but no cleanup or diagnostic time is reserved and job cancellation may prevent those steps from completing. The 240-minute job limit can interrupt preparation or the suite; preparation can leave less than 180 minutes for performance, and no diagnostic time is reserved. On ordinary Python interruption or handled SIGTERM, the helper attempts to kill the active owned process group immediately and reap its leader, without a timed grace period. Command receipts retain actual exit status and elapsed time and mark interrupted commands; phase receipts record failure. This is best-effort interruption cleanup, not a standalone timeout guarantee. Preparation diagnostics exclude files with symbolic ancestors or resolved paths outside the owned attempt and exclusively create a fresh archive without following or truncating existing output links/files. Preparation diagnostics have a separate attempt-specific artifact, 14-day retention, and an explicit inventory describing truncation/omission (at most 128 files, final 256 KiB per file). Upload handling precedes owned cleanup. Hard cancellation or job termination can prevent process cleanup, receipts, upload and scratch cleanup. Manual `publish_results=false` still disables the entire publisher job, not diagnostic handling.

```text
Install pinned dependencies → build rocjitsu → prepare seven serial provider phases
  → validate preparation provenance and artifacts
  → run supported target/policy combinations in one corpus invocation
  → record publication.workflow_commit_sha in run.json (also for artifact-only runs)
  → upload raw result directories as a GitHub Actions artifact
  → publish job downloads that artifact
  → fill remaining publication context without changing measured results
  → copy the run into the branch-appropriate results directory
  → structurally update index.json once
  → ordinary Git commit + push
```

Publication keeps raw measurements, ordered samples, diagnostics, exit codes and
provenance unchanged. Workflow/Tensile revisions belong in `publication`; source
messages describe the measured SHA. Missing optional base/PR/tool context remains
null. No catalog generation, downstream manifest check or dedicated validator
stage is part of this boundary. Local browser tests are not hosted publication
or release evidence.

## Immutable runs

The same path with identical bytes is reusable; different content at an existing
path is an error. A newly indexed path updates `generatedAt`; an already indexed
path leaves index bytes unchanged. Ordinary Git publication failures remain
visible; no force push or custom retry engine is implied.

Benchmark-set identity is `execution_summary.benchmark_suite`. This publisher
requires an immutable TOML recipe and fixed benchmark-ID membership for each
shared target/thread-policy configuration under that identity. A subset or
expanded recipe is a different benchmark set and requires a new suite ID. Failed
measurements remain members; failure does not remove a benchmark from the set.
This is a requirement on producers, not a guarantee stated by the upstream run
schema. The consumer relies on this contract; publication does not perform
cross-run membership validation.

### Run time and target colors

A run's time is `execution_summary.timestamp`, the start the harness recorded;
ordering, labels and Recent runs all use it. The corpus runner writes
`finished_at` on normal completion and on an ordinary exception or interrupt, but
a harness killed outright (for example by the step timeout) leaves it `null`; the
corpus schema calls that a checkpoint. Such a run must still sort and display by
its start time. The dashboard carries `finished_at` as `finishedAt` for one use,
the automatic develop reference. That baseline is the latest develop run that had
finished when the candidate started: `finishedAt` at or before the candidate's
start, latest finish first. A run with no finish record is a partial result and
never qualifies, and neither does a run that finished after the candidate began.
When a branch records an exact develop base and several runs share that commit,
the one that finished last is used, and a checkpoint only when it is the only match.
The dashboard does not otherwise display the checkpoint state: a run whose cases did
not execute shows its unexecuted rows as `failed` ("run interrupted before
completion") and an `× Fail` status, which is the only interrupted-run signal
consumers get.

Chart colors for targets follow the order in which each target first appears in
the published run history (oldest run first, alphabetical within one run;
`targetColorOrder`). The first seven targets take a fixed palette in that order
and later targets are generated, so publishing a new target never recolors an
existing one. All published runs count, side-branch runs included, so a
side-branch run that introduces a target early claims its position. A change to
history before a target (a backfilled or deleted old run) can reorder later
targets and is accepted. A run without a usable `timestamp` sorts first and its
targets take the first colors. The filter lists keep `targets`, which stays
alphabetical.

Set picker dates describe the latest known develop commit using each set, not
execution or creation time.
Unknown URL identities stay explicit until the user chooses an available set or
Shared benchmarks. Export remains unfiltered.

Contract: [corpus run JSON](https://github.com/ROCm/rocjitsu-test-corpus/blob/develop/benchmarks/raw-run-schema.md). Commands: [build and test](build-and-test.md).
