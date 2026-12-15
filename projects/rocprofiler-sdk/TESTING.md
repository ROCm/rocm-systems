# Testing Strategy — rocprofiler-sdk

- **Status:** Draft
- **Owner:** @itrowbri
- **Technical Lead:** TBD
- **Last Updated:** 2026-12-08

This document is the reference for how **rocprofiler-sdk** is validated and how engineers should write
tests for it. It describes what exists today, the tooling behind it, when tests run, and the
conventions to follow.

> **Scope.** rocprofiler-sdk is a GPU profiling/tracing library plus the `rocprofv3` CLI and `rocpd`
> tooling. It is an in-process interposer sitting directly on HIP, the HSA/ROCr runtime, and
> `aqlprofile`, and most of its behavior is only observable on real AMD GPU hardware. That shapes
> everything below: unit tests cover the CPU-side logic that can be isolated, and the bulk of
> confidence comes from integration tests that run instrumented applications on-device and validate
> the emitted output.

For the day-to-day mechanics (the CMake recipe, reconstructing a single test's command under `gdb`),
the authoritative source is
[this component's CONTRIBUTING.md → "Testing Guidelines"](./CONTRIBUTING.md#testing-guidelines) —
`projects/rocprofiler-sdk/CONTRIBUTING.md`, not the monorepo-root `/CONTRIBUTING.md`, which is a
different document covering super-repo mechanics. This document is the strategy layer and does not
duplicate either.

**Path convention in this document.** A path written bare (`tests/`, `source/scripts/run-ci.py`) is
relative to `projects/rocprofiler-sdk/`. A path written with a leading slash (`/.github/workflows/`)
is relative to the monorepo root.

---

## 1. Unit Testing

**What is tested.** CPU-side library logic exercisable without a full profiling session:

- Counter/metric machinery — AST evaluation (`evaluate_ast_test.cpp`), metric and dimension
  definitions (`metrics_test.cpp`, `dimension.cpp`), the counter-expression parser
  (`.../counters/parser/tests`).
- PC-sampling parser (`source/lib/rocprofiler-sdk/pc_sampling/parser/tests`), incl. per-arch decode,
  plus the ioctl-backed path (`.../pc_sampling/ioctl/tests`).
- Buffer management — serial/parallel producer-consumer paths and save/load round-trips
  (`source/lib/tests/buffering/`).
- Code-object loading (`source/lib/tests/codeobj`), AQL packet construction (`.../aql/tests`),
  KFD/platform discovery (`.../kfd/tests`, `.../platform/tests`), and shared utilities
  (`source/lib/tests/common`).
- Kernel replay (`.../kernel_replay/tests`), SPM (`.../spm/tests`), and thread trace
  (`.../thread_trace/tests`).
- The in-tree `aqlprofile` and `att-tool` libraries carry their own unit tests
  (`source/lib/aqlprofile/{,core/,pm4/}tests`, `source/lib/att-tool/{,waitcnt/}tests`) — these cover
  packet-management and ATT-decode logic that used to live outside this repo.

**Tooling.** GoogleTest. Registered through the `rocprofiler_add_unit_test` helper in
`cmake/rocprofiler_utilities.cmake`, which `include(GoogleTest)`, registers cases with
`gtest_add_tests`, applies the `unittests` label, and prefixes the CTest name with `unit.`; each
test's own `CMakeLists.txt` links `GTest::gtest`/`GTest::gtest_main` itself. All discoverable/runnable
through CTest (`ctest -L unittests`).

**`ctest -L unittests` is not the whole GPU-free surface.** `-L` takes a *regular expression*, and a
handful of GPU-free Python tests under `tests/rocprofv3/` are labeled `unit-tests` (hyphenated) rather
than `unittests` — `rocprofv3-test-kernel-replay-cli-unit`,
`rocprofv3-test-kernel-replay-validate-unit` and `rocprofv3-test-att-code-object-memory-unit`. The
hyphenated form does not match `unittests`, so those three are silently absent from that command; `-L
'unit-?tests'` catches both spellings. The two labels should be reconciled — this is label drift, not
a deliberate distinction.

**Location & convention.** Tests live *next to the code they test*, in the module's `tests/`
subdirectory (18 directories under `source/lib/`; `find source/lib -type d -name tests` is the
current list). The test file is named after the source file it
covers, the first arg to `TEST(<group>, <name>)` is that file or the executable name, and one
executable is built per test folder. `add_subdirectory(tests)` is guarded with
`if(ROCPROFILER_BUILD_TESTS)`.

**Caveat — "unit" is not always GPU-free here.** Some unit tests compile real device kernels (the
counters tests build `.hsaco` objects per `GPU_TARGETS` with `amdclang++`), initialize a driver, or
take a `RESOURCE_LOCK`, and will `SKIP` when no GPU/permissions are present. For an interposer, the
"pure CPU" vs "pure device" split is not clean — part of the unit layer needs the ROCm toolchain to
build and a GPU to run fully.

**Coverage expectations.** Every non-trivial hardware-independent path (parsers, evaluators,
serialization, data-structure logic) should have a unit test, and new off-GPU-testable logic should
not lean solely on integration tests to catch regressions. The long-term ROCm-wide goal is >95% line
coverage of hardware-independent paths — not mandated initially, approached in phases from measured
baselines. gcovr sees host code only, so device paths (validated by integration tests) are invisible
to the number; it understates the true tested surface. See §6.

---

## 2. Integration Testing

The primary confidence mechanism, because profiling behavior is only fully observable end-to-end. The
point is not "the profiler ran" but "the profiler collected the *right data*."

**How it works — execute/validate.** Each test is a pair of CTest entries chained by fixtures:

1. **Execute** — a workload is run under the profiler. There are two harness styles (see below): the
   library-level tests preload a tool library directly, while the `rocprofv3` tests drive the shipped
   CLI. Either way the run emits trace/counter output as JSON, Perfetto, OTF2, or `rocpd` (SQLite).
2. **Validate** — a pytest `validate.py` parses the emitted file and asserts on its contents (agents
   present, API traces recorded, kernel dispatches captured, counter values sane).

**Validation philosophy — structural, not golden.** Validators assert *invariants and bounds*, not
byte-for-byte matches against stored golden files. Typical assertions: row/record
counts and non-emptiness, correlation-id ordering and contiguity, timestamp monotonicity
(`end >= start`), membership in a known set (kernel names, API domains), fixed launch dimensions
implied by the workload (e.g. grid/workgroup sizes), and counter values checked against an
expectation — sometimes an exact workload-derived value (`tests/counter-collection/validate.py`
asserts each non-zero counter equals `1 * scaling_factor`, a wavefront-size constant), more often just
a `> 0` / uniform-across-identical-dispatches bound. There are no stored golden files anywhere in the
tree to diff against. This is a deliberate strategy and it bounds what these tests catch: they will flag a
missing/mis-ordered/absent record or an out-of-expectation value, but a *plausible-but-wrong* value on
a path that only checks `> 0` can pass. It also keeps the suite robust across architectures, where
exact values legitimately differ.

**Two execute harnesses.** The distinction matters when you add a test:

- **Library-level (tool-preload).** An app from `tests/bin/` (e.g. `hip-graph`,
  `reproducible-runtime`) is launched with a tool library preloaded
  (`LD_PRELOAD=librocprofiler-sdk-json-tool.so`), driven directly by env vars such as
  `ROCPROFILER_TOOL_OUTPUT_FILE` and `ROCPROFILER_TOOL_CONTEXTS`. This exercises the SDK's
  interception layer straight, with no CLI in the path. Most directories under `tests/` use this style.
  The preloaded tool libraries are themselves built from `tests/tools/` (`json-tool.cpp`,
  `late-start-tool.cpp`, `thread-trace-*-tool.cpp`, `c-tool.c`) — that is where a new library-level
  harness's `.so` is authored.
- **CLI-level (`rocprofv3`).** The `tests/rocprofv3/` tree instead invokes the shipped `rocprofv3`
  tool — it does **not** preload the json-tool. See [§2a](#2a-rocprofv3-cli-tests) below.

**Registration.** Two wrappers in `tests/common/CMakeLists.txt` —
`rocprofiler_add_integration_execute_test` and `rocprofiler_add_integration_validate_test` — chain via
`FIXTURES_SETUP`/`FIXTURES_REQUIRED`, carry the `integration-tests` label — **passed by the caller,
not added by the wrapper**, which forwards `LABELS` verbatim, so a caller that omits it gets no
label at all (that is how the stray cases in §1 arise) — plus one of many
sub-labels (`rocpd`, `pc-sampling`, `stochastic`, `thread-trace`, `multi-gpu`, `application-replay`,
`counter-collection`, `late-start`, `openmp-host`/`openmp-target`, `pause-resume`, `selected-regions`,
`attachment`, …; run `ctest --print-labels` for the authoritative list, since these labels are also
what CI's per-arch `-LE` exclusion would select on), set a `TIMEOUT` (default 60s; the unit-test
default is 45s), and match against `ROCPROFILER_DEFAULT_FAIL_REGEX` (defined in
`cmake/rocprofiler_options.cmake` and *redefined* — not merely widened — in
`tests/common/CMakeLists.txt`, which the integration wrappers use: that copy adds
`Could not create logging file` and drops `Failed to resolve rocprofiler-sdk shared library path`.
Both are `CACHE INTERNAL`, which implies `FORCE`, so the later definition wins).
`LD_PRELOAD` must be passed via
the wrappers' `PRELOAD` argument (it is rejected in `ENVIRONMENT`), which also lets the sanitizer
runtime be prepended automatically. Parse output with the readers in
`tests/pytest-packages/pytest_utils/` (`perfetto_reader.py`, `rocpd_reader.py`, `otf2_reader.py`,
`hardware_counters.py`, `dotdict.py`) rather than by hand. `tests/pytest-packages/` is itself an
installed pytest package
(consumed via `find_package(rocprofiler_sdk_pytest REQUIRED)`) that also ships shared test helpers and
PC-sampling fixture assets, so validators can `import` it rather than duplicating logic.

**What is covered** (non-exhaustive — `ls tests/` is the current list). Each dependent system/feature
has a dedicated directory:

- **Tracing** — `kernel-tracing`, `async-copy-tracing`, `async-copy-peer-tracing`,
  `hip-host-tracing`, `hip-graph-tracing`, `scratch-memory-tracing`, `hsa-memory-allocation`,
  `memory-allocation-op-filter`, `code-object-multi-threaded`, `code-object-host-symbols`,
  `hip-fatbin-unload`, `late-start-tracing`, `hipfile`.
- **Counters** — `counter-collection`, `counter-collection-per-agent`.
- **Kernel replay** — `kernel-replay-concurrency`, `kernel-replay-local-context`,
  `kernel-replay-multi-agent`, `kernel-replay-unlisted-writes` (plus the perf sweeps in §3).
- **PC sampling / thread trace / SPM** — `pc_sampling`, `thread-trace`, `spm`.
- **Tool lifecycle and coexistence** — `anytime-tool-config` and `multi-tool-test` (tools that
  configure after the runtime is already up, and several tools in one process),
  `duplicate-sdk-initialization`, `synchronize-contexts`.
- **Deadlock regressions** — `hip-graph-forkjoin-deadlock`, `openmp-init-deadlock`. These exist
  because the defect they cover hangs rather than fails; treat their `TIMEOUT` as the assertion.
- **Parallelism** — `openmp-tools`. **Downstream libraries** — `rocdecode`, `rocjpeg`,
  `rocshmem-trace`.
- **DB / attach / CLI tooling** — `rocpd`, `rocpd-api`, `rocpd-back-compat` (rocpd schema
  backward-compatibility), `rocattach`, `rocprofv3-avail`, `rocprofv3-doctor`.

Three directories carry a distinct strategic role worth calling out:

- **`tests/c-tool/`** — a **C** tool (`tests/tools/c-tool.c`) preloaded to assert the SDK's
  C-linkage/priority/version contract (it checks the reported `rocprofiler-sdk vX.Y.Z`). This is the
  dedicated guard for the C-ABI surface that CONTRIBUTING calls out (public API structs lead with a
  `uint64_t size` for runtime ABI checks), so a "new public API" change should keep it green.
- **`tests/environment/`** — regression coverage for a bash-specific `getenv()` bug; it runs
  `rocprofv3` with `bash` as the target and deliberately **does not** guard on `find_program(bash)`,
  so the bug it exists to catch can't be silently skipped. A concrete example of the "regression test
  that fails without the fix" policy, and an intentional exception to the usual skip-when-absent rule.
- **`tests/perf-common/`** — the shared pass/fail statistics helper (`perf_stats.py`) for the
  performance tests of §3, plus **its own** pure-Python unit tests. It is the one thing in `tests/`
  that decides whether a perf regression is real, so it is tested without a GPU and runs everywhere.

Shared test workloads live in `tests/lib/` (`transpose`, `vector-operations`, and a `python`
helper package); the tool `.so`s are built from `tests/tools/`. The end-to-end CLI coverage lives in
`tests/rocprofv3/` and `tests/rocprofv3-avail/` — covered in [§2a](#2a-rocprofv3-cli-tests).

**GPU requirement.** With one class of exception, these require real AMD GPU hardware and do not run
CPU-only. There is no `REQUIRES gpu` flag — CI has a per-GPU exclusion mechanism, a pair of ctest
`-LE`/`-E` regex env vars per runner class (`vega20_`, `navi3_`, `navi4_`, `mi200_`, `mi300_`,
`mi300a_`, `mi325_`, `mi3xx_`), but **every one of them is currently set to the empty string**, so it
excludes nothing today and is a lever rather than an active filter. Unsupported cases are disabled in
CMake instead. The exception: `integration-tests` is a
grouping label, not a hardware assertion — `tests/perf-common/` carries it while being pure Python,
so do not read "labeled `integration-tests`" as "needs a GPU".

Some features are hardware-gated, and the gate is in CMake rather than in the CI invocation.
**PC sampling** is gated on the architecture detected at configure time —
`rocprofiler_sdk_pc_sampling_disabled` in `cmake/Modules/rocprofiler-sdk-utilities.cmake` enables it
for gfx90a/gfx94X/gfx95X/gfx12XX, and `rocprofiler_sdk_pc_sampling_stochastic_disabled` is narrower
(gfx94X/gfx95X/gfx1250). Both of the architectures CI actually executes on satisfy the first gate, so
these tests are built and run; see §4.

**Multi-GPU is two separate questions — does a test exist, and does the runner expose a second
device?** The `multi-gpu` label answers neither, and reading it as the inventory undercounts badly.
Only `tests/rocprofv3/kfd/` carries that label, and it is `DISABLED ON` in CMake unconditionally.
Several *enabled* suites under other labels do drive a second device, detecting the device count
themselves and reporting `SKIP` (not failure) when fewer than two are visible:

| Suite | Label | Behavior with one GPU |
|---|---|---|
| `kernel-replay-multi-agent` | `kernel-replay` | `SKIP` — "fewer than two GPUs" |
| `async-copy-peer-tracing` | `integration-tests` | `SKIP` — needs bidirectional peer access |
| `counter-collection-per-agent` | `integration-tests` | `SKIP` — "requires at least 2 GPUs" |

Two further cases — `kernel-replay-multi-agent-spill` and `rocprofv3-test-att-gpu-index-two-gpus`
(`--att-gpu-index 0,1`) — are written but carry `DISABLED ${ROCPROFILER_DISABLE_UNSTABLE_CTESTS}`, so
they are off under the default build. **Consequence for reading a green run:** a self-skipping test
and a passing one are both green, so CI going green says nothing about whether multi-GPU was
exercised. The ctest `SKIP` lines are the only evidence either way.

**Optional-dependency gating (a green run may have skipped whole areas).** Several suites `find_package`
an optional dependency and **silently disable themselves** when it is absent from the build
environment — MPI (`mpi-ranks`, `rocshmem-trace`), rocDecode/rocJPEG (`rocdecode`, `rocjpeg`), the ATT
decoder (`advanced-thread-trace`, gated on `attdecoder_FOUND`), and OpenMP target (gated on a gfx-arch
regex). A passing `ctest` therefore does **not** imply these ran; check the configure log for what was
found. `tests/environment/` is the deliberate exception — it intentionally omits the guard so its
regression coverage can't be silently skipped.

**Size/duration.** Keep within the 60s default `TIMEOUT` where possible; prefer a few representative
workloads (vary threads/streams/problem size via the app's own arguments) over many near-duplicates —
these tests are expensive and hold a GPU.

**Samples as a third category.** The `samples/` programs (`api_buffered_tracing`, `counter_collection`,
`pc_sampling`, `thread_trace`, …) double as end-to-end tests: each is registered with plain `add_test`
under the `samples` label and demonstrates the public API the way an external tool would consume it.
Unlike the integration tests, they have **no external `validate.py`** — any correctness checking is
self-contained in the sample's own `client.cpp`/`main.cpp`, and the ctest is gated only on clean exit
plus `FAIL_REGULAR_EXPRESSION`. So a sample is a strong smoke test of the public API surface but a
weaker output check than the execute/validate pairs; pair a public-API change with an integration
validator when output correctness (not just "runs clean") matters.

---

## 2a. rocprofv3 CLI Tests

`rocprofv3` is the primary command-line tool shipped with the SDK — a `python3` front-end
(`source/bin/rocprofv3.py`, installed as `rocprofv3`) that configures collection, launches (or
attaches to) the target application with the SDK tool library loaded, and post-processes the results
into the requested output formats. The `tests/rocprofv3/` tree (40+ subdirectories) is the end-to-end
coverage for that tool, and it is the largest single test area in the repo.

It is not the only shipped front-end. `source/bin/` also installs `rocprofv3-avail` (counter/agent
discovery), `rocpd` (database post-processing) and `rocprof-attach` (attach entry point), and
`source/libexec/rocprofiler-sdk/rocprofv3-doctor/` installs `rocprofv3-doctor`, an environment
diagnostic. Each has its own test directory — `tests/rocprofv3-avail/`, `tests/rocpd*/`,
`tests/rocattach/`, `tests/rocprofv3-doctor/` — so a change to any of them needs coverage of its own
rather than relying on the `rocprofv3` tree.

**How these differ from library-level integration tests.** The library-level tests preload a tool
library (`LD_PRELOAD=librocprofiler-sdk-json-tool.so`) directly onto a `tests/bin/` app. The rocprofv3
tests do **not** — the execute step invokes the `rocprofv3` CLI, which sets up the environment and
loads `librocprofiler-sdk-tool.so` itself. So these tests validate the *tool's* behavior (its
arguments, its `-i <config.json>` input mode, its output writers, its attach flow) on top of the SDK,
not just the SDK's interception layer. Because the CLI owns `LD_PRELOAD`, the sanitizer runtime is
injected through a different channel: the harness maps `LD_PRELOAD=` to `ROCPROF_PRELOAD=` (which
rocprofv3 reads via its `--preload` option and prepends), so sanitizer builds still work end-to-end.

**Registration.** The same wrappers are used (`rocprofiler_add_integration_execute_test` /
`_validate_test`), but the execute `COMMAND` is
`$<TARGET_FILE:rocprofiler-sdk::rocprofv3> <flags> -- $<TARGET_FILE:<workload>>` rather than a bare app
with a preload. The canonical example is `tests/rocprofv3/tracing/`, which runs `simple-transpose`
under several flag combinations — full trace (`-M --hsa-trace --kernel-trace ...`), `--sys-trace`, and
a JSON-config input (`-i input_trace.json`) — each emitting `pftrace csv json rocpd` and validated by
one shared `validate.py`. Validators receive the produced files by path via CTest `ARGS`
(`--hsa-input`, `--kernel-input`, `--json-input`, `--pftrace-input`, `--rocpd-input`, …) and can skip
individual checks with `DISCOVERY_ARGS -k "not <test>"`.

**What the tree covers** (non-exhaustive — there are 46 subdirectories and the highlights below are
roughly two-thirds of them; `ls tests/rocprofv3/` is the current list). Output formats and the
CSV/JSON/Perfetto/OTF2/rocpd writers; the input-file
config mode; trace domains and combinations (`tracing`, `tracing-plus-counter-collection`,
`counter-collection`, `pc-sampling`, `spm`, `advanced-thread-trace`); CLI features
(`kernel-rename`, `summary`, `agent-index`, `collection-period`, `minimum-bytes`,
`negate-aggregate-tracing-options`, `kernel-trace-duration`); parallelism (`mpi-ranks`, `ompt`);
downstream libraries (`rocdecode-trace`, `rocjpeg-trace`, `rocshmem-trace`, `hipfile-trace`); the
`rocpd*` database outputs (`rocpd`, `rocpd-kernel-rename`, `rocpd-scratch`, `rocpd-virtual`) and the
`conversion-script`; the legacy-compat `roctracer-roctx` / `roctx-pause-resume` paths; and
`python-bindings`.

**Dynamic attach.** A distinct rocprofv3 capability — attaching to an already-running process rather
than launching it (`--attach`/`--pid`/`-p`) — is exercised under `tests/rocprofv3/attachment/`
via helper scripts, and tagged with the `attachment` sub-label. The seven cases are `attach-once`,
`attach-twice`, `attach-detach`, `attach-tree`, `attach-once-att`, `attach-twice-att` and
`attach-roctx-pause-resume`. `tests/rocattach/` covers the lower-level attach entry point.

**Application replay / determinism.** Collecting more counters than fit in one pass makes rocprofv3
re-run the application (multi-pass "application replay"), so determinism across runs is a real
correctness dimension. It is exercised under `tests/rocprofv3/tracing-plus-counter-collection/`
(tagged `application-replay`), backed by the `reproducible-runtime` / `reproducible-dispatch-count`
workloads in `tests/bin/`, whose validators assert the same dispatches/counts appear on each pass.

**Availability tool.** `tests/rocprofv3-avail/` covers `rocprofv3-avail`, the companion CLI that lists
available counters/agents. These query the device directly (`info`, `-d 0`) rather than running a
profiled workload, but are still labeled `integration-tests` since they need real hardware present.

---

## 3. Performance Testing

There are **two** separate mechanisms, with different purposes and different pass/fail semantics.
Confusing them is easy, because only one of them can fail.

### 3.1 `benchmark/` — absolute overhead measurement

A standalone project under `benchmark/` (its own CMake project, built only when
`ROCPROFILER_BUILD_BENCHMARK=ON`, default OFF; **not** Google Benchmark). It measures; nothing gates
on the result.

- **Driver:** `benchmark/source/bin/rocprofv3-benchmark.py`, run as
  `rocprofv3-benchmark -i <config>.yml -n <iterations>`.
- **Workloads/configs:** a `mandelbrot` HIP app, plus `minimal.yaml`, `example.yml`,
  `kernel-replay.yaml` and a vLLM inference config (`vllm.yaml`).
- **Measured:** *profiler overhead* — the cost the tool adds to an application, captured with the
  bundled `timem` (`ROCPROFILER_BENCHMARK_INSTALL_TIMEM`).
- **Results:** written to SQLite (`benchmark_metrics`, `benchmark_statistics`; schema in
  `benchmark_tables.sql` / `benchmark_views.sql`) for run-over-run comparison.

**Baselines.** Metrics land in SQLite so a baseline can be set and later runs compared, but
comparison is manual — run the relevant workload before/after a perf-sensitive change and confirm
overhead has not regressed. Absolute numbers are not comparable across GFX, and there is no shared
per-architecture baseline store.

### 3.2 `perf-nightly` ctests — self-contained scaling assertions

Separately, `tests/queue-hooks-perf/` and `tests/kernel-replay-perf/` register ctest cases that *do*
assert and *can* fail. They avoid the cross-machine baseline problem by comparing a workload against
**itself** within a single run — a low-launch-count arm against a high-launch-count arm — and failing
when the ratio exceeds a fixed bound (`--max-scaling-ratio`, `--slack`), with `--repeat`/`--warmup`
to damp noise. `tests/perf-common/perf_stats.py` makes the pass/fail decision, and has its own
GPU-free unit tests (§2) precisely because a bug there would silently hide a regression.

They are registered **only** when `ROCPROFILER_BUILD_NIGHTLY_PERF_CTESTS=ON` (default OFF) and
carry the `perf-nightly` label. The default is off deliberately: the sweeps are long, and on a shared
runner the ratio tracks contention as much as code, so a noisy failure would cost more than it
catches.

**Gating status.** The machinery exists and asserts; **no workflow currently sets
`ROCPROFILER_BUILD_NIGHTLY_PERF_CTESTS`**, so in practice no lane at any cadence runs these. The
label name anticipates a nightly perf job that is not yet wired up. Verify from the monorepo root
with `grep -r NIGHTLY_PERF .github/workflows/` before assuming either way; until it is wired,
performance remains ungated in CI (§8).

---

## 4. When Tests Run

CI workflows live at the **monorepo root** in `/.github/workflows/`, prefixed `rocprofiler-sdk-*`.
Build+test is driven by this component's `source/scripts/run-ci.py`
(`projects/rocprofiler-sdk/source/scripts/run-ci.py`), which submits to CDash; installed packages are
re-validated via `ctest --test-dir`.

**This table describes what each workflow does and what a failure means. It is not a statement of
branch policy** — see "What actually blocks a merge" below, which is configured outside these files
and is the only authority on that question.

| Workflow | Trigger | Purpose | On failure |
|---|---|---|---|
| `...-continuous_integration.yml` | PR, push `develop`, `cron '0 7 * * *'`, dispatch | Build + unit + integration across arch/OS matrix; `sanitizers` job on schedule/dispatch only | Red check; build or test regression |
| `...-code_coverage.yml` | PR, push `develop`, dispatch | gcovr coverage on mi325/ubuntu-22.04, diffed vs base SHA, posted as PR comment; the "Verify Test Labels" step asserts every test is labeled and that `samples`/`tests` don't overlap | Red check on the label assertion; the coverage number itself never fails the job |
| `...-formatting.yml` | PR, dispatch | clang-format-11, cmake-format, black, trailing-newline | Red check; formatting diff |
| `...-python.yml` | PR, push `develop`, dispatch | flake8 across Python 3.8 / 3.10 / 3.12 | Red check; lint violation |
| `...-restrictions.yml` | PR, dispatch | Code-restrictions check | Red check |
| `...-codeql.yml` | PR, push `develop`, dispatch | CodeQL — **python + actions only, no C++** | Red check; advisory finding |
| `...-docs.yml` / `...-rocm_release_compatibility.yml` | PR, push `develop`, dispatch | Docs build / release compat | Red check |
| `...-wsl.yml` | PR, push `develop`, dispatch | **Build only** under WSL (see GPU/OS below) | Red check; WSL build break |

**What actually blocks a merge.** Required status checks on `develop` are set by the repository's
`develop` ruleset, not by these workflow files, and **none of the `rocprofiler-sdk-*` checks is
currently in that list** — the required contexts are repo-wide summary checks belonging to other
components. What the ruleset does enforce on every PR to `develop` is: at least one approving
review, CODEOWNERS review, and **resolution of every review thread**. Re-derive the current
configuration rather than trusting this paragraph:

```bash
gh api repos/ROCm/rocm-systems/rulesets --jq '.[] | select(.name=="develop") | .id'
gh api repos/ROCm/rocm-systems/rulesets/<id> \
  --jq '.rules[] | select(.type=="required_status_checks") | .parameters.required_status_checks[].context'
```

A red SDK lane is the signal these lanes exist to produce and should be resolved before merge, but
that expectation rests on review, not on mechanism: a red SDK check does not by itself prevent the
merge button from working. The review-thread-resolution rule is the closest mechanical backstop.

- **Doc-only changes run almost nothing.** Every `rocprofiler-sdk-*` workflow that builds, tests or
  lints excludes `**/*.md`, `**/*.rst` and `**/*.rtf` from its `push`/`pull_request` path filters.
  The two that do not carry those exclusions still ignore markdown: `...-docs.yml` deliberately
  *includes* `projects/rocprofiler-sdk/*.md`, and `...-build-ci-docker-images.yml` uses a narrow
  allowlist (its own YAML plus `docker/Dockerfile.ci`). So a PR touching only markdown triggers no
  build, no unit tests, no integration tests and no formatting lane — only the docs job. An
  all-green doc PR has had essentially nothing run against it.
- **Per-PR (code changes):** build, unit and integration on the changed branch, plus formatting,
  flake8, restrictions, coverage (comment only), CodeQL, and the WSL build.
- **What the nightly schedule actually adds.** Only one thing: the **`sanitizers` job**, which is
  gated on `github.event_name == 'schedule' || 'workflow_dispatch'`. Everything else — the full RPM
  distro matrix, install, packaging, and the install-then-retest of packaged artifacts — runs on
  **every** non-fork event including PRs. The install/package steps are gated on the *runner*
  (`contains(matrix.system.gpu, env.CORE_EXT_RUNNER)`, i.e. mi325), not on the cadence.
- **`CI_MODE` is not a test selector.** `CI_MODE` resolves to `Nightly` on a schedule and
  `Continuous` otherwise, and is passed to `run-ci.py --mode`, whose only meanings are the **CDash
  dashboard track** and, for `Nightly`, making CDash submission mandatory. It changes no part of the
  build or test matrix. Do not read "Nightly mode" as "more tests".
- **Coverage is not nightly.** `...-code_coverage.yml` has no `schedule` trigger at all.
- **The fork caveat.** The build/unit/integration jobs are guarded by
  `!github.event.pull_request.head.repo.fork` — they need internal GPU runners and secrets, so **a PR
  from a fork skips them entirely** and can show all-green while nothing was built or tested. Review
  fork contributions by running the suite from a main-repo branch.

**Build targets are not test runners — keep them separate.**

- **`GPU_TARGETS` (what gets compiled):** `gfx906 gfx908 gfx90a gfx942 gfx950 gfx1030 gfx1100 gfx1101
  gfx1102 gfx1200 gfx1201` in `...-continuous_integration.yml`. Device code is built for all of
  these; **that is a compile target list, not evidence any of them was executed.**
  `...-code_coverage.yml` carries its own, slightly shorter, copy of the list.
- **Lanes that actually execute tests on hardware:**

  | Lane | Runner class | Arch | OS / package |
  |---|---|---|---|
  | `core-deb` | mi325 | gfx94X | ubuntu-22.04 (DEB) |
  | `core-rpm` | mi325 | gfx94X | rhel-8.8, rhel-9.5 (RPM) |
  | `core-rpm` | **navi4** | gfx120X | sles-15.6 (RPM) |
  | `sanitizers` (schedule/dispatch) | mi325 sandbox | gfx94X | ubuntu-22.04 |
  | `code-coverage` | mi325 | gfx94X | ubuntu-22.04 |

  The navi3 and navi4 rows of **`core-deb`** are commented out pending CI stabilization, but
  **navi4 is not absent from CI**: the SLES 15.6 RPM row runs on a gfx120X runner and selects its
  GPU by UUID, because some Navi 4 runners also expose a gfx1036 device.
- **WSL is a build-only lane.** `...-wsl.yml` runs on a self-hosted WSL runner, builds against a
  TheRock nightly ROCm tarball for `gfx1152`, and has **`RUN_TESTS: "false"`** — both ctest steps are
  skipped and the job emits a warning saying so. A green WSL check means "it compiles under WSL",
  nothing more. The `run_tests` dispatch input turns the ctest steps on for a manual run.
- **Containers** are `rocm/rocprofiler-private:<os>-<gpu-target>-latest`, built and refreshed by
  `...-build-ci-docker-images.yml` — infrastructure rather than a test lane.

**Supported configurations, explicitly not tested:** native Windows (unsupported for this
component); WSL **test execution** (built only — see above); CPU-only machines (unit tests only);
individual XCC mode; fork-PR validation; every `GPU_TARGETS` arch other than gfx94X and gfx120X
(compiled, never executed).

**PC sampling does run in CI — and the `Enable PC Sampling` workflow step is a red herring.** That
step appears in the core, RPM and sanitizer jobs and in `...-code_coverage.yml`, conditioned on
`contains(matrix.system.gpu, 'mi200') || contains(matrix.system.gpu, 'mi300a')`. No active runner row
matches either, so it never fires — but it is no longer what decides the question. The PC sampling
tests now set `ROCPROFILER_PC_SAMPLING_BETA_ENABLED` in their own ctest `ENVIRONMENT`, so the CMake
architecture gate (§2) is the real control, and it admits both gfx94X and gfx120X. The stochastic
subset is narrower (gfx94X/gfx95X/gfx1250): it runs on the mi325 lanes and is disabled on the
gfx120X/SLES lane. Individual cases can still `SKIP` at runtime on a "PC sampling unavailable" regex,
so confirm from ctest output rather than from the matrix. The dead workflow step is worth either
removing or re-conditioning on the runners that exist.

### Reproducing a CI failure

Local build and single-test mechanics — including turning `ctest -N -V -R <test-name>` output into a
script you can run under `gdb` — are in
[CONTRIBUTING.md → "Testing Guidelines"](./CONTRIBUTING.md#testing-guidelines). That much is
reproducible by anyone with supported hardware.

**The command CI runs is public.** Every build/test lane drives `run-ci.py` with *two* `--`
separators: arguments before the first go to `run-ci.py`, those between the two go to `cmake`, and
those after the second go to `ctest`. Run it from `projects/rocprofiler-sdk/`:

```bash
python3 ./source/scripts/run-ci.py -B build \
  --name <label> --build-jobs 16 --mode <Continuous|Nightly> --site <runner> \
  --gpu-targets "<GPU_TARGETS>" --run-attempt <n> --repeat-until-pass 2 [--linter clang-tidy] \
  -- -DROCPROFILER_DEP_ROCMCORE=ON -DROCPROFILER_BUILD_DOCS=OFF \
     -DCMAKE_BUILD_TYPE=RelWithDebInfo -DCMAKE_INSTALL_PREFIX=/opt/rocprofiler-sdk \
  -- --parallel 4 -LE "<label-exclude-regex>" -E "<test-exclude-regex>"
```

Read a given lane's exact arguments out of
`/.github/workflows/rocprofiler-sdk-continuous_integration.yml` rather than copying the sketch above;
they drift. **To chase one failing test, do not use `run-ci.py` at all** — run `ctest -R <name>
--output-on-failure` against the build directory it produced. `--repeat-until-pass 2` is precisely
what masks a flake (§8), so leave it off when the question is whether a test is flaky.

Reproducing a *specific CI lane* byte-for-byte additionally needs that lane's container image and its
GPU-isolation settings, which are AMD-internal.

> **Internal links — AMD employees only.** The two pages below live on AMD's internal wiki and are
> **not reachable by external contributors.** They are listed so AMD engineers can find them; nothing
> else in this document depends on them.
>
> - **4. CI/CD (Continuous Integration/Delivery)** — runner infrastructure, the GPU co-location
>   model, and the `ROCR_VISIBLE_DEVICES` / `HIP_VISIBLE_DEVICES` isolation variables supplied to
>   test containers. <https://amd.atlassian.net/wiki/spaces/BLTZ/pages/534788847>
> - **CDash** — reading the build/test dashboard that `run-ci.py` submits to, down to individual test
>   results. <https://amd.atlassian.net/wiki/spaces/BLTZ/pages/1615925461>

**External contributors:** the CI container images (`rocm/rocprofiler-private:*`) require
credentials, so a CI lane cannot be reproduced byte-for-byte outside AMD. Everything that determines
*what* CI runs is public and readable in `/.github/workflows/rocprofiler-sdk-*.yml` — the CMake
options, the `ctest` invocation and the per-GPU exclusions are all there — and a local build on
comparable hardware exercises the same tests.

---

## 4a. Customer Workflows — Covered and Not Covered

Sections 1–4 describe the suite by *mechanism*. This section reads the same suite by *what a user
actually does with the profiler*, because that is the axis a coverage gap is felt on. "Covered in
tree" and "covered in CI" are separate columns on purpose: a suite can exist and still never run.

| Customer workflow | In tree | Runs in CI | Notes |
|---|---|---|---|
| `rocprofv3` kernel / HIP / HSA / RCCL-style API tracing | ✅ | ✅ | The deepest area; `tests/rocprofv3/tracing*` plus the library-level tracing dirs |
| Output to CSV / JSON / Perfetto / OTF2 / `rocpd` SQLite | ✅ | ✅ | Each writer has validators; `rocpd-back-compat` covers schema compatibility |
| Counter collection, incl. multi-pass application replay | ✅ | ✅ | `counter-collection*`, `kernel-replay*`, `tracing-plus-counter-collection` |
| Attach to an already-running process | ✅ | ✅ | `tests/rocprofv3/attachment/`, `tests/rocattach/` |
| A tool that configures *after* the runtime is already up | ✅ | ✅ | `anytime-tool-config`, `late-start-tracing`, `multi-tool-test` |
| Several tools loaded in one process | ✅ | ✅ | `multi-tool-test`, `duplicate-sdk-initialization` |
| Direct SDK use as a library (public API consumer) | ✅ | ✅ | `samples/` + `tests/c-tool/` for the C ABI; smoke-level, see §2 |
| OpenMP (OMPT) applications | ✅ | ✅ | `openmp-tools`, `rocprofv3/ompt`, `ompt-coexist` |
| MPI multi-rank jobs | ✅ | ⚠️ | `mpi-ranks` self-disables when MPI is absent from the build image |
| rocDecode / rocJPEG / rocSHMEM consumers | ✅ | ⚠️ | Each self-disables on a missing `find_package` — see §2's optional-dependency warning |
| Thread trace / ATT | ✅ | ⚠️ | `advanced-thread-trace` is gated on `attdecoder_FOUND` |
| PC sampling | ✅ | ✅ | The tests set the beta flag themselves and the CMake gate admits both runner archs; stochastic is gfx94X/gfx95X/gfx1250, so mi325 only (§4) |
| Multi-GPU collection | ✅ | ⚠️ | Enabled suites exist (`kernel-replay-multi-agent`, `async-copy-peer-tracing`, `counter-collection-per-agent`) and self-`SKIP` below two devices; whether a runner exposes two is set outside this repo, so a green run does not confirm it ran (§2) |
| Performance / overhead regression | ✅ | ❌ | `benchmark/` is manual; the `perf-nightly` ctests are behind an option no workflow sets (§3) |
| PyTorch / kineto as the profiling client | ⚠️ | ⚠️ | `tests/lib/python/torchesque/kinetoesque/` is a **mock** framework that reproduces the load pattern (a framework submodule `ctypes`-loading an SDK tool). It does not test real PyTorch, and nothing in this repo depends on torch |
| `rocprofiler-systems` / other ROCm tools as downstream consumers | ❌ | ❌ | Not represented here at all; those repos own their own integration coverage |
| Windows (native) | ❌ | ❌ | Unsupported component-wide |
| WSL | ✅ | ❌ | Builds only — `...-wsl.yml` has `RUN_TESTS: "false"` (§4) |

**How to read a ⚠️ or ❌ here.** It is a statement about *this* repository's automated suite, not a
claim that the workflow is broken or unsupported. Several of these are covered by other teams, by
release validation, or by manual qualification. The rows that are genuinely owed an owner and a
tracking issue are carried in §8.

---

## 5. Writing a Test

**Decide the layer first.**

- **Hardware-independent** (parser, evaluator, data structure, serialization) → a **GoogleTest unit
  test** next to the code, in the module's `tests/` directory, registered with
  `rocprofiler_add_unit_test`.
- **Only observable on-device** (a trace domain, counter, CLI feature, output format) → an
  **integration test** under `tests/`:
  1. Add or reuse a workload in `tests/bin/`.
  2. Register an execute+validate pair (`rocprofiler_add_integration_execute_test` +
     `rocprofiler_add_integration_validate_test`).
  3. Write `validate.py` (`test_*` functions) + `conftest.py` + `pytest.ini`, parsing output with the
     readers in `tests/pytest-packages/pytest_utils/`.

**Sufficient coverage by change type:**

| Change | Expected validation |
|---|---|
| New counter/metric | Unit test for its expression/AST **and** an integration test proving a plausible on-device value |
| New trace domain / API interception | Integration test asserting the expected records appear |
| New `rocprofv3` / `rocpd` feature | End-to-end test through the CLI under `tests/rocprofv3/` (§2a), not a tool-preload test |
| New public API | Integration validator for output correctness, plus a sample that consumes it (smoke-level, self-checking); keep `tests/c-tool/` green for the C-ABI/version contract |
| Bug fix | Regression test that fails without the fix |
| Performance-sensitive path | Run the relevant `benchmark/` workload before/after |
| New GPU/OS support | Validate on that config; update §4's config list |

Give every integration test a `LABEL` and a realistic `TIMEOUT`; tag known-flaky cases `UNSTABLE`
rather than letting them fail intermittently.

**Local workflow.** The source directory is **`projects/rocprofiler-sdk/`**, not the monorepo root —
configuring from the root picks up a different project. `-S` is given explicitly below so the source
directory is never inferred from the working directory; the paths shown are relative, so **run these
from the monorepo root** (or substitute absolute paths):

```bash
cmake -S projects/rocprofiler-sdk -B build \
      -DROCPROFILER_BUILD_CI=ON -DROCPROFILER_ENABLE_CLANG_TIDY=ON
cmake --build build --target all -j
ctest --test-dir build --output-on-failure        # -L unittests / -L integration-tests to filter
```

`ROCPROFILER_BUILD_CI=ON` forces tests + samples + `-Werror` on. (Note: if you first configured with
it OFF, turning it ON later does not retroactively enable tests/samples — set them explicitly or start
fresh.) Other knobs in `cmake/rocprofiler_options.cmake`:
`ROCPROFILER_MEMCHECK=<Address|Thread|Undefined|Leak>` (sanitizer build; opt out per test with
`DISABLED_MEMCHECKS`), `ROCPROFILER_BUILD_CODECOV=ON`, `ROCPROFILER_DISABLE_UNSTABLE_CTESTS=ON`
(default, skips `UNSTABLE` tests). Separately, `ROCPROFILER_BUILD_INTEGRATION_TESTS=OFF` (a
non-standard cache variable set in the top-level `CMakeLists.txt`, defaulting to
`ROCPROFILER_BUILD_TESTS`) builds/installs only the unit tests — the closest thing to a GPU-free
build.

See [**CONTRIBUTING.md → "Testing Guidelines"**](./CONTRIBUTING.md#testing-guidelines) for the
canonical instructions.

---

## 6. Coverage

Measured with **gcovr** (not lcov, not a hosted service). Enable with `ROCPROFILER_BUILD_CODECOV=ON`;
`source/scripts/run-ci.py --coverage {all,tests,samples}` generates the reports (needs `gcovr` and a
matching `gcov-<ver>`), honoring `codecov_exclude` lists. The `...-code_coverage.yml` workflow builds
on mi325/ubuntu-22.04, caches coverage keyed on the base SHA so a PR is diffed against its base, and
posts a PR comment. Its one gating step ("Verify Test Labels") asserts that every test is classified,
and it does so with regexes rather than a whitelist: `ctest -N -LE 'samples|tests'` must report
`Total Tests: 0`, so every test needs at least one label whose text *contains* `samples` or `tests`;
then `-L samples` and `-L tests` must partition the suite exactly (`NUM_ALL == NUM_SAMPLE +
NUM_TEST`), which is what catches overlap. Because the match is a substring, a label like
`unit-tests` satisfies the gate without being one of the three intended names (§1) — the check
enforces that a test is classified, not that it is classified consistently. Tests opt out with
`DISABLED_CODECOV`.

**Code coverage ≠ test coverage.** Code coverage is lines executed (700/1000 → 70%); test coverage is
scenarios exercised (arch families, trace domains, output formats, multi-GPU, attach-vs-launch).
Because device paths are invisible to host-side gcovr, this component can show high code coverage while
on-device test coverage is incomplete. Measured on Linux only (Windows unsupported).

---

## 7. Sanitizers

Selected with `-DROCPROFILER_MEMCHECK=<type>` (`cmake/rocprofiler_memcheck.cmake`):
**AddressSanitizer** (host memory errors), **ThreadSanitizer** (races — high value for an in-process
interposer in multithreaded apps), **LeakSanitizer**, **UndefinedBehaviorSanitizer**. The runtime is
`LD_PRELOAD`ed into tests (translated to `ROCPROF_PRELOAD` for rocprofv3 tests); suppression files and
`setup-sanitizer-env.sh` live in `source/scripts/`. As in §5, run from the monorepo root:

```bash
cmake -S projects/rocprofiler-sdk -B build-tsan \
      -DROCPROFILER_BUILD_CI=ON -DROCPROFILER_MEMCHECK=ThreadSanitizer
source projects/rocprofiler-sdk/source/scripts/setup-sanitizer-env.sh
cmake --build build-tsan --target all -j && ctest --test-dir build-tsan --output-on-failure
```

**In CI:** the `sanitizers` job runs on the nightly schedule or manual dispatch only — **never on a
PR** — as four lanes (ASan, TSan, LSan, UBSan) on an mi325 sandbox runner. Tests opt out with
`DISABLED_MEMCHECKS`.

**MSan is not usable here, despite appearances.** `run-ci.py --memcheck` lists `MemorySanitizer`
among its choices, but `ROCPROFILER_MEMCHECK_TYPES` in `cmake/rocprofiler_memcheck.cmake` does not
include it, so the value is rejected at configure time. Treat MSan as unimplemented rather than
merely unscheduled. Device-side memory errors beyond what a host sanitizer surfaces are likewise not
covered by any lane.

---

## 8. Known Gaps / Maturity

Each row below needs a named owner and a tracking issue before this table is actionable rather than
merely honest; that assignment is outstanding and is itself the first gap.

| Gap | Impact | Mitigation today |
|---|---|---|
| **CI retries mask flakes rather than reporting them.** Every lane passes `--repeat-until-pass 2` to `run-ci.py`, and the install/package retests use `ctest --repeat until-pass:2`. A test that fails once and passes on retry is reported green, and nothing records that it needed the retry | High | None. This buys lane stability at the cost of flake *visibility* — the two are in direct tension and the current setting chooses stability |
| Flaky *detection* is not an automated gate | Medium | `run-ci.py` also exposes `--repeat-until-fail` / `--repeat-after-timeout`, and CONTRIBUTING documents `ctest --repeat until-fail:<N>`, but no lane uses the fail-seeking forms — only the pass-seeking one above |
| `UNSTABLE` tests lack a per-case owner+ticket+expiry; nothing reports what is quarantined | Medium | `ROCPROFILER_DISABLE_UNSTABLE_CTESTS=ON` (default) keeps them out of gating |
| No performance-regression gate actually running at any cadence, and no shared per-arch baseline | Medium | The `perf-nightly` ctests (§3.2) implement real thresholds but are behind `ROCPROFILER_BUILD_NIGHTLY_PERF_CTESTS=OFF` and no workflow sets it; `benchmark/` comparison is manual. **Closing this is a workflow change, not new test code** |
| Test execution is confined to two architectures — gfx94X and gfx120X — while `GPU_TARGETS` compiles eleven | High | Build coverage for all; execution only where a runner exists. The navi3 and navi4 rows of `core-deb` are commented out, though navi4 does run via the SLES 15.6 RPM row (§4) |
| Stochastic PC sampling is exercised on the mi325 lanes only | Low | Host-trap PC sampling runs on both executing archs; the stochastic CMake gate is gfx94X/gfx95X/gfx1250, so the gfx120X/SLES lane disables it (§4). A dead `Enable PC Sampling` workflow step still targets mi200/mi300a and should be removed or re-conditioned |
| Multi-GPU coverage cannot be confirmed from a green run | Medium | The enabled suites self-`SKIP` below two devices, and a skip reports green. Runner device count is set by the runner's GPU-isolation env file, outside this repo, so the only evidence is the ctest `SKIP` lines (§2) |
| WSL is built but never exercised | Medium | `...-wsl.yml` has `RUN_TESTS: "false"`; the job warns that it checked compilation only |
| Fork PRs skip build/unit/integration entirely | High if unnoticed | Reviewer runs the suite from a main-repo branch |
| Doc-only PRs run no SDK lane at all (`**/*.md` is excluded from every path filter) | Low | Intentional, but it means an all-green doc PR is not evidence of anything |
| Sanitizers on schedule/dispatch only, not per-PR; MSan not implemented | Medium | Nightly ASan/TSan/LSan/UBSan lanes (§7) |
| No C++ static analysis on PRs (CodeQL's `cpp` language is commented out, leaving python+actions) | Medium | clang-tidy, but in **one** lane only — `--linter clang-tidy` is passed by the `core-deb` mi325/ubuntu-22.04 row alone; the three RPM rows pass empty `ci-flags` and the sanitizer lanes pass none. Otherwise code review |
| Several suites silently self-disable on a missing optional dependency | Medium | Documented in §2; check the configure log, not the ctest summary |
| Device paths invisible to host-side gcovr | Medium | Integration tests validate device paths |

A flaky test tagged `UNSTABLE` is a temporary quarantine, not a final state — it should have an owner
and a tracking bug and be re-enabled once fixed. Note the interaction between the first two rows:
because the lanes already retry until pass, a newly flaky test is unlikely to announce itself at all,
so quarantine tends to be entered deliberately rather than triggered by an observation.

---

## Review Cadence

Review this document when: a major architectural change lands (especially anything changing what is
testable without a GPU); a new test pattern or CI lane is introduced, or a lane changes what it gates;
a regression escapes to a downstream consumer or to release; before a major release, alongside the
known-gap review. At minimum, revisit §8 quarterly — the strategy is working if that table shrinks.
