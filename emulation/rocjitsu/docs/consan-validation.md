# ConSan validation

Use the [ConSan guide](consan.md) to choose a profile and qualify an original
workload through preparation, instrumented execution, capture, and replay.
Record the result of each stage so that a missing probe, a failed launch, and
an incomplete analysis remain distinguishable.

## Target qualification

Use a build from the checkout under test. Enable `BUILD_TESTING` and all three
ConSan components for the full gate (`RJ_BUILD_CONSAN_COMPILER`,
`RJ_BUILD_CONSAN_RUNTIME`, and `RJ_BUILD_CONSAN_ANALYZER`). Follow the
[build instructions](building.md) for the AMD device toolchain and keep the
matching ROCr runtime active when running the fixtures. Run the commands
below from the repository root.

| Suite | What the run checks |
| --- | --- |
| Host contract tests | Contract and capture round trips, image and entry ownership, malformed inputs, and shared encoding. The `consan_contract_test` executable links the shared contract independently of the compiler, runtime, and analyzer. |
| Required ConSan gate | Host, compiler, runtime and analyzer tests, plus simulator runs with instrumented dispatches. The gate checks required simulator and physical test registrations, runs the nonphysical selection, and checks the JUnit results for missing or skipped required tests. |
| Physical GPU fixtures | End-to-end dispatch and replay on a matching HSA agent. The physical tests use the per-target resource lock and skip with code 77 when the matching agent is unavailable. |
| Selected application fixtures | `ConSanTargetApplicationSim.<target>.wave<wave>` checks baseline output, selected trace transport, LDS observations, and independent replay for each registered target/wave mode on the simulator. |
| Toy Llama prefill | A pinned framework workload validates its numerical oracle and selected trace and LDS evidence on the simulator. See [the prefill fixture](#toy-llama-prefill-integration). |

The host contract test can run on its own.

```bash
cmake --build emulation/rocjitsu/build --target consan_contract_test
emulation/rocjitsu/build/tests/consan_contract_test
```

For the full gate, build all test dependencies before running the
[required-coverage driver](../tests/code/consan/run_required.py) used by the
[Release and GCC UBSan lanes](../../../.github/workflows/rocjitsu-corpus-tests.yml).

```bash
python3 emulation/rocjitsu/tests/code/consan/run_required.py \
  --build emulation/rocjitsu/build \
  --output emulation/rocjitsu/build/Testing/ConSanRequired --jobs 4
```

Keep `registrations.json`, `selection.json`, and `results.xml` from the
driver's output directory, along with the run artifacts under `Testing/ConSan`.
The [CTest registrations](../tests/patch/consan/CMakeLists.txt) define the
individual target, wave, and profile combinations. This command selects the
registered race and disjoint cases for a physical gfx1100 wave64 agent.

```bash
ctest --test-dir emulation/rocjitsu/build/tests/patch/consan -L physical-gpu \
  -R '^ConSanPhysicalE2E\.gfx1100\.wave64\.named-assembly\.(race|disjoint)$' \
  --output-on-failure --no-tests=error
```

Record the target, wave mode, profile, execution environment, and observed
case result. A registered physical case has hardware evidence only when it
executes on the matching agent. The required gate records physical registration
checks and simulator results.

## Workload integration

Start with a defined-behavior kernel and a numerical or output oracle. Keep the
original image's identity, exact entry, actual launch dimensions, and the
preparation disposition. Confirm that the expected probes ran, then replay a
closed capture. Record the revision, SDK and workload versions, first blocking
stage when applicable, and coverage or recorder loss. Use an existing
known-racy or disjoint fixture as a detector control while qualifying the
application.

| Workload | Validation entry point |
| --- | --- |
| IREE | The pinned [toy Llama prefill fixture](#toy-llama-prefill-integration) exercises both execution trace and LDS analysis. |
| Tensile | The [Tensile integration stack](https://github.com/ROCm/rocm-systems/stack/17949) is work in progress. Its proposed gfx1250 FP32 GEMM fixture exercises execution trace and closed replay. LDS diagnosis requires its own workload evidence. |
| Triton | The checked-in [Triton-generated assembly fixtures](../tests/kernels/CMakeLists.txt) provide exact gfx942 and gfx950 inputs for static preparation checks. For application validation, capture the code object loaded by the JIT, record the actual dispatch, and check replay for that same image. |
| Corpus workloads | The [corpus runner](../tests/corpus/run-corpus-tests.sh) supplies representative workload inputs. Validate a chosen case with its own ConSan preparation, capture, and replay. Keep corpus simulator race-detector results attributed to the simulator plugin. |

To check preparation for one Triton-generated fixture, use the regular build
and a fresh preparation directory.

```bash
cmake --build emulation/rocjitsu/build \
  --target kernel_triton_cdna4_matmul_dynamic_32x32x64
emulation/rocjitsu/build/tools/rj_consan_prepare \
  emulation/rocjitsu/build/kernels/triton_cdna4_matmul_dynamic_32x32x64.hsaco \
  gfx950 new-triton-artifact-directory
```

Inspect the entry disposition and reason in `preparation.json`. This fixture
declares kernarg preload, which the current selected-entry ABI rejects. The
best-effort CLI can succeed with a blocked entry and a native-only output. A
static run records that admission result. Closing the workload validation
requires an instrumented execution with the original launch ABI and independent
replay.

## Toy Llama prefill integration

The Release CI lane runs one bounded toy Llama TP1 prefill through the
production ConSan plugin. It reuses the three-layer model, fixed weights,
tokens, and numerical oracle from
[`iree-test-suites` at `08a7187a`](https://github.com/iree-org/iree-test-suites/tree/08a7187a92d6496e50c7f2f7fb0251711990ed09/sharktank_models/llama3.1).
The model inputs stay upstream; they are not generated or downloaded while the
application is running.

The [integration driver](../tests/patch/consan/consan_iree_prefill_e2e.py) compiles
the model once and uses ROCr's existing `LOADER_OPTIONS_APPEND=-dump-code`
option during the original baseline to save its model and native helper code
objects in a private shared fixture. CI then runs two separately reported tests:
execution trace for the original two entries, and LDS analysis for
`prefill_bs1$async_dispatch_3_matmul_Dx128x256_f16xf16xf32`. Both tests reuse the
same compiled VMFB and numerical baseline, validate the fixture's owning build,
tool hashes and input hashes, and check complete logits and capture finalization.
Each test copies original inputs into its own private case directory. Its fresh
analyzer replay hides only that case's inputs and prepared artifact, preserving
the shared fixture and sibling test. The LDS CI step depends on successful setup,
so it still runs when the trace test fails.

The trace requires 9 selected executions producing 99 entry/exit rows, with
2 selected and 53 native-uncovered entries. Its result retains
`lds_analysis: not_performed`. The additional LDS result must report
`lds_analysis: performed`, six selected matmul executions with valid
observations and barrier-ordered pairs in each, application completion evidence,
and no rejected records or integrity events. The 54 other model entries remain
native-uncovered in this LDS run. The LDS case uses `--sampling-preset=max` to
include every admitted workgroup and starting cell within recorder limits.
Each execution retains 4,608 observations (72 physical dual-range sites, four
base groups and eight waves) and reports 576 address-group losses. Those losses
keep `coverage_complete` false. The checks establish analysis of the selected
observations on the simulator.

The LDS test also runs an all-image subcase through the coordinator with
`--sampling-preset=max` so its oracle covers every admitted workgroup and
starting cell. It attempts all 55 model kernels and all 13 helper-image entries,
classifies 1 entry as instrumented, 60 as `no_probes_needed`, and 7 as
blocked, and executes the resulting
selected/native catalog against the same VMFB and numerical baseline. The
aggregate requires performed LDS analysis and observed memory evidence. Ordered
composition retains the earlier `dispatch_2_matmul_Dx256x256` entry, with four
executions retaining 9,216 observations and reporting 1,152 address-group losses
each; the later separately tested matmul cannot fit the combined branch range
and remains native with that explicit reason. All actual coverage gaps remain
visible rather than being called full-model coverage. A fresh index analyzer
must reproduce the result after original images, prepared images, and the runtime
catalog are hidden. The index and capture files own this replay.

After both independent tests succeed, their combined result writes `coverage-report.json` and
`coverage-report.txt` beside `result.json`, and prints the text report. The
report keeps the trace control, pinned LDS control, and automatic all-image
execution separate. Each case saves its own capture summaries and preparation
reports; aggregation merges those scopes without replacing the sibling evidence.
A failed case remains independently visible and cannot produce a success report.
Entry inventory, requested preparation, excluded entries,
instrumented entries, and captured dispatches are different counts. Native
entry dispatch counts remain unknown because these captures only record selected
executions; a native entry in the inventory is not evidence that it ran.

Preparation exclusions retain each entry's first reason. They describe a
best-effort native outcome rather than a count of compiler process failures.
The report also separates static LDS access and barrier probe sites from dynamic
observations, and records race/collision findings alongside loss and coverage.
`lost_occurrences` already includes address-group loss, so those counters are
not added as independent losses. No observed findings with incomplete coverage
does not establish race freedom. LDS entry/exit callbacks are not counted from
the access-site facts, which do not carry those boundary mappings.

The saved-result command reads the combined `result.json` from the fixture
root. It requires both control analyses (`analysis` and `lds_analysis`).
Older combined results without `all_images_analysis` still show both controls
and mark the all-image run unavailable (`runs.all_images` is `null` in JSON).

```bash
python emulation/rocjitsu/tests/patch/consan/consan_prefill_report.py \
  --result /path/to/toy-llama-run/result.json --output /path/to/report
```

The command formats saved analyzer output without recompiling or running the
application or analyzer. It reports unavailable preparation and static-site
counts as unknown. The text report shows completed and expected trace rows
alongside entry and exit event counts.

The test uses the checkout's own build and pinned ROCm SDK, Python 3.12, and a
separate environment with IREE compiler/runtime `3.13.0rc20261006`, NumPy, and
pytest. The exact wheel pins and hashes are in the
[CI workflow](https://github.com/ROCm/rocm-systems/blob/develop/.github/workflows/rocjitsu-corpus-tests.yml). The shared
setup and two tests run as separate Release steps rather than being repeated by
full CTest and required-ConSan selection. Each application uses four simulator
CPU threads. A 60-second command budget covers compilation, baseline, and both
cases. Setup records elapsed command time. The first case reserves half the
remaining time for its sibling, and the second may reclaim unused time.
Command deadlines round down to milliseconds and include TERM grace. Each case
saves its actual elapsed command time and success or failure independently.
When the first case overruns during shutdown or supervisor cleanup, its charge
is capped at its allocation so the second can still run. Fixture consumers
must run sequentially. Environment installation/download time is separate.

After building the ConSan tools and test dependencies, run from the repository
root with the pinned upstream checkout available:

```bash
/path/to/prefill-venv/bin/python \
  emulation/rocjitsu/tests/patch/consan/consan_iree_prefill_e2e.py \
  --source emulation/rocjitsu --build emulation/rocjitsu/build \
  --suite /path/to/iree-test-suites/sharktank_models/llama3.1 \
  --root emulation/rocjitsu/build/Testing/ConSanPrefill \
  --cpu-thread-budget 4 --timeout 60
```

The default `--case all` performs setup once, attempts both cases even if the
first fails, writes each case's `result.json`, then reports the combined result.
For independent invocations, use `--case setup --fixture /new/private/fixture`,
then `--case trace --fixture /new/private/fixture` and
`--case lds --fixture /new/private/fixture` with the same source/build, thread and
budget arguments. Setup publishes `fixture.json` only after compilation and the
baseline pass. Trace and LDS keep separate `commands.json`, captures, prepared
artifacts, replay results, and failure diagnostics under `trace/` and `lds/`.
The automatic all-image artifacts and capture index stay under `lds/all-images/`;
their replay shares the LDS case's budget and does not run as part of trace.
Neither case silently treats missing or failed setup as a passing test.

## Reproduce a prototype campaign

Use the [fault-injection validation workflow](fault-injection.md#compare-with-prototype-validation)
when the relevant mutation recipe is available. Preserve the workload,
mutation intent, and original oracle, and resolve the site in the current
binary. Record preparation, execution reach, and detection for each matched
case. Keep blocked or skipped trials and their reasons with the result.
