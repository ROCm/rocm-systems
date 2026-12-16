# ConSan

ConSan detects observed concurrency conflicts in compiled AMDGPU kernels.
It inserts probes into the native code object and diagnoses saved observations
after the application runs. It works through a ROCr HSA tools plugin in
supported simulator and physical-GPU configurations.

[Reference](consan-reference.md) · [Validation](consan-validation.md) ·
[Maintainer guide](consan-internals.md)

## What ConSan observes

Local Data Share (LDS) is shared by the waves in a workgroup. ConSan checks
overlapping LDS byte ranges accessed by different waves and same-instruction
collisions between lanes of an ordinary store. An admitted barrier or
publication sequence can establish ordering. Missing or contradictory
synchronization evidence can leave a pair unresolved. LDS instances in
different workgroups or dispatches are independent.

ConSan has two preparation profiles.

| Profile | Probes and result |
| --- | --- |
| LDS (default) | Records admitted LDS accesses and synchronization evidence. Offline diagnosis reports conflicts, store collisions, and coverage. |
| Execution trace | Records entry and exit for selected dispatches. Replay verifies transport and execution attribution. The report has `lds_analysis: not_performed`. |

The [simulator race detector](race-detector.md) observes events inside the
emulator. [Waitcheck](waitcheck/README.md) analyzes wait hazards in compiled
code statically. ConSan derives its results from native ISA probes and saved
execution evidence.

## Design

Preparation can qualify and rewrite a whole code object ahead of time. At
runtime the plugin checks the exact original image and supplies launch-time
bindings. The offline analyzer can then interpret the capture in another
process without the original application, code object, or live HSA state.
Recording is bounded, so sampling and loss can reduce which accesses and
synchronization events are available for diagnosis. Instrumentation can also
change execution timing.

### Software architecture

```text
Original code object + target + entry selection + options
                         |
                         v
              +----------------------+
              | Offline preparation  |  rj_consan_prepare + shared DBI
              +----------------------+
                         | prepared.hsaco + facts.bin
                         v
              +----------------------+
              | Execute and capture  |  libhsa_consan.so + GPU probes
              +----------------------+
                         | closed capture with static and dynamic evidence
                         v
              +----------------------+
              | Offline diagnosis    |  rj_consan_analyze
              +----------------------+
                         |
                         v
                Findings + coverage
```

| Stage | What establishes success for the selected entry |
| --- | --- |
| Preparation | `preparation.json` marks the entry `instrumented`. The artifact binds the original image identity, selection, and facts used to interpret the probes. |
| Execution | The plugin matches the original image and selection, loads the replacement, and binds the dispatch. Completion and visibility permit an owning host snapshot. The selected dispatch appears in a closed capture. |
| Diagnosis | The analyzer validates the closed capture and attributes observations to the original entry, instruction, and execution. It reports findings and coverage for that scope. |

Controlled mode requires explicit finish. Application mode uses private
completion signals for admitted null-completion dispatches and can finish on
the final tracked HSA shutdown. See the
[runtime profiles](consan-reference.md#execution-and-capture) for admission
and lifecycle details.

## How to use

This walkthrough runs the controlled gfx1250 wave32
[`native-1.hsaco` fixture](../tests/patch/consan/fixtures/native_lds.s) in the
rocjitsu simulator. The [HSA runner](../tests/patch/consan/consan_hsa_runner.cpp)
supplies its kernargs and launches 64 threads in one workgroup.

```text
Wave 0, lane 0:  write LDS bytes [0, 4)
Wave 1, lane 0:  read  LDS bytes [0, 4)
```

The kernel has no workgroup synchronization between those accesses. The
observation pair is the oracle for the race case. Use the disjoint-access
control below for a defined-behavior check.

### Build and setup

Follow [building.md](building.md) and activate the checkout's ROCm SDK
environment. This simulator path needs the HSA runtime and AMDGPU assembler
and linker. Building callable probes also needs `amdclang++` and
`clang-offload-bundler`.

From the repository root, configure the three ConSan components and the test
runner. Preserve your build's configured compiler and SDK settings.

```bash
consan_source="$PWD/emulation/rocjitsu"
consan_build="$consan_source/build"
cmake -S "$consan_source" -B "$consan_build" \
  -DBUILD_TESTING=ON \
  -DRJ_BUILD_CONSAN_COMPILER=ON \
  -DRJ_BUILD_CONSAN_RUNTIME=ON \
  -DRJ_BUILD_CONSAN_ANALYZER=ON
cmake --build "$consan_build" --parallel 4
```

```bash
consan_prepare="$consan_build/tools/rj_consan_prepare"
consan_analyze="$consan_build/tools/rj_consan_analyze"
consan_launcher="$consan_build/tools/rocjitsu/rocjitsu"
consan_runner="$consan_build/tests/patch/consan/consan_hsa_runner"
consan_plugin="$consan_build/lib/rocjitsu/src/rocjitsu/hooks/consan/libhsa_consan.so"
consan_original="$consan_build/tests/patch/consan/fixtures/targets/gfx1250/wave32/native-1.hsaco"
consan_config="$consan_source/configs/gfx1250_mi455x.json"
consan_example=$(mktemp -d "${TMPDIR:-/tmp}/consan-example.XXXXXX")

unset RJ_CONSAN_APPLICATION_PROFILE RJ_CONSAN_APPLICATION_CATALOG RJ_CONSAN_NATIVE_IMAGES
export HSA_TOOLS_LIB="$consan_plugin"
export RJ_CONSAN_PLUGIN_PATH="$consan_plugin"
export RJ_CONSAN_ARTIFACT_DIR="$consan_example/artifact"
export RJ_CONSAN_CAPTURE_PATH="$consan_example/capture.bin"
```

### 1. Offline preparation

```bash
unset RJ_CONSAN_SELECTION_PROFILE
consan_preparation=$("$consan_prepare" \
  "$consan_original" gfx1250 "$RJ_CONSAN_ARTIFACT_DIR" \
  --entry lds_producer_consumer --require-all --sampling-preset=max) &&
test -f "$RJ_CONSAN_ARTIFACT_DIR/ready" &&
RJ_CONSAN_SELECTION_PROFILE=$(printf '%s\n' "$consan_preparation" | \
  sed -n 's/^selection_profile=//p') &&
test "${#RJ_CONSAN_SELECTION_PROFILE}" -eq 64 &&
export RJ_CONSAN_SELECTION_PROFILE
```

The artifact directory must be new. Confirm `instrumented` in its
`preparation.json` before continuing. This example uses
[`max`](consan-reference.md#sampling-presets) to select every admitted
workgroup and starting cell within the recorder limits. Prepare records the
original write and read instruction locations in the artifact facts.

### 2. Execution and capture

```bash
"$consan_launcher" --config "$consan_config" -- \
  "$consan_runner" "$consan_original" lds_producer_consumer 1 observe \
  --target gfx1250 --wave-size 32 --threads 64
```

The runner loads the original image, and the plugin loads the matching
replacement. The captured observations identify the two waves and their
overlapping byte ranges. The runner calls `rj_consan_finish()` before
teardown. A successful run publishes a new file at `RJ_CONSAN_CAPTURE_PATH`.

### 3. Offline diagnosis

```bash
"$consan_analyze" "$RJ_CONSAN_CAPTURE_PATH" --examples 1
```

The analyzer joins the two observations to their original instruction
locations. These fields appear in the report.

```json
{
  "verdict": "findings",
  "target": 1250,
  "wave_size": 32,
  "cross_wave_pairs": 1,
  "ordered_pairs": 0,
  "collision_groups": 0,
  "coverage_complete": true
}
```

Use the existing CTest pair to run the race case and the defined-behavior
disjoint-access control. The driver checks the selected execution, report,
and expected outcome for each case.

```bash
ctest --test-dir "$consan_build/tests/patch/consan" --no-tests=error \
  --output-on-failure -R '^ConSanSimE2E\.gfx1250\.wave32\.named-assembly\.(race|disjoint)$'
```

## Reading results

| Evidence | What it means |
| --- | --- |
| `instrumented`, `no_probes_needed`, `blocked` | Preparation classified the requested entry. A native-only prepare can still return success. A no-probes-needed entry has a compiler proof for its LDS scope. |
| `transport_complete` | An execution-trace capture accounts for the expected entry/exit observations in its selected scope. |
| `lds_analysis: performed` | At least one selected LDS execution was analyzed. A completed dispatch that masked off all LDS accesses can still have no observations. |
| `coverage_complete` | The result accounts for the captured selected executions under the recorded analysis scope and premises. Inspect sampling, loss, and unresolved ordering. Default Likely Group-FLAT conclusions can depend on recorded address-space assumptions. |
| `provided_entry_coverage_complete` | The wider LDS check also requires observed execution for every selected entry and a no-probes-needed proof for every native entry in the supplied images. |
| Findings | Conflicts and collisions supported by retained evidence. Ordered and unresolved pairs are reported separately. Zero findings is a result about this run's retained evidence. |

The analyzer normally exits 0 when it writes a report. Use
`--fail-on-findings` to make reported conflicts or collisions fail the
command and `--require-complete` to require the profile's coverage check.
See the [result and coverage reference](consan-reference.md#bounded-recording-and-coverage).

## Target coverage and limits

Both profiles have entry points for these concrete target and wave modes.
Instruction, ABI, and launch admission still apply to each selected entry.

| Target | Wave sizes |
| --- | --- |
| `gfx942`, `gfx950` | 64 |
| `gfx1100`, `gfx1201` | 32, 64 |
| `gfx1250` | 32 |

Selected entries require nonempty kernargs, zero kernarg preload, and zero
private segment. Selected launches use complete 1D workgroups, with up to
16 groups for LDS and 512 for execution trace. Multi-workgroup launches
require an original workgroup-X input. Use concrete target code objects and
matching versions of prepare, runtime, and analyzer. See the reference for
[ABI and launch limits](consan-reference.md#selected-entry-and-launch-admission)
and [artifact and capture compatibility](consan-reference.md#artifact-and-capture-compatibility).

Use the [validation guide](consan-validation.md#target-qualification) to
find simulator, physical-GPU, and application evidence for a target/profile.

## Qualify a workload

Start with one representative kernel in its original application and a
defined-behavior output oracle.

1. Establish the original baseline and record the image SHA256, entry,
   target and wave size, inputs, and actual dispatch dimensions.
2. Prepare that exact image and check the entry disposition.
3. Run with the plugin, check the same output oracle, and verify the expected
   dispatch and probe evidence. For cases intended to reach an LDS access,
   check that the capture retained valid access observations.
4. Replay in a fresh process and record findings, coverage, and loss. With an
   application catalog, retain its index and the owning captures.

Record the first blocking stage. Keep unlisted images, blocked entries, and
selected entries with no observed dispatch visible in your results. The
[application reference](consan-reference.md#all-supplied-application-images)
explains multi-image preparation. The [validation guide](consan-validation.md)
covers the shipped test suites and the IREE prefill example.

## Extending ConSan

See the [maintainer guide](consan-internals.md) for the code map,
guest-state preservation, and producer/consumer responsibilities.

## Fault injection

Use a qualified original workload and a recipe that admits the case. The
[fault-injection guide](fault-injection.md#validate-a-mutant-with-consan)
covers fresh preparation of mutants and comparison with prototype results.
