# RocJITsu corpus policy

`gfx1250_b0_a0_semantic_tests.json` selects semantic programs whose instruction
forms have implemented runtime translations. The companion
`gfx1250_b0_a0_semantic_rewrites.json` pins the exact non-negative offline
rewrite count for every selected executable. A zero count qualifies a
deliberate copy-path fix through runtime comparison.

These source-coverage programs are intentionally outside this qualification
until their translations or semantic fixtures are ready:

- `barrier_id_minus1_scc_test`
- `barrier_id_minus2_scc_test`
- `flat_scratch_scalar_hi_test`
- `flat_scratch_scalar_lo_test`
- `flat_scratch_vector_hi_test`
- `flat_scratch_vector_lo_test`
- `fp8_e5m3_pack_test`
- `monitor_sleep_bounded_test`
- `monitor_sleep_unbounded_test`
- `permute_pk16_test`

The offline translator currently rejects those forms as unsupported. They are
not silently accepted or treated as passing translations.

## Offline translation SHA baseline

The `rocjitsu-test-corpus` workflow records the SHA-256 of every successful
gfx1250 B0-to-A0 input and translated output after the release-lane corpus
tests succeed. A develop push uploads the canonical manifest as the
`gfx1250-b0-a0-sha-pairs` workflow artifact for 45 days. A manual workflow
dispatch on the `develop` branch also refreshes the baseline when the official
corpus repository and pinned gfx1250 corpus ref are left unchanged. The
manifest includes the fixed translation profile, pinned corpus commit,
input-manifest hash, package-lock hash, ROCm SDK version, and source commit; it
never contains the code objects themselves.

Pull-request runs upload a seven-day candidate manifest without receiving
write access. A separate trusted workflow selects the newest completed,
unexpired artifact from a successful develop push or canonical manual run,
then compares output hashes only when the corpus, input manifest, package lock,
and SDK provenance match. Before using a candidate artifact, the trusted
workflow also requires the expected source workflow path and an exact match to
the current head of a same-repository PR. Changed outputs or incompatible
provenance create or update one non-blocking warning comment on the PR. When a
later run matches, the workflow removes its stale comment.

`record-gfx1250-dbt-sha-pairs.py` runs a bounded, translation-only collection
pass after the corpus tests and validates the resulting manifest. The external
corpus harness does not expose the translated bytes, so keeping collection
separate avoids coupling its interface to this workflow. The preceding
harness run qualifies the included input set under its timeout and memory
policy; the collector repeats the per-object timeout and does not rerun
declared exclusions. It streams each output through a temporary file and
retains only its size and SHA-256. Its `finalize` command requires every pinned
corpus input to have either a successful pair or a matching declared
exclusion, which prevents partial runs from becoming a develop baseline.

## HIP, race, file-limit, and DBT corpus pin

`ROCJITSU_DBT_CORPUS_REF` pins the HIP, race, file-limit, and DBT suites together in
`.github/workflows/rocjitsu-corpus-tests.yml`. Keep it equal to the `corpus_ref`
manual-dispatch default. When advancing the pin, update both references to the
selected merged revision and validate that pair in corpus CI before landing
the systems pin update. Matching references also preserves canonical manual
collection of the gfx1250 translation SHA baseline.

## HIP file-limit matrix

`run-file-limit-tests.sh` is the shared local and CI entry point for the corpus's
18 local/daemon file-limit cases. It builds the HIP client for `gfx950`, uses
`tests/race-detector/race_test_config.json`, and runs CTest under `tini -s` so
detached memory keepers are reaped. Install `tini` on `PATH`, CMake, Ninja, and a
ROCm SDK, then build rocjitsu before invoking the script from its source root:

```sh
ROCM_PATH=/path/to/rocm-sdk \
ROCJITSU_BUILD_DIR="$PWD/build" \
ROCJITSU_CORPUS_DIR=/path/to/rocjitsu-test-corpus \
  bash tests/corpus/run-file-limit-tests.sh
```

Use the corpus revision selected by the shared pin above. CI requires
`corpus/runtime/file-limits/CMakeLists.txt` at the shared pin, including after
a pin rollback. A manual dispatch may compare against an earlier pin that
predates the matrix: if its resolved SHA differs from the shared pin and is
listed in `ROCJITSU_FILE_LIMIT_LEGACY_CORPUS_SHAS`, the step logs a notice with
the SHA and missing path and runs no tests. All other missing-suite cases
fail the file-limit step. The script reads
`RJ_ENABLE_ASAN` and `RJ_ENABLE_TSAN` from the rocjitsu build's `CMakeCache.txt`
to select `address,undefined` or `thread` instrumentation for the HIP client's
host code. For ASan/TSan, it also uses the cached `CMAKE_CXX_COMPILER` as the
HIP compiler so the client's sanitizer runtime matches the launcher's preload.
That compiler must be Clang with HIP/AMDGPU support for `gfx950` and the selected
ROCm SDK. Use `RJ_SANITIZER_RUNTIME=AUTO` or `SHARED`; static sanitizer builds
and non-Clang ASan/TSan compilers are rejected before configuring the client.
The runner checks that the cached compiler accepts HIP for `gfx950` with the
selected SDK before configuring the client. Both SDK `amdclang++` and compatible
system Clang builds are supported. The
client's build RPATH includes `$ROCM_PATH/lib` so system Clang can find HIP's
shared libraries. Do not add a different compiler's sanitizer directory to
`LD_LIBRARY_PATH` to work around a runtime mismatch.

Default and UBSan-only builds use an uninstrumented SDK HIP client, matching
CI. Point `ROCJITSU_BUILD_DIR` at a separate matching rocjitsu build to run each
sanitizer configuration. The suite build and CTest logs are retained under
`$ROCJITSU_BUILD_DIR/file-limit-corpus`. Build parallelism uses Ninja's default;
set `CMAKE_BUILD_PARALLEL_LEVEL` to limit it. CTest defaults to four concurrent
tests to bound memory use. Extra arguments go to CTest, for example
`-R local.early -V`.

The client first looks for an installed GoogleTest. When the rocjitsu build's
GoogleTest sources are the release the suite requests, the script passes them
as `FETCHCONTENT_SOURCE_DIR_GOOGLETEST` for the client's FetchContent fallback.
If no installed package is found, the client uses those sources or fetches its
pinned release when matching sources are unavailable.

The script uses its own source tree by default; set `ROCJITSU_SOURCE_DIR` to
override it. It does not check out or update the corpus revision and does not
run the pytest corpus suites.

## Per-test deadlines and near-timeout reporting

`run-corpus-tests.sh` uses `--soft-timeout` for the first pass and
`--hard-timeout` for failed-test retries (30 and 60 seconds by default).
For race cases, it sets `ROCJITSU_RACE_CASE_TIMEOUT` to the same per-test
deadline as the launch wrapper, overriding any inherited value on both
passes. The Release workflow explicitly selects 360 seconds for the first
pass and 600 seconds for retries. `--rerun-timeout` separately bounds each
target's entire retry invocation; a successful retry retains the original CI
failure.

With `--warn-perf`, `run-corpus-tests.sh` warns about passing tests whose
runtime approaches the first-pass per-test deadline. Reporting uses
`--soft-timeout`, including for the race suite.

With `--ubsan`, which the workflow passes for UBSan builds, the simulator suites
omit cases listed in the script's `ubsan_excluded_cases`. Those cases, such as
the 2048x2048 rocBLAS SGEMM, exceed the deadline under UBSan instrumentation.
Uninstrumented lanes still run them.

## gfx1201 simulator exclusions

`fpsan_global_load_tr_gfx12_w64_test` is excluded because its wave64
`global_load_tr` path currently attempts to write a lane outside the gfx1201
simulator wavefront. This is a simulator modeling gap, not a change introduced
by the corpus SDK nightly.

## gfx1250 simulator exclusions

`rocblas_sgemm::square_64x64` is excluded because the pinned ROCm SDK kernel
reads a scalar-memory result after a nonzero KMCNT wait.

## Vulkan compute, texel-buffer, and storage-image CTS

The release configuration runs the corpus's opt-in `vulkan` suite separately on
`gfx1010` (RDNA1), `gfx1030` (RDNA2), `gfx1100` (RDNA3), `gfx1151` (RDNA3.5,
Strix Halo), and `gfx1201` (RDNA4).
It installs Mesa RADV and libdrm in the job container and downloads the pinned
headless Vulkan CTS. Each CI lane runs the base selection of 735 compute and
2,543 texel-buffer cases plus its qualified selection of additional compute and
storage-image cases. Twelve maximum-workgroup/LDS stress cases remain
available for local runs. All five targets run
in the main corpus workflow's release configuration, after the HIP, DBT, and
file-limit corpus steps. Vulkan setup and execution use their own prerequisite
checks, so a Vulkan setup failure cannot suppress that earlier coverage and
Vulkan can still run after a HIP, DBT, or file-limit test failure. Any CI
coverage including the stress cases must use a separate workflow. Graphics draws
and display are out of scope. Per-target unsupported cases recorded in the corpus are
reported as skips; unexpected unsupported results and incomplete logs fail.
Four cases that initialize images through graphics commands are excluded from
the original compute selection and recorded in `corpus/vulkan/excluded-graphics.txt`.

The Vulkan corpus has its own commit pin and checkout so the existing HIP and
DBT corpus, including its translation baseline, retain their current inputs.
For a coordinated corpus change, publish its commit first, then update both
`ROCJITSU_VULKAN_CORPUS_REF` and the `vulkan_corpus_ref` dispatch default.
`ROCJITSU_VULKAN_PREBUILT_REF` selects the published CTS binary for the pinned
corpus. Keep its existing release when only case lists, device IDs, or expected
results change. Update it when the CTS revision or build inputs change.
Manual runs against a different corpus commit or repository use that commit's
release.

For local testing, install Mesa 25.2.8+ and libdrm 2.4.125+, activate a Python
environment, and build CTS once from the corpus checkout:

```sh
cd /path/to/rocjitsu-test-corpus
uv pip install -r corpus/vulkan/requirements.txt
bash scripts/build_vulkan_cts.sh
export ROCJITSU_CORPUS_DIR="$PWD"
export ROCJITSU_BUILD_DIR=/path/to/rocjitsu/build
bash /path/to/rocm-systems/emulation/rocjitsu/tests/corpus/run-vulkan-cts.sh all --case smoke
```

The RocJITsu build should use `CMAKE_BUILD_TYPE=Release`. An explicit
`ROCJITSU_BUILD_DIR` selects its launcher; otherwise the wrapper looks for
`rocjitsu` on `PATH`, then under `emulation/rocjitsu/build`. Set
`ROCJITSU_SOURCE_DIR` to override the source directory used for target configs.
Use `--case ci` to reproduce the release workflow, omit `--case smoke` for
the full target inventory, or use
`--case stress` for just the twelve expensive cases. Replace `all` with one
target to narrow the run. The wrapper bounds pytest to sixteen workers by default
and divides `VULKAN_CTS_CPU_BUDGET` among them through RocJITsu's
`--cpu-thread-budget` option. By default the total budget is the smaller of 64
and the available CPU count, so a host with at least 64 CPUs uses sixteen
processes with four execution threads each. Set
`VULKAN_CTS_WORKERS` and `VULKAN_CTS_CPU_BUDGET` to compare other allocations;
runtime service threads and Mesa compilation are outside this budget.
Each launch uses the shipped target config and passes
`--cpu-thread-budget floor(VULKAN_CTS_CPU_BUDGET / VULKAN_CTS_WORKERS)`.
For example, budget 64 with sixteen workers gives each simulator four execution
threads. Budget three with two workers leaves one execution thread unused.
The wrapper selects the system RADV ICD, avoiding SDK library overrides.
CTS verifies the requested device and driver in each result. Logs
and JUnit reports go to `.pytest-artifacts/vulkan-<target>` in the corpus and
are uploaded even after test failures. Set `VULKAN_CTS_ARTIFACT_ROOT` to a
different repo-local prefix to retain separate configurations and logs when
comparing runs. See the corpus's
`corpus/vulkan/README.md` for dependencies, individual case selection and
existing CTS binary overrides. That guide also documents direct hardware runs;
the corpus adapter has no simulator dependency. Simulator configuration,
thread budgets and launcher selection belong to this wrapper.

## Sanitizer simulator coverage

The Clang and GCC ASan+UBSan lanes run the same target-qualified corpus as the
release lane against a sanitizer-instrumented RocJITsu build. They use longer
per-test timeouts to accommodate the instrumented simulator.

Each case runs through `env` → `setpriv` → the process supervisor → `timeout` →
`rocjitsu` → the optional HIP preload helper → the corpus executable. The
run-wrapper `timeout` owns the per-test deadline and retains command output;
pytest gets 15 seconds of cleanup headroom as a failsafe. Each target's
failed-test rerun also has a 20-minute budget in CI, within the 60-minute
workflow step.

Clang sanitizer runs load HIP at child startup through the corpus-only helper.
This keeps the shared Clang ASan runtime, simulator interposer, and HIP runtime
in loader order without adding corpus-specific policy to the `rocjitsu`
command-line interface. The GCC lane uses its executable-linked ASan runtime
and leaves HIP loading to the corpus executable.

Leak detection is disabled for the sanitizer corpus subprocesses because each
target group mixes HIP-backed and pure simulator cases, while LeakSanitizer's
stop-the-world scan stalls on HIP's multi-gigabyte mappings. The current corpus
wrapper cannot vary that setting per individual case; ASan and UBSan remain
enabled throughout.

## Temporarily disabled gfx1250 integer and memory CTS tests

`gfx1250_skip_tests.json` excludes all 22 integer CTS cases added by
[rocjitsu-test-corpus#41](https://github.com/ROCm/rocjitsu-test-corpus/pull/41)
and all 15 memory CTS cases added by
[rocjitsu-test-corpus#42](https://github.com/ROCm/rocjitsu-test-corpus/pull/42),
including their linked-image coverage checks.

Reason: These tests are really slow and haven't been verified for their usefulness. Someone needs to investigate these before they are enabled
