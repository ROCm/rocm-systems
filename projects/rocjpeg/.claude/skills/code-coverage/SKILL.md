---
name: code-coverage
description: Build instrumented rocJPEG, run ctest, Jenkins jpeg_samples and coverage_extended, and generate LLVM source-based coverage reports.
---

# rocJPEG Code Coverage

Reproduces LLVM source-based host coverage for `librocjpeg.so` by running the installed CTest suite, the Jenkins `jpeg_samples` commands, and the extended tests (debug-logging/HW-CSC CTest reruns, CLI robustness tests, and the C++ sections in `test/coverage_extended/`).

## Numbers to reproduce

Reference run on `ROCm/rocm-systems` `develop` @ `1146dc99` (2026-12-29), AMD Radeon RX 9070 XT (`gfx1201`, Navi 48), ROCm nightly (`/opt/rocm-nightly-test`, `amdclang++` 24.0.0git):

| Profiles | Lines | Functions | Regions | Branches |
|---|--:|--:|--:|--:|
| `ctest_only` | 76.72% (2,616/3,410) | 88.70% (157/177) | 56.81% (2,593/4,564) | 51.04% (1,330/2,606) |
| `jenkins_only` | 48.62% (1,658/3,410) | 67.80% (120/177) | 34.05% (1,554/4,564) | 28.51% (743/2,606) |
| `ctest_plus_jenkins` | 77.10% (2,629/3,410) | 88.70% (157/177) | 57.14% (2,608/4,564) | 51.50% (1,342/2,606) |
| `all` | 89.38% (3,048/3,410) | 98.87% (175/177) | 73.00% (3,333/4,566) | 68.00% (1,772/2,606) |
| `all`, code that can run | 89.54% (3,048/3,404) | 100.00% (175/175) | | |

Targets enforced by `04_report.sh`: **>= 85% lines** (`all`) and **100% functions that can run** (`all`).

### Gain per stage

Percentage points, each stage added on top of the ones above it:

| Stage | Lines | Functions |
|---|--:|--:|
| `ctest` | 76.72 | 88.70 |
| `jenkins` | +0.38 | +0.00 |
| `loglevel` | +5.87 | +2.26 |
| `robustness` | +0.44 | +0.00 |
| `coverage_extended` | +5.98 | +7.91 |

### Gain per C++ section

Each `coverage_extended` section on top of all the other stages. "Only here" is what is lost when just that section is left out. Sections overlap, so the columns do not add up to the stage gain.

| Section | Lines, added alone | Functions, added alone | Lines only here | Functions only here |
|---|--:|--:|--:|--:|
| `commons` | +0.44 (15) | +6.21 (11) | 0.44 (15) | 6.21 (11) |
| `kernel_wrappers` | +0.18 (6) | +0.56 (1) | 0.18 (6) | 0.56 (1) |
| `memory_pool` | +0.18 (6) | +0.00 (0) | 0.06 (2) | 0.00 (0) |
| `vaapi_decoder` | +2.99 (102) | +0.56 (1) | 2.70 (92) | 0.56 (1) |
| `loader` | +0.00 (0) | +0.00 (0) | 0.00 (0) | 0.00 (0) |
| `parser` | +0.91 (31) | +0.00 (0) | 0.91 (31) | 0.00 (0) |
| `decoder` | +1.41 (48) | +0.00 (0) | 1.23 (42) | 0.00 (0) |
| `batch_groups` | +0.18 (6) | +0.56 (1) | 0.18 (6) | 0.56 (1) |

## Prerequisites

- Linux with ROCm (`amdclang++`, `llvm-cov`, `llvm-profdata`, `rocminfo`, HIP, VA-API sysdeps) and a working AMD GPU.
- `cmake`, `python3` (stdlib only), `c++filt`, `curl`.
- `jpeg_samples` (the 7 images of the AMD-internal Jenkins job, or any local directory of baseline JPEGs pointed to by `JPEG_SAMPLES`).
- About 1.6 GB of disk space per `WORK` directory.

## Steps

All scripts live in `.claude/skills/code-coverage/scripts/` and source `env.sh`. Run them from `projects/rocjpeg`:

```bash
export ROCM_PATH=/opt/rocm             # real ROCm install; never modified
export WORK=$HOME/rocjpeg_cov_run1     # use a NEW directory per run
export JPEG_SAMPLES=$HOME/jpeg_samples
S=.claude/skills/code-coverage/scripts

bash $S/00_get_data.sh                 # use JPEG_SAMPLES, or download from JPEG_SAMPLES_URL
bash $S/01_build.sh                    # ROCm symlink overlay + instrumented librocjpeg + coverage_extended
bash $S/02_run_ctest.sh                # installed CTest suite (31 tests)
bash $S/03_run_jenkins.sh              # 10 Jenkins jpegdecode commands (5 formats x {full, crop})
bash $S/03b_run_coverage_extended.sh   # loglevel/HW-CSC ctest, robustness_tests.py, C++ sections
bash $S/04_report.sh                   # merge profiles, generate reports + HTML, check 85%/100% targets
```

What each step does:

0. **Data (`00_get_data.sh`)** — Uses `$JPEG_SAMPLES` if it exists; otherwise downloads the archive from `$JPEG_SAMPLES_URL` (no default: the Jenkins image set is not public).
1. **Build (`01_build.sh`)** — Creates a symlink mirror of `$ROCM_PATH` in `$WORK/rocm` without any existing `rocjpeg` files, builds `rocjpeg` in `Debug` with `-O0 -g -Xarch_host -fprofile-instr-generate -Xarch_host -fcoverage-mapping` for `$GPU_ARCH`, installs into `$WORK/rocm`, and builds `test/coverage_extended/` against it.
2. **CTest (`02_run_ctest.sh`)** — Configures and runs the installed `$WORK/rocm/share/rocjpeg/test` suite with `-DENABLE_EXTENDED_TESTS=ON`.
3. **Jenkins (`03_run_jenkins.sh`)** — Runs the 10 `jpegdecode -i $JPEG_SAMPLES` commands from `rocjpeg/common.groovy` (every output format, with and without `-crop 0,0,100,100`).
3b. **Extended (`03b_run_coverage_extended.sh`)** — Runs three stages:
    - `loglevel`: reruns CTest with `ROCJPEG_LOG_LEVEL=4`, `ROCJPEG_ENABLE_VCN_HW_CSC=1`, and both.
    - `robustness`: runs `test/coverage_extended/robustness_tests.py` (`crop`, `malformed`, `env` — 409 checks).
    - `coverage_extended`: runs the 8 C++ sections in `test/coverage_extended/`, each in its own process (`commons`, `kernel_wrappers`, `memory_pool`, `vaapi_decoder`, `loader`, `parser`, `decoder`, `batch_groups`).
    Subset with `STAGES="..."` and `SECTIONS="..."`.
4. **Report (`04_report.sh`)** — Merges each stage once, builds `ctest_only`, `jenkins_only`, `ctest_plus_jenkins`, `all`, and `all, code that can run`, writes `report.md`, `summary.json`, `coverage.lcov`, `report.txt`, and HTML in `$WORK/coverage/all/html/index.html`. Exits non-zero if any required stage is missing or targets are not met.

## Sanity checks while running

- Step 1: `build_info.txt` records the commit, `ROCM_PATH`, `GPU_ARCH`, and compiler; both `$WORK/rocm/lib/librocjpeg.so` and `$WORK/build-extended/rocjpeg_coverage_extended` exist.
- Step 2: `100% tests passed, 0 tests failed out of 31`.
- Step 3: `jenkins: 10 commands, 0 failed`.
- Step 3b: all three `loglevel` CTest passes `31/31`, `robustness` `pass 409 fail 0 skip 0`, and `PASSED: 8 sections run, 0 failed`.
- Step 4: `OK lines: ... (target 85%)` and `OK functions that can run: 100.00% (target 100%)`.

## Pitfalls and reproducibility notes

- **`-Xarch_host` flags:** `rocjpeg` compiles HIP device kernels; `-Xarch_host` limits the instrumentation to host code. Device kernels are not part of host coverage.
- **HIP profile exit hook:** `coverage_extended.cpp` defines a no-op `__llvm_profile_hip_collect_device_data` so the HIP profile runtime in `librocjpeg.so` does not abort at process exit.
- **Single-JPEG-core GPUs and `batch_groups`:** On GPUs with one JPEG core (like Navi 48), `DecodeBatched` splits batches to size 1, so `JpegStreamKey::operator==` is never reached normally. `section_batch_groups.cpp` raises `num_jpeg_cores` in the decoder to 4, runs `DecodeBatched`, and verifies output bytes match single-image decode.
- **Do not reuse `WORK`:** `01_build.sh` refuses an existing `$WORK/rocm` so profiles from two builds are never mixed.
- **Profile filenames:** `%p_%m.profraw` is used everywhere so forked children do not overwrite the parent's profile, and `ulimit -c 0` avoids slow core dumps.

## What is and isn't measured

- **Measured:** host C/C++ code under `src/` and `api/` of `librocjpeg.so`. Device kernels are not measured. Every report row passes both `librocjpeg.so` and `rocjpeg_coverage_extended` to `llvm-cov` so inline header functions share one denominator; any library function still dropped by `llvm-cov` is restored as uncovered from an empty profile.
- **Unreachable (2 functions):**
  - `ComputeTableOffset` (`rocjpeg_api_trace.cpp:115`) — `constexpr`, only used inside `static_assert`.
  - `align` (`rocjpeg_commons.h:215`) — `static inline` helper with no caller.
  `coverage_report.py` verifies neither has runtime callers in `src/` before excluding them from the `code that can run` row.

## Going beyond the baseline

Add new C++ tests as a new `section_<name>.cpp` in `test/coverage_extended/`, register it in `kSections` (`coverage_extended.cpp`) and `CMakeLists.txt`, and run `STAGES=coverage_extended SECTIONS=<name> bash $S/03b_run_coverage_extended.sh`. Check `$WORK/coverage/report.md` ("Largest remaining gaps") for the functions with the most missed lines.

## Outputs

- `$WORK/coverage/report.md` — summary table, cumulative gain per stage, uncovered functions, top 25 gaps.
- `$WORK/coverage/summary.json` — machine-readable totals.
- `$WORK/coverage/{ctest_only,jenkins_only,ctest_plus_jenkins,all}/{report.txt,coverage.lcov}`.
- `$WORK/coverage/all/html/index.html` — annotated source.
- `$WORK/logs/` and `$WORK/profraw/` — per-stage logs and raw profiles.
