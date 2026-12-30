---
name: coverage
description: Measure librocdecode code coverage (LLVM source-based) over CTest + conformance, and merge runs into accumulated coverage
allowed-tools:
  - Bash(cmake *)
  - Bash(make *)
  - Bash(test/code_coverage.py *)
  - Bash(test/build_samples.sh *)
  - Bash(grep -h ^ROCM_PATH samples/*/build/CMakeCache.txt)
---

Measure code coverage of `librocdecode.so` using LLVM source-based coverage
(`-fprofile-instr-generate -fcoverage-mapping`, `llvm-profdata`, `llvm-cov` from
`$ROCM_PATH/lib/llvm/bin`). Linux only. Run from the rocDecode project root.

IMPORTANT: Run each command as a SEPARATE Bash tool call. Do not chain commands with && or |.

Arguments:
- *(none)* — full flow: build instrumented → CTest phase → conformance phase → report →
  restore the regular library.
- `m0`, `m1`, `m2` — run the conformance phase once per output memory type, each as its
  own profile phase (e.g. `/coverage m0 m1` → `--mem-type 0,1`).
- `ctest` / `conformance` — run only that phase (`--skip-conformance` / `--skip-ctest`).
- `merge <run_dir>...` — skip building/running; combine earlier runs into one accumulated
  report (`test/code_coverage.py report <run_dir>...`). Only runs made with the same
  instrumented library merge; the script refuses otherwise.
- `keep` — do not restore the regular library at the end (useful when more runs will
  follow against the same instrumented build, so they can be merged).

How coverage accumulates: every decode process writes counters into the run's per-phase
profile directory; `llvm-profdata merge` sums them per phase and into a total. Runs merge
the same way. Each run directory keeps a copy of the instrumented library, so reports and
merges still work after the regular library is reinstalled. A rebuild from changed sources
produces a new library hash and starts a new series.

Locations: runs and the instrumented build dir live under `ROCDECODE_COVERAGE_DIR`
(default `$HOME/rocDecode_coverage`); conformance streams come from
`ROCDECODE_CONFORMANCE_DIR`, same as `/validate`.

---

### Step 1 — Check the toolchain

Run: `test/code_coverage.py --check`

Stop and report if it fails (ROCM_PATH wrong, LLVM tools or profile runtime missing).

It also reports which conformance stream folders exist under `ROCDECODE_CONFORMANCE_DIR`.
Skip this stream check for `merge` (it only reads saved profiles) and when only the
`ctest` phase was requested. Otherwise check it BEFORE the multi-minute build:
- No streams found: stop and ask the developer to set `ROCDECODE_CONFORMANCE_DIR` (in
  `~/.profile`; skills do not source `~/.bashrc`), or to run `/coverage ctest`. `run` would
  refuse anyway.
- Some codecs missing: tell the developer which ones and ask whether to continue. The run
  then marks the conformance phase INCOMPLETE and those codecs' coverage is understated.

### Step 2 — Build and install the instrumented library (skip for `merge`)

Tell the user first: this REPLACES the installed `librocdecode` in `ROCM_PATH` with an
instrumented Debug build until Step 5 restores it. Do not run `/perf-check` meanwhile.

Run: `test/code_coverage.py build`

### Step 3 — Build the samples (skip for `merge`)

Same stale-cache rule as `/validate`: run `grep -h ^ROCM_PATH samples/*/build/CMakeCache.txt`;
if any line does not match `ROCM_PATH`, delete the `samples/*/build` dirs first. Then run
`test/build_samples.sh`. The samples are not instrumented; the counters come from the
library they load.

### Step 4 — Run the phases (or merge)

Run: `test/code_coverage.py run`, adding `--mem-type <list>`, `--skip-ctest` or
`--skip-conformance` per the arguments. It refuses to start if the samples would load a
different `librocdecode` (e.g. an `LD_LIBRARY_PATH` override). It takes as long as a
`/validate` run, somewhat longer because the library is built at -O0.

For `merge`: run `test/code_coverage.py report <run_dir>...` instead.

### Step 5 — Restore the regular library (skip for `merge` and `keep`)

Run this step even if Step 2, 3 or 4 failed: once `build` has started, the instrumented
library may already be installed in `ROCM_PATH`. Report whether the restore succeeded.

Reinstall the normal build so later `/validate` and `/perf-check` runs use it:

Run: `test/code_coverage.py restore`

It configures, builds and installs the regular `build/` dir, then verifies the installed
library is no longer instrumented. If `build/` was configured for a different ROCm
install, it stops before installing (it would restore that tree and leave this one
instrumented): tell the developer, and on their go-ahead delete `build/` and re-run.

### Report

Report to the user:
- The run (or merged) directory.
- The merged per-area table (lines with covered/total, functions, branches), as printed
  in `summary.txt`.
- The phase contribution table and the unique-lines-by-area table. "Unique" lines are
  covered by that phase and no other, i.e. what merged coverage would lose without it.
  Call out a phase with few or zero unique lines as a redundancy candidate, and say which
  areas each phase uniquely covers. Unique counts are relative to the phases in this
  run/merge only; adding a phase (e.g. stability) can shrink another phase's unique set.
- The path to `dashboard.html` (graphical overview: total, rule-generated Assessment text, per-area and least-covered-file
  bars, phase contribution stacks; light/dark), and to `html/index.html`, `rocdecode.lcov`
  and `phase_contribution.csv` (one row
  per phase × area: instrumented, covered alone, unique, merged; for tracking over time).
- Phase PASSED/FAILED/INCOMPLETE lines. A failing test phase still contributes coverage;
  mention failures but do not treat them as a coverage error. INCOMPLETE means conformance
  ran without some codecs' streams: name them, and say their coverage is understated.
- Any `WARNING: phase ... produced no profile data`; such a phase is listed as having no
  coverage data. After a FAILED phase it usually means the tests failed early (check its
  log); otherwise that the samples loaded a different library.
- Whether the regular library was restored.
