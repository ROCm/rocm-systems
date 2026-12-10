# scripts/analysis

Three commit-vs-commit comparison tools, plus the Python helpers they drive. Two answer "did this change regress AMDGPU compiler codegen?"; the third answers "did this change make the build slower?":

- **`resource_usage_compare.sh`** — per-kernel GPU resource usage (VGPR/SGPR/AGPR/scratch/LDS/occupancy) from `-Rpass-analysis=kernel-resource-usage` compiler remarks. Answers "did this change increase register pressure or drop occupancy for kernel X?".
- **`lto_inline_remarks_compare.sh`** — the whole-program AMDGPU LTO inliner's optimization-record remarks (`-Xoffload-linker --plugin-opt=opt-remarks-filename=...`). Answers "did this change flip an inlining decision the LTO inliner was making?".
- **`build_time_compare.sh`** — wall-clock build time (total / ninja-tracked build / configure+install) and per-component ninja time. Answers "did this change make the build (or one component of it) slower?".

All three scripts build each commit under test in its own isolated `git worktree` (under `/tmp`), so your working tree — including uncommitted changes — is never touched, and work against **any commit**, including ones that predate the analysis tooling itself: only the build-config script invoked is read from that commit's worktree, everything else (the CSV/diff/report generators) always runs at its current, already-checked-out version. `resource_usage_compare.sh`/`lto_inline_remarks_compare.sh` drive build → extract remarks → CSV → diff → a self-contained interactive HTML dashboard (plus PNG charts for quick viewing); `build_time_compare.sh` drives build → `.ninja_log`/`build_timing.log` → CSV → diff (text + CSV + PNG chart) → a full per-commit `build-time-analysis.md` report (timeline + dependency graphs). The Python helpers (`resource_usage_to_csv.py`/`_diff.py`/`_dashboard.py`, `lto_inline_remarks_to_csv.py`/`_diff.py`/`_dashboard.py`/`_report.py`, `build_time_to_csv.py`/`_diff.py`) are plain CSV/YAML parsers and chart generators with no project-specific logic — they only need whatever CSV/YAML/build-dir the shell drivers hand them.

Underlying the build-time tool:

- **`build_time_report.py`** — a single entry point that parses `.ninja_log` once (Ninja timestamps every edge it runs, so this is free) and produces: a per-component time budget (`src/gda`, `tests/functional`, link steps, ...) and slowest-individual-edges table (text); a `-ftime-trace` phase/template-instantiation summary (text), if the build was configured with `-DROCSHMEM_BUILD_TIME_TRACE=ON` (adds `-ftime-trace` to every compile job) — skipped with a note otherwise; an interactive `build-timeline.json` (Chrome Trace Event Format — drag it into [ui.perfetto.dev](https://ui.perfetto.dev) or `chrome://tracing`) with one slice per ninja edge, grouped into per-component tracks, and flow arrows connecting each edge to the edges that consume its output (real producer/consumer dependencies read straight off `build.ninja`, not inferred from timing overlap) — real zoom/pan means sub-second serial steps are just as inspectable as multi-minute parallel phases; `build-dependency-graph.dot`/`-compact.dot` rendered to `.svg` (and `.png` with `--png`) if Graphviz's `dot` is on `PATH`; the build's critical path (the dependency chain that set the wall time, computed from `build.ninja` and the measured edge times; printed, in the report, and drawn in red in the graphs); and a combined `build-time-analysis.md` report. It recognizes rocSHMEM's device-bitcode/`device_bitcode_tester` HSACO steps specifically and draws whichever of them the build actually ran (older builds have extra `opt`, `_unopt.bc`/`_linked.bc` and `.o` steps), labeled with their real commands, and detects straight from `build.ninja` whether `add_dependencies(${PROJECT_NAME}, device_bitcode_tester_hsacos)` gates any target and whether `examples`/`rocshmem_unit_tests` exist in this configuration (commonly absent without external MPI), so the graphs/report stay correct even if that wiring or environment changes. Works with any Ninja build, no special flags needed for the first (text) section.
- **`build_time.sh`** — wraps any `scripts/build_configs/*` script (default `all_backends`) with wall-clock stage timing and a post-build `build_time_report.py --summary-only` call, without touching that script or `_common.sh`. Appends to `build_timing.log` in the cwd, same convention `all_backends` itself used to follow before that instrumentation was moved out here to keep the build-config scripts identical to `develop`. Accepts either a build-config name (looked up under `scripts/build_configs/`) or a path to any executable build script as its first argument — `build_time_compare.sh` relies on the latter to point it at a worktree-checked-out build-config script.

```bash
python3 scripts/analysis/build_time_report.py --build-dir build

# or, to produce build/build_timing.log for the above to read stage timings
# from, run the build itself through the timing wrapper instead of directly:
mkdir build && cd build
../scripts/analysis/build_time.sh -DROCSHMEM_BUILD_TIME_TRACE=ON -DGPU_TARGETS=gfx950

# or, to compare build time between two commits (any two commits -- doesn't
# require either one to have this tooling checked in):
./scripts/analysis/build_time_compare.sh --commit1 HEAD~20 --commit2 HEAD
```

To view `build-timeline.json`, drag it onto [ui.perfetto.dev](https://ui.perfetto.dev)/`chrome://tracing`.

## Prerequisites

- The target project must be a **git repository** (all three `*_compare.sh` scripts isolate builds via `git worktree add`/`remove` and resolve commits via `git rev-parse`/`merge-base`).
- A ROCm `clang++`/`hipcc` toolchain with the AMDGPU backend.
- `python3` (stdlib only for most of the pipeline).
- `PyYAML` — only needed by `lto_inline_remarks_compare.sh` (parses the linker's opt-remarks YAML).
- `matplotlib` — optional; PNG chart generation is skipped with a warning if it's not installed, everything else still runs.
- `llvm-cxxfilt` or `c++filt` on `PATH` — used to demangle kernel names.

## Using this in another project

These tools don't actually know anything about rocSHMEM — they call out to *a build script you provide* for the actual compile step. To adopt them in a different CMake-based project:

1. Copy the whole `scripts/analysis/` directory so it sits next to your project's top-level `CMakeLists.txt`:
   ```
   <your-project>/
     CMakeLists.txt
     scripts/
       analysis/          <- copied verbatim from here
         resource_usage_compare.sh
         lto_inline_remarks_compare.sh
         build_time_compare.sh
         build_time.sh
         *.py
   ```
   All three `*_compare.sh` scripts locate your project root as two directories up from themselves (`scripts/analysis/../..`), so this nesting matters — it's what lets them find `git` and place cache/output dirs correctly.

2. Point the scripts at your build, with either option:

   - **`--config-path PATH`** (recommended for a new adopter) — a direct path to an executable build script, wherever it already lives in your repo. No required directory layout. Relative paths are resolved *inside each commit's isolated worktree* (so the version of the script checked in at that commit is what actually runs); absolute paths are used as-is.
   - **`--build-config NAME`** — rocSHMEM's own convention: `NAME` is searched for as an executable at `scripts/build_configs/NAME` inside the worktree. Use this if you'd rather organize multiple build variants as named scripts under that directory, the way rocSHMEM does.

   Either way, your script is invoked with cwd set to a fresh, empty build directory and is expected to behave like rocSHMEM's own wrappers (see `scripts/build_configs/all_backends` in this repo for a full example):

   ```bash
   #!/bin/bash
   set -e
   # Locate your own source tree relative to this script's checked-out
   # location — adjust the number of "../" to match where you put this
   # script relative to your top-level CMakeLists.txt.
   src_path=$(dirname "$(realpath "$0")")/..

   cmake \
     -DCMAKE_BUILD_TYPE=Release \
     -DGPU_TARGETS=... \
     "$@" "$src_path"          # "$@" carries e.g. -DGPU_TARGETS=<...> forwarded by the compare script
   cmake --build . --parallel "$(nproc)"
   ```

3. Run it:
   ```bash
   ./scripts/analysis/resource_usage_compare.sh \
     --commit1 HEAD~1 --commit2 HEAD \
     --gpu-target gfx942 --config-path ./scripts/my_build.sh

   ./scripts/analysis/lto_inline_remarks_compare.sh \
     --commit1 HEAD~1 --commit2 HEAD \
     --gpu-target gfx942 --config-path ./scripts/my_build.sh

   ./scripts/analysis/build_time_compare.sh \
     --commit1 HEAD~1 --commit2 HEAD \
     --gpu-target gfx942 --config-path ./scripts/my_build.sh
   ```

For rocSHMEM itself, nothing changes — no new options are required; the existing `--build-config all_backends` default keeps working exactly as before.

## Option reference

### `resource_usage_compare.sh`

| Option                      | Default                   | Description                                                                       |
| --------------------------- | ------------------------- | --------------------------------------------------------------------------------- |
| `--commit1 REF`             | `HEAD` (or PR merge-base) | First commit/branch to measure                                                    |
| `--commit2 REF`             | *(none)*                  | Second commit to diff against `commit1`; omit for a single-commit snapshot        |
| `--pr NUM`                  |                           | Fetch GitHub PR #NUM and diff it against its merge-base with `--base-branch`      |
| `--base-branch NAME`        | `origin/develop`          | Base branch for `--pr` merge-base resolution                                      |
| `--gpu-target ARCH`         | `gfx950`                  | GPU target architecture                                                           |
| `--build-config CFG`        | `all_backends`            | Named build script under `scripts/build_configs/`                                 |
| `--config-path PATH`        |                           | Direct path to an executable build script; takes precedence over `--build-config` |
| `--commit1-extra-args ARGS` |                           | Extra args appended to the build-config invocation for `commit1` only             |
| `--commit2-extra-args ARGS` |                           | Same as `--commit1-extra-args`, for `commit2` only                                |
| `--skip-build`              | on                        | No-op flag kept for explicitness — cached builds are reused by default            |
| `--force-rebuild`           | off                       | Force a fresh rebuild even if this commit is cached                               |
| `--match REGEX`             |                           | Pin kernels matching this regex to the top of every report/chart                  |
| `--top N`                   | `50`                      | Rows shown per generated chart/CSV                                                |
| `--output-dir DIR`          | See below                 | Where to write the report                                                         |

Output DIR default value is: `<parent-of-project>/resource-usage/<gpu>-<config>-<sha1>-vs-<sha2>/`

```bash
./resource_usage_compare.sh --commit1 d48c64f6e --commit2 3caf8d080 --build-config all_backends
./resource_usage_compare.sh --pr 42 --build-config all_backends
./resource_usage_compare.sh --commit1 HEAD~1 --commit2 HEAD --config-path ./scripts/my_build.sh
./resource_usage_compare.sh --commit1 923767a9 --commit1-extra-args "-DUSE_SDMA=1" --commit2 41b678fa --commit2-extra-args "-DUSE_TDM=1"
```

### `lto_inline_remarks_compare.sh`

| Option                      | Default        | Description                                                                       |
| --------------------------- | -------------- | --------------------------------------------------------------------------------- |
| `--commit1 REF`             | `HEAD`         | First commit/branch to measure                                                    |
| `--commit2 REF`             | *(none)*       | Second commit to diff against `commit1`; omit for a single-commit snapshot        |
| `--gpu-target ARCH`         | `gfx950`       | GPU target architecture                                                           |
| `--build-config CFG`        | `all_backends` | Named build script under `scripts/build_configs/`                                 |
| `--config-path PATH`        |                | Direct path to an executable build script; takes precedence over `--build-config` |
| `--commit1-extra-args ARGS` |                | Extra args appended to the build-config invocation for `commit1` only             |
| `--commit2-extra-args ARGS` |                | Same as `--commit1-extra-args`, for `commit2` only                                |
| `--force-rebuild`           | off            | Force a fresh rebuild even if cached (same non-determinism caveat as above)       |
| `--top N`                   | `20`           | Rows shown in dashboard charts/report panels                                      |
| `--output-dir DIR`          | See below      | Where to write the report                                                         |

Output DIR default value is: `<parent-of-project>/lto-inline-remarks/<gpu>-<config>-<sha1>[-vs-<sha2>]/`

```bash
./lto_inline_remarks_compare.sh --commit1 HEAD~1 --commit2 HEAD --build-config ipc_single
./lto_inline_remarks_compare.sh --commit1 HEAD~1 --commit2 HEAD --config-path ./scripts/my_build.sh
./lto_inline_remarks_compare.sh --commit1 923767a9 --commit2 41b678fa --commit2-extra-args "-DUSE_TDM=1"
```

### `build_time_compare.sh`

| Option                      | Default        | Description                                                                       |
| --------------------------- | -------------- | --------------------------------------------------------------------------------- |
| `--commit1 REF`             | `HEAD`         | First commit/branch to measure                                                    |
| `--commit2 REF`             | *(none)*       | Second commit to diff against `commit1`; omit for a single-commit snapshot        |
| `--pr NUM`                  |                | Fetch GitHub PR #NUM and diff it against its merge-base with `--base-branch`      |
| `--base-branch NAME`        | `origin/develop` | Base branch for `--pr` merge-base resolution                                    |
| `--gpu-target ARCH`         | `gfx950`       | GPU target architecture                                                           |
| `--build-config CFG`        | `all_backends` | Named build script under `scripts/build_configs/`                                 |
| `--config-path PATH`        |                | Direct path to an executable build script; takes precedence over `--build-config` |
| `--commit1-extra-args ARGS` |                | Extra args appended to the build-config invocation for `commit1` only             |
| `--commit2-extra-args ARGS` |                | Same as `--commit1-extra-args`, for `commit2` only                                |
| `--time-trace`              | off            | Add `-DROCSHMEM_BUILD_TIME_TRACE=ON` to both builds (adds compile overhead; enables the `-ftime-trace` section in each side's full report) |
| `--force-rebuild`           | off            | Force a fresh rebuild even if cached (build-time noise caveat below)              |
| `--top N`                   | `30`           | Edges shown in the diff report/chart                                              |
| `--output-dir DIR`          | See below      | Where to write the report                                                         |

Output DIR default value is: `<parent-of-project>/build-time/<gpu>-<config>-<sha1>-vs-<sha2>/`

```bash
./build_time_compare.sh --commit1 HEAD~20 --commit2 HEAD
./build_time_compare.sh --pr 42 --build-config all_backends
./build_time_compare.sh --commit1 d48c64f6e      # single-commit snapshot, no diff
./build_time_compare.sh --commit1 HEAD~1 --commit2 HEAD --config-path ./scripts/my_build.sh
```

## Output layout

Everything lands as a **sibling** of your project directory, never inside your source tree:

```
<parent-of-project>/
  build-cache/<gpu>-<config>-<sha>/                 # scratch cmake build dirs (safe to delete)
  resource-usage/cache/<gpu>-<config>-<sha>/         # durable per-commit CSV + build logs
  resource-usage/<gpu>-<config>-<sha1>-vs-<sha2>/    # report: res-*.csv, res_diff_*.{csv,png}, resource_dashboard.html
  build-cache-lto-remarks/<gpu>-<config>-<sha>/       # scratch build dirs for the LTO tool
  lto-inline-remarks/cache/<gpu>-<config>-<sha>/      # durable per-commit remarks CSV/YAML
  lto-inline-remarks/<gpu>-<config>-<sha1>[-vs-<sha2>]/  # report + lto_inline_dashboard.html
  build-cache-timed-build/<gpu>-<config>-<sha>/       # scratch cmake build dirs for the timing tool (safe to delete)
  build-time/cache/<gpu>-<config>-<sha>/              # durable per-commit build_time-*.csv + build.log
  build-time/cache/<gpu>-<config>-<sha>/report/        # that commit's full build-time-analysis.md + diagrams/
  build-time/<gpu>-<config>-<sha1>-vs-<sha2>/         # report: build_time-*.csv, build_time_diff.{csv,png,txt}
```

Each `resource_usage_compare.sh`/`lto_inline_remarks_compare.sh` report directory's `*_dashboard.html` is fully self-contained (data inlined) — open it directly in a browser, no server needed. `build_time_compare.sh` doesn't generate an HTML dashboard; instead each commit gets a full `build-time-analysis.md` (with its own `build-timeline.json`/dot-graph diagrams) left under its `build-time/cache/<key>/report/` dir, referenced by path from the diff output rather than copied, so its relative diagram links keep working.

## Notes & caveats

- **`--force-rebuild`**: AMDGPU LTO codegen (register allocation, scheduling, symbol layout) is *not* build-to-build deterministic, even for identical source — a real before/after regression decision needs a matched-fresh-pair rebuild of both sides for `resource_usage_compare.sh`/`lto_inline_remarks_compare.sh`. For `build_time_compare.sh`, the analogous risk is wall-clock noise (machine load, thermal throttling, filesystem cache state) rather than codegen non-determinism, but the fix is the same: pass `--force-rebuild` rather than trusting a fresh build against a stale cached one built on a different day/under different load.
- **Device-bitcode measurement** (`resource_usage_compare.sh` only): this script additionally backend-compiles rocSHMEM's device bitcode artifact (`librocshmem_device_<arch>.bc`: per-source `-O3` bitcode merged by `llvm-link`, compiled as-is with no cross-TU inlining) for a second set of numbers. This is rocSHMEM-specific — it just prints a "skipping device-bitcode resource-usage measurement" note and continues for any project that doesn't produce a matching artifact.
- **Forced CMake flags** (`lto_inline_remarks_compare.sh` only): this script always appends `-DBUILD_TOOLS=OFF -DBUILD_UNIT_TESTS=OFF -DBUILD_EXAMPLES=OFF` to whichever build script it resolves. These are rocSHMEM CMake option names that guarantee exactly one `-fgpu-rdc` LTO-linked executable gets built — required so the single `opt-remarks-filename` isn't clobbered by concurrent parallel links. CMake silently ignores unrecognized `-D` flags, so this is harmless for another project, but *your* build script is responsible for the same one-LTO-executable guarantee if you need it.
- **`build_time_compare.sh` works against commits that predate it**: only the build-config script is read out of each commit's worktree; `build_time.sh`/`build_time_report.py`/`build_time_to_csv.py` always run at the version currently checked out in your main working tree, not the worktree's. So you can compare `HEAD` against a commit from before this tooling (or `build_time.sh`) existed at all.
- **`--config-path` vs `--build-config` caching**: each is cached independently (keyed by the resolved config), so switching between them for the same commit never serves a stale/mismatched result.
- `"Cannot find <name> in worktree"` means your named `--build-config` script is missing or not executable at that path in the checked-out worktree; `"--config-path ... is not an executable file"` means the same for a `--config-path` script.
