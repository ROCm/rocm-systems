# resource-usage-analysis

Per-kernel GPU resource usage of a project's device code, for one commit or
compared between two: VGPRs, AGPRs, SGPRs, scratch, LDS, spills, dynamic
stack and occupancy, as CSVs, text diffs, charts and a self-contained HTML
dashboard. Optionally, per-function call trees show which function sets a
kernel's register or scratch maximum, and why it needs a dynamic stack.

It works for any project that compiles HIP device code with a ROCm clang.
Each project contributes a small profile (a few lines of shell and its build
configs); everything else is shared.

## Quick start

From a project that has a profile:

```bash
cd projects/rccl
tools/resource-usage-analysis/resource_usage_compare.sh --commit1 HEAD~1 --commit2 HEAD
tools/resource-usage-analysis/resource_usage_compare.sh --pr 1234 --gpu-target gfx942
tools/resource-usage-analysis/resource_usage_compare.sh            # snapshot of HEAD
```

Any CMake project, even without a profile:

```bash
shared/resource-usage-analysis/resource_usage_compare.sh --project path/to/project \
  --commit1 HEAD~1 --commit2 HEAD
```

`--help` lists every option. The ones you'll use most:

| Option | Meaning |
| --- | --- |
| `--commit1 REF`, `--commit2 REF` | What to compare (omit `--commit2` for a snapshot) |
| `--pr NUM` | A GitHub PR against its merge-base with the default branch |
| `--gpu-target ARCH` | One target per run (default: the profile's, else this machine's GPU) |
| `--build-config NAME` | A build config script from the profile's `build_configs/` |
| `--cmake-arg ARG` | Extra cmake argument for both sides (repeatable) |
| `--commitN-extra-args "ARGS"` | Extra cmake arguments for one side only |
| `--match REGEX` | Pin kernels to the top of every report |
| `--call-tree` | Also record call trees (profile support needed) |
| `--force-rebuild` | Don't reuse a cached measurement |
| `--keep-build` | Keep the build tree (default: deleted once measured) |

In a monorepo, `HEAD~1` is the previous monorepo commit, which often doesn't
touch the project. To compare the project's own last two commits:
`git log -2 --format=%h -- .` gives them.

## What you get

Everything goes under `<work-dir>/resource-usage-analysis/<project>/`, where
`<work-dir>` defaults to the directory containing the git checkout (outside
every repository):

```
cache/<gpu>-<config>-<key>/         build.log, the remark lines, res-<key>.csv
build-cache/<gpu>-<config>-<key>/   the build tree, with --keep-build only
reports/<gpu>-<config>-<key1>-vs-<key2>/
  res-<key1>.csv, res-<key2>.csv    one row per kernel
  res_diff_<Column>.{csv,png}       per-metric diff (PNG needs matplotlib)
  resource_dashboard.html           sortable tables, per-commit view, notes
  project_report.txt                the profile's own report, if any
  variant-<name>/                   same layout, for extra builds a profile adds
  call_tree_diff.txt, ...           with --call-tree
```

`<key>` is the commit's short SHA, plus a tag and hash of any extra cmake
arguments, so the same commit built two ways never collides.

## How it works

- **Isolation:** each commit is built from its own git worktree under
  `$TMPDIR`. Inside a monorepo the worktree is sparse (git 2.35+; older git
  checks out everything): it holds only the project plus any
  `RUA_SPARSE_PATHS`. The worktree is removed afterwards, even when the build
  fails or is interrupted, and your working tree, including uncommitted
  changes, is never touched.
- **Remarks:** the build runs with
  `CCC_OVERRIDE_OPTIONS="# +-Rpass-analysis=kernel-resource-usage +-fno-caret-diagnostics"`.
  This makes every clang invocation print AMDGPU's kernel-resource-usage
  remarks, whatever the build system and whatever compile commands the
  project generates itself. That includes LTO links, which report
  `<unknown>:0:0`.
- **Output sync:** `MAKEFLAGS=-Otarget` makes make print each target's
  output in one piece, as Ninja always does. Without it, remarks from
  parallel compiles interleave line by line.
- **Collection:** the remark lines become CSV rows (`resource_usage_to_csv.py`).
  Source paths are made relative to the source and build directories, so two
  commits' rows line up.
- **Comparison:** rows are matched by kernel (arch, build config, mangled name).
  `resource_usage_diff.py` writes the diffs and `resource_usage_dashboard.py`
  writes the dashboard.
- **Caching:** measurements are cached per (GPU target, build config, commit,
  extra arguments), so comparing a PR against a cached base only builds the
  PR. A cached measurement is redone automatically when it was made with
  another compiler (e.g. after a ROCm upgrade, or with `CXX`, `HIPCXX`,
  `ROCM_PATH` or `PATH` pointing at another toolchain), another version of
  these tools, or another `RUA_COLLECT_VERSION`. Each measurement also
  records the compilers its CMake build used, and a comparison warns when
  its two sides' differ. A measurement is not redone when a build
  config script changes; pass `--force-rebuild` after editing one. Also use
  `--force-rebuild` for a real before/after decision when the device code
  goes through LTO, whose codegen can differ slightly from build to build.
  Runs that need the same uncached measurement at the same time take turns
  (`flock`): the second waits, then reuses what the first measured.

Requirements: bash, git (2.35+ for sparse worktrees), python3 (standard library; matplotlib only
for PNG charts), CMake for the default build config, and a ROCm clang that
compiles the device code. Call trees need LLVM 19 or newer, which records
per-function resource symbols in the assembly.

Remarks reach clang only. Device code compiled by something else, or replayed
from a compiler cache that doesn't keep stderr, produces no rows. The tool
warns when a build printed no remarks at all.

## Adding a project

```bash
shared/resource-usage-analysis/init_project.sh projects/<name> [--target <cmake-target>]...
```

This writes three files into `projects/<name>/tools/resource-usage-analysis/`.
None of them contains the project's name:

| File | Purpose |
| --- | --- |
| `resource_usage_compare.sh` | Wrapper: finds this directory (`$RUA_HOME`, else the enclosing rocm-systems checkout) and runs it for the project |
| `profile.sh` | Settings and hooks, all optional. `init_project.sh` sets the GPU-target CMake variable it finds in the project's CMake files |
| `build_configs/default` | How to build the device code: a Release CMake build of `--target`s, or everything |

Then edit the build config so it builds only what contains kernels: no
install, no tests unless the kernels live there. Run the wrapper on two
commits and check `res-<key>.csv` lists the kernels you expect. That is the
whole integration for most projects: hipFile's is these three files, with
its build config adjusted.

### Build configs

A build config is an executable script that:

- runs in an empty build directory (its current directory);
- builds `$RUA_SOURCE_DIR`, the commit's worktree, not the directory the
  script sits in. The script itself may come from a different commit: the
  commit's own copy is used when it has one, else this checkout's;
- passes `"$@"` to cmake last, so they win. These carry the GPU target
  (`-D<var>=<target>` for each `RUA_GPU_TARGET_CMAKE_VARS`), `--cmake-arg` and
  `--commitN-extra-args`;
- may use `$RUA_BUILD_JOBS` (set by `--jobs`) and the other `RUA_*` variables.

A profile can have several (`--build-config NAME`, `--list-configs`), e.g.
one per backend or feature set.

### Profile settings

`profile.sh` is sourced by the driver under `set -euo pipefail`, so a failing
command in it stops the run. While it is sourced, `RUA_HOME`,
`RUA_PROFILE_DIR` and `RUA_PROJECT_DIR` are set.

| Variable | Default | Meaning |
| --- | --- | --- |
| `RUA_PROJECT_NAME` | CMake `project()` name, else the directory name | Names the work directories and the dashboard |
| `RUA_GPU_TARGET_CMAKE_VARS` | `GPU_TARGETS` (no profile: `GPU_TARGETS CMAKE_HIP_ARCHITECTURES`) | CMake variable(s) set to the GPU target |
| `RUA_DEFAULT_GPU_TARGET` | this machine's GPU (`amdgpu-arch`) | Target when `--gpu-target` isn't given |
| `RUA_DEFAULT_BUILD_CONFIG` | `default` | Config when `--build-config` isn't given |
| `RUA_BUILD_CONFIG_DIRS` | `build_configs/` next to the profile | Where build configs live (relative to the project, or absolute) |
| `RUA_SPARSE_PATHS` | none | Repository paths outside the project that its build needs |
| `RUA_SUBMODULES` | `false` | Check out git submodules in each worktree |
| `RUA_DASHBOARD_NOTES_HTML` | none | HTML fragment added to the dashboard notes |
| `RUA_COLLECT_VERSION` | none | Bump to invalidate cached measurements after changing the collector |
| `RUA_CALL_TREE_CMAKE_ARGS` | none | Extra cmake arguments for `--call-tree` builds. They may only make the build keep files the call tree reads (e.g. assembly), not change its code: a `--call-tree` build and a plain one share a cached measurement |
| `RUA_CALL_TREE_FINGERPRINT` | none | Anything else a cached call tree depends on (e.g. a probe file's hash) |
| `RUA_CALL_TREE_LEGEND_HTML` | generic text | HTML describing the call-tree section |

### Profile hooks

Hooks are optional shell functions in `profile.sh`. Each runs in a subshell.

| Hook | When | Must |
| --- | --- | --- |
| `rua_pre_build` | in the build dir, before the build config | export what the build config needs |
| `rua_collect` | after the build, in the cache dir | write `$RUA_CSV` (default: `rua_default_collect`) |
| `rua_report <dir>` | after the reports | write extra files into `<dir>`; what it prints is kept as `project_report.txt` |
| `rua_call_tree <dir>` | after collecting, with `--call-tree`, when the commit is built (not for a cached one) | write `call_tree.json` (`resource_call_tree.py json`), `call_tree.txt`, `dynstack.txt` and `asm/*.s` into `<dir>` |

Exported to hooks and build configs:

- always: `RUA_HOME`, `RUA_PROFILE_DIR`, `RUA_PROJECT_NAME`,
  `RUA_PROJECT_DIR` (this checkout), `RUA_GPU_TARGET`, `RUA_GPU_ARCH`
  (the target without features), `RUA_BUILD_CONFIG`, `RUA_CALL_TREE`,
  `RUA_CALL_TREE_MATCH`, `RUA_TOP`, and `RUA_BUILD_JOBS` with `--jobs`;
- while a commit is measured: `RUA_KEY`, `RUA_WORKTREE`, `RUA_SOURCE_DIR`,
  `RUA_BUILD_DIR`, `RUA_CACHE_DIR`, `RUA_CSV`, `RUA_BUILD_LOG`,
  `RUA_SUMMARY_LOG` (the remark lines);
- in `rua_report`: `RUA_KEY_1`, `RUA_CACHE_DIR_1`, and `RUA_KEY_2`,
  `RUA_CACHE_DIR_2` for a comparison.

`PYTHONPATH` includes this directory, so a Python collector can
`import resource_usage_to_csv` and reuse `parse_lines()`, `FIELDS` and
`demangle_all()`; extra columns are carried through. Helpers a hook can call:

- `rua_default_collect`: the remarks into `$RUA_CSV`;
- `rua_measure_bitcode <file.bc> <variant>`: backend-compile a device bitcode
  library for the target and write `res-<key>@<variant>.csv`. Any
  `res-<key>@<variant>.csv` a collector writes is diffed and dashboarded on
  its own, in `variant-<variant>/`;
- `rua_find_llvm_tool <name>`: an LLVM tool from the toolchain that built
  `$RUA_BUILD_DIR`.

## Files

| File | |
| --- | --- |
| `resource_usage_compare.sh` | The driver: worktrees, builds, cache, reports |
| `resource_usage_to_csv.py` | Remark log to CSV; the default collector and a library for project collectors |
| `resource_usage_diff.py` | Two CSVs to per-metric diff CSV, text report and chart |
| `resource_usage_dashboard.py` | CSVs (and call trees) to one self-contained HTML file |
| `resource_call_tree.py` | Call trees, dynamic-stack causes, VGPR hotspots and diffs from AMDGPU assembly; `link` LTO-links probe kernels against a device bitcode library |
| `init_project.sh`, `template/` | Scaffolding for a new project |

## Projects using it

| Project | Profile | Notes |
| --- | --- | --- |
| RCCL | `projects/rccl/tools/resource-usage-analysis/` | Own collector: dispatcher kernels from `device-<arch>.elf`, the device linker's aggregate, call trees from `--keep-temps` assembly |
| hipFile | `projects/hipfile/tools/resource-usage-analysis/` | Just the three generated files |
