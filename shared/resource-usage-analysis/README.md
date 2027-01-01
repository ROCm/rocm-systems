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
| `--pr NUM` | A GitHub PR, fetched, against `--commit1`, by default its merge-base with `--base-branch` (`<remote>/<branch>`, default the remote's default branch, then fetched too) |
| `--gpu-target ARCH` | One target per run (default: the profile's, else this machine's GPU) |
| `--build-config NAME` | A build config script from the profile's `build_configs/` |
| `--cmake-arg ARG` | Extra cmake argument for both sides (repeatable; one argument, spaces and all) |
| `--commitN-extra-args "ARGS"` | Extra cmake arguments for one side only, split at whitespace (no quote removal, no globbing) |
| `--match REGEX` | Pin kernels (a Python regex, case-insensitive, on the demangled or mangled name) to the top of the text report and charts |
| `--top N` | Kernels per list of the text report and per chart (default 50) |
| `--call-tree` | Also record call trees (profile support needed) |
| `--force-rebuild` | Don't reuse a cached measurement |
| `--keep-build` | Keep the build tree (default: deleted once measured) |
| `--output-dir DIR` | Report directory: empty, or a previous report directory (cleared) |

In a monorepo, `HEAD~1` is the previous monorepo commit, which often doesn't
touch the project. To compare the project's own last two commits:
`git log -2 --format=%h -- .` gives them.

## What you get

Everything goes under `<work-dir>/resource-usage-analysis/<project>/`, where
`<work-dir>` defaults to the directory containing the git checkout (outside
every repository):

```
cache/<generation>/<gpu>-<config>-<key>/
                                    build.log, the remark lines, res-<key>.csv,
                                    complete (written last: the entry is usable)
cache/<generation>/meta             what <generation> stands for
build-cache/<generation>/<gpu>-<config>-<key>/
                                    the build tree, with --keep-build only
reports/<gpu>-<config>-<key1>-vs-<key2>/
  .rua-report                       marks a report directory (see below)
  res-<key1>.csv, res-<key2>.csv    one row per kernel occurrence
  res_diff_<Column>.{csv,png}       per-metric diff, every kernel ranked by that
                                    metric's change; the PNG (needs matplotlib)
                                    charts the --top biggest changes and the
                                    --match kernels, and is left out when there
                                    are neither
  diff_summary.txt                  the text report the run printed
  resource_dashboard.html           sortable tables, per-commit view, notes
  project_report.txt                the profile's own report, if any
  variant-<name>/                   same layout, for extra builds a profile adds
  call_tree_diff.txt, ...           with --call-tree (see Call trees)
reports/<gpu>-<config>-<key>/       a snapshot: res-<key>.csv, the dashboard,
                                    project_report.txt, variant-<name>/, and
                                    call-tree/ with --call-tree
```

`<key>` is the commit's short SHA, plus a tag and a hash of any extra cmake
arguments (the `--cmake-arg` list and the commit's extra arguments, each
kept as a list), so the same commit built two ways never collides. With
`--config-path`, `<config>` is `path-<the path's last 40 characters,
sanitized>-<hash of the path>`: short enough for a file name, and two paths
that sanitize alike stay apart. `<generation>` is a hash of the compilers,
the compile-flag environment and these tools' versions (see Caching).

Before building anything, a run checks its options (`--top`, `--match`) and
its report directory. It refuses a directory that is not empty and has no
`.rua-report`: `--output-dir` must be empty or a previous report directory.
A missing one must be one it can make (a writable directory above it, names
the file system allows); it is made only once the measurements are done, so
a run that fails before that leaves no directory behind. A report directory
is cleared completely (including what a profile's `rua_report` wrote there)
before the new report is written. Report directories written by earlier
versions of the tool have no marker; delete them once.

### The CSV

One row per kernel *occurrence*: a kernel can be code-generated by several
build steps, each with its own numbers. A kernel defined in a header is
compiled in every translation unit that includes it; with `-fgpu-rdc`, every
executable's device link code-generates the library kernels it uses again.
The `origin` column names the build step: the build tool's progress line
before the remarks (`Linking HIP executable bin/foo`, from make's
`[ 68%] ...` or ninja's `[12/345] ...`).

An empty value is never 0. It is *unknown* when the `unresolved` column (a
space-separated list of column names) lists it, and otherwise *not
reported* (e.g. AGPRs on a target without them). A kernel that makes an
indirect call (or, without `-fgpu-rdc`, calls a function of another
translation unit) has registers and occupancy that LLVM resolves only once
the code object is finished; the remark prints an expression (`VGPRs:
.Lk.num_vgpr`), and those values are unknown. A project's collector lists
whatever else it can't determine the same way. The dashboard shows an
unknown value as `?` and a value not reported as a blank cell.

### Reading a comparison

Kernels are matched by (arch, build config, mangled name, without the
`.intern.<hash>` suffix clang gives internal-linkage kernels). A kernel's
occurrences are paired by build step, then whatever is left by least change.
An occurrence without a counterpart is `added` or `removed`. When the kernel
itself is on both sides, `count_mismatch` is set and the reports count it as
built a different number of times (`*` on the dashboard), not as a new or
deleted kernel. Pairs with the same numbers become one row: `occurrences`
counts them and `origin` lists their build steps. A delta needs a value on
both sides. With a value on one side only, or an unknown one, the change is
unknown (an empty delta; `?` on the dashboard); with neither side reporting
a value, nothing changed. The dynamic stack follows the same rule:
`DynamicStack_changed` is `True` (flipped), `False`, or empty (unknown).

`diff_summary.txt` is one report over every metric: the counts (kernels on
both sides, added, removed, built a different number of times), how many
kernels each metric changed for and how many changed in a way that is
unknown, the `--match` kernels, then for each metric that changed its
`--top` biggest changes and the kernels whose change is unknown, the
kernels whose dynamic stack flipped or changed in an unknown way, the added
and removed kernels by name, and, for a kernel built a different number of
times, the build steps that differ (`+`/`-`). Each list says how many
kernels it has, and how many rows when a kernel has several; a list cut at
`--top` starts with "First N of".

### Call trees

With `--call-tree`, a profile's `rua_call_tree` hook records, from the
assembly of the build, every function's own and total VGPRs, AGPRs, SGPRs
and scratch, the path that sets each kernel's maximum, and why a kernel
needs a dynamic stack. It runs when a commit is built: a commit cached
without a call tree, or with one from another selection or tool version, is
noted and needs `--force-rebuild`. A comparison report gets
`call_tree-<key>.{txt,json}` and `dynstack-<key>.txt` (whichever the profile
wrote) for each commit that has a call tree, and, when both have one,
`call_tree_diff.txt`: each assembly file both commits recorded under
`== <file>`, then `== only in A/B:` for the rest. A snapshot has them in
`call-tree/`. The dashboard has a "Call tree" section either way.

The flags are LLVM's: `REC` is `has_recursion`, `INDIRECT` is
`has_indirect_call`, and `ALLOCA` is `has_dyn_sized_stack`, which LLVM sets
for a dynamically sized stack object and also for an indirect call or a call
to a function only declared in the module, so a function without any alloca
can carry it. `dynstack.txt` prints them under LLVM's names.
`resource_call_tree.py tree` and `dynstack` take several assembly files
(each file's part under `== <file>`, leaving out files with nothing to
show; `tree`'s legend once, `dynstack`'s summary over all of them); `dynstack
--ir`, which reads the module's IR to say why a callee is not `norecurse`,
takes one. `diff` takes two files or two directories of them, and `merge`
combines `json` outputs into the one `call_tree.json` the dashboard reads.

## How it works

- **Isolation:** each commit is built from its own git worktree under
  `$TMPDIR`. Inside a monorepo the worktree is sparse (git 2.35+; older git
  checks out everything): it holds only the project plus any
  `RUA_SPARSE_PATHS`. The worktree is removed afterwards, even when the build
  fails or is interrupted, and your working tree, including uncommitted
  changes, is never touched.
- **Remarks:** the build runs with `CCC_OVERRIDE_OPTIONS` adding
  `-Rpass-analysis=kernel-resource-usage -fno-caret-diagnostics
  -Wno-unused-command-line-argument -fdebug-compilation-dir=/` to every
  clang invocation, whatever the build system and whatever compile commands
  the project generates itself. Every code generation prints AMDGPU's
  kernel-resource-usage remarks, including device links (`-fgpu-rdc`, LTO).
  None of the flags changes the generated code.
  `-Wno-unused-command-line-argument` keeps the other flags from adding a
  warning to every link step. `-fdebug-compilation-dir=/` makes clang record
  absolute source paths, which a device link's remarks take their location
  from; otherwise they are relative to the directory the source and build
  directories share, which can't be made relative to either.
- **Output sync:** `MAKEFLAGS=-Otarget` makes make print each target's
  output in one piece, as Ninja always does. Without it, remarks from
  parallel compiles interleave line by line, and the build step before a
  remark block would not be the one that printed it.
- **Collection:** the remark lines and the build tool's progress lines become
  CSV rows (`resource_usage_to_csv.py`). Source paths and build steps are
  made relative to the source and build directories, so two commits' rows
  line up.
- **Comparison:** `resource_usage_diff.py` writes the diffs and the text
  report (see [Reading a comparison](#reading-a-comparison)) and
  `resource_usage_dashboard.py` the dashboard.
- **Caching:** measurements are cached per (GPU target, build config, commit,
  extra arguments), so comparing a PR against a cached base only builds the
  PR. They are kept apart per generation: a measurement made with another
  compiler (e.g. before a ROCm upgrade, or with `CC`, `CXX`, `HIPCXX`,
  `HIP_PATH`, `ROCM_PATH` or `PATH` pointing at another toolchain), another
  compile-flag environment (`CFLAGS`, `CXXFLAGS`, `CPPFLAGS`, `HIPFLAGS`,
  `LDFLAGS`, `CPATH`, `C_INCLUDE_PATH`, `CPLUS_INCLUDE_PATH`,
  `HIPCC_COMPILE_FLAGS_APPEND`, `HIPCC_LINK_FLAGS_APPEND`,
  `CMAKE_BUILD_TYPE`; empty counts as unset), another version of these tools
  or another `RUA_COLLECT_VERSION` is never reused, and switching back finds
  the old one still cached. `cache/<generation>/meta` lists what the
  generation stands for. An entry is reused only once its `complete` file
  exists, which is written last, after the profile's collector and call
  tree: a measurement that failed or was interrupted at any point is redone
  by the next run. Each measurement also records the compilers its CMake
  build used, and a comparison warns when its two sides' differ. A
  measurement is not redone when a build config script changes; pass
  `--force-rebuild` after editing one. Also use `--force-rebuild` for a real
  before/after decision when the device code goes through LTO, whose
  codegen can differ slightly from build to build.
- **Pull requests:** `--pr NUM` fetches the PR head into a private ref of
  the run (`refs/rua/pr-NUM-...`, deleted at once, and by an exit trap if
  the run stops first) and, without `--commit1`, the base branch into its
  remote-tracking branch, so the merge-base is taken against the remote's
  current tip. `--base-branch` must be `<remote>/<branch>` with a
  configured remote.
- **Concurrent runs:** runs that need the same uncached measurement take
  turns (`flock`): the second waits, then reuses what the first measured.
  A run reads its own hard-linked copy of each measurement (under
  `cache/.run-*`, removed when it ends), so another run's `--force-rebuild`
  can't change it halfway. Runs that write the same report directory take
  turns too.
- **Stopping a run:** Ctrl-C, or a signal to the run's process group
  (`kill -TERM -<pgid>`), stops it promptly: the worktree (and, without
  `--keep-build`, the build tree) is removed and the measurement in
  progress is redone next time. After Ctrl-C the run dies of `SIGINT`, so
  a shell running it in a loop stops too. A `SIGINT` or `SIGTERM` to the
  driver's process alone is acted on only once the current measurement
  finishes (it is kept), and the run then ends without a report.

Requirements: bash, git (2.35+ for sparse worktrees; 2.22+ otherwise),
Python 3.9+ (standard library; matplotlib only for PNG charts), CMake for
the default build config, and a ROCm clang that compiles the device code.
Call trees need LLVM 20 or newer (or a ROCm LLVM that includes
AMDGPUMCResourceInfo), which records per-function resource symbols in the
assembly.

Remarks reach clang only. Device code compiled by something else, or replayed
from a compiler cache that doesn't keep stderr, produces no rows. The tool
warns when a build printed no remarks at all.

Text (logs, assembly, CSVs, reports, the dashboard, the tools' output,
their arguments and file names) is UTF-8 whatever the locale, as clang
writes names; a byte that is not UTF-8 is kept as it is. (A remark shows
such a byte as `<0xFF>`, and a character it cannot print as `<U+0085>`; the
CSV has the name itself.) In a locale whose encoding is not UTF-8, the
Python tools run in Python's UTF-8 mode for this, so they compare bytes as
they are: a path the driver passes matches the paths clang prints, and a
non-ASCII pattern (`--match`, say) must be UTF-8 to match a name.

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
- passes `"$@"` to cmake last, so they win. These are, in order, the GPU
  target (`-D<var>=<target>` for each `RUA_GPU_TARGET_CMAKE_VARS`), each
  `--cmake-arg`, `RUA_CALL_TREE_CMAKE_ARGS` (with `--call-tree`) and the
  commit's `--commitN-extra-args`;
- may use `$RUA_BUILD_JOBS` (set by `--jobs`) and the other `RUA_*` variables.

A profile can have several (`--build-config NAME`, `--list-configs`), e.g.
one per backend or feature set. Files whose names start with `_` are not
configs: keep the helpers the configs source there (and not executable).
`--config-path PATH` runs any other executable script instead.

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
| `RUA_DASHBOARD_NOTES_HTML` | none | File (relative to the profile, or absolute) with an HTML fragment added to the dashboard notes |
| `RUA_COLLECT_VERSION` | none | Bump to invalidate cached measurements after changing the collector |
| `RUA_CALL_TREE_CMAKE_ARGS` | none | Extra cmake arguments for `--call-tree` builds. They may only make the build keep files the call tree reads (e.g. assembly), not change its code: a `--call-tree` build and a plain one share a cached measurement |
| `RUA_CALL_TREE_FINGERPRINT` | none | Anything else a cached call tree depends on (e.g. a probe file's hash) |
| `RUA_CALL_TREE_LEGEND_HTML` | generic text | File (relative to the profile, or absolute) with HTML describing the call-tree section |

shellcheck can't see that the driver reads these settings, so a profile
starts with `# shellcheck shell=bash disable=SC2034` (the template does).

### Profile hooks

Hooks are optional shell functions in `profile.sh`. Each runs in a subshell.

| Hook | When | Must |
| --- | --- | --- |
| `rua_pre_build` | in the build dir, before the build config | export what the build config needs |
| `rua_collect` | after the build, in the cache dir | write `$RUA_CSV` (default: `rua_default_collect`); if it fails, the commit is measured again next time |
| `rua_report <dir>` | after the reports | write extra files into `<dir>`, which was cleared first (not into `$RUA_CACHE_DIR_1`/`_2`, which share their files with the cache); what it prints is kept as `project_report.txt` |
| `rua_call_tree <dir>` | after collecting, with `--call-tree`, when the commit is built (not for a cached one) | write `call_tree.json` (`resource_call_tree.py json`, or `merge` of several), `call_tree.txt` (`tree`), `dynstack.txt` (`dynstack`) and `asm/*.s` into `<dir>`; if it fails, the commit is kept without a call tree |

Exported to hooks and build configs:

- always: `RUA_HOME`, `RUA_PROFILE_DIR`, `RUA_PROJECT_NAME`,
  `RUA_PROJECT_DIR` (this checkout), `RUA_GPU_TARGET`, `RUA_GPU_ARCH`
  (the target without features), `RUA_BUILD_CONFIG`, `RUA_CALL_TREE`,
  `RUA_CALL_TREE_MATCH`, `RUA_TOP`, and `RUA_BUILD_JOBS` with `--jobs`;
- while a commit is measured: `RUA_KEY`, `RUA_WORKTREE`, `RUA_SOURCE_DIR`,
  `RUA_BUILD_DIR`, `RUA_CACHE_DIR`, `RUA_CSV`, `RUA_BUILD_LOG`,
  `RUA_SUMMARY_LOG` (the remark lines);
- in `rua_report`: `RUA_KEY_1`, `RUA_CACHE_DIR_1`, and `RUA_KEY_2`,
  `RUA_CACHE_DIR_2` for a comparison (this run's copies of the cache
  entries, to read).

`PYTHONPATH` includes this directory, so a Python collector can
`import resource_usage_to_csv` and reuse `parse_log()` (or `parse_lines()`
for lines it has), `FIELDS`, `strip_paths()` and `demangle_all()`. A collector may add columns of its
own; they stay in `res-<key>.csv`, while the diffs and the dashboard read
the standard ones. Helpers a hook can call:

- `rua_default_collect`: the remarks into `$RUA_CSV`;
- `rua_measure_bitcode <file.bc> <variant>`: backend-compile a device bitcode
  library for the target at `-O3`, as an application linking it would, and
  write `res-<key>@<variant>.csv`. Any `res-<key>@<variant>.csv` a collector
  writes is diffed and dashboarded on its own, in `variant-<variant>/`; one
  only the newer (or older) commit has gets that commit's snapshot there;
- `rua_find_llvm_tool <name>`: an LLVM tool from the toolchain that built
  `$RUA_BUILD_DIR`.

## Files

| File | |
| --- | --- |
| `resource_usage_compare.sh` | The driver: worktrees, builds, cache, reports |
| `resource_usage_to_csv.py` | Remark log to CSV; the default collector and a library for project collectors |
| `resource_usage_diff.py` | Two CSVs to one text report and, per metric, a diff CSV and chart (`--out-dir`) |
| `resource_usage_dashboard.py` | CSVs (and call trees) to one self-contained HTML file |
| `resource_call_tree.py` | Call trees, dynamic-stack causes, VGPR hotspots and diffs from AMDGPU assembly; `link` LTO-links probe kernels against a device bitcode library |
| `init_project.sh`, `template/` | Scaffolding for a new project |
| `tests/` | pytest suite; see [Development](#development) |

## Projects using it

| Project | Profile | Notes |
| --- | --- | --- |
| RCCL | `projects/rccl/tools/resource-usage-analysis/` | Own collector: dispatcher kernels from `device-<arch>.elf`, the device linker's aggregate, call trees from `--keep-temps` assembly |
| hipFile | `projects/hipfile/tools/resource-usage-analysis/` | Just the three generated files |

## Development

The Python is type-annotated, formatted with black and checked with
`mypy --strict` (settings in `pyproject.toml`). The tools run on Python
3.9+; the development tools in `requirements-dev.txt` need 3.10+. From this
directory:

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements-dev.txt
.venv/bin/black --check .
.venv/bin/mypy
.venv/bin/python -m pytest
```

The tests need no GPU. `tests/test_resource_usage_compare.py` runs
`resource_usage_compare.sh` end to end on a throwaway git repository whose
"build" prints canned remarks, so it needs bash and git (and `flock` for the
concurrency tests); `tests/test_init_project.py` runs `init_project.sh`. The
`link`, `hotspots` and `opt` tests in `tests/test_resource_call_tree.py`
need ROCm's LLVM tools, and the tests that check demangled names need
`llvm-cxxfilt` (found as the tools find it: under `$ROCM_PATH` or
`$THEROCK_TOOLCHAIN_ROOT`, then on `PATH`); the check that the dashboard's
JavaScript compiles needs `quickjs`, and the check that `init_project.sh`'s
files pass shellcheck
needs `shellcheck` (on `PATH` or next to the Python running the tests,
where `requirements-dev.txt` installs it). Each is skipped without what it
needs. The shell scripts start with `#!/usr/bin/env bash`, which some
projects require (hipFile's AGENTS.md). `tests/fixtures/README.md` says how
the fixtures were made.
