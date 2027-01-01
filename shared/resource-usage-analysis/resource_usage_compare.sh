#!/usr/bin/env bash
###############################################################################
# Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT
###############################################################################
# Compare per-kernel GPU resource usage (VGPR/SGPR/AGPR/scratch/LDS/occupancy)
# of a project's device code between two commits, or snapshot one commit.
#
# Works for any project that builds HIP device code with a ROCm clang. A
# project describes itself in a small profile (see README.md, or create one
# with init_project.sh); without one, a CMake project is built with
# template/build_configs/default.
#
# Each commit is built in its own git worktree (sparse -- only the project's
# directory -- when the project sits inside a bigger repository), so the
# working tree, including uncommitted changes, is never touched. Every clang
# invocation of the build gets -Rpass-analysis=kernel-resource-usage through
# CCC_OVERRIDE_OPTIONS, whatever the build system; the remarks become one CSV
# row per kernel occurrence. Measurements are cached per (project, gpu target,
# build config, commit, extra args, compiler, compile-flag environment
# variables and version of these tools) under
#   <work-dir>/resource-usage-analysis/<project>/{cache,reports}
# (and build-cache/ with --keep-build), so a commit is only built once.
#
# Usage:
#   resource_usage_compare.sh [OPTIONS]
#
# Project:
#   --project DIR         Project source directory (default: the nearest
#                         directory at or above the current one that has a
#                         profile, else the git top level). Projects that ship
#                         a profile also ship a wrapper that passes this.
#   --profile FILE        Profile to use instead of the project's own
#                         (<project>/{tools,scripts}/resource-usage-analysis/
#                         profile.sh).
#
# What to compare:
#   --commit1 REF         First commit/branch (default: HEAD, or the
#                         merge-base with --base-branch when --pr is set).
#   --commit2 REF         Second commit/branch, compared against commit1
#                         (default: the PR when --pr is set). Without it or
#                         --pr, commit1 is just snapshotted.
#   --pr NUM              Fetch GitHub PR #NUM from the base branch's remote
#                         and compare it against commit1. Without --commit1,
#                         that is the PR's merge-base with --base-branch,
#                         which is then fetched too, so the merge-base is
#                         taken with its current tip.
#   --base-branch NAME    Base branch for --pr, <remote>/<branch> (default:
#                         the remote's default branch, e.g. origin/develop).
#
# How to build:
#   --gpu-target ARCH     GPU target, one per run (default: the profile's
#                         RUA_DEFAULT_GPU_TARGET, else this machine's GPU).
#   --build-config NAME   Build config script NAME from the profile's
#                         build_configs/ (default: the profile's
#                         RUA_DEFAULT_BUILD_CONFIG, else "default"). Taken
#                         from the commit's own worktree when it has it, else
#                         from this checkout.
#   --config-path PATH    Use this executable build script instead. Absolute,
#                         or relative to the project directory (the commit's
#                         worktree first, then this checkout).
#   --list-configs        List the available build configs and exit.
#   --cmake-arg ARG       Extra cmake argument for both commits (repeatable),
#                         e.g. --cmake-arg -DONLY_FUNCS=AllReduce. Part of the
#                         cache key.
#   --commit1-extra-args ARGS  Extra cmake args for commit1 only, one string
#                         split at whitespace, without quote removal or
#                         globbing (e.g. "-DFOO=ON -DBAR=1"). Part of the
#                         cache key.
#   --commit2-extra-args ARGS  Same, for commit2 only.
#   --jobs N              Build parallelism (default: the build config's own,
#                         typically nproc).
#   --force-rebuild       Rebuild and re-measure even if the commit is cached.
#   --keep-build          Keep the build tree of each commit this run builds
#                         under build-cache/ (default: deleted once measured;
#                         only the measurements are cached and reused).
#   --skip-build          Reuse cached builds (the default; accepted as a
#                         no-op for explicitness).
#
# Reports:
#   --match REGEX         Pin kernels matching this Python regex (demangled
#                         or mangled, case-insensitive) to the top of the text
#                         reports (diff_summary.txt) and PNG charts,
#                         regardless of delta.
#   --top N               Rows in each chart and text report, a positive
#                         integer (default: 50).
#   --call-tree           Also record per-function call trees (own/total VGPR,
#                         scratch, recursion -> dynamic stack) with
#                         resource_call_tree.py; needs a profile with call-tree
#                         support (rua_call_tree) and a fresh build.
#   --call-tree-match RE  Which kernels/functions to record (meaning defined
#                         by the profile; implies --call-tree).
#   --work-dir DIR        Root for resource-usage-analysis/ (default: the
#                         directory containing the git checkout, i.e. outside
#                         every repository).
#   --output-dir DIR      Report directory (default:
#                         <work-dir>/resource-usage-analysis/<project>/reports/
#                         <gpu>-<config>-<key1>[-vs-<key2>]). Must be empty or
#                         a previous report directory (it has a .rua-report
#                         file), which is cleared completely.
#
# Every report has a self-contained resource_dashboard.html (and, for a
# comparison, the text reports in diff_summary.txt).
#
# Examples (from inside the project, or with --project):
#   resource_usage_compare.sh --commit1 HEAD~1 --commit2 HEAD
#   resource_usage_compare.sh --pr 1234 --gpu-target gfx942
#   resource_usage_compare.sh --commit2 HEAD --commit2-extra-args "-DFOO=ON"
###############################################################################
set -euo pipefail
# Without this, command substitution runs in a subshell with errexit silently
# unset, so a failing command inside measure_commit wouldn't stop the script.
shopt -s inherit_errexit

RUA_HOME="$(cd "$(dirname "$(realpath "${BASH_SOURCE[0]}")")" && pwd)"
export RUA_HOME
# Bump when cached measurements from an older version of these tools must not
# be reused (the profile can add its own RUA_COLLECT_VERSION).
RUA_CACHE_VERSION=2

COMMIT_1=""
COMMIT_2=""
GPU_TARGET=""
BUILD_CONFIG=""
CONFIG_PATH=""
LIST_CONFIGS=false
COMMIT1_EXTRA_ARGS=""
COMMIT2_EXTRA_ARGS=""
CMAKE_ARGS=()
JOBS=""
PR_NUM=""
BASE_BRANCH=""
FORCE_REBUILD=false
KEEP_BUILD=false
MATCH=""
TOP_N=50
OUTPUT_DIR=""
WORK_DIR=""
CALL_TREE=false
CALL_TREE_MATCH=""
PROJECT_ARG=""
PROFILE_ARG=""

_die() { echo "ERROR: $*" >&2; exit 1; }

_need_arg() {
  # $1 = flag name, $2 = remaining arg count (including the flag itself)
  [[ "$2" -ge 2 ]] || _die "$1 requires an argument"
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --project)            _need_arg "$1" "$#"; PROJECT_ARG="$2";        shift 2 ;;
    --profile)            _need_arg "$1" "$#"; PROFILE_ARG="$2";        shift 2 ;;
    --commit1)            _need_arg "$1" "$#"; COMMIT_1="$2";           shift 2 ;;
    --commit2)            _need_arg "$1" "$#"; COMMIT_2="$2";           shift 2 ;;
    --pr)                 _need_arg "$1" "$#"; PR_NUM="$2";             shift 2 ;;
    --base-branch)        _need_arg "$1" "$#"; BASE_BRANCH="$2";        shift 2 ;;
    --gpu-target)         _need_arg "$1" "$#"; GPU_TARGET="$2";         shift 2 ;;
    --build-config)       _need_arg "$1" "$#"; BUILD_CONFIG="$2";       shift 2 ;;
    --config-path)        _need_arg "$1" "$#"; CONFIG_PATH="$2";        shift 2 ;;
    --cmake-arg)          _need_arg "$1" "$#"; CMAKE_ARGS+=("$2");      shift 2 ;;
    --commit1-extra-args) _need_arg "$1" "$#"; COMMIT1_EXTRA_ARGS="$2"; shift 2 ;;
    --commit2-extra-args) _need_arg "$1" "$#"; COMMIT2_EXTRA_ARGS="$2"; shift 2 ;;
    --jobs)               _need_arg "$1" "$#"; JOBS="$2";               shift 2 ;;
    --match)              _need_arg "$1" "$#"; MATCH="$2";              shift 2 ;;
    --top)                _need_arg "$1" "$#"; TOP_N="$2";              shift 2 ;;
    --output-dir)         _need_arg "$1" "$#"; OUTPUT_DIR="$2";         shift 2 ;;
    --work-dir)           _need_arg "$1" "$#"; WORK_DIR="$2";           shift 2 ;;
    --call-tree-match)    _need_arg "$1" "$#"; CALL_TREE_MATCH="$2"; CALL_TREE=true; shift 2 ;;
    --call-tree)     CALL_TREE=true;     shift ;;
    --list-configs)  LIST_CONFIGS=true;  shift ;;
    --skip-build)    shift ;;
    --force-rebuild) FORCE_REBUILD=true; shift ;;
    --keep-build)    KEEP_BUILD=true;    shift ;;
    -h|--help)
      sed -n '7,/^#####/p' "${BASH_SOURCE[0]}" | head -n -1 | sed 's/^# \{0,1\}//'
      exit 0 ;;
    *) _die "unknown option: $1 (see --help)" ;;
  esac
done

# Checked now, not by resource_usage_diff.py once both commits are built. It
# compiles --match with Python's re, ignoring case.
[[ "$TOP_N" =~ ^[1-9][0-9]*$ ]] || _die "--top $TOP_N is not a positive integer"
if [[ -n "$MATCH" ]]; then
  python3 -I -c '
import re
import sys

try:
    re.compile(sys.argv[1], re.IGNORECASE)
except re.error as e:
    sys.exit(f"ERROR: --match {sys.argv[1]} is not a valid regex: {e}")
' "$MATCH"
fi

###############################################################################
# Project and profile discovery
###############################################################################

# Where a project keeps its profile, relative to the project directory.
PROFILE_LOCATIONS=(tools/resource-usage-analysis scripts/resource-usage-analysis)

# _profile_in <dir> -> <dir>/<location>/profile.sh, if any.
_profile_in() {
  local loc
  for loc in "${PROFILE_LOCATIONS[@]}"; do
    if [[ -f "$1/$loc/profile.sh" ]]; then
      echo "$1/$loc/profile.sh"
      return
    fi
  done
}

if [[ -n "$PROJECT_ARG" ]]; then
  [[ -d "$PROJECT_ARG" ]] || _die "--project $PROJECT_ARG is not a directory"
  PROJECT_DIR="$(cd -- "$PROJECT_ARG" && pwd)"
else
  # Nearest directory with a profile, walking up from here to the git top level.
  _top="$(git rev-parse --show-toplevel 2>/dev/null)" ||
    _die "not inside a git checkout; pass --project DIR"
  PROJECT_DIR=""
  _dir="$PWD"
  while :; do
    if [[ -n "$(_profile_in "$_dir")" ]]; then
      PROJECT_DIR="$_dir"
      break
    fi
    [[ "$_dir" == "$_top" || "$_dir" == / ]] && break
    _dir="$(dirname "$_dir")"
  done
  PROJECT_DIR="${PROJECT_DIR:-$_top}"
fi
git -C "$PROJECT_DIR" rev-parse --git-dir >/dev/null 2>&1 ||
  _die "$PROJECT_DIR is not in a git checkout"
GIT_TOP="$(git -C "$PROJECT_DIR" rev-parse --show-toplevel)"
# The project relative to the git top level: "" when the project is its own
# repository, "projects/foo/" inside a monorepo. The same tree inside a
# commit's worktree is "$worktree/$PROJECT_GIT_PREFIX".
PROJECT_GIT_PREFIX="$(git -C "$PROJECT_DIR" rev-parse --show-prefix)"

if [[ -n "$PROFILE_ARG" ]]; then
  [[ -f "$PROFILE_ARG" ]] || _die "--profile $PROFILE_ARG not found"
  PROFILE="$(realpath -- "$PROFILE_ARG")"
else
  PROFILE="$(_profile_in "$PROJECT_DIR")"
fi

# Profile settings (all optional; see README.md and template/profile.sh).
RUA_PROJECT_NAME=""
RUA_DEFAULT_GPU_TARGET=""
RUA_DEFAULT_BUILD_CONFIG="default"
RUA_GPU_TARGET_CMAKE_VARS=""
RUA_BUILD_CONFIG_DIRS=()
RUA_SPARSE_PATHS=()
RUA_SUBMODULES=false
RUA_CALL_TREE_CMAKE_ARGS=()
RUA_CALL_TREE_FINGERPRINT=""
RUA_DASHBOARD_NOTES_HTML=""
RUA_CALL_TREE_LEGEND_HTML=""
RUA_COLLECT_VERSION=""
RUA_PROFILE_DIR=""
[[ -n "$PROFILE" ]] && RUA_PROFILE_DIR="$(dirname "$PROFILE")"
export RUA_HOME RUA_PROFILE_DIR RUA_PROJECT_DIR="$PROJECT_DIR"
if [[ -n "$PROFILE" ]]; then
  # shellcheck source=/dev/null
  source "$PROFILE"
fi

# _cmake_project_name <dir> -> the first project() name in <dir>/CMakeLists.txt
_cmake_project_name() {
  [[ -f "$1/CMakeLists.txt" ]] || return 0
  sed -n -E 's/^[[:space:]]*project[[:space:]]*\([[:space:]]*"?([A-Za-z0-9_.+-]+).*/\1/Ip' \
    "$1/CMakeLists.txt" | head -n 1
}
PROJECT_NAME="${RUA_PROJECT_NAME:-$(_cmake_project_name "$PROJECT_DIR")}"
PROJECT_NAME="${PROJECT_NAME:-$(basename "$PROJECT_DIR")}"

# Build config directories, each absolute or relative to the project
# directory. Default: build_configs/ next to the profile.
if (( ${#RUA_BUILD_CONFIG_DIRS[@]} == 0 )); then
  if [[ -n "$RUA_PROFILE_DIR" ]]; then
    case "$RUA_PROFILE_DIR/" in
      "$PROJECT_DIR"/*) RUA_BUILD_CONFIG_DIRS=("${RUA_PROFILE_DIR#"$PROJECT_DIR"/}/build_configs") ;;
      *)                RUA_BUILD_CONFIG_DIRS=("$RUA_PROFILE_DIR/build_configs") ;;
    esac
  else
    RUA_BUILD_CONFIG_DIRS=("$RUA_HOME/template/build_configs")
  fi
fi
# Without a profile we don't know which variable the project reads its GPU
# targets from; setting the common ones only costs an "unused variable" note.
if [[ -z "$RUA_GPU_TARGET_CMAKE_VARS" ]]; then
  if [[ -n "$PROFILE" ]]; then
    RUA_GPU_TARGET_CMAKE_VARS="GPU_TARGETS"
  else
    RUA_GPU_TARGET_CMAKE_VARS="GPU_TARGETS CMAKE_HIP_ARCHITECTURES"
  fi
fi

# _config_dirs <root> -> each build config dir resolved against <root>
_config_dirs() {
  local d
  for d in "${RUA_BUILD_CONFIG_DIRS[@]}"; do
    if [[ "$d" = /* ]]; then echo "$d"; else echo "$1/$d"; fi
  done
}

if [[ "$LIST_CONFIGS" == true ]]; then
  echo "Build configs for $PROJECT_NAME${PROFILE:+ (profile: $PROFILE)}:"
  while IFS= read -r d; do
    [[ -d "$d" ]] || continue
    find "$d" -maxdepth 1 -type f -perm -u+x ! -name '_*' -printf '  %f\n' | sort
  done < <(_config_dirs "$PROJECT_DIR")
  exit 0
fi

###############################################################################
# Defaults derived from the environment
###############################################################################

# _detect_gpu_target -> the first GPU on this machine, if any.
_detect_gpu_target() {
  local rocm="${ROCM_PATH:-/opt/rocm}" tool out
  for tool in "$rocm/lib/llvm/bin/amdgpu-arch" "$rocm/llvm/bin/amdgpu-arch" \
              "$(command -v amdgpu-arch || true)" "$rocm/bin/rocm_agent_enumerator" \
              "$(command -v rocm_agent_enumerator || true)"; do
    [[ -n "$tool" && -x "$tool" ]] || continue
    out="$("$tool" 2>/dev/null || true)"
    out="$(grep -E '^gfx[0-9a-f]+' <<<"$out" | grep -v '^gfx000$' | head -n 1 || true)"
    if [[ -n "$out" ]]; then
      echo "$out"
      return 0
    fi
  done
  return 0
}
if [[ -z "$GPU_TARGET" ]]; then
  GPU_TARGET="${RUA_DEFAULT_GPU_TARGET:-$(_detect_gpu_target)}"
  [[ -n "$GPU_TARGET" ]] || _die "no GPU found to default to; pass --gpu-target (e.g. gfx950)"
fi
# Base arch without target-ID features (gfx950:sramecc+:xnack- -> gfx950).
GPU_ARCH="${GPU_TARGET%%:*}"

if [[ -z "$BASE_BRANCH" ]]; then
  BASE_BRANCH="$(git -C "$PROJECT_DIR" rev-parse --abbrev-ref origin/HEAD 2>/dev/null || true)"
  if [[ -z "$BASE_BRANCH" || "$BASE_BRANCH" == origin/HEAD ]]; then
    BASE_BRANCH=""
    for b in origin/develop origin/main origin/master; do
      if git -C "$PROJECT_DIR" rev-parse --verify -q "$b" >/dev/null; then
        BASE_BRANCH="$b"
        break
      fi
    done
  fi
fi

BUILD_CONFIG="${BUILD_CONFIG:-$RUA_DEFAULT_BUILD_CONFIG}"
# Distinguishes cache/build/report dirs between the two ways of naming a
# build, so a --config-path run never reuses a --build-config run's cache.
# Its readable part is the path's last 40 characters (the names made from it
# must fit in a file name), each one outside [A-Za-z0-9._-] turned into "_".
# That is lossy (cfg/x and cfg_x, paths that end alike), so a hash of the
# path as given follows it.
if [[ -n "$CONFIG_PATH" ]]; then
  _readable="$(printf '%s' "$CONFIG_PATH" | tr -c 'A-Za-z0-9._-' '_')"
  # ${_readable: -40} would be empty for a shorter one.
  (( ${#_readable} <= 40 )) || _readable="${_readable: -40}"
  CONFIG_LABEL="path-$_readable-$(printf '%s' "$CONFIG_PATH" | sha256sum | cut -c1-7)"
else
  CONFIG_LABEL="$BUILD_CONFIG"
fi

# _abspath <var> <path>: sets <var> to <path>, absolute, with every symlink
# resolved (realpath -m), and its last name's trailing newlines, which $(...)
# would drop, kept.
_abspath() {
  local p
  p="$(realpath -m -- "$2" && printf x)" || _die "cannot resolve the path $2"
  printf -v "$1" '%s' "${p%$'\n'x}"
}

# Resolved whole, so the check that the report directory does not contain it
# sees where it really is (<work-dir>/resource-usage-analysis can be a link).
_abspath WORK_ROOT "${WORK_DIR:-$(dirname "$GIT_TOP")}/resource-usage-analysis/$PROJECT_NAME"
BUILD_CACHE="$WORK_ROOT/build-cache"
RESULT_CACHE="$WORK_ROOT/cache"

if [[ "$CALL_TREE" == true ]] && ! declare -F rua_call_tree >/dev/null; then
  _die "--call-tree: ${PROFILE:-this project (no profile)} has no rua_call_tree hook"
fi

# Added to every clang invocation of the build; none of it changes code
# generation. The leading '#' keeps clang from printing each edit.
# -fno-caret-diagnostics keeps source excerpts out of the log.
# -Wno-unused-command-line-argument keeps these flags from adding an
# "argument unused" warning to every link and assembler step (in this build,
# it also hides that warning for the project's own flags).
# -fdebug-compilation-dir=/ makes clang record absolute source paths. Remarks
# printed when device code is linked (-fgpu-rdc, LTO) take their location
# from that record, and clang otherwise records a path relative to the
# directory the source file and the build directory share (when that is
# more than /), which --strip-prefix can't recognize.
REMARK_OVERRIDE="# +-Rpass-analysis=kernel-resource-usage +-fno-caret-diagnostics"
REMARK_OVERRIDE+=" +-Wno-unused-command-line-argument +-fdebug-compilation-dir=/"
REMARK_KEYS='(Function Name|TotalSGPRs|VGPRs|AGPRs|ScratchSize \[bytes/lane\]|Dynamic Stack|Occupancy \[waves/SIMD\]|SGPRs Spill|VGPRs Spill|LDS Size \[bytes/block\]):'
# The build tool's progress lines ("[ 68%] Linking ..." from make, "[12/345]
# ..." from ninja), kept in the summary log: they name the build step each
# remark block comes from. Must match resource_usage_to_csv.py's BUILD_STEP_RE.
BUILD_STEP_RE='^\[( *[0-9]+%|[0-9]+/[0-9]+)\] '

# Must match resource_usage_diff.py's NUMERIC_COLS (the valid --sort-by values).
SORT_BY_TYPE=(
  "VGPRs" "TotalSGPRs" "AGPRs" "ScratchBytesPerLane"
  "OccupancyWavesPerSIMD" "SGPRsSpill" "VGPRsSpill" "LDSBytesPerBlock"
)

export RUA_PROJECT_NAME="$PROJECT_NAME"
export RUA_GPU_TARGET="$GPU_TARGET" RUA_GPU_ARCH="$GPU_ARCH" RUA_BUILD_CONFIG="$CONFIG_LABEL"
export RUA_CALL_TREE="$CALL_TREE" RUA_CALL_TREE_MATCH="$CALL_TREE_MATCH" RUA_TOP="$TOP_N"
# Only with --jobs, so a build config's own default (e.g. a cap) applies otherwise.
[[ -n "$JOBS" ]] && export RUA_BUILD_JOBS="$JOBS"
# Project collectors can `import resource_usage_to_csv` etc.
export PYTHONPATH="$RUA_HOME${PYTHONPATH:+:$PYTHONPATH}"

###############################################################################
# Helpers available to profile hooks
###############################################################################

# rua_find_llvm_tool <name> -> path of an LLVM tool from the toolchain that
# built $RUA_BUILD_DIR (its CMakeCache compilers), else ROCm, else PATH.
rua_find_llvm_tool() {
  local name="$1" var compiler dir
  local -a dirs=()
  if [[ -n "${RUA_BUILD_DIR:-}" && -f "$RUA_BUILD_DIR/CMakeCache.txt" ]]; then
    for var in CMAKE_HIP_COMPILER CMAKE_CXX_COMPILER; do
      compiler="$(sed -n -E "s/^$var:[A-Z]+=(.+)$/\\1/p" "$RUA_BUILD_DIR/CMakeCache.txt" | head -n 1)"
      [[ -n "$compiler" && -e "$compiler" ]] && dirs+=("$(dirname "$(realpath "$compiler")")")
    done
  fi
  local rocm="${ROCM_PATH:-/opt/rocm}"
  dirs+=("$rocm/lib/llvm/bin" "$rocm/llvm/bin")
  [[ -n "${THEROCK_TOOLCHAIN_ROOT:-}" ]] && dirs+=("$THEROCK_TOOLCHAIN_ROOT/lib/llvm/bin")
  for dir in "${dirs[@]}"; do
    if [[ -x "$dir/$name" ]]; then
      echo "$dir/$name"
      return 0
    fi
  done
  command -v "$name" || { echo "ERROR: $name not found (set ROCM_PATH)" >&2; return 1; }
}

# rua_default_collect: the remarks in $RUA_SUMMARY_LOG -> $RUA_CSV.
rua_default_collect() {
  python3 "$RUA_HOME/resource_usage_to_csv.py" \
    --log "$RUA_SUMMARY_LOG" \
    --arch "$RUA_GPU_TARGET" --build-config "$RUA_BUILD_CONFIG" --commit "$RUA_KEY" \
    --strip-prefix "$RUA_SOURCE_DIR/" --strip-prefix "$RUA_WORKTREE/" \
    --strip-prefix "$RUA_BUILD_DIR/" --out "$RUA_CSV"
}

# rua_measure_bitcode <file.bc> <variant>: backend-compile a device bitcode
# file (e.g. a library shipped as LLVM bitcode, whose instruction selection
# normally only happens when an application links it) for $RUA_GPU_TARGET at
# -O3, and write its kernels' resource usage to the variant CSV
# res-<key>@<variant>.csv, which gets its own diff and dashboard. Rows keep
# the source location when the bitcode has one (a bitcode compile that saw
# the remark flag, e.g. through CCC_OVERRIDE_OPTIONS, tracks locations);
# otherwise their source is "<bitcode>".
rua_measure_bitcode() {
  local bc="$1" variant="$2" clangxx tmp
  clangxx="$(rua_find_llvm_tool clang++)"
  tmp="$(mktemp -d)"
  echo "  [$variant] backend-compiling $(basename "$bc") for $RUA_GPU_TARGET at -O3..." >&2
  # Without -O, clang code-generates an IR input at -O0 (no optimization,
  # fast register allocation): numbers no application linking it would get.
  if ! "$clangxx" -target amdgcn-amd-amdhsa -mcpu="$RUA_GPU_TARGET" -O3 \
      -Rpass-analysis=kernel-resource-usage -c "$bc" -o "$tmp/out.o" 2>"$tmp/raw.log"; then
    cat "$tmp/raw.log" >&2
    rm -rf "$tmp"
    echo "ERROR: backend compile of $bc failed" >&2
    return 1
  fi
  # Backend-only remarks: "remark: <loc>: <Key>: <value> [-Rpass-analysis=...]"
  sed -E -e 's/^remark: //' -e 's/ \[-Rpass-analysis=kernel-resource-usage\]$//' \
    -e 's/^<unknown>:0:0:/<bitcode>:0:0:/' "$tmp/raw.log" |
    grep -a -E "$REMARK_KEYS" >"$tmp/summary.log" || true
  local rc=0
  python3 "$RUA_HOME/resource_usage_to_csv.py" --log "$tmp/summary.log" \
    --arch "$RUA_GPU_TARGET" --build-config "$RUA_BUILD_CONFIG@$variant" --commit "$RUA_KEY" \
    --strip-prefix "$RUA_SOURCE_DIR/" --strip-prefix "$RUA_WORKTREE/" \
    --strip-prefix "$RUA_BUILD_DIR/" \
    --out "$RUA_CACHE_DIR/res-$RUA_KEY@$variant.csv" --top 0 || rc=$?
  rm -rf "$tmp"
  return $rc
}

###############################################################################
# Build and measure one commit
###############################################################################

# What measure_commit has made, so an EXIT trap can remove it when the
# measurement fails or is interrupted: the commit's worktree and (without
# --keep-build) its build tree. The cache entry keeps what the measurement
# wrote so far (the build log, maybe a CSV), but only an entry with the
# COMPLETE_MARKER file, which measure_commit writes last, is reused: a later
# run measures this commit again.
COMPLETE_MARKER="complete"
CURRENT_WORKTREE=""
CURRENT_BUILD_DIR=""
_cleanup_measurement() {
  if [[ -n "$CURRENT_WORKTREE" ]]; then
    git -C "$PROJECT_DIR" worktree remove --force "$CURRENT_WORKTREE" 2>/dev/null || true
    # Still there when `git worktree add` itself failed.
    rm -rf "$CURRENT_WORKTREE"
    CURRENT_WORKTREE=""
  fi
  if [[ -n "$CURRENT_BUILD_DIR" && "$KEEP_BUILD" == false ]]; then
    rm -rf "$CURRENT_BUILD_DIR"
  fi
  CURRENT_BUILD_DIR=""
}

# _cache_key_suffix [<extra arg>...] -> "-<readable tag>_<hash>" for the
# --cmake-arg values and a commit's extra cmake args, so "same sha, different
# build" never collide; the hash is of the exact arguments, since the tag
# alone is lossy: each one as it is, ended by a NUL (printf %q would spell
# one differently in another locale), and each list with its length in
# front, so where one ends is part of the hash too: --cmake-arg "A B" (one
# argument for both commits) is not --commit1-extra-args "A B" (two for
# commit1).
# No arguments -> empty output.
_cache_key_suffix() {
  (( ${#CMAKE_ARGS[@]} + $# )) || return 0
  local tag hash
  hash="$(printf '%s\0' "${#CMAKE_ARGS[@]}" "${CMAKE_ARGS[@]}" "$#" "$@" | sha256sum | cut -c1-7)"
  tag="$(printf '%s ' "${CMAKE_ARGS[@]}" "$@" | tr -c 'A-Za-z0-9' '_' | sed 's/_\+/_/g; s/^_//')"
  tag="${tag:0:32}"
  echo "-${tag%_}_$hash"
}

# _compiler_id <command or path> -> "<real path> <first line of --version>".
# The version comes from the command as named: e.g. amdclang++ is a link to
# a multi-tool binary that only acts as clang++ under that name.
_compiler_id() {
  local c
  c="$(command -v "$1" 2>/dev/null)" || return 0
  echo "$(realpath "$c") $("$c" --version 2>/dev/null | head -n 1)"
}

# The compilers cached measurements must have been made with: a ROCm upgrade,
# or a switch to another installed toolchain, changes codegen and would
# otherwise show up as a difference between a cached base and a freshly built
# PR. Which compiler a build ends up with is only known once it has
# configured, so this covers what selects one: CMake's CC/CXX/HIPCXX, the
# HIP_* variables hipcc reads, ROCm's clang++ (ROCM_PATH) and the
# amdclang++/hipcc on PATH. The compilers a build did use are recorded as
# well (_record_compilers), and a comparison warns when its sides' differ.
_toolchain_id() {
  local var val clangxx cmd
  for var in CC CXX HIPCXX HIP_PATH HIP_CLANG_PATH; do
    val="${!var:-}"
    [[ -n "$val" ]] || continue
    case "$var" in
      HIP_*) echo "$var=$val" ;;
      *)     echo "$var=$val $(_compiler_id "${val%% *}")" ;;
    esac
  done
  if clangxx="$(RUA_BUILD_DIR="" rua_find_llvm_tool clang++ 2>/dev/null)"; then
    _compiler_id "$clangxx"
  fi
  for cmd in amdclang++ hipcc; do
    _compiler_id "$cmd"
  done
}

# _record_compilers <build dir>: the compilers a CMake build was configured
# with, one "<variable> <real path> <version>" line each.
_record_compilers() {
  local cache="$1/CMakeCache.txt" var c
  [[ -f "$cache" ]] || return 0
  for var in CMAKE_HIP_COMPILER CMAKE_CXX_COMPILER; do
    c="$(sed -n -E "s/^$var:[A-Z]+=(.+)$/\\1/p" "$cache" | head -n 1)"
    [[ -n "$c" ]] && echo "$var $(_compiler_id "$c")"
  done
  return 0
}

# Environment variables that change what a fresh configure (every build here
# is one) and its compiles produce: CMake takes its initial compile and link
# flags and build type from them, clang its include paths, hipcc the flags it
# appends.
BUILD_ENV_VARS=(CFLAGS CXXFLAGS CPPFLAGS HIPFLAGS LDFLAGS CPATH C_INCLUDE_PATH
                CPLUS_INCLUDE_PATH HIPCC_COMPILE_FLAGS_APPEND
                HIPCC_LINK_FLAGS_APPEND CMAKE_BUILD_TYPE)

# _build_env -> "<name>=<value>" for each of BUILD_ENV_VARS that is set.
_build_env() {
  local var
  for var in "${BUILD_ENV_VARS[@]}"; do
    [[ -z "${!var:-}" ]] || echo "$var=${!var}"
  done
}

# _cache_meta -> what a cached measurement must have been made with: the
# version of these tools and of the profile's collector, the toolchain and
# the build environment. Its hash names the directory of all measurements
# made with it (CACHE_GENERATION), so measurements with another toolchain,
# environment or tool version sit next to them instead of replacing them.
_cache_meta() {
  echo "rua-$RUA_CACHE_VERSION ${RUA_COLLECT_VERSION:-0}"
  [[ -z "$TOOLCHAIN_ID" ]] || echo "$TOOLCHAIN_ID"
  _build_env
}

# _resolve_build_config <worktree project dir> -> the build script to run.
_resolve_build_config() {
  local wsrc="$1" candidate
  local -a candidates=()
  if [[ -n "$CONFIG_PATH" ]]; then
    if [[ "$CONFIG_PATH" = /* ]]; then
      candidates=("$CONFIG_PATH")
    else
      candidates=("$wsrc/$CONFIG_PATH" "$PROJECT_DIR/$CONFIG_PATH")
    fi
  else
    mapfile -t candidates < <(_config_dirs "$wsrc"; _config_dirs "$PROJECT_DIR")
    candidates=("${candidates[@]/%//$BUILD_CONFIG}")
  fi
  for candidate in "${candidates[@]}"; do
    if [[ -f "$candidate" && -x "$candidate" ]]; then
      echo "$candidate"
      return
    fi
  done
  _die "no executable build config; tried: ${candidates[*]} (see --list-configs)"
}

# _git_at_least <major> <minor>
_git_at_least() {
  local major minor
  read -r major minor < <(git --version | sed -E 's/^git version ([0-9]+)\.([0-9]+).*/\1 \2/')
  (( major > $1 || (major == $1 && minor >= $2) ))
}

# _add_worktree <dir> <commit>: a detached worktree of <commit>, with only the
# project (and the profile's RUA_SPARSE_PATHS) checked out when the project is
# part of a bigger repository. The sparse pattern is per worktree (git 2.35+
# keeps it out of the main checkout's config); older git gets a full checkout.
_add_worktree() {
  local worktree="$1" commit="$2"
  if [[ -n "$PROJECT_GIT_PREFIX" ]] && _git_at_least 2 35; then
    git -C "$PROJECT_DIR" worktree add --no-checkout --detach "$worktree" "$commit" >&2
    git -C "$worktree" sparse-checkout set --cone "${PROJECT_GIT_PREFIX%/}" \
      "${RUA_SPARSE_PATHS[@]}" >&2
    git -C "$worktree" checkout --quiet --detach "$commit" >&2
  else
    [[ -n "$PROJECT_GIT_PREFIX" ]] &&
      echo "  note: git older than 2.35; checking out the whole repository" >&2
    git -C "$PROJECT_DIR" worktree add --detach "$worktree" "$commit" >&2
  fi
  if [[ "$RUA_SUBMODULES" == true ]]; then
    git -C "$worktree" submodule update --init --recursive >&2
  fi
}

# Identifies what a cached call tree was produced from, so a stale one is
# rejected instead of silently reused. RUA_CALL_TREE_CMAKE_ARGS are part of
# it but not of the cache key: they may only make the build keep files the
# call tree reads, not change its code, so a --call-tree build measures the
# same as a plain one and both share one cached measurement.
_call_tree_fingerprint() {
  {
    echo "rua-call-tree-2 $GPU_TARGET ${CALL_TREE_MATCH} ${RUA_CALL_TREE_FINGERPRINT}"
    printf '%s\0' "${RUA_CALL_TREE_CMAKE_ARGS[@]}"
  } | sha256sum | cut -d' ' -f1
}

# _call_tree_state <cache_dir> -> "ok", "missing" or "stale"
_call_tree_state() {
  local dir="$1/call-tree"
  if [[ ! -f "$dir/call_tree.json" ]]; then
    echo missing
  elif [[ "$(cat "$dir/fingerprint" 2>/dev/null)" != "$(_call_tree_fingerprint)" ]]; then
    echo stale
  else
    echo ok
  fi
}

# call_tree_json <cache_dir> -> that commit's call-tree JSON, or nothing.
call_tree_json() {
  [[ "$(_call_tree_state "$1")" == ok ]] && echo "$1/call-tree/call_tree.json"
  return 0
}

# _close_lock: in a subshell of measure_commit, close its lock's descriptor,
# so nothing started from here (e.g. a compiler cache server the build
# launches) holds the lock after the measurement is done.
_close_lock() {
  [[ -z "${lock_fd:-}" ]] || exec {lock_fd}>&-
}

# _snapshot <cache_dir> -> this run's copy of a cache entry, hard-linked into
# RUN_DIR (made while the entry's lock is held), which the rest of the run
# reads: another run's --force-rebuild replaces the entry, not the copy.
_snapshot() {
  local snap
  snap="$RUN_DIR/$(basename "$1")"
  [[ -e "$snap" ]] || cp -al "$1" "$snap"
  echo "$snap"
}

# measure_commit <commit> <key> [<extra cmake arg>...] -> prints this run's
# copy of the commit's cache entry (res-<key>.csv and any
# res-<key>@<variant>.csv are in it). <commit> must be a full sha: a ref such
# as HEAD~1 means something else inside the worktree. <key> is the commit's
# short sha and the _cache_key_suffix of the extra args.
measure_commit() {
  local commit="$1" key="$2"
  shift 2
  local name="${GPU_TARGET}-${CONFIG_LABEL}-${key}"
  local build_dir="$BUILD_CACHE/$CACHE_GENERATION/$name"
  local cache_dir="$RESULT_CACHE/$CACHE_GENERATION/$name"
  local csv="$cache_dir/res-${key}.csv"

  # One run at a time per measurement: another run comparing against the
  # same uncached commit would otherwise build into, and delete, the same
  # directories. Held until this function's subshell exits; _close_lock
  # keeps it from processes the build may leave running.
  local lock_fd=""
  mkdir -p "$RESULT_CACHE/$CACHE_GENERATION"
  if command -v flock >/dev/null 2>&1; then
    exec {lock_fd}>"$RESULT_CACHE/$CACHE_GENERATION/.$name.lock"
    if ! flock -n "$lock_fd"; then
      echo "  [$key] waiting for another run that is measuring it..." >&2
      flock "$lock_fd"
    fi
  fi

  if [[ -f "$cache_dir/$COMPLETE_MARKER" && "$FORCE_REBUILD" == false ]]; then
    echo "  [$key] cached -> $cache_dir" >&2
    if [[ "$CALL_TREE" == true ]]; then
      case "$(_call_tree_state "$cache_dir")" in
        missing) echo "  [$key] note: no cached call tree; pass --force-rebuild to make one" >&2 ;;
        stale)   echo "  [$key] note: the cached call tree is for another target, selection or" >&2
                 echo "         profile version; ignoring it (--force-rebuild redoes it)" >&2 ;;
      esac
    fi
    _snapshot "$cache_dir"
    return
  fi

  echo "  [$key] building ($GPU_TARGET / $CONFIG_LABEL${CMAKE_ARGS[*]:+ / ${CMAKE_ARGS[*]}}${*:+ / $*})..." >&2
  # A fresh path: a reused one could still be registered by a killed run.
  local worktree
  worktree="$(mktemp -d "${TMPDIR:-/tmp}/rua-${PROJECT_NAME}-${key}-XXXXXX")"
  # measure_commit runs in a command substitution, which doesn't inherit the
  # main shell's traps: set them here, so a failed measurement cleans up.
  # SIGINT is re-raised as in the main shell (see there); $$ would be the
  # main shell, not this subshell.
  CURRENT_WORKTREE="$worktree"
  trap _cleanup_measurement EXIT
  trap 'exit 129' HUP
  trap 'trap - INT; kill -INT "$BASHPID"' INT
  trap 'exit 143' TERM
  ( _close_lock; _add_worktree "$worktree" "$commit" )
  local src="$worktree/$PROJECT_GIT_PREFIX"
  src="${src%/}"

  local build_config
  build_config="$(_resolve_build_config "$src")"

  local -a cmake_args=()
  local var
  for var in $RUA_GPU_TARGET_CMAKE_VARS; do
    cmake_args+=("-D$var=$GPU_TARGET")
  done
  cmake_args+=("${CMAKE_ARGS[@]}")
  [[ "$CALL_TREE" == true ]] && cmake_args+=("${RUA_CALL_TREE_CMAKE_ARGS[@]}")
  cmake_args+=("$@")

  # A reused build dir can keep stale state across commits; start clean.
  rm -rf "$build_dir" "$cache_dir"
  mkdir -p "$build_dir" "$cache_dir"
  CURRENT_BUILD_DIR="$build_dir"

  export RUA_KEY="$key" RUA_WORKTREE="$worktree" RUA_SOURCE_DIR="$src"
  export RUA_BUILD_DIR="$build_dir" RUA_CACHE_DIR="$cache_dir" RUA_CSV="$csv"
  export RUA_BUILD_LOG="$cache_dir/build.log" RUA_SUMMARY_LOG="$cache_dir/resource_usage_summary.log"
  # Not as an `if` condition: errexit would be off inside the subshell.
  local rc=0
  set +e
  (
    set -e
    _close_lock
    cd "$build_dir"
    if declare -F rua_pre_build >/dev/null; then rua_pre_build >&2; fi
    # This function's stdout is captured by the caller -- the build log goes
    # to stderr only (without the remark lines, which only matter in the
    # log). MAKEFLAGS=-Otarget makes make print each target's
    # output in one piece (ninja always does), so remark blocks of parallel
    # compiles never interleave.
    CCC_OVERRIDE_OPTIONS="$REMARK_OVERRIDE" \
    MAKEFLAGS="${MAKEFLAGS:+$MAKEFLAGS }-Otarget" \
      "$build_config" "${cmake_args[@]}" 2>&1 | tee "$RUA_BUILD_LOG" |
      { grep -a -v -E "$REMARK_KEYS" || true; } >&2
  )
  rc=$?
  set -e
  if (( rc != 0 )); then
    echo "  [$key] the build failed (exit $rc); its log: $RUA_BUILD_LOG" >&2
    exit "$rc"
  fi
  # -a: a build log can have a NUL, with which grep would take it for binary
  # and print none of its lines, or bytes not in the locale's encoding, with
  # which it would leave out the lines that have them.
  grep -a -E "$REMARK_KEYS|$BUILD_STEP_RE" "$RUA_BUILD_LOG" >"$RUA_SUMMARY_LOG" || true
  if ! grep -a -q "Function Name:" "$RUA_SUMMARY_LOG"; then
    echo "  [$key] warning: the build printed no kernel-resource-usage remarks." >&2
    echo "         Was device code compiled by a ROCm clang (CCC_OVERRIDE_OPTIONS reaches" >&2
    echo "         clang only), or was it all up to date from a cache like ccache?" >&2
  fi

  _record_compilers "$build_dir" >"$cache_dir/compilers"

  (
    _close_lock
    cd "$cache_dir"
    if declare -F rua_collect >/dev/null; then rua_collect; else rua_default_collect; fi
  ) >&2
  [[ -f "$csv" ]] || _die "[$key] the collector wrote no $csv"

  if [[ "$CALL_TREE" == true ]]; then
    rm -rf "$cache_dir/call-tree"
    mkdir -p "$cache_dir/call-tree"
    # Not as an `if` condition: errexit would be off inside the hook.
    local rc=0
    set +e
    ( set -e; _close_lock; cd "$cache_dir/call-tree"; rua_call_tree "$cache_dir/call-tree" ) >&2
    rc=$?
    set -e
    if (( rc == 0 )) && [[ -f "$cache_dir/call-tree/call_tree.json" ]]; then
      _call_tree_fingerprint >"$cache_dir/call-tree/fingerprint"
    else
      echo "  [$key] warning: no call tree recorded (see above)" >&2
      rm -rf "$cache_dir/call-tree"
    fi
  fi
  # Last: the collector may have written the CSV and then failed, or been
  # interrupted, which leaves an entry that must not be reused.
  : >"$cache_dir/$COMPLETE_MARKER"
  _cleanup_measurement
  _snapshot "$cache_dir"
}

###############################################################################
# Reports
###############################################################################

# dashboard <out_html> <csv1> <key1> [<csv2> <key2> <diff_csv>] -- uses CT_ARGS
dashboard() {
  local out="$1" csv1="$2" key1="$3" csv2="${4:-}" key2="${5:-}" diff_csv="${6:-}"
  local -a args=(--baseline-csv "$csv1" --baseline-commit "$key1" --project "$PROJECT_NAME")
  [[ -n "$csv2" ]] && args+=(--branch-csv "$csv2" --branch-commit "$key2" --diff-csv "$diff_csv")
  [[ -n "$RUA_DASHBOARD_NOTES_HTML" ]] && args+=(--notes-html "$(_profile_path "$RUA_DASHBOARD_NOTES_HTML")")
  python3 "$RUA_HOME/resource_usage_dashboard.py" "${args[@]}" "${CT_ARGS[@]}" --out "$out" >&2
}

# _profile_path <path> -> absolute, relative paths taken from the profile dir
_profile_path() {
  if [[ "$1" = /* ]]; then echo "$1"; else echo "$RUA_PROFILE_DIR/$1"; fi
}

# diff_set <csv1> <csv2> <out_dir>: res_diff_<Column>.{csv,png} for every
# column, and one text report on all of them on stdout
diff_set() {
  python3 "$RUA_HOME/resource_usage_diff.py" \
    --baseline "$1" --branch "$2" --out-dir "$3" \
    --sort-by "${SORT_BY_TYPE[@]}" --top "$TOP_N" ${MATCH:+"--match=$MATCH"}
}

# variants <cache_dir> <key> [<cache_dir> <key>] -> the variant names of the
# commits' res-<key>@<variant>.csv, each once.
variants() {
  local f
  while (( $# >= 2 )); do
    for f in "$1/res-$2@"*.csv; do
      [[ -f "$f" ]] || continue
      f="$(basename "$f" .csv)"
      echo "${f#res-"$2"@}"
    done
    shift 2
  done | sort -u
}

# run_report_hook <outdir>: the profile's own reports (rua_report).
run_report_hook() {
  if declare -F rua_report >/dev/null; then
    ( cd "$1" && rua_report "$1" ) | tee "$1/project_report.txt"
    [[ -s "$1/project_report.txt" ]] || rm -f "$1/project_report.txt"
  fi
}

if [[ -n "$PR_NUM" ]]; then
  [[ "$PR_NUM" =~ ^[0-9]+$ ]] || _die "--pr $PR_NUM is not a PR number"
  [[ -n "$BASE_BRANCH" ]] || _die "--pr: no base branch found; pass --base-branch (e.g. origin/develop)"
  _remote="${BASE_BRANCH%%/*}"
  _branch="${BASE_BRANCH#*/}"
  if [[ "$_remote" == "$BASE_BRANCH" ]] ||
     ! git -C "$PROJECT_DIR" remote get-url "$_remote" >/dev/null 2>&1; then
    _die "--pr: --base-branch $BASE_BRANCH is not <remote>/<branch> (e.g. origin/develop)"
  fi
  # The PR head goes into a ref only this run uses: FETCH_HEAD is rewritten
  # by every fetch in the repository (another --pr run, an IDE). The base
  # branch comes along, so the merge-base is with its current tip, not with
  # a local copy from the last fetch.
  _pr_ref="refs/rua/pr-$PR_NUM-$$-$RANDOM"
  trap 'git -C "$PROJECT_DIR" update-ref -d "$_pr_ref" 2>/dev/null || true' EXIT
  _refspecs=("+refs/pull/$PR_NUM/head:$_pr_ref")
  _fetching="PR #$PR_NUM"
  if [[ -z "$COMMIT_1" ]]; then
    _refspecs+=("+refs/heads/$_branch:refs/remotes/$BASE_BRANCH")
    _fetching+=" and $_branch"
  fi
  echo "  Fetching $_fetching from $_remote..." >&2
  git -C "$PROJECT_DIR" fetch "$_remote" "${_refspecs[@]}"
  PR_HEAD="$(git -C "$PROJECT_DIR" rev-parse --verify "$_pr_ref^{commit}")"
  git -C "$PROJECT_DIR" update-ref -d "$_pr_ref"
  trap - EXIT
  COMMIT_2="${COMMIT_2:-$PR_HEAD}"
  if [[ -z "$COMMIT_1" ]]; then
    COMMIT_1="$(git -C "$PROJECT_DIR" merge-base "$PR_HEAD" "refs/remotes/$BASE_BRANCH")" ||
      _die "no merge-base between PR #${PR_NUM} and '$BASE_BRANCH' (try --base-branch)"
  fi
else
  COMMIT_1="${COMMIT_1:-HEAD}"
fi

# Both commits as full shas, resolved here (a typo in --commit2 fails now,
# not after commit1's build): measure_commit can't take a ref like HEAD~1,
# which means something else inside the commit's worktree.
FULL_1="$(git -C "$PROJECT_DIR" rev-parse --verify --quiet "$COMMIT_1^{commit}")" ||
  _die "--commit1 $COMMIT_1 is not a commit of $PROJECT_DIR"
SHA_1="$(git -C "$PROJECT_DIR" rev-parse --short=12 "$FULL_1")"
# Each commit's extra args, split once (at whitespace; unlike an unquoted
# $var, read doesn't glob), so its cache key and its build see the same list.
read -r -d '' -a EXTRA_ARGS_1 <<<"$COMMIT1_EXTRA_ARGS" || true
read -r -d '' -a EXTRA_ARGS_2 <<<"$COMMIT2_EXTRA_ARGS" || true
KEY_1="${SHA_1}$(_cache_key_suffix "${EXTRA_ARGS_1[@]}")"
if [[ -n "$COMMIT_2" ]]; then
  FULL_2="$(git -C "$PROJECT_DIR" rev-parse --verify --quiet "$COMMIT_2^{commit}")" ||
    _die "--commit2 $COMMIT_2 is not a commit of $PROJECT_DIR"
  SHA_2="$(git -C "$PROJECT_DIR" rev-parse --short=12 "$FULL_2")"
  KEY_2="${SHA_2}$(_cache_key_suffix "${EXTRA_ARGS_2[@]}")"
fi

# _lock_outdir <dir>: one run at a time writes a report directory; held until
# this run exits. Taken once the measurements are done, so the builds (and
# anything they leave running) don't inherit it.
_lock_outdir() {
  mkdir -p "$1"
  command -v flock >/dev/null 2>&1 || return 0
  exec {OUTDIR_LOCK_FD}<"$1"
  if ! flock -n "$OUTDIR_LOCK_FD"; then
    echo "  waiting for another run that is writing $1..." >&2
    flock "$OUTDIR_LOCK_FD"
  fi
}

# A report directory holds one run's reports and nothing else. Each one this
# tool writes gets this file, and one that has it is cleared completely
# before it is written again, so no file of an earlier report (one a
# profile's rua_report wrote included) passes for part of the new one. A
# non-empty directory without it is not ours to clear, and is refused.
REPORT_MARKER=".rua-report"

# _check_outdir <dir>: dies unless <dir> (absolute and resolved) is an empty
# or a report directory this run can list, write to and enter, or is missing
# and can be made: the nearest existing directory above it is one this run can
# write to, and each name to make below that one fits the file system. Its
# path must leave room for what a run writes in it. Checked, not made, so a
# run that fails the check leaves nothing behind.
_check_outdir() {
  local dir="$1" name name_max path_max
  local -a missing=()
  # A dangling symlink exists, as far as mkdir is concerned. (Not dirname and
  # basename: $(...) would drop a name's trailing newlines.)
  while [[ ! -e "$dir" && ! -L "$dir" ]]; do
    missing+=("${dir##*/}")
    dir="${dir%/*}"
    dir="${dir:-/}"
  done
  if (( ${#missing[@]} == 0 )); then
    [[ -d "$1" ]] || _die "report directory $1 is not a directory"
    [[ -r "$1" && -w "$1" && -x "$1" ]] ||
      _die "cannot use report directory $1: no permission to list, write to or enter it"
    if [[ ! -e "$1/$REPORT_MARKER" ]] &&
       [[ -n "$(find "$1" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
      _die "$1 is not empty and has no $REPORT_MARKER, so it is not a report directory;" \
           "pass --output-dir with an empty directory, or a previous report directory" \
           "(it is cleared)"
    fi
  else
    [[ -d "$dir" ]] || _die "cannot make report directory $1: $dir is not a directory"
    # (Without search permission, what is below $dir looks missing even if not.)
    [[ -x "$dir" ]] || _die "cannot reach report directory $1: no permission to enter $dir"
    [[ -w "$dir" ]] || _die "cannot make report directory $1: no permission to write to $dir"
  fi
  name_max="$(getconf NAME_MAX "$dir" 2>/dev/null)" || name_max=""
  if [[ "$name_max" =~ ^[0-9]+$ ]]; then
    for name in "${missing[@]}"; do
      (( $(printf '%s' "$name" | wc -c) <= name_max )) ||
        _die "cannot make report directory $1: the name $name is longer than the" \
             "$name_max bytes the file system allows"
    done
  else
    name_max=255  # (the usual one, for the room below)
  fi
  # Room for the deepest path this tool writes in it, variant-<v>/<file>:
  # two more names of up to NAME_MAX bytes, each after a '/'. PATH_MAX
  # counts the terminating NUL.
  path_max="$(getconf PATH_MAX "$dir" 2>/dev/null)" || path_max=""
  if [[ "$path_max" =~ ^[0-9]+$ ]]; then
    (( $(printf '%s' "$1" | wc -c) + 2 * (1 + name_max) < path_max )) ||
      _die "cannot use report directory $1: its path leaves no room for the files" \
           "a run writes in it within the $path_max bytes the system allows"
  fi
}

# _prepare_outdir <dir>: the report directory, locked, marked, and cleared of
# everything else (the directory itself stays: it carries the lock).
_prepare_outdir() {
  _lock_outdir "$1"
  # Again, right before clearing it: something may have written it while the
  # commits were being built.
  _check_outdir "$1"
  : >"$1/$REPORT_MARKER"
  find "$1" -mindepth 1 -maxdepth 1 ! -name "$REPORT_MARKER" -exec rm -rf {} +
}

# The report directory, checked before this run makes anything (the work
# directory included). Resolved (a symlink is the directory it points to:
# that is what is cleared and written).
if [[ -n "$COMMIT_2" ]]; then
  _abspath OUTDIR "${OUTPUT_DIR:-$WORK_ROOT/reports/${GPU_TARGET}-${CONFIG_LABEL}-${KEY_1}-vs-${KEY_2}}"
else
  _abspath OUTDIR "${OUTPUT_DIR:-$WORK_ROOT/reports/${GPU_TARGET}-${CONFIG_LABEL}-${KEY_1}}"
fi
# Clearing it would delete the builds and caches.
[[ "$WORK_ROOT/" != "${OUTDIR%/}/"* ]] ||
  _die "the report directory $OUTDIR contains the work directory $WORK_ROOT"
_check_outdir "$OUTDIR"

TOOLCHAIN_ID="$(_toolchain_id)"
CACHE_GENERATION="$(_cache_meta | sha256sum | cut -c1-8)"
mkdir -p "$RESULT_CACHE/$CACHE_GENERATION"
_cache_meta >"$RESULT_CACHE/$CACHE_GENERATION/meta"

# This run's snapshots of the cache entries it reads (see _snapshot). One a
# killed (SIGKILL) run leaves behind can be deleted.
RUN_DIR="$(mktemp -d "$RESULT_CACHE/.run-XXXXXX")"
trap 'rm -rf "$RUN_DIR"' EXIT
trap 'exit 129' HUP
# Killed by the SIGINT (bash still runs the EXIT trap), not "exit 130": a
# shell running this one, e.g. in a loop, stops on Ctrl-C only when its child
# died of it.
trap 'trap - INT; kill -INT $$' INT
trap 'exit 143' TERM

# _drop_stale_worktrees: drop the records of the worktrees an earlier run
# that was killed left behind once their directory is gone (e.g. a reboot
# cleared TMPDIR). Only ours: `git worktree prune` would also drop the
# user's own worktrees whose directory is missing, e.g. on an unmounted disk.
_drop_stale_worktrees() {
  local line path
  while IFS= read -r line; do
    [[ "$line" == "worktree "* ]] || continue
    path="${line#worktree }"
    case "$(basename "$path")" in
      "rua-$PROJECT_NAME-"*)
        [[ -d "$path" ]] || git -C "$PROJECT_DIR" worktree remove --force "$path" >&2 || true ;;
    esac
  done < <(git -C "$PROJECT_DIR" worktree list --porcelain)
}
_drop_stale_worktrees

echo "=== $PROJECT_NAME resource usage: $COMMIT_1${COMMIT_2:+ vs $COMMIT_2} ($GPU_TARGET / $CONFIG_LABEL) ==="
echo "  project:  $PROJECT_DIR${PROFILE:+ (profile: $PROFILE)}"
echo "  work dir: $WORK_ROOT"

CACHE_1="$(measure_commit "$FULL_1" "$KEY_1" "${EXTRA_ARGS_1[@]}")"
CSV_1="$CACHE_1/res-${KEY_1}.csv"
export RUA_KEY_1="$KEY_1" RUA_CACHE_DIR_1="$CACHE_1"

CT_JSON_1=""
[[ "$CALL_TREE" == true ]] && CT_JSON_1="$(call_tree_json "$CACHE_1")"
CT_ARGS=()
if [[ -n "$RUA_CALL_TREE_LEGEND_HTML" ]]; then
  CT_LEGEND_ARGS=(--call-tree-legend-html "$(_profile_path "$RUA_CALL_TREE_LEGEND_HTML")")
else
  CT_LEGEND_ARGS=()
fi

if [[ -z "$COMMIT_2" ]]; then
  _prepare_outdir "$OUTDIR"
  cp "$CSV_1" "$OUTDIR/"
  [[ -n "$CT_JSON_1" ]] && CT_ARGS=(--call-tree-baseline "$CT_JSON_1" "${CT_LEGEND_ARGS[@]}")
  dashboard "$OUTDIR/resource_dashboard.html" "$CSV_1" "$KEY_1"
  CT_ARGS=()
  while IFS= read -r v; do
    mkdir -p "$OUTDIR/variant-$v"
    cp "$CACHE_1/res-$KEY_1@$v.csv" "$OUTDIR/variant-$v/"
    dashboard "$OUTDIR/variant-$v/resource_dashboard.html" "$CACHE_1/res-$KEY_1@$v.csv" "$KEY_1"
  done < <(variants "$CACHE_1" "$KEY_1")
  if [[ -n "$CT_JSON_1" ]]; then
    cp -R "$CACHE_1/call-tree" "$OUTDIR/call-tree"
    rm -rf "$OUTDIR/call-tree/asm" "$OUTDIR/call-tree/fingerprint"
  fi
  echo ""
  run_report_hook "$OUTDIR"
  echo ""
  echo "Single-commit snapshot -> $OUTDIR/"
  echo "  Per-kernel: res-${KEY_1}.csv"
  echo "  Dashboard:  resource_dashboard.html"
  ls -d "$OUTDIR"/variant-* >/dev/null 2>&1 &&
    echo "  Variants:   $(cd "$OUTDIR" && echo variant-*)  (same layout each)"
  [[ -n "$CT_JSON_1" ]] && echo "  Call tree:  call-tree/{call_tree.txt,dynstack.txt,call_tree.json}"
  exit 0
fi

if [[ "$KEY_2" == "$KEY_1" ]]; then
  echo "  note: both sides are the same build ($KEY_1)" >&2
  CACHE_2="$CACHE_1"
else
  CACHE_2="$(measure_commit "$FULL_2" "$KEY_2" "${EXTRA_ARGS_2[@]}")"
fi
CSV_2="$CACHE_2/res-${KEY_2}.csv"
export RUA_KEY_2="$KEY_2" RUA_CACHE_DIR_2="$CACHE_2"
# The cache key can't see every way a build picks its compiler (see
# _toolchain_id); what each build recorded can.
if [[ -s "$CACHE_1/compilers" && -s "$CACHE_2/compilers" ]] &&
   ! cmp -s "$CACHE_1/compilers" "$CACHE_2/compilers"; then
  echo "  warning: the two sides were built with different compilers:" >&2
  diff "$CACHE_1/compilers" "$CACHE_2/compilers" | sed -n 's/^\([<>]\)/    \1/p' >&2 || true
  echo "  so differences between them can come from the compiler. Unless the extra" >&2
  echo "  arguments chose them on purpose, --force-rebuild re-measures both sides." >&2
fi

_prepare_outdir "$OUTDIR"
cp "$CSV_1" "$CSV_2" "$OUTDIR/"
diff_set "$CSV_1" "$CSV_2" "$OUTDIR" | tee "$OUTDIR/diff_summary.txt"

# _copy_call_tree <cache_dir> <key>: the commit's call-tree files into the
# report, as <name>-<key>.<ext>; prints their names.
_copy_call_tree() {
  local f name
  local -a names=()
  for f in call_tree.txt dynstack.txt call_tree.json call_tree.csv; do
    [[ -f "$1/call-tree/$f" ]] || continue
    name="${f%.*}-$2.${f##*.}"
    cp "$1/call-tree/$f" "$OUTDIR/$name"
    names+=("$name")
  done
  echo "${names[*]}"
}

# Call trees: each side's copied in, and diffed per assembly file when both
# sides have one. CT_FILES: what the report has of them, for the summary.
CT_JSON_2=""
CT_FILES=()
if [[ "$CALL_TREE" == true ]]; then
  CT_JSON_2="$(call_tree_json "$CACHE_2")"
  [[ -z "$CT_JSON_1" ]] || CT_FILES+=("$(_copy_call_tree "$CACHE_1" "$KEY_1")")
  # The same build on both sides is copied once.
  [[ -z "$CT_JSON_2" || "$KEY_2" == "$KEY_1" ]] ||
    CT_FILES+=("$(_copy_call_tree "$CACHE_2" "$KEY_2")")
  if [[ -n "$CT_JSON_1" && -n "$CT_JSON_2" ]]; then
    # One diff of the two asm/ directories: it pairs the files by name,
    # each pair under "== <name>", and names the files only one side has.
    # Skipped where a profile left no asm/.
    if [[ -d "$CACHE_1/call-tree/asm" && -d "$CACHE_2/call-tree/asm" ]]; then
      python3 "$RUA_HOME/resource_call_tree.py" diff \
        "$CACHE_1/call-tree/asm" "$CACHE_2/call-tree/asm" >"$OUTDIR/call_tree_diff.txt"
      CT_FILES=(call_tree_diff.txt "${CT_FILES[@]}")
    fi
  else
    missing=()
    [[ -z "$CT_JSON_1" ]] && missing+=("$KEY_1")
    [[ -z "$CT_JSON_2" ]] && missing+=("$KEY_2")
    echo "  warning: --call-tree: no call tree for ${missing[*]} (see notes above):" >&2
    echo "  no call_tree_diff.txt, and the report shows only a side that has one." >&2
  fi
fi

if [[ -n "$CT_JSON_1" || -n "$CT_JSON_2" ]]; then
  CT_ARGS=("${CT_LEGEND_ARGS[@]}")
  [[ -n "$CT_JSON_1" ]] && CT_ARGS+=(--call-tree-baseline "$CT_JSON_1")
  [[ -n "$CT_JSON_2" ]] && CT_ARGS+=(--call-tree-branch "$CT_JSON_2")
fi
dashboard "$OUTDIR/resource_dashboard.html" "$CSV_1" "$KEY_1" "$CSV_2" "$KEY_2" \
  "$OUTDIR/res_diff_VGPRs.csv"
CT_ARGS=()

# Variants (extra CSVs a profile's collector writes, e.g. a bitcode build):
# each gets the same diff + dashboard, in variant-<name>/; one only a single
# commit has (e.g. the newer one added it) gets that commit's snapshot.
while IFS= read -r v; do
  v1="$CACHE_1/res-$KEY_1@$v.csv"
  v2="$CACHE_2/res-$KEY_2@$v.csv"
  mkdir -p "$OUTDIR/variant-$v"
  if [[ -f "$v1" && -f "$v2" ]]; then
    cp "$v1" "$v2" "$OUTDIR/variant-$v/"
    diff_set "$v1" "$v2" "$OUTDIR/variant-$v" >"$OUTDIR/variant-$v/diff_summary.txt"
    dashboard "$OUTDIR/variant-$v/resource_dashboard.html" "$v1" "$KEY_1" "$v2" "$KEY_2" \
      "$OUTDIR/variant-$v/res_diff_VGPRs.csv"
  else
    if [[ -f "$v1" ]]; then only_csv="$v1" only_key="$KEY_1"; else only_csv="$v2" only_key="$KEY_2"; fi
    echo "  note: only $only_key has variant '$v'; variant-$v/ shows that commit alone" >&2
    cp "$only_csv" "$OUTDIR/variant-$v/"
    dashboard "$OUTDIR/variant-$v/resource_dashboard.html" "$only_csv" "$only_key"
  fi
done < <(variants "$CACHE_1" "$KEY_1" "$CACHE_2" "$KEY_2")

echo ""
run_report_hook "$OUTDIR"

echo ""
echo "Done. Self-contained report -> $OUTDIR/"
echo "  Per-kernel: res-${KEY_1}.csv, res-${KEY_2}.csv, res_diff_<Column>.{csv,png}"
echo "  Text:       diff_summary.txt (the report printed above)"
echo "  Dashboard:  resource_dashboard.html"
[[ -f "$OUTDIR/project_report.txt" ]] && echo "  Project:    project_report.txt"
ls -d "$OUTDIR"/variant-* >/dev/null 2>&1 &&
  echo "  Variants:   $(cd "$OUTDIR" && echo variant-*)  (same layout each)"
if (( ${#CT_FILES[@]} )); then
  echo "  Call tree:  \"Call tree\" section of the dashboard;"
  printf '              %s\n' "${CT_FILES[@]}"
fi
echo "  (each diff covers: ${SORT_BY_TYPE[*]})"
