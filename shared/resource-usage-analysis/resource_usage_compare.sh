#!/bin/bash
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
# row per kernel. Measurements are cached per (project, gpu target, build
# config, commit, extra args, compiler) under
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
#   --commit2 REF         Second commit/branch, compared against commit1.
#                         Omit to just snapshot commit1.
#   --pr NUM              Fetch GitHub PR #NUM and compare it against its
#                         merge-base with --base-branch.
#   --base-branch NAME    Base branch for --pr (default: the remote's default
#                         branch, e.g. origin/develop).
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
#   --commit1-extra-args ARGS  Extra cmake args for commit1 only, one string,
#                         word-split (e.g. "-DFOO=ON -DBAR=1"). Part of the
#                         cache key.
#   --commit2-extra-args ARGS  Same, for commit2 only.
#   --jobs N              Build parallelism (default: nproc).
#   --force-rebuild       Rebuild and re-measure even if the commit is cached.
#   --keep-build          Keep each build tree under build-cache/ (default:
#                         deleted once measured; only the measurements are
#                         cached and reused).
#   --skip-build          Reuse cached builds (the default; accepted as a
#                         no-op for explicitness).
#
# Reports:
#   --match REGEX         Pin kernels matching this regex (demangled or
#                         mangled, case-insensitive) to the top of every
#                         report and chart regardless of delta.
#   --top N               Rows in each chart and text report (default: 50).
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
#                         <gpu>-<config>-<key1>[-vs-<key2>]).
#
# Every report has a self-contained resource_dashboard.html.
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
RUA_CACHE_VERSION=1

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
  PROJECT_DIR="$(cd "$PROJECT_ARG" && pwd)"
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
  PROFILE="$(realpath "$PROFILE_ARG")"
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
if [[ -n "$CONFIG_PATH" ]]; then
  CONFIG_LABEL="path-$(printf '%s' "$CONFIG_PATH" | tr -c 'A-Za-z0-9._-' '_')"
else
  CONFIG_LABEL="$BUILD_CONFIG"
fi

WORK_ROOT="$(realpath -m "${WORK_DIR:-$(dirname "$GIT_TOP")}")/resource-usage-analysis/$PROJECT_NAME"
[[ -n "$OUTPUT_DIR" ]] && OUTPUT_DIR="$(realpath -m "$OUTPUT_DIR")"
BUILD_CACHE="$WORK_ROOT/build-cache"
RESULT_CACHE="$WORK_ROOT/cache"

if [[ "$CALL_TREE" == true ]] && ! declare -F rua_call_tree >/dev/null; then
  _die "--call-tree: ${PROFILE:-this project (no profile)} has no rua_call_tree hook"
fi

# Added to every clang invocation of the build. The leading '#' keeps clang
# from printing each edit; -fno-caret-diagnostics keeps source excerpts out
# of the log.
REMARK_OVERRIDE="# +-Rpass-analysis=kernel-resource-usage +-fno-caret-diagnostics"
REMARK_KEYS='(Function Name|TotalSGPRs|VGPRs|AGPRs|ScratchSize \[bytes/lane\]|Dynamic Stack|Occupancy \[waves/SIMD\]|SGPRs Spill|VGPRs Spill|LDS Size \[bytes/block\]):'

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
# normally only happens when an application links it) for $RUA_GPU_TARGET,
# and write its kernels' resource usage to the variant CSV
# res-<key>@<variant>.csv, which gets its own diff and dashboard. Rows keep
# the source location when the bitcode has one (a bitcode compile that saw
# the remark flag, e.g. through CCC_OVERRIDE_OPTIONS, tracks locations);
# otherwise their source is "<bitcode>".
rua_measure_bitcode() {
  local bc="$1" variant="$2" clangxx tmp
  clangxx="$(rua_find_llvm_tool clang++)"
  tmp="$(mktemp -d)"
  echo "  [$variant] backend-compiling $(basename "$bc") for $RUA_GPU_TARGET..." >&2
  if ! "$clangxx" -target amdgcn-amd-amdhsa -mcpu="$RUA_GPU_TARGET" \
      -Rpass-analysis=kernel-resource-usage -c "$bc" -o "$tmp/out.o" 2>"$tmp/raw.log"; then
    cat "$tmp/raw.log" >&2
    rm -rf "$tmp"
    echo "ERROR: backend compile of $bc failed" >&2
    return 1
  fi
  # Backend-only remarks: "remark: <loc>: <Key>: <value> [-Rpass-analysis=...]"
  sed -E -e 's/^remark: //' -e 's/ \[-Rpass-analysis=kernel-resource-usage\]$//' \
    -e 's/^<unknown>:0:0:/<bitcode>:0:0:/' "$tmp/raw.log" |
    grep -E "$REMARK_KEYS" >"$tmp/summary.log" || true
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

# The worktree being built, so an EXIT trap can remove it if the build fails.
CURRENT_WORKTREE=""
_cleanup_worktree() {
  if [[ -n "$CURRENT_WORKTREE" ]]; then
    git -C "$PROJECT_DIR" worktree remove --force "$CURRENT_WORKTREE" 2>/dev/null || true
    CURRENT_WORKTREE=""
  fi
}

# _cache_key_suffix <extra args> -> "-<readable tag>_<hash>" for a commit's
# extra cmake args (plus --cmake-arg), so "same sha, different build" never
# collide; the hash is of the exact arguments, since the tag alone is lossy.
# No extra args -> empty output.
_cache_key_suffix() {
  local -a all=("${CMAKE_ARGS[@]}")
  [[ -n "$1" ]] && all+=("$1")
  (( ${#all[@]} )) || return 0
  local tag hash
  hash="$(printf '%q ' "${all[@]}" | sha256sum | cut -c1-7)"
  tag="$(printf '%s ' "${all[@]}" | tr -c 'A-Za-z0-9' '_' | sed 's/_\+/_/g; s/^_//')"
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

# _cache_meta -> what a cached measurement must have been made with.
_cache_meta() {
  echo "rua-$RUA_CACHE_VERSION ${RUA_COLLECT_VERSION:-0} $TOOLCHAIN_ID"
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
    echo "rua-call-tree-1 $GPU_TARGET ${CALL_TREE_MATCH} ${RUA_CALL_TREE_FINGERPRINT}"
    printf '%q ' "${RUA_CALL_TREE_CMAKE_ARGS[@]}"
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

# measure_commit <commit> <sha> <extra_build_args> -> prints the commit's cache
# directory (res-<key>.csv and any res-<key>@<variant>.csv are in it).
measure_commit() {
  local commit="$1" sha="$2" extra_args="$3"
  local key
  key="${sha}$(_cache_key_suffix "$extra_args")"
  local build_dir="$BUILD_CACHE/${GPU_TARGET}-${CONFIG_LABEL}-${key}"
  local cache_dir="$RESULT_CACHE/${GPU_TARGET}-${CONFIG_LABEL}-${key}"
  local csv="$cache_dir/res-${key}.csv"

  # One run at a time per measurement: another run comparing against the
  # same uncached commit would otherwise build into, and delete, the same
  # directories. Held until this function's subshell exits; _close_lock
  # keeps it from processes the build may leave running.
  local lock_fd=""
  if command -v flock >/dev/null 2>&1; then
    mkdir -p "$RESULT_CACHE"
    exec {lock_fd}>"$RESULT_CACHE/.${GPU_TARGET}-${CONFIG_LABEL}-${key}.lock"
    if ! flock -n "$lock_fd"; then
      echo "  [$key] waiting for another run that is measuring it..." >&2
      flock "$lock_fd"
    fi
  fi

  if [[ -f "$csv" && "$FORCE_REBUILD" == false ]]; then
    if [[ "$(cat "$cache_dir/meta" 2>/dev/null)" != "$(_cache_meta)" ]]; then
      echo "  [$key] cached measurement was made with another compiler or version of" >&2
      echo "         these tools or the profile's collector; re-measuring" >&2
    else
      echo "  [$key] cached -> $cache_dir" >&2
      if [[ "$CALL_TREE" == true ]]; then
        case "$(_call_tree_state "$cache_dir")" in
          missing) echo "  [$key] note: no cached call tree; pass --force-rebuild to make one" >&2 ;;
          stale)   echo "  [$key] note: the cached call tree is for another target, selection or" >&2
                   echo "         profile version; ignoring it (--force-rebuild redoes it)" >&2 ;;
        esac
      fi
      echo "$cache_dir"
      return
    fi
  fi

  echo "  [$key] building ($GPU_TARGET / $CONFIG_LABEL${CMAKE_ARGS[*]:+ / ${CMAKE_ARGS[*]}}${extra_args:+ / $extra_args})..." >&2
  local worktree="${TMPDIR:-/tmp}/rua-${PROJECT_NAME}-${key}-$$"
  # measure_commit runs in a command substitution, which doesn't inherit the
  # main shell's EXIT trap: set one here so a failed build removes its worktree.
  CURRENT_WORKTREE="$worktree"
  trap _cleanup_worktree EXIT
  trap 'exit 130' INT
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

  # A reused build dir can keep stale state across commits; start clean.
  rm -rf "$build_dir" "$cache_dir"
  mkdir -p "$build_dir" "$cache_dir"

  export RUA_KEY="$key" RUA_WORKTREE="$worktree" RUA_SOURCE_DIR="$src"
  export RUA_BUILD_DIR="$build_dir" RUA_CACHE_DIR="$cache_dir" RUA_CSV="$csv"
  export RUA_BUILD_LOG="$cache_dir/build.log" RUA_SUMMARY_LOG="$cache_dir/resource_usage_summary.log"
  (
    _close_lock
    cd "$build_dir"
    if declare -F rua_pre_build >/dev/null; then rua_pre_build >&2; fi
    # This function's stdout is captured by the caller -- the build log goes
    # to stderr only (without the remark lines, which only matter in the
    # log). MAKEFLAGS=-Otarget makes make print each target's
    # output in one piece (ninja always does), so remark blocks of parallel
    # compiles never interleave. $extra_args is word-split on purpose.
    # shellcheck disable=SC2086
    CCC_OVERRIDE_OPTIONS="$REMARK_OVERRIDE" \
    MAKEFLAGS="${MAKEFLAGS:+$MAKEFLAGS }-Otarget" \
      "$build_config" "${cmake_args[@]}" $extra_args 2>&1 | tee "$RUA_BUILD_LOG" |
      { grep -v -E "$REMARK_KEYS" || true; } >&2
    grep -E "$REMARK_KEYS" "$RUA_BUILD_LOG" >"$RUA_SUMMARY_LOG" || true
  )
  if [[ ! -s "$RUA_SUMMARY_LOG" ]]; then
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
  _cache_meta >"$cache_dir/meta"
  [[ "$KEEP_BUILD" == true ]] || rm -rf "$build_dir"

  git -C "$PROJECT_DIR" worktree remove --force "$worktree" >&2 || true
  CURRENT_WORKTREE=""
  echo "$cache_dir"
}

###############################################################################
# Reports
###############################################################################

# dashboard <out_html> <csv1> <key1> [<csv2> <key2> <diff_csv>] -- uses CT_ARGS
dashboard() {
  local out="$1" csv1="$2" key1="$3" csv2="${4:-}" key2="${5:-}" diff_csv="${6:-}"
  local -a args=(--baseline-csv "$csv1" --baseline-commit "$key1" --top "$TOP_N"
                 --project "$PROJECT_NAME")
  [[ -n "$csv2" ]] && args+=(--branch-csv "$csv2" --branch-commit "$key2" --diff-csv "$diff_csv")
  [[ -n "$RUA_DASHBOARD_NOTES_HTML" ]] && args+=(--notes-html "$(_profile_path "$RUA_DASHBOARD_NOTES_HTML")")
  python3 "$RUA_HOME/resource_usage_dashboard.py" "${args[@]}" "${CT_ARGS[@]}" --out "$out" >&2
}

# _profile_path <path> -> absolute, relative paths taken from the profile dir
_profile_path() {
  if [[ "$1" = /* ]]; then echo "$1"; else echo "$RUA_PROFILE_DIR/$1"; fi
}

# diff_set <csv1> <csv2> <out_dir>: res_diff_<Column>.{csv,png} for every column
diff_set() {
  local sort_by
  for sort_by in "${SORT_BY_TYPE[@]}"; do
    python3 "$RUA_HOME/resource_usage_diff.py" \
      --baseline "$1" --branch "$2" \
      --out "$3/res_diff_${sort_by}.csv" --chart "$3/res_diff_${sort_by}.png" \
      --top "$TOP_N" --sort-by "$sort_by" ${MATCH:+--match "$MATCH"}
  done
}

# variants <cache_dir> <key> -> names of that commit's res-<key>@<variant>.csv
variants() {
  local f
  for f in "$1/res-$2@"*.csv; do
    [[ -f "$f" ]] || continue
    f="$(basename "$f" .csv)"
    echo "${f#res-"$2"@}"
  done
}

# run_report_hook <outdir>: the profile's own reports (rua_report).
run_report_hook() {
  if declare -F rua_report >/dev/null; then
    ( cd "$1" && rua_report "$1" ) | tee "$1/project_report.txt"
    [[ -s "$1/project_report.txt" ]] || rm -f "$1/project_report.txt"
  fi
}

if [[ -n "$PR_NUM" ]]; then
  [[ -n "$BASE_BRANCH" ]] || _die "--pr: no base branch found; pass --base-branch (e.g. origin/develop)"
  _remote="${BASE_BRANCH%%/*}"
  [[ "$_remote" != "$BASE_BRANCH" ]] || _remote=origin
  echo "  Fetching PR #${PR_NUM} from ${_remote}..." >&2
  git -C "$PROJECT_DIR" fetch "$_remote" "pull/${PR_NUM}/head"
  # Resolve now: a later fetch (another terminal, an IDE) moves FETCH_HEAD.
  PR_HEAD="$(git -C "$PROJECT_DIR" rev-parse FETCH_HEAD)"
  COMMIT_2="${COMMIT_2:-$PR_HEAD}"
  if [[ -z "$COMMIT_1" ]]; then
    COMMIT_1="$(git -C "$PROJECT_DIR" merge-base "$PR_HEAD" "$BASE_BRANCH")" ||
      _die "no merge-base between PR #${PR_NUM} and '$BASE_BRANCH' (try git fetch, or --base-branch)"
  fi
else
  COMMIT_1="${COMMIT_1:-HEAD}"
fi

TOOLCHAIN_ID="$(_toolchain_id)"
# Drop the records of worktrees an interrupted earlier run left behind.
git -C "$PROJECT_DIR" worktree prune

# _prepare_outdir <dir>: a report dir without a previous run's leftovers. The
# default one is ours to clear; a user-given one only loses what we generate.
_prepare_outdir() {
  if [[ -z "$OUTPUT_DIR" ]]; then
    rm -rf "$1"
  else
    rm -rf "$1"/variant-* "$1"/call-tree "$1"/call_tree* "$1"/dynstack-* \
      "$1"/project_report.txt "$1"/res_diff_*
  fi
  mkdir -p "$1"
}

echo "=== $PROJECT_NAME resource usage: $COMMIT_1${COMMIT_2:+ vs $COMMIT_2} ($GPU_TARGET / $CONFIG_LABEL) ==="
echo "  project:  $PROJECT_DIR${PROFILE:+ (profile: $PROFILE)}"
echo "  work dir: $WORK_ROOT"

SHA_1="$(git -C "$PROJECT_DIR" rev-parse --short=12 "$COMMIT_1^{commit}")"
CACHE_1="$(measure_commit "$COMMIT_1" "$SHA_1" "$COMMIT1_EXTRA_ARGS")"
KEY_1="${SHA_1}$(_cache_key_suffix "$COMMIT1_EXTRA_ARGS")"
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
  OUTDIR="${OUTPUT_DIR:-$WORK_ROOT/reports/${GPU_TARGET}-${CONFIG_LABEL}-${KEY_1}}"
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
    cp -r "$CACHE_1/call-tree" "$OUTDIR/call-tree"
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

SHA_2="$(git -C "$PROJECT_DIR" rev-parse --short=12 "$COMMIT_2^{commit}")"
CACHE_2="$(measure_commit "$COMMIT_2" "$SHA_2" "$COMMIT2_EXTRA_ARGS")"
KEY_2="${SHA_2}$(_cache_key_suffix "$COMMIT2_EXTRA_ARGS")"
CSV_2="$CACHE_2/res-${KEY_2}.csv"
export RUA_KEY_2="$KEY_2" RUA_CACHE_DIR_2="$CACHE_2"
[[ "$KEY_1" == "$KEY_2" ]] && echo "  note: both sides are the same build ($KEY_1)" >&2
# The cache key can't see every way a build picks its compiler (see
# _toolchain_id); what each build recorded can.
if [[ -s "$CACHE_1/compilers" && -s "$CACHE_2/compilers" ]] &&
   ! cmp -s "$CACHE_1/compilers" "$CACHE_2/compilers"; then
  echo "  warning: the two sides were built with different compilers:" >&2
  diff "$CACHE_1/compilers" "$CACHE_2/compilers" | sed -n 's/^\([<>]\)/    \1/p' >&2 || true
  echo "  so differences between them can come from the compiler. Unless the extra" >&2
  echo "  arguments chose them on purpose, --force-rebuild re-measures both sides." >&2
fi

OUTDIR="${OUTPUT_DIR:-$WORK_ROOT/reports/${GPU_TARGET}-${CONFIG_LABEL}-${KEY_1}-vs-${KEY_2}}"
_prepare_outdir "$OUTDIR"
cp "$CSV_1" "$CSV_2" "$OUTDIR/"
diff_set "$CSV_1" "$CSV_2" "$OUTDIR"

# Call trees: copied in, diffed per assembly file recorded on both sides.
CT_JSON_2=""
if [[ "$CALL_TREE" == true ]]; then
  CT_JSON_2="$(call_tree_json "$CACHE_2")"
  if [[ -n "$CT_JSON_1" && -n "$CT_JSON_2" ]]; then
    for side in 1 2; do
      cache_var="CACHE_${side}"; key_var="KEY_${side}"
      ct="${!cache_var}/call-tree"
      for f in call_tree.txt dynstack.txt call_tree.json call_tree.csv; do
        [[ -f "$ct/$f" ]] && cp "$ct/$f" "$OUTDIR/${f%.*}-${!key_var}.${f##*.}"
      done
    done
    : >"$OUTDIR/call_tree_diff.txt"
    for asm in "$CACHE_1"/call-tree/asm/*.s; do
      [[ -f "$asm" ]] || continue
      other="$CACHE_2/call-tree/asm/$(basename "$asm")"
      [[ -f "$other" ]] || continue
      echo "== $(basename "$asm" .s)" >>"$OUTDIR/call_tree_diff.txt"
      python3 "$RUA_HOME/resource_call_tree.py" diff "$asm" "$other" >>"$OUTDIR/call_tree_diff.txt"
    done
  else
    missing=()
    [[ -z "$CT_JSON_1" ]] && missing+=("$KEY_1")
    [[ -z "$CT_JSON_2" ]] && missing+=("$KEY_2")
    echo "  warning: --call-tree: no call tree for ${missing[*]} (see notes above);" >&2
    echo "  the dashboard shows only the side that has one." >&2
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
# each gets the same diff + dashboard, in variant-<name>/.
while IFS= read -r v; do
  v1="$CACHE_1/res-$KEY_1@$v.csv"
  v2="$CACHE_2/res-$KEY_2@$v.csv"
  if [[ ! -f "$v2" ]]; then
    echo "  note: variant '$v' exists for $KEY_1 only; skipping its diff" >&2
    continue
  fi
  mkdir -p "$OUTDIR/variant-$v"
  cp "$v1" "$v2" "$OUTDIR/variant-$v/"
  diff_set "$v1" "$v2" "$OUTDIR/variant-$v" >"$OUTDIR/variant-$v/diff_summary.txt"
  dashboard "$OUTDIR/variant-$v/resource_dashboard.html" "$v1" "$KEY_1" "$v2" "$KEY_2" \
    "$OUTDIR/variant-$v/res_diff_VGPRs.csv"
done < <(variants "$CACHE_1" "$KEY_1")

echo ""
run_report_hook "$OUTDIR"

echo ""
echo "Done. Self-contained report -> $OUTDIR/"
echo "  Per-kernel: res-${KEY_1}.csv, res-${KEY_2}.csv, res_diff_<Column>.{csv,png}"
echo "  Dashboard:  resource_dashboard.html"
[[ -f "$OUTDIR/project_report.txt" ]] && echo "  Project:    project_report.txt"
ls -d "$OUTDIR"/variant-* >/dev/null 2>&1 &&
  echo "  Variants:   $(cd "$OUTDIR" && echo variant-*)  (same layout each)"
if [[ -f "$OUTDIR/call_tree_diff.txt" ]]; then
  echo "  Call tree:  \"Call tree\" section of the dashboard; call_tree_diff.txt,"
  echo "              call_tree-<key>.{txt,json}, dynstack-<key>.txt"
fi
echo "  (each diff covers: ${SORT_BY_TYPE[*]})"
