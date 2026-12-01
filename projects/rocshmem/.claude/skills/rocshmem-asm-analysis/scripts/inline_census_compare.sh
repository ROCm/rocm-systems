#!/usr/bin/env bash
###############################################################################
# Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT
###############################################################################
# Compare the whole-library inline census (inlined / not_inlined /
# kept_uncalled per device function, including every template instantiation)
# between two commits (or one commit vs the current working tree).
#
# Structurally identical to resource_usage_compare.sh: AMDGPU LTO inlining
# decisions are exactly as build-nondeterministic as its register-allocation
# decisions, so a real two-commit comparison always rebuilds BOTH sides
# fresh, back-to-back, in this one invocation ("matched-fresh-pair"). Each
# commit is built in an isolated git worktree under /tmp so the main working
# tree is never touched.
#
# Build-cache reuse: resource_usage_compare.sh already builds and
# cache the exact same artifacts this script needs (the production
# library/binary, librocshmem_device_<arch>.bc, and -- as of
# DeviceBitcode.cmake's normal output -- bitcode/<arch>/
# librocshmem_device_<arch>_unopt.bc) under the same
# $PROJECTS_DIR/build-cache/<gpu>-<config>-<sha>/ layout keyed the same way.
# This script checks that cache directory first and only builds if it's
# missing or --force-rebuild is passed -- no reason to pay for two rebuilds
# of the same commit just because two different tools want artifacts out of
# it.
#
# Usage:
#   inline_census_compare.sh [OPTIONS]
#
# Options:
#   --commit1 REF         First commit/branch to measure (default: HEAD).
#   --commit2 REF         Second commit/branch to compare against commit1.
#                         Omit to just snapshot commit1 with no diff.
#   --gpu-target ARCH     GPU target architecture (default: gfx950).
#   --build-config CFG    Build config script under scripts/build_configs/
#                         (default: all_backends).
#   --artifact KIND       library | bitcode | both (default: both).
#   --force-rebuild       Rebuild even if a build-cache entry already exists
#                         for this (gpu_target, build_config, commit).
#   --output-dir DIR      Directory to write the comparison report to.
#                         Default: $PROJECTS_DIR/inline-census/<gpu>-<config>-<sha1>-vs-<sha2>/
#
# Example:
#   ./inline_census_compare.sh --commit1 develop --commit2 HEAD --gpu-target gfx950
###############################################################################
set -euo pipefail
shopt -s inherit_errexit

COMMIT_1=""
COMMIT_2=""
GPU_TARGET="gfx950"
BUILD_CONFIG="all_backends"
ARTIFACT_KIND="both"
FORCE_REBUILD=false
OUTPUT_DIR=""

_need_arg() {
  if [[ "$2" -lt 2 ]]; then
    echo "ERROR: $1 requires an argument" >&2
    exit 1
  fi
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --commit1)       _need_arg "$1" "$#"; COMMIT_1="$2";      shift 2 ;;
    --commit2)       _need_arg "$1" "$#"; COMMIT_2="$2";      shift 2 ;;
    --gpu-target)    _need_arg "$1" "$#"; GPU_TARGET="$2";    shift 2 ;;
    --build-config)  _need_arg "$1" "$#"; BUILD_CONFIG="$2";  shift 2 ;;
    --artifact)      _need_arg "$1" "$#"; ARTIFACT_KIND="$2"; shift 2 ;;
    --force-rebuild) FORCE_REBUILD=true; shift ;;
    --output-dir)    _need_arg "$1" "$#"; OUTPUT_DIR="$2";    shift 2 ;;
    -h|--help)
      sed -n '2,/^#####/p' "$0" | head -n -1
      exit 0 ;;
    *) echo "Unknown option: $1" >&2; exit 1 ;;
  esac
done

case "$ARTIFACT_KIND" in
  library|bitcode|both) ;;
  *) echo "ERROR: --artifact must be library, bitcode, or both" >&2; exit 1 ;;
esac

SCRIPT_DIR="$(cd "$(dirname "$(realpath "$0")")" && pwd)"
ROCSHMEM_DIR="$(cd "$SCRIPT_DIR/../../../.." && pwd)"
PROJECTS_DIR="$(cd "$ROCSHMEM_DIR/.." && pwd)"
cd "$ROCSHMEM_DIR"

TOOLS_DIR="$SCRIPT_DIR"

_find_build_config() {
  local worktree="$1" config="$2" result=""
  for candidate in \
    "$worktree/scripts/build_configs/$config" \
    "$worktree/projects/rocshmem/scripts/build_configs/$config"; do
    if [[ -x "$candidate" ]]; then
      result="$candidate"
      break
    fi
  done
  echo "$result"
}

# measure_commit <commit> <sha> -> prints "<build_dir> <binary>"
# Reuses (and populates, if missing) the same build-cache layout
# resource_usage_compare.sh uses, so both tools share one build per commit.
measure_commit() {
  local commit="$1" sha="$2"
  local build_dir="$PROJECTS_DIR/build-cache/${GPU_TARGET}-${BUILD_CONFIG}-${sha}"
  local binary="$build_dir/tests/functional_tests/rocshmem_functional_tests"

  if [[ -d "$build_dir/bitcode/${GPU_TARGET}" && -f "$binary" && "$FORCE_REBUILD" == false ]]; then
    echo "  [$sha] reusing cached build -> $build_dir" >&2
    echo "$build_dir $binary"
    return
  fi

  echo "  [$sha] building ($GPU_TARGET / $BUILD_CONFIG)..." >&2
  local worktree="/tmp/rocshmem-inline-census-${sha}-$$"
  git -C "$ROCSHMEM_DIR" worktree add "$worktree" "$commit" --detach >&2
  # measure_commit runs in a command-substitution subshell, so setting
  # CURRENT_WORKTREE here would be invisible to the parent's EXIT trap. Clean
  # up from a trap local to this subshell so a failed configure/build (or any
  # `exit`) does not leave the worktree and its git registration behind.
  trap "git -C '$ROCSHMEM_DIR' worktree remove --force '$worktree' >/dev/null 2>&1 || true" EXIT

  local FOUND_BUILD_CONFIG
  FOUND_BUILD_CONFIG="$(_find_build_config "$worktree" "$BUILD_CONFIG")"
  if [[ -z "$FOUND_BUILD_CONFIG" ]]; then
    echo "ERROR: Cannot find $BUILD_CONFIG in worktree for $sha" >&2
    exit 1
  fi

  rm -rf "$build_dir"
  mkdir -p "$build_dir"
  (
    cd "$build_dir"
    "$FOUND_BUILD_CONFIG" \
      --fresh \
      -DGPU_TARGETS="$GPU_TARGET" \
      -DBUILD_FUNCTIONAL_TESTS=ON 2>&1 | tee build.log >&2
  )

  git -C "$ROCSHMEM_DIR" worktree remove --force "$worktree" >&2 || true
  trap - EXIT

  if [[ ! -f "$binary" ]]; then
    echo "ERROR: expected functional-test binary not found at $binary after build" >&2
    exit 1
  fi

  echo "$build_dir $binary"
}

# census_for <build_dir> <binary> <sha> <outdir_prefix> -> writes CSVs, prints outdir
census_for() {
  local build_dir="$1" binary="$2" sha="$3" prefix="$4"
  local outdir="$prefix-$sha"
  mkdir -p "$outdir"

  if [[ "$ARTIFACT_KIND" == "library" || "$ARTIFACT_KIND" == "both" ]]; then
    BUILD_CONFIG="$BUILD_CONFIG" COMMIT="$sha" \
      "$TOOLS_DIR/inline_census.sh" "$binary" "$GPU_TARGET" library "$build_dir" "$outdir/library" >&2
  fi
  if [[ "$ARTIFACT_KIND" == "bitcode" || "$ARTIFACT_KIND" == "both" ]]; then
    local bc_file="$build_dir/librocshmem_device_${GPU_TARGET}.bc"
    if [[ -f "$bc_file" ]]; then
      BUILD_CONFIG="$BUILD_CONFIG" COMMIT="$sha" \
        "$TOOLS_DIR/inline_census.sh" "$bc_file" "$GPU_TARGET" bitcode "$build_dir" "$outdir/bitcode" >&2
    else
      echo "  note: no $bc_file -- skipping device-bitcode census for $sha" >&2
    fi
  fi
  echo "$outdir"
}

COMMIT_1="${COMMIT_1:-HEAD}"
echo "=== inline census: $COMMIT_1${COMMIT_2:+ vs $COMMIT_2} ($GPU_TARGET / $BUILD_CONFIG / $ARTIFACT_KIND) ==="

SHA_1="$(git rev-parse --short=12 "$COMMIT_1")"
read -r BUILD_DIR_1 BINARY_1 <<< "$(measure_commit "$COMMIT_1" "$SHA_1")"
CENSUS_1="$(census_for "$BUILD_DIR_1" "$BINARY_1" "$SHA_1" "$PROJECTS_DIR/inline-census/snapshot")"

if [[ -z "$COMMIT_2" ]]; then
  echo ""
  echo "Single-commit snapshot -> $CENSUS_1/"
  exit 0
fi

SHA_2="$(git rev-parse --short=12 "$COMMIT_2")"
read -r BUILD_DIR_2 BINARY_2 <<< "$(measure_commit "$COMMIT_2" "$SHA_2")"
CENSUS_2="$(census_for "$BUILD_DIR_2" "$BINARY_2" "$SHA_2" "$PROJECTS_DIR/inline-census/snapshot")"

OUTDIR="${OUTPUT_DIR:-$PROJECTS_DIR/inline-census/${GPU_TARGET}-${BUILD_CONFIG}-${SHA_1}-vs-${SHA_2}}"
mkdir -p "$OUTDIR"

for kind in library bitcode; do
  [[ "$ARTIFACT_KIND" == "$kind" || "$ARTIFACT_KIND" == "both" ]] || continue
  CSV_1="$CENSUS_1/$kind/census_${GPU_TARGET}_${kind}.csv"
  CSV_2="$CENSUS_2/$kind/census_${GPU_TARGET}_${kind}.csv"
  if [[ ! -f "$CSV_1" || ! -f "$CSV_2" ]]; then
    echo "  note: missing $kind census CSV for one or both commits -- skipping $kind diff" >&2
    continue
  fi
  cp "$CSV_1" "$OUTDIR/census-${SHA_1}-${kind}.csv"
  cp "$CSV_2" "$OUTDIR/census-${SHA_2}-${kind}.csv"
  python3 "$TOOLS_DIR/inline_census_diff.py" \
    --baseline "$CSV_1" --branch "$CSV_2" \
    --out "$OUTDIR/census_diff_${kind}.csv" \
    --log "$OUTDIR/census_diff_${kind}.log"
done

echo ""
echo "Done. Self-contained report -> $OUTDIR/"
echo "  census-${SHA_1}-<kind>.csv, census-${SHA_2}-<kind>.csv, census_diff_<kind>.{csv,log}"
