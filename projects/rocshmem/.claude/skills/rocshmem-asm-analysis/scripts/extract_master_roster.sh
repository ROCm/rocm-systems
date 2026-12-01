#!/usr/bin/env bash
###############################################################################
# Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT
###############################################################################
# Extract the complete master roster of device function symbols for one arch
# -- every function the compiler ever produced, including every template
# instantiation, independent of what later survives inlining/DCE.
#
# DeviceBitcode.cmake compiles each device source with
# -Xclang -disable-llvm-passes specifically to suppress DCE so unreferenced
# __device__ functions survive (its own comment: "__device__ API functions
# are DCE'd by LLVM's -O3 passes when compiled per-TU ... Fix: compile with
# -Xclang -disable-llvm-passes ... all __device__ bodies are retained"), then
# llvm-links every source's .bc into
# build/bitcode/<arch>/librocshmem_device_<arch>_unopt.bc *before* the
# separate opt -O3 pass that produces the final librocshmem_device_<arch>.bc.
# That intermediate is exactly the roster this script wants: every device
# function that ever existed for this arch, pre-inlining, pre-DCE. It's a
# normal CMake custom-command OUTPUT (not a temp file), so it's already on
# disk after any build that includes the rocshmem_device_bitcode target
# (declared ALL) -- no special build flags needed.
#
# Usage:
#   extract_master_roster.sh <build_dir> <arch> [outfile]
#
#   <build_dir>  A rocSHMEM CMake build directory (e.g. ~/rocshmem-build).
#   <arch>       GPU arch, e.g. gfx950, gfx942, gfx90a.
#   [outfile]    Where to write the roster (one mangled name per line).
#                Default: <build_dir>/roster_<arch>.txt
###############################################################################
set -euo pipefail

BUILD_DIR="${1:?usage: extract_master_roster.sh <build_dir> <arch> [outfile]}"
ARCH="${2:?usage: extract_master_roster.sh <build_dir> <arch> [outfile]}"
OUTFILE="${3:-$BUILD_DIR/roster_${ARCH}.txt}"

ROCM_LLVM_BIN="${ROCM_LLVM_BIN:-/opt/rocm/llvm/bin}"
LLVM_DIS="$ROCM_LLVM_BIN/llvm-dis"
command -v "$LLVM_DIS" >/dev/null 2>&1 || LLVM_DIS="llvm-dis"
command -v "$LLVM_DIS" >/dev/null 2>&1 || { echo "error: llvm-dis not found" >&2; exit 1; }

UNOPT_BC="$BUILD_DIR/bitcode/${ARCH}/librocshmem_device_${ARCH}_unopt.bc"
if [[ ! -f "$UNOPT_BC" ]]; then
  echo "error: $UNOPT_BC not found." >&2
  echo "  This is produced by the rocshmem_device_bitcode CMake target (ALL)." >&2
  echo "  Build $BUILD_DIR first (cmake --build . or a build_configs/* script)," >&2
  echo "  with -DGPU_TARGETS including $ARCH." >&2
  exit 1
fi

TMPLL="$(mktemp /tmp/rocshmem-roster-XXXXXX.ll)"
trap 'rm -f "$TMPLL"' EXIT

echo "Disassembling $UNOPT_BC ..." >&2
"$LLVM_DIS" "$UNOPT_BC" -o "$TMPLL"

# `define ... @"<mangled>"(` or `define ... @<mangled>(` -- LLVM IR quotes the
# symbol name when it contains characters .ll's bare identifier syntax
# doesn't allow, which mangled C++ names essentially never trigger, but quote
# stripping is cheap insurance. Only `define` (a function body), never
# `declare` (an external reference with no body of its own here) -- those
# are the actual per-TU DCE-suppressed function bodies this roster wants.
grep -oP '^define\b.*?@\K"?[^("]+' "$TMPLL" | sed 's/^"//' | sort -u > "$OUTFILE"

COUNT="$(wc -l < "$OUTFILE")"
echo "-> $OUTFILE ($COUNT functions)"
