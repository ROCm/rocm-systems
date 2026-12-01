#!/usr/bin/env bash
###############################################################################
# Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT
###############################################################################
# Single-snapshot whole-library inline census: for one already-built
# artifact, classify every device function (including every template
# instantiation) as inlined, not_inlined, or kept_uncalled -- see
# inline_census.py's docstring for the exact classification rules.
#
# Two artifact kinds, matching rocshmem-resource-usage's "two build
# artifacts" split:
#   library  - the production librocshmem.a/.so or a functional-test binary
#              (real per-TU cost-gated LTO). Uses extract_device_disasm.sh's
#              existing fatbin-extract + bundler + objdump pipeline.
#   bitcode  - librocshmem_device_<arch>.bc, DeviceBitcode.cmake's separate
#              whole-program, cost-ungated `opt -O3` artifact. Backend-compiled
#              to an object and linked to an HSACO with ld.lld (same technique already used by
#              measure_device_bitcode() in resource_usage_compare.sh
#              and documented in SKILL.md section E) -- no fatbin/bundler
#              involved, it's already a single self-contained module.
#
# Usage:
#   inline_census.sh <binary_or_bc> <arch> <library|bitcode> <build_dir> [outdir]
#
#   <binary_or_bc> For "library": any ELF with an embedded HIP fatbin
#                  (functional-test binary, librocshmem.a member, .so).
#                  For "bitcode": librocshmem_device_<arch>.bc.
#   <arch>         GPU arch, e.g. gfx950.
#   <build_dir>    The CMake build directory that produced <binary_or_bc> --
#                  used to locate the master roster's source,
#                  bitcode/<arch>/librocshmem_device_<arch>_unopt.bc
#                  (see extract_master_roster.sh).
#   [outdir]       Where roster/disasm/symtab/CSV/log land. Default: mktemp -d.
#
# Output: <outdir>/census_<arch>_<artifact>.csv, <outdir>/census_<arch>_<artifact>.log
###############################################################################
set -euo pipefail

BINARY="${1:?usage: inline_census.sh <binary_or_bc> <arch> <library|bitcode> <build_dir> [outdir]}"
ARCH="${2:?usage: inline_census.sh <binary_or_bc> <arch> <library|bitcode> <build_dir> [outdir]}"
ARTIFACT="${3:?usage: inline_census.sh <binary_or_bc> <arch> <library|bitcode> <build_dir> [outdir]}"
BUILD_DIR="${4:?usage: inline_census.sh <binary_or_bc> <arch> <library|bitcode> <build_dir> [outdir]}"
OUTDIR="${5:-$(mktemp -d /tmp/rocshmem-inline-census-XXXXXX)}"
mkdir -p "$OUTDIR"

case "$ARTIFACT" in
  library|bitcode) ;;
  *) echo "error: artifact must be 'library' or 'bitcode', got '$ARTIFACT'" >&2; exit 1 ;;
esac

SCRIPT_DIR="$(cd "$(dirname "$(realpath "$0")")" && pwd)"
[[ -f "$BINARY" ]] || { echo "error: no such file: $BINARY" >&2; exit 1; }

ROSTER="$OUTDIR/roster_${ARCH}.txt"
"$SCRIPT_DIR/extract_master_roster.sh" "$BUILD_DIR" "$ARCH" "$ROSTER"

DISASM="$OUTDIR/full.s"
SYMTAB="$OUTDIR/symtab.txt"

if [[ "$ARTIFACT" == "library" ]]; then
  "$SCRIPT_DIR/extract_device_disasm.sh" "$BINARY" "$ARCH" "$OUTDIR"
else
  ROCM_LLVM_BIN="${ROCM_LLVM_BIN:-/opt/rocm/llvm/bin}"
  CLANGXX="$ROCM_LLVM_BIN/clang++"
  command -v "$CLANGXX" >/dev/null 2>&1 || CLANGXX="clang++"
  OBJDUMP="$ROCM_LLVM_BIN/llvm-objdump"
  command -v "$OBJDUMP" >/dev/null 2>&1 || OBJDUMP="llvm-objdump"

  LLD="$ROCM_LLVM_BIN/ld.lld"
  command -v "$LLD" >/dev/null 2>&1 || LLD="ld.lld"
  command -v "$LLD" >/dev/null 2>&1 || { echo "error: required tool not found: ld.lld" >&2; exit 1; }

  OBJ="$OUTDIR/bitcode_${ARCH}.o"
  HSACO="$OUTDIR/bitcode_${ARCH}.hsaco"
  echo "Backend-compiling $BINARY (mcpu=$ARCH) ..." >&2
  "$CLANGXX" -target amdgcn-amd-amdhsa -mcpu="$ARCH" -c "$BINARY" -o "$OBJ"
  # The .o is relocatable: call targets (s_add_u32/s_addc_u32 immediates) are
  # unrelocated until linked, and find_calls() treats them as final PC-relative
  # offsets. Link into an HSACO first (same step as
  # tests/functional_tests/CMakeDeviceBitcodeTester.cmake) and disassemble that.
  "$LLD" -shared "$OBJ" -o "$HSACO"
  "$OBJDUMP" -d --mcpu="$ARCH" "$HSACO" > "$DISASM"
  "$OBJDUMP" -t "$HSACO" > "$SYMTAB"
  rm -f "$OBJ" "$HSACO"
fi

CSV="$OUTDIR/census_${ARCH}_${ARTIFACT}.csv"
LOG="$OUTDIR/census_${ARCH}_${ARTIFACT}.log"
EXTRA_ARGS=()
[[ -n "${BUILD_CONFIG:-}" ]] && EXTRA_ARGS+=(--build-config "$BUILD_CONFIG")
[[ -n "${COMMIT:-}" ]] && EXTRA_ARGS+=(--commit "$COMMIT")
python3 "$SCRIPT_DIR/inline_census.py" \
  --roster "$ROSTER" --disasm "$DISASM" --symtab "$SYMTAB" \
  --arch "$ARCH" --artifact "$ARTIFACT" \
  --out "$CSV" --log "$LOG" \
  "${EXTRA_ARGS[@]}"

echo ""
echo "-> $CSV"
echo "-> $LOG"
