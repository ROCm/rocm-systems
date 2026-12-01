#!/usr/bin/env bash
###############################################################################
# Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT
###############################################################################
# Extract real, linked, per-arch AMDGPU disassembly from an already-built
# rocSHMEM binary/library, and (optionally) confirm whether a specific call
# was inlined away or still exists as a real out-of-line branch.
#
# Resource-usage compiler remarks (-Rpass-analysis=kernel-resource-usage,
# used by resource_usage_compare.sh) are the fast signal for a
# regression, but they are remarks about what the compiler decided, not a
# view of the final linked binary -- and AMDGPU LTO codegen is measurably
# non-deterministic build-to-build. Before trusting a surviving resource-
# usage delta as a real consequence of a source change (not build noise or a
# cosmetic symbol-name/offset artifact), confirm it against the actual
# post-LTO disassembly with this script.
#
# Pipeline: objcopy --only-section=.hip_fatbin (extract the embedded
# multi-arch offload bundle) -> clang-offload-bundler -unbundle (pick one
# arch's code object out of the bundle) -> llvm-objdump -d/-t (disassemble +
# symbol table of the real linked device binary) -> resolve_disasm_calls.py
# (resolve s_getpc_b64/s_add_u32/s_addc_u32/s_swappc_b64 call sequences to
# symbol names, since llvm-objdump does not annotate these -- the call
# target is split across two plain arithmetic immediates, not a relocation,
# in a final non-relocatable code object).
#
# Usage:
#   extract_device_disasm.sh <binary> <arch> [outdir]
#   extract_device_disasm.sh <binary> <arch> [outdir] --function REGEX [--callee REGEX]
#
#   <binary>   Any ELF containing an embedded HIP fatbin (a functional-test
#              executable, librocshmem.a member, or .so) -- NOT a bitcode
#              (.bc) file; for the device-bitcode JIT artifact (DeviceBitcode.cmake),
#              disassemble the .bc directly with:
#                clang++ -target amdgcn-amd-amdhsa -mcpu=<arch> -x ir -S <bc>
#              (no fatbin/bundle involved there -- see DeviceBitcode.cmake).
#   <arch>     GPU arch to extract, e.g. gfx950, gfx942, gfx90a.
#   [outdir]   Where full.s/symtab.txt land. Default: mktemp -d.
#
# With --function, also runs resolve_disasm_calls.py against the extracted
# disassembly and prints, for every function whose demangled name matches
# REGEX, every real out-of-line call it still makes (resolved to a symbol
# name where possible). Pass --callee REGEX to flag whether any of those
# resolved calls match a specific callee -- i.e. whether that callee is
# still invoked out-of-line (not inlined) from --function.
#
# Examples:
#   # Just extract + disassemble, no analysis:
#   extract_device_disasm.sh /root/rocshmem/bin/rocshmem_functional_tests gfx950
#
#   # Confirm getmem is (or isn't) inlined into rocshmem_ctx_getmem:
#   extract_device_disasm.sh build/tests/functional_tests/rocshmem_functional_tests \
#     gfx950 /tmp/disasm-check --function 'rocshmem_ctx_getmem\b' \
#     --callee 'direct_ctx_getmem'
###############################################################################
set -euo pipefail

BINARY="${1:?usage: extract_device_disasm.sh <binary> <arch> [outdir] [--function REGEX] [--callee REGEX]}"
ARCH="${2:?usage: extract_device_disasm.sh <binary> <arch> [outdir] [--function REGEX] [--callee REGEX]}"
shift 2

OUTDIR=""
if [[ $# -gt 0 && "$1" != --* ]]; then
  OUTDIR="$1"
  shift
fi
OUTDIR="${OUTDIR:-$(mktemp -d /tmp/rocshmem-disasm-XXXXXX)}"
mkdir -p "$OUTDIR"

FUNCTION=""
CALLEE=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --function) FUNCTION="$2"; shift 2 ;;
    --callee)   CALLEE="$2";   shift 2 ;;
    -h|--help)  sed -n '2,/^#####/p' "$0" | head -n -1; exit 0 ;;
    *) echo "Unknown option: $1" >&2; exit 1 ;;
  esac
done

SCRIPT_DIR="$(cd "$(dirname "$(realpath "$0")")" && pwd)"

ROCM_LLVM_BIN="${ROCM_LLVM_BIN:-/opt/rocm/llvm/bin}"
BUNDLER="$ROCM_LLVM_BIN/clang-offload-bundler"
command -v "$BUNDLER" >/dev/null 2>&1 || BUNDLER="clang-offload-bundler"
OBJDUMP="$ROCM_LLVM_BIN/llvm-objdump"
command -v "$OBJDUMP" >/dev/null 2>&1 || OBJDUMP="llvm-objdump"
for t in objcopy "$BUNDLER" "$OBJDUMP"; do
  command -v "$t" >/dev/null 2>&1 || { echo "error: required tool not found: $t" >&2; exit 1; }
done

[[ -f "$BINARY" ]] || { echo "error: no such file: $BINARY" >&2; exit 1; }

FATBIN="$OUTDIR/fatbin.hipfb"
echo "Extracting .hip_fatbin from $BINARY ..." >&2
objcopy -O binary --only-section=.hip_fatbin "$BINARY" "$FATBIN"

# The bundle's per-arch target triple is versioned (hipv4-, hipv5-, ...) and
# may carry feature suffixes (e.g. ...--gfx942:xnack+ for ASAN builds, see
# cmake/AsanGpuTargets.cmake). Probe the exact target ID out of the extracted
# bundle: <ARCH> may be the bare arch (matches with or without suffixes) or a
# full target ID (matches exactly). The complete ID is what the unbundler needs.
ARCH_BASE="${ARCH%%:*}"
TARGET_TRIPLE=""
while IFS= read -r cand; do
  cand_arch="${cand#*amdgcn-amd-amdhsa--}"
  if [[ "$cand_arch" == "$ARCH" || "${cand_arch%%:*}" == "$ARCH" ]]; then
    TARGET_TRIPLE="$cand"
    break
  fi
done < <(strings "$FATBIN" | grep -E '^hip[v0-9]*-amdgcn-amd-amdhsa--[A-Za-z0-9_]+(:[A-Za-z0-9_-]+[+-])*$' | sort -u)
if [[ -z "$TARGET_TRIPLE" ]]; then
  echo "error: arch '$ARCH' not found in $BINARY's fatbin. Available targets:" >&2
  strings "$FATBIN" | grep -E '^hip[v0-9]*-amdgcn-amd-amdhsa--' | sort -u >&2
  exit 1
fi

HSACO="$OUTDIR/code_${ARCH_BASE}.hsaco"
echo "Unbundling $TARGET_TRIPLE ..." >&2
"$BUNDLER" -unbundle -type=o -input="$FATBIN" -targets="$TARGET_TRIPLE" -output="$HSACO"

DISASM="$OUTDIR/full.s"
SYMTAB="$OUTDIR/symtab.txt"
echo "Disassembling (mcpu=$ARCH_BASE) ..." >&2
"$OBJDUMP" -d --mcpu="$ARCH_BASE" "$HSACO" > "$DISASM"
"$OBJDUMP" -t "$HSACO" > "$SYMTAB"

echo "-> $DISASM ($(wc -l < "$DISASM") lines)"
echo "-> $SYMTAB ($(wc -l < "$SYMTAB") lines)"

if [[ -n "$FUNCTION" ]]; then
  echo "" >&2
  python3 "$SCRIPT_DIR/resolve_disasm_calls.py" \
    --disasm "$DISASM" --symtab "$SYMTAB" \
    --function "$FUNCTION" ${CALLEE:+--callee "$CALLEE"}
fi
