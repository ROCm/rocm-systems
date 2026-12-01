#!/usr/bin/env bash
###############################################################################
# Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT
###############################################################################
# Recompile ONE rocSHMEM device source file independently for each requested
# GPU architecture and extract real per-arch GCN assembly (.s) via:
#   hipcc -c --offload-arch=<arch>  ->  clang-offload-bundler -unbundle (bitcode)
#   ->  clang++ -x ir -S -mcpu=<arch> (real per-arch assembly text)
#
# Each arch is compiled independently (not derived from another arch's
# bitcode) because #if defined(__gfxNNN__) preprocessor branches are baked in
# at compile time -- retargeting silently drops the real code paths instead
# of erroring. See "Concepts" in SKILL.md.
#
# Usage:
#   extract_asm.sh <source.cpp> [outdir] [arch1,arch2,...]
#
# Defaults: outdir=asm-runs/<basename>, archs=the project's DEFAULT_GPUS
# (gfx90a,gfx1100,gfx1201,gfx942,gfx950,gfx1250) intersected with GPU_TARGETS
# in build/CMakeCache.txt if that file exists (so you don't waste time
# compiling for archs nobody configured); pass archs explicitly to override.
set -euo pipefail

ROCSHMEM_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
SRC="${1:?usage: extract_asm.sh <source.cpp> [outdir] [arch1,arch2,...]}"
SRC="$(cd "$(dirname "$SRC")" && pwd)/$(basename "$SRC")"
BASE="$(basename "$SRC")"
BASE="${BASE%.*}"
OUTDIR="${2:-$ROCSHMEM_ROOT/asm-runs/$BASE}"

if [ -n "${3:-}" ]; then
  IFS=',' read -ra ARCHS <<< "$3"
elif [ -f "$ROCSHMEM_ROOT/build/CMakeCache.txt" ] && grep -q '^GPU_TARGETS:STRING=' "$ROCSHMEM_ROOT/build/CMakeCache.txt"; then
  IFS=';' read -ra ARCHS <<< "$(grep '^GPU_TARGETS:STRING=' "$ROCSHMEM_ROOT/build/CMakeCache.txt" | cut -d= -f2)"
else
  ARCHS=(gfx90a gfx1100 gfx1201 gfx942 gfx950 gfx1250)
fi

HIPCC=/opt/rocm/bin/hipcc
BUNDLER=/opt/rocm/llvm/bin/clang-offload-bundler
CLANGXX=/opt/rocm/llvm/bin/clang++

for t in "$HIPCC" "$BUNDLER" "$CLANGXX"; do
  [ -x "$t" ] || { echo "error: required tool not found or not executable: $t" >&2; exit 1; }
done

mkdir -p "$OUTDIR"

# Match the real library build flags (build/CMakeFiles/rocshmem.dir/flags.make),
# swapping in one --offload-arch at a time instead of the full GPU_TARGETS list.
DEFINES="-DUSE_PROF_API=1 -D__HIP_PLATFORM_AMD__=1"
INCLUDES="-I$ROCSHMEM_ROOT/include -I$ROCSHMEM_ROOT/build/include -I$ROCSHMEM_ROOT/build/include/rocshmem -I$ROCSHMEM_ROOT/src -isystem /usr/lib/x86_64-linux-gnu/openmpi/include -isystem /usr/lib/x86_64-linux-gnu/openmpi/include/openmpi"

echo "Extracting $BASE assembly for: ${ARCHS[*]}" >&2

for ARCH in "${ARCHS[@]}"; do
  ARCH="$(echo "$ARCH" | xargs)"  # trim whitespace
  [ -z "$ARCH" ] && continue
  OBJ="$OUTDIR/${BASE}_${ARCH}.o"
  BC="$OUTDIR/${BASE}_${ARCH}.bc"
  ASM="$OUTDIR/${BASE}_${ARCH}.s"

  echo "  [$ARCH] compiling..." >&2
  "$HIPCC" -c -O3 -fPIC --offload-arch="$ARCH" -DNDEBUG -std=c++17 -fgpu-rdc -x hip \
    $DEFINES $INCLUDES "$SRC" -o "$OBJ"

  "$BUNDLER" -unbundle -type=o -input="$OBJ" \
    -targets=hip-amdgcn-amd-amdhsa--"$ARCH" -output="$BC"

  # -O3: clang defaults to -O0 for backend codegen of IR input, which would
  # report unoptimized instruction counts/register usage for optimized IR.
  "$CLANGXX" -O3 -target amdgcn-amd-amdhsa -mcpu="$ARCH" -x ir -S "$BC" -o "$ASM"

  rm -f "$OBJ" "$BC"
  echo "  [$ARCH] -> $ASM ($(wc -l < "$ASM") lines)" >&2
done

echo "$OUTDIR"
