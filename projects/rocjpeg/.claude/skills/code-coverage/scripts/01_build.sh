#!/usr/bin/env bash
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
# Step 1: instrumented rocjpeg (Debug, host code only) installed into a mirror of ROCm, plus the coverage_extended binary.
set -euo pipefail
source "$(dirname "$0")/env.sh"
[[ -n $GPU_ARCH ]] || die "no GPU found by rocminfo; set GPU_ARCH (e.g. gfx1201)"
[[ -x $LLVM_BIN/llvm-cov ]] || die "llvm-cov not found under $ROCM_PATH"
[[ ! -e $PREFIX ]] || die "$WORK already holds a build; use a new WORK"
mkdir -p "$LOGS"
step() { local log=$LOGS/$1.log; shift; "$@" > "$log" 2>&1 || { tail -20 "$log"; die "see $log"; }; }

echo "== mirror of $ROCM_PATH without its own rocjpeg"
python3 "$SCRIPTS/make_overlay.py" "$ROCM_PATH" "$PREFIX"
echo "== rocjpeg: Debug, GPU_TARGETS=$GPU_ARCH"
step configure cmake -S "$PROJ" -B "$WORK/build" -DCMAKE_BUILD_TYPE=Debug -DROCM_PATH="$ROCM_PATH" -DGPU_TARGETS="$GPU_ARCH" \
  -DCMAKE_CXX_FLAGS="-O0 -g -Xarch_host -fprofile-instr-generate -Xarch_host -fcoverage-mapping" \
  -DCMAKE_SHARED_LINKER_FLAGS=-fprofile-instr-generate -DCMAKE_EXE_LINKER_FLAGS=-fprofile-instr-generate
step build cmake --build "$WORK/build" -j"$JOBS"
step install cmake --install "$WORK/build" --prefix "$PREFIX"
echo "== coverage_extended"
step configure_extended cmake -S "$PROJ/test/coverage_extended" -B "$WORK/build-extended" -DROCM_PATH="$ROCM_PATH" \
  -DROCJPEG_LIB_DIR="$PREFIX/lib" -DIMAGE_DIRS="$JPEG_SAMPLES;$PREFIX/share/rocjpeg/images"
step build_extended cmake --build "$WORK/build-extended" -j"$JOBS"
{ echo "commit=$(git -C "$PROJ" rev-parse HEAD 2>/dev/null)"; echo "library_changes=$(git -C "$PROJ" status --porcelain -- src api CMakeLists.txt 2>/dev/null | wc -l)"
  echo "rocm=$(readlink -f "$ROCM_PATH")"; echo "gpu=$GPU_ARCH"; "$LLVM_BIN/clang" --version | sed -n '1s/^/compiler=/p'; } | tee "$WORK/build_info.txt"
ls "$PREFIX/lib/librocjpeg.so" "$EXT_BIN"
