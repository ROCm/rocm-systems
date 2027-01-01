#!/usr/bin/env bash
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
# Settings shared by every step; source it. Override any of them in the environment.
SCRIPTS=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJ=$(cd "$SCRIPTS/../../../.." && pwd)                 # rocjpeg project root
export ROCM_PATH=${ROCM_PATH:-/opt/rocm}                 # real ROCm install; never written to
export WORK=${WORK:-$HOME/rocjpeg_cov}                     # everything this skill produces; use a new directory per run
JPEG_SAMPLES=${JPEG_SAMPLES:-$HOME/jpeg_samples}           # images of the Jenkins job
EXPECTED_TESTS=31
JOBS=${JOBS:-$(nproc)}
HIP_DEV=${HIP_DEV:-0}
if [[ -z ${GPU_ARCH:-} ]]; then                          # architecture of HIP device $HIP_DEV
  GPU_ARCH=$("$ROCM_PATH/bin/rocminfo" 2>/dev/null | grep -oE '^ +Name: +gfx[0-9a-f]+' | awk '{print $2}' | sed -n "$((HIP_DEV + 1))p")
fi
for LLVM_BIN in "$ROCM_PATH/lib/llvm/bin" "$ROCM_PATH/llvm/bin"; do [[ -x $LLVM_BIN/llvm-cov ]] && break; done
PREFIX=$WORK/rocm                                        # symlink mirror of ROCm holding the instrumented rocjpeg
TESTS=$WORK/test                                         # installed ctest suite, configured against $PREFIX
EXT_BIN=$WORK/build-extended/rocjpeg_coverage_extended
PROF=$WORK/profraw LOGS=$WORK/logs COV=$WORK/coverage
ulimit -c 0                                              # tests that abort on purpose would otherwise write core files

die() { echo "ERROR: $*" >&2; exit 1; }
need_build() { [[ -e $PREFIX/lib/librocjpeg.so && -x $EXT_BIN ]] || die "no instrumented build in $WORK; run 01_build.sh first"; }
need_ctest() { [[ -x $1 ]] || die "$1 not found; run 02_run_ctest.sh first (it builds the samples)"; }
# fresh_dir <dir>: move results of an earlier run of a step aside, so profiles of two runs are never mixed
fresh_dir() { if [[ -e $1 ]]; then mkdir -p "$WORK/old"; mv "$1" "$WORK/old/$(basename "$1").$(date +%s%N)"; fi; mkdir -p "$1"; }
