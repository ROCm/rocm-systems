#!/usr/bin/env bash
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
# Step 2: the ctest suite rocjpeg installs, run against the instrumented library. Expects $EXPECTED_TESTS tests.
# HIP_VISIBLE_DEVICES is left alone: some tests check device selection.
set -uo pipefail
source "$(dirname "$0")/env.sh"
need_build
P=$PROF/00_ctest; fresh_dir "$P"; fresh_dir "$TESTS"; rc=0
export ROCM_PATH=$PREFIX LD_LIBRARY_PATH=$PREFIX/lib
cmake -S "$PREFIX/share/rocjpeg/test" -B "$TESTS" -DENABLE_EXTENDED_TESTS=ON > "$LOGS/ctest_configure.log" 2>&1 || die "see $LOGS/ctest_configure.log"
LLVM_PROFILE_FILE="$P/%p_%m.profraw" ctest --test-dir "$TESTS" --output-on-failure --timeout 900 > "$LOGS/ctest.log" 2>&1 || rc=1
grep -E 'tests passed|\*\*\*' "$LOGS/ctest.log"
n=$(grep -oE 'out of [0-9]+' "$LOGS/ctest.log" | awk '{print $3}')
if [[ ${n:-0} -lt $EXPECTED_TESTS ]]; then echo "ERROR: ${n:-0} tests, expected $EXPECTED_TESTS"; rc=1; fi
exit $rc
