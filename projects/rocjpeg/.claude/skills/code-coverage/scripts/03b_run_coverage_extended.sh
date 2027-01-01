#!/usr/bin/env bash
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
# Step 3b: tests on top of ctest and Jenkins.
#   loglevel           the ctest suite again with debug logging, with VCN colour conversion, and with both
#   robustness         crop matrix, malformed files, environment variables and command-line edge cases (robustness_tests.py)
#   coverage_extended  the C++ sections in test/coverage_extended
# STAGES="loglevel coverage_extended" runs a subset; SECTIONS="parser batch_groups" limits the last one.
set -uo pipefail
source "$(dirname "$0")/env.sh"
need_build; BIN=$TESTS/jpegDecode/jpegdecode; need_ctest "$BIN"
[[ -d $JPEG_SAMPLES ]] || die "$JPEG_SAMPLES not found; run 00_get_data.sh"
rc=0; IMAGES=$PREFIX/share/rocjpeg/images
export HIP_VISIBLE_DEVICES=$HIP_DEV LD_LIBRARY_PATH=$PREFIX/lib:$ROCM_PATH/lib
for st in ${STAGES:-loglevel robustness coverage_extended}; do
  echo "== $st"
  case $st in
  loglevel)
    P=$PROF/02_loglevel; fresh_dir "$P"; i=0
    for v in "ROCJPEG_LOG_LEVEL=4" "ROCJPEG_ENABLE_VCN_HW_CSC=1" "ROCJPEG_LOG_LEVEL=4 ROCJPEG_ENABLE_VCN_HW_CSC=1"; do
      i=$((i + 1))
      env $v ROCM_PATH="$PREFIX" LLVM_PROFILE_FILE="$P/%p_%m.profraw" ctest --test-dir "$TESTS" --output-on-failure --timeout 600 > "$LOGS/loglevel_$i.log" 2>&1 || rc=1
      echo "$v: $(grep 'tests passed' "$LOGS/loglevel_$i.log")"
    done ;;
  robustness)
    P=$PROF/03_robustness; fresh_dir "$P"
    LLVM_PROFILE_FILE="$P/%p_%m.profraw" python3 "$PROJ/test/coverage_extended/robustness_tests.py" --jpegdecode_exe "$BIN" \
      --files_directory "$JPEG_SAMPLES" --images_directory "$IMAGES" --results_directory "$WORK/robustness" --rocm_path "$PREFIX" > "$LOGS/robustness.log" 2>&1 || rc=1
    sed -n '/summary/,$p' "$LOGS/robustness.log" ;;
  coverage_extended)
    P=$PROF/04_coverage_extended; fresh_dir "$P"
    LLVM_PROFILE_FILE="$P/%p_%m.profraw" "$EXT_BIN" --images "$JPEG_SAMPLES" --images "$IMAGES" ${SECTIONS:-} > "$LOGS/coverage_extended.log" 2>&1 || rc=1
    grep -E '^(PASS|FAIL|PASSED|FAILED)|^  FAIL|checks,' "$LOGS/coverage_extended.log" ;;
  *) die "unknown stage $st" ;;
  esac
done
exit $rc
