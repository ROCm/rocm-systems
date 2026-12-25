#!/usr/bin/env bash
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

# Merges the .profraw files written by a hip-tests run (built with
# THEROCK_HIP_CODE_COVERAGE=ON for hip-clr and THEROCK_HIPTESTS_CODE_COVERAGE=ON
# for hip-tests, see the CMakeLists.txt comments in those two subprojects) into a
# coverage report for libamdhip64. Host code only -- device-side (GPU kernel) code
# isn't instrumented by this setup.
#
# Requires ROCm's llvm-profdata/llvm-cov (e.g. <rocm>/lib/llvm/bin) on PATH.

set -euo pipefail

LIBRARY=""
BUILD_DIR=""
COLOR_ARG=""

function usage() {
  echo -e "Usage:
  $0 -b <hip-tests build dir> -l <path to libamdhip64> [-c] [-h]

OPTIONS
  -b Path to the hip-tests build directory to search for *.profraw files
     (e.g. <therock build dir>/core/hip-tests/build)
  -l Path to the libamdhip64 built with THEROCK_HIP_CODE_COVERAGE=ON
     (e.g. <therock build dir>/core/clr/dist/lib/libamdhip64.so)
  -c Show colors in output
  -h Show usage information"
}

while getopts "b:l:ch" o; do
  case "${o}" in
  b) BUILD_DIR="$OPTARG" ;;
  l) LIBRARY="$OPTARG" ;;
  c) COLOR_ARG="-use-color" ;;
  h)
    usage
    exit
    ;;
  *)
    usage
    exit 1
    ;;
  esac
done

if [ -z "$BUILD_DIR" ] || [ -z "$LIBRARY" ]; then
  usage
  exit 1
fi
if [ ! -d "$BUILD_DIR" ]; then
  echo "Build directory not found: $BUILD_DIR" >&2
  exit 1
fi
if [ ! -f "$LIBRARY" ]; then
  echo "Library not found: $LIBRARY" >&2
  exit 1
fi

COV_FILES="$BUILD_DIR/coverage-files.txt"

find "$BUILD_DIR" -name "*.profraw" >"$COV_FILES"
if [ ! -s "$COV_FILES" ]; then
  echo "No coverage files found under $BUILD_DIR" >&2
  exit 1
fi

llvm-profdata merge -output="$BUILD_DIR"/coverage.profdata --input-files="$COV_FILES"
llvm-cov report "$COLOR_ARG" -instr-profile="$BUILD_DIR"/coverage.profdata -object="$LIBRARY" >"$BUILD_DIR"/coverage-report.txt
llvm-cov show "$COLOR_ARG" -instr-profile="$BUILD_DIR"/coverage.profdata -object="$LIBRARY" >"$BUILD_DIR"/coverage-lines.txt

echo "Wrote $BUILD_DIR/coverage-report.txt and $BUILD_DIR/coverage-lines.txt"
