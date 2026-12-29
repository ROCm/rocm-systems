#!/usr/bin/env bash
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
# Step 4: merge the profiles and write the reports to $COV. Fails below MIN_LINES % lines (all profiles) or
# MIN_FUNCTIONS % of the functions that can run.
set -uo pipefail
source "$(dirname "$0")/env.sh"
need_build
python3 "$SCRIPTS/coverage_report.py" --config "$SCRIPTS/coverage_config.json" --proj "$PROJ" --lib-dir "$PREFIX/lib" --test-bin "$EXT_BIN" \
  --profraw "$PROF" --out "$COV" --llvm-bin "$LLVM_BIN" --min-lines "${MIN_LINES:-85}" --min-functions "${MIN_FUNCTIONS:-100}"
