#!/usr/bin/env bash
###############################################################################
# Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT
###############################################################################
# Runs shared/resource-usage-analysis/resource_usage_compare.sh for this
# project; see its --help. The shared tool is found through $RUA_HOME, else
# in the rocm-systems checkout this project is part of.
set -euo pipefail

here="$(cd "$(dirname "$(realpath "${BASH_SOURCE[0]}")")" && pwd)"
project="$(cd "$here/../.." && pwd)"

engine=""
if [[ -n "${RUA_HOME:-}" ]]; then
  engine="$RUA_HOME/resource_usage_compare.sh"
else
  dir="$project"
  while [[ "$dir" != / ]]; do
    if [[ -x "$dir/shared/resource-usage-analysis/resource_usage_compare.sh" ]]; then
      engine="$dir/shared/resource-usage-analysis/resource_usage_compare.sh"
      break
    fi
    dir="$(dirname "$dir")"
  done
fi
if [[ ! -x "$engine" ]]; then
  echo "ERROR: shared/resource-usage-analysis not found." >&2
  echo "  In a sparse rocm-systems checkout:" >&2
  echo "    git sparse-checkout add shared/resource-usage-analysis" >&2
  echo "  Otherwise point RUA_HOME at it in any rocm-systems checkout." >&2
  exit 1
fi
exec "$engine" --project "$project" --profile "$here/profile.sh" "$@"
