#!/usr/bin/env bash
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
set -euo pipefail

# Opt-in GFX1201 hardware checks. Probe artifacts stay outside the checkout.
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
workspace_root=$(cd -- "$script_dir/../../../.." && pwd)
if [[ $# -lt 1 || $# -gt 2 || ! -d "$1" ||
      ( $# -eq 2 && $2 != --skip-pc-sampling && $2 != --stopped-pc-sampling ) ]]; then
  printf 'usage: %s LIBRARY_DIRECTORY [--skip-pc-sampling|--stopped-pc-sampling]\n' "$0" >&2
  exit 2
fi
library_dir=$(cd -- "$1" && pwd)
test_dir=$(mktemp -d /tmp/rocddi-pcs-gpu.XXXXXX)
trap 'rm -rf -- "$test_dir"' EXIT

unset LD_PRELOAD HSA_TOOLS_LIB
export LD_LIBRARY_PATH="$library_dir"

build_probe() {
  local source=$1 probe resolved
  shift
  probe=$(basename "$source" .c)
  cc -std=gnu11 -O2 -Wall -Wextra -Werror \
    -I "$workspace_root/api-headers/include" \
    "$source" "$@" \
    "$library_dir/libhsa_runtime64.so" \
    -Wl,-rpath,"$library_dir" \
    -o "$test_dir/$probe"
  resolved=$(ldd "$test_dir/$probe" | awk '$1 == "libhsa-runtime64.so.1" { print $3 }')
  if [[ "$resolved" != "$library_dir/libhsa-runtime64.so.1" ]]; then
    printf 'wrong HSA library for %s: %s\n' "$probe" "$resolved" >&2
    exit 1
  fi
}

run() {
  local probe=$1
  shift
  printf 'Running %s %s\n' "$probe" "$*"
  timeout 30s "$test_dir/$probe" "$@"
}

build_probe "$script_dir/../abi/discovery.c"
run discovery --gpu
for probe in callback_shutdown_smoke callback_copy_smoke queue_contracts; do
  build_probe "$script_dir/$probe.c"
  run "$probe"
done

"${CXX:-c++}" -std=c++17 -shared -fPIC -O2 -Wall -Wextra -Werror \
  -isystem "$workspace_root/api-headers/include" \
  "$script_dir/../abi/intercept_tool.cpp" -o "$test_dir/intercept_tool.so"
build_probe "$script_dir/intercept_queue_smoke.c" "$test_dir/intercept_tool.so"
HSA_TOOLS_ROCPROFILER_V1_TOOLS=1 run intercept_queue_smoke

build_probe "$script_dir/pc_sampling_smoke.c"
case ${2-} in
  --skip-pc-sampling) run pc_sampling_smoke --query-only ;;
  --stopped-pc-sampling) run pc_sampling_smoke --stopped ;;
  *) run pc_sampling_smoke ;;
esac
build_probe "$script_dir/file_logging_smoke.c"
logging_output=$(run file_logging_smoke 2>&1)
printf '%s\n' "$logging_output"
if [[ "$logging_output" != *"created AQL queue"* ]]; then
  printf 'stderr logging did not emit the queue creation record\n' >&2
  exit 1
fi
for probe in memory_contracts_pool memory_contracts_interop memory_contracts_svm; do
  build_probe "$script_dir/$probe.c"
  run "$probe"
done
build_probe "$script_dir/memory_contracts_copy.c"
HSA_ENABLE_SDMA=1 run memory_contracts_copy
HSA_ENABLE_SDMA=0 run memory_contracts_copy compute
build_probe "$script_dir/loader_contracts.c"
run loader_contracts "$workspace_root/ddi/libhsa/src/image/transfer/image_transfer_gfx1201.hsaco"
build_probe "$script_dir/image_contracts.c"
run image_contracts
for probe in signal_contracts agent_contracts; do
  build_probe "$script_dir/$probe.c"
  run "$probe"
done
