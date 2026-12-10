#!/usr/bin/env bash
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
set -euo pipefail

# Build and run the non-faulting examples against one staged shared image.
if [[ $# != 1 || ! -f "$1/libamdf.so" ]]; then
  printf 'usage: %s LIBRARY_DIRECTORY\n' "$0" >&2
  exit 2
fi
lib=$(cd -- "$1" && pwd)
src=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
unset LD_PRELOAD
export LD_LIBRARY_PATH="$lib"
llvm=${ROCM_PATH:-/opt/rocm}/llvm/bin

python3 "$src/generate-aql-copy-add-gfx1201.py" --llvm-bin "$llvm" \
  "$tmp/aql-copy-add-gfx1201.inc"
for kernel in publisher target; do
  python3 "$src/generate-device-producer-gfx1201.py" --llvm-bin "$llvm" \
    "$kernel" "$tmp/device-producer-$kernel-gfx1201.inc"
done

for example in sdma-copy sdma-registered-copy sdma-dmabuf-copy \
               sdma-local-round-trip pm4-local-round-trip aql-copy-add device-producer; do
  "${CC:-cc}" -std=c11 -O2 -Wall -Wextra -Werror -pthread \
    -I"$src/../../../api-headers/include" -I"$tmp" "$src/$example.c" \
    -L"$lib" -lamdf -o "$tmp/$example"
  resolved=$(ldd "$tmp/$example" | awk '$1 == "libhsa-runtime64.so.1" {print $3}')
  if [[ ! "$resolved" -ef "$lib/libamdf.so" ]]; then
    printf 'Unexpected shared library for %s: %s\n' "$example" "$resolved" >&2
    exit 1
  fi
done

for example in sdma-copy sdma-registered-copy sdma-dmabuf-copy; do
  timeout 90s "$tmp/$example"
done
for lifetime in process instance; do
  for memory in public private; do
    timeout 90s "$tmp/sdma-local-round-trip" "$memory" "$lifetime"
    timeout 90s "$tmp/pm4-local-round-trip" "$memory" "$lifetime"
  done
  for queue in sdma aql; do
    timeout 90s "$tmp/device-producer" "$queue" "$lifetime"
  done
done
timeout 90s "$tmp/aql-copy-add"
timeout 90s "$tmp/aql-copy-add" instance
timeout 90s "$tmp/aql-copy-add" local
timeout 90s "$tmp/aql-copy-add" local instance
