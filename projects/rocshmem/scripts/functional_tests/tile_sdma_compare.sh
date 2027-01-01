#!/bin/bash
###############################################################################
# Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT
###############################################################################
#
# Compares IPC tile put/get on the CU copy path against the SDMA sub-window path.
#
# Runs the row-major tile tests twice per tile size on one node, with ROCSHMEM_SDMA_TILE_ENABLED=0
# and =1 (SDMA itself enabled and the tile threshold at 0 in both), and prints latency, bandwidth
# and the SDMA speedup per tile size.
#
# Usage: tile_sdma_compare.sh <rocshmem_functional_tests> [max_tile_bytes] [loops]
#
# Environment:
#   LAUNCHER_ARGS        extra mpirun arguments (e.g. "-x UCX_TLS=self,sm,rocm_copy,rocm_ipc")
#   ROCSHMEM_TEST_SLR=1  launch without mpirun
#   CONFIGS              space-separated subset of the config names below to run
#   CSV                  file to also write the results to as CSV

set -o pipefail

if [ $# -lt 1 ]; then
  sed -n '8,21p' "$0" | sed 's/^# \{0,1\}//'
  exit 1
fi

APP=$1
MAX_SIZE=${2:-4194304}
LOOPS=${3:-20}
TIMEOUT=${TIMEOUT:-600}

# name | test id (tester.hpp) | workgroups | threads per workgroup
ALL_CONFIGS=(
  "put_thread   104 1 1"
  "get_thread   114 1 1"
  "put_wave     163 1 64"
  "get_wave     165 1 64"
  "put_wg       167 1 1024"
  "get_wg       169 1 1024"
  "put_wg_x8    167 8 1024"
  "get_wg_x8    169 8 1024"
)

run_one() {
  local enabled=$1 id=$2 wgs=$3 threads=$4 size
  local -a launcher=(mpirun -n 2 -mca pml "${OMPI_MCA_pml:-ucx}" -mca osc "${OMPI_MCA_osc:-ucx}"
                     --map-by numa $LAUNCHER_ARGS)
  if [ "${ROCSHMEM_TEST_SLR:-0}" = 1 ]; then launcher=(env ROCSHMEM_SLR_NP=2); fi

  for ((size = 4096; size <= MAX_SIZE; size *= 4)); do
    ROCSHMEM_BACKEND=ipc \
    ROCSHMEM_SDMA_ENABLED=1 \
    ROCSHMEM_SDMA_TILE_ENABLED=$enabled \
    ROCSHMEM_SDMA_TILE_THRESHOLD=0 \
    ROCSHMEM_MAX_NUM_CONTEXTS=$wgs \
    ROCSHMEM_HEAP_SIZE=${ROCSHMEM_HEAP_SIZE:-$((4 * 1024 * 1024 * 1024))} \
      timeout "$TIMEOUT" "${launcher[@]}" \
        "$APP" -a "$id" -w "$wgs" -z "$threads" -s "$size" -n "$LOOPS" 2>&1 |
      awk '/^[0-9]/ { print $2, $4, $5 }' || return 1
  done
}

[ -n "$CSV" ] && echo "config,size_bytes,cu_latency_us,sdma_latency_us,cu_gibs,sdma_gibs,speedup" >"$CSV"

status=0
for cfg in "${ALL_CONFIGS[@]}"; do
  read -r name id wgs threads <<<"$cfg"
  if [ -n "$CONFIGS" ] && ! grep -qw "$name" <<<"$CONFIGS"; then continue; fi

  cu=$(run_one 0 "$id" "$wgs" "$threads") || { echo "$name: CU run failed" >&2; status=1; continue; }
  sdma=$(run_one 1 "$id" "$wgs" "$threads") || { echo "$name: SDMA run failed" >&2; status=1; continue; }

  echo
  echo "== $name (-w $wgs -z $threads)"
  printf "%12s %14s %14s %12s %12s %9s\n" "Tile (B)" "CU lat (us)" "SDMA lat (us)" \
    "CU GiB/s" "SDMA GiB/s" "Speedup"
  join <(sort -k1,1 <<<"$cu") <(sort -k1,1 <<<"$sdma") | sort -n -k1,1 |
    while read -r size cu_lat cu_bw sdma_lat sdma_bw; do
      speedup=$(awk -v a="$cu_lat" -v b="$sdma_lat" 'BEGIN { printf "%.2f", a / b }')
      printf "%12s %14s %14s %12s %12s %8sx\n" "$size" "$cu_lat" "$sdma_lat" "$cu_bw" \
        "$sdma_bw" "$speedup"
      [ -n "$CSV" ] && echo "$name,$size,$cu_lat,$sdma_lat,$cu_bw,$sdma_bw,$speedup" >>"$CSV"
    done
done
exit $status
