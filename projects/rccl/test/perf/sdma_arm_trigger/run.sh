#!/usr/bin/env bash
# Sweep for the go/no-go note: ping-pong over sizes and poll intervals, then the same-engine
# interference check. Pick the two GPUs with HIP_VISIBLE_DEVICES.
#   BIN=./build-gfx942/sdma_arm_trigger ./run.sh
set -u
BIN=${BIN:?}
ITERS=${ITERS:-2000}
export HSA_NO_SCRATCH_RECLAIM=1
echo "== $(hostname -s) HIP_VISIBLE_DEVICES=${HIP_VISIBLE_DEVICES:-all} $(date +%F_%T)"
for bytes in ${SIZES:-8 4096 65536}; do
  for interval in ${INTERVALS:-1 10 100}; do
    timeout 120 "$BIN" pingpong --iters "$ITERS" --bytes "$bytes" --interval "$interval" || echo "pingpong rc=$?"
  done
done
for interval in ${INTERVALS:-1 10 100}; do
  timeout 120 "$BIN" interfere --iters "$ITERS" --bytes 4096 --interval "$interval" || echo "interfere rc=$?"
done
for bytes in ${SIZES:-8 4096 65536}; do
  timeout 120 "$BIN" pingpong --iters "$ITERS" --bytes "$bytes" --interval 10 --park-neighbor 1 || echo "neighbor rc=$?"
done
timeout 600 "$BIN" engines --iters "$ITERS" --bytes 4096 --interval 10 || echo "engines rc=$?"
echo "== done $(date +%T)"
