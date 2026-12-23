#!/usr/bin/env bash
cd ~/p-armtrig
ROCM_PATH=/opt/rocm RCCL_BUILD=~/p-armtrig/rccl-build ARCH=gfx1250-strict ./build.sh 2>&1 | grep -E "error|built"
export HIP_VISIBLE_DEVICES=${GPUS:-0,1} HSA_NO_SCRATCH_RECLAIM=1 HSA_COREDUMP_PATTERN=/dev/null
B=./build-gfx1250-strict/sdma_arm_trigger
run() { echo "--- $*"; timeout -k 10 180 $B pingpong --iters 2000 --trigger-mem 1 "$@" < /dev/null 2>&1 | grep -E "one-way|parked|fault|failed|queue 0->1"; }
echo "### 8 B rerun"
for i in 1 2; do run --bytes 8 --modes quiet,armed; run --bytes 8 --modes quiet,armed --src-mem 1 --dst-mem 1; done
echo "### parked on the sending engine (0) vs another engine (2)"
for e in 0 2; do for n in 1 2 3 4 5; do run --bytes 8 --modes quiet,armed --parked $n --parked-engine $e; done; done
