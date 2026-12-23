#!/usr/bin/env bash
# AICOMRCCL-4399 M0 on MI450: cached payload buffers, many parked queues, packet patching.
cd ~/p-armtrig
ROCM_PATH=/opt/rocm RCCL_BUILD=~/p-armtrig/rccl-build ARCH=gfx1250-strict ./build.sh 2>&1 | grep -E "error|built"
export HIP_VISIBLE_DEVICES=${GPUS:-0,1} HSA_NO_SCRATCH_RECLAIM=1 HSA_COREDUMP_PATTERN=/dev/null
B=./build-gfx1250-strict/sdma_arm_trigger
run() { echo "--- $*"; timeout -k 10 180 $B pingpong --iters 2000 --trigger-mem 1 "$@" < /dev/null 2>&1 | grep -E "one-way|parked|src |fault|failed"; }
echo "== $(hostname -s) $(date +%F_%T)"
echo "### 1. payload buffers"
for b in 8 4096 65536; do
  run --bytes $b --modes quiet,armed
  run --bytes $b --modes quiet,armed --src-mem 1
  run --bytes $b --modes quiet,armed --dst-mem 1
  run --bytes $b --modes quiet,armed --src-mem 1 --dst-mem 1
done
echo "### 2. parked queues"
for n in 0 8 16 24 32; do run --bytes 8 --modes quiet,armed --parked $n; done
echo "### 3. packet patching"
for b in 16 4096 65536; do run --bytes $b --modes armed,armed-fence --patch 1; done
echo "== done $(date +%T)"
