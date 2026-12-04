#!/usr/bin/env bash
# cgtest.sh LABEL [amdgpu module parameters...]
# Reloads the patched amdgpu with the given parameters and measures when a read's
# data becomes readable, back to back and after 20 us idle.
cd ~/vramscope || exit 1
export LD_LIBRARY_PATH=/opt/rocm/core-10.2/lib
label=$1; shift
sudo rmmod amdgpu || exit 1
sudo insmod ~/vramscope/poll-mod/amdgpu.ko "$@" || exit 1
sleep 6
mask=$(sudo sh -c 'cat /sys/kernel/debug/dri/*/amdgpu_pm_info' | grep -m1 "Clock Gating Flags Mask" | awk '{print $NF}')
for gap in 0 20; do
    out=$(bin/vram-scope --iterations 20000 --gap-us $gap /mnt/mtr/vs 2>&1)
    first=$(echo "$out" | grep -oE "first line readable [0-9.]+ us" | grep -oE "[0-9.]+")
    spread=$(echo "$out" | grep -oE "last line [0-9.]+ us" | grep -oE "[0-9.]+")
    late=$(echo "$out" | grep -oE "LATE: [0-9]+" | grep -oE "[0-9]+")
    echo "$label [$*] cg=$mask gap $gap us: first data $first us, spread $spread us, late $late"
done
stale=$(bin/vram-scope --iterations 50000 --flag-watcher --no-scrub /mnt/mtr/vs 2>&1 | grep -oE "STALE: [0-9]+" | grep -oE "[0-9]+")
echo "$label flag watcher, back to back: stale $stale of 50000"
