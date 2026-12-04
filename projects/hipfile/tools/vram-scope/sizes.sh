#!/usr/bin/env bash
# sizes.sh: 4, 8 and 16 KiB reads on the MTR drive, interrupt-driven and polled,
# back to back and 20 us apart. Needs the patched amdgpu (ais_hipri) and poll queues.
cd ~/vramscope || exit 1
export LD_LIBRARY_PATH=/opt/rocm/core-10.2/lib
dir=${1:-/mnt/mtr/vs}
hipri() { echo "$1" | sudo tee /sys/module/amdgpu/parameters/ais_hipri > /dev/null; }
for size in 4096 8192 16384; do
    for mode in N Y; do
        hipri $mode
        for gap in 0 20; do
            out=$(bin/vram-scope --iterations 50000 --io-size $size --lines-per-page 64 --gap-us $gap "$dir" 2>&1)
            took=$(echo "$out" | grep -oE "hipFileRead took [0-9.]+ us" | grep -oE "[0-9.]+")
            first=$(echo "$out" | grep -oE "first line readable [0-9.]+ us" | grep -oE "[0-9.]+")
            spread=$(echo "$out" | grep -oE "last line [0-9.]+ us" | grep -oE "[0-9.]+")
            late=$(echo "$out" | grep -oE "LATE: [0-9]+" | grep -oE "[0-9]+")
            shape=$(echo "$out" | grep -E "the whole read:" | sed 's/^ *//')
            stale=$(bin/vram-scope --iterations 50000 --io-size $size --gap-us $gap --flag-watcher --no-scrub "$dir" 2>&1 | grep -oE "STALE: [0-9]+" | grep -oE "[0-9]+")
            stale_bar=$(bin/vram-scope --iterations 50000 --io-size $size --gap-us $gap --flag-watcher --no-scrub --bar-toucher read "$dir" 2>&1 | grep -oE "STALE: [0-9]+" | grep -oE "[0-9]+")
            echo "size $size polled=$mode gap $gap: read $took us, first data $first us, spread $spread us, scrubber late $late of 50000, flag stale $stale (with BAR reader $stale_bar) of 50000; $shape"
        done
    done
done
hipri N
