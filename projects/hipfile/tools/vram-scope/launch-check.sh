#!/usr/bin/env bash
# launch-check.sh OUT_DIR : hipFileRead into VRAM on the MTR, then a kernel launched after the return
# checks the data (vram-scope --launch-check). Interrupt-driven and polled reads, several sizes,
# buffer kinds and load kinds. Needs the patched amdgpu (ais_hipri).
cd ~/vramscope || exit 1
dir=$1; mkdir -p "$dir"
run() { # label mode args...
    label=$1; mode=$2; shift 2
    echo "$mode" | sudo tee /sys/module/amdgpu/parameters/ais_hipri > /dev/null
    echo "#### $label (polled $mode): $*"
    LD_LIBRARY_PATH=/opt/rocm/core-10.2/lib timeout 900 bin/vram-scope --launch-check "$@" /mnt/mtr/vs 2>&1 | tee "$dir/$label.txt" | grep -vE "^launch check"
}
for mode in Y N; do
    run "mix-$mode" "$mode" --iterations 300000 --io-size 65536 --sizes 4096,8192,16384,65536
    run "4k-$mode" "$mode" --iterations 200000
    run "4k-plain-$mode" "$mode" --iterations 100000 --loads plain
    run "4k-default-$mode" "$mode" --iterations 100000 --memory default --loads plain
    run "4k-fine-$mode" "$mode" --iterations 100000 --memory fine
    run "4k-idle1-$mode" "$mode" --iterations 5000 --idle-ms 1 --idle-spin
    run "4k-idle100-$mode" "$mode" --iterations 300 --idle-ms 100 --idle-spin
done
echo N | sudo tee /sys/module/amdgpu/parameters/ais_hipri > /dev/null
