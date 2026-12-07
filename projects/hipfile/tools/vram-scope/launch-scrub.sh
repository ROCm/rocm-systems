#!/usr/bin/env bash
# launch-scrub.sh OUT_DIR LABEL POLLED SIZE ITERATIONS [vram-scope options...] : hipFileRead into VRAM on
# the MTR with the scrubber running throughout and, after each read returns, a second kernel launched on
# another stream that looks at every line of the read (vram-scope --launch-scrub). POLLED is Y or N
# (ais_hipri of the patched amdgpu). launch-merge.py then lines the two kernels up.
cd ~/vramscope || exit 1
dir=$1; label=$2; polled=$3; size=$4; iterations=$5; shift 5
mkdir -p "$dir"
out=$dir/$label
echo "$polled" | sudo tee /sys/module/amdgpu/parameters/ais_hipri > /dev/null
echo "#### $label: polled $polled, size $size, $*"
LD_LIBRARY_PATH=/opt/rocm/core-10.2/lib timeout 900 bin/vram-scope --launch-scrub --iterations "$iterations" \
    --io-size "$size" --lines-per-page 16 --fast-sample --dither 3 --ios "$out.ios.csv" \
    --events "$out.events.csv" --launches "$out.launches.csv" "$@" /mnt/mtr/vs > "$out.scope.txt" 2>&1
echo N | sudo tee /sys/module/amdgpu/parameters/ais_hipri > /dev/null
grep -A4 "^launch check" "$out.scope.txt"
python3 launch-merge.py "$out"
