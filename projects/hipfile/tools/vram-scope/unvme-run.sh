#!/usr/bin/env bash
# unvme-run.sh OUT_DIR LABEL SIZES ITERATIONS [vram-scope options...] : one run of vram-scope under the
# user-space NVMe driver (the MTR must be on vfio-pci: unvme/to-vfio.sh vfio), then the per-read merge.
cd ~/vramscope || exit 1
dir=$1; label=$2; sizes=$3; iterations=$4; shift 4
mkdir -p "$dir"
max=$(echo "$sizes" | tr , '\n' | sort -n | tail -1)
out=$dir/$label
sudo LD_LIBRARY_PATH=/opt/rocm/core-10.2/lib timeout 600 bin/vram-scope --drive 0000:81:00.0 --io-size "$max" --sizes "$sizes" \
    --iterations "$iterations" --lines-per-page 16 --fast-sample --dither 3 --ios "$out.ios.csv" --events "$out.events.csv" \
    "$@" 2>&1 | tee "$out.scope.txt" > /dev/null
sudo chown "$USER" "$out".*
echo "#### $label: $*"
grep -E "queue watcher,|stale" "$out.scope.txt" | head -6
python3 shot-merge.py "$out" none 2>&1 | grep -vE "hipFileRead called|interrupt handler|CPU stored|^$|us after the NVMe"
