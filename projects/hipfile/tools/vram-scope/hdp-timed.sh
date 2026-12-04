#!/usr/bin/env bash
# hdp-timed.sh OUT_DIR LABEL SIZE ITERATIONS [vram-scope options...] : hipFileRead into VRAM on the MTR
# while hdp-poll logs every change of HDP_OUTSTANDING_REQ, then hdp-merge.py lines the two up.
cd ~/vramscope || exit 1
dir=$1; label=$2; size=$3; iterations=$4; shift 4
mkdir -p "$dir"
out=$dir/$label
sudo true
(LD_LIBRARY_PATH=/opt/rocm/core-10.2/lib timeout 300 bin/vram-scope --iterations "$iterations" --io-size "$size" \
    --lines-per-page 16 --fast-sample --dither 3 --ios "$out.ios.csv" --events "$out.events.csv" "$@" /mnt/mtr/vs \
    > "$out.scope.txt" 2>&1 &)
sudo bin/hdp-poll 0000:10:00.0 300 $((0xF20 + 0xd1)) "$out.reg.csv" | tee "$out.poll.txt" > /dev/null &
sleep 1
while pgrep -x vram-scope > /dev/null; do sleep 0.2; done
sudo pkill -INT -x hdp-poll
wait
echo "#### $label: size $size $*"
python3 hdp-merge.py "$out"
