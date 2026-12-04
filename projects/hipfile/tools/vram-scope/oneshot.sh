#!/usr/bin/env bash
# oneshot.sh OUT_DIR LABEL IDLE_MS BURST SHOTS SIZES : lone reads on the MTR drive (controller 2).
# SIZES is a comma list; read i transfers SIZES[i % n] bytes, all in one run and so on one clock fix.
# IDLE_MS of sleep comes before every BURST reads (IDLE_MS 0: all back to back). Interrupt-driven,
# then polled. Every read gets a kernel timeline and per-line arrival times.
# EXTRA holds more vram-scope options, MODES is "N" (interrupts), "Y" (polled) or both.
# Needs the patched amdgpu (ais_hipri) and NVMe poll queues.
cd ~/vramscope || exit 1
dir=$1; label=$2; idle=$3; burst=$4; shots=$5; sizes=$6
mkdir -p "$dir"
read -ra extra <<<"${EXTRA:-}"
max=$(echo "$sizes" | tr , '\n' | sort -n | tail -1)
lines=16; [ "$max" -gt 16384 ] && lines=4; [ "$max" -gt 65536 ] && lines=2
for mode in ${MODES:-N Y}; do
    echo "$mode" | sudo tee /sys/module/amdgpu/parameters/ais_hipri > /dev/null
    m=irq; [ "$mode" = Y ] && m=poll
    out=$dir/$label-$m
    bash run-traced.sh 2 "$out" --iterations "$shots" --sizes "$sizes" --idle-ms "$idle" --burst "$burst" \
        --lines-per-page $lines --fast-sample --dither 3 "${extra[@]}" --events "$out.events.csv" --stalls "$out.stalls.csv" /mnt/mtr/vs > "$out.merge.txt" 2>&1
    echo "#### $out"
    python3 shot-merge.py "$out" nvme2q 2>&1 | tee "$out.shots.txt"
done
echo N | sudo tee /sys/module/amdgpu/parameters/ais_hipri > /dev/null
