#!/usr/bin/env bash
# sizes-traced.sh: traced timelines of 8 and 16 KiB reads on the MTR drive (controller 2),
# interrupt-driven and polled, back to back and 20 us apart. Writes /tmp/tl-*.reads.csv.
cd ~/vramscope || exit 1
for size in 8192 16384; do
    k=$((size / 1024))k
    for mode in N Y; do
        echo $mode | sudo tee /sys/module/amdgpu/parameters/ais_hipri > /dev/null
        m=irq; [ $mode = Y ] && m=poll
        bash run-traced.sh 2 /tmp/tl-$m-$k --iterations 30000 --io-size $size /mnt/mtr/vs > /tmp/tl-$m-$k.merge.txt 2>&1
        bash run-traced.sh 2 /tmp/tl-$m-gap20-$k --iterations 20000 --io-size $size --gap-us 20 /mnt/mtr/vs > /tmp/tl-$m-gap20-$k.merge.txt 2>&1
        for f in /tmp/tl-$m-$k /tmp/tl-$m-gap20-$k; do
            echo "== $f"; grep -A5 "reads whose last data" "$f.merge.txt" | tail -4
        done
    done
done
echo N | sudo tee /sys/module/amdgpu/parameters/ais_hipri > /dev/null
wc -l /tmp/tl-*k.reads.csv
