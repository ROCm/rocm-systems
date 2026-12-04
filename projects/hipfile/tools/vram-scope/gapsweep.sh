#!/usr/bin/env bash
# gapsweep.sh DIRECTORY LABEL: first-data delay and late count against the idle gap between reads
cd ~/vramscope || exit 1
export LD_LIBRARY_PATH=/opt/rocm/core-10.2/lib
echo "== $2 aspm=$(cat /sys/module/pcie_aspm/parameters/policy)"
for gap in 0 2 5 10 15 20 30 50 100 200 500 1000; do
    out=$(bin/vram-scope --iterations 20000 --gap-us "$gap" "$1" 2>&1)
    first=$(echo "$out" | grep -oE "first line readable [0-9.]+ us" | grep -oE "[0-9.]+")
    late=$(echo "$out" | grep -oE "LATE: [0-9]+" | grep -oE "[0-9]+")
    read_us=$(echo "$out" | grep -E "^ *reads|median" | grep -oE "median [0-9.]+ us|[0-9.]+ us \(median\)" | head -1)
    echo "gap $gap us: first data $first us after submit, late $late of 20000, $read_us, $(echo "$out" | tail -1)"
done
