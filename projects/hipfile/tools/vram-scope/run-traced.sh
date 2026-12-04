#!/usr/bin/env bash
# Runs vram-scope with the kernel's NVMe timeline traced, and merges the two.
#   usage: run-traced.sh NVME_CTRL_ID OUT_PREFIX VRAM-SCOPE-ARGS...
here=$(cd "$(dirname "$0")" && pwd)
ctrl=$1; out=$2; shift 2
export LD_LIBRARY_PATH=/opt/rocm/core-10.2/lib
sudo rm -f "$out.trace.csv"
sudo bpftrace -o "$out.trace.csv" "$here/nvme-trace.bt" "$ctrl" &
sleep 4
"$here/bin/vram-scope" --ios "$out.ios.csv" "$@" > "$out.scope.txt"
sleep 1
sudo pkill -INT -x bpftrace
wait
python3 "$here/scope-merge.py" "$out.ios.csv" "$out.trace.csv" "nvme${ctrl}q" "$out.reads.csv"
