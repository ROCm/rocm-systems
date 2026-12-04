#!/usr/bin/env bash
# hdp-try.sh LABEL [NAME=HEXVALUE ...] : sets HDP registers, measures, and puts the old values back.
# Measures, with polled reads on the MTR: when a 4 KiB read's first data is readable back to back and
# after 20 us of idle, and how many first looks of a kernel waiting on a DRAM flag are stale.
cd ~/vramscope || exit 1
export LD_LIBRARY_PATH=/opt/rocm/core-10.2/lib
label=$1; shift
declare -A old
for kv in "$@"; do n=${kv%%=*}; old[$n]=$(bash hdp-reg.sh read "$n"); bash hdp-reg.sh write "$n" "${kv##*=}"; done
state=""; for kv in "$@"; do n=${kv%%=*}; state+=" $n=$(bash hdp-reg.sh read "$n")"; done
echo Y | sudo tee /sys/module/amdgpu/parameters/ais_hipri > /dev/null
first() { timeout 120 bin/vram-scope --iterations 20000 --fast-sample --lines-per-page 16 "$@" /mnt/mtr/vs | grep "first line readable" | sed 's/.*readable \([0-9.]*\) us.*/\1/'; }
b2b=$(first); idle=$(first --gap-us 20)
stale=$(timeout 120 bin/vram-scope --iterations 20000 --flag-watcher --no-scrub --gap-us 20 /mnt/mtr/vs | grep STALE | sed 's/.*STALE: \([0-9]*\) of.*/\1/')
echo N | sudo tee /sys/module/amdgpu/parameters/ais_hipri > /dev/null
for n in "${!old[@]}"; do bash hdp-reg.sh write "$n" "${old[$n]}"; done
errs=$(sudo dmesg | grep -ciE "amdgpu.*(timeout|reset|lost)")
echo "$label |$state | first data b2b ${b2b:-FAILED} us, after 20 us idle ${idle:-FAILED} us | stale ${stale:-FAILED} of 20000 | driver errors so far $errs"
