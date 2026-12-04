#!/usr/bin/env bash
# usage: rep.sh RUNS [taskset-cpu|-] ARGS...   prints the STALE and LATE counts of each run
runs=$1; cpu=$2; shift 2
export LD_LIBRARY_PATH=/opt/rocm/core-10.2/lib
for _ in $(seq "$runs"); do
    if [ "$cpu" = - ]; then out=$(timeout 300 ~/vramscope/bin/vram-scope "$@"); else out=$(timeout 300 taskset -c "$cpu" ~/vramscope/bin/vram-scope "$@"); fi
    stale=$(sed -n 's/.*STALE: \([0-9]*\) of.*/\1/p' <<<"$out")
    late=$(sed -n 's/.*LATE: \([0-9]*\) of.*/\1/p' <<<"$out")
    und=$(sed -n 's/.*not decided: \([0-9]*\)$/\1/p' <<<"$out" | head -1)
    dur=$(sed -n 's/.*hipFileRead took \([0-9.]*\) us.*/\1/p' <<<"$out")
    printf 'stale=%s late=%s undecided=%s read_us=%s | ' "${stale:--}" "${late:--}" "${und:--}" "${dur:--}"
done
echo
