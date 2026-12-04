#!/usr/bin/env bash
# One line per vram-scope run.  usage: matrix.sh DIR LABEL ARGS...
dir=$1; label=$2; shift 2
export LD_LIBRARY_PATH=/opt/rocm/core-10.2/lib
out=$(timeout 600 ~/vramscope/bin/vram-scope "$@" "$dir" 2>&1)
g() { sed -n "$1" <<<"$out" | head -1; }
printf '%-34s reads=%s read_us=%s first_us=%s spread_us=%s late=%s undecided=%s after_fix=%s stale=%s foreign=%s wrongfinal=%s %s\n' "$label" \
  "$(g 's/^ *\([0-9]*\) reads in.*/\1/p')" "$(g 's/.*hipFileRead took \([0-9.]*\) us.*/\1/p')" \
  "$(g 's/.*first line readable \([-0-9.]*\) us.*/\1/p')" "$(g 's/.*last line \([-0-9.]*\) us after the first.*/\1/p')" \
  "$(g 's/.*LATE: \([0-9]*\) of.*/\1/p')" "$(g 's/.*not decided: \([0-9]*\)$/\1/p')" "$(g 's/.*still late after --after-read: \([0-9]*\)/\1/p')" \
  "$(g 's/.*STALE: \([0-9]*\) of.*/\1/p')" "$(g 's/.*no read should have brought: \([0-9]*\)/\1/p')" "$(g 's/.*at the end: \([0-9]*\)/\1/p')" "$(tail -1 <<<"$out")"
