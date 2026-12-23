#!/bin/bash
###############################################################################
# List populated ATT dispatch directories under a rocprofv3 --att LOG_DIR.
#
# rocprofv3 --att creates one ui_output_agent_<pid>_dispatch_<id>/ directory
# per (process, kernel-dispatch) pair it sees, including ones that never
# matched --kernel-include-regex or landed on an untraced CU/shader-engine.
# Those are ~130-byte empty shells. The dispatch(es) with real trace data
# are usually multi-MB. This script finds the real ones so you don't have to
# `ls -la` and guess.
#
# Usage:
#   find-dispatch.sh <log_dir> [min_bytes]
#
#   <log_dir>   : e.g. ./build/profiles/logs-wgput-vol-buffer-unaligned
#   [min_bytes] : default 1000
#
# Prints "<size_bytes>  <path>" sorted largest-first.
###############################################################################
set -euo pipefail

LOG_DIR=${1:?"usage: find-dispatch.sh <log_dir> [min_bytes]"}
MIN_BYTES=${2:-1000}

if [ ! -d "$LOG_DIR" ]; then
  echo "error: $LOG_DIR does not exist" >&2
  exit 1
fi

TMPFILE=$(mktemp)
trap 'rm -f "$TMPFILE"' EXIT

find "$LOG_DIR" -iname "code.json" -print0 | while IFS= read -r -d '' f; do
  sz=$(stat -c%s "$f")
  if [ "$sz" -gt "$MIN_BYTES" ]; then
    printf "%d\t%s\n" "$sz" "$(dirname "$f")"
  fi
done > "$TMPFILE"

if [ ! -s "$TMPFILE" ]; then
  echo "no dispatch under $LOG_DIR has a code.json > $MIN_BYTES bytes" >&2
  exit 1
fi

sort -t$'\t' -k1,1nr "$TMPFILE" | awk -F'\t' '{printf "%10d bytes  %s\n", $1, $2}'
