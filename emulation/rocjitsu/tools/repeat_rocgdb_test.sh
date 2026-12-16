#!/usr/bin/env bash
#
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
#
# Run one or more gdb.rocm files repeatedly and report how many iterations were
# clean, i.e. had no test case outside the baseline (see run_rocgdb_official.py).
#
# Iterations run one after another, so a flake count never depends on host load
# from the script itself. Every run works in a private copy of the testsuite
# build directory and owns its emulated GPUs, so runs do not collide there. The
# one shared thing is <out-dir>: each iteration deletes and rewrites its
# iter-NNN below it, so the lock below keeps a second invocation with the same
# <out-dir> from clobbering the first.
#
# Usage: repeat_rocgdb_test.sh <iterations> <out-dir> <test.exp> [test.exp ...] \
#            [-- <run_rocgdb_official.py options>]
# The options must include --testsuite-build, and pick --profile, --jobs, ....
set -uo pipefail

usage() {
    echo "Usage: $(basename "$0") <iterations> <out-dir> <test.exp> [test.exp ...]" \
        "[-- <run_rocgdb_official.py options>]" >&2
    exit 2
}

[ $# -ge 3 ] || usage
case $1 in
    '' | *[!0-9]*) usage ;;
esac
[ "$1" -ge 1 ] || usage

iterations=$1
outdir=$2
shift 2

tests=()
while [ $# -gt 0 ] && [ "$1" != -- ]; do
    tests+=("$1")
    shift
done
[ "${1:-}" != -- ] || shift
[ ${#tests[@]} -ge 1 ] || usage

# These would turn the runs into something else: --from-results skips them,
# --write-baseline accepts whatever they find, and --help and --reap run none.
for arg in "$@"; do
    case $arg in
        --from-results | --from-results=* | --write-baseline | --write-baseline=* | \
            --help | -h | --reap | --reap=*)
            echo "$(basename "$0"): ${arg%%=*} cannot be forwarded" >&2
            exit 2
            ;;
    esac
done

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd) || exit 1

mkdir -p "$outdir" || exit 1

exec 9>"$outdir/.repeat.lock"
if ! flock -n 9; then
    echo "another repeat_rocgdb_test.sh holds $outdir/.repeat.lock" >&2
    exit 2
fi

passed=0
for i in $(seq 1 "$iterations"); do
    run="$outdir/iter-$(printf '%03d' "$i")"
    rm -rf "$run"
    # Ours come last: the runner takes the last --output and --tests it is given.
    python3 "$here/run_rocgdb_official.py" "$@" --output "$run" --tests "${tests[@]}" \
        > "$run.console" 2>&1
    rc=$?
    # Exit 0 without a summary means no tests ran.
    if [ $rc -eq 0 ] && [ -f "$run/summary.json" ]; then
        passed=$((passed + 1))
        echo "iter $i: PASS"
    else
        echo "iter $i: FAIL (rc=$rc)"
        # The runner decides what counts as a failure; show what it reported.
        grep -E '^(NEW|INCOMPLETE) ' "$run.console" | sed 's/^/    /'
    fi
done
echo "clean iterations: $passed/$iterations"
[ "$passed" -eq "$iterations" ]
