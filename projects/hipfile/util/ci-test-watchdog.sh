#!/usr/bin/env bash
# Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# TEMPORARY, for debugging hangs in CI. Do not merge.
#
# Runs a command (ctest) and watches for hipFile test programs that run for
# longer than a limit. A hung test is otherwise killed by ctest or the CI
# runner, and its thread stacks never reach the log.
#
#   - A test that already runs under gdb (the stress tests) is sent SIGINT.
#     gdb stops it and carries on with its own "thread apply all bt".
#   - Any other test (the system tests) gets gdb attached to print the
#     stacks, and is then killed. Attaching needs CAP_SYS_PTRACE in a
#     container.
#
# Either way the test fails and ctest moves on to the next one. The exit
# status is the command's.
#
# Usage: ci-test-watchdog.sh <limit-seconds> <command> [args...]

set -u

if (($# < 2)); then
    echo "Usage: $0 <limit-seconds> <command> [args...]" >&2
    exit 2
fi

readonly LIMIT="$1"
shift

# How often to look, and how long to give gdb before giving up on it.
readonly POLL=5
readonly GRACE=120

# /proc/<pid>/comm holds at most 15 characters of the program's name.
readonly WATCHED=(
    "hipfile_system_"
    "async_mt"
    "batch_mt"
    "state_mt"
    "hipfileread-cpu"
)

is_watched() {
    local name
    for name in "${WATCHED[@]}"; do
        [[ "$1" == "${name}" ]] && return 0
    done
    return 1
}

# Prints the pid of the process tracing $1, or 0.
tracer_of() {
    awk '/^TracerPid:/ { print $2 }' "/proc/$1/status" 2>/dev/null || echo 0
}

watch() {
    local -A first_seen=()
    local -A interrupted=()
    local dir pid comm now age tracer

    while true; do
        sleep "${POLL}"
        now="${SECONDS}"
        for dir in /proc/[0-9]*; do
            pid="${dir#/proc/}"
            comm="$(cat "${dir}/comm" 2>/dev/null)" || continue
            is_watched "${comm}" || continue

            if [[ -z "${first_seen[${pid}]:-}" ]]; then
                first_seen[${pid}]="${now}"
                continue
            fi
            age=$((now - first_seen[${pid}]))

            if [[ -n "${interrupted[${pid}]:-}" ]]; then
                if ((now - interrupted[${pid}] > GRACE)); then
                    echo "watchdog: ${comm} (pid ${pid}) is still running ${GRACE}s after SIGINT; killing it"
                    tracer="$(tracer_of "${pid}")"
                    kill -KILL "${pid}" 2>/dev/null
                    if [[ -n "${tracer}" && "${tracer}" != 0 ]]; then
                        kill -KILL "${tracer}" 2>/dev/null
                    fi
                    unset "interrupted[${pid}]"
                fi
                continue
            fi

            ((age > LIMIT)) || continue

            tracer="$(tracer_of "${pid}")"
            echo "watchdog: ${comm} (pid ${pid}) has run for ${age}s, limit ${LIMIT}s"
            echo "watchdog: command line: $(tr '\0' ' ' <"${dir}/cmdline" 2>/dev/null)"
            if [[ -n "${tracer}" && "${tracer}" != 0 ]]; then
                echo "watchdog: sending SIGINT so the gdb running it (pid ${tracer}) prints the stacks"
                kill -INT "${pid}" 2>/dev/null
                interrupted[${pid}]="${now}"
            else
                echo "watchdog: attaching gdb to print the stacks"
                timeout --kill-after=10 "${GRACE}" \
                    gdb --batch --quiet -p "${pid}" -ex "thread apply all bt" 2>&1
                echo "watchdog: killing ${comm} (pid ${pid})"
                kill -KILL "${pid}" 2>/dev/null
            fi
        done
    done
}

watch &
readonly WATCH_PID=$!

"$@"
status=$?

kill "${WATCH_PID}" 2>/dev/null
wait "${WATCH_PID}" 2>/dev/null

exit "${status}"
