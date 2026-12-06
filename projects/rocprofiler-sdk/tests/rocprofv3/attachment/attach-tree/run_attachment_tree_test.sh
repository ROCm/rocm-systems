#!/bin/bash

# MIT License
#
# Copyright (c) 2025 Advanced Micro Devices, Inc. All rights reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.

set -e

wait_for_attach_ready() {
    local pid=$1
    local max_wait=30
    local elapsed=0
    echo "Waiting for rocp-bg-attach thread in PID ${pid}..."
    while [ $elapsed -lt $max_wait ]; do
        if ! kill -0 "$pid" 2>/dev/null; then
            echo "PID $pid exited before rocp-bg-attach became ready" >&2
            return 1
        fi
        if grep -ql "rocp-bg-attach" /proc/${pid}/task/*/comm 2>/dev/null; then
            echo "Attachment ready (${elapsed}s elapsed)"
            return 0
        fi
        sleep 1
        elapsed=$((elapsed + 1))
    done
    echo "Timed out after ${max_wait}s waiting for rocp-bg-attach thread"
    return 1
}

# Arguments
TEST_APP=$1
ROCPROFV3=$2
OUTPUT_DIR=${3:-${PWD}}
LOG_LEVEL=${4:-info}
OUTPUT_FILENAME=${5:-out}

# Set environment variables required for attachment
export ROCP_TOOL_ATTACH=1

OUTPUT_SUBDIR="attachment-output"
OUTPUT_FORMAT="json rocpd"

# Clean up any existing output
rm -rf ${OUTPUT_DIR}/${OUTPUT_SUBDIR}
mkdir -p ${OUTPUT_DIR}/${OUTPUT_SUBDIR}

# Check for permissions. We need to be able to ptrace any process in the system. (ptrace_scope == 0)
# First, if the ptrace_scope variable is not present, we assume there is no restriction and we can proceed normally.
# Next, if ptrace_scope would disallow this test, also confirm we are not root (which would allow it anyways.) (id -u != 0)
# Finally, confirm this process or python3 doesn't have CAP_SYS_PTRACE, which would allow the test also.
if [ -e /proc/sys/kernel/yama/ptrace_scope ]                             \
&& [ $(cat /proc/sys/kernel/yama/ptrace_scope) -ne 0 ]                   \
&& [ $(id -u) -ne 0 ]                                                    \
&& [[ $(getpcaps self) != *"cap_sys_ptrace"* ]]                          \
&& [[ $(getcap $(readlink -f $(which python3))) != *"cap_sys_ptrace"* ]]
    then
    echo "ptrace_scope is not 0, user is not root, and CAP_SYS_PTRACE is not present, so test cannot be completed. This test is skipped."
    touch ${OUTPUT_DIR}/${OUTPUT_SUBDIR}/skipped
    exit 0
fi

# Check for pgrep before continuing
# TODO: Remove when pgrep is available in all test environments
if ! command -v pgrep > /dev/null 2>&1; then
    echo "pgrep is not installed on this system. This test is skipped."
    touch ${OUTPUT_DIR}/${OUTPUT_SUBDIR}/skipped
    exit 0
fi

# Start the test application in the background with --fork-child so it spawns
# a child process, exercising rocprofv3 --attach-children tree attachment.
echo "Launching test application: ${TEST_APP}"
# Give the app and its descendants a dedicated process group for failure cleanup.
set -m
LD_PRELOAD=${ROCPROF_PRELOAD} "${TEST_APP}" --fork-child &
APP_PID=$!
set +m

cleanup_app_on_exit() {
    local rc=$?
    if (( rc != 0 )); then
        echo "Attachment test failed (status $rc). App process group $APP_PID at cleanup:" >&2
        ps -eLo pgid=,pid=,ppid=,tid=,stat=,wchan:32=,comm= |
            awk -v group="$APP_PID" '$1 == group' >&2 || true
        # The parent may already have exited while its child still holds CTest's pipe.
        # Let the app join its workers and reap its child before forcing shutdown.
        kill -INT -- "-$APP_PID" 2>/dev/null || true
        # Bound graceful shutdown so cleanup fits inside the native CTest deadline.
        timeout 2s tail --pid="$APP_PID" -f /dev/null || true
        kill -KILL -- "-$APP_PID" 2>/dev/null || true
        wait "$APP_PID" 2>/dev/null || true
    fi
}
trap cleanup_app_on_exit EXIT

# Wait for the parent to be ready for attachment
wait_for_attach_ready $APP_PID

# Check if the application is still running
if ! kill -0 $APP_PID 2>/dev/null; then
    echo "Test application failed to start or exited early"
    exit 1
fi

# Find the child process PID
CHILD_PID=$(pgrep -P $APP_PID | head -1)
if [ -z "$CHILD_PID" ]; then
    echo "Error: could not find child process of PID $APP_PID"
    exit 1
fi

# Wait for the child to be ready for attachment
wait_for_attach_ready $CHILD_PID

echo "Test application started with PID: $APP_PID, child PID: $CHILD_PID"

if [ ! -f "${ROCPROFV3}" ]; then
    echo "Error: rocprofv3 not found at ${ROCPROFV3}"
    exit 1
fi

echo "Attaching profiler to PID $APP_PID and children for 500 milliseconds..."

# Run rocprofv3 with --attach and --attach-children options.
# No -o flag: each process uses the default %hostname%/%pid% naming so
# parent and child get separate output files.
LD_PRELOAD=${ROCPROF_PRELOAD} ${ROCPROFV3} --attach $APP_PID --attach-children --attach-duration-msec 500 -s -f ${OUTPUT_FORMAT} --stats --summary --group-by-queue --attach-sync-output -d ${OUTPUT_DIR}/${OUTPUT_SUBDIR} --log-level ${LOG_LEVEL} &
ROCPROF_PID=$!
echo "rocprofv3 PID: $ROCPROF_PID"

# Wait for the attach process to complete
wait "$ROCPROF_PID" || {
    rc=$?
    echo "rocprofv3_attach test failed with exit code $rc" >&2
    exit "$rc"
}

echo "Profiler detached successfully"

# End the running application
echo "Sending SIGINT to application..."
kill -2 $APP_PID 2>/dev/null
wait "$APP_PID" || {
    rc=$?
    echo "Test application failed with exit code $rc" >&2
    exit "$rc"
}

trap - EXIT
echo "Test application completed successfully"

echo "Checking for generated output files..."
ls -laR ${OUTPUT_DIR}/${OUTPUT_SUBDIR}/

# Locate the child process's output files. With default naming the files are
# under a subdirectory named after the hostname and contain the PID in the
# filename, e.g. attachment-output/<hostname>/<child_pid>_results.json
mapfile -t child_outputs < <(find "${OUTPUT_DIR}/${OUTPUT_SUBDIR}" -regextype posix-extended -type f \
    -regex ".*/${CHILD_PID}(_[0-9]+)?_results[.]json")
if (( ${#child_outputs[@]} != 1 )); then
    echo "Expected one results JSON for child PID $CHILD_PID, found ${#child_outputs[@]}" >&2
    exit 1
fi
CHILD_JSON=${child_outputs[0]}
echo "Found child JSON output: $CHILD_JSON"

# Use the same PID and optional numeric suffix for both fixture outputs.
for ext in json db; do
    cp "${CHILD_JSON%.json}.$ext" "${OUTPUT_DIR}/${OUTPUT_SUBDIR}/${OUTPUT_FILENAME}_results.$ext"
done

echo "Attachment tree test completed successfully"
exit 0
