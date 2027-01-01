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

expect_reattach_config_rejected() {
    local option_name=$1
    local selected_regions=$2
    local selected_regions_ref_count=$3
    local log_file="${OUTPUT_DIR}/${OUTPUT_SUBDIR}/reject-${option_name}.log"
    local exit_code=0

    echo "Reattaching with changed ${option_name}..."
    LD_PRELOAD="${ROCPROF_PRELOAD}" "${ROCPROFV3}" --attach "${APP_PID}" \
        --attach-duration-msec 500 "${COLLECTION_ARGS[@]}" \
        --attach-sync-output -d "${OUTPUT_DIR}/${OUTPUT_SUBDIR}" \
        --log-level "${LOG_LEVEL}" --selected-regions "${selected_regions}" \
        --selected-regions-ref-count "${selected_regions_ref_count}" \
        >"${log_file}" 2>&1 || exit_code=$?

    if [ "${exit_code}" -ne 1 ]; then
        echo "Expected changed ${option_name} to be rejected with exit code 1; got ${exit_code}"
        cat "${log_file}"
        return 1
    fi

    local expected_message="Option '${option_name}' has conflicting values: True vs False"
    if ! grep -Fq "${expected_message}" "${log_file}"; then
        echo "Reattachment did not report the expected ${option_name} mismatch"
        cat "${log_file}"
        return 1
    fi

    if ! kill -0 "${APP_PID}" 2>/dev/null; then
        echo "Test application exited after the rejected reattachment"
        cat "${log_file}"
        return 1
    fi

    echo "Reattachment rejected changed ${option_name} as expected"
}

expect_direct_filter_rejected() {
    local option_name=$1
    local env_assignment=$2
    local case_name=${3:-${option_name}}
    local log_file="${OUTPUT_DIR}/${OUTPUT_SUBDIR}/reject-${case_name}.log"
    local exit_code=0

    # Bypass the rocprofv3 configuration cache without removing it.
    env "${env_assignment}" LD_PRELOAD="${ROCPROF_PRELOAD}" \
        "${ROCPROF_ATTACH}" --pid "${APP_PID}" --attach-children=false --attach-duration-msec 500 \
        >"${log_file}" 2>&1 || exit_code=$?

    if [ "${exit_code}" -ne 1 ] ||
        ! grep -Fq "Reattach cannot change --${option_name}" "${log_file}"; then
        echo "Expected direct reattachment to reject ${case_name}; exit code: ${exit_code}"
        cat "${log_file}"
        return 1
    fi

    if ! kill -0 "${APP_PID}" 2>/dev/null; then
        echo "Test application exited after the rejected reattachment"
        cat "${log_file}"
        return 1
    fi
}

# Arguments
TEST_APP=$1
ROCPROFV3=$2
ROCPROF_ATTACH="$(dirname "${ROCPROFV3}")/rocprof-attach"
OUTPUT_DIR=${3:-${PWD}}
LOG_LEVEL=${4:-info}
OUTPUT_FILENAME=${5:-out}
FILTER_REJECTION=${6:-false}

# Set environment variables required for attachment
export ROCP_TOOL_ATTACH=1

OUTPUT_SUBDIR="attachment-output"
COLLECTION_ARGS=(-s -f json rocpd --stats --summary --group-by-queue)
TEST_APP_ARGS=()
if [ "${FILTER_REJECTION}" = true ]; then
    # Tracing sees both kernels; the original include filter selects only simple_kernel for PMC.
    COLLECTION_ARGS=(--kernel-trace --pmc SQ_WAVES --kernel-include-regex simple_kernel -f json)
    TEST_APP_ARGS=(--launch-extra-kernel 1 1)
fi
SELECTED_REGION_ARGS=(--selected-regions false --selected-regions-ref-count false)
APP_PID=""

cleanup() {
    if [ -n "${APP_PID}" ] && kill -0 "${APP_PID}" 2>/dev/null; then
        kill -2 "${APP_PID}" 2>/dev/null || true
    fi
}

trap cleanup EXIT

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

# Start the test application in the background
echo "Launching test application: ${TEST_APP}"
LD_PRELOAD="${ROCPROF_PRELOAD}" "${TEST_APP}" "${TEST_APP_ARGS[@]}" &
APP_PID=$!

# Wait for the application to be ready for attachment
wait_for_attach_ready $APP_PID

# Check if the application is still running
if ! kill -0 $APP_PID 2>/dev/null; then
    echo "Test application failed to start or exited early"
    exit 1
fi

echo "Test application started with PID: $APP_PID"

if [ ! -f "${ROCPROFV3}" ]; then
    echo "Error: rocprofv3 not found at ${ROCPROFV3}"
    kill $APP_PID 2>/dev/null
    exit 1
fi

# First attachment
echo "First attachment: Attaching profiler to PID $APP_PID for 500 milliseconds..."

# Run first rocprofv3 with --attach option.
# No -o flag: the process uses the default %hostname%/%pid% naming.
LD_PRELOAD="${ROCPROF_PRELOAD}" "${ROCPROFV3}" --attach "${APP_PID}" \
    --attach-duration-msec 500 "${COLLECTION_ARGS[@]}" \
    --attach-sync-output -d "${OUTPUT_DIR}/${OUTPUT_SUBDIR}" \
    --log-level "${LOG_LEVEL}" "${SELECTED_REGION_ARGS[@]}" &
FIRST_ROCPROF_PID=$!
ROCPROF_PID=$FIRST_ROCPROF_PID
echo "First rocprofv3 PID: $FIRST_ROCPROF_PID"

# Wait for the first attach process to complete
wait $ROCPROF_PID
ROCPROF_EXIT_CODE=$?

if [ $ROCPROF_EXIT_CODE -ne 0 ]; then
    echo "First rocprofv3_attach test failed with exit code $ROCPROF_EXIT_CODE"
    kill $APP_PID 2>/dev/null
    exit 1
fi

echo "First profiler detached successfully"

echo "Checking for generated output files..."
ls -laR ${OUTPUT_DIR}/${OUTPUT_SUBDIR}/

# Check if expected output files were created
JSON_COUNT=$(find ${OUTPUT_DIR}/${OUTPUT_SUBDIR}/ -name "*.json" | wc -l)
if [ $JSON_COUNT -eq 0 ]; then
    echo "Error: No JSON files were generated after first attachment"
    exit 1
else
    echo "Found $JSON_COUNT JSON file(s)"
fi

# Verify the process's output files exist
APP_JSON=$(find ${OUTPUT_DIR}/${OUTPUT_SUBDIR}/ -name "${APP_PID}_results.json" | head -1)
if [ -z "$APP_JSON" ]; then
    echo "Error: Could not find app (PID ${APP_PID}) JSON output after first attachment"
    exit 1
fi
echo "Found app JSON output: $APP_JSON"

# Clear output files between attachments
echo "Clearing output files before second attachment..."
rm -rf ${OUTPUT_DIR}/${OUTPUT_SUBDIR}/*

# Check if the application is still running
if ! kill -0 $APP_PID 2>/dev/null; then
    echo "Test application exited before second attachment"
    exit 1
fi

# Wait for the application to be ready for second attachment
wait_for_attach_ready $APP_PID

if [ "${FILTER_REJECTION}" = true ]; then
    expect_direct_filter_rejected kernel-include-regex "ROCPROF_KERNEL_FILTER_INCLUDE_REGEX=nonexistent_kernel"
    expect_direct_filter_rejected kernel-exclude-regex "ROCPROF_KERNEL_FILTER_EXCLUDE_REGEX=simple_kernel"
    expect_direct_filter_rejected kernel-iteration-range "ROCPROF_KERNEL_FILTER_RANGE=1"
    expect_direct_filter_rejected kernel-iteration-range "ROCPROF_KERNEL_FILTER_RANGE=[1-]" \
        malformed-kernel-iteration-range
else
    # Changing either selected-region control must be rejected before a second attachment.
    expect_reattach_config_rejected selected_regions true false
    expect_reattach_config_rejected selected_regions_ref_count false true
fi

# Second successful attachment; validation checks that the original collection still works.
echo "Second attachment: Attaching profiler to PID $APP_PID for 500 milliseconds..."

# Run second rocprofv3 with --attach option.
# No -o flag: the process uses the default %hostname%/%pid% naming.
LD_PRELOAD="${ROCPROF_PRELOAD}" "${ROCPROFV3}" --attach "${APP_PID}" \
    --attach-duration-msec 500 "${COLLECTION_ARGS[@]}" \
    --attach-sync-output -d "${OUTPUT_DIR}/${OUTPUT_SUBDIR}" \
    --log-level "${LOG_LEVEL}" "${SELECTED_REGION_ARGS[@]}" &
SECOND_ROCPROF_PID=$!
ROCPROF_PID=$SECOND_ROCPROF_PID
echo "Second rocprofv3 PID: $SECOND_ROCPROF_PID"

# Wait for the second attach process to complete
wait $ROCPROF_PID
ROCPROF_EXIT_CODE=$?

if [ $ROCPROF_EXIT_CODE -ne 0 ]; then
    echo "Second rocprofv3_attach test failed with exit code $ROCPROF_EXIT_CODE"
    kill $APP_PID 2>/dev/null
    exit 1
fi

echo "Second profiler detached successfully"

# End the running application
echo "Sending SIGINT to application..."
kill -2 $APP_PID 2>/dev/null
wait $APP_PID
APP_EXIT_CODE=$?

if [ $APP_EXIT_CODE -ne 0 ]; then
    echo "Test application failed with exit code $APP_EXIT_CODE"
    exit 1
fi

echo "Test application completed successfully"

echo "Checking for generated output files..."
ls -laR ${OUTPUT_DIR}/${OUTPUT_SUBDIR}/

# Check if expected output files were created
JSON_COUNT=$(find ${OUTPUT_DIR}/${OUTPUT_SUBDIR}/ -name "*.json" | wc -l)
if [ $JSON_COUNT -eq 0 ]; then
    echo "Error: No JSON files were generated after second attachment"
    exit 1
else
    echo "Found $JSON_COUNT JSON file(s)"
fi

# Locate the process's output files. With default naming the files are under a
# subdirectory named after the hostname. Reattach adds a session ID after the
# PID in the basename, e.g. <pid>_1_results.json
APP_JSON=$(find ${OUTPUT_DIR}/${OUTPUT_SUBDIR}/ \( -name "${APP_PID}_results.json" -o -name "${APP_PID}_*_results.json" \) | head -1)
if [ -z "$APP_JSON" ]; then
    echo "Error: Could not find app (PID ${APP_PID}) JSON output after second attachment"
    exit 1
fi
echo "Found app JSON output: $APP_JSON"

APP_OUTPUT_DIR=$(dirname "$APP_JSON")

# Rename output files to well-known names so CMakeLists.txt can reference them
# without knowing the hostname or PID at configure time.
for src in "${APP_OUTPUT_DIR}/${APP_PID}"_*.json "${APP_OUTPUT_DIR}/${APP_PID}"_*.db; do
    [ -f "$src" ] || continue
    dst_name=$(basename "$src" | sed "s/^${APP_PID}_/${OUTPUT_FILENAME}_/" |
        sed -E "s/^${OUTPUT_FILENAME}_[0-9]+_/${OUTPUT_FILENAME}_/")
    cp "$src" "${OUTPUT_DIR}/${OUTPUT_SUBDIR}/${dst_name}"
    echo "Copied $(basename $src) -> ${dst_name}"
done

# Verify the well-known files exist.
expected_files=("${OUTPUT_FILENAME}_results.json")
if [ "${FILTER_REJECTION}" != true ]; then
    expected_files+=("${OUTPUT_FILENAME}_results.db")
fi
for expected_file in "${expected_files[@]}"; do
    if [ ! -f "${OUTPUT_DIR}/${OUTPUT_SUBDIR}/${expected_file}" ]; then
        echo "Error: Expected output file ${OUTPUT_DIR}/${OUTPUT_SUBDIR}/${expected_file} not found"
        exit 1
    else
        echo "Found ${expected_file}"
    fi
done

echo "Attachment test completed successfully"
exit 0
