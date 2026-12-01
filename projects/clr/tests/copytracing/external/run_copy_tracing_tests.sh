#!/usr/bin/env bash
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
#
# [GPU REQUIRED] End-to-end external LTTng copy-tracing test runner.
#
# Builds copy_tracing_workloads.cpp with hipcc (or uses --bin <path>), checks GPU
# and LTTng prerequisites, and runs per-workload LTTng sessions with strict
# per-workload assertions:
#   1. no_session               - no LTTng session (verifies zero behaviour change)
#   2. disabled_control_session - LTTng session without copy events (0 copy events)
#   3. basic_async              - 4 MiB pinned H2D/D2H SDMA + 256 KiB D2D BLIT
#   4. staged                   - 48 KiB pageable H2D/D2H -> kind=1 (stage_in) & kind=2 (stage_out)
#   5. large_kernel_copy        - 16 MiB D2D -> BLIT unit (direction=3, bytes=16777216, ring_va!=0)
#   6. rect_2d                  - aligned + unaligned 2D rect -> PARTIAL flag on row fallback
#   7. batch                    - hipMemcpyBatchAsync -> multi-entry unit with SHARED on complete
#   8. cross_stream_cpu_wait    - ROC_CPU_WAIT_FOR_SIGNAL=1 (P1 external CPU wait, owner-only)
#   9. cross_stream_legacy      - ROC_CPU_WAIT_FOR_SIGNAL=1 DEBUG_CLR_DEV_SIGNALS=0 (Legacy tracker)
#  10. graph_capture_only       - stream capture without launch -> 0 copy events emitted
#  11. sdma_only_session        - only sdma_copy_* enabled -> SDMA present, 0 BLIT events
#
# Safety: NEVER rm -rf a caller-supplied --work-dir. Always creates an owned
# child directory (run-XXXXXX) inside it and cleans up only that child directory.
#
# Usage:
#   ./run_copy_tracing_tests.sh [--bin /path/to/copy_tracing_workloads]
#                               [--work-dir /path/to/parent]
#                               [--staged-bytes 49152]
#                               [--keep-traces]
#                               [--self-test-workdir]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKLOAD_SRC="${SCRIPT_DIR}/copy_tracing_workloads.cpp"
VERIFIER="${SCRIPT_DIR}/parse_and_verify_trace.py"

WORKLOAD_BIN=""
CALLER_WORK_DIR=""
STAGED_BYTES=49152
KEEP_TRACES=0
SELF_TEST_WORKDIR=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --bin) WORKLOAD_BIN="$2"; shift 2 ;;
    --work-dir) CALLER_WORK_DIR="$2"; shift 2 ;;
    --staged-bytes) STAGED_BYTES="$2"; shift 2 ;;
    --keep-traces) KEEP_TRACES=1; shift ;;
    --self-test-workdir) SELF_TEST_WORKDIR=1; shift ;;
    -h|--help)
      echo "Usage: $0 [--bin <prebuilt-workload>] [--work-dir <parent-dir>] [--staged-bytes N] [--keep-traces] [--self-test-workdir]"
      exit 0
      ;;
    *) echo "ERROR: unknown argument: $1" >&2; exit 2 ;;
  esac
done

fail() { echo "ERROR$1" >&2; exit 1; }

# Create an owned run directory. If the caller passed --work-dir, NEVER delete
# CALLER_WORK_DIR itself — only create and clean up an owned child run-XXXXXX.
RUN_DIR=""
SESSIOND_PID=""
cleanup() {
  if [[ -n "${SESSIOND_PID}" ]] && kill -0 "${SESSIOND_PID}" 2>/dev/null; then
    kill "${SESSIOND_PID}" 2>/dev/null || true
    wait "${SESSIOND_PID}" 2>/dev/null || true
  fi
  if [[ -n "${RUN_DIR}" && -d "${RUN_DIR}" ]]; then
    if [[ "${KEEP_TRACES}" -eq 0 ]]; then
      rm -rf "${RUN_DIR}"
    else
      echo "Kept traces and artifacts in: ${RUN_DIR}"
    fi
  fi
}
trap cleanup EXIT

if [[ -n "${CALLER_WORK_DIR}" ]]; then
  mkdir -p "${CALLER_WORK_DIR}"
  RUN_DIR="$(mktemp -d "${CALLER_WORK_DIR}/run-XXXXXX")"
else
  RUN_DIR="$(mktemp -d "${TMPDIR:-/tmp}/hip-copy-tracing-XXXXXX")"
fi

if [[ "${SELF_TEST_WORKDIR}" -eq 1 ]]; then
  touch "${RUN_DIR}/owned_artifact.tmp"
  echo "SELF_TEST_WORKDIR_OK run_dir=${RUN_DIR}"
  exit 0
fi

# Preflight checks: fail cleanly with actionable diagnostics if GPU or LTTng is missing.
[[ -e /dev/kfd ]] || fail " [GPU REQUIRED]: /dev/kfd not found. Run this script on an AMD GPU host (e.g., gfx1201)."
for cmd in python3 lttng lttng-sessiond; do
  command -v "${cmd}" >/dev/null 2>&1 \
    || fail ": required tool '${cmd}' not found in PATH. Install lttng-tools / python3."
done
if ! python3 -c "import bt2" >/dev/null 2>&1 \
   && ! command -v babeltrace2 >/dev/null 2>&1 \
   && ! command -v babeltrace >/dev/null 2>&1; then
  fail ": neither Python bt2 nor babeltrace2/babeltrace CLI found in PATH."
fi

# Build the HIP workload binary if not provided.
if [[ -z "${WORKLOAD_BIN}" ]]; then
  HIPCC="${HIPCC:-$(command -v hipcc || true)}"
  if [[ -z "${HIPCC}" && -x /opt/rocm/bin/hipcc ]]; then
    HIPCC="/opt/rocm/bin/hipcc"
  fi
  [[ -n "${HIPCC}" ]] || fail " [GPU REQUIRED]: hipcc not found in PATH or /opt/rocm/bin/hipcc. Pass --bin <path> or set HIPCC."
  WORKLOAD_BIN="${RUN_DIR}/copy_tracing_workloads"
  echo "[BUILD] ${HIPCC} -std=c++17 -O2 ${WORKLOAD_SRC} -o ${WORKLOAD_BIN}"
  "${HIPCC}" -std=c++17 -O2 "${WORKLOAD_SRC}" -o "${WORKLOAD_BIN}"
fi
[[ -x "${WORKLOAD_BIN}" ]] || fail ": workload binary is not executable: ${WORKLOAD_BIN}"

echo "=== [1/11] no_session [GPU REQUIRED] ==="
"${WORKLOAD_BIN}" --case all --staged-bytes "${STAGED_BYTES}"

# Start an isolated lttng-sessiond for tests 2-11
export LTTNG_HOME="${RUN_DIR}/lttng-home"
mkdir -p "${LTTNG_HOME}"
lttng-sessiond --no-kernel >/dev/null 2>&1 &
SESSIOND_PID=$!
ready=0
for _ in $(seq 1 50); do
  if lttng list >/dev/null 2>&1; then
    ready=1
    break
  fi
  sleep 0.1
done
[[ "${ready}" -eq 1 ]] || fail ": isolated lttng-sessiond failed to start under LTTNG_HOME=${LTTNG_HOME}"

ALL_COPY_EVENTS="rocm_hip:sdma_copy_submit* rocm_hip:sdma_copy_complete* rocm_hip:blit_copy_submit* rocm_hip:blit_copy_complete* rocm_hip:hipStreamSynchronize*"
SDMA_EVENTS="rocm_hip:sdma_copy_submit* rocm_hip:sdma_copy_complete*"

# run_case <n> <title> <workload case> <extra env> <events> <verifier args...>
# Records one LTTng session around the workload, then verifies the trace.
run_case() {
  local n="$1" title="$2" workload_case="$3" extra_env="$4" events="$5"
  shift 5
  local trace_out="${RUN_DIR}/trace-${n}"
  echo "=== [${n}/11] ${title} [GPU REQUIRED] ==="
  lttng create "copy_case_${n}" --output="${trace_out}" >/dev/null
  lttng add-context --userspace -t vpid -t vtid >/dev/null
  local ev evs
  read -ra evs <<< "${events}"
  for ev in "${evs[@]}"; do
    lttng enable-event --userspace "${ev}" >/dev/null
  done
  lttng start >/dev/null
  # shellcheck disable=SC2086
  env ${extra_env} "${WORKLOAD_BIN}" --case "${workload_case}" --staged-bytes "${STAGED_BYTES}"
  lttng stop >/dev/null
  lttng destroy "copy_case_${n}" >/dev/null
  python3 "${VERIFIER}" "${trace_out}" "$@"
}

COPY="--mode expect-copy --expect-sdma"
run_case 2 disabled_control_session basic_async "" "rocm_hip:__copy_tracing_disabled_probe__" \
  --mode expect-none
run_case 3 basic_async basic_async "" "${ALL_COPY_EVENTS}" ${COPY} --expect-blit \
  --expect-sdma-h2d-bytes 4194304 --expect-sdma-d2h-bytes 4194304 --expect-blit-d2d-bytes 262144
run_case 4 "staged (bytes=${STAGED_BYTES})" staged "" "${ALL_COPY_EVENTS}" ${COPY} \
  --expect-staged-kinds --expect-staged-bytes "${STAGED_BYTES}"
run_case 5 "large_kernel_copy (16 MiB D2D)" large_kernel_copy "" "${ALL_COPY_EVENTS}" ${COPY} \
  --expect-blit --expect-blit-d2d-bytes 16777216
run_case 6 rect_2d rect_2d "" "${ALL_COPY_EVENTS}" ${COPY} --expect-blit --expect-partial-rect
run_case 7 batch batch "" "${ALL_COPY_EVENTS}" ${COPY} --expect-blit --expect-multi-entry-shared
run_case 8 "cross_stream_cpu_wait (ROC_CPU_WAIT_FOR_SIGNAL=1)" cross_stream_wait \
  "ROC_CPU_WAIT_FOR_SIGNAL=1" "${ALL_COPY_EVENTS}" ${COPY} --expect-blit
run_case 9 "cross_stream_legacy (ROC_CPU_WAIT_FOR_SIGNAL=1 DEBUG_CLR_DEV_SIGNALS=0)" \
  cross_stream_wait "ROC_CPU_WAIT_FOR_SIGNAL=1 DEBUG_CLR_DEV_SIGNALS=0" "${ALL_COPY_EVENTS}" \
  ${COPY} --expect-blit
run_case 10 graph_capture_only graph_capture_only "" "${ALL_COPY_EVENTS}" --mode expect-none
run_case 11 sdma_only_session basic_async "" "${SDMA_EVENTS}" ${COPY} --expect-no-blit

echo "ALL 11 EXTERNAL COPY-TRACING TESTS PASSED"
