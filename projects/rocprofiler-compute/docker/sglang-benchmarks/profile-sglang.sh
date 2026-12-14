#!/bin/bash
# Edit these profiling options in this file. They are not command-line options.
# Empty COMPUTE_ARGS is full rocprof-compute: every metric block, multiple replay passes.
COMPUTE_ARGS=()

# rocprofv3 has no --set. Edit this array for that profiler.
# --pmc is one pass. Extra --pmc groups replay the whole application.
ROCPROFV3_ARGS=(
    --kernel-trace
    --pmc SQ_WAVES GRBM_COUNT GRBM_GUI_ACTIVE
    --output-format rocpd
    --marker-trace
)

set -euo pipefail

DEFAULT_MODE=offline
DEFAULT_PROFILER=rocprof-compute
DEFAULT_GPUS=1
DEFAULT_MULTIPROCESSING=0
DEFAULT_MODEL=Qwen/Qwen3-Coder-30B-A3B-Instruct
DEFAULT_MODEL_WEIGHTS=

MODE=$DEFAULT_MODE
PROFILER=$DEFAULT_PROFILER
GPUS=$DEFAULT_GPUS
MULTIPROCESSING=$DEFAULT_MULTIPROCESSING
MODEL=$DEFAULT_MODEL
MODEL_WEIGHTS=$DEFAULT_MODEL_WEIGHTS

usage() {
    echo "Usage: $0 [--mode offline|online] [--profiler rocprof-compute|rocprofv3] [--gpus N] [--multiprocessing 0|1] [--model HF_ID] [--model-weights PATH]" >&2
    exit 2
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --mode)
            MODE=${2:?}
            shift 2
            ;;
        --profiler)
            PROFILER=${2:?}
            shift 2
            ;;
        --gpus)
            GPUS=${2:?}
            shift 2
            ;;
        --multiprocessing)
            MULTIPROCESSING=${2:?}
            shift 2
            ;;
        --model)
            MODEL=${2:?}
            shift 2
            ;;
        --model-weights)
            MODEL_WEIGHTS=${2:?}
            shift 2
            ;;
        *)
            usage
            ;;
    esac
done

case "$MODE" in
    offline | online) ;;
    *)
        echo "mode must be offline or online" >&2
        exit 2
        ;;
esac

case "$PROFILER" in
    rocprof-compute | rocprofv3) ;;
    *)
        echo "profiler must be rocprof-compute or rocprofv3" >&2
        exit 2
        ;;
esac

if ! [[ "$GPUS" =~ ^[1-9][0-9]*$ ]]; then
    echo "gpus must be a positive integer" >&2
    exit 2
fi

case "$MULTIPROCESSING" in
    0 | 1) ;;
    *)
        echo "multiprocessing must be 0 or 1" >&2
        exit 2
        ;;
esac

if [[ "$MODE" == offline && "$MULTIPROCESSING" == 0 && "$GPUS" -ne 1 ]]; then
    echo "gpus must be 1: sglang_offline.py is profiled on one GPU" >&2
    exit 2
fi

ROOT=$(cd "$(dirname "$0")" && pwd)
if [[ "$MODE" == online ]]; then
    WORKLOAD=(python "$ROOT/sglang_online.py")
elif [[ "$MULTIPROCESSING" == 1 ]]; then
    WORKLOAD=(python "$ROOT/sglang_engine_offline.py")
else
    WORKLOAD=(python "$ROOT/sglang_offline.py")
fi
WORKLOAD+=(--model "$MODEL" --gpus "$GPUS")
if [[ -n "$MODEL_WEIGHTS" ]]; then
    WORKLOAD+=(--model-weights "$MODEL_WEIGHTS")
fi

if [[ "$PROFILER" == rocprof-compute ]]; then
    if [[ ${#COMPUTE_ARGS[@]} -eq 0 ]]; then
        PROFILING_ARGS="complete (all metric passes)"
    else
        PROFILING_ARGS="${COMPUTE_ARGS[*]}"
    fi
else
    PROFILING_ARGS="${ROCPROFV3_ARGS[*]}"
fi

RESULTS="${BENCHMARK_RESULTS:-/results}"
STAMP=$(date +%Y%m%dT%H%M%S)
OUT="${RESULTS}/sglang-${MODE}-${PROFILER}-${STAMP}"
mkdir -p "$OUT"

field() {
    local label=$1 value=$2 default=$3
    if [[ "$value" == "$default" ]]; then
        printf '%s: %s (default)\n' "$label" "$value"
    else
        printf '%s: %s\n' "$label" "$value"
    fi
}

{
    field mode "$MODE" "$DEFAULT_MODE"
    field profiler "$PROFILER" "$DEFAULT_PROFILER"
    field gpus "$GPUS" "$DEFAULT_GPUS"
    field multiprocessing "$MULTIPROCESSING" "$DEFAULT_MULTIPROCESSING"
    field model "$MODEL" "$DEFAULT_MODEL"
    field model-weights "$MODEL_WEIGHTS" "$DEFAULT_MODEL_WEIGHTS"
    printf 'profiling: %s\n' "$PROFILING_ARGS"
    printf 'workload: %s\n' "${WORKLOAD[*]}"
    printf 'tp_size: %s\n' "$GPUS"
    printf 'results: %s\n' "$OUT"
    if [[ "$GPUS" -gt 1 ]]; then
        echo "note: tp_size > 1 starts one worker per GPU; counter files are expected to be empty"
    fi
    if [[ "$MODE" == online ]]; then
        echo "note: online starts launch_server as a child; counter files are expected to be empty"
    fi
    if [[ "$MODE" == offline && "$MULTIPROCESSING" == 1 ]]; then
        echo "note: multiprocessing 1 runs sglang_engine_offline.py; counter files are expected to be empty"
    fi
} | tee "$OUT/run.log"

set -o pipefail
if [[ "$PROFILER" == rocprof-compute ]]; then
    rocprof-compute profile \
        --output-directory "$OUT/profile-output" \
        "${COMPUTE_ARGS[@]}" \
        -- "${WORKLOAD[@]}"
else
    rocprofv3 \
        -d "$OUT/profile-output" \
        "${ROCPROFV3_ARGS[@]}" \
        -- "${WORKLOAD[@]}"
fi 2>&1 | tee -a "$OUT/run.log"
