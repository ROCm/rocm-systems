#!/bin/bash
###############################################################################
# Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT
###############################################################################
if true || tty -s; then
  PRETTY_FAILED="\033[1;31mFAILED\033[0m"
  PRETTY_PASSED="\033[1;32mPASSED\033[0m"
else
  PRETTY_FAILED="FAILED"
  PRETTY_PASSED="PASSED"
fi

# This names/values should match the TestType enum in rocSHMEM/tests/functional_tests/tester.hpp
declare -A TEST_NUMBERS=(
  ["get"]="0"
  ["getnbi"]="1"
  ["put"]="2"
  ["putnbi"]="3"
  ["amo_fadd"]="4"
  ["amo_finc"]="5"
  ["amo_fetch"]="6"
  ["amo_fcswap"]="7"
  ["amo_add"]="8"
  ["amo_inc"]="9"
  ["amo_cswap"]="10"
  ["init"]="11"
  ["pingpong"]="12"
  ["randomaccess"]="13"
  ["barrierall"]="14"
  ["syncall"]="15"
  ["teamsync"]="16"
  ["collect"]="17"
  ["fcollect"]="18"
  ["alltoall"]="19"
  ["alltoallv"]="20"
  ["shmemptr"]="21"
  ["p"]="22"
  ["g"]="23"
  ["wgget"]="24"
  ["wggetnbi"]="25"
  ["wgput"]="26"
  ["wgputnbi"]="27"
  ["waveget"]="28"
  ["wavegetnbi"]="29"
  ["waveput"]="30"
  ["waveputnbi"]="31"
  ["teambroadcast"]="32"
  ["teamreduction"]="33"
  ["teamctxget"]="34"
  ["teamctxgetnbi"]="35"
  ["teamctxput"]="36"
  ["teamctxputnbi"]="37"
  ["teamctxinfra"]="38"
  # 39: putnbimr removed, use putnbi with -b instead
  ["amo_set"]="40"
  ["amo_swap"]="41"
  ["amo_fetchand"]="42"
  ["amo_fetchor"]="43"
  ["amo_fetchxor"]="44"
  ["amo_and"]="45"
  ["amo_or"]="46"
  ["amo_xor"]="47"
  ["pingall"]="48"
  ["putsignal"]="49"
  ["wgputsignal"]="50"
  ["waveputsignal"]="51"
  ["putsignalnbi"]="52"
  ["wgputsignalnbi"]="53"
  ["waveputsignalnbi"]="54"
  ["signalfetch"]="55"
  ["wgsignalfetch"]="56"
  ["wavesignalfetch"]="57"
  ["teamwgbarrier"]="58"
  ["defaultctxget"]="59"
  ["defaultctxgetnbi"]="60"
  ["defaultctxput"]="61"
  ["defaultctxputnbi"]="62"
  ["defaultctxp"]="63"
  ["defaultctxg"]="64"
  ["wavebarrierall"]="65"
  ["wgbarrierall"]="66"
  ["wavesyncall"]="67"
  ["wgsyncall"]="68"
  ["teambarrier"]="69"
  ["teamwavebarrier"]="70"
  ["teamwavesync"]="71"
  ["teamwgsync"]="72"
  ["teamctxsingleinfra"]="73"
  ["teamctxblockinfra"]="74"
  ["teamctxoddeveninfra"]="75"
  ["alltoallmem_on_stream"]="76"
  ["barrier_all_on_stream"]="77"
  ["broadcastmem_on_stream"]="78"
  ["getmem_on_stream"]="79"
  ["putmem_on_stream"]="80"
  ["putmem_signal_on_stream"]="81"
  ["signal_wait_until_on_stream"]="82"
  ["flood_put"]="83"
  ["flood_putnbi"]="84"
  ["flood_p"]="85"
  ["flood_get"]="86"
  ["flood_getnbi"]="87"
  ["flood_g"]="88"
  ["hipmodule_init"]="89"
  ["flood_add"]="90"
  ["flood_fadd"]="91"
  ["flood_waitadd"]="92"
  ["device_bitcode"]="93"
  ["library_info"]="94"
  ["teamctxsharedinfra"]="95"
  ["quiet_on_stream"]="96"
  ["sync_all_on_stream"]="97"
  ["teamctxsubsetparentinfra"]="98"
  ["fence_putwavesignal"]="99"
  ["fence_putlargesmall"]="100"
  ["fence_fanout"]="101"
  ["fence_putwavenbichunks"]="102"
  ["tile_put_contiguous"]="103"
  ["tile_put_rowmajor"]="104"
  ["tile_put_colmajor"]="105"
  ["tile_put_arbitrary"]="106"
  ["tile_put_wave_contiguous"]="107"
  ["tile_put_wg_contiguous"]="108"
  ["tile_get_contiguous"]="109"
  ["tile_get_wg_contiguous"]="110"
  ["tile_put_1d"]="111"
  ["tile_get_1d"]="112"
  ["tile_get_wave_contiguous"]="113"
  ["tile_get_rowmajor"]="114"
  ["tile_get_colmajor"]="115"
  ["tile_get_arbitrary"]="116"
  ["reduce_on_stream"]="117"
  ["host_ctx_create"]="118"
  ["teamsplit2d"]="119"
  ["hostteamsyncbarrier"]="120"
  ["host_putmem"]="121"
  ["host_getmem"]="122"
  ["host_amo_fadd"]="123"
  ["host_amo_fcswap"]="124"
  ["host_ctx_putmem"]="125"
  ["host_ctx_getmem"]="126"
  ["host_int_amo_fadd"]="127"
  ["host_int_amo_fcswap"]="128"
  ["host_amo_all_pes"]="129"
  ["host_amo_self"]="130"
  ["host_amo_add"]="131"
  ["tile_broadcast"]="132"
  ["tile_broadcast_wave"]="133"
  ["tile_broadcast_wg"]="134"
  ["tile_allgather"]="135"
  ["tile_allgather_wave"]="136"
  ["tile_allgather_wg"]="137"
  ["host_wait_until"]="138"
  ["host_test"]="139"
  ["host_wait_until_all"]="140"
  ["host_wait_until_any"]="141"
  ["host_wait_until_some"]="142"
  ["host_wait_until_all_vector"]="143"
  ["host_wait_until_any_vector"]="144"
  ["host_wait_until_some_vector"]="145"
  ["host_wait_until_all_status"]="146"
  ["host_wait_until_any_status"]="147"
  ["host_wait_until_some_status"]="148"
  ["teamreducescatter"]="149"
  ["broadcast_wave"]="150"
  ["alltoall_wave"]="151"
  ["fcollect_wave"]="152"
  ["reduce_wave"]="153"
  ["reducescatter_wave"]="154"
  ["tile_reduce"]="155"
  ["tile_reduce_wave"]="156"
  ["tile_reduce_wg"]="157"
  ["qp_pingpong"]="158"
  ["qp_putnbi"]="159"
  ["sdma_pingpong"]="160"
  ["sdma_putnbi"]="161"
  ["buffer_register_symmetric"]="162"
  ["tile_put_wave_rowmajor"]="163"
  ["tile_put_wave_colmajor"]="164"
  ["tile_get_wave_rowmajor"]="165"
  ["tile_get_wave_colmajor"]="166"
  ["tile_put_wg_rowmajor"]="167"
  ["tile_put_wg_colmajor"]="168"
  ["tile_get_wg_rowmajor"]="169"
  ["tile_get_wg_colmajor"]="170"
  ["signaladd"]="171"
  ["signalset"]="172"
  ["signalwaituntil"]="173"
  ["qp_putnbi_poll"]="174"
  ["sdma_putnbi_poll"]="175"
  ["signal_ops_on_stream"]="176"
  ["tile_put_rowmajor_start_coord"]="177"
  ["tile_get_rowmajor_start_coord"]="178"
  ["tile_put_wave_rowmajor_start_coord"]="179"
  ["tile_get_wave_rowmajor_start_coord"]="180"
  ["tile_put_wg_rowmajor_start_coord"]="181"
  ["tile_get_wg_rowmajor_start_coord"]="182"
  ["tile_put_3d"]="183"
  ["tile_get_3d"]="184"
  ["tile_put_wg_3d"]="185"
  ["tile_get_wg_3d"]="186"
  ["tile_put_4d"]="187"
  ["tile_get_4d"]="188"
  ["tile_put_wg_4d"]="189"
  ["tile_get_wg_4d"]="190"
  ["tile_put_wave_3d"]="191"
  ["tile_get_wave_3d"]="192"
  ["tile_put_wave_4d"]="193"
  ["tile_get_wave_4d"]="194"
  ["tile_put_3d_strided"]="195"
  ["tile_get_3d_strided"]="196"
  ["tile_put_wg_3d_strided"]="197"
  ["tile_get_wg_3d_strided"]="198"
  ["tile_put_wave_3d_strided"]="199"
  ["tile_get_wave_3d_strided"]="200"
  ["tile_put_4d_strided"]="201"
  ["tile_get_4d_strided"]="202"
  ["tile_put_wg_4d_strided"]="203"
  ["tile_get_wg_4d_strided"]="204"
  ["tile_put_wave_4d_strided"]="205"
  ["tile_get_wave_4d_strided"]="206"
  ["host_putmem_signal"]="207"
  ["host_putmem_signal_add"]="208"
  ["tile_sdma_put_2d"]="209"
  ["tile_sdma_get_2d"]="210"
  ["tile_sdma_put_wave_2d"]="211"
  ["tile_sdma_get_wave_2d"]="212"
  ["tile_sdma_put_wg_2d"]="213"
  ["tile_sdma_get_wg_2d"]="214"
  ["tile_sdma_shapes_put"]="215"
  ["tile_sdma_shapes_get"]="216"
  ["tile_sdma_shapes_put_wave"]="217"
  ["tile_sdma_shapes_get_wave"]="218"
  ["tile_sdma_shapes_put_wg"]="219"
  ["tile_sdma_shapes_get_wg"]="220"
)

# Detect which runtime to use
if [[ "${ROCSHMEM_TEST_SLR:-0}" == "1" ]]; then
  USE_SLR=1
  echo "========================================================================"
  echo "Using SLR (Simple Local Runtime) - Single-Node Mode"
  echo "========================================================================"
  echo ""
else
  USE_SLR=0
fi

# Detect wavefront size and grid-sync residency limits based on GPU architecture.
# gfx1100/gfx1201/gfx1250 have wavefront size 32, most others have 64.
# GRID_SYNC_MAX_THREADS applies only to functional tests whose kernels use the
# software grid_barrier occupancy guard. A value of 0 disables driver-side adjustment.
# It can be overridden with ROCSHMEM_TEST_GRID_SYNC_MAX_THREADS.
WAVE_SIZE=64
GPU_ARCH=""
GRID_SYNC_MAX_THREADS=0
if command -v rocminfo >/dev/null 2>&1; then
  GPU_ARCH=$(rocminfo 2>/dev/null | grep -m1 -Eo "gfx[0-9a-z]+" || true)
  if [[ "$GPU_ARCH" =~ ^(gfx1100|gfx1201|gfx1250)$ ]]; then
    WAVE_SIZE=32
  fi
  if [[ "$GPU_ARCH" =~ ^(gfx1100|gfx1201)$ ]]; then
    GRID_SYNC_MAX_THREADS=$((32 * 1024))
  fi
fi
GRID_SYNC_MAX_THREADS=${ROCSHMEM_TEST_GRID_SYNC_MAX_THREADS:-$GRID_SYNC_MAX_THREADS}

IsGridBarrierOccupancyLimitedTest() {
  case "$1" in
    get|getnbi|put|putnbi|p|g|\
    defaultctxget|defaultctxgetnbi|defaultctxput|defaultctxputnbi|defaultctxp|defaultctxg|\
    teamctxget|teamctxgetnbi|teamctxput|teamctxputnbi|\
    waveget|wavegetnbi|waveput|waveputnbi|\
    wgget|wggetnbi|wgput|wgputnbi|\
    flood_add|flood_fadd|flood_waitadd)
      return 0
      ;;
    *)
      return 1
      ;;
  esac
}

AdjustGridBarrierProblemSize() {
  local test_name=$1
  local num_wg=$2
  local num_threads=$3

  if (( GRID_SYNC_MAX_THREADS <= 0 )); then
    echo "$num_wg"
    return
  fi

  if ! IsGridBarrierOccupancyLimitedTest "$test_name"; then
    echo "$num_wg"
    return
  fi

  local requested_threads=$((num_wg * num_threads))
  if (( requested_threads <= GRID_SYNC_MAX_THREADS )); then
    echo "$num_wg"
    return
  fi

  local adjusted_wg=$((GRID_SYNC_MAX_THREADS / num_threads))
  if (( adjusted_wg < 1 )); then
    adjusted_wg=1
  fi

  echo "Adjust: $test_name workgroups $num_wg -> $adjusted_wg for ${GPU_ARCH:-unknown GPU} grid_barrier residency limit (${GRID_SYNC_MAX_THREADS} threads, -z $num_threads)" >&2
  echo "$adjusted_wg"
}

# Router function - dispatches to appropriate implementation
ExecTest() {
  if [[ "$1" == "buffer_register_symmetric" ]]; then
    local selected_backend="${ROCSHMEM_BACKEND:-${ROCSHMEM_BACKEND_TYPE:-$TEST}}"
    local heap_allocator="${ROCSHMEM_HEAP_ALLOCATOR_TYPE:-}"
    heap_allocator="${heap_allocator,,}"
    if [[ "$heap_allocator" != "vmm_posix" &&
          "$heap_allocator" != "vmm_fabric" ]]; then
      echo "Skip:   buffer_register_symmetric (set ROCSHMEM_HEAP_ALLOCATOR_TYPE=vmm_posix or vmm_fabric)"
      return
    fi
  fi

  if [ $USE_SLR -eq 1 ]; then
    ExecTest_SLR "$@"
  else
    ExecTest_MPI "$@"
  fi
}

# SLR implementation
ExecTest_SLR() {
  TEST_NAME=$1
  NUM_RANKS=$2
  NUM_WG=$3
  NUM_THREADS=$4
  MAX_MSG_SIZE=$5
  NUM_WF=${6:-0}    # Optional 6th parameter: number of wavefronts (0 = use NUM_THREADS directly)
  IS_RETRY=${7:-0}  # Optional 7th parameter to indicate if this is a retry

  if [[ "" == "$NOTIMEOUT" ]]; then
    TIMEOUT=$((5 * 60)) # Timeout in seconds
  fi
  # Use ROCSHMEM_HEAP_SIZE if already set (e.g., by heatmap tests), otherwise default to 6GB
  HEAP_SIZE=${ROCSHMEM_HEAP_SIZE:-$((6*1024*1024*1024))}

  if command -v amd-smi >/dev/null && amd-smi version 2>&1 >/dev/null
  then
    NUM_GPUS=${NUM_GPUS:-$(amd-smi list | grep GPU | wc -l)}
  elif command -v rocm-smi >/dev/null && rocm-smi --version 2>&1 >/dev/null
  then
    NUM_GPUS=${NUM_GPUS:-$(rocm-smi --showserial | grep GPU | wc -l)}
  fi
  NUM_GPUS=${NUM_GPUS:-0}
  NUM_GPUS=$(($NUM_GPUS > 0? $NUM_GPUS: 8))

  TEST_NUM=${TEST_NUMBERS[$TEST_NAME]}

  if [[ "" == "$TEST_NUM" ]]
  then
    echo "Test $TEST_NAME does not exist" >&2
    DRIVER_RETURN_STATUS=1
    return
  fi

  NUM_WG=$(AdjustGridBarrierProblemSize "$TEST_NAME" "$NUM_WG" "$NUM_THREADS")

  local max_num_contexts="${ROCSHMEM_MAX_NUM_CONTEXTS:-$NUM_WG}"

  # Build command as an array using SLR instead of MPI
  local -a cmd
  local -a env_vars

  # Build environment variable list
  env_vars=(
    "ROCSHMEM_SLR_NP=$NUM_RANKS"
    "ROCSHMEM_MAX_NUM_CONTEXTS=$max_num_contexts"
    "ROCSHMEM_HEAP_SIZE=$HEAP_SIZE"
  )

  # Add optional environment variables
  if [[ -n "${ROCSHMEM_MAX_NUM_HOST_CONTEXTS:-}" ]]; then
    env_vars+=("ROCSHMEM_MAX_NUM_HOST_CONTEXTS=$ROCSHMEM_MAX_NUM_HOST_CONTEXTS")
  fi
  if [[ -n "${ROCSHMEM_TEST_USE_DEFAULT_STREAM:-}" ]]; then
    env_vars+=("ROCSHMEM_TEST_USE_DEFAULT_STREAM=$ROCSHMEM_TEST_USE_DEFAULT_STREAM")
  fi
  if [[ -n "${ROCSHMEM_HOST_TRANSPORT:-}" ]]; then
    env_vars+=("ROCSHMEM_HOST_TRANSPORT=$ROCSHMEM_HOST_TRANSPORT")
  fi
  if [[ "$TEST_NAME" == "buffer_register_symmetric" &&
        "${selected_backend:-}" == gda* ]]; then
    env_vars+=("ROCSHMEM_DISABLE_MIXED_IPC=1")
  fi
  # QP needs GDA; SDMA needs IPC+SDMA enabled. Force rather than rely on ambient.
  if [[ "$TEST_NAME" == qp_* ]]; then
    env_vars+=("ROCSHMEM_BACKEND=gda")
  elif [[ "$TEST_NAME" == sdma_* ]]; then
    env_vars+=(
      "ROCSHMEM_BACKEND=ipc"
      "ROCSHMEM_SDMA_ENABLED=1"
      "ROCSHMEM_SDMA_THRESHOLD=0"
    )
  elif [[ "$TEST_NAME" == tile_sdma_* ]]; then
    env_vars+=(
      "ROCSHMEM_BACKEND=ipc"
      "ROCSHMEM_SDMA_ENABLED=1"
      "ROCSHMEM_SDMA_TILE_ENABLED=1"
      "ROCSHMEM_SDMA_TILE_THRESHOLD=0"
    )
  fi
  # Note: ROCSHMEM_TEST_UUID not needed - SLR always uses uniqueid approach

  # Construct Test Command
  if (( NUM_WF > 0 )); then
    TEST_LOG_NAME="$TEST_NAME"_n"$NUM_RANKS"_w"$NUM_WG"_wf"$NUM_WF"
  else
    TEST_LOG_NAME="$TEST_NAME"_n"$NUM_RANKS"_w"$NUM_WG"_z"$NUM_THREADS"
  fi

  # Build the command with timeout if specified
  if [[ -n "$TIMEOUT" ]]; then
    cmd=("timeout" "$TIMEOUT")
  else
    cmd=()
  fi

  # Add environment variables and application
  if (( NUM_WF > 0 )); then
    cmd+=("env" "${env_vars[@]}" "$APP" -a "$TEST_NUM" -w "$NUM_WG" --num-wf "$NUM_WF" ${NOVERIF:+-noverif} -localbuftype ${LOCALBUFTYPE:-heap})
  else
    cmd+=("env" "${env_vars[@]}" "$APP" -a "$TEST_NUM" -w "$NUM_WG" -z "$NUM_THREADS" ${NOVERIF:+-noverif} -localbuftype ${LOCALBUFTYPE:-heap})
  fi

  if [[ "" != "$MAX_MSG_SIZE" ]]
  then
    # Check if in volume mode
    if [[ $MAX_MSG_SIZE == v* ]]; then
      cmd+=( -v "${MAX_MSG_SIZE#v}" )
    else
      cmd+=( -s "$MAX_MSG_SIZE" )
    fi
    TEST_LOG_NAME+=_"$MAX_MSG_SIZE"B
  fi

  # Create a human-readable representation of the command for logging purposes
  CMD="${cmd[@]}"

  # Determine log file name based on whether this is a retry
  if [ $IS_RETRY -eq 1 ]; then
    LOG_FILE="$LOG_DIR/$TEST_LOG_NAME.retry.log"
    echo "Retry:  $TEST_LOG_NAME"
  else
    LOG_FILE="$LOG_DIR/$TEST_LOG_NAME.log"
    echo "Test:   $TEST_LOG_NAME"
  fi

  # Run Test
  # For SLR, we need enough GPUs for the processes
  if [ $NUM_GPUS -ge $NUM_RANKS ]; then
    echo "# $CMD >> $LOG_FILE" >"$LOG_FILE"
    "${cmd[@]}" >>"$LOG_FILE" 2>&1
  else
    echo "Skip:   $TEST_LOG_NAME (SLR requires $NUM_RANKS GPUs, only $NUM_GPUS available)"
    return
  fi

  # Validate Test
  if [ $? -ne 0 ]
  then
    echo -e "$PRETTY_FAILED: $TEST_LOG_NAME" >&2
    cat "$LOG_FILE"
    DRIVER_RETURN_STATUS=1
    if [ $IS_RETRY -eq 0 ]; then
      # Track failed tests with their parameters for potential retry
      # Capture environment/config state to ensure retry runs under same conditions
      FAILED_LIST="$FAILED_LIST $TEST_LOG_NAME"
      FAILED_TESTS+=("$TEST_NAME|$NUM_RANKS|$NUM_WG|$NUM_THREADS|$MAX_MSG_SIZE|${ROCSHMEM_TEST_USE_DEFAULT_STREAM:-}|${ROCSHMEM_MAX_NUM_CONTEXTS:-}|${NOTIMEOUT:-}|${NOVERIF:-}|$NUM_WF")
    else
      # Track tests that failed even after retry
      RETRY_FAILED_LIST="$RETRY_FAILED_LIST $TEST_LOG_NAME"
    fi
  else
    # If this was a retry and it passed, remove from failed list
    if [ $IS_RETRY -eq 1 ]; then
      echo -e "$PRETTY_PASSED: $TEST_LOG_NAME (passed on retry)"
      RETRY_PASSED_LIST="$RETRY_PASSED_LIST $TEST_LOG_NAME"
    fi
  fi

  # Do not unset ROCSHMEM_MAX_NUM_CONTEXTS here — see ExecTest_MPI comment.
}

# MPI implementation (original ExecTest)
ExecTest_MPI() {
  TEST_NAME=$1
  NUM_RANKS=$2
  NUM_WG=$3
  NUM_THREADS=$4
  MAX_MSG_SIZE=$5
  NUM_WF=${6:-0}    # Optional 6th parameter: number of wavefronts (0 = use NUM_THREADS directly)
  IS_RETRY=${7:-0}  # Optional 7th parameter to indicate if this is a retry

  if [[ "" == "$NOTIMEOUT" ]]; then
    TIMEOUT=$((5 * 60)) # Timeout in seconds
  fi
  HEAP_SIZE=$((6*1024*1024*1024))

  if command -v amd-smi >/dev/null && amd-smi version 2>&1 >/dev/null
  then
    NUM_GPUS=${NUM_GPUS:-$(amd-smi list | grep GPU | wc -l)}
  elif command -v rocm-smi >/dev/null && rocm-smi --version 2>&1 >/dev/null
  then
    NUM_GPUS=${NUM_GPUS:-$(rocm-smi --showserial | grep GPU | wc -l)}
  fi
  NUM_GPUS=${NUM_GPUS:-0}
  NUM_GPUS=$(($NUM_GPUS > 0? $NUM_GPUS: 8))

  TEST_NUM=${TEST_NUMBERS[$TEST_NAME]}

  if [[ "" == "$TEST_NUM" ]]
  then
    echo "Test $TEST_NAME does not exist" >&2
    DRIVER_RETURN_STATUS=1
    return
  fi

  NUM_WG=$(AdjustGridBarrierProblemSize "$TEST_NAME" "$NUM_WG" "$NUM_THREADS")

  local max_num_contexts="${ROCSHMEM_MAX_NUM_CONTEXTS:-$NUM_WG}"

  # MPI Parameters
  LAUNCHER=mpirun

  if [[ "" != "$ROCSHMEM_TEST_USE_DEFAULT_STREAM" ]]
  then
    OPTIONS+=" -x ROCSHMEM_TEST_USE_DEFAULT_STREAM=$ROCSHMEM_TEST_USE_DEFAULT_STREAM"
  fi

  if [[ "" != "$HOSTFILE" ]]
  then
    OPTIONS+=" --hostfile $HOSTFILE"
  fi

  # Build command as an array to avoid command injection with eval
  local -a cmd
  local -a test_env_args
  test_env_args=()
  if [[ "$TEST_NAME" == "buffer_register_symmetric" ]]; then
    test_env_args+=(
      -x "ROCSHMEM_TEST_UUID=1"
      -x "ROCSHMEM_HEAP_ALLOCATOR_TYPE=$ROCSHMEM_HEAP_ALLOCATOR_TYPE"
    )
    if [[ "${selected_backend:-}" == gda* ]]; then
      test_env_args+=(-x "ROCSHMEM_DISABLE_MIXED_IPC=1")
    fi
  fi
  # QP needs GDA; SDMA needs IPC+SDMA enabled. Force rather than rely on ambient.
  if [[ "$TEST_NAME" == qp_* ]]; then
    test_env_args+=(-x "ROCSHMEM_BACKEND=gda")
  elif [[ "$TEST_NAME" == sdma_* ]]; then
    test_env_args+=(
      -x "ROCSHMEM_BACKEND=ipc"
      -x "ROCSHMEM_SDMA_ENABLED=1"
      -x "ROCSHMEM_SDMA_THRESHOLD=0"
    )
  elif [[ "$TEST_NAME" == tile_sdma_* ]]; then
    test_env_args+=(
      -x "ROCSHMEM_BACKEND=ipc"
      -x "ROCSHMEM_SDMA_ENABLED=1"
      -x "ROCSHMEM_SDMA_TILE_ENABLED=1"
      -x "ROCSHMEM_SDMA_TILE_THRESHOLD=0"
    )
  fi

  cmd=( "$LAUNCHER"
        -n "$NUM_RANKS"
        -mca pml "${OMPI_MCA_pml:-ucx}"
        -mca osc "${OMPI_MCA_osc:-ucx}"
        -x "ROCSHMEM_MAX_NUM_CONTEXTS=$max_num_contexts"
        -x "UCX_ROCM_IPC_SIGPOOL_MAX_ELEMS=16384"
        -x "ROCSHMEM_HEAP_SIZE=${ROCSHMEM_HEAP_SIZE:-$HEAP_SIZE}"
        ${ROCSHMEM_MAX_NUM_HOST_CONTEXTS:+-x "ROCSHMEM_MAX_NUM_HOST_CONTEXTS=$ROCSHMEM_MAX_NUM_HOST_CONTEXTS"}
        ${ROCSHMEM_TEST_USE_DEFAULT_STREAM:+-x "ROCSHMEM_TEST_USE_DEFAULT_STREAM=$ROCSHMEM_TEST_USE_DEFAULT_STREAM"}
        ${ROCSHMEM_TEST_UUID:+-x "ROCSHMEM_TEST_UUID=$ROCSHMEM_TEST_UUID"}
        ${ROCSHMEM_HOST_TRANSPORT:+-x "ROCSHMEM_HOST_TRANSPORT=$ROCSHMEM_HOST_TRANSPORT"}
        "${test_env_args[@]}"
        ${TIMEOUT:+--timeout "$TIMEOUT"}
        ${HOSTFILE:+--hostfile "$HOSTFILE"}
        --map-by numa
      )
  # Construct Test Command
  if (( NUM_WF > 0 )); then
    TEST_LOG_NAME="$TEST_NAME"_n"$NUM_RANKS"_w"$NUM_WG"_wf"$NUM_WF"
    cmd+=( "$APP" -a "$TEST_NUM" -w "$NUM_WG" --num-wf "$NUM_WF" ${NOVERIF:+-noverif} -localbuftype ${LOCALBUFTYPE:-heap} ${ROCSHMEM_TEST_ARGS:-} )
  else
    TEST_LOG_NAME="$TEST_NAME"_n"$NUM_RANKS"_w"$NUM_WG"_z"$NUM_THREADS"
    cmd+=( "$APP" -a "$TEST_NUM" -w "$NUM_WG" -z "$NUM_THREADS" ${NOVERIF:+-noverif} -localbuftype ${LOCALBUFTYPE:-heap} ${ROCSHMEM_TEST_ARGS:-} )
  fi
  if [[ "" != "$MAX_MSG_SIZE" ]]
  then
    # Check if in volume mode
    if [[ $MAX_MSG_SIZE == v* ]]; then
      cmd+=( -v "${MAX_MSG_SIZE#v}" )
    else
      cmd+=( -s "$MAX_MSG_SIZE" )
    fi
    TEST_LOG_NAME+=_"$MAX_MSG_SIZE"B
  fi
  # Create a human-readable representation of the command for logging purposes
  CMD="${cmd[@]}"

  # Determine log file name based on whether this is a retry
  if [ $IS_RETRY -eq 1 ]; then
    LOG_FILE="$LOG_DIR/$TEST_LOG_NAME.retry.log"
    echo "Retry:  $TEST_LOG_NAME"
  else
    LOG_FILE="$LOG_DIR/$TEST_LOG_NAME.log"
    echo "Test:   $TEST_LOG_NAME"
  fi

  # Run Test
  if [ $NUM_GPUS -ge $NUM_RANKS ] || [[ "" != "$HOSTFILE" ]]; then
    echo "# $CMD >> $LOG_FILE" >"$LOG_FILE"
    "${cmd[@]}" >>"$LOG_FILE" 2>&1
  else
    echo "Skip:   $TEST_LOG_NAME ($NUM_RANKS greater than $NUM_GPUS)"
  fi

  # Validate Test
  if [ $? -ne 0 ]
  then
    echo -e "$PRETTY_FAILED: $TEST_LOG_NAME" >&2
    cat "$LOG_FILE"
    DRIVER_RETURN_STATUS=1
    if [ $IS_RETRY -eq 0 ]; then
      # Track failed tests with their parameters for potential retry
      # Capture environment/config state to ensure retry runs under same conditions
      FAILED_LIST="$FAILED_LIST $TEST_LOG_NAME"
      FAILED_TESTS+=("$TEST_NAME|$NUM_RANKS|$NUM_WG|$NUM_THREADS|$MAX_MSG_SIZE|${ROCSHMEM_TEST_USE_DEFAULT_STREAM:-}|${ROCSHMEM_MAX_NUM_CONTEXTS:-}|${NOTIMEOUT:-}|${NOVERIF:-}|$NUM_WF")
    else
      # Track tests that failed even after retry
      RETRY_FAILED_LIST="$RETRY_FAILED_LIST $TEST_LOG_NAME"
    fi
  else
    # If this was a retry and it passed, remove from failed list
    if [ $IS_RETRY -eq 1 ]; then
      echo -e "$PRETTY_PASSED: $TEST_LOG_NAME (passed on retry)"
      RETRY_PASSED_LIST="$RETRY_PASSED_LIST $TEST_LOG_NAME"
    fi
  fi

  # Do not unset ROCSHMEM_MAX_NUM_CONTEXTS or ROCSHMEM_MAX_NUM_HOST_CONTEXTS
  # here — the caller (TestTiles etc.) manages these with export/unset around
  # groups of tests. Unsetting inside ExecTest_MPI caused the second test in
  # a group to always fall back to NUM_WG instead of the caller's export.
}

TestRMAPut() {
  ##############################################################################
  #       | Name             | Ranks | Workgroups | Threads | Max Message Size #
  ##############################################################################
  ExecTest  "put"              2       1            1         1048576
  ExecTest  "put"              2       1            1024      512
  ExecTest  "put"              2       8            1         1048576
  ExecTest  "put"              2       16           128       8
  ExecTest  "put"              2       32           256       512
  ExecTest  "put"              2       64           1024      8

  ExecTest  "defaultctxput"    2       4            128       1024
  ExecTest  "teamctxput"       2       4            128       1024
  ExecTest  "teamctxput"       2       16           256       1024

  ExecTest  "wgput"            2       1            64        1048576
  ExecTest  "wgput"            2       2            64        1048576
  ExecTest  "wgput"            2       16           64        8

  ExecTest  "waveput"          2       1            $WAVE_SIZE          1048576
  ExecTest  "waveput"          2       2            $WAVE_SIZE          1048576
  ExecTest  "waveput"          2       2            $((WAVE_SIZE * 2))  1048576
  ExecTest  "waveput"          2       16           $((WAVE_SIZE * 2))  8

  ################################ Non-Blocking ################################
  ExecTest  "p"                2       1            1         128
  ExecTest  "p"                2       1            1024      2
  ExecTest  "p"                2       8            1         32
  ExecTest  "p"                2       16           128       4

  ExecTest  "putnbi"           2       1            1         1048576
  ExecTest  "putnbi"           2       1            1024      512
  ExecTest  "putnbi"           2       8            1         1048576
  ExecTest  "putnbi"           2       16           128       8
  ExecTest  "putnbi"           2       32           256       512
  ExecTest  "putnbi"           2       64           1024      8

  ExecTest  "defaultctxputnbi" 2       4            128       1024
  ExecTest  "teamctxputnbi"    2       4            128       1024
  ExecTest  "teamctxputnbi"    2       16           256       1024

  ExecTest  "wgputnbi"         2       1            64        1048576
  ExecTest  "wgputnbi"         2       2            64        1048576
  ExecTest  "wgputnbi"         2       16           64        8

  ExecTest  "waveputnbi"       2       1            $WAVE_SIZE          1048576
  ExecTest  "waveputnbi"       2       2            $WAVE_SIZE          1048576
  ExecTest  "waveputnbi"       2       2            $((WAVE_SIZE * 2))  1048576
  ExecTest  "waveputnbi"       2       16           $((WAVE_SIZE * 2))  8

  ################################ User Buffer Tests ################################
  export LOCALBUFTYPE=host
  ExecTest  "putnbi"           2       32           128       512
  unset LOCALBUFTYPE

  export LOCALBUFTYPE=device
  ExecTest  "putnbi"           2       32           128       512
  unset LOCALBUFTYPE

  export LOCALBUFTYPE=fine
  ExecTest  "putnbi"           2       32           128       512
  unset LOCALBUFTYPE

  export LOCALBUFTYPE=uncached
  ExecTest  "putnbi"           2       32           128       512
  unset LOCALBUFTYPE

  if [[ "$GPU_ARCH" != "gfx1100" ]]; then
    export LOCALBUFTYPE=managed
    ExecTest  "putnbi"           2       32           128       512
    unset LOCALBUFTYPE
  else
    echo "Skip:   putnbi_localbuftype=managed (gfx1100: hipMallocManaged not supported)"
  fi
}

TestRMAGet() {
  ##############################################################################
  #       | Name             | Ranks | Workgroups | Threads | Max Message Size #
  ##############################################################################
  if [[ $TEST != ro* ]]; then #AIROCSHMEM-120
  ExecTest  "get"              2       1            1         1048576
  ExecTest  "get"              2       1            1024      512
  ExecTest  "get"              2       8            1         1048576
  ExecTest  "get"              2       16           128       8
  ExecTest  "get"              2       32           256       512
  ExecTest  "get"              2       64           1024      8

  ExecTest  "defaultctxget"    2       4            128       1024
  ExecTest  "teamctxget"       2       4            128       1024
  ExecTest  "teamctxget"       2       16           256       1024

  ExecTest  "wgget"            2       1            64        1048576
  ExecTest  "wgget"            2       2            64        1048576
  ExecTest  "wgget"            2       16           64        8

  ExecTest  "waveget"          2       1            $WAVE_SIZE          1048576
  ExecTest  "waveget"          2       2            $WAVE_SIZE          1048576
  ExecTest  "waveget"          2       2            $((WAVE_SIZE * 2))  1048576
  ExecTest  "waveget"          2       16           $((WAVE_SIZE * 2))  8

  if [[ $TEST != gda* ]]; then #AIROCSHMEM-162
  ExecTest  "g"                2       1            1         128
  ExecTest  "g"                2       1            1024      1
  ExecTest  "g"                2       8            1         32
  ExecTest  "g"                2       16           128       4
  else echo "Skip:   g_* (AIROCSHMEM-162: GDA _g not implemented)"; fi

  ################################ Non-Blocking ################################
  ExecTest  "getnbi"           2       1            1         1048576
  ExecTest  "getnbi"           2       1            1024      512
  ExecTest  "getnbi"           2       8            1         1048576
  ExecTest  "getnbi"           2       16           128       8
  ExecTest  "getnbi"           2       32           256       512
  ExecTest  "getnbi"           2       64           1024      8

  ExecTest  "defaultctxgetnbi" 2       4            128       1024
  ExecTest  "teamctxgetnbi"    2       4            128       1024
  ExecTest  "teamctxgetnbi"    2       16           256       1024

  ExecTest  "wggetnbi"         2       1            64        1048576
  ExecTest  "wggetnbi"         2       2            64        1048576
  ExecTest  "wggetnbi"         2       16           64        8

  ExecTest  "wavegetnbi"       2       1            $WAVE_SIZE          1048576
  ExecTest  "wavegetnbi"       2       2            $WAVE_SIZE          1048576
  ExecTest  "wavegetnbi"       2       2            $((WAVE_SIZE * 2))  1048576
  ExecTest  "wavegetnbi"       2       16           $((WAVE_SIZE * 2))  8
  else echo "Skip:   get_* (AIROCSHMEM-120: RO get tests abort)"; fi

  ################################ User Buffer Tests ################################
  # AIROCSHMEM-120 for RO
  if [[ $TEST != ro* ]]; then
    export LOCALBUFTYPE=host
    ExecTest  "getnbi"           2       32           128       512
    unset LOCALBUFTYPE

    export LOCALBUFTYPE=device
    ExecTest  "getnbi"           2       32           128       512
    unset LOCALBUFTYPE

    export LOCALBUFTYPE=fine
    ExecTest  "getnbi"           2       32           128       512
    unset LOCALBUFTYPE

    export LOCALBUFTYPE=uncached
    ExecTest  "getnbi"           2       32           128       512
    unset LOCALBUFTYPE

    if [[ "$GPU_ARCH" != "gfx1100" ]]; then
      export LOCALBUFTYPE=managed
      ExecTest  "getnbi"           2       32           128       512
      unset LOCALBUFTYPE
    else
      echo "Skip:   getnbi_localbuftype=managed (gfx1100: hipMallocManaged not supported)"
    fi
  fi
}

TestRMA() {
  TestRMAPut
  TestRMAGet
}

TestAMO() {
  ##############################################################################
  #       | Name             | Ranks | Workgroups | Threads | Max Message Size #
  ##############################################################################
  ExecTest  "amo_add"          2       1            1
  ExecTest  "amo_add"          2       1            1024
  ExecTest  "amo_add"          2       8            1
  ExecTest  "amo_add"          2       32           128

  ExecTest  "amo_fadd"         2       1            1
  ExecTest  "amo_fadd"         2       1            1024
  ExecTest  "amo_fadd"         2       8            1
  ExecTest  "amo_fadd"         2       32           128

  ExecTest  "amo_inc"          2       1            1
  ExecTest  "amo_inc"          2       1            1024
  ExecTest  "amo_inc"          2       8            1
  ExecTest  "amo_inc"          2       32           128

  ExecTest  "amo_finc"         2       1            1
  ExecTest  "amo_finc"         2       1            1024
  ExecTest  "amo_finc"         2       8            1
  ExecTest  "amo_finc"         2       32           128

  ExecTest  "amo_set"          2       1            1
  ExecTest  "amo_set"          2       8            1
  ExecTest  "amo_set"          2       32           1

  ExecTest  "amo_fetch"        2       1            1
  ExecTest  "amo_fetch"        2       1            1024
  ExecTest  "amo_fetch"        2       8            1
  ExecTest  "amo_fetch"        2       32           128

  ExecTest  "amo_fcswap"       2       1            1
  ExecTest  "amo_fcswap"       2       32           1
  ExecTest  "amo_fcswap"       2       8            1

  ExecTest  "amo_and"          2       1            1

  ExecTest  "amo_fetchand"     2       1            1

  ExecTest  "amo_xor"          2       1            1
}

TestSigOps() {
  ##############################################################################
  #       | Name             | Ranks | Workgroups | Threads | Max Message Size #
  ##############################################################################
  ExecTest  "putsignal"        2       1            1           1048576
  ExecTest  "putsignal"        2       2            32          1048576
  ExecTest  "wgputsignal"      2       2            32          1048576
  ExecTest  "waveputsignal"    2       1            32          1048576
  ExecTest  "waveputsignal"    2       2            $WAVE_SIZE  1048576

  ExecTest  "putsignalnbi"     2       1            1           1048576
  ExecTest  "putsignalnbi"     2       2            32          1048576
  ExecTest  "wgputsignalnbi"   2       2            32          1048576
  ExecTest  "waveputsignalnbi" 2       1            32          1048576
  ExecTest  "waveputsignalnbi" 2       2            $WAVE_SIZE  1048576

  ExecTest  "signalfetch"      2       1            1
  ExecTest  "wgsignalfetch"    2       2            32
  ExecTest  "wavesignalfetch"  2       1            32
  ExecTest  "wavesignalfetch"  2       1            $WAVE_SIZE

  ExecTest  "signaladd"        2       2            32
  ExecTest  "signalset"        2       2            32
  ExecTest  "signalwaituntil"  2       1            1
}

TestColl() {
  ##############################################################################
  #       | Name             | Ranks | Workgroups | Threads | Max Message Size #
  ##############################################################################
  ExecTest  "syncall"          2       1            1
  ExecTest  "syncall"          3       1            1
  ExecTest  "syncall"          5       1            1

  ExecTest  "wavesyncall"      2       1            1

  ExecTest  "wgsyncall"        2       1            1

  ExecTest  "teamsync"         2       1            1
  ExecTest  "teamsync"         2       16           64
  ExecTest  "teamsync"         2       32           256
  ExecTest  "teamsync"         2       39           1024
  ExecTest  "teamsync"         3       16           64
  ExecTest  "teamsync"         5       16           64

  ExecTest  "teamwavesync"     2       1            1
  ExecTest  "teamwavesync"     2       16           $WAVE_SIZE
  ExecTest  "teamwavesync"     2       32           256
  ExecTest  "teamwavesync"     2       39           1024

  ExecTest  "teamwgsync"       2       1            1
  ExecTest  "teamwgsync"       2       16           64
  ExecTest  "teamwgsync"       2       32           256
  ExecTest  "teamwgsync"       2       39           1024

  ExecTest  "barrierall"       2       1            1
  ExecTest  "barrierall"       3       1            1
  ExecTest  "barrierall"       5       1            1

  ExecTest  "wavebarrierall"   2       1            1

  ExecTest  "wgbarrierall"     2       1            1

  ExecTest  "teambarrier"      2       1            1
  ExecTest  "teambarrier"      2       16           64
  ExecTest  "teambarrier"      2       32           256
  ExecTest  "teambarrier"      2       39           1024
  ExecTest  "teambarrier"      3       16           64
  ExecTest  "teambarrier"      5       16           64

  ExecTest  "teamwavebarrier"  2       1            1
  ExecTest  "teamwavebarrier"  2       16           $WAVE_SIZE
  ExecTest  "teamwavebarrier"  2       32           256
  ExecTest  "teamwavebarrier"  2       39           1024

  ExecTest  "teamwgbarrier"    2       1            1
  ExecTest  "teamwgbarrier"    2       16           64
  ExecTest  "teamwgbarrier"    2       32           256
  ExecTest  "teamwgbarrier"    2       39           1024

  ExecTest  "alltoall"         2       1            64        512
  ExecTest  "alltoall"         3       1            64        512
  ExecTest  "alltoall"         5       1            64        512

  ExecTest  "teambroadcast"    2       1            64        32768
  ExecTest  "teambroadcast"    3       1            64        32768
  ExecTest  "teambroadcast"    5       1            64        32768

  ExecTest  "fcollect"         2       1            64        32768
  ExecTest  "fcollect"         3       1            64        32768
  ExecTest  "fcollect"         5       1            64        32768

  ExecTest  "teamreduction"    2       1            64        32768
  ExecTest  "teamreduction"    3       1            64        32768
  ExecTest  "teamreduction"    4       1            64        32768
  ExecTest  "teamreduction"    8       1            64        32768

  ExecTest  "teamreducescatter" 2      1            64        32768
  ExecTest  "teamreducescatter" 4      1            64        32768
  ExecTest  "teamreducescatter" 8      1            64        32768

  if [[ $TEST != ro* ]]; then #AIROCSHMEM-409: wave tests not supported on RO
    #       | Name                | Ranks | Workgroups | Threads    | Max Message Size #
    ExecTest  "broadcast_wave"      2       1            $WAVE_SIZE   32768
    ExecTest  "alltoall_wave"       2       1            $WAVE_SIZE   512
    ExecTest  "fcollect_wave"       2       1            $WAVE_SIZE   32768
    ExecTest  "reduce_wave"         2       1            $WAVE_SIZE   32768
    ExecTest  "reduce_wave"         4       1            $WAVE_SIZE   32768
    ExecTest  "reduce_wave"         8       1            $WAVE_SIZE   32768
    ExecTest  "reducescatter_wave"  2       1            $WAVE_SIZE   32768
    ExecTest  "reducescatter_wave"  4       1            $WAVE_SIZE   32768
    ExecTest  "reducescatter_wave"  8       1            $WAVE_SIZE   32768
  else echo "Skip:   *_wave (AIROCSHMEM-409: wave tests not supported on RO)"; fi
}

TestOnStream() {
  ##############################################################################
  #       | Name             | Ranks | Workgroups | Threads | Max Message Size #
  ##############################################################################
  ExecTest  "putmem_on_stream" 2       1            1         1048576
  export ROCSHMEM_TEST_USE_DEFAULT_STREAM=1
  ExecTest  "putmem_on_stream" 2       1            1         1048576
  unset ROCSHMEM_TEST_USE_DEFAULT_STREAM

  ExecTest  "getmem_on_stream" 2       1            1         1048576

  ExecTest  "signal_wait_until_on_stream" 2  1      1
  ExecTest  "signal_ops_on_stream"   2  1           1
  ExecTest  "putmem_signal_on_stream" 2  1          1         1048576

  ExecTest  "barrier_all_on_stream"  2  1           1
  ExecTest  "quiet_on_stream"        2  1           1
  ExecTest  "sync_all_on_stream"     2  1           1
  ExecTest  "alltoallmem_on_stream"  2  1           64        1048576
  ExecTest  "broadcastmem_on_stream" 2  1           64        1048576
  export ROCSHMEM_MAX_NUM_CONTEXTS=256
  export ROCSHMEM_MAX_NUM_HOST_CONTEXTS=256
  ExecTest  "reduce_on_stream"       2  1           64        1048576
  unset ROCSHMEM_MAX_NUM_CONTEXTS
  unset ROCSHMEM_MAX_NUM_HOST_CONTEXTS
}

TestHostRma() { #AIROCSHMEM-419
  ##############################################################################
  #       | Name                    | Ranks | WGs | Threads | Max Msg Size    #
  # These tests exercise the non-MPI TcpBootstrap IPC host path.              #
  # ROCSHMEM_TEST_UUID=1 is set automatically so tests always use that path.  #
  # IPC_HOST_NPES controls the PE count for the multi-PE concurrency tests.   #
  # Default: 4. Override: IPC_HOST_NPES=8 ./driver.sh ...                     #
  ##############################################################################
  local npes=${IPC_HOST_NPES:-4}
  local saved_uuid=$ROCSHMEM_TEST_UUID
  ROCSHMEM_TEST_UUID=1

  # Default-context: rocshmem_fence / rocshmem_quiet
  ExecTest  "host_putmem"         2        1      1        65536
  ExecTest  "host_getmem"         2        1      1        65536
  # Long (64-bit) AMOs: rocshmem_long_atomic_fetch_add/cas
  ExecTest  "host_amo_fadd"       2        1      1
  ExecTest  "host_amo_fcswap"     2        1      1
  # Explicit-context: rocshmem_ctx_fence / rocshmem_ctx_quiet
  # ROCSHMEM_MAX_NUM_HOST_CONTEXTS=2: default context takes slot 0, explicit ctx needs slot 1
  ROCSHMEM_MAX_NUM_HOST_CONTEXTS=2 && ExecTest "host_ctx_putmem"  2 1 1 65536
  ROCSHMEM_MAX_NUM_HOST_CONTEXTS=2 && ExecTest "host_ctx_getmem"  2 1 1 65536
  # Int (32-bit) AMOs: rocshmem_int_atomic_fetch_add/cas (exercises 32-bit kernel path)
  ExecTest  "host_int_amo_fadd"   2        1      1
  ExecTest  "host_int_amo_fcswap" 2        1      1
  ROCSHMEM_MAX_NUM_HOST_CONTEXTS=2 ExecTest "host_amo_add" 2 1 1
  ExecTest  "host_wait_until"            2        1      1
  ExecTest  "host_test"                  2        1      1
  ExecTest  "host_wait_until_all"        2        1      1
  ExecTest  "host_wait_until_any"        2        1      1
  ExecTest  "host_wait_until_some"       2        1      1
  ExecTest  "host_wait_until_all_vector" 2        1      1
  ExecTest  "host_wait_until_any_vector" 2        1      1
  ExecTest  "host_wait_until_some_vector" 2       1      1
  ExecTest  "host_wait_until_all_status" 2        1      1
  ExecTest  "host_wait_until_any_status" 2        1      1
  ExecTest  "host_wait_until_some_status" 2       1      1
  # Concurrency tests — configurable PE count (IPC_HOST_NPES, default 4)
  ExecTest  "host_amo_all_pes"    $npes    1      1
  ExecTest  "host_amo_self"       $npes    1      1
  ROCSHMEM_TEST_UUID=$saved_uuid
}

TestHostVerbs() {
  ##############################################################################
  #       | Name                    | Ranks | WGs | Threads | Max Msg Size    #
  # Host put-with-signal over the verbs host transport. putmem_signal and      #
  # signal query are implemented only on the verbs host path, so these run     #
  # with ROCSHMEM_HOST_TRANSPORT=verbs and need a USE_HOST_VERBS build, the GDA #
  # backend, and an RDMA-capable NIC.                                          #
  ##############################################################################
  local saved_uuid=$ROCSHMEM_TEST_UUID
  local saved_transport=$ROCSHMEM_HOST_TRANSPORT
  ROCSHMEM_TEST_UUID=1
  ROCSHMEM_HOST_TRANSPORT=verbs
  ExecTest  "host_putmem_signal"       2        1      1        65536
  ExecTest  "host_putmem_signal_add"   2        1      1        65536
  ROCSHMEM_TEST_UUID=$saved_uuid
  ROCSHMEM_HOST_TRANSPORT=$saved_transport
}

TestOther() {
  ##############################################################################
  #       | Name             | Ranks | Workgroups | Threads | Max Message Size #
  ##############################################################################
  ExecTest  "init"             2       1            1
  ExecTest  "library_info"     2       1            1
  ExecTest  "buffer_register_symmetric" 2  1         1       64
  ExecTest  "buffer_register_symmetric" 2  2        64       64
  ExecTest  "buffer_register_symmetric" 4  2        64       64
  ExecTest  "hipmodule_init"   2       1            1
  ExecTest  "device_bitcode"   2       1            1
  ExecTest  "device_bitcode"   2       32           1024
  ExecTest  "device_bitcode"   4       16           256
  ExecTest  "device_bitcode"   8       16           128

  ExecTest  "pingpong"         2       1            1
  ExecTest  "pingpong"         2       8            1
  ExecTest  "pingpong"         2       32           1

  ExecTest  "pingall"          2       1            1
  ExecTest  "pingall"          2       8            1
  ExecTest  "pingall"          2       32           1

  # QP needs a gda suite + USE_GDA build; forcing gda elsewhere aborts init.
  if [[ $TEST == gda* ]] && grep -q "USE_GDA.*: ON" <<< "$ROCSHMEM_BUILD_INFO"; then
    ExecTest  "qp_pingpong"      2       1            1
    ExecTest  "qp_putnbi"        2       1            1         1048576
    ExecTest  "qp_putnbi_poll"   2       1            1         1048576
  else
    echo "Skip:   qp_* (requires a gda test suite with USE_GDA=ON)"
  fi

  # SDMA needs single-node IPC + USE_SDMA build; a hostfile may span nodes.
  if [[ $TEST != ro* && $TEST != gda* && -z "$HOSTFILE" ]] &&
     grep -q "USE_SDMA.*: ON" <<< "$ROCSHMEM_BUILD_INFO"; then
    ExecTest  "sdma_pingpong"    2       1            1
    ExecTest  "sdma_putnbi"      2       1            1         1048576
    ExecTest  "sdma_putnbi_poll" 2       1            1         1048576
  else
    echo "Skip:   sdma_* (requires an IPC suite, single-node placement, and USE_SDMA=ON)"
  fi

  ################################ Flood test ##################################
  if [[ $TEST != ro* ]]; then #AIROCSHMEM-324
  ExecTest  "flood_put"        2       64           1024
  ExecTest  "flood_put"        8       64           1024
  ExecTest  "flood_putnbi"     8       64           1024
  ExecTest  "flood_p"          8       64           1024

  ExecTest  "flood_get"        2       64           1024
  ExecTest  "flood_get"        8       64           1024
  ExecTest  "flood_getnbi"     8       64           1024
  if [[ $TEST != gda* ]]; then #AIROCSHMEM-162
  ExecTest  "flood_g"          8       64           1024
  else echo "Skip:   flood_g (AIROCSHMEM-162: GDA _g not implemented)"; fi

  ExecTest  "flood_add"        2       64           1024
  ExecTest  "flood_add"        8       64           1024
  ExecTest  "flood_fadd"       8       64           1024
  ExecTest  "flood_waitadd"    8       64           1024
  else echo "Skip:   flood_* (AIROCSHMEM-324: RO flood tests fail in UCX)"; fi

  # This test requires more contexts than workgroups
  export ROCSHMEM_MAX_NUM_CONTEXTS=256
  ExecTest  "teamctxinfra"        2       1            1
  ExecTest  "teamctxsingleinfra"  2       1            1
  ExecTest  "teamctxblockinfra"   4       1            1
  ExecTest  "teamctxblockinfra"   5       1            1
  ExecTest  "teamctxoddeveninfra" 4       1            1
  ExecTest  "teamctxoddeveninfra" 5       1            1
  ExecTest  "teamctxsharedinfra"  2       1            1
  ExecTest  "teamctxsharedinfra"  5       1            1
  ExecTest  "teamctxsubsetparentinfra" 4  1            1
  ExecTest  "teamctxsubsetparentinfra" 5  1            1
  export ROCSHMEM_MAX_NUM_HOST_CONTEXTS=256
  ExecTest  "host_ctx_create"          2       1            1
  if [[ $TEST != ro* ]]; then # host team sync/barrier hangs on RO
  ExecTest  "hostteamsyncbarrier"      2  1            1
  ExecTest  "hostteamsyncbarrier"      4  1            1
  ExecTest  "hostteamsyncbarrier"      8  1            1
  else echo "Skip:   hostteamsyncbarrier (host team sync/barrier hangs on RO)"; fi
  unset ROCSHMEM_MAX_NUM_CONTEXTS
  unset ROCSHMEM_MAX_NUM_HOST_CONTEXTS

  ExecTest  "teamsplit2d"              4  1            1

  ExecTest  "shmemptr"         2       1            1         8
  ExecTest  "shmemptr"         2       1            1024      8
  ExecTest  "shmemptr"         2       8            1         8
  ExecTest  "shmemptr"         2       16           128       8

  ########################### Fence ordering tests #############################
  ExecTest  "fence_putwavesignal"    2       1     $WAVE_SIZE 1048576
  ExecTest  "fence_putwavesignal"    2       8     256        1048576
  ExecTest  "fence_putwavesignal"    2       32    1024       65536
  ExecTest  "fence_putlargesmall"    2       1     64         4096
  ExecTest  "fence_putlargesmall"    2       8     256        65536
  ExecTest  "fence_fanout"           2       1     64         1048576
  ExecTest  "fence_fanout"           4       4     256        65536
  ExecTest  "fence_fanout"           8       8     256        65536
  ExecTest  "fence_putwavenbichunks" 2       1     $WAVE_SIZE 1048576
  ExecTest  "fence_putwavenbichunks" 2       8     256        65536
}

TestTiles() {
  ##############################################################################
  #       | Name                      | Ranks | Workgroups | Threads | Max Message Size #
  ##############################################################################

  ExecTest  "tile_put_contiguous"       2       1            1            1048576
  ExecTest  "tile_put_rowmajor"         2       1            1            1048576
  ExecTest  "tile_put_colmajor"         2       1            1            1048576
  ExecTest  "tile_put_arbitrary"        2       1            1            16384
  ExecTest  "tile_put_wave_contiguous"  2       1            $WAVE_SIZE   1048576
  ExecTest  "tile_put_wave_rowmajor"    2       1            $WAVE_SIZE   1048576
  ExecTest  "tile_put_wave_colmajor"    2       1            $WAVE_SIZE   1048576
  ExecTest  "tile_put_wg_contiguous"    2       1            1024         1048576
  ExecTest  "tile_put_wg_rowmajor"      2       1            1024         1048576
  ExecTest  "tile_put_wg_colmajor"      2       1            1024         1048576
  ExecTest  "tile_put_wg_contiguous"    2       4            1024         1048576
  ExecTest  "tile_get_contiguous"       2       1            1            1048576
  ExecTest  "tile_get_rowmajor"         2       1            1            1048576
  ExecTest  "tile_get_colmajor"         2       1            1            1048576
  ExecTest  "tile_get_arbitrary"        2       1            1            16384
  ExecTest  "tile_get_wg_contiguous"    2       1            1024         1048576
  ExecTest  "tile_get_wg_rowmajor"      2       1            1024         1048576
  ExecTest  "tile_get_wg_colmajor"      2       1            1024         1048576
  ExecTest  "tile_get_wg_contiguous"    2       4            1024         1048576
  ExecTest  "tile_put_1d"               2       1            1            1048576
  ExecTest  "tile_get_1d"               2       1            1            1048576
  ExecTest  "tile_get_wave_contiguous"  2       1            $WAVE_SIZE   1048576
  ExecTest  "tile_get_wave_rowmajor"    2       1            $WAVE_SIZE   1048576
  ExecTest  "tile_get_wave_colmajor"    2       1            $WAVE_SIZE   1048576
  ExecTest  "tile_put_rowmajor_start_coord"       2       1            1
  ExecTest  "tile_get_rowmajor_start_coord"       2       1            1
  ExecTest  "tile_put_wave_rowmajor_start_coord"  2       1            $WAVE_SIZE
  ExecTest  "tile_get_wave_rowmajor_start_coord"  2       1            $WAVE_SIZE
  ExecTest  "tile_put_wg_rowmajor_start_coord"    2       1            1024
  ExecTest  "tile_get_wg_rowmajor_start_coord"    2       1            1024
  # 3D/4D N-dimensional tile tests (thread, wave, and workgroup scopes)
  ExecTest  "tile_put_3d"                         2       1            1
  ExecTest  "tile_get_3d"                         2       1            1
  ExecTest  "tile_put_wg_3d"                      2       4            1024
  ExecTest  "tile_get_wg_3d"                      2       4            1024
  ExecTest  "tile_put_4d"                         2       1            1
  ExecTest  "tile_get_4d"                         2       1            1
  ExecTest  "tile_put_wg_4d"                      2       4            1024
  ExecTest  "tile_get_wg_4d"                      2       4            1024
  export ROCSHMEM_MAX_NUM_CONTEXTS=$((1 * 4))
  ExecTest  "tile_put_wave_3d"                    2       1            $((WAVE_SIZE * 4))
  ExecTest  "tile_get_wave_3d"                    2       1            $((WAVE_SIZE * 4))
  ExecTest  "tile_put_wave_4d"                    2       1            $((WAVE_SIZE * 4))
  ExecTest  "tile_get_wave_4d"                    2       1            $((WAVE_SIZE * 4))
  unset ROCSHMEM_MAX_NUM_CONTEXTS
  ExecTest  "tile_broadcast"            2       1            1            1048576
  ExecTest  "tile_broadcast"            4       1            1            1048576
  # tile_broadcast_wave: each wave uses its own context; set MAX_NUM_CONTEXTS = NUM_WGS * NUM_WF
  #       | Name                      | Ranks | Workgroups | Threads    | Max Msg   | NUM_WF #
  export ROCSHMEM_MAX_NUM_CONTEXTS=$((1 * 4))
  ExecTest  "tile_broadcast_wave"       2       1            $WAVE_SIZE   1048576    4
  ExecTest  "tile_broadcast_wave"       4       1            $WAVE_SIZE   1048576    4
  unset ROCSHMEM_MAX_NUM_CONTEXTS
  ExecTest  "tile_broadcast_wg"         2       4            $WAVE_SIZE   1048576
  ExecTest  "tile_broadcast_wg"         4       4            $WAVE_SIZE   1048576
  ExecTest  "tile_allgather"            2       1            1            1048576
  ExecTest  "tile_allgather"            4       1            1            1048576
  # tile_allgather_wave: each wave uses its own context; set MAX_NUM_CONTEXTS = NUM_WGS * NUM_WF
  #       | Name                      | Ranks | Workgroups | Threads    | Max Msg   | NUM_WF #
  export ROCSHMEM_MAX_NUM_CONTEXTS=$((1 * 4))
  ExecTest  "tile_allgather_wave"       2       1            $WAVE_SIZE   1048576    4
  ExecTest  "tile_allgather_wave"       4       1            $WAVE_SIZE   1048576    4
  unset ROCSHMEM_MAX_NUM_CONTEXTS
  ExecTest  "tile_allgather_wg"         2       4            $WAVE_SIZE   1048576
  ExecTest  "tile_allgather_wg"         4       4            $WAVE_SIZE   1048576
  ExecTest  "tile_reduce"               2       1            1            1048576
  ExecTest  "tile_reduce"               4       1            1            65536
  # tile_reduce_wave: each wave uses its own context; set MAX_NUM_CONTEXTS = NUM_WGS * NUM_WF
  #       | Name                      | Ranks | Workgroups | Threads    | Max Msg   | NUM_WF #
  export ROCSHMEM_MAX_NUM_CONTEXTS=$((1 * 4))
  ExecTest  "tile_reduce_wave"          2       1            $WAVE_SIZE   1048576    4
  ExecTest  "tile_reduce_wave"          4       1            $WAVE_SIZE   65536      4
  unset ROCSHMEM_MAX_NUM_CONTEXTS
  ExecTest  "tile_reduce_wg"            2       4            $WAVE_SIZE   1048576
  ExecTest  "tile_reduce_wg"            4       4            $WAVE_SIZE   65536
}

TestTilesSdma() {
  # Like sdma_*: needs single-node IPC and a USE_SDMA build.
  if [[ $TEST == ro* || $TEST == gda* || -n "$HOSTFILE" ]] ||
     ! grep -q "USE_SDMA.*: ON" <<< "$ROCSHMEM_BUILD_INFO"; then
    echo "Skip:   tile_sdma_* (requires an IPC suite, single-node placement, and USE_SDMA=ON)"
    return
  fi
  ##############################################################################
  #       | Name                        | Ranks | Workgroups | Threads    | Max Message Size #
  ##############################################################################
  ExecTest  "tile_sdma_shapes_put"        2       1            1
  ExecTest  "tile_sdma_shapes_get"        2       1            1
  ExecTest  "tile_sdma_shapes_put_wave"   2       1            $WAVE_SIZE
  ExecTest  "tile_sdma_shapes_get_wave"   2       1            $WAVE_SIZE
  ExecTest  "tile_sdma_shapes_put_wg"     2       1            256
  ExecTest  "tile_sdma_shapes_get_wg"     2       1            256
  ExecTest  "tile_sdma_put_2d"            2       1            1            1048576
  ExecTest  "tile_sdma_get_2d"            2       1            1            1048576
  ExecTest  "tile_sdma_put_wave_2d"       2       1            $WAVE_SIZE   1048576
  ExecTest  "tile_sdma_get_wave_2d"       2       1            $WAVE_SIZE   1048576
  ExecTest  "tile_sdma_put_wg_2d"         2       4            1024         1048576
  ExecTest  "tile_sdma_get_wg_2d"         2       4            1024         1048576
  # Every lane of a wavefront submitting its own tile to the same queue.
  ExecTest  "tile_sdma_put_2d"            2       2            $WAVE_SIZE   65536
  ExecTest  "tile_sdma_get_2d"            2       2            $WAVE_SIZE   65536

  # The generic tile tests again, with every tile taking the SDMA path where it can.
  local saved_log_dir=$LOG_DIR
  LOG_DIR="$LOG_DIR/tile_sdma"
  mkdir -p "$LOG_DIR"
  local -x ROCSHMEM_BACKEND=ipc
  local -x ROCSHMEM_SDMA_ENABLED=1
  local -x ROCSHMEM_SDMA_TILE_ENABLED=1
  local -x ROCSHMEM_SDMA_TILE_THRESHOLD=0
  TestTiles
  LOG_DIR=$saved_log_dir
}

TestHeatMapRMA() {
  NOTIMEOUT=1
  NOVERIF=1
  # Batch rotation allocates volume*batch*2 = 20 GiB; use 22 GiB to leave headroom
  ROCSHMEM_HEAP_SIZE=$(( ROCSHMEM_HEAP_SIZE > 22*1024*1024*1024 ? ROCSHMEM_HEAP_SIZE : 22*1024*1024*1024 ))
  ##############################################################################
  #       | Name             | Ranks | Workgroups | Threads | Max Message Size #
  ##############################################################################
  ExecTest  "get"              2       1            1          v1048576
  ExecTest  "get"              2       32           1024       v1073741824
  ExecTest  "waveget"          2       1            $WAVE_SIZE v1073741824
  ExecTest  "waveget"          2       2            $WAVE_SIZE v1073741824
  ExecTest  "waveget"          2       16           1024       v1073741824
  ExecTest  "wgget"            2       1            1024       v1073741824
  ExecTest  "wgget"            2       16           1024       v1073741824
  #ExecTest  "wgget"            2       32           1024      v1073741824

  ExecTest  "put"              2       1            1          v1048576
  ExecTest  "put"              2       32           1024       v1073741824
  ExecTest  "waveput"          2       1            $WAVE_SIZE v1073741824
  ExecTest  "waveput"          2       2            $WAVE_SIZE v1073741824
  ExecTest  "waveput"          2       16           1024       v1073741824
  ExecTest  "wgput"            2       1            1024       v1073741824
  ExecTest  "wgput"            2       16           1024       v1073741824
  #ExecTest  "wgput"            2       32           1024       v1073741824
}

TestHeatMapColl() {
  NOTIMEOUT=1
  NOVERIF=1
  ExecTest  "alltoall"         2       1            256        v1073741824
  ExecTest  "alltoall"         4       1            256        v1073741824
  ExecTest  "alltoall"         8       1            256        v1073741824
  ExecTest  "alltoall"         16      1            256        v1073741824
  ExecTest  "alltoall"         32      1            256        v1073741824
  ExecTest  "alltoall"         64      1            256        v1073741824
}


ValidateInput() {
  INPUT_COUNT=$1
  if [ $INPUT_COUNT -lt 3 ] ; then
    echo "This script must be run with at least 3 arguments."
    echo "Usage: ${0} <executable> <test_suite | test_name | test_config> <log_dir> [hostfile]"
    echo
    echo "    <executable>  : path to the tester executable"
    echo "    <test_suite>  : test suite to run, e.g. 'all', 'rma', or 'put'"
    echo "    <test_name>   : name of test to run, e.g. 'putnbi' or 'amo_fadd'"
    echo "    <test_config> : quoted test configuration to run, in the format"
    echo '                    "<test_name> <ranks> <workgroups> <threads> [max_msg_size]"'
    echo '                    e.g. "putnbi 2 8 1024 65536" or "amo_fadd 2 1 64"'
    echo "        <ranks>        : number of PEs/ranks to use for test"
    echo "        <workgroups>   : number of workgroups per PE"
    echo "        <threads>      : number of threads per workgroup"
    echo "        [max_msg_size] : maximum message size to test"
    echo "    <log_dir>     : path to output log directory"
    echo "    [hostfile]    : path to hostfile (MPI only, not supported with SLR)"
    echo
    echo "Runtime Selection:"
    echo "  - Set ROCSHMEM_TEST_SLR=1 to use SLR (Simple Local Runtime) for single-node testing"
    echo "  - Use mpirun/mpiexec for MPI (default, supports multi-node)"
    echo "  Note: ROCSHMEM_SLR_NP is set automatically by the script based on test requirements"
    exit 1
  fi
}

ValidateLogDir() {
  if [ ! -d $1 ]; then
    echo "LOG_DIR=$1 does not exist"
    mkdir -p $1
    echo "Created $1"
  fi
}

RerunFailedTests() {
  if [ ${#FAILED_TESTS[@]} -eq 0 ]; then
    return
  fi

  echo ""
  echo "========================================================================"
  echo "Rerunning ${#FAILED_TESTS[@]} failed test(s)..."
  echo "========================================================================"
  echo ""

  # Clear the driver return status for retry
  DRIVER_RETURN_STATUS=0
  RETRY_FAILED_LIST=""
  RETRY_PASSED_LIST=""

  # Rerun each failed test with the same environment/config state
  for test_params in "${FAILED_TESTS[@]}"; do
    IFS='|' read -r test_name num_ranks num_wg num_threads max_msg_size use_default_stream max_contexts notimeout noverif num_wf <<< "$test_params"

    # Restore environment state from original test run
    if [[ -n "$use_default_stream" ]]; then
      export ROCSHMEM_TEST_USE_DEFAULT_STREAM="$use_default_stream"
    fi
    if [[ -n "$max_contexts" ]]; then
      export ROCSHMEM_MAX_NUM_CONTEXTS="$max_contexts"
    fi
    if [[ -n "$notimeout" ]]; then
      NOTIMEOUT="$notimeout"
    fi
    if [[ -n "$noverif" ]]; then
      NOVERIF="$noverif"
    fi

    ExecTest "$test_name" "$num_ranks" "$num_wg" "$num_threads" "$max_msg_size" "${num_wf:-0}" 1

    # Clean up environment state after retry
    unset ROCSHMEM_TEST_USE_DEFAULT_STREAM
    unset ROCSHMEM_MAX_NUM_CONTEXTS
    unset NOTIMEOUT
    unset NOVERIF
  done

  echo ""
  echo "========================================================================"
  echo "Retry Summary"
  echo "========================================================================"

  if [[ -n "$RETRY_PASSED_LIST" ]]; then
    echo -e "$PRETTY_PASSED on retry:$RETRY_PASSED_LIST"
  fi

  if [[ -n "$RETRY_FAILED_LIST" ]]; then
    echo -e "$PRETTY_FAILED even after retry:$RETRY_FAILED_LIST"
  fi

  echo ""
}

# Parse optional flags before positional arguments
ARTIFACT_DIR=""
_POSITIONAL=()
for _arg in "$@"; do
  if [[ "$_arg" == --artifact-dir=* ]]; then
    ARTIFACT_DIR="${_arg#--artifact-dir=}"
  elif [[ "$_ARG_NEXT_IS_ARTIFACT_DIR" == "1" ]]; then
    ARTIFACT_DIR="$_arg"
    _ARG_NEXT_IS_ARTIFACT_DIR=0
  elif [[ "$_arg" == "--artifact-dir" ]]; then
    _ARG_NEXT_IS_ARTIFACT_DIR=1
  else
    _POSITIONAL+=("$_arg")
  fi
done

APP=${_POSITIONAL[0]:-}
TEST=${_POSITIONAL[1]:-}
LOG_DIR=${_POSITIONAL[2]:-}
HOSTFILE=${_POSITIONAL[3]:-}

DRIVER_RETURN_STATUS=0
FAILED_TESTS=()  # Array to store failed test parameters
RETRY_THRESHOLD=${RETRY_THRESHOLD:-5}  # Maximum number of failed tests to retry (can be overridden via env var)

ValidateInput ${#_POSITIONAL[@]}
ValidateLogDir $LOG_DIR

# Validate SLR and hostfile are not used together
if [[ $USE_SLR -eq 1 && -n "$HOSTFILE" ]]; then
  echo "ERROR: SLR (Simple Local Runtime) does not support hostfiles (single-node only)"
  echo "       Either:"
  echo "         - Unset ROCSHMEM_TEST_SLR to use MPI with hostfile"
  echo "         - Remove hostfile argument to use SLR"
  exit 1
fi

# Print build info and environment variables before running tests
ROCSHMEM_INFO="$(dirname "$APP")/rocshmem_info"
if [ ! -x "$ROCSHMEM_INFO" ]; then
  # builddir case
  ROCSHMEM_INFO="$(dirname "$APP")/../../tools/rocshmem_info"
fi
ROCSHMEM_BUILD_INFO=""
if [ -x "$ROCSHMEM_INFO" ]; then
  ROCSHMEM_BUILD_INFO="$("$ROCSHMEM_INFO")"
  echo "$ROCSHMEM_BUILD_INFO"
fi

case $TEST in
  "heatmaprma")
    TestHeatMapRMA
    ;;
  "heatmapcoll")
    TestHeatMapColl
    ;;
  "heatmap")
    TestHeatMapRMA
    TestHeatMapColl
    ;;
  "all"|"gda"|"gda-mlx5"|"gda-bnxt"|"gda-ionic"|"ro"|"all-ro")
    TEST=${TEST#all-} #convert all-ro used in CI scripts into simple ro prefix
    TestRMA
    TestAMO
    TestSigOps
    TestColl
    TestOther
    TestOnStream
    # Tile tests are only supported on IPC and GDA backend
    if [[ ! "$TEST" =~ ^(ro) ]]; then
      TestTiles
      TestTilesSdma
    fi
    # Host non-MPI IPC tests are only supported on IPC backend
    if [[ ! "$TEST" =~ ^(gda|ro) ]]; then
      TestHostRma
    fi
    ;;
  *"hostverbs")
    if grep -q "USE_HOST_VERBS.*: ON" <<< "$ROCSHMEM_BUILD_INFO"; then
      TestHostVerbs
    else
      echo "Skip: hostverbs tests require the verbs host layer (USE_HOST_VERBS=OFF in this build)"
    fi
    ;;
  *"host")
    if grep -q "USE_IPC.*: ON" <<< "$ROCSHMEM_BUILD_INFO"; then
      TestHostRma
    else
      echo "Skip: host tests require IPC backend (USE_IPC=OFF in this build)"
    fi
    ;;
  *"rma")
    TestRMA
    ;;
  *"put")
    TestRMAPut
    ;;
  *"get")
    TestRMAGet
    ;;
  *"amo")
    TestAMO
    ;;
  *"sigops")
    TestSigOps
    ;;
  *"coll")
    TestColl
    ;;
  *"stream")
    TestOnStream
    ;;
  *"other")
    TestOther
    ;;
  *"tiles_sdma")
    TestTilesSdma
    ;;
  *"tiles")
    TestTiles
    TestTilesSdma
    ;;
  *)
    #######################################################################################
    #        |   Name   |   Ranks   |   Workgroups   |   Threads   |   Max Message Size   #
    #######################################################################################
    # Allow passing in a test config as "<test_name> <ranks> <workgroups> <threads> [max_msg_size]"
    # e.g. "putnbi 2 8 1024 65536" or "amo_fadd 2 1 64"
    TEST_OPTS=($TEST)
    NAME=${TEST_OPTS[0]}
    if [ ${#TEST_OPTS[@]} -eq 4 ] || [ ${#TEST_OPTS[@]} -eq 5 ]; then
      RANKS=${TEST_OPTS[1]}
      WORKGROUPS=${TEST_OPTS[2]}
      THREADS=${TEST_OPTS[3]}
      MAX_MESSAGE_SIZE=${TEST_OPTS[4]}
    else
      RANKS=2
      WORKGROUPS=1
      THREADS=1
      MAX_MESSAGE_SIZE=8
    fi
    ExecTest  "${NAME}"  "${RANKS}"  "${WORKGROUPS}"  "${THREADS}"  "${MAX_MESSAGE_SIZE}"
    ;;
esac

EXIT_STATUS=$DRIVER_RETURN_STATUS

# If there were failures, try to rerun them once (only if below threshold)
if [ $EXIT_STATUS -ne 0 ] && [ ${#FAILED_TESTS[@]} -gt 0 ]; then
  if [ ${#FAILED_TESTS[@]} -le $RETRY_THRESHOLD ]; then
    RerunFailedTests
    EXIT_STATUS=$DRIVER_RETURN_STATUS
  else
    echo ""
    echo "========================================================================"
    echo "Too many test failures (${#FAILED_TESTS[@]} > $RETRY_THRESHOLD threshold)"
    echo "Skipping retry - this may indicate a systemic issue"
    echo "========================================================================"
    echo ""
  fi
fi

# Final summary
echo ""
echo "========================================================================"
if [ $EXIT_STATUS -eq 0 ]; then
  echo -e "TESTS PASSED"
else
  if [[ -n "$RETRY_FAILED_LIST" ]]; then
    echo -e "TESTS FAILED (even after retry): $RETRY_FAILED_LIST"
  else
    echo -e "TESTS FAILED: $FAILED_LIST"
  fi
fi
echo "========================================================================"

# Generate performance artifact if requested
# --artifact-dir works for any test suite but is most useful with heatmap suites.
# For a single build (no baseline), perf_compare.py is called via run_perf_compare.sh
# using --skip-build; the caller must supply --baseline-dir and --branch-dir via the
# PERF_BASELINE_DIR and PERF_BRANCH_DIR environment variables if a comparison is wanted.
# When only ARTIFACT_DIR is set (no PERF_BASELINE_DIR), per-test plots are still generated.
if [[ -n "$ARTIFACT_DIR" && $EXIT_STATUS -eq 0 ]]; then
  case "$TEST" in
    heatmap|heatmaprma|heatmapcoll)
      echo ""
      echo "========================================================================"
      echo "Generating performance artifact -> $ARTIFACT_DIR"
      echo "========================================================================"
      SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
      RUN_COMPARE="$SCRIPT_DIR/run_perf_compare.sh"

      mkdir -p "$ARTIFACT_DIR"

      if [[ -n "${PERF_BASELINE_DIR:-}" && -n "${PERF_BRANCH_DIR:-}" ]]; then
        # Full comparison: caller supplied pre-built baseline and branch directories
        bash "$RUN_COMPARE" \
          --skip-build \
          --suite "$TEST" \
          --iterations 1 \
          --baseline-dir "$PERF_BASELINE_DIR" \
          --branch-dir   "$PERF_BRANCH_DIR" \
          --outdir "$ARTIFACT_DIR"
        echo ""
        echo "CI ARTIFACT: $ARTIFACT_DIR/heatmap_summary.png"
        echo "CI ARTIFACT: $ARTIFACT_DIR/heatmap_summary.txt"
        echo "CI ARTIFACT: $ARTIFACT_DIR/heatmap_data.csv"
        echo "CI ARTIFACT: $ARTIFACT_DIR/per_test/"
      else
        # Single-build: generate per-test latency plots only (no baseline to compare against)
        COMPARE="$SCRIPT_DIR/perf_compare.py"
        VENV_DIR="$SCRIPT_DIR/.perf-venv"
        # Self-healing: recreate venv if dependencies are missing
        if [[ -d "$VENV_DIR" ]] && \
           ! "$VENV_DIR/bin/python3" -c "import matplotlib, numpy, pandas, seaborn" &>/dev/null; then
          rm -rf "$VENV_DIR"
        fi
        if [[ ! -d "$VENV_DIR" ]]; then
          if python3 -m ensurepip --version &>/dev/null; then
            python3 -m venv "$VENV_DIR" || { VENV_DIR=""; }
          else
            python3 -m venv --system-site-packages --without-pip "$VENV_DIR" || { VENV_DIR=""; }
          fi
          [[ -x "$VENV_DIR/bin/python3" ]] && \
            "$VENV_DIR/bin/python3" -m pip install --quiet matplotlib numpy pandas seaborn || true
        fi
        PYTHON="${VENV_DIR:+$VENV_DIR/bin/}python3"
        # Use the single run log dir as both baseline and variant so per-test plots are produced.
        # The heatmap will show 0% (identical), which is expected for a single-build run.
        "$PYTHON" "$COMPARE" \
          --baseline "$LOG_DIR" \
          --variants "current:$LOG_DIR" \
          --outdir "$ARTIFACT_DIR" || true
        echo ""
        echo "CI ARTIFACT: $ARTIFACT_DIR/per_test/"
        echo "NOTE: Set PERF_BASELINE_DIR and PERF_BRANCH_DIR for a full heatmap comparison"
      fi
      ;;
  esac
elif [[ -n "$ARTIFACT_DIR" && $EXIT_STATUS -ne 0 ]]; then
  echo ""
  echo "WARNING: Skipping artifact generation due to test failures" >&2
fi

exit $EXIT_STATUS
