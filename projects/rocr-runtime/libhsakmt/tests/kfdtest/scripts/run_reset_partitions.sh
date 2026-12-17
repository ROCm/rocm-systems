#!/bin/bash
#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All Rights Reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining a
# copy of this software and associated documentation files (the "Software"),
# to deal in the Software without restriction, including without limitation
# the rights to use, copy, modify, merge, publish, distribute, sublicense,
# and/or sell copies of the Software, and to permit persons to whom the
# Software is furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
# THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR
# OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE,
# ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR
# OTHER DEALINGS IN THE SOFTWARE.
#
#
# Reset lane (see README.txt): run the KFDResetPartitionTest full-reset tests in
# one or more compute partition modes of one GPU. Each run is a separate kfdtest
# invocation, since a kfdtest process can go through only one full reset.
#
# The script switches the compute partition mode only between runs and only
# while no KFD process exists, never writes a mode the device is already in,
# and stops at the first failure: a failed full reset can leave the device
# unusable. It restores the original mode only after a clean run. It enables
# the dynamic-debug message that names the reset method ("Getting reset handler
# for method N") for the duration of the run, and with -r mode2 it forces MODE2
# through amdgpu.reset_method; both are restored on exit.

KFD_SYSFS=/sys/class/kfd/kfd
TOPOLOGY=$KFD_SYSFS/topology/nodes
PARAMS=/sys/module/amdgpu/parameters
DYNDBG=/sys/kernel/debug/dynamic_debug/control
DYNDBG_FORMAT="Getting reset handler"
MODE_SWITCH_TIMEOUT=120

NODE_ARG=auto
MODES_ARG=current
RESET_ARG=default
EXPECT_ARG=""
TESTS_ARG=gpu_recover,hang_hws
RUNS=3
RUN_TIMEOUT=30m
DRY_RUN=""

# Restored by cleanup() on exit.
OLD_RESET_METHOD=""
DYNDBG_ENABLED=""

printUsage() {
    cat <<EOF

Usage: $(basename "$0") [options]

Runs KFDResetPartitionTest (full GPU reset across compute partitions) on one
GPU, in each requested compute partition mode, one kfdtest process per run.
Needs root and an otherwise idle GPU; read the reset lane section of README.txt
first. Put an outer timeout around it.

Options:
  -n <N|auto>              KFD node of the GPU to test (any of its partitions); the
                           tests run on its first partition node, re-resolved after
                           every mode switch. Default: auto (first GPU node)
  -m current|all|<LIST>    Compute partition modes to test: the current one, all
                           available ones (current first), or a comma-separated
                           list such as SPX,CPX. Default: current
  -r default|mode2         default: leave amdgpu.reset_method alone; mode2: set it
                           to 3 (MODE2) for the run, restored on exit. Writing the
                           parameter taints the kernel and affects every GPU
  -x mode1|mode2           Reset method the tests must see (KFDTEST_RESET_METHOD).
                           Default: mode2 with -r mode2, else from
                           amdgpu.reset_method (2/3), else mode2 if
                           amdgpu.gpu_recovery is 4 or 5, else mode2 on an APU
                           or CPU-attached GPU (node capability
                           COHERENTHOSTACCESS), else mode1. An APU running with
                           a VRAM carveout does not report that capability: pass
                           -x mode2 there
  -t <LIST>                Tests: gpu_recover, hang_hws (HWS only, skipped
                           otherwise). Default: gpu_recover,hang_hws
  -k <runs>                kfdtest runs per test per mode. Default: 3
  --run-timeout <time>     timeout(1) duration of each run. Default: 30m
  --dry-run                Print the checks and the plan; change nothing, reset
                           nothing
  -h, --help               Print this help

Exit status: 0 all runs passed, 1 a run or a mode switch failed, 2 bad usage or
a failed precondition.
EOF
}

die() {
    echo "Error: $*" >&2
    exit 2
}

# Print "<key> <value>" property @2 of topology node @1.
nodeProp() {
    awk -v k="$2" '$1 == k { print $2 }' "$TOPOLOGY/$1/properties" 2>/dev/null
}

# GPU nodes (non-zero gpu_id), ascending.
gpuNodes() {
    local d id
    for d in "$TOPOLOGY"/*; do
        id=$(cat "$d/gpu_id" 2>/dev/null)
        [ -n "$id" ] && [ "$id" != "0" ] && basename "$d"
    done | sort -n
}

# PCI address of the device of node @1, from its first partition's location_id.
nodeBdf() {
    local dom loc
    dom=$(nodeProp "$1" domain)
    loc=$(nodeProp "$1" location_id)
    [ -n "$dom" ] && [ -n "$loc" ] || return 1
    printf "%04x:%02x:%02x.%x\n" "$dom" $(((loc >> 8) & 0xff)) $(((loc >> 3) & 0x1f)) \
        $((loc & 7))
}

# Nodes of the device that node @1 belongs to (same domain, device_id and
# location_id but for the partition bits), ordered by location_id.
deviceNodes() {
    local dom dev loc n
    dom=$(nodeProp "$1" domain)
    dev=$(nodeProp "$1" device_id)
    loc=$(nodeProp "$1" location_id)
    for n in $(gpuNodes); do
        if [ "$(nodeProp "$n" domain)" == "$dom" ] &&
           [ "$(nodeProp "$n" device_id)" == "$dev" ] &&
           [ $(($(nodeProp "$n" location_id) & ~7)) -eq $((loc & ~7)) ]; then
            echo "$(nodeProp "$n" location_id) $n"
        fi
    done | sort -n | awk '{ print $2 }'
}

# First partition node of the device at PCI address @1 (empty if none), in one
# pass over the GPU nodes: candidates have no partition bits in location_id, and
# the first node of a non-partitioned device has the PCI function there instead.
firstNodeOfBdf() {
    local n dom loc best="" bestloc=-1
    for n in $(gpuNodes); do
        loc=$(nodeProp "$n" location_id)
        dom=$(nodeProp "$n" domain)
        if [ -z "$dom" ] || [ -z "$loc" ]; then continue; fi
        [ "$(printf "%04x:%02x:%02x.%x" "$dom" $(((loc >> 8) & 0xff)) $(((loc >> 3) & 0x1f)) \
            $((loc & 7)))" == "$1" ] || continue
        if [ -z "$best" ] || [ "$loc" -lt "$bestloc" ]; then
            best=$n; bestloc=$loc
        fi
    done
    echo "$best"
}

# Sum of num_xcc over the nodes given.
xccTotal() {
    local n sum=0
    for n in "$@"; do
        sum=$((sum + $(nodeProp "$n" num_xcc)))
    done
    echo "$sum"
}

kfdProcesses() {
    find "$KFD_SYSFS/proc" -mindepth 1 -maxdepth 1 -printf '%f ' 2>/dev/null
}

# KFD process teardown is asynchronous: wait up to 30 s for /proc to empty.
# Returns 0 when no KFD process is left.
waitNoKfdProcesses() {
    local i
    for ((i = 0; i < 30; i++)); do
        [ -z "$(kfdProcesses)" ] && return 0
        sleep 1
    done
    [ -z "$(kfdProcesses)" ]
}

currentMode() {
    cat "/sys/bus/pci/devices/$BDF/current_compute_partition" 2>/dev/null
}

# Node count of mode @1 on this device (CPX: one per XCC).
nodesForMode() {
    case "$1" in
        SPX) echo 1 ;;
        DPX) echo 2 ;;
        TPX) echo 3 ;;
        QPX) echo 4 ;;
        CPX) echo "$XCC_TOTAL" ;;
        *) echo 0 ;;
    esac
}

# Run by the EXIT trap.
# shellcheck disable=SC2317,SC2329
cleanup() {
    if [ -n "$OLD_RESET_METHOD" ]; then
        if echo "$OLD_RESET_METHOD" > "$PARAMS/reset_method"; then
            echo "Restored amdgpu.reset_method=$OLD_RESET_METHOD"
        else
            echo "WARNING: could not restore amdgpu.reset_method=$OLD_RESET_METHOD; do it by hand:"
            echo "  echo $OLD_RESET_METHOD | sudo tee $PARAMS/reset_method"
        fi
    fi
    if [ -n "$DYNDBG_ENABLED" ]; then
        if echo "format \"$DYNDBG_FORMAT\" -p" > "$DYNDBG"; then
            echo "Disabled the dynamic-debug message \"$DYNDBG_FORMAT ...\" again"
        else
            echo "WARNING: could not disable the dynamic-debug message \"$DYNDBG_FORMAT ...\""
        fi
    fi
}

# Switch the device to mode @1 and wait until its nodes match; sets NODE.
switchMode() {
    local mode=$1 want n nodes deadline
    want=$(nodesForMode "$mode")

    if ! waitNoKfdProcesses; then
        echo "Cannot switch to $mode: KFD processes exist ($(kfdProcesses))"
        return 1
    fi
    echo "Switching $BDF to $mode"
    if ! echo "$mode" > "/sys/bus/pci/devices/$BDF/current_compute_partition"; then
        echo "Writing $mode to current_compute_partition failed"
        return 1
    fi
    deadline=$((SECONDS + MODE_SWITCH_TIMEOUT))
    while :; do
        NODE=$(firstNodeOfBdf "$BDF")
        nodes=()
        [ -n "$NODE" ] && read -r -a nodes <<< "$(deviceNodes "$NODE" | tr '\n' ' ')"
        if [ "$(currentMode)" == "$mode" ] && [ "${#nodes[@]}" -eq "$want" ]; then
            break
        fi
        if [ $SECONDS -ge $deadline ]; then
            echo "$BDF did not reach $mode with $want node(s) within ${MODE_SWITCH_TIMEOUT}s" \
                 "(mode $(currentMode), ${#nodes[@]} node(s))"
            return 1
        fi
        sleep 1
    done
    n=$(xccTotal "${nodes[@]}")
    if [ "$n" -ne "$XCC_TOTAL" ]; then
        echo "$mode has $n XCCs in total, $XCC_TOTAL before the switch"
        return 1
    fi
    echo "$BDF is in $mode: nodes ${nodes[*]}, first partition node $NODE"
}

while [ $# -gt 0 ]; do
    case "$1" in
        -n) shift; NODE_ARG=$1 ;;
        -m) shift; MODES_ARG=$1 ;;
        -r) shift; RESET_ARG=$1 ;;
        -x) shift; EXPECT_ARG=$1 ;;
        -t) shift; TESTS_ARG=$1 ;;
        -k) shift; RUNS=$1 ;;
        --run-timeout) shift; RUN_TIMEOUT=$1 ;;
        --dry-run) DRY_RUN=1 ;;
        -h | --help) printUsage; exit 0 ;;
        *) printUsage; die "unknown option '$1'" ;;
    esac
    [ $# -gt 0 ] || die "option needs a value"
    shift
done

[[ "$RUNS" =~ ^[1-9][0-9]{0,3}$ ]] || die "-k must be a positive integer, got '$RUNS'"
case "$RESET_ARG" in default | mode2) ;; *) die "-r must be default or mode2" ;; esac
case "$EXPECT_ARG" in "" | mode1 | mode2) ;; *) die "-x must be mode1 or mode2" ;; esac
[ "$RESET_ARG" == mode2 ] && [ "$EXPECT_ARG" == mode1 ] && die "-r mode2 contradicts -x mode1"

# kfdtest: next to this script, in PATH, or in /opt/rocm/bin.
CWD=$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")
if [ -x "$CWD/kfdtest" ]; then
    KFDTEST="$CWD/kfdtest"
elif command -v kfdtest > /dev/null; then
    KFDTEST=$(command -v kfdtest)
elif [ -x /opt/rocm/bin/kfdtest ]; then
    KFDTEST=/opt/rocm/bin/kfdtest
else
    die "cannot find kfdtest next to this script, in PATH or in /opt/rocm/bin"
fi

declare -A TEST_NAME=(
    [gpu_recover]=GpuRecoverFullReset
    [hang_hws]=HangHwsFullReset_HwsOnly
)
IFS=',' read -r -a TESTS <<< "$TESTS_ARG"
for t in "${TESTS[@]}"; do
    [ -n "${TEST_NAME[$t]:-}" ] || die "unknown test '$t' (gpu_recover, hang_hws)"
done

# ---- preflight ---------------------------------------------------------------
FAILED_CHECKS=0
check() {  # check <message> <command...>: passes if the command succeeds
    local msg=$1
    shift
    if "$@"; then
        echo "  ok    $msg"
    else
        echo "  FAIL  $msg"
        FAILED_CHECKS=$((FAILED_CHECKS + 1))
    fi
}

echo "Preflight:"
if [ "$(id -u)" -ne 0 ] && [ -n "$DRY_RUN" ]; then
    echo "  note  not root (needed for a real run)"
else
    check "running as root" [ "$(id -u)" -eq 0 ]
fi

[ -d "$TOPOLOGY" ] || die "no KFD topology at $TOPOLOGY"
if [ "$NODE_ARG" == auto ]; then
    NODE_ARG=$(gpuNodes | head -1)
    [ -n "$NODE_ARG" ] || die "no GPU node in $TOPOLOGY"
fi
if ! [[ "$NODE_ARG" =~ ^[0-9]+$ ]] || [ ! -e "$TOPOLOGY/$NODE_ARG/gpu_id" ]; then
    die "-n: no KFD node '$NODE_ARG'"
fi
[ "$(cat "$TOPOLOGY/$NODE_ARG/gpu_id")" != "0" ] || die "-n: node $NODE_ARG is not a GPU"
NODE=$(deviceNodes "$NODE_ARG" | head -1)
BDF=$(nodeBdf "$NODE")
read -r -a NODES <<< "$(deviceNodes "$NODE" | tr '\n' ' ')"
XCC_TOTAL=$(xccTotal "${NODES[@]}")
PCI=/sys/bus/pci/devices/$BDF
[ -d "$PCI" ] || die "PCI device $PCI of node $NODE does not exist"
[ "$NODE" == "$NODE_ARG" ] || echo "  note  node $NODE_ARG is a partition of $BDF; using its first partition node $NODE"
echo "  info  GPU $BDF: nodes ${NODES[*]}, $XCC_TOTAL XCC(s) in total"

ORIG_MODE=$(currentMode)
if [ -z "$ORIG_MODE" ]; then
    echo "  note  $BDF has no compute partition modes; testing it as is"
    AVAILABLE=""
else
    AVAILABLE=$(tr ',' ' ' < "$PCI/available_compute_partition" 2>/dev/null)
    echo "  info  compute partition $ORIG_MODE, available: $AVAILABLE"
fi
MEM_MODE=$(cat "$PCI/current_memory_partition" 2>/dev/null)
if [ -n "$MEM_MODE" ]; then
    check "memory partition $MEM_MODE (the lane needs NPS1)" [ "$MEM_MODE" == NPS1 ]
fi

PROCS=$(kfdProcesses)
check "no KFD process${PROCS:+ (found: $PROCS)}" [ -z "$PROCS" ]

SCHED=$(cat "$PARAMS/sched_policy" 2>/dev/null)
check "amdgpu.sched_policy=${SCHED:-?} (must not be 2: no HWS cannot reset)" [ "${SCHED:-2}" != 2 ]
RECOVERY=$(cat "$PARAMS/gpu_recovery" 2>/dev/null)
check "amdgpu.gpu_recovery=${RECOVERY:-?} (must not be 0: no recovery)" [ "${RECOVERY:-0}" != 0 ]
RESET_METHOD=$(cat "$PARAMS/reset_method" 2>/dev/null)
echo "  info  amdgpu.reset_method=${RESET_METHOD:-?}"

# HWS or MES: GFX 11 and later use MES.
GFXVER=$(nodeProp "$NODE" gfx_target_version)
if [ -n "$GFXVER" ] && [ "$GFXVER" -ge 110000 ]; then
    SCHEDULER=MES
else
    SCHEDULER=HWS
fi
echo "  info  scheduler $SCHEDULER (gfx_target_version ${GFXVER:-?})"

# Expected reset method.
if [ -n "$EXPECT_ARG" ]; then
    EXPECT=$EXPECT_ARG; WHY="-x"
elif [ "$RESET_ARG" == mode2 ]; then
    EXPECT=mode2; WHY="-r mode2"
elif [ -n "$RESET_METHOD" ] && [ "$RESET_METHOD" != -1 ] && [ "$RESET_METHOD" != 2 ] &&
     [ "$RESET_METHOD" != 3 ]; then
    die "amdgpu.reset_method=$RESET_METHOD: cannot tell the reset method; use -x mode1|mode2 (or -r mode2)"
elif [ "$RESET_METHOD" == 2 ]; then
    EXPECT=mode1; WHY="amdgpu.reset_method=2"
elif [ "$RESET_METHOD" == 3 ]; then
    EXPECT=mode2; WHY="amdgpu.reset_method=3"
elif [ "$RECOVERY" == 4 ] || [ "$RECOVERY" == 5 ]; then
    EXPECT=mode2; WHY="amdgpu.gpu_recovery=$RECOVERY"
elif cap=$(nodeProp "$NODE" capability); [ -n "$cap" ] || die "cannot read capability of node $NODE"
     [ $((cap & 0x10000000)) -ne 0 ]; then
    # HSA_CAP_FLAGS_COHERENTHOSTACCESS: soc15_asic_reset_method() picks MODE2 on
    # an APU and MODE1 on a dGPU. The bit is set only for an APU in native
    # (non-carveout) mode; an APU with a VRAM carveout also uses MODE2 but does
    # not report it, so it needs -x mode2.
    EXPECT=mode2; WHY="APU or CPU-attached GPU: driver default (an APU with a VRAM carveout does not report the capability; use -x mode2)"
else
    EXPECT=mode1; WHY="dGPU driver default"
fi
echo "  info  expecting a ${EXPECT^^} reset ($WHY)"

if [ -r "$DYNDBG" ]; then
    if grep -q "$DYNDBG_FORMAT" "$DYNDBG"; then
        check "dynamic-debug message \"$DYNDBG_FORMAT ...\" exists" true
    elif [ "$EXPECT" == mode2 ]; then
        check "dynamic-debug message \"$DYNDBG_FORMAT ...\" exists (MODE2 cannot be confirmed without it)" false
    else
        echo "  note  no dynamic-debug message \"$DYNDBG_FORMAT ...\"; MODE1 is still logged"
    fi
elif [ -n "$DRY_RUN" ]; then
    echo "  note  $DYNDBG not readable (needs root and debugfs)"
else
    check "$DYNDBG readable (debugfs mounted, kernel lockdown off)" false
fi

# Modes to test.
if [ -z "$ORIG_MODE" ]; then
    [ "$MODES_ARG" == current ] || die "-m $MODES_ARG: $BDF has no compute partition modes"
    MODES=("")
elif [ "$MODES_ARG" == current ]; then
    MODES=("$ORIG_MODE")
elif [ "$MODES_ARG" == all ]; then
    MODES=("$ORIG_MODE")
    for m in $AVAILABLE; do
        [ "$m" == "$ORIG_MODE" ] || MODES+=("$m")
    done
else
    IFS=',' read -r -a MODES <<< "${MODES_ARG^^}"
    for m in "${MODES[@]}"; do
        [[ " $AVAILABLE " == *" $m "* ]] || die "-m: $m is not available on $BDF ($AVAILABLE)"
    done
fi

echo ""
echo "Plan:"
echo "  kfdtest     $KFDTEST"
echo "  GPU         $BDF, first partition node $NODE"
echo "  modes       ${MODES[*]:-(none)}"
for t in "${TESTS[@]}"; do
    if [ "$t" == hang_hws ] && [ "$SCHEDULER" != HWS ]; then
        echo "  test        $t: skipped ($SCHEDULER, hang_hws needs HWS)"
    else
        echo "  test        $t: KFDResetPartitionTest.${TEST_NAME[$t]}, $RUNS run(s) per mode"
    fi
done
if [ "$RESET_ARG" == mode2 ]; then
    echo "  reset       ${EXPECT^^} expected (KFDTEST_RESET_METHOD=$EXPECT); amdgpu.reset_method=3 for the run"
else
    echo "  reset       ${EXPECT^^} expected (KFDTEST_RESET_METHOD=$EXPECT)"
fi
echo "  per run     timeout $RUN_TIMEOUT"
for m in "${MODES[@]}"; do
    if [ -n "$m" ] && [ "$m" == "$ORIG_MODE" ]; then
        echo "  $m: already in $m, not writing"
    elif [ -n "$m" ]; then
        echo "  $m: switch to $m (no KFD process may exist), wait up to ${MODE_SWITCH_TIMEOUT}s"
    fi
done

if [ "$FAILED_CHECKS" -ne 0 ]; then
    echo ""
    die "$FAILED_CHECKS precondition(s) failed"
fi
if [ -n "$DRY_RUN" ]; then
    echo ""
    echo "Dry run: nothing changed"
    exit 0
fi

# ---- run ---------------------------------------------------------------------
trap cleanup EXIT
trap 'exit 130' INT TERM

if [ -r "$DYNDBG" ] && grep -q "$DYNDBG_FORMAT" "$DYNDBG"; then
    if grep "$DYNDBG_FORMAT" "$DYNDBG" | grep -q " =[a-z]*p"; then
        echo "Dynamic-debug message \"$DYNDBG_FORMAT ...\" already enabled"
    elif echo "format \"$DYNDBG_FORMAT\" +p" > "$DYNDBG"; then
        DYNDBG_ENABLED=1
        echo "Enabled the dynamic-debug message \"$DYNDBG_FORMAT ...\""
    else
        die "cannot enable the dynamic-debug message \"$DYNDBG_FORMAT ...\""
    fi
fi

if [ "$RESET_ARG" == mode2 ] && [ "$RESET_METHOD" != 3 ]; then
    waitNoKfdProcesses || die "cannot set amdgpu.reset_method: KFD processes exist"
    echo "Setting amdgpu.reset_method=3 (MODE2) for the run; this taints the kernel"
    echo 3 > "$PARAMS/reset_method" || die "cannot write $PARAMS/reset_method"
    OLD_RESET_METHOD=$RESET_METHOD
fi

FAILED=""
for mode in "${MODES[@]}"; do
    if [ -n "$mode" ] && [ "$mode" != "$(currentMode)" ]; then
        if ! switchMode "$mode"; then
            FAILED="switching to $mode"
            break
        fi
    elif [ -n "$mode" ]; then
        NODE=$(firstNodeOfBdf "$BDF")
        echo "Already in $mode, not writing"
    fi
    for t in "${TESTS[@]}"; do
        if [ "$t" == hang_hws ] && [ "$SCHEDULER" != HWS ]; then
            continue
        fi
        for ((run = 1; run <= RUNS; run++)); do
            echo ""
            echo "++++ ${mode:-no partitions} $t: run $run/$RUNS on node $NODE ++++"
            timeout "$RUN_TIMEOUT" env KFDTEST_RESET_LANE=1 KFDTEST_RESET_METHOD="$EXPECT" \
                "$KFDTEST" "--node=$NODE" \
                "--gtest_filter=KFDResetPartitionTest.${TEST_NAME[$t]}"
            rc=$?
            if [ "$rc" -ne 0 ]; then
                FAILED="${mode:-no partitions} $t run $run/$RUNS (exit $rc)"
                break 3
            fi
        done
    done
done

echo ""
if [ -n "$FAILED" ]; then
    echo "FAILED: $FAILED; stopping. The device may be unusable."
    if [ -n "$ORIG_MODE" ] && [ "$(currentMode)" != "$ORIG_MODE" ]; then
        echo "The compute partition mode was not restored. Once the device works and no KFD"
        echo "process exists, restore it with:"
        echo "  echo $ORIG_MODE | sudo tee $PCI/current_compute_partition"
    fi
    exit 1
fi

if [ -n "$ORIG_MODE" ] && [ "$(currentMode)" != "$ORIG_MODE" ]; then
    if waitNoKfdProcesses; then
        if ! switchMode "$ORIG_MODE"; then
            echo "Could not restore $ORIG_MODE; restore it with:"
            echo "  echo $ORIG_MODE | sudo tee $PCI/current_compute_partition"
            exit 1
        fi
    else
        echo "KFD processes exist ($(kfdProcesses)); not restoring $ORIG_MODE. Restore it with:"
        echo "  echo $ORIG_MODE | sudo tee $PCI/current_compute_partition"
    fi
fi
echo "All runs passed"
exit 0
