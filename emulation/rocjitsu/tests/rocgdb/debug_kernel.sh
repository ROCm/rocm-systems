#!/usr/bin/env bash

# Copyright (c) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
#
# rocgdb wave-debugging demo + CI harness for the rocjitsu emulator.
#
# Compiles HIP workloads with device debug info, then drives real ROCgdb
# through the rocjitsu CLI (`rocjitsu --gdb-ex ...`) to exercise breakpoints,
# stepping, watchpoints, device faults, scratch reads, multi-wave inspection,
# and fatal abort forwarding. Checks wave state at debugger stops and host
# results after continuation. Expected output markers make this a CI smoke test
# for the full rocjitsu + rocm-dbgapi + ROCgdb stack.
#
# Exit codes:
#   0   success (all debug markers observed) OR a required tool is missing and
#       $ROCGDB_DEMO_REQUIRE is not set (skipped)
#   1   failure (a marker was missing or the run errored), or a required tool
#       is missing and $ROCGDB_DEMO_REQUIRE is set
#
# Environment:
#   ROCJITSU_BIN         rocjitsu CLI to run: an executable file or a command
#                        name on PATH (default: search PATH and the in-tree build)
#   HIPCC_BIN            hipcc to build the workloads with, same forms (default:
#                        hipcc on PATH)
#   ROCJITSU_PROFILE     rocjitsu profile / GPU target (default: mi350x = gfx950)
#   OFFLOAD_ARCH         hipcc --offload-arch (default: gfx950, must match profile)
#   ROCGDB_DEMO_REQUIRE  if set, missing tools fail (exit 1) instead of skipping
set -uo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
profile="${ROCJITSU_PROFILE:-mi350x}"
arch="${OFFLOAD_ARCH:-gfx950}"
if [[ "$arch" == gfx1250 ]]; then
  exec_regex='^exec +0x(00000000)?ffffffff'
  expected_wave_positions=(0 1 2 3)
  expected_wave_locals=(3 227 451 675)
else
  exec_regex='^exec +0xffffffffffffffff'
  expected_wave_positions=(0 1)
  expected_wave_locals=(3 451)
fi

# A test-wide missing prerequisite stops the run here: as a failure when
# ROCGDB_DEMO_REQUIRE is set (as the CTest registrations do), otherwise as a
# skip. A mid-run scenario that cannot proceed sets fail=1 instead, so "SKIP:"
# always means nothing ran.
skip() {
  if [[ -n "${ROCGDB_DEMO_REQUIRE:-}" ]]; then
    echo "FAIL: $1" >&2
    exit 1
  fi
  echo "SKIP: $1"
  exit 0
}

# --- Locate tools -----------------------------------------------------------
# Prints the absolute path of the executable file a command name or path refers
# to, so the file that is checked is the file that gets run.
resolve_executable() { # <command name or path>
  local path="$1"
  if [[ "$path" != */* ]]; then path="$(type -P -- "$path")" || return 1; fi
  [[ -f "$path" && -x "$path" ]] || return 1
  [[ "$path" == /* ]] || path="$PWD/$path"
  echo "$path"
}

# ROCJITSU_BIN and HIPCC_BIN are authoritative when set, never advisory. ctest
# points them at this build's CLI and the configured hipcc; falling through to
# PATH when one is missing or not executable would debug some other build and
# report the result as this one's. An invalid override is checked here rather
# than inside a command substitution, where `exit` would leave only the subshell
# and the empty result would be reported as a skip.
if [[ -n "${ROCJITSU_BIN:-}" ]]; then
  rocjitsu_bin="$(resolve_executable "$ROCJITSU_BIN")" || {
    echo "FAIL: ROCJITSU_BIN=${ROCJITSU_BIN} is not an executable file" >&2
    exit 1
  }
else
  rocjitsu_bin="$(resolve_executable rocjitsu ||
    resolve_executable "$here/../../build/tools/rocjitsu/rocjitsu")"
  [[ -z "$rocjitsu_bin" ]] && skip "rocjitsu binary not found (set ROCJITSU_BIN)"
fi
if [[ -n "${HIPCC_BIN:-}" ]]; then
  hipcc_bin="$(resolve_executable "$HIPCC_BIN")" || {
    echo "FAIL: HIPCC_BIN=${HIPCC_BIN} is not an executable file" >&2
    exit 1
  }
else
  hipcc_bin="$(resolve_executable hipcc)" || skip "hipcc not found"
fi
command -v rocgdb >/dev/null 2>&1 || skip "rocgdb not found"

# Python ROCm SDK environments keep runtime and development libraries in
# sibling wheel directories rather than a conventional ROCM_HOME/lib. Pass
# those directories through rocjitsu so the HIP workload can resolve
# libamdhip64 and the HSA runtime without relying on the caller's environment.
runtime_library_path="${LD_LIBRARY_PATH:-}"
venv_prefix="$(cd "$(dirname "$(command -v rocgdb)")/.." 2>/dev/null && pwd || true)"
for sdk_lib in \
  "$venv_prefix/lib/python"*/site-packages/_rocm_sdk_core/lib \
  "$venv_prefix/lib/python"*/site-packages/_rocm_sdk_devel/lib; do
  [[ -d "$sdk_lib" ]] || continue
  runtime_library_path="${runtime_library_path:+$runtime_library_path:}$sdk_lib"
done
rj_env=()
if [[ -n "$runtime_library_path" ]]; then
  rj_env+=(--env "LD_LIBRARY_PATH=$runtime_library_path")
fi
# A debugger qualification must observe the code object that hipcc emitted, not
# a replacement held in anonymous memory, so explicitly leave ROCr's hotswap
# path disabled for every scenario below. The first ROCgdb run also prints the
# inherited value and loaded libraries; the assertions below make this fail
# closed if the variable is changed or the rewrite library is loaded anyway.
rj_env+=(--env "HSA_HOTSWAP_ENABLE=0")

# --- Build the demo kernel --------------------------------------------------
workdir="$(mktemp -d)" || {
  echo "FAIL: could not create a temporary directory" >&2
  exit 1
}

# Every rocgdb run and hipcc build gets a deadline, plus a grace period before
# SIGKILL because a wedged debugger can ignore SIGTERM. Worst case all eight
# scenarios and four builds each use their whole budget: 12 * (120 + 10) =
# 1560 s, under the 1800 s CTest TIMEOUT.
run_timeout=120
build_timeout=120
kill_grace=10

# The command runs in the background so a signal sent to this script interrupts
# `wait` and reaches the trap below; bash would otherwise defer the trap until
# a hung child exited.
child=
cleanup() {
  if [[ -n "$child" ]]; then
    kill "$child" 2>/dev/null
    wait "$child" 2>/dev/null
  fi
  rm -rf "$workdir"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

# Runs <command> under `timeout`, capturing stdout and stderr in <output file>
# with stdin from /dev/null. Core dumps are disabled when $no_core is set.
run_bounded() { # <seconds> <output file> <command...>
  (
    [[ -n "${no_core:-}" ]] && ulimit -c 0
    exec timeout -k "$kill_grace" "$1" "${@:3}"
  ) </dev/null >"$2" 2>&1 &
  child=$!
  wait "$child"
  local status=$?
  child=
  return "$status"
}

app="$workdir/add_one"
echo "building $here/add_one.hip (--offload-arch=$arch -g -O0)"
run_bounded "$build_timeout" "$workdir/build.log" \
  "$hipcc_bin" --offload-arch="$arch" -g -O0 -o "$app" "$here/add_one.hip"
build_status=$?
if [[ $build_status -ne 0 ]]; then
  cat "$workdir/build.log" >&2
  # A deadline or a supervisor failure (see check_not_killed) says nothing about
  # whether the architecture is supported, so it is never a skip.
  if [[ $build_status -ge 124 ]]; then
    echo "FAIL: hipcc did not complete (status $build_status)" >&2
    exit 1
  fi
  skip "hipcc could not build for $arch"
fi

# --- Drive ROCgdb through the rocjitsu CLI ----------------------------------
echo "running rocgdb under: $rocjitsu_bin --profile $profile"
# The gating flow exercises the full core: stop at the kernel, inspect wave
# state, single-step three instructions (asserting the PC changes on each stepi),
# and continue to a correct result. Single-stepping is also covered
# deterministically by the engine unit test
# WaveDebugTest.SingleStepExecutesOneInstructionThenReports.
#
# The `print/x $pc` before and after each stepi lets the assertions below verify
# that the PC changed on every step.
#
# Output is captured to a file rather than $(...) command substitution: the
# launcher's daemon outlives the debugger and inherits its stdout, which would
# keep a bash command substitution blocked waiting for EOF. stdin is taken from
# /dev/null so a non-interactive run (e.g. under CI) never waits on input;
# rocgdb --batch needs no input. `--gdb-ex` makes the CLI exec `rocgdb --batch`
# with "set breakpoint pending on" ahead of the commands below.
outfile="$workdir/rocgdb.out"
run_bounded "$run_timeout" "$outfile" "$rocjitsu_bin" --profile "$profile" "${rj_env[@]}" \
  --gdb-ex 'show environment HSA_HOTSWAP_ENABLE' \
  --gdb-ex 'break add_one' \
  --gdb-ex 'run' \
  --gdb-ex 'disable 1' \
  --gdb-ex 'info sharedlibrary' \
  --gdb-ex 'info registers pc exec' \
  --gdb-ex 'x/i $pc' \
  --gdb-ex 'print/x $pc' \
  --gdb-ex 'stepi' \
  --gdb-ex 'print/x $pc' \
  --gdb-ex 'stepi' \
  --gdb-ex 'print/x $pc' \
  --gdb-ex 'stepi' \
  --gdb-ex 'print/x $pc' \
  --gdb-ex 'continue' \
  -- "$app"
status=$?
out="$(cat "$outfile")"
echo "--------------------------------------------------------------------"
echo "$out"
echo "--------------------------------------------------------------------"

if [[ $status -ne 0 ]]; then
  echo "FAIL: rocgdb run exited with status $status" >&2
  exit 1
fi

# --- Assert the debug markers ----------------------------------------------
fail=0

# The two scenarios whose inferior faults on purpose (SIGILL, SIGSEGV) are not
# held to `exit 0` the way the clean scenarios are -- rocgdb's batch status for a
# run that ends on a fatal GPU signal is not something this harness pins down,
# and guessing it would make the test fail on a healthy stack. What must never
# pass silently is the run never producing a whole log, so reject everything from
# 124 up.
#
# The status is rocgdb's own: every scenario runs `timeout N rocjitsu --gdb-ex
# ... -- app`, and the CLI execs rocgdb, so a launcher failure before the exec
# reports 1. Beyond that `timeout` uses 124 for a kill and 125 for its own
# failure, 128+signo is a signalled rocgdb, and the shell uses 126/127 for a
# command it could not execute. rocgdb itself only ever exits 0 or 1, so
# nothing legitimate reaches 124 and everything at or above it means the markers
# below would be matched against a truncated log.
check_not_killed() { # <status> <scenario description>
  if [[ $1 -ge 124 ]]; then
    echo "FAIL: $2 rocgdb run did not complete (status $1)" >&2
    fail=1
  fi
}

check() { # <regex> <description>
  if grep -qaE "$1" <<<"$out"; then
    echo "  ok: $2"
  else
    echo "  MISSING: $2 (/$1/)" >&2
    fail=1
  fi
}

check 'hit Breakpoint 1, .*add_one .*at .*:[0-9]+' 'stopped at the GPU kernel breakpoint'
check '^HSA_HOTSWAP_ENABLE = 0' 'disabled the gfx1250 code-object rewrite path'
if grep -qaE 'libhsa_hotswap_rocjitsu|HotSwap: forwarding' <<<"$out"; then
  echo "  FAIL: a HotSwap implementation was active during ROCgdb qualification" >&2
  fail=1
else
  echo "  ok: no HotSwap implementation was loaded"
fi
check '^pc +0x[0-9a-f]+' 'read the wave PC register'
check "$exec_regex" "read the wave EXEC mask (all lanes for $arch)"
check '=> 0x[0-9a-f]+ <.*add_one.*>:' 'disassembled the instruction at PC'
check 'add_one done: host\[0\]=1 host\[63\]=1' 'kernel produced the correct result after continue'
check 'Inferior 1 .*exited normally' 'inferior exited normally'

# Single-step assertion: each of the three stepi must change the PC from the
# previous `print/x $pc` (four samples, counting the breakpoint). A step into a
# call may land at a lower address, so only inequality is required.
mapfile -t pcs < <(grep -aoE '\$[0-9]+ = 0x[0-9a-f]+' <<<"$out" | grep -aoE '0x[0-9a-f]+')
if [[ ${#pcs[@]} -lt 4 ]]; then
  echo "  MISSING: four PC samples across three stepi (got ${#pcs[@]}: ${pcs[*]:-none})" >&2
  fail=1
else
  pc_changed=1
  for ((i = 1; i < 4; i++)); do
    if [[ "${pcs[i]}" == "${pcs[i - 1]}" ]]; then
      pc_changed=0
      break
    fi
  done
  if [[ $pc_changed -eq 1 ]]; then
    echo "  ok: PC changed across three single-steps (${pcs[0]} -> ${pcs[1]} -> ${pcs[2]} -> ${pcs[3]})"
  else
    echo "  MISSING: PC change on every single-step (got ${pcs[*]})" >&2
    fail=1
  fi
fi

# The interior breakpoint, the displaced-step check and the watchpoint check all
# want the line that actually stores to data[i]. Derive it rather than spell it
# out three times: adding a licence header to add_one.hip moves it, and two of
# the scenarios below would then fail on a line number instead of on behaviour.
store_line="$(grep -nE 'data\[i\] \+= 1' "$here/add_one.hip" | head -1 | cut -d: -f1)"
[[ -z "$store_line" ]] && store_line=18

# --- Second scenario: interior breakpoint + continue (displaced stepping) -----
# Continuing past a breakpoint whose original instruction dbgapi cannot simulate
# forces amd_dbgapi_displaced_stepping: dbgapi copies the instruction into the
# per-queue debugger memory reserved in the CWSR header, steps it there, and
# resumes. This asserts that reserved region exists and the emulator executes
# from it (otherwise dbgapi aborts: "Per-queue memory reserved for the debugger
# is missing"). The breakpoint stays enabled and is ignored on later hits, so
# ROCgdb must step over it on the first continue. `set debug displaced` logs the
# step; dbgapi can also simulate an instruction in place, which logs the same
# "replacement insn" line, so the check requires the GPU breakpoint's own PC to
# be displaced to a different address.
echo "running rocgdb (interior breakpoint + continue) ..."
outfile2="$workdir/rocgdb2.out"
run_bounded "$run_timeout" "$outfile2" "$rocjitsu_bin" --profile "$profile" "${rj_env[@]}" \
  --gdb-ex 'set debug displaced on' \
  --gdb-ex "break add_one.hip:${store_line}" \
  --gdb-ex 'run' \
  --gdb-ex 'ignore 1 1000000' \
  --gdb-ex 'info registers pc' \
  --gdb-ex 'continue' \
  -- "$app"
status2=$?
out2="$(cat "$outfile2")"
echo "--------------------------------------------------------------------"
echo "$out2"
echo "--------------------------------------------------------------------"
if [[ $status2 -ne 0 ]]; then
  echo "FAIL: interior-breakpoint rocgdb run exited with status $status2" >&2
  fail=1
fi
check2() { # <regex> <description>  (checks the second run's output)
  if grep -qaE "$1" <<<"$out2"; then
    echo "  ok: $2"
  else
    echo "  MISSING: $2 (/$1/)" >&2
    fail=1
  fi
}
check2 "hit Breakpoint 1, .*add_one .*at .*:${store_line}" 'stopped at the interior line breakpoint'
bp_pc="$(grep -aoE '^pc +0x[0-9a-f]+' <<<"$out2" | head -1 | grep -aoE '0x[0-9a-f]+')"
displaced_pc="$(grep -aoE "displaced_step_prepare_throw: prepared successfully .*original_pc=${bp_pc}, displaced_pc=0x[0-9a-f]+" <<<"$out2" |
  head -1 | grep -aoE '0x[0-9a-f]+$')"
if [[ -n "$bp_pc" && -n "$displaced_pc" && "$displaced_pc" != "$bp_pc" ]]; then
  echo "  ok: ROCgdb displaced-stepped the GPU breakpoint at $bp_pc to $displaced_pc"
else
  echo "  MISSING: displaced step of the GPU breakpoint at '${bp_pc}' (displaced to '${displaced_pc}')" >&2
  fail=1
fi
check2 'add_one done: host\[0\]=1 host\[63\]=1' 'kernel completed after displaced-stepping the breakpoint'
check2 'Inferior 1 .*exited normally' 'inferior exited normally after interior breakpoint'
if grep -qaE 'Per-queue memory reserved for the debugger is missing' <<<"$out2"; then
  echo "  FAIL: dbgapi could not find the reserved debugger memory" >&2
  fail=1
fi

# --- Third scenario: GPU address watchpoint -----------------------------------
# Capture the device buffer address at a host breakpoint on the launch line,
# then set a hardware watchpoint on it from GPU context (at the kernel
# breakpoint) and continue. The kernel's `data[i] += 1` store must trip the
# watchpoint, which exercises SET_NODE_ADDRESS_WATCH + the memory-pipeline watch
# check + the addr_watch TRAPSTS reporting. Both breakpoints are set before
# `run` so the pending kernel breakpoint resolves as the code object loads and
# the host breakpoint (on the launch line, before the launch executes) lets us
# read the device pointer `d` — no hard-coded VA.
launch_line="$(grep -nE 'add_one<<<' "$here/add_one.hip" | head -1 | cut -d: -f1)"
[[ -z "$launch_line" ]] && launch_line=30
echo "running rocgdb (GPU address watchpoint, launch line $launch_line) ..."
outfile3="$workdir/rocgdb3.out"
run_bounded "$run_timeout" "$outfile3" "$rocjitsu_bin" --profile "$profile" "${rj_env[@]}" \
  --gdb-ex "break add_one.hip:${launch_line}" \
  --gdb-ex 'break add_one' \
  --gdb-ex 'run' \
  --gdb-ex 'set $waddr = (unsigned long)d' \
  --gdb-ex 'continue' \
  --gdb-ex 'disable 2' \
  --gdb-ex 'watch *(int*)$waddr' \
  --gdb-ex 'continue' \
  -- "$app"
status3=$?
out3="$(cat "$outfile3")"
echo "--------------------------------------------------------------------"
echo "$out3"
echo "--------------------------------------------------------------------"
if [[ $status3 -ne 0 ]]; then
  echo "FAIL: watchpoint rocgdb run exited with status $status3" >&2
  fail=1
fi
check3() { # <regex> <description>  (checks the third run's output)
  if grep -qaE "$1" <<<"$out3"; then
    echo "  ok: $2"
  else
    echo "  MISSING: $2 (/$1/)" >&2
    fail=1
  fi
}
check3 'hit (Hardware )?watchpoint [0-9]+' 'the GPU address watchpoint triggered'
check3 'Old value = 0' 'watchpoint captured the pre-write value'
check3 'New value = 1' 'watchpoint captured the post-write value'
check3 "add_one .*at .*:${store_line}" 'stopped at the store that wrote the watched address'

# --- Fourth scenario: illegal instruction -------------------------------------
# Single-step once past the entry breakpoint to a clean instruction boundary,
# overwrite that instruction with an undecodable opcode, and continue. The wave
# fetching it must raise an illegal-instruction exception (SIGILL) reported at
# that PC, exercising the CU's illegal-instruction path + EC_QUEUE_WAVE_ILLEGAL_
# INSTRUCTION + TRAPSTS.illegal_inst.
echo "running rocgdb (illegal instruction) ..."
outfile4="$workdir/rocgdb4.out"
run_bounded "$run_timeout" "$outfile4" "$rocjitsu_bin" --profile "$profile" "${rj_env[@]}" \
  --gdb-ex 'break add_one' \
  --gdb-ex 'run' \
  --gdb-ex 'disable 1' \
  --gdb-ex 'stepi' \
  --gdb-ex 'set {unsigned int}$pc = 0xffffffff' \
  --gdb-ex 'continue' \
  --gdb-ex 'info registers pc' \
  -- "$app"
status4=$?
check_not_killed "$status4" "illegal-instruction"
out4="$(cat "$outfile4")"
echo "--------------------------------------------------------------------"
echo "$out4"
echo "--------------------------------------------------------------------"
check4() { # <regex> <description>  (checks the fourth run's output)
  if grep -qaE "$1" <<<"$out4"; then
    echo "  ok: $2"
  else
    echo "  MISSING: $2 (/$1/)" >&2
    fail=1
  fi
}
check4 'SIGILL, Illegal instruction' 'the illegal instruction raised SIGILL'
check4 '^pc +0x[0-9a-f]+ +0x[0-9a-f]+ <.*add_one' 'stopped at the faulting GPU instruction'
if grep -qaE 'misaligned pc|corrupted state' <<<"$out4"; then
  echo "  FAIL: the reported wave state was corrupted" >&2
  fail=1
fi

# --- Fifth scenario: memory violation -----------------------------------------
# Run a kernel that stores through a wild (never-mapped) device pointer. The
# emulator must report the fault to the debugger as a memory violation (SIGSEGV),
# exercising the CU's unmapped-access detection + EC_QUEUE_WAVE_MEMORY_VIOLATION +
# TRAPSTS.xnack_error. Uses a second demo kernel (bad_access.hip).
badapp="$workdir/bad_access"
if run_bounded "$build_timeout" "$workdir/badbuild.log" \
  "$hipcc_bin" --offload-arch="$arch" -g -O0 -o "$badapp" "$here/bad_access.hip"; then
  echo "running rocgdb (memory violation) ..."
  outfile5="$workdir/rocgdb5.out"
  run_bounded "$run_timeout" "$outfile5" "$rocjitsu_bin" --profile "$profile" "${rj_env[@]}" \
    --gdb-ex 'break bad_access' \
    --gdb-ex 'run' \
    --gdb-ex 'disable 1' \
    --gdb-ex 'continue' \
    -- "$badapp"
  status5=$?
  check_not_killed "$status5" "memory-violation"
  out5="$(cat "$outfile5")"
  echo "--------------------------------------------------------------------"
  echo "$out5"
  echo "--------------------------------------------------------------------"
  check5() { # <regex> <description>  (checks the fifth run's output)
    if grep -qaE "$1" <<<"$out5"; then
      echo "  ok: $2"
    else
      echo "  MISSING: $2 (/$1/)" >&2
      fail=1
    fi
  }
  check5 'SIGSEGV, Segmentation fault|MEMORY_VIOLATION|memory violation' \
    'the wild store raised a memory violation'
  check5 'bad_access .*at .*:[0-9]+' 'stopped in the faulting kernel'
else
  cat "$workdir/badbuild.log" >&2
  echo "FAIL: could not build bad_access.hip for $arch" >&2
  fail=1
fi

# --- Sixth scenario: private/scratch variable reads ---------------------------
# At the kernel breakpoint, read scratch-resident kernel arguments and locals
# (`data`, `n`) and a dereferenced device value (`data[0]`). This exercises the
# full private-memory path: the emulator stores scratch in the hardware
# dword-interleaved layout, publishes scratch_backing_memory_location +
# COMPUTE_TMPRING_SIZE and the flat_scratch register into the CWSR, and
# rocm-dbgapi resolves the DWARF private_lane locations against it. A regression
# shows up as "Cannot access memory at address private_lane#..." or the dbgapi
# warning "flat_scratch may be corrupted, private memory access is disabled".
echo "running rocgdb (private/scratch variable reads) ..."
outfile6="$workdir/rocgdb6.out"
run_bounded "$run_timeout" "$outfile6" "$rocjitsu_bin" --profile "$profile" "${rj_env[@]}" \
  --gdb-ex 'break add_one' \
  --gdb-ex 'run' \
  --gdb-ex 'disable 1' \
  --gdb-ex 'print data' \
  --gdb-ex 'print n' \
  --gdb-ex 'print data[0]' \
  --gdb-ex 'info args' \
  --gdb-ex 'continue' \
  -- "$app"
status6=$?
out6="$(cat "$outfile6")"
echo "--------------------------------------------------------------------"
echo "$out6"
echo "--------------------------------------------------------------------"
# Tested after the log is echoed, the way scenarios 2, 3 and 7 do it, so the
# diagnosis is not printed above the output that explains it.
if [[ $status6 -ne 0 ]]; then
  echo "FAIL: private/scratch rocgdb run exited with status $status6" >&2
  fail=1
fi
check6() { # <regex> <description>  (checks the sixth run's output)
  if grep -qaE "$1" <<<"$out6"; then
    echo "  ok: $2"
  else
    echo "  MISSING: $2 (/$1/)" >&2
    fail=1
  fi
}
check6 '\$1 = \(int \*\) (generic#)?0x[0-9a-f]+' 'scratch-resident pointer arg `data` resolves'
check6 '\$2 = 64' 'scratch-resident scalar arg `n` resolves to 64'
check6 '\$3 = 0' 'dereferenced device value data[0] reads back 0'
check6 'n = 64' '`info args` reports the scratch-resident argument'
# A wave that faults or runs away during the final `continue` still lets rocgdb
# exit 0, so the status check above cannot stand in for these.
check6 'add_one done: host\[0\]=1 host\[63\]=1' 'kernel completed after the scratch reads'
check6 'Inferior 1 .*exited normally' 'inferior exited normally after the scratch reads'
if grep -qaE 'Cannot access memory at address private_lane|flat_scratch may be corrupted' <<<"$out6"; then
  echo "  FAIL: scratch/private memory was not readable" >&2
  fail=1
fi

# --- Seventh scenario: multi-wave workgroup correlation -----------------------
# Launch one workgroup of 128 threads (two wave64 or four wave32 wavefronts) and
# break inside the kernel. Every wave of the workgroup traps; the emulator serializes them
# together (atomic capture once the queue quiesces) so rocm-dbgapi decodes a
# stable control stack and correlates each wave to workgroup (0,0,0) at its
# position. Reading the scratch-resident `local` in each wave must return that
# wave's own value, which
# exercises the per-wave scratch scoreboard mapping. A regression shows up as a
# dbgapi fatal ("not in the same workgroup as the group_leader" /
# "os_queue_packet_id ... not within"), a crash, or identical/again-corrupted
# per-wave values.
mwapp="$workdir/multi_wave"
if run_bounded "$build_timeout" "$workdir/mwbuild.log" \
  "$hipcc_bin" --offload-arch="$arch" -g -O0 -o "$mwapp" "$here/multi_wave.hip"; then
  echo "running rocgdb (multi-wave workgroup correlation) ..."
  # Break on the store line so both waves have computed `i` and `local`.
  mw_line="$(grep -nE 'data\[i\] = local' "$here/multi_wave.hip" | head -1 | cut -d: -f1)"
  [[ -z "$mw_line" ]] && mw_line=19
  outfile7="$workdir/rocgdb7.out"
  run_bounded "$run_timeout" "$outfile7" "$rocjitsu_bin" --profile "$profile" "${rj_env[@]}" \
    --gdb-ex "break multi_wave.hip:${mw_line}" \
    --gdb-ex 'run' \
    --gdb-ex 'info threads' \
    --gdb-ex 'thread apply all print local' \
    --gdb-ex 'delete breakpoints' \
    --gdb-ex 'continue' \
    -- "$mwapp"
  status7=$?
  out7="$(cat "$outfile7")"
  echo "--------------------------------------------------------------------"
  echo "$out7"
  echo "--------------------------------------------------------------------"
  if [[ $status7 -ne 0 ]]; then
    echo "FAIL: multi-wave rocgdb run exited with status $status7" >&2
    fail=1
  fi
  check7() { # <regex> <description>  (checks the seventh run's output)
    if grep -qaE "$1" <<<"$out7"; then
      echo "  ok: $2"
    else
      echo "  MISSING: $2 (/$1/)" >&2
      fail=1
    fi
  }
  check7_wave_local() { # <wave-position> <local-value>
    local wave_position="$1"
    local local_value="$2"
    if awk -v position="$wave_position" -v value="$local_value" '
      /^[[:space:]]*Thread [0-9]+ .*AMDGPU Wave / {
        current = index($0, "(0,0,0)/" position) != 0
        next
      }
      current && $1 ~ /^\$[0-9]+$/ && $2 == "=" && $3 == value { found = 1 }
      END { exit found ? 0 : 1 }
    ' <<<"$out7"; then
      echo "  ok: wave ${wave_position} scratch read includes local == ${local_value}"
    else
      echo "  MISSING: wave ${wave_position} did not report local == ${local_value}" >&2
      fail=1
    fi
  }
  check7 "hit Breakpoint 1, .*multi_wave .*at .*:${mw_line}" 'both waves stop at the kernel breakpoint'
  for index in "${!expected_wave_positions[@]}"; do
    check7_wave_local "${expected_wave_positions[index]}" "${expected_wave_locals[index]}"
  done
  check7 'multi_wave done: h\[0\]=3 h\[64\]=451' 'kernel produced the correct per-thread results'
  check7 'Inferior 1 .*exited normally' 'inferior exited normally after multi-wave debug'
  if grep -qaE 'not in the same workgroup as the group_leader|os_queue_packet_id .* is not within|Segmentation fault' <<<"$out7"; then
    echo "  FAIL: multi-wave correlation aborted (dbgapi grouping/packet-id fault or crash)" >&2
    fail=1
  fi
else
  cat "$workdir/mwbuild.log" >&2
  echo "FAIL: could not build multi_wave.hip for $arch" >&2
  fail=1
fi

# --- Eighth scenario: multi-wave abort forwarding -----------------------------
# A fatal exception can be reported by several waves in one queue. ROCr's
# exception callback is removed after the first report, but later debugger
# forwards must still succeed. Inspect the first stop, then pass all remaining
# SIGABRT stops to the runtime and require the host to observe a HIP error.
# ROCr handlers may leave PC on the abort or advance it by four bytes. Inspect
# both addresses; the instruction at PC-4 has no current-PC arrow in GDB output.
abort_app="$workdir/abort_waves"
if run_bounded "$build_timeout" "$workdir/abort-build.log" \
  "$hipcc_bin" --offload-arch="$arch" -g -O0 -o "$abort_app" "$here/abort_waves.hip"; then
  outfile8="$workdir/abort.out"
  echo "running rocgdb (multi-wave abort forwarding) ..."
  no_core=1 run_bounded "$run_timeout" "$outfile8" "$rocjitsu_bin" --profile "$profile" "${rj_env[@]}" \
    --env HIP_SKIP_ABORT_ON_GPU_ERROR=1 \
    --gdb-ex 'set print thread-events off' \
    --gdb-ex 'run' \
    --gdb-ex 'info registers pc exec' \
    --gdb-ex 'x/i $pc' \
    --gdb-ex 'x/i $pc-4' \
    --gdb-ex 'handle SIGABRT nostop print pass' \
    --gdb-ex 'continue' \
    -- "$abort_app"
  status8=$?
  out8="$(cat "$outfile8")"
  echo "--------------------------------------------------------------------"
  echo "$out8"
  echo "--------------------------------------------------------------------"
  if [[ $status8 -ne 0 ]]; then
    echo "FAIL: multi-wave abort run exited with status $status8" >&2
    fail=1
  fi
  check8() {
    if grep -qaE "$1" <<<"$out8"; then
      echo "  ok: $2"
    else
      echo "  MISSING: $2 (/$1/)" >&2
      fail=1
    fi
  }
  check8 'SIGABRT, Aborted' 'stopped at a device abort'
  check8 '^pc +0x[0-9a-f]+ +0x[0-9a-f]+ <.*abort_waves' 'read the aborted wave PC'
  check8 "$exec_regex" 'read the aborted wave EXEC mask'
  check8 '^[[:space:]]*(=> )?0x[0-9a-f]+ .*:[[:space:]]+s_trap +2([[:space:]]|$)' \
    'found the abort instruction at PC or PC-4'
  check8 'abort_waves done: hipDeviceSynchronize reported hipError' 'host synchronization received a HIP error'
  check8 'Inferior 1 .*exited normally' 'inferior exited after forwarding every abort'
  if grep -qaEi 'fatal error:|wave_resume .* failed|send_exceptions failed|internal-error' <<<"$out8"; then
    echo "FAIL: debugger failed while forwarding a device abort" >&2
    fail=1
  fi
else
  cat "$workdir/abort-build.log" >&2
  echo "FAIL: could not build abort_waves.hip for $arch" >&2
  fail=1
fi

if [[ $fail -ne 0 ]]; then
  echo "FAIL: one or more debug markers were missing" >&2
  exit 1
fi
echo "PASS: rocgdb debugged the emulated GPU kernel end to end"
