#!/usr/bin/env bash

# Copyright (c) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
#
# Contract tests for debug_kernel.sh itself: exit status and output when a tool
# is missing or invalid, and cleanup when it is signalled. They run the harness against stub executables on a
# private PATH, so no GPU, ROCgdb or hipcc is needed.
#
# usage: harness_contract.sh <debug_kernel.sh> <case>
set -uo pipefail

harness="$1"
case_name="$2"

env_bin="$(command -v env)"
setsid_bin="$(command -v setsid)"
tmp="$(mktemp -d)" || exit 1
# A harness session left running by a failed case must not outlive it. timeout
# moves its command into a process group of its own, so kill by session rather
# than by group.
session=
cleanup() {
  [[ -n "$session" ]] && pkill -KILL -s "$session"
  rm -rf "$tmp"
}
trap cleanup EXIT
bin="$tmp/bin"
mkdir "$bin" "$tmp/cwd"
# The harness looks for an in-tree CLI relative to its own location. Run a copy
# under $tmp so that fallback can only find what a case puts there, never the
# developer's build.
mkdir -p "$tmp/tests/rocgdb"
cp "$harness" "$tmp/tests/rocgdb/debug_kernel.sh"
harness="$tmp/tests/rocgdb/debug_kernel.sh"

# The harness gets only the utilities it needs plus the stubs below, so a real
# hipcc, rocgdb or rocjitsu installed on this host can neither satisfy nor
# shadow them.
for tool in awk cat cut dirname grep head mktemp rm sleep timeout; do
  ln -s "$(command -v "$tool")" "$bin/$tool"
done

stub() { # <name> <shell body> [directory, default: the stub PATH]
  local dir="${3:-$bin}"
  mkdir -p "$dir"
  printf '#!/bin/sh\n%s\n' "$2" >"$dir/$1"
  chmod +x "$dir/$1"
}
good_hipcc='exit 0'
# A CLI stub that records that it ran, then fails so the harness stops after its
# first scenario.
good_rocjitsu=': >"$RAN"; echo STUB_ROCJITSU_RAN; exit 1'

status=0
out=
run() { # <VAR=value>...
  out="$("$env_bin" -i PATH="$bin" TMPDIR="$tmp" RAN="$tmp/ran" \
    TIMEOUT_LOG="$tmp/timeout.log" "$@" \
    "$BASH" "$harness" 2>&1)"
  status=$?
}

failed=0
expect_status() { # <status>
  if [[ $status -ne $1 ]]; then
    echo "FAIL: exit status $status, expected $1" >&2
    failed=1
  fi
}
expect_output() { # <regex>
  if ! grep -qaE "$1" <<<"$out"; then
    echo "FAIL: output does not match /$1/" >&2
    failed=1
  fi
}
expect_no_output() { # <regex>
  if grep -qaE "$1" <<<"$out"; then
    echo "FAIL: output matches /$1/" >&2
    failed=1
  fi
}
alive() { # <pid>  (a zombie is not alive)
  local state
  state="$(awk '/^State:/ { print $2 }' "/proc/$1/status" 2>/dev/null)"
  [[ -n "$state" && "$state" != Z ]]
}
expect_timeout_count() { # <regex> <count>  (recorded `timeout` invocations)
  local count
  count="$(grep -caE "$1" "$tmp/timeout.log")"
  if [[ $count -ne $2 ]]; then
    echo "FAIL: $count timeout invocations match /$1/, expected $2" >&2
    failed=1
  fi
}
expect_ran() { # <yes|no>  (whether the CLI stub was executed)
  local ran=no
  [[ -e "$tmp/ran" ]] && ran=yes
  if [[ $ran != "$1" ]]; then
    echo "FAIL: CLI stub ran: $ran, expected $1" >&2
    failed=1
  fi
}

case "$case_name" in
  MissingToolSkips)
    stub rocjitsu "$good_rocjitsu"
    stub rocgdb 'exit 0'
    run
    expect_status 0
    expect_output '^SKIP: hipcc not found'
    ;;
  MissingToolFailsWhenRequired)
    stub rocjitsu "$good_rocjitsu"
    stub rocgdb 'exit 0'
    run ROCGDB_DEMO_REQUIRE=1
    expect_status 1
    expect_output '^FAIL: hipcc not found'
    expect_no_output 'SKIP:'
    ;;
  CompileFailureFailsWhenRequired)
    stub rocjitsu "$good_rocjitsu"
    stub rocgdb 'exit 0'
    stub hipcc 'echo STUB_HIPCC_ERROR >&2; exit 1'
    run ROCGDB_DEMO_REQUIRE=1
    expect_status 1
    expect_output 'STUB_HIPCC_ERROR'
    expect_output '^FAIL: hipcc could not build for gfx950'
    expect_no_output 'SKIP:'
    expect_ran no
    ;;
  RocjitsuBinNotExecutable | RocjitsuBinDirectory)
    stub rocjitsu "$good_rocjitsu"
    stub rocgdb 'exit 0'
    stub hipcc "$good_hipcc"
    if [[ $case_name == RocjitsuBinDirectory ]]; then
      mkdir "$tmp/not-a-file"
    else
      : >"$tmp/not-a-file"
    fi
    run ROCJITSU_BIN="$tmp/not-a-file"
    expect_status 1
    expect_output '^FAIL: ROCJITSU_BIN=.* is not an executable file'
    expect_ran no
    ;;
  HipccBinNotExecutable)
    stub rocjitsu "$good_rocjitsu"
    stub rocgdb 'exit 0'
    stub hipcc "$good_hipcc"
    : >"$tmp/not-a-file"
    run HIPCC_BIN="$tmp/not-a-file"
    expect_status 1
    expect_output '^FAIL: HIPCC_BIN=.* is not an executable file'
    expect_ran no
    ;;
  RocjitsuDefaultFindsInTreeBuild)
    stub rocjitsu "$good_rocjitsu" "$tmp/build/tools/rocjitsu"
    stub rocgdb 'exit 0'
    stub hipcc "$good_hipcc"
    run
    expect_output 'STUB_ROCJITSU_RAN'
    expect_ran yes
    ;;
  RocjitsuNotFound)
    stub rocgdb 'exit 0'
    stub hipcc "$good_hipcc"
    run
    expect_status 0
    expect_output '^SKIP: rocjitsu binary not found'
    run ROCGDB_DEMO_REQUIRE=1
    expect_status 1
    expect_output '^FAIL: rocjitsu binary not found'
    expect_no_output 'SKIP:'
    ;;
  CompileTimeoutFails)
    stub rocjitsu "$good_rocjitsu"
    stub rocgdb 'exit 0'
    stub hipcc 'exit 124'
    run
    expect_status 1
    expect_output '^FAIL: hipcc did not complete \(status 124\)'
    expect_no_output 'SKIP:'
    expect_ran no
    ;;
  CompileKilledFails)
    # A compiler killed by SIGKILL (as `timeout -k` does to a wedged one) is
    # status 137, which must fail like any other status of 124 or more.
    stub rocjitsu "$good_rocjitsu"
    stub rocgdb 'exit 0'
    stub hipcc 'kill -KILL $$'
    run
    expect_status 1
    expect_output '^FAIL: hipcc did not complete \(status 137\)'
    expect_no_output 'SKIP:'
    expect_ran no
    ;;
  RunsAreBounded)
    # Every build and debugger run goes through `timeout -k <grace> <deadline>`.
    # The wrapper records its arguments, then runs the real timeout. A CLI stub
    # that succeeds lets the harness walk every scenario (its marker checks fail,
    # which this case does not look at).
    stub rocjitsu ': >"$RAN"; exit 0'
    stub rocgdb 'exit 0'
    stub hipcc "$good_hipcc"
    rm "$bin/timeout"
    stub timeout 'echo "$*" >>"$TIMEOUT_LOG"; exec "$REAL_TIMEOUT" "$@"'
    run REAL_TIMEOUT="$(command -v timeout)"
    expect_timeout_count '^-k 10 120 .*/bin/hipcc ' 4
    expect_timeout_count '^-k 10 120 .*/bin/rocjitsu ' 8
    expect_timeout_count '' 12
    ;;
  CompileFailureSkips)
    stub rocjitsu "$good_rocjitsu"
    stub rocgdb 'exit 0'
    stub hipcc 'exit 1'
    run
    expect_status 0
    expect_output '^SKIP: hipcc could not build for gfx950'
    expect_ran no
    ;;
  MktempFailure)
    stub rocjitsu "$good_rocjitsu"
    stub rocgdb 'exit 0'
    stub hipcc "$good_hipcc"
    run TMPDIR="$tmp/missing"
    expect_status 1
    expect_output '^FAIL: could not create a temporary directory'
    expect_ran no
    ;;
  RocjitsuDefaultPrefersPath)
    stub rocjitsu "${good_rocjitsu/STUB_ROCJITSU_RAN/STUB_PATH_ROCJITSU}"
    stub rocjitsu "${good_rocjitsu/STUB_ROCJITSU_RAN/STUB_TREE_ROCJITSU}" \
      "$tmp/build/tools/rocjitsu"
    stub rocgdb 'exit 0'
    stub hipcc "$good_hipcc"
    run
    expect_output 'STUB_PATH_ROCJITSU'
    expect_no_output 'STUB_TREE_ROCJITSU'
    ;;
  RocjitsuBinBareNameUsesPath)
    stub rocjitsu "$good_rocjitsu"
    stub rocgdb 'exit 0'
    stub hipcc "$good_hipcc"
    # Not executable, so it must not be what runs.
    : >"$tmp/cwd/rocjitsu"
    cd "$tmp/cwd" || exit 1
    run ROCJITSU_BIN=rocjitsu
    expect_status 1
    expect_output 'STUB_ROCJITSU_RAN'
    expect_ran yes
    ;;
  HipccBinOverridesPath)
    stub rocjitsu "$good_rocjitsu"
    stub rocgdb 'exit 0'
    stub hipcc 'echo STUB_PATH_HIPCC >&2; exit 1'
    printf '#!/bin/sh\nexit 0\n' >"$tmp/chosen-hipcc"
    chmod +x "$tmp/chosen-hipcc"
    run HIPCC_BIN="$tmp/chosen-hipcc"
    expect_output 'STUB_ROCJITSU_RAN'
    expect_no_output 'STUB_PATH_HIPCC'
    expect_ran yes
    ;;
  SignalReapsWedgedChild)
    # The harness gets SIGTERM while hipcc ignores it: the `timeout -k` grace
    # must kill hipcc, and the harness must exit and remove its temp dir, all
    # within the grace plus margin.
    stub rocjitsu "$good_rocjitsu"
    stub rocgdb 'exit 0'
    stub hipcc 'echo $$ >"$PIDFILE"; trap "" TERM; while :; do sleep 1; done'
    mkdir "$tmp/work"
    "$setsid_bin" "$env_bin" -i PATH="$bin" TMPDIR="$tmp/work" \
      PIDFILE="$tmp/hipcc.pid" ROCGDB_DEMO_REQUIRE=1 "$BASH" "$harness" \
      </dev/null >"$tmp/harness.out" 2>&1 &
    session=$!
    for _ in {1..100}; do
      [[ -s "$tmp/hipcc.pid" ]] && break
      sleep 0.1
    done
    if [[ ! -s "$tmp/hipcc.pid" ]]; then
      echo "FAIL: the hipcc stub never started" >&2
      failed=1
    else
      hipcc_pid="$(<"$tmp/hipcc.pid")"
      kill -TERM "$session"
      for _ in {1..200}; do
        alive "$session" || alive "$hipcc_pid" || break
        sleep 0.1
      done
      if alive "$session"; then
        echo "FAIL: the harness did not exit after SIGTERM" >&2
        failed=1
      fi
      if alive "$hipcc_pid"; then
        echo "FAIL: the wedged hipcc outlived the harness" >&2
        failed=1
      fi
      if compgen -G "$tmp/work/*" >/dev/null; then
        echo "FAIL: the harness left a temp directory behind" >&2
        failed=1
      fi
    fi
    out="$(<"$tmp/harness.out")"
    ;;
  *)
    echo "unknown case: $case_name" >&2
    exit 2
    ;;
esac

if [[ $failed -ne 0 ]]; then
  echo "---- harness output ----" >&2
  echo "$out" >&2
  exit 1
fi
echo "PASS: $case_name"
