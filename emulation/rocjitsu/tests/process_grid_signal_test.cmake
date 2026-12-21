# Copyright (c) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

if(NOT DEFINED TEST_EXECUTABLE)
    message(FATAL_ERROR "TEST_EXECUTABLE is required")
endif()
if(NOT DEFINED TEST_RUNTIME_DIR)
    message(FATAL_ERROR "TEST_RUNTIME_DIR is required")
endif()
if(NOT DEFINED TEST_OUTPUT_DIR)
    message(FATAL_ERROR "TEST_OUTPUT_DIR is required")
endif()
if(NOT DEFINED PYTHON_EXECUTABLE)
    message(FATAL_ERROR "PYTHON_EXECUTABLE is required")
endif()

file(REMOVE_RECURSE "${TEST_OUTPUT_DIR}")
file(MAKE_DIRECTORY "${TEST_OUTPUT_DIR}")

set(_rank_script "${TEST_OUTPUT_DIR}/rank.sh")
file(
    WRITE "${_rank_script}"
    [=[
#!/bin/sh
sleep 60 &
worker=$!
printf "%s\n" "$worker" > "$RJ_GRID_OUT/worker-$RANK"
trap 'printf "term\n" > "$RJ_GRID_OUT/term-$RANK"; exit 0' TERM INT
printf "%s\n" "$$" > "$RJ_GRID_OUT/pid-$RANK"
while :; do
    sleep 1
done
]=]
)

set(_driver_script "${TEST_OUTPUT_DIR}/driver.sh")
file(
    WRITE "${_driver_script}"
    [=[
#!/bin/sh
"$RJ_EXECUTABLE" --profile mi350x --gpus-per-node 2 --num-nodes 1 \
    --nproc-per-node 2 --env "RJ_GRID_OUT=$RJ_GRID_OUT" \
    -- /bin/sh "$RJ_RANK_SCRIPT" > "$RJ_GRID_OUT/launcher.out" 2> "$RJ_GRID_OUT/launcher.err" &
launcher=$!

i=0
while [ "$i" -lt 100 ]; do
    if [ -s "$RJ_GRID_OUT/pid-0" ] && [ -s "$RJ_GRID_OUT/pid-1" ] && [ -s "$RJ_GRID_OUT/worker-0" ] && [ -s "$RJ_GRID_OUT/worker-1" ]; then
        break
    fi
    i=$((i + 1))
    sleep 0.1
done

if [ ! -s "$RJ_GRID_OUT/pid-0" ] || [ ! -s "$RJ_GRID_OUT/pid-1" ]; then
    kill -TERM "$launcher" 2>/dev/null
    wait "$launcher" 2>/dev/null
    echo "ranks did not start" >&2
    cat "$RJ_GRID_OUT/launcher.err" >&2
    exit 10
fi

pid0=$(cat "$RJ_GRID_OUT/pid-0")
pid1=$(cat "$RJ_GRID_OUT/pid-1")
worker0=$(cat "$RJ_GRID_OUT/worker-0")
worker1=$(cat "$RJ_GRID_OUT/worker-1")
kill -TERM "$launcher"
wait "$launcher"
status=$?
if [ "$status" -ne 143 ]; then
    echo "launcher exited with $status, expected 143" >&2
    cat "$RJ_GRID_OUT/launcher.err" >&2
    exit 11
fi

i=0
while [ "$i" -lt 50 ]; do
    alive=0
    kill -0 "$pid0" 2>/dev/null && alive=1
    kill -0 "$pid1" 2>/dev/null && alive=1
    kill -0 "$worker0" 2>/dev/null && alive=1
    kill -0 "$worker1" 2>/dev/null && alive=1
    [ "$alive" -eq 0 ] && break
    i=$((i + 1))
    sleep 0.1
done

if kill -0 "$pid0" 2>/dev/null || kill -0 "$pid1" 2>/dev/null || kill -0 "$worker0" 2>/dev/null || kill -0 "$worker1" 2>/dev/null; then
    echo "rank or worker process survived launcher SIGTERM" >&2
    exit 12
fi
]=]
)

execute_process(
    COMMAND
        "${CMAKE_COMMAND}" -E env "ROCJITSU_RUNTIME_DIR=${TEST_RUNTIME_DIR}"
        "RJ_EXECUTABLE=${TEST_EXECUTABLE}" "RJ_GRID_OUT=${TEST_OUTPUT_DIR}"
        "RJ_RANK_SCRIPT=${_rank_script}" /bin/sh "${_driver_script}"
    RESULT_VARIABLE _result
    OUTPUT_VARIABLE _stdout
    ERROR_VARIABLE _stderr
    TIMEOUT 20
)

if(NOT "${_result}" STREQUAL "0")
    message(
        FATAL_ERROR
        "process-grid signal test failed with ${_result}\nstdout:\n${_stdout}\nstderr:\n${_stderr}"
    )
endif()

foreach(_rank RANGE 0 1)
    if(NOT EXISTS "${TEST_OUTPUT_DIR}/term-${_rank}")
        message(FATAL_ERROR "rank ${_rank} did not record SIGTERM")
    endif()
endforeach()

set(_adopted_dir "${TEST_OUTPUT_DIR}/adopted")
file(MAKE_DIRECTORY "${_adopted_dir}")
set(_adopted_worker_script "${_adopted_dir}/worker.py")
file(
    WRITE "${_adopted_worker_script}"
    [=[
import os
import signal
import sys
import time

rank = sys.argv[1]
parent = int(sys.argv[2])
out = os.environ["RJ_GRID_OUT"]
signals = 0


def record(name, value):
    with open(os.path.join(out, f"{name}-{rank}"), "w", encoding="utf-8") as handle:
        handle.write(f"{value}\n")


def handle_shutdown(signum, _frame):
    global signals
    signals += 1
    if signals > 1:
        record("duplicate", signum)
        sys.exit(70)
    time.sleep(0.5)
    record("flushed", signum)
    sys.exit(0)


signal.signal(signal.SIGTERM, handle_shutdown)
signal.signal(signal.SIGINT, handle_shutdown)
record("worker", os.getpid())

for _ in range(100):
    if os.getppid() != parent:
        record("adopted", os.getppid())
        break
    time.sleep(0.05)
else:
    record("not-adopted", os.getppid())

while True:
    time.sleep(1)
]=]
)

set(_adopted_rank_script "${_adopted_dir}/rank.sh")
file(
    WRITE "${_adopted_rank_script}"
    [=[
#!/bin/sh
/bin/sh -c '"$1" "$2" "$3" "$$" &' sh "$PYTHON_EXECUTABLE" "$RJ_WORKER_SCRIPT" "$RANK"
trap 'printf "term\n" > "$RJ_GRID_OUT/term-$RANK"; exit 0' TERM INT
printf "%s\n" "$$" > "$RJ_GRID_OUT/pid-$RANK"
while :; do
    sleep 1
done
]=]
)

set(_adopted_driver_script "${_adopted_dir}/driver.sh")
file(
    WRITE "${_adopted_driver_script}"
    [=[
#!/bin/sh
"$RJ_EXECUTABLE" --profile mi350x --gpus-per-node 2 --num-nodes 1 --nproc-per-node 2 \
    --env "RJ_GRID_OUT=$RJ_GRID_OUT" \
    --env "RJ_WORKER_SCRIPT=$RJ_WORKER_SCRIPT" \
    --env "PYTHON_EXECUTABLE=$PYTHON_EXECUTABLE" \
    -- /bin/sh "$RJ_RANK_SCRIPT" > "$RJ_GRID_OUT/launcher.out" 2> "$RJ_GRID_OUT/launcher.err" &
launcher=$!

i=0
while [ "$i" -lt 100 ]; do
    if [ -s "$RJ_GRID_OUT/pid-0" ] && [ -s "$RJ_GRID_OUT/pid-1" ] && \
       [ -s "$RJ_GRID_OUT/worker-0" ] && [ -s "$RJ_GRID_OUT/worker-1" ] && \
       [ -s "$RJ_GRID_OUT/adopted-0" ] && [ -s "$RJ_GRID_OUT/adopted-1" ]; then
        break
    fi
    i=$((i + 1))
    sleep 0.1
done

if [ ! -s "$RJ_GRID_OUT/adopted-0" ] || [ ! -s "$RJ_GRID_OUT/adopted-1" ]; then
    kill -TERM "$launcher" 2>/dev/null
    wait "$launcher" 2>/dev/null
    echo "workers were not adopted before cancellation" >&2
    cat "$RJ_GRID_OUT/launcher.err" >&2
    exit 20
fi

# Give the launcher polling loop time to discover the already-reparented workers
# before cancellation, so this covers adopted children tracked before shutdown.
sleep 0.5
kill -TERM "$launcher"
wait "$launcher"
status=$?
if [ "$status" -ne 143 ]; then
    echo "launcher exited with $status, expected 143" >&2
    cat "$RJ_GRID_OUT/launcher.err" >&2
    exit 21
fi

if [ -e "$RJ_GRID_OUT/duplicate-0" ] || [ -e "$RJ_GRID_OUT/duplicate-1" ]; then
    echo "adopted worker received duplicate shutdown signal" >&2
    exit 22
fi
if [ ! -s "$RJ_GRID_OUT/flushed-0" ] || [ ! -s "$RJ_GRID_OUT/flushed-1" ]; then
    echo "adopted worker did not finish shutdown flush" >&2
    exit 23
fi
]=]
)

execute_process(
    COMMAND
        "${CMAKE_COMMAND}" -E env
        "ROCJITSU_RUNTIME_DIR=${TEST_RUNTIME_DIR}/adopted"
        "RJ_EXECUTABLE=${TEST_EXECUTABLE}" "RJ_GRID_OUT=${_adopted_dir}"
        "RJ_RANK_SCRIPT=${_adopted_rank_script}"
        "RJ_WORKER_SCRIPT=${_adopted_worker_script}"
        "PYTHON_EXECUTABLE=${PYTHON_EXECUTABLE}" /bin/sh
        "${_adopted_driver_script}"
    RESULT_VARIABLE _adopted_result
    OUTPUT_VARIABLE _adopted_stdout
    ERROR_VARIABLE _adopted_stderr
    TIMEOUT 25
)

if(NOT "${_adopted_result}" STREQUAL "0")
    message(
        FATAL_ERROR
        "process-grid adopted-worker signal test failed with ${_adopted_result}\nstdout:\n${_adopted_stdout}\nstderr:\n${_adopted_stderr}"
    )
endif()

set(_pool_dir "${TEST_OUTPUT_DIR}/detached-pool")
file(MAKE_DIRECTORY "${_pool_dir}")
set(_pool_rank_script "${_pool_dir}/rank.py")
file(
    WRITE "${_pool_rank_script}"
    [=[
import os
import signal
import sys
import time

out = os.environ["RJ_GRID_OUT"]


def write(name, value):
    with open(os.path.join(out, name), "a", encoding="utf-8") as handle:
        handle.write(f"{value}\n")


def worker(index):
    signal.alarm(60)
    count = 0

    def handle_int(_signum, _frame):
        nonlocal count
        count += 1
        write(f"worker-{index}-signals", count)
        time.sleep(1.5)
        write(f"worker-{index}-flushed", count)
        sys.exit(0)

    signal.signal(signal.SIGINT, handle_int)
    write(f"worker-{index}-ready", os.getpid())
    while True:
        time.sleep(1)


def manager():
    signal.alarm(60)
    os.setsid()
    signal.signal(signal.SIGINT, lambda _signum, _frame: sys.exit(0))
    write("manager-ready", os.getpid())
    for index in range(8):
        child = os.fork()
        if child == 0:
            worker(index)
            sys.exit(0)
    while True:
        time.sleep(1)


signal.signal(signal.SIGINT, lambda _signum, _frame: sys.exit(0))
child = os.fork()
if child == 0:
    manager()
    sys.exit(0)

write("rank-ready", os.getpid())
while True:
    time.sleep(1)
]=]
)

set(_pool_driver "${_pool_dir}/driver.py")
file(
    WRITE "${_pool_driver}"
    [=[
import os
import signal
import subprocess
import sys
import time

out = os.environ["RJ_GRID_OUT"]
runtime = os.environ["ROCJITSU_RUNTIME_DIR"]


def wait_for(name):
    path = os.path.join(out, name)
    for _ in range(120):
        if os.path.exists(path) and os.path.getsize(path) > 0:
            return True
        time.sleep(0.1)
    return False


launcher_out = open(os.path.join(out, "pool-launcher.out"), "w", encoding="utf-8")
launcher_err = open(os.path.join(out, "pool-launcher.err"), "w", encoding="utf-8")
cmd = [
    os.environ["RJ_EXECUTABLE"],
    "--profile",
    "mi350x",
    "--nproc-per-node",
    "1",
    "--env",
    f"RJ_GRID_OUT={out}",
    "--",
    os.environ["PYTHON_EXECUTABLE"],
    os.environ["RJ_RANK_SCRIPT"],
]
proc = subprocess.Popen(
    cmd,
    stdout=launcher_out,
    stderr=launcher_err,
    env={**os.environ, "ROCJITSU_RUNTIME_DIR": runtime},
)

try:
    required = ["rank-ready", "manager-ready"] + [f"worker-{i}-ready" for i in range(8)]
    if not all(wait_for(name) for name in required):
        print("detached pool did not become ready", file=sys.stderr)
        sys.exit(30)

    os.kill(proc.pid, signal.SIGINT)
    try:
        status = proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        print("launcher did not exit after pool SIGINT", file=sys.stderr)
        proc.kill()
        proc.wait(timeout=5)
        sys.exit(31)

    if status != -signal.SIGINT:
        print(f"launcher exited with {status}, expected {-signal.SIGINT}", file=sys.stderr)
        sys.exit(32)

    for index in range(8):
        signal_path = os.path.join(out, f"worker-{index}-signals")
        flushed_path = os.path.join(out, f"worker-{index}-flushed")
        for _ in range(40):
            if os.path.exists(flushed_path) and os.path.getsize(flushed_path) > 0:
                break
            time.sleep(0.1)
        if not os.path.exists(signal_path):
            print(f"worker {index} did not receive SIGINT", file=sys.stderr)
            sys.exit(33)
        with open(signal_path, encoding="utf-8") as handle:
            signals = [line.strip() for line in handle if line.strip()]
        if signals != ["1"]:
            print(f"worker {index} received SIGINT counts {signals}", file=sys.stderr)
            sys.exit(34)
        if not os.path.exists(flushed_path) or os.path.getsize(flushed_path) == 0:
            print(f"worker {index} did not finish flush", file=sys.stderr)
            sys.exit(35)
finally:
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
    launcher_out.close()
    launcher_err.close()
]=]
)

execute_process(
    COMMAND
        "${CMAKE_COMMAND}" -E env
        "ROCJITSU_RUNTIME_DIR=${TEST_RUNTIME_DIR}/detached-pool"
        "RJ_EXECUTABLE=${TEST_EXECUTABLE}" "RJ_GRID_OUT=${_pool_dir}"
        "RJ_RANK_SCRIPT=${_pool_rank_script}"
        "PYTHON_EXECUTABLE=${PYTHON_EXECUTABLE}" "${PYTHON_EXECUTABLE}"
        "${_pool_driver}"
    RESULT_VARIABLE _pool_result
    OUTPUT_VARIABLE _pool_stdout
    ERROR_VARIABLE _pool_stderr
    TIMEOUT 35
)

if(NOT "${_pool_result}" STREQUAL "0")
    message(
        FATAL_ERROR
        "process-grid detached-pool signal test failed with ${_pool_result}\nstdout:\n${_pool_stdout}\nstderr:\n${_pool_stderr}"
    )
endif()

set(_loop_dir "${TEST_OUTPUT_DIR}/interrupt-loop")
file(MAKE_DIRECTORY "${_loop_dir}")
set(_loop_script "${_loop_dir}/loop.sh")
file(
    WRITE "${_loop_script}"
    [=[
#!/usr/bin/env bash
set -u
for c in 1 2; do
    echo "start-${c}"
    "$RJ_EXECUTABLE" --profile mi350x --nproc-per-node 1 -- /bin/sh -c 'sleep 20'
    status=$?
    echo "after-${c}:${status}"
done
echo done
]=]
)

set(_loop_driver "${_loop_dir}/driver.py")
file(
    WRITE "${_loop_driver}"
    [=[
import os
import signal
import subprocess
import sys
import time

out = os.environ["RJ_GRID_OUT"]
runtime = os.environ["ROCJITSU_RUNTIME_DIR"]
script = os.environ["RJ_LOOP_SCRIPT"]

proc = subprocess.Popen(
    ["/usr/bin/env", "bash", script],
    stdout=subprocess.PIPE,
    stderr=subprocess.PIPE,
    text=True,
    env={**os.environ, "ROCJITSU_RUNTIME_DIR": runtime},
    preexec_fn=os.setsid,
)

first = proc.stdout.readline()
if first != "start-1\n":
    proc.kill()
    proc.wait(timeout=5)
    print(f"unexpected loop output before interrupt: {first!r}", file=sys.stderr)
    sys.exit(40)

time.sleep(0.5)
os.killpg(proc.pid, signal.SIGINT)
try:
    stdout, stderr = proc.communicate(timeout=10)
except subprocess.TimeoutExpired:
    proc.kill()
    stdout, stderr = proc.communicate(timeout=5)
    print("loop continued after SIGINT", file=sys.stderr)
    print(first + stdout, file=sys.stderr)
    print(stderr, file=sys.stderr)
    sys.exit(41)

combined = first + stdout
if proc.returncode != -signal.SIGINT:
    print(f"loop exited with {proc.returncode}, expected {-signal.SIGINT}", file=sys.stderr)
    print(combined, file=sys.stderr)
    print(stderr, file=sys.stderr)
    sys.exit(42)
if "start-2" in combined or "after-1:130" in combined:
    print("loop advanced after SIGINT", file=sys.stderr)
    print(combined, file=sys.stderr)
    sys.exit(43)
]=]
)

execute_process(
    COMMAND
        "${CMAKE_COMMAND}" -E env
        "ROCJITSU_RUNTIME_DIR=${TEST_RUNTIME_DIR}/interrupt-loop"
        "RJ_EXECUTABLE=${TEST_EXECUTABLE}" "RJ_GRID_OUT=${_loop_dir}"
        "RJ_LOOP_SCRIPT=${_loop_script}" "${PYTHON_EXECUTABLE}"
        "${_loop_driver}"
    RESULT_VARIABLE _loop_result
    OUTPUT_VARIABLE _loop_stdout
    ERROR_VARIABLE _loop_stderr
    TIMEOUT 25
)

if(NOT "${_loop_result}" STREQUAL "0")
    message(
        FATAL_ERROR
        "process-grid interrupt-loop test failed with ${_loop_result}\nstdout:\n${_loop_stdout}\nstderr:\n${_loop_stderr}"
    )
endif()

set(_subreaper_dir "${TEST_OUTPUT_DIR}/subreaper")
file(MAKE_DIRECTORY "${_subreaper_dir}")
set(_subreaper_driver "${_subreaper_dir}/driver.py")
file(
    WRITE "${_subreaper_driver}"
    [=[
import ctypes
import os
import signal
import subprocess
import sys
import time

PR_SET_CHILD_SUBREAPER = 36
if ctypes.CDLL(None).prctl(PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0) != 0:
    print("failed to become child subreaper", file=sys.stderr)
    sys.exit(2)

out = os.environ["RJ_GRID_OUT"]
runtime = os.environ["ROCJITSU_RUNTIME_DIR"]
launcher_out = open(os.path.join(out, "subreaper-launcher.out"), "w", encoding="utf-8")
launcher_err = open(os.path.join(out, "subreaper-launcher.err"), "w", encoding="utf-8")
cmd = [
    os.environ["RJ_EXECUTABLE"],
    "--profile",
    "mi350x",
    "--gpus-per-node",
    "2",
    "--num-nodes",
    "1",
    "--nproc-per-node",
    "2",
    "--env",
    f"RJ_GRID_OUT={out}",
    "--",
    "/bin/sh",
    os.environ["RJ_RANK_SCRIPT"],
]
proc = subprocess.Popen(
    cmd,
    stdout=launcher_out,
    stderr=launcher_err,
    env={**os.environ, "ROCJITSU_RUNTIME_DIR": runtime},
)

required = ["pid-0", "pid-1", "worker-0", "worker-1"]
for _ in range(100):
    if all(os.path.exists(os.path.join(out, name)) and os.path.getsize(os.path.join(out, name)) > 0 for name in required):
        break
    time.sleep(0.1)
else:
    proc.terminate()
    proc.wait(timeout=5)
    print("ranks did not start", file=sys.stderr)
    sys.exit(10)

os.kill(proc.pid, signal.SIGTERM)
try:
    status = proc.wait(timeout=12)
except subprocess.TimeoutExpired:
    proc.kill()
    proc.wait(timeout=5)
    print("launcher did not exit while workers were held by a non-reaping subreaper", file=sys.stderr)
    sys.exit(12)
finally:
    launcher_out.close()
    launcher_err.close()

while True:
    try:
        pid, _ = os.waitpid(-1, os.WNOHANG)
    except ChildProcessError:
        break
    if pid == 0:
        break

if status != -signal.SIGTERM:
    print(f"launcher exited with {status}, expected {-signal.SIGTERM}", file=sys.stderr)
    sys.exit(11)
]=]
)

execute_process(
    COMMAND
        "${CMAKE_COMMAND}" -E env
        "ROCJITSU_RUNTIME_DIR=${TEST_RUNTIME_DIR}/subreaper"
        "RJ_EXECUTABLE=${TEST_EXECUTABLE}" "RJ_GRID_OUT=${_subreaper_dir}"
        "RJ_RANK_SCRIPT=${_rank_script}" "${PYTHON_EXECUTABLE}"
        "${_subreaper_driver}"
    RESULT_VARIABLE _subreaper_result
    OUTPUT_VARIABLE _subreaper_stdout
    ERROR_VARIABLE _subreaper_stderr
    TIMEOUT 25
)

if(NOT "${_subreaper_result}" STREQUAL "0")
    message(
        FATAL_ERROR
        "process-grid subreaper signal test failed with ${_subreaper_result}\nstdout:\n${_subreaper_stdout}\nstderr:\n${_subreaper_stderr}"
    )
endif()

set(_notify_dir "${TEST_OUTPUT_DIR}/notify")
file(MAKE_DIRECTORY "${_notify_dir}")
set(_notify_rank_script "${_notify_dir}/rank.py")
file(
    WRITE "${_notify_rank_script}"
    [=[
import os
import signal
import sys
import time

out = os.environ["RJ_GRID_OUT"]
rank = os.environ["RANK"]
received = set()


def record(name, value):
    with open(os.path.join(out, name), "w", encoding="utf-8") as handle:
        handle.write(f"{value}\n")


def handle_notification(signum, _frame):
    received.add(signum)
    name = "usr1" if signum == signal.SIGUSR1 else "usr2"
    with open(os.path.join(out, f"{name}-{rank}"), "a", encoding="utf-8") as handle:
        handle.write(f"{signum}\n")


signal.signal(signal.SIGUSR1, handle_notification)
signal.signal(signal.SIGUSR2, handle_notification)
record(f"notify-ready-{rank}", os.getpid())

deadline = time.monotonic() + 10
while time.monotonic() < deadline:
    if signal.SIGUSR1 in received and signal.SIGUSR2 in received:
        record(f"notify-done-{rank}", os.getpid())
        sys.exit(0)
    time.sleep(0.05)

record(f"notify-timeout-{rank}", os.getpid())
sys.exit(72)
]=]
)

set(_notify_driver "${_notify_dir}/driver.py")
file(
    WRITE "${_notify_driver}"
    [=[
import os
import signal
import subprocess
import sys
import time

out = os.environ["RJ_GRID_OUT"]
runtime = os.environ["ROCJITSU_RUNTIME_DIR"]


def wait_for(name):
    path = os.path.join(out, name)
    for _ in range(100):
        if os.path.exists(path) and os.path.getsize(path) > 0:
            return True
        time.sleep(0.1)
    return False


launcher_out = open(os.path.join(out, "notify-launcher.out"), "w", encoding="utf-8")
launcher_err = open(os.path.join(out, "notify-launcher.err"), "w", encoding="utf-8")
cmd = [
    os.environ["RJ_EXECUTABLE"],
    "--profile",
    "mi350x",
    "--gpus-per-node",
    "2",
    "--num-nodes",
    "1",
    "--nproc-per-node",
    "2",
    "--env",
    f"RJ_GRID_OUT={out}",
    "--",
    os.environ["PYTHON_EXECUTABLE"],
    os.environ["RJ_RANK_SCRIPT"],
]
proc = subprocess.Popen(
    cmd,
    stdout=launcher_out,
    stderr=launcher_err,
    env={**os.environ, "ROCJITSU_RUNTIME_DIR": runtime},
)

try:
    if not wait_for("notify-ready-0") or not wait_for("notify-ready-1"):
        print("notification ranks did not install handlers", file=sys.stderr)
        sys.exit(20)

    os.kill(proc.pid, signal.SIGUSR1)
    time.sleep(0.2)
    os.kill(proc.pid, signal.SIGUSR2)
    try:
        status = proc.wait(timeout=12)
    except subprocess.TimeoutExpired:
        print("launcher did not finish after forwarded notifications", file=sys.stderr)
        proc.kill()
        proc.wait(timeout=5)
        sys.exit(21)

    if status != 0:
        print(f"launcher exited with {status}, expected 0", file=sys.stderr)
        sys.exit(22)

    missing = []
    for rank in (0, 1):
        for name in ("usr1", "usr2", "notify-done"):
            path = os.path.join(out, f"{name}-{rank}")
            if not os.path.exists(path) or os.path.getsize(path) == 0:
                missing.append(f"{name}-{rank}")
    if missing:
        print(f"missing notification records: {missing}", file=sys.stderr)
        sys.exit(23)
finally:
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
    launcher_out.close()
    launcher_err.close()
]=]
)

execute_process(
    COMMAND
        "${CMAKE_COMMAND}" -E env
        "ROCJITSU_RUNTIME_DIR=${TEST_RUNTIME_DIR}/notify"
        "RJ_EXECUTABLE=${TEST_EXECUTABLE}" "RJ_GRID_OUT=${_notify_dir}"
        "RJ_RANK_SCRIPT=${_notify_rank_script}"
        "PYTHON_EXECUTABLE=${PYTHON_EXECUTABLE}" "${PYTHON_EXECUTABLE}"
        "${_notify_driver}"
    RESULT_VARIABLE _notify_result
    OUTPUT_VARIABLE _notify_stdout
    ERROR_VARIABLE _notify_stderr
    TIMEOUT 25
)

if(NOT "${_notify_result}" STREQUAL "0")
    message(
        FATAL_ERROR
        "process-grid notification signal test failed with ${_notify_result}\nstdout:\n${_notify_stdout}\nstderr:\n${_notify_stderr}"
    )
endif()

set(_late_detach_dir "${TEST_OUTPUT_DIR}/late-detach")
file(MAKE_DIRECTORY "${_late_detach_dir}")
set(_late_detach_rank_script "${_late_detach_dir}/rank.py")
file(
    WRITE "${_late_detach_rank_script}"
    [=[
import os
import signal
import sys
import time

out = os.environ["RJ_GRID_OUT"]
rank = os.environ["RANK"]


def record(name, value):
    with open(os.path.join(out, name), "w", encoding="utf-8") as handle:
        handle.write(f"{value}\n")


if rank == "0":
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    parent = os.getpid()
    child = os.fork()
    if child == 0:
        worker_parent = os.getpid()
        worker = os.fork()
        if worker == 0:
            signal.signal(signal.SIGINT, signal.SIG_IGN)
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
            record("late-worker", os.getpid())
            while os.getppid() == worker_parent:
                time.sleep(0.05)
            record("late-adopted", os.getppid())
            for _ in range(100):
                if os.path.exists(os.path.join(out, "late-detach-now")):
                    break
                time.sleep(0.05)
            else:
                record("late-no-detach", os.getppid())
                sys.exit(71)
            os.setsid()
            record("late-detached", os.getpgrp())
            while True:
                time.sleep(1)
        os._exit(0)

    record("late-rank-0", parent)
    while True:
        time.sleep(1)

record("late-rank-1", os.getpid())
while True:
    time.sleep(1)
]=]
)

set(_late_detach_driver "${_late_detach_dir}/driver.py")
file(
    WRITE "${_late_detach_driver}"
    [=[
import os
import signal
import subprocess
import sys
import time

out = os.environ["RJ_GRID_OUT"]
runtime = os.environ["ROCJITSU_RUNTIME_DIR"]


def read_pid(path):
    try:
        with open(path, encoding="utf-8") as handle:
            return int(handle.read().strip())
    except (OSError, ValueError):
        return None


def wait_for(name):
    path = os.path.join(out, name)
    for _ in range(100):
        if os.path.exists(path) and os.path.getsize(path) > 0:
            return True
        time.sleep(0.1)
    return False


launcher_out = open(os.path.join(out, "late-launcher.out"), "w", encoding="utf-8")
launcher_err = open(os.path.join(out, "late-launcher.err"), "w", encoding="utf-8")
cmd = [
    os.environ["RJ_EXECUTABLE"],
    "--profile",
    "mi350x",
    "--gpus-per-node",
    "2",
    "--num-nodes",
    "1",
    "--nproc-per-node",
    "2",
    "--env",
    f"RJ_GRID_OUT={out}",
    "--",
    os.environ["PYTHON_EXECUTABLE"],
    os.environ["RJ_RANK_SCRIPT"],
]
proc = subprocess.Popen(
    cmd,
    stdout=launcher_out,
    stderr=launcher_err,
    env={**os.environ, "ROCJITSU_RUNTIME_DIR": runtime},
)

rank0_pid = None
rank1_pid = None
worker_pid = None
try:
    if not wait_for("late-worker") or not wait_for("late-adopted") or not wait_for("late-rank-0") or not wait_for("late-rank-1"):
        print("late-detach worker was not adopted before cancellation", file=sys.stderr)
        sys.exit(10)

    rank0_pid = read_pid(os.path.join(out, "late-rank-0"))
    rank1_pid = read_pid(os.path.join(out, "late-rank-1"))
    worker_pid = read_pid(os.path.join(out, "late-worker"))
    time.sleep(0.5)
    open(os.path.join(out, "late-detach-now"), "w", encoding="utf-8").close()
    if not wait_for("late-detached"):
        print("late-detach worker did not leave its original process group", file=sys.stderr)
        sys.exit(11)

    os.kill(proc.pid, signal.SIGTERM)
    try:
        status = proc.wait(timeout=12)
    except subprocess.TimeoutExpired:
        print("launcher did not exit after adopted worker changed sessions", file=sys.stderr)
        proc.kill()
        proc.wait(timeout=5)
        sys.exit(12)

    if status != -signal.SIGTERM:
        print(f"launcher exited with {status}, expected {-signal.SIGTERM}", file=sys.stderr)
        sys.exit(13)

    if worker_pid is not None:
        for _ in range(50):
            try:
                os.kill(worker_pid, 0)
            except ProcessLookupError:
                break
            time.sleep(0.1)
        else:
            print("late-detach worker survived launcher shutdown", file=sys.stderr)
            sys.exit(14)
finally:
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
    for pid in (worker_pid, rank0_pid, rank1_pid):
        if pid is not None:
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
    launcher_out.close()
    launcher_err.close()
]=]
)

execute_process(
    COMMAND
        "${CMAKE_COMMAND}" -E env
        "ROCJITSU_RUNTIME_DIR=${TEST_RUNTIME_DIR}/late-detach"
        "RJ_EXECUTABLE=${TEST_EXECUTABLE}" "RJ_GRID_OUT=${_late_detach_dir}"
        "RJ_RANK_SCRIPT=${_late_detach_rank_script}"
        "PYTHON_EXECUTABLE=${PYTHON_EXECUTABLE}" "${PYTHON_EXECUTABLE}"
        "${_late_detach_driver}"
    RESULT_VARIABLE _late_detach_result
    OUTPUT_VARIABLE _late_detach_stdout
    ERROR_VARIABLE _late_detach_stderr
    TIMEOUT 25
)

if(NOT "${_late_detach_result}" STREQUAL "0")
    message(
        FATAL_ERROR
        "process-grid late-detach signal test failed with ${_late_detach_result}\nstdout:\n${_late_detach_stdout}\nstderr:\n${_late_detach_stderr}"
    )
endif()
