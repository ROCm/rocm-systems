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
if(NOT DEFINED TEST_NPROC_FLAG)
    set(TEST_NPROC_FLAG "--nproc-per-node")
endif()

file(REMOVE_RECURSE "${TEST_OUTPUT_DIR}")
file(MAKE_DIRECTORY "${TEST_OUTPUT_DIR}")

set(_child_script
    [=[
case "$RANK/$LOCAL_RANK/$ROCJITSU_LOCAL_RANK/$ROCJITSU_NODE_RANK/$WORLD_SIZE/$MASTER_ADDR/$ROCJITSU_HEAD_ADDR/$NCCL_HOSTID" in
    0/0/0/0/4/127.0.0.1/127.0.0.1/rocjitsu-rank-0) ;;
    1/1/1/0/4/127.0.0.1/127.0.0.1/rocjitsu-rank-1) ;;
    2/0/0/1/4/127.0.0.1/127.0.0.1/rocjitsu-rank-2) ;;
    3/1/1/1/4/127.0.0.1/127.0.0.1/rocjitsu-rank-3) ;;
    *) exit 31 ;;
esac
if [ "$MASTER_PORT" != "$ROCJITSU_HEAD_PORT" ]; then
    exit 32
fi
case "$MASTER_PORT" in
    ""|*[!0-9]*) exit 33 ;;
    0) exit 34 ;;
esac
if [ "$NCCL_P2P_DISABLE/$NCCL_SHM_DISABLE/$NCCL_SOCKET_IFNAME" != "1/1/lo" ]; then
    exit 35
fi
printf "%s\n" "$RANK/$LOCAL_RANK/$ROCJITSU_LOCAL_RANK/$ROCJITSU_NODE_RANK/$WORLD_SIZE/$NCCL_HOSTID" > "$RJ_GRID_OUT/rank-$RANK"
printf "%s\n" "$MASTER_PORT" > "$RJ_GRID_OUT/port-$RANK"
]=]
)

execute_process(
    COMMAND
        "${CMAKE_COMMAND}" -E env --unset=NCCL_P2P_DISABLE
        --unset=NCCL_SHM_DISABLE --unset=NCCL_SOCKET_IFNAME
        "ROCJITSU_RUNTIME_DIR=${TEST_RUNTIME_DIR}" "${TEST_EXECUTABLE}"
        --profile mi350x --gpus-per-node 2 --num-nodes 2 "${TEST_NPROC_FLAG}" 2
        --env "RJ_GRID_OUT=${TEST_OUTPUT_DIR}" -- /bin/sh -c "${_child_script}"
    RESULT_VARIABLE _result
    OUTPUT_VARIABLE _stdout
    ERROR_VARIABLE _stderr
)
if(NOT _result EQUAL 0)
    message(
        FATAL_ERROR
        "process-grid launch failed with ${_result}\nstdout:\n${_stdout}\nstderr:\n${_stderr}"
    )
endif()

file(GLOB _rank_files LIST_DIRECTORIES false "${TEST_OUTPUT_DIR}/rank-*")
list(LENGTH _rank_files _rank_count)
if(NOT _rank_count EQUAL 4)
    message(
        FATAL_ERROR
        "expected 4 rank files, found ${_rank_count}\nstdout:\n${_stdout}\nstderr:\n${_stderr}"
    )
endif()

set(_shared_port "")
foreach(_rank RANGE 0 3)
    file(READ "${TEST_OUTPUT_DIR}/rank-${_rank}" _content)
    string(STRIP "${_content}" _content)
    if(_rank EQUAL 0)
        set(_expected "0/0/0/0/4/rocjitsu-rank-0")
    elseif(_rank EQUAL 1)
        set(_expected "1/1/1/0/4/rocjitsu-rank-1")
    elseif(_rank EQUAL 2)
        set(_expected "2/0/0/1/4/rocjitsu-rank-2")
    else()
        set(_expected "3/1/1/1/4/rocjitsu-rank-3")
    endif()
    if(NOT _content STREQUAL _expected)
        message(
            FATAL_ERROR
            "rank ${_rank} wrote ${_content}, expected ${_expected}"
        )
    endif()

    file(READ "${TEST_OUTPUT_DIR}/port-${_rank}" _port)
    string(STRIP "${_port}" _port)
    if(_port STREQUAL "" OR _port STREQUAL "0")
        message(
            FATAL_ERROR
            "rank ${_rank} wrote invalid rendezvous port '${_port}'"
        )
    endif()
    if(_shared_port STREQUAL "")
        set(_shared_port "${_port}")
    elseif(NOT _port STREQUAL _shared_port)
        message(
            FATAL_ERROR
            "rank ${_rank} wrote rendezvous port ${_port}, expected ${_shared_port}"
        )
    endif()
endforeach()

set(_helper_dir "${TEST_OUTPUT_DIR}/successful-helper")
file(MAKE_DIRECTORY "${_helper_dir}")
set(_helper_script
    [=[
case "$RANK" in
    0)
        printf "%s\n" "$RANK" > >(setsid /bin/sh -c 'sleep 0.9; cat > "$RJ_GRID_OUT/detached-helper-$RANK"')
        ;;
    1)
        printf "%s\n" "$RANK" > >(sleep 0.3; cat > "$RJ_GRID_OUT/helper-$RANK")
        ;;
esac
]=]
)
execute_process(
    COMMAND
        "${CMAKE_COMMAND}" -E env
        "ROCJITSU_RUNTIME_DIR=${TEST_RUNTIME_DIR}/successful-helper"
        "${TEST_EXECUTABLE}" --profile mi350x --gpus-per-node 2
        "${TEST_NPROC_FLAG}" 2 --env "RJ_GRID_OUT=${_helper_dir}" --
        /usr/bin/env bash -c "${_helper_script}"
    RESULT_VARIABLE _helper_result
    OUTPUT_VARIABLE _helper_stdout
    ERROR_VARIABLE _helper_stderr
    TIMEOUT 10
)
if(NOT _helper_result EQUAL 0)
    message(
        FATAL_ERROR
        "successful helper launch failed with ${_helper_result}\nstdout:\n${_helper_stdout}\nstderr:\n${_helper_stderr}"
    )
endif()
if(_helper_stderr MATCHES "successful-exit drain")
    message(
        FATAL_ERROR
        "successful helper launch warned before the helper drain expired\nstderr:\n${_helper_stderr}"
    )
endif()
set(_helper_file "${_helper_dir}/helper-1")
if(NOT EXISTS "${_helper_file}")
    message(
        FATAL_ERROR
        "ordinary helper did not finish after successful rank exit"
    )
endif()
file(READ "${_helper_file}" _helper_content)
string(STRIP "${_helper_content}" _helper_content)
if(NOT _helper_content STREQUAL "1")
    message(
        FATAL_ERROR
        "ordinary helper wrote '${_helper_content}', expected '1'"
    )
endif()
if(EXISTS "${_helper_dir}/helper-0")
    message(FATAL_ERROR "rank 0 unexpectedly wrote an ordinary helper file")
endif()

set(_detached_helper_file "${_helper_dir}/detached-helper-0")
if(NOT EXISTS "${_detached_helper_file}")
    message(
        FATAL_ERROR
        "detached helper did not finish after successful rank exit"
    )
endif()
file(READ "${_detached_helper_file}" _detached_helper_content)
string(STRIP "${_detached_helper_content}" _detached_helper_content)
if(NOT _detached_helper_content STREQUAL "0")
    message(
        FATAL_ERROR
        "detached helper wrote '${_detached_helper_content}', expected '0'"
    )
endif()
if(EXISTS "${_helper_dir}/detached-helper-1")
    message(FATAL_ERROR "rank 1 unexpectedly wrote a detached helper file")
endif()

set(_slow_helper_dir "${TEST_OUTPUT_DIR}/slow-successful-helper")
file(MAKE_DIRECTORY "${_slow_helper_dir}")
execute_process(
    COMMAND
        "${CMAKE_COMMAND}" -E env
        "ROCJITSU_RUNTIME_DIR=${TEST_RUNTIME_DIR}/slow-successful-helper"
        "${TEST_EXECUTABLE}" --profile mi350x --gpus-per-node 1
        "${TEST_NPROC_FLAG}" 1 --env "RJ_GRID_OUT=${_slow_helper_dir}" --
        /usr/bin/env bash -c
        "printf '%s\\n' \"$RANK\" > >(sleep 5; cat > \"$RJ_GRID_OUT/slow-helper-$RANK\")"
    RESULT_VARIABLE _slow_helper_result
    OUTPUT_VARIABLE _slow_helper_stdout
    ERROR_VARIABLE _slow_helper_stderr
    TIMEOUT 10
)
if(NOT _slow_helper_result EQUAL 0)
    message(
        FATAL_ERROR
        "slow successful helper launch failed with ${_slow_helper_result}\nstdout:\n${_slow_helper_stdout}\nstderr:\n${_slow_helper_stderr}"
    )
endif()
if(
    NOT _slow_helper_stderr
        MATCHES
        "rank 0 still has helper processes after 2s successful-exit drain"
)
    message(
        FATAL_ERROR
        "slow successful helper did not warn about timed-out drain\nstderr:\n${_slow_helper_stderr}"
    )
endif()
string(
    REGEX MATCHALL
    "rank 0 still has helper processes after 2s successful-exit drain"
    _slow_helper_warnings
    "${_slow_helper_stderr}"
)
list(LENGTH _slow_helper_warnings _slow_helper_warning_count)
if(NOT _slow_helper_warning_count EQUAL 1)
    message(
        FATAL_ERROR
        "slow successful helper emitted ${_slow_helper_warning_count} drain warnings, expected 1\nstderr:\n${_slow_helper_stderr}"
    )
endif()

set(_stdin_script "${TEST_OUTPUT_DIR}/stdin.sh")
file(
    WRITE "${_stdin_script}"
    [=[
#!/bin/sh
printf "grid-input\n" | "$RJ_EXECUTABLE" --profile mi350x --num-nodes 1 --nproc-per-node 1 -- /bin/cat
]=]
)

execute_process(
    COMMAND
        "${CMAKE_COMMAND}" -E env
        "ROCJITSU_RUNTIME_DIR=${TEST_RUNTIME_DIR}/stdin"
        "RJ_EXECUTABLE=${TEST_EXECUTABLE}" /bin/sh "${_stdin_script}"
    RESULT_VARIABLE _stdin_result
    OUTPUT_VARIABLE _stdin_stdout
    ERROR_VARIABLE _stdin_stderr
    TIMEOUT 15
)

if(NOT _stdin_result EQUAL 0 OR NOT _stdin_stdout STREQUAL "grid-input\n")
    message(
        FATAL_ERROR
        "one-rank process-grid stdin failed with ${_stdin_result}\nstdout:\n${_stdin_stdout}\nstderr:\n${_stdin_stderr}"
    )
endif()

set(_inherited_dir "${TEST_OUTPUT_DIR}/inherited-child")
file(MAKE_DIRECTORY "${_inherited_dir}")
set(_inherited_worker_script "${_inherited_dir}/gzip_worker.py")
file(
    WRITE "${_inherited_worker_script}"
    [=[
import gzip
import sys

with gzip.open(sys.argv[1], "wb") as output:
    output.write(sys.stdin.buffer.read())
]=]
)
set(_inherited_wrapper_script "${_inherited_dir}/gzip_wrapper.py")
file(
    WRITE "${_inherited_wrapper_script}"
    [=[
import os
import sys

line = bytearray()
while not line.endswith(b"\n"):
    chunk = os.read(0, 1)
    if not chunk:
        break
    line.extend(chunk)
name = line.decode("utf-8").strip()
if not name:
    sys.exit(70)

child = os.fork()
if child == 0:
    os.setsid()
    output = os.path.join(os.environ["RJ_GZIP_DIR"], f"{name}.gz")
    os.execvpe(
        os.environ["PYTHON_EXECUTABLE"],
        [
            os.environ["PYTHON_EXECUTABLE"],
            os.environ["RJ_GZIP_WORKER"],
            output,
        ],
        os.environ,
    )

os._exit(0)
]=]
)
set(_inherited_driver_script "${_inherited_dir}/driver.py")
file(
    WRITE "${_inherited_driver_script}"
    [=[
import os
import sys

read_fd, write_fd = os.pipe()
child = os.fork()
if child == 0:
    os.close(write_fd)
    os.dup2(read_fd, 0)
    os.close(read_fd)
    os.execvpe(
        os.environ["PYTHON_EXECUTABLE"],
        [
            os.environ["PYTHON_EXECUTABLE"],
            os.environ["RJ_GZIP_WRAPPER"],
        ],
        os.environ,
    )

os.close(read_fd)
os.dup2(write_fd, 1)
os.close(write_fd)
os.execvpe(
    os.environ["RJ_EXECUTABLE"],
    [
        os.environ["RJ_EXECUTABLE"],
        "--profile",
        "mi350x",
        "--num-nodes",
        "1",
        os.environ["RJ_NPROC_FLAG"],
        "1",
        "--",
        "/bin/sh",
        "-c",
        'printf "run\ndata\n"; sleep .4',
    ],
    os.environ,
)
]=]
)

set(_inherited_output "${_inherited_dir}/run.gz")
execute_process(
    COMMAND
        "${CMAKE_COMMAND}" -E env
        "ROCJITSU_RUNTIME_DIR=${TEST_RUNTIME_DIR}/inherited-child"
        "PYTHON_EXECUTABLE=${PYTHON_EXECUTABLE}"
        "RJ_EXECUTABLE=${TEST_EXECUTABLE}" "RJ_NPROC_FLAG=${TEST_NPROC_FLAG}"
        "RJ_GZIP_WORKER=${_inherited_worker_script}"
        "RJ_GZIP_WRAPPER=${_inherited_wrapper_script}"
        "RJ_GZIP_DIR=${_inherited_dir}" "${PYTHON_EXECUTABLE}"
        "${_inherited_driver_script}"
    RESULT_VARIABLE _inherited_result
    OUTPUT_VARIABLE _inherited_stdout
    ERROR_VARIABLE _inherited_stderr
    TIMEOUT 15
)
if(NOT _inherited_result EQUAL 0)
    message(
        FATAL_ERROR
        "process-grid inherited-child launch failed with ${_inherited_result}\nstdout:\n${_inherited_stdout}\nstderr:\n${_inherited_stderr}"
    )
endif()

set(_inherited_gzip_result 1)
set(_inherited_gzip_stdout "")
set(_inherited_gzip_stderr "")
foreach(_attempt RANGE 0 50)
    execute_process(
        COMMAND
            "${PYTHON_EXECUTABLE}" -c
            "import gzip, sys; sys.stdout.write(gzip.open(sys.argv[1], 'rb').read().decode())"
            "${_inherited_output}"
        RESULT_VARIABLE _inherited_gzip_result
        OUTPUT_VARIABLE _inherited_gzip_stdout
        ERROR_VARIABLE _inherited_gzip_stderr
    )
    if(_inherited_gzip_result EQUAL 0)
        break()
    endif()
    execute_process(COMMAND "${CMAKE_COMMAND}" -E sleep 0.1)
endforeach()
if(NOT _inherited_gzip_result EQUAL 0)
    message(
        FATAL_ERROR
        "inherited stdout worker did not write a gzip stream\nstderr:\n${_inherited_gzip_stderr}"
    )
endif()
if(NOT _inherited_gzip_stdout STREQUAL "data\n")
    message(
        FATAL_ERROR
        "inherited stdout worker wrote '${_inherited_gzip_stdout}', expected data line"
    )
endif()
