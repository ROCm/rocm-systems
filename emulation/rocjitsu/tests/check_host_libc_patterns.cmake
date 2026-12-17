# Copyright (c) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

set(TEST_ROOT "${CMAKE_CURRENT_BINARY_DIR}/host-libc-boundary-fixtures")
file(MAKE_DIRECTORY "${TEST_ROOT}/lib")

function(check_fixture name suffix valid content)
    set(source "${TEST_ROOT}/lib/${name}.${suffix}")
    file(WRITE "${source}" "${content}")
    execute_process(
        COMMAND
            "${CMAKE_COMMAND}" "-DROCJITSU_SOURCE_DIR=${TEST_ROOT}" -P
            "${CMAKE_CURRENT_LIST_DIR}/check_host_libc_calls.cmake"
        RESULT_VARIABLE status
        ERROR_VARIABLE diagnostic
    )
    file(REMOVE "${source}")
    if(valid AND NOT status EQUAL 0)
        message(FATAL_ERROR "${name} should pass: ${diagnostic}")
    elseif(NOT valid AND (status EQUAL 0 OR NOT diagnostic MATCHES "${name}"))
        message(
            FATAL_ERROR
            "${name} should identify the prohibited instruction: ${diagnostic}"
        )
    endif()
endfunction()

check_fixture(diagnostic cpp TRUE [=[void f() { puts("syscall failed"); }]=])
check_fixture(statement S FALSE [=[mov $1, %eax; syscall]=])
check_fixture(aarch64 S FALSE [=[svc #0]=])
check_fixture(inline_statement cpp FALSE [=[void f() { asm volatile("mov $1, %eax; syscall"); }]=])
check_fixture(inline_aarch64 cpp FALSE [=[void f() { asm volatile("mov x8, x0\n\t" "svc #0"); }]=]
)
