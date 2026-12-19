# Copyright (c) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

if(NOT IS_DIRECTORY "${ROCJITSU_SOURCE_DIR}/lib")
    message(FATAL_ERROR "ROCJITSU_SOURCE_DIR must name a rocjitsu source tree")
endif()
file(REAL_PATH "${ROCJITSU_SOURCE_DIR}" ROCJITSU_SOURCE_DIR)

# Check the owned sources, including launcher and test code. Test filters and
# wait-state observations use operation numbers without invoking them.
set(ENTRY "(__)?syscall")
set(CALL "(^|[^a-zA-Z0-9_])${ENTRY}[ \t\r\n]*\\(")
set(REFERENCE "(\\.|->|::|&|\\*|=)[ \t\r\n]*${ENTRY}([^a-zA-Z0-9_]|$)")
set(SYMBOL "[\"']${ENTRY}[\"']")
# Limit instruction checks in C and C++ to the template strings of inline asm.
set(QUALIFIER "(volatile|__volatile__|inline|goto)")
set(ASM_PREFIX
    "(^|[^a-zA-Z0-9_])(__asm__|__asm|asm)[ \t\r\n]*(${QUALIFIER}[ \t\r\n]*)*\\([ \t\r\n]*"
)
set(STRING_LITERAL [=["([^"\\]|\\.)*"]=])
set(ASM_TEMPLATE "${ASM_PREFIX}(${STRING_LITERAL}[ \t\r\n]*)+")
set(SPACE "([ \t]|\\\\t)")
set(INSTRUCTION
    "(^|[;\n]|\\\\n)${SPACE}*(syscall|svc${SPACE}+#?(0|0x0))([ \t\r\n;\\\\/]|$)"
)
foreach(
    DIRECTORY
    lib
    tools
    scripts
    tests
    python
    fuzz
    demos
)
    file(GLOB_RECURSE SOURCES "${ROCJITSU_SOURCE_DIR}/${DIRECTORY}/*")
    foreach(SOURCE IN LISTS SOURCES)
        if(NOT SOURCE MATCHES "\\.(c|cc|cpp|cxx|h|hh|hpp|inc|hip|py|s|S)$")
            continue()
        endif()
        file(READ "${SOURCE}" CONTENT)
        string(FIND "${CONTENT}" "syscall" SYSCALL_POS)
        string(FIND "${CONTENT}" "svc" SVC_POS)
        if(SYSCALL_POS LESS 0 AND SVC_POS LESS 0)
            continue()
        endif()
        if(
            SOURCE
                STREQUAL
                "${ROCJITSU_SOURCE_DIR}/lib/rocjitsu/src/rocjitsu/kmd/linux/interposer.cpp"
        )
            # Pre-init mapping and creat must also work while another thread
            # holds the loader lock. These bootstrap calls cannot dlsym.
            foreach(
                BOOTSTRAP
                IN
                ITEMS
                    "::syscall(SYS_mmap, addr, length, prot, flags, fd, offset)"
                    "::syscall(SYS_munmap, addr, length)"
                    "::syscall(SYS_mremap, old_address, old_size, new_size, flags, new_address)"
                    "::syscall(SYS_openat, AT_FDCWD, path, flags, mode)"
            )
                string(REPLACE "${BOOTSTRAP}" "" CONTENT "${CONTENT}")
            endforeach()
        elseif(
            SOURCE
                STREQUAL
                "${ROCJITSU_SOURCE_DIR}/lib/rocjitsu/src/rocjitsu/kmd/linux/private_kfd_fd.h"
        )
            # These kernel operations have no equivalent on older libc.
            string(
                REPLACE
                "::syscall(SYS_close_range, low, high, unshare_files)"
                ""
                CONTENT
                "${CONTENT}"
            )
            string(
                REPLACE
                "syscall(SYS_statmount, &req, mount, sizeof(mount), 1U /* STATMOUNT_BY_FD */)"
                ""
                CONTENT
                "${CONTENT}"
            )
        elseif(
            SOURCE
                STREQUAL
                "${ROCJITSU_SOURCE_DIR}/tests/vm_embedding_api_test.cpp"
        )
            # Linux exposes no libc binding for installing a notification listener.
            string(
                REGEX REPLACE
                "syscall\\(SYS_seccomp, SECCOMP_SET_MODE_FILTER,[ \t\r\n]*SECCOMP_FILTER_FLAG_NEW_LISTENER, &program\\)"
                ""
                CONTENT
                "${CONTENT}"
            )
        endif()
        if(
            CONTENT MATCHES "${CALL}"
            OR CONTENT MATCHES "${REFERENCE}"
            OR CONTENT MATCHES "${SYMBOL}"
        )
            message(FATAL_ERROR "Use the named libc operation in ${SOURCE}")
        endif()
        if(SOURCE MATCHES "\\.[sS]$")
            set(ASSEMBLY "${CONTENT}")
        else()
            string(REGEX MATCHALL "${ASM_TEMPLATE}" ASSEMBLY "${CONTENT}")
            # The separators between template strings are not assembler input.
            string(REGEX REPLACE "\"[ \t\r\n]*\"" "" ASSEMBLY "${ASSEMBLY}")
            string(REGEX REPLACE "${ASM_PREFIX}\"" "\n" ASSEMBLY "${ASSEMBLY}")
            string(REPLACE "\"" "\n" ASSEMBLY "${ASSEMBLY}")
        endif()
        if(ASSEMBLY MATCHES "${INSTRUCTION}")
            message(FATAL_ERROR "Use the named libc operation in ${SOURCE}")
        endif()
    endforeach()
endforeach()
