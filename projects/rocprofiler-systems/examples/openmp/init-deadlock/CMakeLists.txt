# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# Minimal OpenMP program whose DT_INIT_ARRAY constructor calls an
# OpenMP function before main().  Used to verify that the LD_PRELOAD shim does
# not deadlock when ompt_start_tool() is called with the OpenMP init lock held.

check_rocprofsys_disable_examples("openmp-init-deadlock" _OPENMP_INIT_DEADLOCK_DISABLED)
if(_OPENMP_INIT_DEADLOCK_DISABLED)
    return()
endif()

include(${CMAKE_CURRENT_LIST_DIR}/../openmp-helper.cmake)

add_executable(openmp-init-deadlock init-deadlock.cpp)
target_link_libraries(openmp-init-deadlock PRIVATE openmp-common)

rocprofiler_systems_custom_compilation(
    COMPILER ${amdclangpp_EXECUTABLE}
    TARGET openmp-init-deadlock
)

if(ROCPROFSYS_INSTALL_EXAMPLES AND TARGET openmp-init-deadlock)
    install(
        TARGETS openmp-init-deadlock
        DESTINATION ${CMAKE_INSTALL_DATAROOTDIR}/rocprofiler-systems/examples
        COMPONENT rocprofiler-systems-examples
    )
endif()
