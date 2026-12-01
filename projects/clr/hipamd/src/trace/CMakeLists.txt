# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

# rocm_hip API events (HIP_ENABLE_ROCM_TRACE): the generated TraceLogging probes and their
# installation, compiled into amdhip64. See README.md.

# The ROCm trace contract headers (shared/rocm-trace), in this repository: CLR_ROCM_TRACE_DIR
# is set in rocm_trace_hip_codegen.cmake, which every build includes.
if(NOT TARGET rocm::trace)
    if(NOT EXISTS "${CLR_ROCM_TRACE_DIR}/CMakeLists.txt")
        message(
            FATAL_ERROR
            "rocm-trace not found at ${CLR_ROCM_TRACE_DIR}. Set CLR_ROCM_TRACE_DIR "
            "when building CLR outside the rocm-systems tree."
        )
    endif()
    add_subdirectory(
        ${CLR_ROCM_TRACE_DIR}
        ${CMAKE_CURRENT_BINARY_DIR}/rocm-trace
    )
endif()

# TraceLogging: in the Windows SDK; on Linux, the LTTng flavour of microsoft/tracelogging, whose
# CMake package brings liblttng-ust (microsoft/tracelogging d8e68c94 or later: earlier packages
# do not install the find modules their config needs). A tracelogging::tracelogging target
# already defined in this build (one built in-tree) is used as is; otherwise the installed
# package is found.
if(WIN32)
    target_link_libraries(amdhip64 PRIVATE advapi32)
else()
    if(NOT TARGET tracelogging::tracelogging)
        find_package(tracelogging CONFIG REQUIRED)
    endif()
    target_link_libraries(amdhip64 PRIVATE tracelogging::tracelogging)
endif()

target_sources(
    amdhip64
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/hip_trace.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/hip_trace_probes.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/hip_copy_trace.cpp
)

# The probe schema, generated with the probes: every rocm_hip event field with its C type, enum
# names and capture rule, for tools that read the trace (shared/rocm-trace/scripts/README.md).
# Installed with the runtime it describes.
install(
    FILES ${CMAKE_CURRENT_SOURCE_DIR}/hip_trace_probes.json
    DESTINATION ${CMAKE_INSTALL_DATADIR}/rocm-trace
    RENAME rocm_hip.json
    COMPONENT binary
)
target_include_directories(amdhip64 PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(amdhip64 PRIVATE rocm::trace)
target_compile_definitions(amdhip64 PRIVATE HIP_ROCM_TRACE=1)

# Regenerating the probes and checking them: rocm_trace_hip_codegen.cmake.
