# Copyright (c) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

project(ROCmRuntimeAMDF VERSION 0.1 LANGUAGES C)

runtime_rust_library(runtime_amdf_static
  PACKAGE libamdf LIBRARY amdf TYPE STATIC OUTPUT_NAME amdf
)
add_library(rocm_runtime::amdf_static ALIAS runtime_amdf_static)
target_link_libraries(
    runtime_amdf_static
    INTERFACE rocm_runtime::runtime_headers
)

if(BUILD_TESTING)
    add_executable(amdf_smoke_static tests/abi/native_c_smoke.c)
    target_compile_features(amdf_smoke_static PRIVATE c_std_11)
    target_link_libraries(
        amdf_smoke_static PRIVATE rocm_runtime::amdf_static
    )
    add_test(NAME amdf.smoke.static COMMAND amdf_smoke_static)
    set_tests_properties(amdf.smoke.static PROPERTIES LABELS "host;abi")
    add_executable(amdf_layout tests/abi/amdf_layout.c)
    target_compile_features(amdf_layout PRIVATE c_std_11)
    set(layout_input --c-probe "$<TARGET_FILE:amdf_layout>")
    set(ROCM_RUNTIMES_HRX_SYSTEM "" CACHE PATH
        "Optional HRX System checkout for AMDF header and ABI verification")
    if(ROCM_RUNTIMES_HRX_SYSTEM)
        target_include_directories(
            amdf_layout PRIVATE "${ROCM_RUNTIMES_HRX_SYSTEM}/libamdf/include"
        )
        list(APPEND layout_input --hrx-system "${ROCM_RUNTIMES_HRX_SYSTEM}")
    else()
        target_link_libraries(amdf_layout PRIVATE rocm_runtime::runtime_headers)
    endif()
    add_test(
        NAME amdf.layout
        COMMAND "${CMAKE_COMMAND}" -E env ${_runtime_rust_environment} --
            "${Python3_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/abi/check_layout.py"
            --work-dir "${CMAKE_CURRENT_BINARY_DIR}"
            --rustc-cwd "${_runtime_source_dir}" ${layout_input}
    )
    set_tests_properties(amdf.layout PROPERTIES
        LABELS "host;abi"
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    )
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
        foreach(kind IN ITEMS memory queue)
            add_executable(amdf_smoke_${kind} tests/abi/native_${kind}_smoke.c)
            target_compile_features(amdf_smoke_${kind} PRIVATE c_std_11)
            target_link_libraries(amdf_smoke_${kind} PRIVATE rocm_runtime::amdf_shared)
            add_test(NAME amdf.smoke.${kind} COMMAND amdf_smoke_${kind})
            set_tests_properties(amdf.smoke.${kind} PROPERTIES LABELS "host;abi")
        endforeach()
        target_compile_definitions(amdf_smoke_memory PRIVATE ROCDDI_TEST_SHARED_HSA)
    endif()
endif()
