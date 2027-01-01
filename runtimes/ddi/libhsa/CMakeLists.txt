# Copyright (c) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

project(ROCmRuntimeHSA LANGUAGES C)

if(BUILD_TESTING)
    add_executable(hsa_smoke tests/abi/native_c_smoke.c)
    target_compile_features(hsa_smoke PRIVATE c_std_11)
    target_link_libraries(hsa_smoke PRIVATE rocm_runtime::hsa_shared)
    add_test(NAME hsa.smoke COMMAND hsa_smoke)
    set_tests_properties(hsa.smoke PROPERTIES LABELS "host;abi")
    if(WIN32)
        set_tests_properties(hsa.smoke PROPERTIES
            ENVIRONMENT_MODIFICATION "PATH=path_list_prepend:${_runtime_library_dir}")
    endif()

    if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
        add_executable(hsa_code_object_info tests/abi/code_object_info.c)
        target_compile_features(hsa_code_object_info PRIVATE c_std_11)
        target_link_libraries(hsa_code_object_info PRIVATE rocm_runtime::hsa_shared)
        file(GLOB _hsa_code_object_fixtures CONFIGURE_DEPENDS
            "${CMAKE_CURRENT_SOURCE_DIR}/src/image/transfer/*.hsaco"
            "${CMAKE_CURRENT_SOURCE_DIR}/src/memory/compute_copy/*.hsaco")
        add_test(NAME hsa.code_object_info
            COMMAND hsa_code_object_info ${_hsa_code_object_fixtures})
        set_tests_properties(hsa.code_object_info PROPERTIES
            LABELS "host;abi" SKIP_RETURN_CODE 77 TIMEOUT 30
            ENVIRONMENT "ROCR_VISIBLE_DEVICES="
            ENVIRONMENT_MODIFICATION "HSA_TOOLS_LIB=unset:")
        add_executable(hsa_loader_extensions tests/abi/loader_extensions.c)
        target_compile_features(hsa_loader_extensions PRIVATE c_std_11)
        target_link_libraries(hsa_loader_extensions PRIVATE rocm_runtime::hsa_shared)
        add_test(NAME hsa.loader_extensions COMMAND hsa_loader_extensions)
        set_tests_properties(hsa.loader_extensions PROPERTIES
            LABELS "host;abi" SKIP_RETURN_CODE 77 TIMEOUT 30
            ENVIRONMENT "ROCR_VISIBLE_DEVICES="
            ENVIRONMENT_MODIFICATION "HSA_TOOLS_LIB=unset:")
        foreach(probe IN ITEMS cpu_signals discovery signal_lifetimes signal_atomic memory_contracts queue_contracts)
            add_executable(hsa_${probe} tests/abi/${probe}.c)
            target_compile_features(hsa_${probe} PRIVATE c_std_11)
            target_link_libraries(hsa_${probe} PRIVATE rocm_runtime::hsa_shared)
            add_test(NAME hsa.${probe} COMMAND hsa_${probe})
            set_tests_properties(hsa.${probe} PROPERTIES
                LABELS "host;abi" SKIP_RETURN_CODE 77 TIMEOUT 30
                ENVIRONMENT "ROCR_VISIBLE_DEVICES="
                ENVIRONMENT_MODIFICATION "HSA_TOOLS_LIB=unset:")
        endforeach()
        add_executable(hsa_callback_shutdown tests/gpu/callback_shutdown_smoke.c)
        target_compile_features(hsa_callback_shutdown PRIVATE c_std_11)
        target_link_libraries(hsa_callback_shutdown PRIVATE rocm_runtime::hsa_shared)
        add_test(NAME hsa.callback_shutdown COMMAND hsa_callback_shutdown)
        set_tests_properties(hsa.callback_shutdown PROPERTIES
            LABELS "host;abi" SKIP_RETURN_CODE 77 TIMEOUT 30
            ENVIRONMENT "ROCR_VISIBLE_DEVICES="
            ENVIRONMENT_MODIFICATION "HSA_TOOLS_LIB=unset:")
        add_test(NAME hsa.profiler_publication
            COMMAND "${Python3_EXECUTABLE}"
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/abi/check_profiler.py"
                "$<TARGET_FILE:runtime_shared_image>" --cxx "${CMAKE_CXX_COMPILER}")
        set_tests_properties(hsa.profiler_publication PROPERTIES
            LABELS "host;abi" SKIP_RETURN_CODE 77 TIMEOUT 60)
        add_executable(hsa_fork_smoke tests/abi/fork_smoke.c)
        target_compile_features(hsa_fork_smoke PRIVATE c_std_11)
        target_link_libraries(hsa_fork_smoke PRIVATE rocm_runtime::hsa_shared)
        add_test(NAME hsa.fork_smoke COMMAND hsa_fork_smoke)
        set_tests_properties(
            hsa.fork_smoke
            PROPERTIES
                LABELS "host;abi"
                SKIP_RETURN_CODE 77
                ENVIRONMENT "ROCR_VISIBLE_DEVICES="
                ENVIRONMENT_MODIFICATION "HSA_TOOLS_LIB=unset:"
        )

        if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|aarch64|arm64)$")
            add_library(hsa_fork_tool MODULE tests/abi/fork_tool.cpp)
            target_compile_features(hsa_fork_tool PRIVATE cxx_std_17)
            target_link_libraries(hsa_fork_tool PRIVATE rocm_runtime::runtime_headers)
            # The HSA tool list needs a stable ASCII filename for this fixture.
            string(TOUPPER "${CMAKE_BUILD_TYPE}" fork_tool_config)
            set_target_properties(hsa_fork_tool PROPERTIES
                PREFIX "lib" SUFFIX ".so" "${fork_tool_config}_POSTFIX" ""
            )
            add_dependencies(hsa_fork_smoke hsa_fork_tool)
            add_test(NAME hsa.fork_tool_smoke COMMAND hsa_fork_smoke tool)
            set_tests_properties(
                hsa.fork_tool_smoke
                PROPERTIES
                    LABELS "host;abi"
                    SKIP_RETURN_CODE 77
                    WORKING_DIRECTORY "$<TARGET_FILE_DIR:hsa_fork_tool>"
                    ENVIRONMENT "ROCR_VISIBLE_DEVICES=;HSA_TOOLS_ROCPROFILER_V1_TOOLS=1;HSA_TOOLS_LIB=./$<TARGET_FILE_NAME:hsa_fork_tool>"
            )
        endif()
    endif()
endif()
