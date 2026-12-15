#
#
#
cmake_minimum_required(VERSION 3.24 FATAL_ERROR)

if(NOT CMAKE_HIP_COMPILER)
    find_program(
        amdclangpp_EXECUTABLE
        NAMES amdclang++
        HINTS ${ROCM_PATH} ENV ROCM_PATH /opt/rocm
        PATHS ${ROCM_PATH} ENV ROCM_PATH /opt/rocm
        PATH_SUFFIXES bin llvm/bin NO_CACHE)
    mark_as_advanced(amdclangpp_EXECUTABLE)

    if(amdclangpp_EXECUTABLE)
        set(CMAKE_HIP_COMPILER "${amdclangpp_EXECUTABLE}")
    endif()
endif()

project(rocprofiler-sdk-samples-pc-sampling-integration-test LANGUAGES CXX HIP)

foreach(_TYPE DEBUG MINSIZEREL RELEASE RELWITHDEBINFO)
    if("${CMAKE_HIP_FLAGS_${_TYPE}}" STREQUAL "")
        set(CMAKE_HIP_FLAGS_${_TYPE} "${CMAKE_CXX_FLAGS_${_TYPE}}")
    endif()
endforeach()

find_package(rocprofiler-sdk REQUIRED)
find_package(
    amd_comgr
    REQUIRED
    CONFIG
    HINTS
    ${rocm_version_DIR}
    ${ROCM_PATH}
    PATHS
    ${rocm_version_DIR}
    ${ROCM_PATH})

add_library(pc-sampling-integration-test-client SHARED)
target_sources(
    pc-sampling-integration-test-client
    PRIVATE address_translation.cpp
            address_translation.hpp
            client.cpp
            client.hpp
            cid_retirement.cpp
            cid_retirement.hpp
            codeobj.cpp
            codeobj.hpp
            external_cid.cpp
            external_cid.hpp
            kernel_tracing.cpp
            kernel_tracing.hpp
            pcs.hpp
            pcs.cpp
            utils.hpp
            utils.cpp)
target_link_libraries(
    pc-sampling-integration-test-client
    PRIVATE rocprofiler-sdk::rocprofiler-sdk rocprofiler-sdk::tests-build-flags
            rocprofiler-sdk::tests-common-library amd_comgr)

set_source_files_properties(main.cpp PROPERTIES LANGUAGE HIP)
find_package(Threads REQUIRED)

add_executable(pc-sampling-integration-test)
target_sources(pc-sampling-integration-test PRIVATE main.cpp)
target_link_libraries(
    pc-sampling-integration-test
    PRIVATE pc-sampling-integration-test-client Threads::Threads
            rocprofiler-sdk::tests-build-flags)

# Check if PC sampling is disabled and whether we should disable the test
rocprofiler_sdk_pc_sampling_disabled(IS_PC_SAMPLING_DISABLED)

rocprofiler_add_integration_execute_test(
    pc-sampling-integration-test
    COMMAND $<TARGET_FILE:pc-sampling-integration-test>
    DEPENDS pc-sampling-integration-test-client
    TIMEOUT 45
    LABELS "integration-tests;pc-sampling"
    PRELOAD "${ROCPROFILER_MEMCHECK_PRELOAD_ENV_VALUE}"
    ENVIRONMENT "ROCPROFILER_PC_SAMPLING_BETA_ENABLED=on"
    SKIP_REGULAR_EXPRESSION "PC sampling unavailable"
    DISABLED "${IS_PC_SAMPLING_DISABLED}")

set_source_files_properties(late_configuration.cpp PROPERTIES LANGUAGE HIP)
add_executable(pc-sampling-late-configuration late_configuration.cpp)
target_link_libraries(
    pc-sampling-late-configuration
    PRIVATE rocprofiler-sdk::rocprofiler-sdk rocprofiler-sdk::tests-build-flags
            Threads::Threads)

# Only the first, pre-sampling dispatch may register for signal-less completion.
# On systems without dispatch-log support, all five dispatches use signals.
foreach(_signal_less 0 1)
    rocprofiler_add_integration_execute_test(
        pc-sampling-late-configuration-signal-less-${_signal_less}
        TARGET pc-sampling-late-configuration
        TIMEOUT 45
        LABELS "integration-tests;pc-sampling"
        PRELOAD "${ROCPROFILER_MEMCHECK_PRELOAD_ENV_VALUE}"
        ENVIRONMENT "ROCPROFILER_PC_SAMPLING_BETA_ENABLED=on"
                    "ROCPROFILER_QUEUE_INTERPOSITION=1"
                    "ROCPROFILER_KFD_DISPATCH_LOG_SIGNAL_LESS=${_signal_less}"
        FAIL_REGULAR_EXPRESSION
            "${ROCPROFILER_DEFAULT_FAIL_REGEX}|signal-less summary: registered=([2-9]|[1-9][0-9]+)"
        SKIP_REGULAR_EXPRESSION "PC sampling unavailable"
        DISABLED "${IS_PC_SAMPLING_DISABLED}")
endforeach()
