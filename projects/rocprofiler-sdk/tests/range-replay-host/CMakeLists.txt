#
# Host range replay (sigsetjmp / siglongjmp) integration tests.
#
# main.cpp runs a time-stepping solver inside one range opened with the host-begin
# protocol: per step an FFT / spectral filter / inverse FFT, a stencil, Jacobi sweeps, a
# device-to-device copy, a memset, a device-to-host residual the host reduces, and a
# host-computed boundary row copied back for the next step, on two streams joined by
# events. Re-submitting dispatch packets cannot reproduce any of that; host replay re-runs the host code
# for every pass from the restored entry state. The application checks that every pass
# ends in the same device and host state and that registered host state was rewound; the
# tool checks the range's CLOSE status, the PASS sequence, the divergence count, and the
# exact number of counter records (with an optional local stop).
#
cmake_minimum_required(VERSION 3.21.0 FATAL_ERROR)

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

project(rocprofiler-sdk-tests-range-replay-host LANGUAGES CXX HIP)

foreach(_TYPE DEBUG MINSIZEREL RELEASE RELWITHDEBINFO)
    if("${CMAKE_HIP_FLAGS_${_TYPE}}" STREQUAL "")
        set(CMAKE_HIP_FLAGS_${_TYPE} "${CMAKE_CXX_FLAGS_${_TYPE}}")
    endif()
endforeach()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_HIP_STANDARD 17)
set(CMAKE_HIP_EXTENSIONS OFF)
set(CMAKE_HIP_STANDARD_REQUIRED ON)

find_package(rocprofiler-sdk REQUIRED COMPONENTS headers shared-library)
find_package(rocprofiler-sdk-roctx REQUIRED)
find_package(Threads REQUIRED)

add_library(range-replay-host-timestep-client SHARED)
target_sources(range-replay-host-timestep-client PRIVATE client.cpp range.hpp)
target_include_directories(range-replay-host-timestep-client
                           PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(
    range-replay-host-timestep-client PRIVATE rocprofiler-sdk::rocprofiler-sdk
                                              rocprofiler-sdk::tests-build-flags)

# The application opens the range with ROCPROFILER_REPLAY_RANGE_BEGIN / _END, the same
# macros a user writes. It does not link librocprofiler-sdk: that link makes the first
# kernel launch fail on gfx942. The preloaded tool brings the SDK in, and the link leaves
# the API references unresolved so that library satisfies them.
set_source_files_properties(main.cpp PROPERTIES LANGUAGE HIP)
add_executable(range-replay-host-timestep-testapp)
target_sources(range-replay-host-timestep-testapp PRIVATE main.cpp range.hpp)
target_include_directories(range-replay-host-timestep-testapp
                           PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(
    range-replay-host-timestep-testapp
    PRIVATE rocprofiler-sdk::rocprofiler-sdk-headers rocprofiler-sdk::tests-build-flags
            Threads::Threads)
target_link_options(range-replay-host-timestep-testapp PRIVATE
                    "LINKER:--unresolved-symbols=ignore-in-object-files")
add_dependencies(range-replay-host-timestep-testapp range-replay-host-timestep-client)

if(ROCPROFILER_MEMCHECK_PRELOAD_ENV_VALUE)
    set(PRELOAD_ENV
        "${ROCPROFILER_MEMCHECK_PRELOAD_ENV_VALUE}:$<TARGET_FILE:range-replay-host-timestep-client>"
        )
else()
    set(PRELOAD_ENV "$<TARGET_FILE:range-replay-host-timestep-client>")
endif()

function(add_rr_host_test NAME)
    cmake_parse_arguments(arg "" "" "ENVIRONMENT" ${ARGN})
    rocprofiler_add_integration_execute_test(
        ${NAME}
        COMMAND $<TARGET_FILE:range-replay-host-timestep-testapp>
        DEPENDS range-replay-host-timestep-client
        TIMEOUT 180
        LABELS "integration-tests;range-replay"
        PRELOAD "${PRELOAD_ENV}"
        ENVIRONMENT "ROCPROFILER_RANGE_REPLAY_VERIFY=1" ${arg_ENVIRONMENT}
        PASS_REGULAR_EXPRESSION "\\[rr-host\\] PASS"
        FAIL_REGULAR_EXPRESSION
            "\\[rr-host\\] FAIL|\\[rr-host\\] error|\\[app\\] FAIL|${ROCPROFILER_DEFAULT_FAIL_REGEX}"
        )
endfunction()

# The time-stepping range, four passes, counters on every pass.
add_rr_host_test(test-range-replay-host-timestep ENVIRONMENT
                 "RR_HOST_PASSES=4;RR_HOST_EXPECT_PASSES=4")

# The same with a HIP graph launched inside every time step.
add_rr_host_test(test-range-replay-host-timestep-graph ENVIRONMENT
                 "RR_HOST_PASSES=4;RR_HOST_EXPECT_PASSES=4;RR_HOST_GRAPH=1")

# The same with a scratch buffer allocated and freed inside every time step.
add_rr_host_test(test-range-replay-host-timestep-scratch-alloc ENVIRONMENT
                 "RR_HOST_PASSES=4;RR_HOST_EXPECT_PASSES=4;RR_HOST_SCRATCH=1")

# Open-ended pass count, stopped by replay_continue_cb after five passes.
add_rr_host_test(test-range-replay-host-continue-cb ENVIRONMENT
                 "RR_HOST_PASSES=5;RR_HOST_EXPECT_PASSES=5;RR_HOST_CONTINUE=1")

# Counters locally stopped on replayed pass 2: passes 0 and 1 collect.
add_rr_host_test(test-range-replay-host-local-stop ENVIRONMENT
                 "RR_HOST_PASSES=4;RR_HOST_EXPECT_PASSES=4;RR_HOST_STOP_PASS=2")

# Host replay requested, but the application did not arm the jump buffer: declined, runs
# once.
add_rr_host_test(
    test-range-replay-host-unarmed-declines
    ENVIRONMENT
    "RR_HOST_TOOL_MODE=host-unarmed;RR_HOST_APP_ARM=0;RR_HOST_PASSES=4;RR_HOST_EXPECT_PASSES=1"
    )

#
# Fence timeout: fence_timeout.cpp opens a host range while a kernel on another stream
# spins, so the fence at begin gives up after
# ROCPROFILER_RANGE_REPLAY_HOST_FENCE_TIMEOUT_MS and the range declines with FENCE_TIMEOUT
# and runs once. Its body releases the kernel, and a second range opened after that
# replays. The tool checks both CLOSE statuses and pass counts; the application checks how
# long begin waited and every pass's result.
#
add_library(range-replay-host-fence-timeout-client SHARED)
target_sources(range-replay-host-fence-timeout-client PRIVATE fence_timeout_client.cpp
                                                              fence_timeout.hpp)
target_include_directories(range-replay-host-fence-timeout-client
                           PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(
    range-replay-host-fence-timeout-client PRIVATE rocprofiler-sdk::rocprofiler-sdk
                                                   rocprofiler-sdk::tests-build-flags)

set_source_files_properties(fence_timeout.cpp PROPERTIES LANGUAGE HIP)
add_executable(range-replay-host-fence-timeout-testapp)
target_sources(range-replay-host-fence-timeout-testapp PRIVATE fence_timeout.cpp
                                                               fence_timeout.hpp)
target_include_directories(range-replay-host-fence-timeout-testapp
                           PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(
    range-replay-host-fence-timeout-testapp
    PRIVATE rocprofiler-sdk::rocprofiler-sdk-headers rocprofiler-sdk::tests-build-flags
            Threads::Threads ${CMAKE_DL_LIBS})
add_dependencies(range-replay-host-fence-timeout-testapp
                 range-replay-host-fence-timeout-client)

if(ROCPROFILER_MEMCHECK_PRELOAD_ENV_VALUE)
    set(FENCE_TIMEOUT_PRELOAD_ENV
        "${ROCPROFILER_MEMCHECK_PRELOAD_ENV_VALUE}:$<TARGET_FILE:range-replay-host-fence-timeout-client>"
        )
else()
    set(FENCE_TIMEOUT_PRELOAD_ENV "$<TARGET_FILE:range-replay-host-fence-timeout-client>")
endif()

# A 1 s fence timeout: the blocked range declines after about a second. The spinner gives
# up by itself after 20 s, so a fence that does not time out fails well within TIMEOUT.
rocprofiler_add_integration_execute_test(
    test-range-replay-host-fence-timeout
    COMMAND $<TARGET_FILE:range-replay-host-fence-timeout-testapp>
    DEPENDS range-replay-host-fence-timeout-client
    TIMEOUT 60
    LABELS "integration-tests;range-replay"
    PRELOAD "${FENCE_TIMEOUT_PRELOAD_ENV}"
    ENVIRONMENT "ROCPROFILER_RANGE_REPLAY_VERIFY=1"
                "ROCPROFILER_RANGE_REPLAY_HOST_FENCE_TIMEOUT_MS=1000"
    PASS_REGULAR_EXPRESSION "\\[rr-fence\\] PASS"
    FAIL_REGULAR_EXPRESSION
        "\\[rr-fence\\] FAIL|\\[rr-fence\\] error|\\[app\\] FAIL|${ROCPROFILER_DEFAULT_FAIL_REGEX}"
    )

#
# Function-based ROCTx host range replay correctness tests: GPU kernel chain +
# roctxTrackHostMemory + nested replayable & disabled ranges + ROCTX_DISABLE_RANGE_REPLAY
# negative test + macro-vs-roctx equivalence + ROCTx marker tracing coexistence.
#
add_library(range-replay-host-roctx-client SHARED)
target_sources(range-replay-host-roctx-client PRIVATE roctx_client.cpp roctx_range.hpp)
target_include_directories(range-replay-host-roctx-client
                           PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(
    range-replay-host-roctx-client PRIVATE rocprofiler-sdk::rocprofiler-sdk
                                           rocprofiler-sdk::tests-build-flags)

set_source_files_properties(roctx_main.cpp PROPERTIES LANGUAGE HIP)
set_source_files_properties(roctx_disabled_helper.cpp
                            PROPERTIES COMPILE_DEFINITIONS ROCTX_DISABLE_RANGE_REPLAY)

add_executable(range-replay-host-roctx-testapp)
target_sources(range-replay-host-roctx-testapp
               PRIVATE roctx_main.cpp roctx_disabled_helper.cpp roctx_range.hpp)
target_include_directories(range-replay-host-roctx-testapp
                           PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(
    range-replay-host-roctx-testapp
    PRIVATE rocprofiler-sdk::rocprofiler-sdk-headers
            rocprofiler-sdk-roctx::rocprofiler-sdk-roctx
            rocprofiler-sdk::tests-build-flags Threads::Threads ${CMAKE_DL_LIBS})
add_dependencies(range-replay-host-roctx-testapp range-replay-host-roctx-client)

if(ROCPROFILER_MEMCHECK_PRELOAD_ENV_VALUE)
    set(ROCTX_PRELOAD_ENV
        "${ROCPROFILER_MEMCHECK_PRELOAD_ENV_VALUE}:$<TARGET_FILE:range-replay-host-roctx-client>"
        )
else()
    set(ROCTX_PRELOAD_ENV "$<TARGET_FILE:range-replay-host-roctx-client>")
endif()

rocprofiler_add_integration_execute_test(
    test-range-replay-host-roctx-correctness
    COMMAND $<TARGET_FILE:range-replay-host-roctx-testapp>
    DEPENDS range-replay-host-roctx-client
    TIMEOUT 180
    LABELS "integration-tests;range-replay"
    PRELOAD "${ROCTX_PRELOAD_ENV}"
    ENVIRONMENT "ROCPROFILER_RANGE_REPLAY_VERIFY=1" "RR_ROCTX_PASSES=4"
                "RR_ROCTX_MARKER_TRACE=1"
    PASS_REGULAR_EXPRESSION "\\[rr-roctx\\] PASS"
    FAIL_REGULAR_EXPRESSION
        "\\[rr-roctx\\] FAIL|\\[rr-roctx\\] error|\\[roctx-app\\] FAIL|${ROCPROFILER_DEFAULT_FAIL_REGEX}"
    )

rocprofiler_add_integration_execute_test(
    test-range-replay-host-roctx-continue-cb
    COMMAND $<TARGET_FILE:range-replay-host-roctx-testapp>
    DEPENDS range-replay-host-roctx-client
    TIMEOUT 180
    LABELS "integration-tests;range-replay"
    PRELOAD "${ROCTX_PRELOAD_ENV}"
    ENVIRONMENT "ROCPROFILER_RANGE_REPLAY_VERIFY=1" "RR_ROCTX_PASSES=5"
                "RR_ROCTX_CONTINUE=1"
    PASS_REGULAR_EXPRESSION "\\[rr-roctx\\] PASS"
    FAIL_REGULAR_EXPRESSION
        "\\[rr-roctx\\] FAIL|\\[rr-roctx\\] error|\\[roctx-app\\] FAIL|${ROCPROFILER_DEFAULT_FAIL_REGEX}"
    )

#
# Function-based ROCTx host range replay performance tests: 1. Zero-replay fast-path
# overhead when no range-replay tool is attached. 2. Opted-out range overhead +
# function-based vs. macro-based per-pass replay overhead.
#
add_library(range-replay-host-perf-client SHARED)
target_sources(range-replay-host-perf-client PRIVATE perf_client.cpp)
target_include_directories(range-replay-host-perf-client
                           PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(
    range-replay-host-perf-client PRIVATE rocprofiler-sdk::rocprofiler-sdk
                                          rocprofiler-sdk::tests-build-flags)

set_source_files_properties(perf_main.cpp PROPERTIES LANGUAGE HIP)
add_executable(range-replay-host-perf-testapp)
target_sources(range-replay-host-perf-testapp
               PRIVATE perf_main.cpp roctx_disabled_helper.cpp roctx_range.hpp)
target_include_directories(range-replay-host-perf-testapp
                           PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(
    range-replay-host-perf-testapp
    PRIVATE rocprofiler-sdk::rocprofiler-sdk-headers
            rocprofiler-sdk-roctx::rocprofiler-sdk-roctx
            rocprofiler-sdk::tests-build-flags Threads::Threads ${CMAKE_DL_LIBS})
add_dependencies(range-replay-host-perf-testapp range-replay-host-perf-client)

if(ROCPROFILER_MEMCHECK_PRELOAD_ENV_VALUE)
    set(PERF_PRELOAD_ENV
        "${ROCPROFILER_MEMCHECK_PRELOAD_ENV_VALUE}:$<TARGET_FILE:range-replay-host-perf-client>"
        )
else()
    set(PERF_PRELOAD_ENV "$<TARGET_FILE:range-replay-host-perf-client>")
endif()

rocprofiler_add_integration_execute_test(
    test-range-replay-host-roctx-perf-notool
    COMMAND $<TARGET_FILE:range-replay-host-perf-testapp>
    DEPENDS range-replay-host-perf-testapp
    TIMEOUT 120
    LABELS "integration-tests;range-replay"
    ENVIRONMENT "RR_PERF_MODE=notool"
    PASS_REGULAR_EXPRESSION "\\[rr-perf\\] PASS"
    FAIL_REGULAR_EXPRESSION
        "\\[rr-perf\\] FAIL|\\[rr-perf\\] error|${ROCPROFILER_DEFAULT_FAIL_REGEX}")

rocprofiler_add_integration_execute_test(
    test-range-replay-host-roctx-perf-replay
    COMMAND $<TARGET_FILE:range-replay-host-perf-testapp>
    DEPENDS range-replay-host-perf-client
    TIMEOUT 180
    LABELS "integration-tests;range-replay"
    PRELOAD "${PERF_PRELOAD_ENV}"
    ENVIRONMENT "ROCPROFILER_RANGE_REPLAY_VERIFY=1" "RR_PERF_MODE=replay"
                "RR_PERF_PASSES=4"
    PASS_REGULAR_EXPRESSION "\\[rr-perf\\] PASS"
    FAIL_REGULAR_EXPRESSION
        "\\[rr-perf\\] FAIL|\\[rr-perf\\] error|${ROCPROFILER_DEFAULT_FAIL_REGEX}")
