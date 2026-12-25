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

project(rocprofiler-sdk-samples-range-replay LANGUAGES CXX HIP)

foreach(_TYPE DEBUG MINSIZEREL RELEASE RELWITHDEBINFO)
    if("${CMAKE_HIP_FLAGS_${_TYPE}}" STREQUAL "")
        set(CMAKE_HIP_FLAGS_${_TYPE} "${CMAKE_CXX_FLAGS_${_TYPE}}")
    endif()
endforeach()

# The `headers` component is what lets the application declare its range boundaries
# against the real types without linking the SDK; see the target_link_libraries comment
# below.
find_package(rocprofiler-sdk REQUIRED COMPONENTS headers shared-library)
find_package(rocprofiler-sdk-roctx REQUIRED)
find_package(Threads REQUIRED)

set_source_files_properties(main.cpp roctx_main.cpp PROPERTIES LANGUAGE HIP)

function(add_range_replay_sample NAME CLIENT_SRC)
    cmake_parse_arguments(arg "" "" "ENVIRONMENT" ${ARGN})

    add_library(${NAME}-client SHARED)
    target_sources(${NAME}-client PRIVATE ${CLIENT_SRC} client.hpp range.hpp)
    target_link_libraries(
        ${NAME}-client
        PRIVATE rocprofiler-sdk::rocprofiler-sdk rocprofiler-sdk::samples-build-flags
                rocprofiler-sdk::samples-common-library)

    add_executable(${NAME})
    target_sources(${NAME} PRIVATE main.cpp range.hpp)

    # Unlike the kernel replay samples, this application calls the SDK: range boundaries
    # are the tool's to declare but the application's to place. It resolves the two range
    # entry points with dlsym out of the preloaded client and links only the headers,
    # because linking the SDK into the HIP executable makes HIP report
    # hipErrorInvalidDeviceFunction on the first kernel launch on gfx942 (see
    # samples/kernel_replay/CMakeLists.txt).
    target_link_libraries(
        ${NAME}
        PRIVATE rocprofiler-sdk::rocprofiler-sdk-headers
                rocprofiler-sdk::samples-build-flags Threads::Threads ${CMAKE_DL_LIBS})
    add_dependencies(${NAME} ${NAME}-client)

    rocprofiler_samples_get_preload_env(PRELOAD_ENV ${NAME}-client)
    rocprofiler_samples_get_ld_library_path_env(LIBRARY_PATH_ENV ${NAME}-client)
    set(_env ${PRELOAD_ENV} ${LIBRARY_PATH_ENV} ${arg_ENVIRONMENT})

    add_test(NAME ${NAME} COMMAND $<TARGET_FILE:${NAME}>)

    # These are the range-replay feature samples; do not hide them behind the repo-wide
    # unstable gate.
    set_tests_properties(
        ${NAME}
        PROPERTIES TIMEOUT 120 LABELS "samples;range-replay" ENVIRONMENT "${_env}"
                   FAIL_REGULAR_EXPRESSION "${ROCPROFILER_DEFAULT_FAIL_REGEX}")
endfunction()

# Divergence checking is what makes this sample a check on repeatability rather than just
# on the callback sequence. It compares the state the application's own execution left
# behind against the state after the final replayed pass, so a between-pass rewind that
# did not happen shows up as a non-zero divergence count at CLOSE.
add_range_replay_sample(range-replay-basic basic_client.cpp ENVIRONMENT
                        "ROCPROFILER_RANGE_REPLAY_VERIFY=1")

# A different hardware counter on every pass over the same range.
add_range_replay_sample(range-replay-counters counters_client.cpp)

# Open-ended pass count, stopped by replay_continue_cb.
add_range_replay_sample(range-replay-early-exit early_exit_client.cpp)

# The tool opts this range out of passes.
add_range_replay_sample(range-replay-opt-out opt_out_client.cpp)

# The tool asks for host replay, but the application opens the range without arming the
# jump buffer, so the range is declined and runs once.
add_range_replay_sample(range-replay-decline decline_client.cpp ENVIRONMENT
                        "RR_APP_MODE=unarmed")

# Function-based ROCTx host range-replay samples. Unlike main.cpp, roctx_main.cpp links
# rocprofiler-sdk-roctx directly and never includes experimental/range_replay.h or calls
# dlsym/sigsetjmp.
add_library(range-replay-roctx-client SHARED)
target_sources(range-replay-roctx-client PRIVATE roctx_client.cpp client.hpp range.hpp)
target_link_libraries(
    range-replay-roctx-client
    PRIVATE rocprofiler-sdk::rocprofiler-sdk rocprofiler-sdk::samples-build-flags
            rocprofiler-sdk::samples-common-library)

function(add_roctx_range_replay_sample NAME)
    cmake_parse_arguments(arg "" "" "COMPILE_DEFINITIONS;ENVIRONMENT" ${ARGN})

    add_executable(${NAME})
    target_sources(${NAME} PRIVATE roctx_main.cpp range.hpp)
    if(arg_COMPILE_DEFINITIONS)
        target_compile_definitions(${NAME} PRIVATE ${arg_COMPILE_DEFINITIONS})
    endif()

    target_link_libraries(
        ${NAME} PRIVATE rocprofiler-sdk-roctx::rocprofiler-sdk-roctx
                        rocprofiler-sdk::samples-build-flags Threads::Threads)
    add_dependencies(${NAME} range-replay-roctx-client)

    rocprofiler_samples_get_preload_env(PRELOAD_ENV range-replay-roctx-client)
    rocprofiler_samples_get_ld_library_path_env(
        LIBRARY_PATH_ENV range-replay-roctx-client
        rocprofiler-sdk-roctx::rocprofiler-sdk-roctx-shared-library)
    set(_env ${PRELOAD_ENV} ${LIBRARY_PATH_ENV} ${arg_ENVIRONMENT})

    add_test(NAME ${NAME} COMMAND $<TARGET_FILE:${NAME}>)
    set_tests_properties(
        ${NAME}
        PROPERTIES TIMEOUT 120 LABELS "samples;range-replay" ENVIRONMENT "${_env}"
                   FAIL_REGULAR_EXPRESSION "${ROCPROFILER_DEFAULT_FAIL_REGEX}")
endfunction()

# Function-based ROCTx range replay with GPU + tracked host memory and divergence verify.
add_roctx_range_replay_sample(range-replay-roctx ENVIRONMENT
                              "ROCPROFILER_RANGE_REPLAY_VERIFY=1")

# Same application compiled with -DROCTX_DISABLE_RANGE_REPLAY: binds to plain
# roctxRangePushA and is never replayed even when a range-replay tool is loaded.
add_roctx_range_replay_sample(range-replay-roctx-disabled COMPILE_DEFINITIONS
                              ROCTX_DISABLE_RANGE_REPLAY ENVIRONMENT "RR_EXPECT_REPLAY=0")

# Optional RCCL multi-GPU function-based ROCTx range-replay sample (built only when RCCL
# is installed so builds without RCCL continue to succeed).
find_package(rccl QUIET CONFIG)
if(rccl_FOUND)
    set_source_files_properties(rccl_roctx_main.cpp PROPERTIES LANGUAGE HIP)

    add_library(range-replay-rccl-roctx-client SHARED)
    target_sources(range-replay-rccl-roctx-client PRIVATE rccl_roctx_client.cpp
                                                          client.hpp)
    target_link_libraries(
        range-replay-rccl-roctx-client
        PRIVATE rocprofiler-sdk::rocprofiler-sdk rocprofiler-sdk::samples-build-flags
                rocprofiler-sdk::samples-common-library)

    add_executable(range-replay-rccl-roctx)
    target_sources(range-replay-rccl-roctx PRIVATE rccl_roctx_main.cpp)
    target_link_libraries(
        range-replay-rccl-roctx
        PRIVATE rocprofiler-sdk-roctx::rocprofiler-sdk-roctx roc::rccl
                rocprofiler-sdk::samples-build-flags Threads::Threads)
    add_dependencies(range-replay-rccl-roctx range-replay-rccl-roctx-client)

    rocprofiler_samples_get_preload_env(RCCL_PRELOAD_ENV range-replay-rccl-roctx-client)
    rocprofiler_samples_get_ld_library_path_env(
        RCCL_LIBRARY_PATH_ENV range-replay-rccl-roctx-client
        rocprofiler-sdk-roctx::rocprofiler-sdk-roctx-shared-library)
    set(_rccl_env ${RCCL_PRELOAD_ENV} ${RCCL_LIBRARY_PATH_ENV}
                  "ROCPROFILER_RANGE_REPLAY_VERIFY=1" "NCCL_CUMEM_ENABLE=0")

    add_test(NAME range-replay-rccl-roctx COMMAND $<TARGET_FILE:range-replay-rccl-roctx>)
    set_tests_properties(
        range-replay-rccl-roctx
        PROPERTIES TIMEOUT 180 LABELS "samples;range-replay;rccl" ENVIRONMENT
                   "${_rccl_env}" FAIL_REGULAR_EXPRESSION
                   "${ROCPROFILER_DEFAULT_FAIL_REGEX}")
endif()
