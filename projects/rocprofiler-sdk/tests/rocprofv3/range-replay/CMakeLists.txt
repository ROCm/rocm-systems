#
# rocprofv3 integration tests for host range replay.
#
# The application opens one real range with the function-based ROCTx API
# (roctxRangePushA / roctxRangePop / roctxTrackHostMemory) by default, and also supports
# the #ifdef-guarded ROCPROFILER_RANGE_REPLAY_HOST_BEGIN macro side option. rocprofv3
# collects two counter groups across that range. The validator requires every launch inside
# the range to carry both passes.
#
cmake_minimum_required(VERSION 3.21.0 FATAL_ERROR)

project(rocprofiler-sdk-tests-rocprofv3-range-replay LANGUAGES CXX)

find_package(rocprofiler-sdk REQUIRED)
find_package(Python3 REQUIRED)

set(rocprofv3-generate-env
    "PYTHONPATH=${rocprofiler-sdk_LIB_DIR}/python${Python3_VERSION_MAJOR}.${Python3_VERSION_MINOR}/site-packages"
    )
set(REPLAY_PASSES 2)
set(RANGE_DISPATCHES 3)

function(add_rr_v3_replay_test NAME)
    cmake_parse_arguments(arg "" "DIR" "ROCPROFV3_ARGS;ENVIRONMENT;VALIDATE_ARGS" ${ARGN})
    if(NOT arg_DIR)
        set(arg_DIR "${NAME}")
    endif()

    rocprofiler_add_integration_execute_test(
        rocprofv3-test-range-replay-${NAME}-generate
        COMMAND
            $<TARGET_FILE:rocprofiler-sdk::rocprofv3> --pmc SQ_WAVES SQ_INSTS_VALU --pmc
            SQ_WAVES GRBM_COUNT --replay-mode range-host --kernel-replay-beta-enabled
            ${arg_ROCPROFV3_ARGS} --output-format json -d
            ${CMAKE_CURRENT_BINARY_DIR}/${arg_DIR} -o out --
            $<TARGET_FILE:range-replay-rocprofv3-app>
        DEPENDS range-replay-rocprofv3-app
        TIMEOUT 180
        LABELS "integration-tests;range-replay"
        ENVIRONMENT "${rocprofv3-generate-env}" ${arg_ENVIRONMENT}
        PASS_REGULAR_EXPRESSION "\\[rr-v3\\] PASS"
        FAIL_REGULAR_EXPRESSION "\\[rr-v3\\] FAIL|${ROCPROFILER_DEFAULT_FAIL_REGEX}"
        FIXTURES_SETUP rocprofv3-test-range-replay-${NAME}-data)

    rocprofiler_add_integration_validate_test(
        rocprofv3-test-range-replay-${NAME}-validate BUNDLE_TESTS
        TEST_PATHS validate.py
        COPY conftest.py
        ARGS --json-input ${CMAKE_CURRENT_BINARY_DIR}/${arg_DIR}/out_results.json --passes
             ${REPLAY_PASSES} --dispatches ${RANGE_DISPATCHES} ${arg_VALIDATE_ARGS}
        TIMEOUT 60
        LABELS "integration-tests;range-replay"
        PYTHON_PATH
            "${rocprofiler-sdk_LIB_DIR}/python${Python3_VERSION_MAJOR}.${Python3_VERSION_MINOR}/site-packages"
        FIXTURES_REQUIRED rocprofv3-test-range-replay-${NAME}-data)
endfunction()

# Primary path: function-based ROCTx API (roctxRangePushA / roctxRangePop /
# roctxTrackHostMemory).
add_rr_v3_replay_test(roctx ENVIRONMENT "RR_V3_MODE=roctx")

# Name-filtered ROCTx range: replays "step_range" across both passes while running "setup"
# once.
add_rr_v3_replay_test(
    roctx-filtered
    ROCPROFV3_ARGS
    --replay-range-name
    step_range
    ENVIRONMENT
    "RR_V3_MODE=roctx;RR_V3_SETUP_RANGE=1"
    VALIDATE_ARGS
    --unreplayed-kernel
    rr_v3_setup)

# Side option: #ifdef-guarded ROCPROFILER_RANGE_REPLAY_HOST_BEGIN macro front-end.
add_rr_v3_replay_test(macro ENVIRONMENT "RR_V3_MODE=macro")
