#
# rocprofv3 tool test for range replay with host replay (--replay-mode range-host)
#
cmake_minimum_required(VERSION 3.21.0 FATAL_ERROR)

project(
    rocprofiler-sdk-tests-rocprofv3-range-replay
    LANGUAGES CXX
    VERSION 0.0.0)

find_package(rocprofiler-sdk REQUIRED)
find_package(Python3 REQUIRED)

set(rocprofv3-generate-env
    "PYTHONPATH=${rocprofiler-sdk_LIB_DIR}/python${Python3_VERSION_MAJOR}.${Python3_VERSION_MINOR}/site-packages"
    )

# Run the time-step loop of range-replay-stream once per --pmc group, in one run of the
# application. Each group shares SQ_WAVES and SQ_INSTS_VALU and adds one counter of its
# own. The application marks the loop as a range, registers its host state, and checks
# that its arrays and host state are those of one run of the loop, so a restore that did
# not happen fails this test. A range that the SDK declines runs the loop once and passes:
# the application prints how many times the loop ran, and the next test prints the passes
# that the run recorded. The execute helper serializes GPU work.
rocprofiler_add_integration_execute_test(
    rocprofv3-test-range-replay-stream-generate
    COMMAND
        $<TARGET_FILE:rocprofiler-sdk::rocprofv3> --pmc SQ_WAVES SQ_INSTS_VALU GRBM_COUNT
        --pmc SQ_WAVES SQ_INSTS_VALU GRBM_GUI_ACTIVE --pmc SQ_WAVES SQ_INSTS_VALU
        SQ_INSTS_SMEM --replay-mode range-host --kernel-replay-beta-enabled
        --output-format csv json rocpd -d ${CMAKE_CURRENT_BINARY_DIR}/range-replay-stream
        -o out -- $<TARGET_FILE:range-replay-stream> 1048576 2
    DEPENDS range-replay-stream
    TIMEOUT 120
    LABELS "range-replay"
    ENVIRONMENT "${rocprofv3-generate-env}"
    FIXTURES_SETUP rocprofv3-test-range-replay-stream-data)

# Print what each pass collected, from the rocpd database and the JSON file of the run
# above, so that the test log shows the rows a user of the documented example reads
# (docs/how-to/replay-example-stream.rst). The script only prints.
add_test(
    NAME rocprofv3-test-range-replay-stream-print-passes
    COMMAND
        ${Python3_EXECUTABLE}
        ${CMAKE_CURRENT_SOURCE_DIR}/../kernel-replay/print_replay_passes.py --rocpd
        ${CMAKE_CURRENT_BINARY_DIR}/range-replay-stream/out_results.db --json
        ${CMAKE_CURRENT_BINARY_DIR}/range-replay-stream/out_results.json)

set_tests_properties(
    rocprofv3-test-range-replay-stream-print-passes
    PROPERTIES TIMEOUT 60 LABELS "integration-tests;range-replay" FIXTURES_REQUIRED
               rocprofv3-test-range-replay-stream-data FAIL_REGULAR_EXPRESSION
               "${ROCPROFILER_DEFAULT_FAIL_REGEX}")
