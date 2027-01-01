#
# rocprofv3 attachment test
#
cmake_minimum_required(VERSION 3.24 FATAL_ERROR)

project(
    rocprofiler-sdk-tests-rocprofv3-attachment-attach-twice
    LANGUAGES CXX
    VERSION 0.0.0)

find_package(rocprofiler-sdk REQUIRED)

set(ROCPROFILER_MEMCHECK_TYPES "AddressSanitizer" "UndefinedBehaviorSanitizer"
                               "ThreadSanitizer" "LeakSanitizer")

if(ROCPROFILER_MEMCHECK AND ROCPROFILER_MEMCHECK IN_LIST ROCPROFILER_MEMCHECK_TYPES)
    set(IS_DISABLED ON)
else()
    set(IS_DISABLED OFF)
endif()

if(ROCPROFILER_MEMCHECK STREQUAL "LeakSanitizer")
    set(LOG_LEVEL "warning") # info produces memory leak
else()
    set(LOG_LEVEL "info")
endif()

set(attachment-env
    "LD_LIBRARY_PATH=$<TARGET_FILE_DIR:rocprofiler-sdk::rocprofiler-sdk-shared-library>:$ENV{LD_LIBRARY_PATH}"
    )

# Test that launches the app and reattaches to it twice
rocprofiler_add_integration_execute_test(
    rocprofv3-test-attachment-attach-twice
    COMMAND
        ${CMAKE_CURRENT_SOURCE_DIR}/run_attachment_test_unified.sh
        $<TARGET_FILE:attachment-test> $<TARGET_FILE:rocprofiler-sdk::rocprofv3>
        ${CMAKE_CURRENT_BINARY_DIR} ${LOG_LEVEL} out
    DEPENDS rocprofiler-sdk::rocprofv3
    TIMEOUT 90
    LABELS "attachment"
    DISABLED ${IS_DISABLED}
    PRELOAD "${ROCPROFILER_MEMCHECK_PRELOAD_ENV_VALUE}"
    ENVIRONMENT "${attachment-env}"
    FAIL_REGULAR_EXPRESSION
        "ERROR|FATAL|Skipping output generation|${ROCPROFILER_DEFAULT_FAIL_REGEX}"
    SKIP_REGULAR_EXPRESSION "This test is skipped."
    FIXTURES_SETUP rocprofv3-test-attachment-attach-twice)

# Validate the output from the reattached profiling
rocprofiler_add_integration_validate_test(
    rocprofv3-test-attachment-attach-twice
    TEST_PATHS validate.py
    COPY conftest.py
    CONFIG pytest.ini
    TIMEOUT 30
    LABELS "attachment"
    DISABLED ${IS_DISABLED}
    SKIP_REGULAR_EXPRESSION "SKIPPED"
    FIXTURES_REQUIRED rocprofv3-test-attachment-attach-twice
    ARGS --json-input ${CMAKE_CURRENT_BINARY_DIR}/attachment-output/out_results.json
         --skip-if ${CMAKE_CURRENT_BINARY_DIR}/attachment-output/skipped)

set(filter-rejection-dir ${CMAKE_CURRENT_BINARY_DIR}/filter-rejection)
rocprofiler_add_integration_execute_test(
    rocprofv3-test-attachment-filter-rejection
    COMMAND
        ${CMAKE_CURRENT_SOURCE_DIR}/run_attachment_test_unified.sh
        $<TARGET_FILE:attachment-test> $<TARGET_FILE:rocprofiler-sdk::rocprofv3>
        ${filter-rejection-dir} ${LOG_LEVEL} out true
    DEPENDS rocprofiler-sdk::rocprofv3
    TIMEOUT 90
    LABELS "attachment"
    DISABLED ${IS_DISABLED}
    PRELOAD "${ROCPROFILER_MEMCHECK_PRELOAD_ENV_VALUE}"
    ENVIRONMENT "${attachment-env}"
    FAIL_REGULAR_EXPRESSION
        "ERROR|FATAL|Skipping output generation|${ROCPROFILER_DEFAULT_FAIL_REGEX}"
    SKIP_REGULAR_EXPRESSION "This test is skipped."
    FIXTURES_SETUP rocprofv3-test-attachment-filter-rejection)

rocprofiler_add_integration_validate_test(
    rocprofv3-test-attachment-filter-rejection
    TEST_PATHS validate_filter_rejection.py
    COPY conftest.py
    CONFIG pytest.ini
    TIMEOUT 30
    LABELS "attachment"
    DISABLED ${IS_DISABLED}
    SKIP_REGULAR_EXPRESSION "SKIPPED"
    FIXTURES_REQUIRED rocprofv3-test-attachment-filter-rejection
    ARGS --json-input ${filter-rejection-dir}/attachment-output/out_results.json
         --skip-if ${filter-rejection-dir}/attachment-output/skipped)
