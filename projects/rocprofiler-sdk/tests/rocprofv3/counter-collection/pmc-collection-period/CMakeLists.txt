#
# Counter collection with --pmc and --collection-period
#
cmake_minimum_required(VERSION 3.24 FATAL_ERROR)

project(
    rocprofiler-sdk-tests-counter-collection-pmc-collection-period
    LANGUAGES CXX
    VERSION 0.0.0)

find_package(rocprofiler-sdk REQUIRED)

rocprofiler_configure_pytest_files(CONFIG pytest.ini COPY validate.py conftest.py)

string(REPLACE "LD_PRELOAD=" "ROCPROF_PRELOAD=" PRELOAD_ENV
               "${ROCPROFILER_MEMCHECK_PRELOAD_ENV}")

rocprofiler_add_integration_execute_test(
    rocprofv3-test-counter-collection-pmc-collection-period-execute
    COMMAND
        $<TARGET_FILE:rocprofiler-sdk::rocprofv3> --pmc SQ_WAVES --kernel-trace -d
        ${CMAKE_CURRENT_BINARY_DIR}/pmc-cp-out -o out --output-format json --log-level
        warning --collection-period 0:1:1 1:1:2 0.5:0.5:0 --collection-period-unit sec --
        $<TARGET_FILE:reproducible-runtime> 6000 4
    DEPENDS reproducible-runtime
    TIMEOUT 160
    LABELS "integration-tests;counter-collection;collection-period"
    PRELOAD "${PRELOAD_ENV}"
    FIXTURES_SETUP rocprofv3-test-counter-collection-pmc-collection-period-execute)

rocprofiler_add_integration_validate_test(
    rocprofv3-test-counter-collection-pmc-collection-period-validate
    TEST_PATHS validate.py
    COPY conftest.py
    CONFIG pytest.ini
    ARGS --json-input ${CMAKE_CURRENT_BINARY_DIR}/pmc-cp-out/out_results.json
    TIMEOUT 120
    LABELS "integration-tests;counter-collection;collection-period"
    FIXTURES_REQUIRED rocprofv3-test-counter-collection-pmc-collection-period-execute
    FAIL_REGULAR_EXPRESSION "${ROCPROFILER_DEFAULT_FAIL_REGEX}")
