#
# SPM + collection-period validation tests
#

rocprofiler_configure_pytest_files(CONFIG pytest.ini COPY validate.py conftest.py)

# SPM with collection-period execute (produces both json and rocpd)
rocprofiler_add_integration_execute_test(
    rocprofv3-test-spm-collection-period-execute
    COMMAND
        $<TARGET_FILE:rocprofiler-sdk::rocprofv3> --spm-beta-enabled=on --spm
        ${COUNTER_LIST} --spm-sample-interval-unit sclk_cycles --spm-sample-interval 1200
        --kernel-trace --hip-trace -d ${CMAKE_CURRENT_BINARY_DIR}/out_spm_cp
        --output-format json rocpd -o spm_cp --log-level warning --collection-period 0:1:1
        1:1:2 0.5:0.5:0 --collection-period-unit sec --
        $<TARGET_FILE:reproducible-runtime> 6000 4
    DEPENDS reproducible-runtime
    TIMEOUT 160
    LABELS "integration-tests;spm"
    ENVIRONMENT "${PRELOAD_ENV}"
    FAIL_REGULAR_EXPRESSION "${ROCPROFILER_DEFAULT_FAIL_REGEX}"
    DISABLED ${IS_DISABLED}
    FIXTURES_SETUP rocprofv3-test-spm-collection-period-execute)

# SPM + collection-period validation
rocprofiler_add_integration_validate_test(
    rocprofv3-test-spm-collection-period-validate
    TEST_PATHS validate.py
    ARGS --spm-json ${CMAKE_CURRENT_BINARY_DIR}/out_spm_cp/spm_cp_results.json
         --rocpd-input ${CMAKE_CURRENT_BINARY_DIR}/out_spm_cp/spm_cp_results.db
    CONFIG pytest.ini
    COPY conftest.py
    LABELS "integration-tests;spm"
    FIXTURES_REQUIRED "rocprofv3-test-spm-collection-period-execute"
    FAIL_REGULAR_EXPRESSION "${ROCPROFILER_DEFAULT_FAIL_REGEX}"
    DISABLED ${IS_DISABLED})
