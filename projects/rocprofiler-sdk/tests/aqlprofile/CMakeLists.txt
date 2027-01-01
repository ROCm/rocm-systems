#
# aqlprofile integration test registration
#

# Keep testv2 disabled by default to match current SDK SPM policy.
add_test(
    NAME tests.integration.execute.aqlprofile.v2-pmc-spm-combo
    COMMAND
        ${CMAKE_COMMAND} -E env HSA_TOOLS_LIB=$<TARGET_FILE:aqlprofile-v2-intercept>
        LD_LIBRARY_PATH=$<TARGET_FILE_DIR:rocprofiler-sdk::rocprofiler-sdk-shared-library>:${ROCM_PATH}/lib:${ROCM_PATH}/lib64:${ROCM_PATH}/llvm/lib:$ENV{LD_LIBRARY_PATH}
        bash -c "$<TARGET_FILE:aqlprofile-v2-test> > testv2-output.log 2>&1")

set_tests_properties(
    tests.integration.execute.aqlprofile.v2-pmc-spm-combo
    PROPERTIES
        DISABLED
        ON
        DEPENDS
        aqlprofile-v2-test
        RUN_SERIAL
        ON
        TIMEOUT
        60
        WORKING_DIRECTORY
        $<TARGET_FILE_DIR:aqlprofile-v2-test>
        ENVIRONMENT
        "LD_LIBRARY_PATH=$<TARGET_FILE_DIR:rocprofiler-sdk::rocprofiler-sdk-shared-library>:${ROCM_PATH}/lib:${ROCM_PATH}/lib64:${ROCM_PATH}/llvm/lib:$ENV{LD_LIBRARY_PATH};ROCPD_SCHEMA_PATH=${ROCPROFILER_SDK_TESTS_ROCPD_SCHEMA_PATH}"
        LABELS
        "integration-tests;execution;aqlprofile"
        FAIL_REGULAR_EXPRESSION
        "${ROCPROFILER_DEFAULT_FAIL_REGEX}")

add_test(
    NAME tests.integration.validate.aqlprofile.v2-pmc-spm-combo
    COMMAND
        ${Python3_EXECUTABLE}
        ${CMAKE_SOURCE_DIR}/source/lib/aqlprofile/tests/integration/validate_spm_combo.py
        --input
        ${CMAKE_BINARY_DIR}/source/lib/aqlprofile/tests/integration/testv2-output.log)

set_tests_properties(
    tests.integration.validate.aqlprofile.v2-pmc-spm-combo
    PROPERTIES DISABLED ON TIMEOUT 30 LABELS "integration-tests;validation;aqlprofile"
               FIXTURES_REQUIRED tests.integration.execute.aqlprofile.v2-pmc-spm-combo)
