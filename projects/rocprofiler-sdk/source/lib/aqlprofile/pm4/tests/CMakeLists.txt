#
#
#
rocprofiler_deactivate_clang_tidy()

include(GoogleTest)

add_library(aqlprofile-pm4-tests-flags INTERFACE)
target_compile_options(aqlprofile-pm4-tests-flags
                       INTERFACE -Wno-shadow -Wno-unused-parameter -Wno-unused-variable)

set(AQLPROFILE_PM4_TEST_SOURCES
    cmd_builder_tests.cpp
    gfx9_cmd_builder_tests.cpp
    pmc_builder_tests.cpp
    pmc_builder_harvest_tests.cpp
    pmc_builder_harvest_gfx12_tests.cpp
    spm_builder_test.cpp
    spm_gfx12_helper_tests.cpp
    sqtt_builder_tests.cpp
    trace_config_test.cpp)

# The harvest tests include the real gfx11/gfx12 block tables, whose GpuBlockInfo
# aggregates predate the spm_block_id field and leave it default-initialized (harmless;
# matches how the library compiles them). Scope the suppression to just these two TUs so
# the other test files keep -Wmissing-field-initializers.
set_source_files_properties(
    pmc_builder_harvest_tests.cpp pmc_builder_harvest_gfx12_tests.cpp
    spm_gfx12_helper_tests.cpp PROPERTIES COMPILE_OPTIONS -Wno-missing-field-initializers)

add_executable(aqlprofile-pm4-tests)

target_sources(aqlprofile-pm4-tests PRIVATE ${AQLPROFILE_PM4_TEST_SOURCES})

target_link_libraries(
    aqlprofile-pm4-tests
    PRIVATE -Wl,--start-group
            rocprofiler-sdk::rocprofiler-sdk-aqlprofile
            rocprofiler-sdk::rocprofiler-sdk-static-library
            rocprofiler-sdk::rocprofiler-sdk-common-library
            -Wl,--end-group
            rocprofiler-sdk::rocprofiler-sdk-amd-comgr
            rocprofiler-sdk::rocprofiler-sdk-drm
            aqlprofile-pm4-tests-flags
            GTest::gtest
            GTest::gmock
            GTest::gtest_main)

rocprofiler_add_unit_test(
    TARGET aqlprofile-pm4-tests
    SOURCES ${AQLPROFILE_PM4_TEST_SOURCES}
    TEST_PREFIX "aqlprofile.pm4."
    TEST_LIST aqlprofile_pm4_TESTS DISABLE_TESTS "SqttBuilderTest.BufferStepCalculation"
    TIMEOUT 30
    LABELS "unittests;aqlprofile"
           SPM_TESTS
           "SpmBuilderTest.BeginWithValidParameters"
           "SpmBuilderTest.EndWithValidParameters"
           "SpmBuilderTest.BeginEndSequenceWithMock"
           "SpmBuilderTest.NullParameterHandling"
    FAIL_REGULAR_EXPRESSION "${ROCPROFILER_DEFAULT_FAIL_REGEX}")

# Host-only SPM tests that run the real aqlprofile packet builders and decoder without a GPU.
# They need their own executable: the tests above define mock classes with the same names as
# the library classes (pm4_builder::CmdBuffer, Gfx9CmdBuilder, ...), so linking them with code
# that calls the real builders picks the wrong vtables.
set(AQLPROFILE_SPM_HOST_TEST_SOURCES spm_golden_tests.cpp spm_roundtrip_tests.cpp
                                     spm_test_utils.cpp spm_test_utils_tests.cpp)

set_source_files_properties(${AQLPROFILE_SPM_HOST_TEST_SOURCES}
                            PROPERTIES COMPILE_OPTIONS -Wno-missing-field-initializers)

add_executable(aqlprofile-spm-host-tests)

target_sources(aqlprofile-spm-host-tests PRIVATE ${AQLPROFILE_SPM_HOST_TEST_SOURCES})
target_compile_definitions(
    aqlprofile-spm-host-tests
    PRIVATE AQLPROFILE_SPM_TEST_GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/golden")

target_link_libraries(
    aqlprofile-spm-host-tests
    PRIVATE -Wl,--start-group
            rocprofiler-sdk::rocprofiler-sdk-aqlprofile
            rocprofiler-sdk::rocprofiler-sdk-static-library
            rocprofiler-sdk::rocprofiler-sdk-common-library
            -Wl,--end-group
            rocprofiler-sdk::rocprofiler-sdk-amd-comgr
            rocprofiler-sdk::rocprofiler-sdk-drm
            aqlprofile-pm4-tests-flags
            GTest::gtest
            GTest::gtest_main)

rocprofiler_add_unit_test(
    TARGET aqlprofile-spm-host-tests
    SOURCES ${AQLPROFILE_SPM_HOST_TEST_SOURCES}
    TEST_PREFIX "aqlprofile.spm-host."
    TEST_LIST aqlprofile_spm_host_TESTS
    TIMEOUT 30
    LABELS "unittests;aqlprofile"
    FAIL_REGULAR_EXPRESSION "${ROCPROFILER_DEFAULT_FAIL_REGEX}")
