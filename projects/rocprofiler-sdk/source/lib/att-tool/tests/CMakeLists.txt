#
# ATT tool unit tests
#
rocprofiler_deactivate_clang_tidy()

include(GoogleTest)

set(ROCPROFILER_ATT_TOOL_TEST_SOURCES "code.cpp" "att_code_object.cpp")

add_executable(att-tool-tests)

target_sources(att-tool-tests PRIVATE ${ROCPROFILER_ATT_TOOL_TEST_SOURCES})

target_link_libraries(
    att-tool-tests
    PRIVATE rocprofiler-sdk::rocprofiler-sdk-att-parser
            rocprofiler-sdk::rocprofiler-sdk-json
            rocprofiler-sdk::rocprofiler-sdk-common-library
            rocprofiler-sdk::rocprofiler-sdk-abseil
            rocprofiler-sdk::rocprofiler-sdk-static-library
            rocprofiler-sdk::rocprofiler-sdk-amd-comgr
            GTest::gtest
            GTest::gtest_main)

rocprofiler_add_unit_test(
    TARGET att-tool-tests
    SOURCES ${ROCPROFILER_ATT_TOOL_TEST_SOURCES}
    TEST_LIST att-tool-tests_TESTS
    TIMEOUT 10
    LABELS "unittests"
    ENVIRONMENT
        "LD_LIBRARY_PATH=${PROJECT_BINARY_DIR}/${CMAKE_INSTALL_LIBDIR}:${CMAKE_LIBRARY_OUTPUT_DIRECTORY}:${CMAKE_INSTALL_PREFIX}/lib:${CMAKE_INSTALL_PREFIX}/llvm/lib:${ROCM_PATH}/lib:${ROCM_PATH}/llvm/lib:$ENV{LD_LIBRARY_PATH}"
    FAIL_REGULAR_EXPRESSION "${ROCPROFILER_DEFAULT_FAIL_REGEX}")
