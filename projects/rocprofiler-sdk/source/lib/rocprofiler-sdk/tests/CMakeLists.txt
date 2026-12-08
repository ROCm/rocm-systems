#
#
#
rocprofiler_deactivate_clang_tidy()

include(GoogleTest)

add_library(rocprofiler-sdk-registration-attach-fixture SHARED
            registration_attach_fixture.cpp)
target_link_libraries(
    rocprofiler-sdk-registration-attach-fixture
    PRIVATE rocprofiler-sdk::rocprofiler-sdk-headers
            rocprofiler-sdk::rocprofiler-sdk-build-flags)
install(
    TARGETS rocprofiler-sdk-registration-attach-fixture
    LIBRARY DESTINATION ${CMAKE_INSTALL_DATAROOTDIR}/${PACKAGE_NAME}/tests/unit-tests/lib
            COMPONENT tests)

# -------------------------------------------------------------------------------------- #
#
# Link to static rocprofiler library
#
# -------------------------------------------------------------------------------------- #

set(rocprofiler_lib_sources
    agent.cpp
    agent_mapping.cpp
    parse_gfx_target_version_test.cpp
    cu_bitmap_test.cpp
    buffer.cpp
    code_object_vgpr_count.cpp
    contexts.cpp
    enum_string.cpp
    hsa.cpp
    internal_threading.cpp
    kernel_dispatch_pipe_id.cpp
    late_start.cpp
    naming.cpp
    queue_controller.cpp
    queue_interposition.cpp
    signal_pool.cpp
    timestamp.cpp
    version.cpp
    hsa_barrier.cpp)

add_executable(rocprofiler-sdk-lib-tests)
target_sources(rocprofiler-sdk-lib-tests PRIVATE ${rocprofiler_lib_sources}
                                                 details/agent.cpp)
target_link_libraries(
    rocprofiler-sdk-lib-tests
    PRIVATE rocprofiler-sdk::rocprofiler-sdk-static-library
            rocprofiler-sdk::rocprofiler-sdk-common-library
            rocprofiler-sdk::rocprofiler-sdk-amd-comgr
            rocprofiler-sdk::counter-test-constants
            rocprofiler-sdk::rocprofiler-sdk-hsa-runtime
            rocprofiler-sdk::rocprofiler-sdk-drm
            GTest::gtest
            GTest::gtest_main)

file(GLOB _NODE_PROPERTIES ${CMAKE_CURRENT_LIST_DIR}/data/topology/nodes/*/properties)
rocprofiler_add_unit_test(
    TARGET rocprofiler-sdk-lib-tests
    SOURCES ${rocprofiler_lib_sources}
    TEST_LIST lib_TESTS
    TIMEOUT 30
    LABELS "unittests"
    DATA "data/topology/nodes" # copy over and install
    CONFIGURE_FILES "${_NODE_PROPERTIES}" # ensure cmake re-runs when files are updated
    ENVIRONMENT
        "LD_LIBRARY_PATH=${PROJECT_BINARY_DIR}/${CMAKE_INSTALL_LIBDIR}:${CMAKE_LIBRARY_OUTPUT_DIRECTORY}:${ROCM_PATH}/lib:${ROCM_PATH}/llvm/lib:$ENV{LD_LIBRARY_PATH}"
    FAIL_REGULAR_EXPRESSION "${ROCPROFILER_DEFAULT_FAIL_REGEX}")

# -------------------------------------------------------------------------------------- #
#
# Link to shared rocprofiler library
#
# -------------------------------------------------------------------------------------- #

set(rocprofiler_shared_lib_sources
    external_correlation.cpp hip_table_wrappers.cpp intercept_table.cpp registration.cpp
    registration_attach.cpp roctx.cpp status.cpp tracing_service_kinds.cpp)

add_executable(rocprofiler-sdk-lib-tests-shared)
target_sources(rocprofiler-sdk-lib-tests-shared PRIVATE ${rocprofiler_shared_lib_sources})
target_link_libraries(
    rocprofiler-sdk-lib-tests-shared
    PRIVATE rocprofiler-sdk::rocprofiler-sdk-shared-library
            rocprofiler-sdk::rocprofiler-sdk-common-library
            rocprofiler-sdk::rocprofiler-sdk-amd-comgr
            rocprofiler-sdk::rocprofiler-sdk-hsa-runtime
            rocprofiler-sdk::rocprofiler-sdk-drm
            rocprofiler-sdk::rocprofiler-sdk-roctx-shared-library
            GTest::gtest
            GTest::gtest_main)
target_compile_definitions(
    rocprofiler-sdk-lib-tests-shared
    PRIVATE
        "ROCPROFILER_TEST_REGISTRATION_ATTACH_FIXTURE=\"$<TARGET_FILE_NAME:rocprofiler-sdk-registration-attach-fixture>\""
    )
add_dependencies(rocprofiler-sdk-lib-tests-shared
                 rocprofiler-sdk-registration-attach-fixture)
set_target_properties(rocprofiler-sdk-lib-tests-shared PROPERTIES BUILD_RPATH
                                                                  "\$ORIGIN/../lib")

set(rocprofiler-sdk-lib-tests-env
    "LD_LIBRARY_PATH=${PROJECT_BINARY_DIR}/${CMAKE_INSTALL_LIBDIR}:${CMAKE_LIBRARY_OUTPUT_DIRECTORY}:${ROCM_PATH}/lib:${ROCM_PATH}/llvm/lib:$ENV{LD_LIBRARY_PATH}"
    )

rocprofiler_add_unit_test(
    TARGET rocprofiler-sdk-lib-tests-shared
    SOURCES ${rocprofiler_shared_lib_sources}
    TEST_LIST shared_lib_TESTS
    TIMEOUT 120
    LABELS "unittests"
    ENVIRONMENT "${rocprofiler-sdk-lib-tests-env}"
    FAIL_REGULAR_EXPRESSION "${ROCPROFILER_DEFAULT_FAIL_REGEX}")

# -------------------------------------------------------------------------------------- #
#
# External code object notification unit tests (includes C99 ABI layout check)
#
# -------------------------------------------------------------------------------------- #

set(code_object_notify_test_sources code_object_notify_test.cpp
                                    code_object_notify_abi_c.c)

add_executable(code-object-notify-test)
target_sources(code-object-notify-test PRIVATE ${code_object_notify_test_sources})
target_link_libraries(
    code-object-notify-test
    PRIVATE rocprofiler-sdk::rocprofiler-sdk-static-library
            rocprofiler-sdk::rocprofiler-sdk-common-library
            rocprofiler-sdk::rocprofiler-sdk-amd-comgr
            rocprofiler-sdk::rocprofiler-sdk-hsa-runtime
            rocprofiler-sdk::rocprofiler-sdk-drm
            GTest::gtest
            GTest::gtest_main)

rocprofiler_add_unit_test(
    TARGET code-object-notify-test
    SOURCES ${code_object_notify_test_sources}
    TEST_LIST code_object_notify_TESTS
    TIMEOUT 45
    LABELS "unittests"
    ENVIRONMENT
        "LD_LIBRARY_PATH=${PROJECT_BINARY_DIR}/${CMAKE_INSTALL_LIBDIR}:${CMAKE_LIBRARY_OUTPUT_DIRECTORY}:${ROCM_PATH}/lib:${ROCM_PATH}/llvm/lib:$ENV{LD_LIBRARY_PATH}"
    FAIL_REGULAR_EXPRESSION "${ROCPROFILER_DEFAULT_FAIL_REGEX}")
