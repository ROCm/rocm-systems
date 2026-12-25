# RCMF reader and synthetic publisher tests

rocprofiler_deactivate_clang_tidy()
find_package(Threads REQUIRED)

set(RCMF_FIXTURE_INCLUDE "${PROJECT_SOURCE_DIR}/source/lib/rocprofiler-sdk-codeobj-memfd")
set(RCMF_PUBLIC_INCLUDE "${PROJECT_SOURCE_DIR}/source/include")
set(RCMF_WIRE_INCLUDE "${PROJECT_SOURCE_DIR}/../../shared/rocm-codeobj/include")
set(RCMF_TEST_BIN_DIR "${CMAKE_INSTALL_DATAROOTDIR}/${PACKAGE_NAME}/tests/unit-tests/bin")

add_library(rcmf-test-xxh64 OBJECT ${RCMF_FIXTURE_INCLUDE}/xxh64.cpp)
target_include_directories(
    rcmf-test-xxh64 PRIVATE ${RCMF_FIXTURE_INCLUDE} ${RCMF_PUBLIC_INCLUDE}
                            ${RCMF_WIRE_INCLUDE})
target_link_libraries(rcmf-test-xxh64
                      PRIVATE rocprofiler-sdk::rocprofiler-sdk-build-flags)

add_executable(rcmf-test-publisher publisher.cpp publisher_support.hpp
                                   $<TARGET_OBJECTS:rcmf-test-xxh64>)
target_include_directories(
    rcmf-test-publisher PRIVATE ${RCMF_FIXTURE_INCLUDE} ${RCMF_PUBLIC_INCLUDE}
                                ${RCMF_WIRE_INCLUDE})
target_link_libraries(
    rcmf-test-publisher
    PRIVATE rocprofiler-sdk::rocprofiler-sdk-build-flags
            rocprofiler-sdk::rocprofiler-sdk-memcheck Threads::Threads)

add_library(rcmf-c-header-test OBJECT c_header_test.c)
target_include_directories(rcmf-c-header-test PRIVATE ${RCMF_PUBLIC_INCLUDE}
                                                      ${RCMF_WIRE_INCLUDE})
target_compile_options(rcmf-c-header-test PRIVATE -Wall -Wextra -Werror)
set_target_properties(rcmf-c-header-test PROPERTIES C_STANDARD 11 C_STANDARD_REQUIRED ON)

add_executable(
    codeobj-memfd-reader-tests
    reader_test.cpp reader_protocol_test.cpp ${RCMF_FIXTURE_INCLUDE}/verify.cpp
    $<TARGET_OBJECTS:rcmf-test-xxh64>)
target_include_directories(
    codeobj-memfd-reader-tests
    PRIVATE ${RCMF_FIXTURE_INCLUDE} ${RCMF_PUBLIC_INCLUDE} ${RCMF_WIRE_INCLUDE}
            ${PROJECT_SOURCE_DIR}/source/lib)
target_compile_definitions(
    codeobj-memfd-reader-tests
    PRIVATE RCMF_FIXTURE_BINARY_DIR="${CMAKE_RUNTIME_OUTPUT_DIRECTORY}")
target_link_libraries(
    codeobj-memfd-reader-tests
    PRIVATE rocprofiler-sdk::rocprofiler-sdk-codeobj-memfd
            rocprofiler-sdk::rocprofiler-sdk-build-flags
            rocprofiler-sdk::rocprofiler-sdk-memcheck
            rocprofiler-sdk::rocprofiler-sdk-cxx-filesystem
            GTest::gtest
            GTest::gtest_main
            Threads::Threads)
add_dependencies(codeobj-memfd-reader-tests rcmf-test-publisher rcmf-c-header-test)

install(
    TARGETS rcmf-test-publisher
    DESTINATION ${RCMF_TEST_BIN_DIR}
    COMPONENT tests)

# TSAN requires ASLR disabled: setarch $(uname -m) -R.
rocprofiler_add_unit_test(
    TARGET codeobj-memfd-reader-tests
    SOURCES reader_test.cpp reader_protocol_test.cpp
    ENVIRONMENT
        "LD_LIBRARY_PATH=${PROJECT_BINARY_DIR}/${CMAKE_INSTALL_LIBDIR}:${CMAKE_LIBRARY_OUTPUT_DIRECTORY}:${CMAKE_INSTALL_PREFIX}/${CMAKE_INSTALL_LIBDIR}:$ENV{LD_LIBRARY_PATH}"
    )
