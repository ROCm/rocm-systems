#
# Tests for the out-of-process code-object reader
#

rocprofiler_deactivate_clang_tidy()

find_package(Threads REQUIRED)

set(RCOT_FIXTURE_INCLUDE "${PROJECT_SOURCE_DIR}/source/lib/rocprofiler-sdk-codeobj")
set(RCOT_PUBLIC_INCLUDE "${PROJECT_SOURCE_DIR}/source/include")
set(RCOT_TEST_BIN_DIR "${CMAKE_INSTALL_DATAROOTDIR}/${PACKAGE_NAME}/tests/unit-tests/bin")

add_library(rcot-test-xxh64 OBJECT ${RCOT_FIXTURE_INCLUDE}/xxh64.cpp)
target_include_directories(rcot-test-xxh64 PRIVATE ${RCOT_FIXTURE_INCLUDE}
                                                   ${RCOT_PUBLIC_INCLUDE})
target_link_libraries(rcot-test-xxh64
                      PRIVATE rocprofiler-sdk::rocprofiler-sdk-build-flags)

function(rcot_add_fixture target)
    add_executable(${target} fixture.cpp $<TARGET_OBJECTS:rcot-test-xxh64>)
    target_include_directories(${target} PRIVATE ${RCOT_FIXTURE_INCLUDE}
                                                 ${RCOT_PUBLIC_INCLUDE})
    target_link_libraries(${target} PRIVATE rocprofiler-sdk::rocprofiler-sdk-build-flags
                                            Threads::Threads)
    target_link_options(${target} PRIVATE -Wl,--export-dynamic)
    target_compile_definitions(${target} PRIVATE ${ARGN})
endfunction()

function(rcot_add_undef_fixture target)
    add_library(${target} SHARED undef_fixture.cpp)
    target_include_directories(${target} PRIVATE ${RCOT_FIXTURE_INCLUDE})
    target_link_libraries(${target} PRIVATE rocprofiler-sdk::rocprofiler-sdk-build-flags)
    target_compile_definitions(${target} PRIVATE ${ARGN})
    set_target_properties(${target} PROPERTIES LIBRARY_OUTPUT_DIRECTORY
                                               "${CMAKE_RUNTIME_OUTPUT_DIRECTORY}")
endfunction()

rcot_add_fixture(rcot-test-fixture)
rcot_add_fixture(rcot-test-rdebug-fixture RCOT_FIXTURE_R_DEBUG_ONLY=1)
rcot_add_fixture(rcot-test-no-registry-fixture RCOT_FIXTURE_NO_REGISTRY=1)
rcot_add_fixture(rcot-test-bss-fixture RCOT_FIXTURE_LARGE_BSS=1)
rcot_add_fixture(rcot-test-page-fixture RCOT_FIXTURE_PAGE_REGISTRY=1)
rcot_add_fixture(rcot-test-inactive-rdebug-fixture RCOT_FIXTURE_INACTIVE_R_DEBUG=1)

add_library(rcot-test-registry SHARED fixture.cpp $<TARGET_OBJECTS:rcot-test-xxh64>)
target_include_directories(rcot-test-registry PRIVATE ${RCOT_FIXTURE_INCLUDE}
                                                      ${RCOT_PUBLIC_INCLUDE})
target_compile_definitions(rcot-test-registry PRIVATE RCOT_FIXTURE_SHARED=1)
target_link_libraries(
    rcot-test-registry PRIVATE rocprofiler-sdk::rocprofiler-sdk-build-flags
                               Threads::Threads)
set_target_properties(rcot-test-registry PROPERTIES LIBRARY_OUTPUT_DIRECTORY
                                                    "${CMAKE_RUNTIME_OUTPUT_DIRECTORY}")

add_executable(rcot-test-dlopen-fixture dlopen_fixture.cpp)
target_link_libraries(
    rcot-test-dlopen-fixture PRIVATE rocprofiler-sdk::rocprofiler-sdk-build-flags
                                     ${CMAKE_DL_LIBS})

rcot_add_undef_fixture(rcot-test-undef-registry)
rcot_add_undef_fixture(rcot-test-zero-registry RCOT_ZERO_REGISTRY=1)
rcot_add_undef_fixture(rcot-test-offset-registry RCOT_EMPTY_REGISTRY=1)
rcot_add_undef_fixture(rcot-test-packed-registry RCOT_EMPTY_REGISTRY=1)
add_executable(rcot-test-function-fixture undef_fixture.cpp)
target_include_directories(rcot-test-function-fixture PRIVATE ${RCOT_FIXTURE_INCLUDE})
target_compile_definitions(rcot-test-function-fixture PRIVATE RCOT_FUNCTION_REGISTRY=1
                                                              RCOT_FUNCTION_EXECUTABLE=1)
target_link_libraries(rcot-test-function-fixture
                      PRIVATE rocprofiler-sdk::rocprofiler-sdk-build-flags)
target_link_options(rcot-test-function-fixture PRIVATE -Wl,--export-dynamic)
target_link_options(rcot-test-packed-registry PRIVATE -Wl,-z,noseparate-code
                    "-Wl,-T,${CMAKE_CURRENT_SOURCE_DIR}/offset_registry.ld")
target_link_options(rcot-test-offset-registry PRIVATE
                    "-Wl,-T,${CMAKE_CURRENT_SOURCE_DIR}/offset_registry.ld")
set_property(
    TARGET rcot-test-offset-registry rcot-test-packed-registry
    APPEND
    PROPERTY LINK_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/offset_registry.ld")

set(RCOT_FIXTURE_TARGETS
    rcot-test-fixture
    rcot-test-rdebug-fixture
    rcot-test-no-registry-fixture
    rcot-test-bss-fixture
    rcot-test-page-fixture
    rcot-test-inactive-rdebug-fixture
    rcot-test-registry
    rcot-test-dlopen-fixture
    rcot-test-undef-registry
    rcot-test-zero-registry
    rcot-test-offset-registry
    rcot-test-packed-registry
    rcot-test-function-fixture)

set(RCOT_TEST_SOURCES reader_test.cpp)
add_executable(codeobj-reader-tests ${RCOT_TEST_SOURCES}
                                    $<TARGET_OBJECTS:rcot-test-xxh64>)
target_include_directories(
    codeobj-reader-tests PRIVATE ${RCOT_FIXTURE_INCLUDE} ${RCOT_PUBLIC_INCLUDE}
                                 ${PROJECT_SOURCE_DIR}/source/lib)
target_compile_definitions(
    codeobj-reader-tests
    PRIVATE RCOT_FIXTURE_BINARY_DIR="${CMAKE_RUNTIME_OUTPUT_DIRECTORY}")
target_link_libraries(
    codeobj-reader-tests
    PRIVATE rocprofiler-sdk::rocprofiler-sdk-codeobj
            rocprofiler-sdk::rocprofiler-sdk-build-flags
            rocprofiler-sdk::rocprofiler-sdk-memcheck
            rocprofiler-sdk::rocprofiler-sdk-cxx-filesystem
            GTest::gtest
            GTest::gtest_main
            ${CMAKE_DL_LIBS})
add_dependencies(codeobj-reader-tests ${RCOT_FIXTURE_TARGETS})
target_link_options(codeobj-reader-tests PRIVATE -Wl,--export-dynamic)

add_library(rcot-c-header-test OBJECT c_header_test.c)
target_include_directories(rcot-c-header-test PRIVATE ${RCOT_PUBLIC_INCLUDE})
target_compile_options(rcot-c-header-test PRIVATE -Wall -Wextra -Werror)
set_target_properties(rcot-c-header-test PROPERTIES C_STANDARD 11 C_STANDARD_REQUIRED ON)
add_dependencies(codeobj-reader-tests rcot-c-header-test)

install(
    TARGETS ${RCOT_FIXTURE_TARGETS}
    DESTINATION ${RCOT_TEST_BIN_DIR}
    COMPONENT tests)

# TSAN tests must run with ASLR disabled: setarch $(uname -m) -R.
rocprofiler_add_unit_test(
    TARGET codeobj-reader-tests
    SOURCES ${RCOT_TEST_SOURCES}
    ENVIRONMENT
        "LD_LIBRARY_PATH=${PROJECT_BINARY_DIR}/${CMAKE_INSTALL_LIBDIR}:${CMAKE_LIBRARY_OUTPUT_DIRECTORY}:${CMAKE_INSTALL_PREFIX}/${CMAKE_INSTALL_LIBDIR}:$ENV{LD_LIBRARY_PATH}"
    )
