#
# Duplicate rocprofiler-sdk initialization integration test
#
cmake_minimum_required(VERSION 3.21.0 FATAL_ERROR)

project(rocprofiler-sdk-tests-duplicate-sdk-initialization LANGUAGES CXX)

find_package(rocprofiler-sdk REQUIRED)

add_executable(rocprofiler-sdk-duplicate-initialization-test)
target_sources(rocprofiler-sdk-duplicate-initialization-test PRIVATE main.cpp)
target_link_libraries(rocprofiler-sdk-duplicate-initialization-test
                      PRIVATE rocprofiler-sdk::rocprofiler-sdk-headers ${CMAKE_DL_LIBS})

if(TARGET rocprofiler-sdk-test-duplicate-shared-library)
    set(_duplicate_sdk "$<TARGET_FILE:rocprofiler-sdk-test-duplicate-shared-library>")
    add_dependencies(
        rocprofiler-sdk-duplicate-initialization-test rocprofiler-sdk-shared-library
        rocprofiler-sdk-test-duplicate-shared-library)
else()
    find_package(rocprofiler-sdk-tests REQUIRED)
    set(_duplicate_sdk
        "${rocprofiler-sdk-tests_ROOT_DIR}/duplicate-sdk/librocprofiler-sdk.so")
    if(NOT EXISTS "${_duplicate_sdk}")
        message(
            FATAL_ERROR "Missing installed duplicate rocprofiler-sdk: ${_duplicate_sdk}")
    endif()
endif()

if(ROCPROFILER_MEMCHECK_PRELOAD_ENV)
    set(PRELOAD_ENV
        "${ROCPROFILER_MEMCHECK_PRELOAD_ENV}:$<TARGET_FILE:rocprofiler-sdk::rocprofiler-sdk-shared-library>"
        )
else()
    set(PRELOAD_ENV
        "LD_PRELOAD=$<TARGET_FILE:rocprofiler-sdk::rocprofiler-sdk-shared-library>")
endif()

add_test(NAME test-duplicate-sdk-initialization-execute
         COMMAND $<TARGET_FILE:rocprofiler-sdk-duplicate-initialization-test>
                 "${_duplicate_sdk}")

set(duplicate-sdk-initialization-env "${PRELOAD_ENV}" "ROCPROFILER_LIBRARY_CTOR=1")

set_tests_properties(
    test-duplicate-sdk-initialization-execute
    PROPERTIES TIMEOUT
               30
               LABELS
               "integration-tests;duplicate-sdk"
               ENVIRONMENT
               "${duplicate-sdk-initialization-env}"
               PASS_REGULAR_EXPRESSION
               "PASS: only the preloaded SDK initialized"
               FAIL_REGULAR_EXPRESSION
               "${ROCPROFILER_DEFAULT_FAIL_REGEX}|FAIL:")
