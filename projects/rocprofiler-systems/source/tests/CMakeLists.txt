# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

set(UNIT_TEST_OBJECTS
    $<TARGET_OBJECTS:lib-common-tests>
    $<TARGET_OBJECTS:lib-common-units-tests>
    $<TARGET_OBJECTS:trace-cache-tests>
    $<TARGET_OBJECTS:core-collection-tests>
    $<TARGET_OBJECTS:demangler-tests>
    $<TARGET_OBJECTS:containers-tests>
    $<TARGET_OBJECTS:threads-service-tests>
    $<TARGET_OBJECTS:callstack-service-tests>
    $<TARGET_OBJECTS:tracing-config-tests>
    $<TARGET_OBJECTS:control-session-scope-tests>
    $<TARGET_OBJECTS:control-roctx-trigger-tests>
    $<TARGET_OBJECTS:control-waitable-posix-tests>
    $<TARGET_OBJECTS:control-waitable-steady-tests>
    $<TARGET_OBJECTS:trace-period-config-tests>
    $<TARGET_OBJECTS:packet-framing-tests>
    $<TARGET_OBJECTS:perfetto-engine-tests>
    $<TARGET_OBJECTS:perfetto-sinks-tests>
    $<TARGET_OBJECTS:emission-handshake-tls-contract-tests>
    $<TARGET_OBJECTS:output-format-tests>
    $<TARGET_OBJECTS:output-summary-tests>
    $<TARGET_OBJECTS:parse-numeric-range-tests>
    $<TARGET_OBJECTS:process-environment-tests>
    $<TARGET_OBJECTS:rank-passes-filter-tests>
    $<TARGET_OBJECTS:state-tests>
    $<TARGET_OBJECTS:library-checker-tests>
    $<TARGET_OBJECTS:perf-tests>
    $<TARGET_OBJECTS:wall-clock-report-tests>
    $<TARGET_OBJECTS:sampling-cpu-clock-report-tests>
    $<TARGET_OBJECTS:categories-tests>
    $<TARGET_OBJECTS:progress-tests>
    $<TARGET_OBJECTS:logger-tests>
    $<TARGET_OBJECTS:parser-tests>
    $<TARGET_OBJECTS:lib-components-tests>
    $<TARGET_OBJECTS:library-collector-slot-tests>
    $<TARGET_OBJECTS:library-source-factory-tests>
    $<TARGET_OBJECTS:lib-coverage-tests>
    $<TARGET_OBJECTS:rocprofiler-sdk-components-unit-tests>
    $<TARGET_OBJECTS:buffered-domains-unit-tests>
    $<TARGET_OBJECTS:callback-domains-unit-tests>
    $<$<TARGET_EXISTS:bin-common-tests>:$<TARGET_OBJECTS:bin-common-tests>>
    $<$<TARGET_EXISTS:rocsys-tests>:$<TARGET_OBJECTS:rocsys-tests>>
    $<$<TARGET_EXISTS:instrument-tests>:$<TARGET_OBJECTS:instrument-tests>>
    $<TARGET_OBJECTS:avail-tests>
)

list(APPEND UNIT_TEST_OBJECTS $<TARGET_OBJECTS:amd-smi-backend-tests>)
list(APPEND UNIT_TEST_OBJECTS $<TARGET_OBJECTS:pmc-amd-smi-provider-tests>)
list(APPEND UNIT_TEST_OBJECTS $<TARGET_OBJECTS:pmc-gpu-reader-tests>)
list(APPEND UNIT_TEST_OBJECTS $<TARGET_OBJECTS:pmc-nic-reader-tests>)
list(APPEND UNIT_TEST_OBJECTS $<TARGET_OBJECTS:pmc-cpu-reader-tests>)
list(APPEND UNIT_TEST_OBJECTS $<TARGET_OBJECTS:procfs-backend-tests>)
list(APPEND UNIT_TEST_OBJECTS $<TARGET_OBJECTS:posix-backend-tests>)
list(APPEND UNIT_TEST_OBJECTS $<TARGET_OBJECTS:hipfile-backend-tests>)
list(APPEND UNIT_TEST_OBJECTS $<TARGET_OBJECTS:papi-backend-tests>)
list(APPEND UNIT_TEST_OBJECTS $<TARGET_OBJECTS:pmc-hipfile-reader-tests>)
list(APPEND UNIT_TEST_OBJECTS $<TARGET_OBJECTS:pmc-pollers-tests>)
list(APPEND UNIT_TEST_OBJECTS $<TARGET_OBJECTS:papi-counter-service-tests>)
list(
    APPEND UNIT_TEST_OBJECTS
    $<$<TARGET_EXISTS:rocprofiler-sdk-backend-tests>:$<TARGET_OBJECTS:rocprofiler-sdk-backend-tests>>
)
set(_rocprofsys_have_sdk_pmc_tests FALSE)

if(
    (ROCPROFSYS_ROCM_VERSION_MAJOR GREATER 6)
    OR (
        ROCPROFSYS_ROCM_VERSION_MAJOR EQUAL 6
        AND ROCPROFSYS_ROCM_VERSION_MINOR GREATER_EQUAL 4
    )
)
    set(_rocprofsys_have_sdk_pmc_tests TRUE)
endif()

list(
    APPEND UNIT_TEST_OBJECTS
    $<$<BOOL:${_rocprofsys_have_sdk_pmc_tests}>:$<TARGET_OBJECTS:pmc-sdk-pmc-reader-tests>>
)

add_executable(rocprof-sys-unit-tests ${UNIT_TEST_OBJECTS})

target_link_libraries(
    rocprof-sys-unit-tests
    PRIVATE
        rocprofiler-systems-googletest-library
        rocprofiler-systems-common-library
        rocprofiler-systems-core-library
        rocprofiler-systems::rocprofiler-systems-binary
        rocprofiler-systems::rocprofiler-systems-parser
        rocprofiler-systems::rocprofiler-systems-threads-service
        $<$<TARGET_EXISTS:rocprofiler-systems-bin-common>:rocprofiler-systems::rocprofiler-systems-bin-common>
        $<$<TARGET_EXISTS:rocprofiler-systems-rocsys-core>:rocprofiler-systems::rocprofiler-systems-rocsys-core>
        rocprofiler-systems::rocprofiler-systems-interface-library
        trace-cache-tests-sqlite
)

target_include_directories(
    rocprof-sys-unit-tests
    PRIVATE ${PROJECT_SOURCE_DIR}/source/lib/rocprof-sys ${PROJECT_SOURCE_DIR}/source/lib
)

# Do NOT link rocprofiler-systems-object-library into unit tests.
# It contains library.cpp whose static initializers instantiate thread_data /
# thread_deleter, causing a TSan deadlock during atexit.
get_target_property(_ut_libs rocprof-sys-unit-tests LINK_LIBRARIES)

if(_ut_libs MATCHES "rocprofiler-systems-object-library")
    message(
        FATAL_ERROR
        "rocprof-sys-unit-tests must NOT link rocprofiler-systems-object-library. "
    )
endif()
