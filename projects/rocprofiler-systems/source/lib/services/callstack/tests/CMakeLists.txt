# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# A library that the tests load with dlopen().
add_library(callstack-test-module MODULE dlopen_module.c)

add_library(
    callstack-service-tests
    OBJECT
    test_dl_module_watcher.cpp
    test_dwarf_unwinder.cpp
    test_lifecycle.cpp
    test_module_map.cpp
    test_module_stream.cpp
    test_ring_table.cpp
    test_sampler.cpp
    test_signal_capture.cpp
    test_snapshot_codec.cpp
    test_snapshot_ring.cpp
    test_streaming_pipeline.cpp
    test_symbol_table.cpp
    test_symbolizer.cpp
)

target_link_libraries(
    callstack-service-tests
    PRIVATE
        rocprofiler-systems-googletest-library
        rocprofiler-systems::rocprofiler-systems-callstack-service
)

target_compile_definitions(
    callstack-service-tests
    PRIVATE CALLSTACK_TEST_MODULE_PATH="$<TARGET_FILE:callstack-test-module>"
)
add_dependencies(callstack-service-tests callstack-test-module)
