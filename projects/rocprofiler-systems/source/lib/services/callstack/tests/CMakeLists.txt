# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

add_library(
    callstack-service-tests
    OBJECT
    test_module_map.cpp
    test_module_stream.cpp
    test_ring_table.cpp
    test_sampler.cpp
    test_snapshot_codec.cpp
    test_snapshot_ring.cpp
    test_symbol_table.cpp
    test_symbolizer.cpp
)

target_link_libraries(
    callstack-service-tests
    PRIVATE
        rocprofiler-systems-googletest-library
        rocprofiler-systems::rocprofiler-systems-callstack-service
)
