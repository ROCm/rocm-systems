# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

set(trace_cache_sources
    ${CMAKE_CURRENT_LIST_DIR}/cache_manager.cpp
    ${CMAKE_CURRENT_LIST_DIR}/buffer_storage.cpp
    ${CMAKE_CURRENT_LIST_DIR}/call_tree_output.cpp
    ${CMAKE_CURRENT_LIST_DIR}/collection_sink.cpp
    ${CMAKE_CURRENT_LIST_DIR}/callstack_decoder.cpp
    ${CMAKE_CURRENT_LIST_DIR}/data_types.cpp
    ${CMAKE_CURRENT_LIST_DIR}/discovery.cpp
    ${CMAKE_CURRENT_LIST_DIR}/metadata_registry.cpp
    ${CMAKE_CURRENT_LIST_DIR}/post_processor.cpp
    ${CMAKE_CURRENT_LIST_DIR}/perfetto_processor.cpp
    ${CMAKE_CURRENT_LIST_DIR}/sampling_cpu_clock_processor.cpp
    ${CMAKE_CURRENT_LIST_DIR}/unified_memory_processor.cpp
    ${CMAKE_CURRENT_LIST_DIR}/wall_clock_processor.cpp
)

target_sources(rocprofiler-systems-core-library PRIVATE ${trace_cache_sources})

target_link_libraries(
    rocprofiler-systems-core-library
    PRIVATE rocprofiler-systems::rocprofiler-systems-callstack-service
)

target_include_directories(
    rocprofiler-systems-core-library
    PUBLIC ${CMAKE_CURRENT_LIST_DIR}
)

if(ROCPROFSYS_BUILD_TESTING)
    add_subdirectory(tests)
endif()
