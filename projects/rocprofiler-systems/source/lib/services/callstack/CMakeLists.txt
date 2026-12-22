# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

add_library(rocprofiler-systems-callstack-service STATIC)
add_library(
    rocprofiler-systems::rocprofiler-systems-callstack-service
    ALIAS rocprofiler-systems-callstack-service
)

target_sources(
    rocprofiler-systems-callstack-service
    PRIVATE
        ${CMAKE_CURRENT_LIST_DIR}/dl_module_watcher.cpp
        ${CMAKE_CURRENT_LIST_DIR}/dwarf_unwinder.cpp
        ${CMAKE_CURRENT_LIST_DIR}/module_map.cpp
        ${CMAKE_CURRENT_LIST_DIR}/reader.cpp
        ${CMAKE_CURRENT_LIST_DIR}/sampler.cpp
        ${CMAKE_CURRENT_LIST_DIR}/signal_capture.cpp
        ${CMAKE_CURRENT_LIST_DIR}/streaming_pipeline.cpp
        ${CMAKE_CURRENT_LIST_DIR}/symbols/symbol_table.cpp
        ${CMAKE_CURRENT_LIST_DIR}/symbols/symbolizer.cpp
    PUBLIC
        ${CMAKE_CURRENT_LIST_DIR}/chunk_framer.hpp
        ${CMAKE_CURRENT_LIST_DIR}/clock_kind.hpp
        ${CMAKE_CURRENT_LIST_DIR}/display_name.hpp
        ${CMAKE_CURRENT_LIST_DIR}/dl_module_watcher.hpp
        ${CMAKE_CURRENT_LIST_DIR}/dwarf_unwinder.hpp
        ${CMAKE_CURRENT_LIST_DIR}/flat_tid_map.hpp
        ${CMAKE_CURRENT_LIST_DIR}/frame_limits.hpp
        ${CMAKE_CURRENT_LIST_DIR}/frame_trie.hpp
        ${CMAKE_CURRENT_LIST_DIR}/machine_snapshot.hpp
        ${CMAKE_CURRENT_LIST_DIR}/module_map.hpp
        ${CMAKE_CURRENT_LIST_DIR}/perf_regs.hpp
        ${CMAKE_CURRENT_LIST_DIR}/reader.hpp
        ${CMAKE_CURRENT_LIST_DIR}/records.hpp
        ${CMAKE_CURRENT_LIST_DIR}/ring_table.hpp
        ${CMAKE_CURRENT_LIST_DIR}/sampler.hpp
        ${CMAKE_CURRENT_LIST_DIR}/self_exe.hpp
        ${CMAKE_CURRENT_LIST_DIR}/signal_capture.hpp
        ${CMAKE_CURRENT_LIST_DIR}/snapshot_codec.hpp
        ${CMAKE_CURRENT_LIST_DIR}/snapshot_ring.hpp
        ${CMAKE_CURRENT_LIST_DIR}/streaming_pipeline.hpp
        ${CMAKE_CURRENT_LIST_DIR}/symbols/symbol_name.hpp
        ${CMAKE_CURRENT_LIST_DIR}/symbols/symbol_table.hpp
        ${CMAKE_CURRENT_LIST_DIR}/symbols/symbolizer.hpp
        ${CMAKE_CURRENT_LIST_DIR}/temporal_diff_filter.hpp
        ${CMAKE_CURRENT_LIST_DIR}/time.hpp
        ${CMAKE_CURRENT_LIST_DIR}/types.hpp
        ${CMAKE_CURRENT_LIST_DIR}/unwind_mode.hpp
)

target_include_directories(
    rocprofiler-systems-callstack-service
    PUBLIC $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/source/lib>
)

# rt: timer_create is in librt before glibc 2.34.
target_link_libraries(
    rocprofiler-systems-callstack-service
    PUBLIC
        $<BUILD_INTERFACE:rocprofiler-systems::rocprofiler-systems-common-library>
        $<BUILD_INTERFACE:rocprofiler-systems::rocprofiler-systems-elfutils>
        $<BUILD_INTERFACE:rocprofiler-systems::rocprofiler-systems-threads-service>
    PRIVATE
        $<BUILD_INTERFACE:rocprofiler-systems::rocprofiler-systems-logger>
        $<BUILD_INTERFACE:rocprofiler-systems::rocprofiler-systems-compile-options>
        $<BUILD_INTERFACE:rocprofiler-systems::rocprofiler-systems-sanitizer>
        $<BUILD_INTERFACE:rocprofiler-systems::rocprofiler-systems-threading>
        rt
)

if(ROCPROFSYS_BUILD_TESTING)
    add_subdirectory(tests)
endif()
