# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# ------------------------------------------------------------ #
# Write path
# ------------------------------------------------------------ #

# An object library of its own, because only the writer is compiled with hidden
# visibility: outside the shared library exactly the declarations marked with
# PROFILER_HUB_API can be used.
add_library(profiler-hub-writer-objects OBJECT)

# Allowed dependencies: core -> interfaces, storage -> interfaces and database. Core and
# storage meet only in interfaces; parts of one API version live in <module>/vN.
add_subdirectory(interfaces)
add_subdirectory(database)
add_subdirectory(core)
add_subdirectory(storage)

set_target_properties(
    profiler-hub-writer-objects
    PROPERTIES
        POSITION_INDEPENDENT_CODE ON
        CXX_VISIBILITY_PRESET hidden
        VISIBILITY_INLINES_HIDDEN ON
)

# Warnings and defines are those of the rest of the library. They are read when the build
# files are generated, so what the top-level CMakeLists.txt adds later is included.
target_compile_options(
    profiler-hub-writer-objects
    PRIVATE $<TARGET_PROPERTY:profiler-hub-objects,COMPILE_OPTIONS>
)
target_compile_definitions(
    profiler-hub-writer-objects
    PRIVATE $<TARGET_PROPERTY:profiler-hub-objects,COMPILE_DEFINITIONS>
)
target_include_directories(
    profiler-hub-writer-objects
    PRIVATE
        ${CMAKE_BINARY_DIR}/include
        ${CMAKE_CURRENT_LIST_DIR}/..
        ${CMAKE_CURRENT_LIST_DIR}/../common
)

target_link_libraries(
    profiler-hub-writer-objects
    PRIVATE
        profiler-hub-sqlite3
        fmt::fmt
        spdlog::spdlog
        nlohmann_json::nlohmann_json
)
