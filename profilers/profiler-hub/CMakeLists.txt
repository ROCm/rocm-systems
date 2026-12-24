# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

cmake_minimum_required(VERSION 3.25 FATAL_ERROR)

# Version lives in VERSION file.
file(
    STRINGS "${CMAKE_CURRENT_SOURCE_DIR}/VERSION"
    FULL_VERSION_STRING
    LIMIT_COUNT 1
)

# file(STRINGS) does not register its input as a configure dependency, so editing
# VERSION alone would leave the old version baked into an existing build tree.
set_property(
    DIRECTORY
    APPEND
    PROPERTY CMAKE_CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/VERSION"
)
# Only MAJOR.MINOR.PATCH is passed to project(); any trailing pre-release suffix
# stays in FULL_VERSION_STRING for reporting.
if(NOT FULL_VERSION_STRING MATCHES "^([0-9]+)\\.([0-9]+)\\.([0-9]+)")
    message(
        FATAL_ERROR
        "VERSION must begin with MAJOR.MINOR.PATCH (found '${FULL_VERSION_STRING}')"
    )
endif()

set(PROFILER_HUB_VERSION "${CMAKE_MATCH_1}.${CMAKE_MATCH_2}.${CMAKE_MATCH_3}")

project(profiler-hub VERSION ${PROFILER_HUB_VERSION})

message(
    STATUS
    "[${PROJECT_NAME}] version ${PROJECT_VERSION_MAJOR}.${PROJECT_VERSION_MINOR}.${PROJECT_VERSION_PATCH} (${FULL_VERSION_STRING})"
)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)

# ------------------------------------------------------------ #
# Build Options
# ------------------------------------------------------------ #

option(PROFILER_HUB_BUILD_TESTS "Build unit tests" ON)
option(PROFILER_HUB_BUILD_BENCHMARKS "Build performance benchmarks" OFF)
option(PROFILER_HUB_BUILD_EXAMPLES "Build examples" ON)
option(PROFILER_HUB_ENABLE_LOGGING "Enable logging" OFF)
option(PROFILER_HUB_ENABLE_ROCPD_V2 "Read legacy rocpd schema 2 traces" ON)
option(PROFILER_HUB_ENABLE_ROCPD_V3 "Read rocpd schema 3 traces" ON)
option(PROFILER_HUB_ENABLE_PYTORCH_KINETO "Read PyTorch Kineto traces" ON)
option(PROFILER_HUB_ENABLE_COVERAGE "Enable code coverage" OFF)
option(
    PH_USE_NOMUTEX_OPTIMIZATION
    "Open SQLite connections without the per-connection mutex. Faster, but every connection must then be used by one thread at a time (pooled connections are; a standalone reader_t or writer shared between threads is not)."
    ON
)
option(
    PROFILER_HUB_FETCH_DEPENDENCIES
    "Download missing or unsuitable dependencies at configure time"
    OFF
)

if(PROFILER_HUB_BUILD_TESTS)
    enable_testing()
endif()

include(GNUInstallDirs)

# ------------------------------------------------------------ #
# Version
# ------------------------------------------------------------ #

# The VERSION file is the single source of truth for the library version.
# project() above is populated from that file, and CMake then sets
# profiler-hub_VERSION_{MAJOR,MINOR,PATCH} and profiler-hub_VERSION.

# ------------------------------------------------------------ #
# Object Library (compiled once, used by both shared and static)
# ------------------------------------------------------------ #

add_library(profiler-hub-objects OBJECT)
set_target_properties(
    profiler-hub-objects
    PROPERTIES POSITION_INDEPENDENT_CODE ON
)

# get_storage_version() reports the library version. project() above sets
# profiler-hub_VERSION_{MAJOR,MINOR,PATCH} from the VERSION file.
target_compile_definitions(
    profiler-hub-objects
    PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:PROFILER_HUB_VERSION_MAJOR=${profiler-hub_VERSION_MAJOR}>
        $<$<COMPILE_LANGUAGE:CXX>:PROFILER_HUB_VERSION_MINOR=${profiler-hub_VERSION_MINOR}>
        $<$<COMPILE_LANGUAGE:CXX>:PROFILER_HUB_VERSION_PATCH=${profiler-hub_VERSION_PATCH}>
)

if(PH_USE_NOMUTEX_OPTIMIZATION)
    target_compile_definitions(
        profiler-hub-objects
        PRIVATE PH_USE_NOMUTEX_OPTIMIZATION
    )
endif()

target_compile_definitions(
    profiler-hub-objects
    PRIVATE
        PROFILER_HUB_ENABLE_ROCPD_V2=$<BOOL:${PROFILER_HUB_ENABLE_ROCPD_V2}>
        PROFILER_HUB_ENABLE_ROCPD_V3=$<BOOL:${PROFILER_HUB_ENABLE_ROCPD_V3}>
        PROFILER_HUB_ENABLE_PYTORCH_KINETO=$<BOOL:${PROFILER_HUB_ENABLE_PYTORCH_KINETO}>
)

target_compile_options(
    profiler-hub-objects
    PRIVATE
        $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:
        -Wall
        -Wextra
        -Wshadow
        -Wvla
        -Wpedantic
        -Wconversion # Warn on implicit type conversions
        -Wsign-conversion # Warn on sign conversions
        -Wnon-virtual-dtor # Warn if class with virtual functions has non-virtual dtor
        -Woverloaded-virtual # Warn if you override a virtual function incorrectly
        -Wnull-dereference # Warn if null pointer is dereferenced
        >
)

# ------------------------------------------------------------ #
# Public API
# ------------------------------------------------------------ #

add_subdirectory(include/cpp)

# Old-path forwarding headers; remove in a future release.
list(
    APPEND profiler-hub_public_headers
    ${CMAKE_CURRENT_SOURCE_DIR}/include/writer.hpp
    ${CMAKE_CURRENT_SOURCE_DIR}/include/reader.hpp
    ${CMAKE_CURRENT_SOURCE_DIR}/include/storage.hpp
    ${CMAKE_CURRENT_SOURCE_DIR}/include/trimmer.hpp
    ${CMAKE_CURRENT_SOURCE_DIR}/include/version.hpp
    ${CMAKE_CURRENT_SOURCE_DIR}/include/writer_types.hpp
    ${CMAKE_CURRENT_SOURCE_DIR}/include/reader_types.hpp
    ${CMAKE_CURRENT_SOURCE_DIR}/include/shared_types.hpp
)

list(
    APPEND profiler-hub_public_headers
    ${CMAKE_CURRENT_SOURCE_DIR}/include/c/profiler_hub.h
    ${CMAKE_CURRENT_SOURCE_DIR}/include/c/profiler_hub_trim.h
    ${CMAKE_CURRENT_SOURCE_DIR}/include/c/profiler_hub_types.h
)

file(REMOVE_RECURSE ${CMAKE_BINARY_DIR}/include/profiler-hub)
foreach(HEADER_FILE ${profiler-hub_public_headers})
    file(
        RELATIVE_PATH
        HEADER_REL
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${HEADER_FILE}
    )
    configure_file(
        ${HEADER_FILE}
        ${CMAKE_BINARY_DIR}/include/profiler-hub/${HEADER_REL}
        COPYONLY
    )
endforeach()

target_include_directories(
    profiler-hub-objects
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_BINARY_DIR}/include>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)

# ------------------------------------------------------------ #
# CMake modules
# ------------------------------------------------------------ #

set(CMAKE_MODULE_PATH ${CMAKE_CURRENT_LIST_DIR}/cmake ${CMAKE_MODULE_PATH})

# ------------------------------------------------------------ #
# Code Coverage
# ------------------------------------------------------------ #

include(coverage)

if(PROFILER_HUB_ENABLE_COVERAGE)
    profiler_hub_add_coverage_flags(profiler-hub-objects)
endif()

# ------------------------------------------------------------ #
# Schema from rocprofiler-sdk-rocpd
# ------------------------------------------------------------ #

set(SQL_SCHEMA_DIR ${CMAKE_CURRENT_LIST_DIR}/source/data_storage/schema)
set(SQL_SCHEMA_BINARY_DIR ${CMAKE_CURRENT_BINARY_DIR}/source/data_storage/)

include(rocprofiler-sdk-rocpd)

target_include_directories(
    profiler-hub-objects
    PRIVATE ${SQL_SCHEMA_BINARY_DIR}
)

# ------------------------------------------------------------ #
# SQLite3
# ------------------------------------------------------------ #

include(sqlite3)
target_link_libraries(profiler-hub-objects PRIVATE profiler-hub-sqlite3)

# ------------------------------------------------------------ #
# fmt
# ------------------------------------------------------------ #

include(fmt)
target_link_libraries(profiler-hub-objects PRIVATE fmt::fmt)

# ------------------------------------------------------------ #
# spdlog
# ------------------------------------------------------------ #

include(spdlog)
target_link_libraries(profiler-hub-objects PRIVATE spdlog::spdlog)

# ------------------------------------------------------------ #
# nlohmann_json
# ------------------------------------------------------------ #

include(nlohmann_json)
target_link_libraries(profiler-hub-objects PRIVATE nlohmann_json::nlohmann_json)

# ------------------------------------------------------------ #
# zlib
# ------------------------------------------------------------ #

if(PROFILER_HUB_ENABLE_PYTORCH_KINETO)
    include(zlib)
    target_link_libraries(profiler-hub-objects PRIVATE ZLIB::ZLIB)
endif()

# ------------------------------------------------------------ #
# Source
# ------------------------------------------------------------ #

find_package(Threads REQUIRED)
add_subdirectory(source)

target_include_directories(
    profiler-hub-writer-objects
    PRIVATE ${SQL_SCHEMA_BINARY_DIR}
)

# ------------------------------------------------------------ #
# Logging
# ------------------------------------------------------------ #

if(PROFILER_HUB_ENABLE_LOGGING)
    target_compile_definitions(
        profiler-hub-objects
        PRIVATE $<$<COMPILE_LANGUAGE:CXX>:PROFILER_HUB_ENABLE_LOGGING=1>
    )
else()
    target_compile_definitions(
        profiler-hub-objects
        PRIVATE $<$<COMPILE_LANGUAGE:CXX>:PROFILER_HUB_ENABLE_LOGGING=0>
    )
endif()

# ------------------------------------------------------------ #
# Shared and Static Libraries
# ------------------------------------------------------------ #

add_library(
    profiler-hub
    SHARED
    $<TARGET_OBJECTS:profiler-hub-objects>
    $<TARGET_OBJECTS:profiler-hub-writer-objects>
)
add_library(
    profiler-hub-static
    STATIC
    $<TARGET_OBJECTS:profiler-hub_queries>
    $<TARGET_OBJECTS:profiler-hub-objects>
    $<TARGET_OBJECTS:profiler-hub-writer-objects>
)
if(WIN32)
    set_target_properties(profiler-hub PROPERTIES WINDOWS_EXPORT_ALL_SYMBOLS ON)
    # On MSVC, profiler-hub.lib is the DLL import library; keep the static
    # archive under a distinct name so consumers link the shared library.
    set_target_properties(
        profiler-hub-static
        PROPERTIES OUTPUT_NAME profiler-hub-static
    )
else()
    set_target_properties(
        profiler-hub-static
        PROPERTIES OUTPUT_NAME profiler-hub
    )
endif()

if(TARGET profiler-hub-sqlite3-shared)
    set_target_properties(profiler-hub PROPERTIES INSTALL_RPATH "$ORIGIN")
endif()

# Embed semantic version + ABI version on the shared library so that
# libprofiler-hub.so.<MAJOR> is the SONAME and libprofiler-hub.so.<MAJOR>.<MINOR>.<PATCH>
# is the actual file, with both symlinks installed alongside libprofiler-hub.so.
set_target_properties(
    profiler-hub
    PROPERTIES VERSION ${PROJECT_VERSION} SOVERSION ${PROJECT_VERSION_MAJOR}
)

foreach(_target profiler-hub profiler-hub-static)
    target_compile_features(${_target} PUBLIC cxx_std_20)
    target_include_directories(
        ${_target}
        PUBLIC
            $<BUILD_INTERFACE:${CMAKE_BINARY_DIR}/include>
            $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    )

    # Link against the object library itself (not just its
    # $<TARGET_OBJECTS:>) so its PRIVATE dependencies (fmt, spdlog,
    # nlohmann_json, sqlite3, queries, rocprofiler-sdk-rocpd) are inherited
    # as usage requirements of profiler-hub-objects instead of being
    # re-declared here. $<BUILD_INTERFACE:> keeps that reference out of
    # ${_target}'s own link requirements in the installed export: for a
    # STATIC library, an un-guarded PRIVATE dependency is copied into
    # INTERFACE_LINK_LIBRARIES (the well-known reason install(EXPORT) needs
    # $<BUILD_INTERFACE:> for in-tree-only deps), and the same guard is
    # required for the SHARED target too, because install(EXPORT)'s
    # export-set validation for a SHARED library inspects its raw PRIVATE
    # link dependencies directly rather than the (normally unpopulated)
    # INTERFACE_LINK_LIBRARIES property.
    target_link_libraries(
        ${_target}
        PRIVATE $<BUILD_INTERFACE:profiler-hub-objects>
    )

    if(PROFILER_HUB_ENABLE_COVERAGE)
        target_link_options(
            ${_target}
            PRIVATE ${PROFILER_HUB_COVERAGE_LINK_FLAGS}
        )
    endif()
endforeach()

# The installed archive contains the objects of locally built static dependencies.
# Resolve externally provided libraries only for consumers of the static component.
set(profiler_hub_static_iface_libs "")
set(profiler_hub_static_find_dependencies "")
set(_profiler_hub_static_deps fmt spdlog Threads)
if(TARGET profiler-hub-sqlite3-shared)
    list(
        APPEND profiler_hub_static_iface_libs
        "$<INSTALL_INTERFACE:profiler-hub::profiler-hub-sqlite3-shared>"
    )
else()
    list(APPEND _profiler_hub_static_deps SQLite3)
endif()
if(CMAKE_DL_LIBS)
    list(
        APPEND profiler_hub_static_iface_libs
        "$<INSTALL_INTERFACE:${CMAKE_DL_LIBS}>"
    )
endif()
if(PROFILER_HUB_ENABLE_PYTORCH_KINETO)
    list(APPEND _profiler_hub_static_deps ZLIB)
endif()
foreach(_dep ${_profiler_hub_static_deps})
    if(_dep STREQUAL "SQLite3")
        set(_profiler_hub_dep_target SQLite::SQLite3)
    else()
        set(_profiler_hub_dep_target "${_dep}::${_dep}")
    endif()
    get_target_property(
        _profiler_hub_dep_imported
        ${_profiler_hub_dep_target}
        IMPORTED
    )
    get_target_property(_profiler_hub_dep_type ${_profiler_hub_dep_target} TYPE)
    if(
        NOT _profiler_hub_dep_imported
        AND _profiler_hub_dep_type STREQUAL "STATIC_LIBRARY"
    )
        target_sources(
            profiler-hub-static
            PRIVATE $<TARGET_OBJECTS:${_profiler_hub_dep_target}>
        )
    else()
        list(
            APPEND profiler_hub_static_iface_libs
            "$<INSTALL_INTERFACE:${_profiler_hub_dep_target}>"
        )
        string(
            APPEND profiler_hub_static_find_dependencies
            "find_package(${_dep} QUIET)\n"
            "if(NOT TARGET ${_profiler_hub_dep_target})\n"
            "    list(APPEND profiler-hub_static_MISSING_DEPENDENCIES \"${_dep}\")\n"
            "endif()\n"
        )
    endif()
endforeach()
unset(_profiler_hub_static_deps)
unset(_profiler_hub_dep_target)
unset(_profiler_hub_dep_type)
unset(_profiler_hub_dep_imported)
set_target_properties(
    profiler-hub-static
    PROPERTIES INTERFACE_LINK_LIBRARIES "${profiler_hub_static_iface_libs}"
)

# ------------------------------------------------------------ #
# Install package support
# ------------------------------------------------------------ #

include(CMakePackageConfigHelpers)

set(CMAKE_INSTALL_DEFAULT_COMPONENT_NAME profiler-hub)
set(PACKAGE_NAME "profiler-hub")

install(
    TARGETS ${PACKAGE_NAME}
    EXPORT ${PACKAGE_NAME}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
)

install(
    DIRECTORY ${CMAKE_BINARY_DIR}/include/${PACKAGE_NAME}
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
    COMPONENT profiler-hub
    FILES_MATCHING
    PATTERN "*.hpp"
    PATTERN "*.h"
)

install(
    TARGETS ${PACKAGE_NAME}-static
    EXPORT ${PACKAGE_NAME}
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR} COMPONENT profiler-hub
)

install(
    EXPORT ${PACKAGE_NAME}
    FILE ${PACKAGE_NAME}-targets.cmake
    NAMESPACE ${PACKAGE_NAME}::
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/${PACKAGE_NAME}
    COMPONENT profiler-hub
)

set(INCLUDE_INSTALL_DIR ${CMAKE_INSTALL_INCLUDEDIR})
set(LIB_INSTALL_DIR ${CMAKE_INSTALL_LIBDIR})

# Built from profiler_hub_static_iface_libs's accompanying
# profiler_hub_static_find_dependencies (see the comment above that loop): a
# conditional find_package(... QUIET) per real, IMPORTED target that
# profiler-hub-static's INTERFACE_LINK_LIBRARIES references, resolving each
# before profiler-hub-targets.cmake is included so the static target links if
# requested. A miss records the dependency name and clears
# profiler-hub_static_FOUND instead of aborting - profiler-hub_FOUND (the
# shared/default component) is untouched either way.
if(NOT profiler_hub_static_find_dependencies STREQUAL "")
    set(PROFILER_HUB_FIND_DEPENDENCIES
        "set(profiler-hub_static_MISSING_DEPENDENCIES \"\")\n${profiler_hub_static_find_dependencies}if(profiler-hub_static_MISSING_DEPENDENCIES)\n    set(profiler-hub_static_FOUND 0)\nelse()\n    set(profiler-hub_static_FOUND 1)\nendif()\n"
    )
else()
    set(PROFILER_HUB_FIND_DEPENDENCIES
        "set(profiler-hub_static_MISSING_DEPENDENCIES \"\")\nset(profiler-hub_static_FOUND 1)\n"
    )
endif()

configure_package_config_file(
    ${CMAKE_CURRENT_SOURCE_DIR}/cmake/profiler-hub-config.cmake.in
    ${CMAKE_CURRENT_BINARY_DIR}/${CMAKE_INSTALL_LIBDIR}/cmake/${PACKAGE_NAME}/${PACKAGE_NAME}-config.cmake
    INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/${PACKAGE_NAME}
    PATH_VARS INCLUDE_INSTALL_DIR LIB_INSTALL_DIR
)

write_basic_package_version_file(
    ${CMAKE_CURRENT_BINARY_DIR}/${CMAKE_INSTALL_LIBDIR}/cmake/${PACKAGE_NAME}/${PACKAGE_NAME}-config-version.cmake
    VERSION ${profiler-hub_VERSION}
    COMPATIBILITY SameMinorVersion
)

install(
    FILES
        ${CMAKE_CURRENT_BINARY_DIR}/${CMAKE_INSTALL_LIBDIR}/cmake/${PACKAGE_NAME}/${PACKAGE_NAME}-config.cmake
        ${CMAKE_CURRENT_BINARY_DIR}/${CMAKE_INSTALL_LIBDIR}/cmake/${PACKAGE_NAME}/${PACKAGE_NAME}-config-version.cmake
        ${CMAKE_CURRENT_SOURCE_DIR}/cmake/Find${PACKAGE_NAME}.cmake
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/${PACKAGE_NAME}
    COMPONENT profiler-hub
)

# ------------------------------------------------------------ #
# Build tree support
# ------------------------------------------------------------ #

export(
    TARGETS ${PACKAGE_NAME}
    NAMESPACE ${PACKAGE_NAME}::
    FILE ${CMAKE_CURRENT_BINARY_DIR}/${PACKAGE_NAME}-targets.cmake
)

file(
    WRITE ${CMAKE_CURRENT_BINARY_DIR}/${PACKAGE_NAME}-config.cmake
    "include_guard(DIRECTORY)
set(${PACKAGE_NAME}_INCLUDE_DIR \"${CMAKE_BINARY_DIR}/include\")
set(${PACKAGE_NAME}_LIB_DIR \"${CMAKE_CURRENT_BINARY_DIR}\")
include(\"\${CMAKE_CURRENT_LIST_DIR}/${PACKAGE_NAME}-targets.cmake\")
"
)

file(
    COPY
        ${CMAKE_CURRENT_BINARY_DIR}/${CMAKE_INSTALL_LIBDIR}/cmake/${PACKAGE_NAME}/${PACKAGE_NAME}-config-version.cmake
        ${CMAKE_CURRENT_SOURCE_DIR}/cmake/Find${PACKAGE_NAME}.cmake
    DESTINATION ${CMAKE_CURRENT_BINARY_DIR}
)

# Registry entries are for standalone builds; a parent project's build must not write one.
if(PROJECT_IS_TOP_LEVEL)
    set(CMAKE_EXPORT_PACKAGE_REGISTRY ON)
    export(PACKAGE ${PACKAGE_NAME})
endif()

# ------------------------------------------------------------ #
# Clang-Tidy Custom Target
# ------------------------------------------------------------ #

find_program(
    CLANG_TIDY_EXE
    NAMES clang-tidy clang-tidy-18 clang-tidy-17 clang-tidy-16
)

if(CLANG_TIDY_EXE)
    message(STATUS "clang-tidy found: ${CLANG_TIDY_EXE}")

    # Collect source files for clang-tidy
    file(
        GLOB_RECURSE PROFILER_HUB_CLANG_TIDY_SOURCES
        ${CMAKE_SOURCE_DIR}/source/*.cpp
        ${CMAKE_SOURCE_DIR}/source/*.hpp
        ${CMAKE_SOURCE_DIR}/include/*.hpp
    )

    add_custom_target(
        clang-tidy
        COMMAND
            ${CLANG_TIDY_EXE} -p ${CMAKE_BINARY_DIR}
            --extra-arg=-I${CMAKE_BINARY_DIR}/include
            --config-file=${CMAKE_SOURCE_DIR}/.clang-tidy
            ${PROFILER_HUB_CLANG_TIDY_SOURCES}
        WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
        COMMENT "Running clang-tidy static analysis..."
        VERBATIM
    )

    # Target to run clang-tidy with automatic fixes
    add_custom_target(
        clang-tidy-fix
        COMMAND
            ${CLANG_TIDY_EXE} -p ${CMAKE_BINARY_DIR}
            --extra-arg=-I${CMAKE_BINARY_DIR}/include
            --config-file=${CMAKE_SOURCE_DIR}/.clang-tidy --fix --fix-errors
            ${PROFILER_HUB_CLANG_TIDY_SOURCES}
        WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
        COMMENT "Running clang-tidy with auto-fix..."
        VERBATIM
    )
else()
    message(
        STATUS
        "clang-tidy not found - clang-tidy target will not be available"
    )
endif()

# ------------------------------------------------------------ #
# Tests and Benchmarks
# ------------------------------------------------------------ #

if(PROFILER_HUB_BUILD_TESTS OR PROFILER_HUB_BUILD_BENCHMARKS)
    add_subdirectory(tests)
endif()

if(PROFILER_HUB_BUILD_EXAMPLES)
    add_subdirectory(examples/clients)
endif()
