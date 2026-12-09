# Copyright (c) 2025-2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

set(ROCJITSU_INCLUDE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/include)
set(ROCJITSU_SRC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/src)

include(rj_add_object_library)
include(rj_configure_target)

# One compiled source of truth for version information. The object is embedded
# directly in librocjitsu.so so its C API remains exported despite the shared
# library's archive-hiding link option; native consumers that call the API use
# the same object through the private static archive.
add_library(rocjitsu_version_objects OBJECT src/rocjitsu/base/rj_version.cpp)
set_target_properties(
    rocjitsu_version_objects
    PROPERTIES POSITION_INDEPENDENT_CODE ON
)
target_include_directories(
    rocjitsu_version_objects
    PRIVATE ${ROCJITSU_INCLUDE_DIR} ${RJ_VERSION_INCLUDE_DIR}
)
rj_configure_target(rocjitsu_version_objects WARNINGS HIDDEN)

add_library(rocjitsu_version STATIC $<TARGET_OBJECTS:rocjitsu_version_objects>)
target_include_directories(
    rocjitsu_version
    PUBLIC
        $<BUILD_INTERFACE:${ROCJITSU_INCLUDE_DIR}>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)

add_library(rocjitsu_statistics STATIC src/rocjitsu/stats/statistics.cpp)
set_target_properties(
    rocjitsu_statistics
    PROPERTIES POSITION_INDEPENDENT_CODE ON
)
target_include_directories(
    rocjitsu_statistics
    PUBLIC $<BUILD_INTERFACE:${ROCJITSU_SRC_DIR}>
)
target_link_libraries(
    rocjitsu_statistics
    PUBLIC util
    PRIVATE rocjitsu_version Threads::Threads
)
rj_configure_target(rocjitsu_statistics WARNINGS HIDDEN)

# Small host-policy owner, usable by analysis without the simulator objects.
add_library(rocjitsu_host_cpu STATIC src/rocjitsu/base/host_cpu.cpp)
target_include_directories(rocjitsu_host_cpu PUBLIC ${ROCJITSU_SRC_DIR})
target_link_libraries(rocjitsu_host_cpu PUBLIC rj_cpu util)
rj_configure_target(rocjitsu_host_cpu WARNINGS HIDDEN)

# Core headers use caller-owned arrays with out-of-line host operations.
add_library(rocjitsu_host_arrays INTERFACE)
target_link_libraries(rocjitsu_host_arrays INTERFACE rj_array rocjitsu_host_cpu)

option(
    RJ_BUILD_CONSAN_COMPILER
    "Build the experimental offline ConSan compiler"
    OFF
)
option(
    RJ_BUILD_CONSAN_RUNTIME
    "Build the experimental standalone ConSan HSA plugin"
    OFF
)
option(
    RJ_BUILD_CONSAN_ANALYZER
    "Build the standalone offline ConSan analyzer"
    OFF
)

add_subdirectory(src/rocjitsu/code/analysis)
add_subdirectory(src/rocjitsu/code)
add_subdirectory(src/rocjitsu/code/consan)
add_subdirectory(src/rocjitsu/isa)

# Private static-analysis composition. It owns no default ISA registry: each
# final image supplies a model registry (or an execution-capable registry when
# embedding analyses in the simulator). Reuse the existing compiled objects.
set(ROCJITSU_ANALYSIS_OBJECT_LIBS
    rocjitsu_analysis
    rocjitsu_code_object
    rocjitsu_isa
)
add_library(rocjitsu_analysis_internal STATIC)
target_include_directories(
    rocjitsu_analysis_internal
    PUBLIC
        $<BUILD_INTERFACE:${ROCJITSU_INCLUDE_DIR}>
        $<BUILD_INTERFACE:${ROCJITSU_SRC_DIR}>
)
foreach(_object_lib IN LISTS ROCJITSU_ANALYSIS_OBJECT_LIBS)
    target_sources(
        rocjitsu_analysis_internal
        PRIVATE $<TARGET_OBJECTS:${_object_lib}>
    )
endforeach()
# Generated ISA headers currently include simdojo types. This is a header-only
# requirement; the simulation library is deliberately absent from the link.
target_link_libraries(
    rocjitsu_analysis_internal
    PUBLIC
        util
        Threads::Threads
        simdojo_headers
        rocjitsu_kernel_descriptor_scan
        rocjitsu_host_arrays
)
set_target_properties(
    rocjitsu_analysis_internal
    PROPERTIES POSITION_INDEPENDENT_CODE ON
)

# The checker archive owns target policies and stream analysis, and leaves ISA
# registry selection to its final consumer just like the analysis archive.
add_library(
    rocjitsu_waitcheck_internal
    STATIC
    src/rocjitsu/code/analysis/waitcheck.cpp
    $<TARGET_OBJECTS:rocjitsu_wait_counter_policy>
    $<TARGET_OBJECTS:rocjitsu_waitcheck_target>
    $<TARGET_OBJECTS:rocjitsu_waitcheck_state>
    $<TARGET_OBJECTS:rocjitsu_waitcheck_stream>
)
target_link_libraries(
    rocjitsu_waitcheck_internal
    PUBLIC rocjitsu_analysis_internal rocjitsu_amdhsa_metadata
)
set_target_properties(
    rocjitsu_waitcheck_internal
    PROPERTIES POSITION_INDEPENDENT_CODE ON
)

rj_configure_target(rocjitsu_waitcheck_internal PRIVATE_INCLUDES WARNINGS HIDDEN)

add_library(
    rocjitsu_waitcheck_api
    OBJECT
    src/rocjitsu/code/analysis/rj_waitcheck.cpp
)
set_target_properties(
    rocjitsu_waitcheck_api
    PROPERTIES POSITION_INDEPENDENT_CODE ON
)
target_link_libraries(
    rocjitsu_waitcheck_api
    PRIVATE rocjitsu_waitcheck_internal
)
rj_configure_target(rocjitsu_waitcheck_api PRIVATE_INCLUDES WARNINGS HIDDEN)

# Allocation failures propagate to the WaitCheck C and HSA boundaries. All
# intervening owners of parser, CFG and analysis state need unwind cleanup.
if(CMAKE_CXX_COMPILER_ID MATCHES "^(GNU|Clang)$")
    foreach(
        _target
        rocjitsu_waitcheck_api
        rocjitsu_waitcheck_internal
        rocjitsu_waitcheck_state
        rocjitsu_waitcheck_target
        rocjitsu_waitcheck_stream
        rocjitsu_analysis
        rocjitsu_code_object
        rocjitsu_amdhsa_metadata
        rocjitsu_kernel_descriptor_scan
    )
        target_compile_options(${_target} PRIVATE -fexceptions)
    endforeach()
    # decode_window owns temporary storage while calling a model decoder.
    set_property(
        SOURCE ${ROCJITSU_SRC_DIR}/rocjitsu/isa/decoder.cpp
        TARGET_DIRECTORY rocjitsu_isa
        APPEND PROPERTY COMPILE_OPTIONS "-fexceptions"
    )
endif()

add_library(rocjitsu_waitcheck SHARED $<TARGET_OBJECTS:rocjitsu_waitcheck_api>)
target_link_libraries(
    rocjitsu_waitcheck
    PRIVATE rocjitsu_waitcheck_internal rocjitsu_amdgpu_isa_model_registry
)
set_target_properties(rocjitsu_waitcheck PROPERTIES VERSION 1.0.0 SOVERSION 1)
rj_configure_target(rocjitsu_waitcheck PRIVATE_INCLUDES WARNINGS HIDDEN)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    set(_waitcheck_map
        ${ROCJITSU_SRC_DIR}/rocjitsu/code/analysis/rocjitsu_waitcheck.map
    )
    set_property(
        TARGET rocjitsu_waitcheck
        APPEND
        PROPERTY LINK_DEPENDS ${_waitcheck_map}
    )
    target_link_options(
        rocjitsu_waitcheck
        PRIVATE
            "LINKER:--exclude-libs,ALL"
            "LINKER:--version-script=${_waitcheck_map}"
    )
endif()

# Private base archive for code-object translation frontends. Architecture
# models and decoder factories are supplied by each frontend, so this target
# does not pull in the simulator implementation or the all-ISA registry.
set(ROCJITSU_DBT_BASE_OBJECT_LIBS
    ${ROCJITSU_ANALYSIS_OBJECT_LIBS}
    rocjitsu_code
    rocjitsu_executable
)
add_library(rocjitsu_dbt_internal STATIC)
foreach(_object_lib IN LISTS ROCJITSU_DBT_BASE_OBJECT_LIBS)
    target_sources(
        rocjitsu_dbt_internal
        PRIVATE $<TARGET_OBJECTS:${_object_lib}>
    )
endforeach()
target_link_libraries(
    rocjitsu_dbt_internal
    PUBLIC
        util
        Threads::Threads
        rocjitsu_kernel_descriptor_scan
        rocjitsu_kernarg_extension
        rocjitsu_amdhsa_metadata
        ZLIB::ZLIB
        zstd::libzstd
)
set_target_properties(
    rocjitsu_dbt_internal
    PROPERTIES POSITION_INDEPENDENT_CODE ON
)

if(RJ_BUILD_CONSAN_COMPILER)
    add_subdirectory(src/rocjitsu/code/patch/consan)
endif()

if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    # Fixed-profile gfx1250 B0-to-A0 translator. Its default registry contains
    # only the gfx1250 model provider, excluding the full simulator aggregate and
    # execution objects.
    #
    # Shared rather than static because the translation cache keys entries on the
    # build id of the module that produced them. A static archive is copied into
    # every consumer, so each would carry a different build id and none could read
    # another's entries -- which is exactly what a translation performed ahead of
    # time needs to be able to do. One shared object gives every consumer the same
    # identity, derived by the linker from emitted content, so a rebuild that
    # changes translation output invalidates the cache with nobody maintaining a
    # version number.
    add_library(
        rocjitsu_gfx1250_b0_to_a0
        SHARED
        src/rocjitsu/code/dbt/gfx1250_b0_to_a0_library.cpp
    )
    # The CDNA4-to-CDNA3 lowering downcasts to CDNA4 instruction classes. With
    # vptr checks, it references their RTTI, which only the CDNA4 model emits.
    # This library links only the gfx1250 model, so it compiles that source
    # without vptr checks.
    rj_vptr_free_sources(
        _translator_code_objects
        rocjitsu_code
        dbt/semantic/cdna4_to_cdna3.cpp
    )
    foreach(_object_lib IN LISTS ROCJITSU_DBT_BASE_OBJECT_LIBS)
        if(_object_lib STREQUAL "rocjitsu_code")
            set(_translator_objects ${_translator_code_objects})
        else()
            set(_translator_objects $<TARGET_OBJECTS:${_object_lib}>)
        endif()
        target_sources(rocjitsu_gfx1250_b0_to_a0 PRIVATE ${_translator_objects})
    endforeach()
    set_target_properties(
        rocjitsu_gfx1250_b0_to_a0
        PROPERTIES
            OUTPUT_NAME rocjitsu_gfx1250_b0_to_a0
            POSITION_INDEPENDENT_CODE ON
            VERSION ${PROJECT_VERSION}
            SOVERSION ${PROJECT_VERSION_MAJOR}
    )
    target_link_libraries(
        rocjitsu_gfx1250_b0_to_a0
        PRIVATE
            rocjitsu_cdna5_model_registry
            ZLIB::ZLIB
            zstd::libzstd
            rocjitsu_kernel_descriptor_scan
            rocjitsu_kernarg_extension
            rocjitsu_amdhsa_metadata
            simdojo_headers
            util
            Threads::Threads
    )
    rj_configure_target(
        rocjitsu_gfx1250_b0_to_a0
        PRIVATE_INCLUDES
        WARNINGS
        HIDDEN
    )
    # --build-id is load bearing: the translation cache keys every entry on this
    # note. Without it the store finds no identity for the translator and turns
    # itself off, which would look like a cache that simply never hits.
    #
    # The version script limits exports to the private C++ interface. HIDDEN
    # above only governs this target's own sources; the object libraries linked in
    # are not built that way, so unscripted this library exports 126 symbols.
    set(_gfx1250_map ${CMAKE_CURRENT_SOURCE_DIR}/rocjitsu_gfx1250_b0_to_a0.map)
    set_property(
        TARGET rocjitsu_gfx1250_b0_to_a0
        APPEND
        PROPERTY LINK_DEPENDS ${_gfx1250_map}
    )
    target_link_options(
        rocjitsu_gfx1250_b0_to_a0
        PRIVATE
            "LINKER:--build-id=sha1"
            "LINKER:--version-script=${_gfx1250_map}"
    )
endif()

add_subdirectory(src/rocjitsu/vm)
add_subdirectory(src/rocjitsu/kmd)
add_subdirectory(src/rocjitsu/config)
add_subdirectory(src/rocjitsu/hooks)
add_subdirectory(src/rocjitsu/vmm)
