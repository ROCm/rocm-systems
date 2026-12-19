# SPDX-License-Identifier: MIT
get_property(enabled_languages GLOBAL PROPERTY ENABLED_LANGUAGES)
if(NOT HIP IN_LIST enabled_languages)
    include(CheckLanguage)
    check_language(HIP)
    if(NOT CMAKE_HIP_COMPILER)
        message(STATUS "Skipping the SQTT marker kernels (HIP compiler unavailable)")
        return()
    endif()
endif()
enable_language(HIP)

# The pass must match the LLVM that compiles the kernels.
file(REAL_PATH "${CMAKE_HIP_COMPILER}" compiler)
get_filename_component(compiler_bin "${compiler}" DIRECTORY)
find_library(
    MARKER_TRACE_PLUGIN sqtt-marker
    HINTS "${compiler_bin}/../lib"
    NO_DEFAULT_PATH)
find_path(
    MARKER_TRACE_PLUGIN_INCLUDE amd_sqtt_marker/sqtt_marker.h
    HINTS "${compiler_bin}/../include"
    NO_DEFAULT_PATH)
if(NOT MARKER_TRACE_PLUGIN OR NOT MARKER_TRACE_PLUGIN_INCLUDE)
    message(
        STATUS
            "Skipping the SQTT marker workloads (marker compiler pass or headers unavailable)"
        )
    return()
endif()

set(marker_options -O2 "-fpass-plugin=${MARKER_TRACE_PLUGIN}" -Xclang=-mllvm
                   -Xclang=-sqtt-marker-scope-cu=-1)
# A pass from a different LLVM build can exist on disk but fail to load. Compile and link
# the small marker kernel with the selected HIP compiler, including on build hosts.
try_compile(
    marker_compiler_supported "${CMAKE_CURRENT_BINARY_DIR}/compiler-check"
    "${CMAKE_CURRENT_SOURCE_DIR}/markers_app.hip"
    CMAKE_FLAGS "-DINCLUDE_DIRECTORIES:STRING=${MARKER_TRACE_PLUGIN_INCLUDE}"
                "-DCMAKE_HIP_STANDARD=17"
    COMPILE_DEFINITIONS -DAMD_SQTT_MARKER_ENABLE=1 ${marker_options})
if(NOT marker_compiler_supported)
    message(
        STATUS
            "Skipping the SQTT marker workloads (HIP compiler cannot build with the marker pass)"
        )
    return()
endif()

foreach(app markers_app markers_demo)
    add_executable(${app} ${app}.hip)
    set_target_properties(${app} PROPERTIES HIP_STANDARD 17 HIP_STANDARD_REQUIRED ON)
    target_include_directories(${app} PRIVATE "${MARKER_TRACE_PLUGIN_INCLUDE}")
    target_compile_definitions(${app} PRIVATE AMD_SQTT_MARKER_ENABLE=1)
    target_compile_options(${app} PRIVATE ${marker_options})
    set_source_files_properties(${app}.hip PROPERTIES OBJECT_DEPENDS
                                                      "${MARKER_TRACE_PLUGIN}")
endforeach()
