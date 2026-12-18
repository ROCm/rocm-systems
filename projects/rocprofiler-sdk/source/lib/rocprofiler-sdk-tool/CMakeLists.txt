#
# Tool library used by rocprofiler
#

rocprofiler_activate_clang_tidy()

set(TOOL_HEADERS
    att_no_intercept.hpp
    att_no_intercept_impl.hpp
    att_code_object.hpp
    att_remap.hpp
    config.hpp
    execution_profile.hpp
    graph_stack.hpp
    helper.hpp
    kernel_dispatch_record.hpp
    kernel_filter_range.hpp
    kernel_iteration_filter.hpp
    stream_stack.hpp)

set(TOOL_SOURCES att_no_intercept.cpp config.cpp graph_stack.cpp kernel_filter_range.cpp
                 kernel_iteration_filter.cpp main.c stream_stack.cpp tool.cpp)

if(rocprof-trace-decoder_FOUND)
    list(APPEND TOOL_SOURCES att_no_intercept_quick_scan.cpp)
endif()

# Use the actual ABI declarations. A monorepo build needs only the sibling header.
# Standalone SDK packages may supply it via the remapper install prefix.
find_path(
    remapper_INCLUDE_DIR
    NAMES remapper.h
    HINTS ${remapper_ROOT}/include/remapper
          ${CMAKE_CURRENT_SOURCE_DIR}/../../../../remapper/include
          ${ROCM_PATH}/include/remapper
    PATH_SUFFIXES remapper)
mark_as_advanced(remapper_INCLUDE_DIR)

add_library(rocprofiler-sdk-tool SHARED)
if(remapper_INCLUDE_DIR)
    target_sources(rocprofiler-sdk-tool PRIVATE att_remap.cpp)
    target_include_directories(rocprofiler-sdk-tool PRIVATE ${remapper_INCLUDE_DIR})
else()
    message(STATUS "Building rocprofv3 without --att-remap (remapper.h not found)")
    target_sources(rocprofiler-sdk-tool PRIVATE att_remap_unavailable.cpp)
endif()
target_sources(rocprofiler-sdk-tool PRIVATE ${TOOL_SOURCES} ${TOOL_HEADERS})

target_link_libraries(
    rocprofiler-sdk-tool
    PRIVATE rocprofiler-sdk::rocprofiler-sdk-shared-library
            rocprofiler-sdk::rocprofiler-sdk-headers
            rocprofiler-sdk::rocprofiler-sdk-build-flags
            rocprofiler-sdk::rocprofiler-sdk-memcheck
            rocprofiler-sdk::rocprofiler-sdk-common-library
            rocprofiler-sdk::rocprofiler-sdk-output-library
            rocprofiler-sdk::rocprofiler-sdk-json
            rocprofiler-sdk::rocprofiler-sdk-cereal
            rocprofiler-sdk::rocprofiler-sdk-perfetto
            rocprofiler-sdk::rocprofiler-sdk-otf2
            rocprofiler-sdk::rocprofiler-sdk-dw
            rocprofiler-sdk::rocprofiler-sdk-amd-comgr
            rocprofiler-sdk::rocprofiler-sdk-att-parser
            rocprofiler-sdk::rocprofiler-sdk-sqlite3
            ${CMAKE_DL_LIBS})

if(rocprof-trace-decoder_FOUND)
    target_link_libraries(rocprofiler-sdk-tool
                          PRIVATE rocprof-trace-decoder::rocprof-trace-decoder)
    target_compile_definitions(rocprofiler-sdk-tool
                               PRIVATE ROCPROFILER_ATT_QUICK_SCAN_ENABLED=1)
else()
    target_compile_definitions(rocprofiler-sdk-tool
                               PRIVATE ROCPROFILER_ATT_QUICK_SCAN_ENABLED=0)
endif()

set_target_properties(
    rocprofiler-sdk-tool
    PROPERTIES LIBRARY_OUTPUT_DIRECTORY
               ${PROJECT_BINARY_DIR}/${CMAKE_INSTALL_LIBDIR}/rocprofiler-sdk
               SOVERSION ${PROJECT_VERSION_MAJOR}
               VERSION ${PROJECT_VERSION}
               BUILD_RPATH "\$ORIGIN:\$ORIGIN/.."
               INSTALL_RPATH "\$ORIGIN:\$ORIGIN/..:\$ORIGIN/../rocm_sysdeps/lib")

install(
    TARGETS rocprofiler-sdk-tool
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/rocprofiler-sdk
    COMPONENT tools
    EXPORT rocprofiler-sdk-tool-targets)

add_subdirectory(kokkosp)
add_subdirectory(list-avail)
