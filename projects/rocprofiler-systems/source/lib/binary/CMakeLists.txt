# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

#
set(binary_sources
    ${CMAKE_CURRENT_LIST_DIR}/address_multirange.cpp
    ${CMAKE_CURRENT_LIST_DIR}/analysis.cpp
    ${CMAKE_CURRENT_LIST_DIR}/dwarf_entry.cpp
    ${CMAKE_CURRENT_LIST_DIR}/link_map.cpp
    ${CMAKE_CURRENT_LIST_DIR}/scope_filter.cpp
    ${CMAKE_CURRENT_LIST_DIR}/symbol.cpp
)

set(binary_headers
    ${CMAKE_CURRENT_LIST_DIR}/address_multirange.hpp
    ${CMAKE_CURRENT_LIST_DIR}/analysis.hpp
    ${CMAKE_CURRENT_LIST_DIR}/dwarf_entry.hpp
    ${CMAKE_CURRENT_LIST_DIR}/binary_info.hpp
    ${CMAKE_CURRENT_LIST_DIR}/link_map.hpp
    ${CMAKE_CURRENT_LIST_DIR}/scope_filter.hpp
    ${CMAKE_CURRENT_LIST_DIR}/symbol.hpp
)

add_library(rocprofiler-systems-binary-library STATIC)
add_library(
    rocprofiler-systems::rocprofiler-systems-binary
    ALIAS rocprofiler-systems-binary-library
)

target_sources(
    rocprofiler-systems-binary-library
    PRIVATE ${binary_sources} ${binary_headers}
)

target_link_libraries(
    rocprofiler-systems-binary-library
    PUBLIC
        rocprofiler-systems::rocprofiler-systems-core
        rocprofiler-systems::rocprofiler-systems-common-library
        rocprofiler-systems::rocprofiler-systems-timemory
        rocprofiler-systems::rocprofiler-systems-bfd
    PRIVATE
        rocprofiler-systems::rocprofiler-systems-headers
        rocprofiler-systems::rocprofiler-systems-compile-definitions
        rocprofiler-systems::rocprofiler-systems-logger
        rocprofiler-systems::rocprofiler-systems-fmt
        rocprofiler-systems::rocprofiler-systems-elfutils
        rocprofiler-systems::rocprofiler-systems-threading
        rocprofiler-systems::rocprofiler-systems-compile-options
        rocprofiler-systems::rocprofiler-systems-static-libgcc-optional
        rocprofiler-systems::rocprofiler-systems-static-libstdcxx-optional
        rocprofiler-systems::rocprofiler-systems-sanitizer
        $<IF:$<BOOL:${ROCPROFSYS_BUILD_LTO}>,rocprofiler-systems::rocprofiler-systems-lto,>
)

set_target_properties(
    rocprofiler-systems-binary-library
    PROPERTIES OUTPUT_NAME ${BINARY_NAME_PREFIX}-binary
)
