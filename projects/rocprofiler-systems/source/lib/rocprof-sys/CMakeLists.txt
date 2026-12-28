# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# ------------------------------------------------------------------------------#
#
# rocprofiler-systems object library
#
# ------------------------------------------------------------------------------#

add_library(rocprofiler-systems-object-library OBJECT)
add_library(
    rocprofiler-systems::rocprofiler-systems-object-library
    ALIAS rocprofiler-systems-object-library
)

target_sources(
    rocprofiler-systems-object-library
    PRIVATE
        ${CMAKE_CURRENT_LIST_DIR}/library.cpp
        ${CMAKE_CURRENT_LIST_DIR}/regions.cpp
        ${CMAKE_CURRENT_LIST_DIR}/progress.cpp
        ${CMAKE_CURRENT_LIST_DIR}/api.cpp
        ${CMAKE_CURRENT_LIST_DIR}/timeout.cpp
        ${CMAKE_CURRENT_LIST_DIR}/api.hpp
)

add_subdirectory(library)

target_link_libraries(
    rocprofiler-systems-object-library
    PRIVATE
        rocprofiler-systems::rocprofiler-systems-core
        rocprofiler-systems::rocprofiler-systems-binary
        rocprofiler-systems::rocprofiler-systems-headers
        rocprofiler-systems::rocprofiler-systems-common-api-library
        rocprofiler-systems::rocprofiler-systems-common-library
        rocprofiler-systems::rocprofiler-systems-compile-definitions
        rocprofiler-systems::rocprofiler-systems-containers
        rocprofiler-systems::rocprofiler-systems-policies-library
        rocprofiler-systems::rocprofiler-systems-logger
        rocprofiler-systems::rocprofiler-systems-fmt
        rocprofiler-systems::rocprofiler-systems-json
        rocprofiler-systems::rocprofiler-systems-timemory
        rocprofiler-systems::rocprofiler-systems-perfetto
        rocprofiler-systems::rocprofiler-systems-mpi
        rocprofiler-systems::rocprofiler-systems-ucx
        rocprofiler-systems::rocprofiler-systems-libva
        rocprofiler-systems::rocprofiler-systems-rocm
        rocprofiler-systems::rocprofiler-systems-papi-counter-service
        rocprofiler-systems::rocprofiler-systems-posix-backend
        rocprofiler-systems::rocprofiler-systems-threads-service
        rocprofiler-systems::rocprofiler-systems-threading
        rocprofiler-systems::rocprofiler-systems-compile-options
        rocprofiler-systems::rocprofiler-systems-static-libgcc-optional
        rocprofiler-systems::rocprofiler-systems-static-libstdcxx-optional
        rocprofiler-systems::rocprofiler-systems-sanitizer
        $<IF:$<BOOL:${ROCPROFSYS_BUILD_LTO}>,rocprofiler-systems::rocprofiler-systems-lto,>
)

if(TARGET rocprofiler-systems::rocprofiler-systems-rocprofiler-sdk-backend)
    target_link_libraries(
        rocprofiler-systems-object-library
        PRIVATE rocprofiler-systems::rocprofiler-systems-rocprofiler-sdk-backend
    )
endif()

# Preserve frame pointers so that libunwind can reliably unwind through
# this code when the causal profiling sampling signal fires.
target_compile_options(
    rocprofiler-systems-object-library
    PRIVATE $<$<CXX_COMPILER_ID:Clang,AppleClang>:-fno-omit-frame-pointer>
)

# ------------------------------------------------------------------------------#
#
# rocprofiler-systems static library
#
# ------------------------------------------------------------------------------#

add_library(
    rocprofiler-systems-static-library
    STATIC
    $<TARGET_OBJECTS:rocprofiler-systems-object-library>
)

target_sources(
    rocprofiler-systems-static-library
    PRIVATE $<TARGET_OBJECTS:rocprofiler-systems-pmc-library>
)

add_library(
    rocprofiler-systems::librocprofiler-systems-static
    ALIAS rocprofiler-systems-static-library
)

target_link_libraries(
    rocprofiler-systems-static-library
    PRIVATE
        rocprofiler-systems::rocprofiler-systems-interface-library
        rocprofiler-systems::rocprofiler-systems-core
        rocprofiler-systems::rocprofiler-systems-binary
        rocprofiler-systems::rocprofiler-systems-threads-service
)

# The PMC objects are consumed via $<TARGET_OBJECTS>, so the backend target has to be
# attached to the final libraries as well to carry hipFile's headers and compile
# definitions. It contributes no link-time dependency on libhipfile; the wrapper
# dlopen's it at first sample.
if(ROCPROFSYS_HIPFILE_SUPPORT)
    target_link_libraries(
        rocprofiler-systems-static-library
        PRIVATE rocprofiler-systems::rocprofiler-systems-hipfile-backend
    )
endif()

target_link_libraries(
    rocprofiler-systems-static-library
    PRIVATE rocprofiler-systems::rocprofiler-systems-papi-counter-service
)

set_target_properties(
    rocprofiler-systems-static-library
    PROPERTIES OUTPUT_NAME ${BINARY_NAME_PREFIX}
)

# ------------------------------------------------------------------------------#
#
# rocprofiler-systems shared library
#
# ------------------------------------------------------------------------------#

add_library(
    rocprofiler-systems-shared-library
    SHARED
    $<TARGET_OBJECTS:rocprofiler-systems-object-library>
)

target_sources(
    rocprofiler-systems-shared-library
    PRIVATE $<TARGET_OBJECTS:rocprofiler-systems-pmc-library>
)

add_library(
    rocprofiler-systems::librocprofiler-systems-shared
    ALIAS rocprofiler-systems-shared-library
)
add_library(
    rocprofiler-systems::rocprofiler-systems-library
    ALIAS rocprofiler-systems-shared-library
)

target_link_libraries(
    rocprofiler-systems-shared-library
    PRIVATE
        rocprofiler-systems::rocprofiler-systems-interface-library
        rocprofiler-systems::rocprofiler-systems-core
        rocprofiler-systems::rocprofiler-systems-binary
        rocprofiler-systems::rocprofiler-systems-threads-service
)

if(ROCPROFSYS_HIPFILE_SUPPORT)
    target_link_libraries(
        rocprofiler-systems-shared-library
        PRIVATE rocprofiler-systems::rocprofiler-systems-hipfile-backend
    )
endif()

target_link_libraries(
    rocprofiler-systems-shared-library
    PRIVATE rocprofiler-systems::rocprofiler-systems-papi-counter-service
)

target_link_options(
    rocprofiler-systems-shared-library
    PRIVATE "LINKER:--exclude-libs=ALL"
)

set_target_properties(
    rocprofiler-systems-shared-library
    PROPERTIES
        OUTPUT_NAME ${BINARY_NAME_PREFIX}
        VERSION ${PROJECT_VERSION}
        SOVERSION ${PROJECT_VERSION_MAJOR}
        INSTALL_RPATH "${ROCPROFSYS_LIB_INSTALL_RPATH}"
)

rocprofiler_systems_strip_target(rocprofiler-systems-shared-library)

install(
    TARGETS rocprofiler-systems-shared-library
    DESTINATION ${CMAKE_INSTALL_LIBDIR}
    OPTIONAL
)
