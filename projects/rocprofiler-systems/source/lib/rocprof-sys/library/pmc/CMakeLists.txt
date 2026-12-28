# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# PMC (Performance Metric Counter) Sampler Library

# Add subdirectories
add_subdirectory(common)
add_subdirectory(device_providers)
add_subdirectory(readers)
add_subdirectory(pollers)

# Source factory
set(source_factory_sources
    ${CMAKE_CURRENT_LIST_DIR}/../source_factory.hpp
    ${CMAKE_CURRENT_LIST_DIR}/../source_factory.cpp
)

# Collect all PMC sources
set(pmc_sources
    ${source_factory_sources}
    ${pmc_common_types_sources}
    ${pmc_device_provider_sources}
    ${pmc_readers_sources}
    ${pmc_pollers_sources}
)

# Create PMC library object
add_library(rocprofiler-systems-pmc-library OBJECT ${pmc_sources})

# Add AINIC support definition if available
# PUBLIC so that tests linking to this library also get the definition
if(ROCPROFSYS_BUILD_AINIC)
    target_compile_definitions(
        rocprofiler-systems-pmc-library
        PUBLIC ROCPROFSYS_BUILD_AINIC=1
    )
endif()

target_link_libraries(
    rocprofiler-systems-pmc-library
    PUBLIC
        rocprofiler-systems::rocprofiler-systems-core
        rocprofiler-systems::rocprofiler-systems-amd-smi-backend
        rocprofiler-systems::rocprofiler-systems-procfs-backend
        rocprofiler-systems::rocprofiler-systems-backend-concepts
    PRIVATE
        rocprofiler-systems::rocprofiler-systems-headers
        rocprofiler-systems::rocprofiler-systems-common-api-library
        rocprofiler-systems::rocprofiler-systems-common-library
        rocprofiler-systems::rocprofiler-systems-compile-definitions
        rocprofiler-systems::rocprofiler-systems-policies-library
        rocprofiler-systems::rocprofiler-systems-logger
        rocprofiler-systems::rocprofiler-systems-fmt
        rocprofiler-systems::rocprofiler-systems-rocm
        rocprofiler-systems::rocprofiler-systems-threading
        rocprofiler-systems::rocprofiler-systems-compile-options
        rocprofiler-systems::rocprofiler-systems-static-libgcc-optional
        rocprofiler-systems::rocprofiler-systems-static-libstdcxx-optional
        rocprofiler-systems::rocprofiler-systems-sanitizer
        $<IF:$<BOOL:${ROCPROFSYS_BUILD_LTO}>,rocprofiler-systems::rocprofiler-systems-lto,>
)

if(TARGET rocprofiler-systems::rocprofiler-systems-rocprofiler-sdk-backend)
    target_link_libraries(
        rocprofiler-systems-pmc-library
        PUBLIC rocprofiler-systems::rocprofiler-systems-rocprofiler-sdk-backend
    )
endif()

if(ROCPROFSYS_HIPFILE_SUPPORT)
    target_link_libraries(
        rocprofiler-systems-pmc-library
        PUBLIC rocprofiler-systems::rocprofiler-systems-hipfile-backend
    )
endif()
