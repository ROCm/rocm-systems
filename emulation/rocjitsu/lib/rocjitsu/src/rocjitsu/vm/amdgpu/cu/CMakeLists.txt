# Copyright (c) 2025-2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# BVH result registers expose intermediate rounding directly.
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    set_source_files_properties(
        graphics/bvh_intersection.cpp
        PROPERTIES COMPILE_OPTIONS "-ffp-contract=off;-frounding-math"
    )
endif()

rj_add_object_library(rocjitsu_cu_objects
    arithmetic_policy.cpp
    buffer_format.cpp
    cluster_lds_multicast.cpp
    compute_unit.cpp
    graphics/bvh_intersection.cpp
    graphics/image_completion.cpp
    graphics/image_memory.cpp
    graphics/image_msaa.cpp
    gws_device.cpp
    hwreg.cpp
    image_addressing.cpp
    instruction_timing.cpp
    lds_stack.cpp
    memory_pipeline.cpp
    memory_wait_scoreboard.cpp
    shader_engine.cpp
    vgpr_writeback.cpp
    wavefront.cpp
    wavefront_slot.cpp
)
target_link_libraries(rocjitsu_cu_objects PUBLIC rj_arith)

# Use the same built-in AMDGPU providers for ISA traits, CU construction and
# explicit instantiation. Only factory translation units include this list.
get_property(_cu_providers GLOBAL PROPERTY RJ_BUILTIN_AMDGPU_ISA_PROVIDERS)
set(_cu_headers "")
foreach(_provider IN LISTS _cu_providers)
    get_target_property(_header ${_provider} RJ_ISA_PROVIDER_HEADER)
    get_filename_component(_dir "${_header}" DIRECTORY)
    string(
        APPEND _cu_headers
        "#include \"${_dir}/isa.h\"\n#include \"${_header}\"\n"
    )
endforeach()
file(
    GENERATE OUTPUT
        "${CMAKE_CURRENT_BINARY_DIR}/include/rocjitsu/cu_providers.inc"
    CONTENT "${_cu_headers}"
)
target_include_directories(
    rocjitsu_cu_objects
    PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/include"
)

# Standalone drivers use the AMDGPU execution registry. Simulator images
# supply the combined AMDGPU/RISC-V registry before resolving this archive.
add_library(rocjitsu_cu_execution STATIC)
# Compile shared inline code with the same flags as the CU objects.
# Drivers in a parent directory do not inherit rocjitsu's directory settings.
target_compile_features(rocjitsu_cu_execution PUBLIC cxx_std_20)
target_compile_options(
    rocjitsu_cu_execution
    INTERFACE ${RJ_HOST_CPU_COMPILE_OPTION} ${RJ_SANITIZER_COMPILE_OPTIONS}
)
target_link_options(
    rocjitsu_cu_execution
    INTERFACE ${RJ_HOST_CPU_LINK_OPTION} ${RJ_SANITIZER_LINK_OPTIONS}
)
target_compile_definitions(
    rocjitsu_cu_execution
    INTERFACE ${RJ_HEADER_DEFINITIONS}
)
target_sources(
    rocjitsu_cu_execution
    PRIVATE
        $<TARGET_OBJECTS:rocjitsu_wait_counter_policy>
        $<TARGET_OBJECTS:rocjitsu_waitcheck_target>
)
# ComputeUnitCore's public header constructs the host-policy-specific default
# plugin group, so standalone drivers need its selected implementation too.
target_link_libraries(
    rocjitsu_cu_execution
    PRIVATE
        rocjitsu_cu_objects
        rocjitsu_amdgpu_memory
        rocjitsu_analysis_internal
        rocjitsu_amdgpu_isa_registry
        simdojo
    PUBLIC
        rj_arith
        rocjitsu_execution_plugin_group
        rocjitsu_host_arrays
        simdojo_headers
        rocm_runtime::runtime_headers
)
target_include_directories(
    rocjitsu_cu_execution
    PUBLIC
        $<BUILD_INTERFACE:${ROCJITSU_INCLUDE_DIR}>
        $<BUILD_INTERFACE:${ROCJITSU_SRC_DIR}>
        $<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}/include>
)
