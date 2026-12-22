# Copyright (c) 2025-2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

rj_add_object_library(rocjitsu_dbt_config dbt_guest_config.cpp json_fields.cpp)
target_link_libraries(
    rocjitsu_dbt_config
    PRIVATE flatbuffers rocjitsu_ip_discovery rocjitsu_host_cpu
)
target_include_directories(rocjitsu_dbt_config PRIVATE ${GENERATED_DIR})
add_dependencies(rocjitsu_dbt_config flatbuffers_schemas)

# Pulled from the archive only when the final image supplies no provider.
add_library(rocjitsu_default_topology STATIC topology_provider.cpp)
rj_configure_target(rocjitsu_default_topology WARNINGS HIDDEN)
target_include_directories(
    rocjitsu_default_topology
    PRIVATE ${ROCJITSU_INCLUDE_DIR} ${ROCJITSU_SRC_DIR}
)
target_link_libraries(rocjitsu_default_topology PRIVATE util simdojo_headers)

rj_add_object_library(
    rocjitsu_config
    config_loader.cpp
    system_graph.cpp
    checkpoint.cpp
    effective_config.cpp
)

# Config loader depends on FlatBuffers library (for runtime JSON parsing)
# and on the generated schema headers.
target_link_libraries(
    rocjitsu_config
    PRIVATE
        flatbuffers
        rocjitsu_dbt_config
        rocjitsu_ip_discovery
        rocjitsu_default_topology
)
target_include_directories(rocjitsu_config PRIVATE ${GENERATED_DIR})
add_dependencies(rocjitsu_config flatbuffers_schemas)
