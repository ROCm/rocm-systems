# Copyright (c) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# Compile FlatBuffers schemas into C++ headers and embed the simulation config
# schema as a string constant for runtime JSON parsing.

set(GENERATED_DIR ${PROJECT_BINARY_DIR}/generated)
set(_flatc_dir "${GENERATED_DIR}/flatc")
file(MAKE_DIRECTORY "${_flatc_dir}")

set(_config_schema "${PROJECT_SOURCE_DIR}/schemas/simulation_config.fbs")
set(GENERATED_HEADERS)
foreach(schema_name simulation_config checkpoint)
    set(schema "${PROJECT_SOURCE_DIR}/schemas/${schema_name}.fbs")
    set(header "${schema_name}_generated.h")
    # checkpoint.fbs imports simulation_config.fbs.
    set(schema_deps "${schema}")
    if(schema_name STREQUAL "checkpoint")
        list(APPEND schema_deps "${_config_schema}")
    endif()
    add_custom_command(
        OUTPUT "${_flatc_dir}/${header}"
        COMMAND
            $<TARGET_FILE:flatc> --cpp -I "${PROJECT_SOURCE_DIR}/schemas" -o
            "${_flatc_dir}" "${schema}"
        DEPENDS flatc ${schema_deps}
        COMMENT "Compiling FlatBuffers schema: ${schema_name}.fbs"
        VERBATIM
    )
    # flatc rewrites its output even when the generated accessors are identical.
    add_custom_command(
        OUTPUT "${GENERATED_DIR}/${header}"
        COMMAND
            ${CMAKE_COMMAND} -E copy_if_different "${_flatc_dir}/${header}"
            "${GENERATED_DIR}/${header}"
        DEPENDS "${_flatc_dir}/${header}"
        VERBATIM
    )
    list(APPEND GENERATED_HEADERS "${GENERATED_DIR}/${header}")
endforeach()

add_custom_target(flatbuffers_schemas DEPENDS ${GENERATED_HEADERS})

# embedded_schema.h is generated at configure time. Edits to simulation_config.fbs
# must also rerun CMake so the runtime JSON parser and flatc-generated accessors
# use the same table layout.
set_property(
    DIRECTORY
    APPEND
    PROPERTY CMAKE_CONFIGURE_DEPENDS "${_config_schema}"
)
# Embed simulation_config.fbs as a C++ string constant so the library can parse
# JSON configs without locating the schema file at runtime. file(CONFIGURE)
# preserves the header timestamp when the embedded text is unchanged.
file(READ "${_config_schema}" _schema_content)
file(
    CONFIGURE
    OUTPUT "${GENERATED_DIR}/embedded_schema.h"
    CONTENT
        [=[
// Auto-generated from simulation_config.fbs — do not edit.
#pragma once
namespace rocjitsu {
inline constexpr const char kEmbeddedSchema[] = R"rjschema(
@_schema_content@)rjschema";
} // namespace rocjitsu
]=]
    @ONLY
)
