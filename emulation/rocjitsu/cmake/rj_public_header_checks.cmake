# Copyright (c) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# Compile a public header as the sole project include, without linking its implementation.
include(CheckCSourceCompiles)
include(CMakePushCheckState)

function(rj_public_header_checks prefix header include_target)
    foreach(option IN ITEMS -std=c23 -std=c2x)
        cmake_push_check_state(RESET)
        set(CMAKE_REQUIRED_FLAGS "${option} -pedantic-errors")
        string(MAKE_C_IDENTIFIER "${option}" option_id)
        check_c_source_compiles(
            "constexpr int value = 0; int main(void) { return value; }"
            RJ_C23_${option_id}
        )
        cmake_pop_check_state()
        if(RJ_C23_${option_id})
            set(c23_option "${option}")
            break()
        endif()
    endforeach()
    set(languages cpp)
    if(c23_option)
        list(APPEND languages c)
    else()
        message(
            STATUS
            "${prefix}: skipping C23 header check (constexpr unavailable)"
        )
    endif()
    foreach(extension IN LISTS languages)
        set(source "${CMAKE_CURRENT_BINARY_DIR}/${prefix}.${extension}")
        file(WRITE "${source}" "#include \"${header}\"\n")
        add_library(${prefix}_${extension} OBJECT "${source}")
        target_link_libraries(${prefix}_${extension} PRIVATE ${include_target})
        if(extension STREQUAL c)
            target_compile_options(
                ${prefix}_${extension}
                PRIVATE "${c23_option}" -pedantic-errors
            )
        else()
            set_target_properties(
                ${prefix}_${extension}
                PROPERTIES
                    CXX_STANDARD 17
                    CXX_STANDARD_REQUIRED ON
                    CXX_EXTENSIONS OFF
            )
        endif()
        rj_configure_target(${prefix}_${extension} WARNINGS)
    endforeach()
endfunction()
