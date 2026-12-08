# Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT

include_guard(GLOBAL)

option(HIPFILE_USE_SANITIZERS "Build with sanitizers (Clang or GCC - see docs for a list)" OFF)
option(HIPFILE_USE_THREAD_SANITIZER "Build with -fsanitize=thread (Clang or GCC - not compatible with HIPFILE_USE_SANITIZERS)" OFF)

if(HIPFILE_USE_THREAD_SANITIZER)
    message(WARNING "TSAN has known problems with higher levels of entropy, try using `sudo sysctl vm.mmap_rnd_bits=28` if you encounter errors concerning unexpected memory mappings.")
endif()

function(hipfile_add_sanitizers target)
    if(NOT CMAKE_CXX_COMPILER_ID STREQUAL "Clang" AND NOT CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
        message(FATAL_ERROR "The sanitizers are only available with Clang and GCC")
    endif()

    if(HIPFILE_USE_SANITIZERS AND HIPFILE_USE_THREAD_SANITIZER)
        message(FATAL_ERROR "HIPFILE_USE_SANITIZERS is not compatible with HIPFILE_USE_THREAD_SANITIZER")
    endif()

    get_target_property(aliased_target "${target}" ALIASED_TARGET)
    if(aliased_target)
        set(target "${aliased_target}")
    endif()

    if(CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
        hipfile_add_clang_sanitizers(${target})
    else()
        hipfile_add_gcc_sanitizers(${target})
    endif()

    # Options for all sanitizers
    target_compile_options(${target} PRIVATE
        -fno-omit-frame-pointer
    )
endfunction()

function(hipfile_add_clang_sanitizers target)
    if(HIPFILE_USE_SANITIZERS)
        set(SANITIZER_LIST address,float-divide-by-zero,integer,leak,local-bounds,nullability,undefined,vptr)
        # unsigned-integer-overflow and unsigned-shift-base are not UB.
        # Keep -fsanitize=integer enabled, but disable both checks.
        # The ignore list turns off the implicit conversion checks in the
        # C++ standard library headers (see sanitizer-ignorelist.txt).
        target_compile_options(${target} PRIVATE
            $<$<COMPILE_LANGUAGE:CXX>:-fsanitize=${SANITIZER_LIST}>
            $<$<COMPILE_LANGUAGE:CXX>:-fno-sanitize=unsigned-integer-overflow>
            $<$<COMPILE_LANGUAGE:CXX>:-fno-sanitize=unsigned-shift-base>
            $<$<COMPILE_LANGUAGE:CXX>:-fno-sanitize-recover=${SANITIZER_LIST}>
            $<$<COMPILE_LANGUAGE:CXX>:-fsanitize-ignorelist=${CMAKE_CURRENT_FUNCTION_LIST_DIR}/sanitizer-ignorelist.txt>
        )
        target_link_options(${target} PRIVATE
            -Xarch_host -fsanitize=${SANITIZER_LIST}
            -Xarch_host -fno-sanitize=unsigned-integer-overflow
            -Xarch_host -fno-sanitize=unsigned-shift-base
            -Xarch_host -fno-sanitize-recover=${SANITIZER_LIST}
        )
    endif()

    if(HIPFILE_USE_THREAD_SANITIZER)
        target_compile_options(${target} PRIVATE
            $<$<COMPILE_LANGUAGE:CXX>:-fsanitize=thread>
        )
        target_link_options(${target} PRIVATE
            -Xarch_host -fsanitize=thread
        )
    endif()

    target_link_options(${target} PRIVATE
        -fuse-ld=lld
        --rtlib=compiler-rt
        --unwindlib=libgcc
    )
endfunction()

# GCC has no equivalent of Clang's integer (beyond the signed overflow,
# shift, and divide-by-zero checks in undefined), local-bounds, or
# nullability sanitizers. Its undefined sanitizer leaves out
# float-cast-overflow, which Clang's includes, so that's added here.
# AddressSanitizer includes LeakSanitizer.
#
# CMake links a target with HIP sources with the HIP compiler, which is
# Clang, and Clang would link its own sanitizer runtime alongside the
# GCC runtime that the C++ objects need. The target is linked as C++
# instead, so that the process has only GCC's runtime.
function(hipfile_add_gcc_sanitizers target)
    if(HIPFILE_USE_SANITIZERS)
        set(SANITIZER_LIST address,undefined,float-divide-by-zero,float-cast-overflow)
        target_compile_options(${target} PRIVATE
            $<$<COMPILE_LANGUAGE:CXX>:-fsanitize=${SANITIZER_LIST}>
            $<$<COMPILE_LANGUAGE:CXX>:-fno-sanitize-recover=all>
        )
        target_link_options(${target} PRIVATE
            -fsanitize=${SANITIZER_LIST}
        )
    endif()

    if(HIPFILE_USE_THREAD_SANITIZER)
        target_compile_options(${target} PRIVATE
            $<$<COMPILE_LANGUAGE:CXX>:-fsanitize=thread>
        )
        target_link_options(${target} PRIVATE
            -fsanitize=thread
        )
    endif()

    set_target_properties(${target} PROPERTIES LINKER_LANGUAGE CXX)
endfunction()
