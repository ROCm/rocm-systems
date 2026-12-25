# Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT

# Set compiler flags on target based on compilers being used on sources
#
# Usage:
#   hipfile_set_compiler_flags(<target> [NO_SAFE_BUFFERS])
#
#   NO_SAFE_BUFFERS     Don't harden the standard library or warn about
#                       unsafe buffer usage
#
# NOTE: HIPFILE_WERROR sets the target's COMPILE_WARNING_AS_ERROR
#       property rather than adding -Werror, so CMake's
#       --compile-no-warning-as-error option turns it off. With
#       HIPFILE_WERROR off, the property keeps the value
#       CMAKE_COMPILE_WARNING_AS_ERROR gave it, so setting that turns it
#       on for every target, including third-party ones.

include_guard(GLOBAL)

include(CheckLinkerFlag)
include(HipFileClangCompilerOptions)
include(HipFileGNUCompilerOptions)
include(HipFileSanitizers)

# Off by default so a superproject build is never broken by a warning from
# a compiler version that hipFile hasn't been tested with. CI turns it on.
option(HIPFILE_WERROR "Treat compiler warnings as errors in hipFile targets" OFF)

check_linker_flag(CXX "-Wl,-z,noexecstack" HIPFILE_LINKER_SUPPORTS_NOEXECSTACK)

function(hipfile_set_compiler_flags target)
    cmake_parse_arguments(arg "NO_SAFE_BUFFERS" "" "" ${ARGN})

    get_target_property(sources ${target} SOURCES)
    foreach(source IN LISTS sources)
        get_source_file_property(language ${source} LANGUAGE)
        # CMake HIP language prior to 3.28 only supports AMD, so change LANGUAGE to CUDA for HIP files
        if(HIPFILE_BUILD_NVIDIA_DETAIL AND CMAKE_VERSION VERSION_LESS "3.28" AND language STREQUAL HIP)
            set_source_files_properties(${source} PROPERTIES LANGUAGE "CUDA")
            set(language CUDA)
            message(STATUS "Setting ${source} LANGUAGE to CUDA because CMake < 3.28")
        endif()
        set(compiler_id "${CMAKE_${language}_COMPILER_ID}")
        set(compiler_version "${CMAKE_${language}_COMPILER_VERSION}")

        if(compiler_id STREQUAL "GNU" OR compiler_id STREQUAL "NVIDIA")
            get_hipfile_gnu_warning_flags(compiler_flags ${language} ${compiler_version})
        elseif(compiler_id STREQUAL "Clang")
            get_hipfile_clang_warning_flags(compiler_flags ${language} ${compiler_version})
        endif()
        target_compile_options(${target} PRIVATE $<$<COMPILE_LANG_AND_ID:${language},${compiler_id}>:${compiler_flags}>)
        if(HIPFILE_USE_CODE_COVERAGE)
            target_compile_options(${target} PRIVATE $<$<COMPILE_LANG_AND_ID:CXX,Clang>:-fprofile-instr-generate -fcoverage-mapping>)
            target_link_options(${target} PRIVATE $<$<COMPILE_LANG_AND_ID:CXX,Clang>:-fprofile-instr-generate>)
            target_link_options(${target} PRIVATE $<$<COMPILE_LANG_AND_ID:HIP,Clang>:-fprofile-instr-generate>)
        endif()
    endforeach()

    # Standard library hardening, with every compiler, and Clang "safe
    # buffer" warnings
    #
    #   - The hardening macros (_GLIBCXX_ASSERTIONS for libstdc++,
    #     _LIBCPP_HARDENING_MODE for libc++) make standard library
    #     containers and views check their bounds at run time. Each library
    #     ignores the other's macro.
    #   - Clang's -Wunsafe-buffer-usage warnings steer code toward
    #     bounds-aware types like std::span. GCC has no equivalent. See
    #     https://clang.llvm.org/docs/SafeBuffers.html
    #
    # NO_SAFE_BUFFERS turns off both. The examples use it, since they're also
    # built as C++17 when installed and can't use std::span.
    #
    # C++ only, since HIP kernels use raw pointers by necessity, and device
    # code can't call the standard library's assertion handlers.
    #
    # CMake puts these definitions ahead of CMAKE_CXX_FLAGS on the command
    # line, so a -D or -U for either macro in CMAKE_CXX_FLAGS overrides them.
    # Defining _LIBCPP_HARDENING_MODE there with a different value also draws
    # a macro redefinition warning, which is an error with HIPFILE_WERROR.
    if(NOT arg_NO_SAFE_BUFFERS)
        target_compile_definitions(${target} PRIVATE
            $<$<COMPILE_LANGUAGE:CXX>:_GLIBCXX_ASSERTIONS>
            $<$<COMPILE_LANGUAGE:CXX>:_LIBCPP_HARDENING_MODE=_LIBCPP_HARDENING_MODE_FAST>
        )
        target_compile_options(${target} PRIVATE
            $<$<COMPILE_LANG_AND_ID:CXX,Clang>:-Wunsafe-buffer-usage -fsafe-buffer-usage-suggestions>
        )
    endif()

    if(HIPFILE_WERROR)
        set_target_properties(${target} PROPERTIES COMPILE_WARNING_AS_ERROR ON)
    endif()

    if(HIPFILE_USE_SANITIZERS OR HIPFILE_USE_THREAD_SANITIZER)
        hipfile_add_sanitizers(${target})
    endif()

    if(NOT BUILD_TESTING)
        target_compile_options(${target} PRIVATE -fvisibility=hidden)
    endif()
endfunction()

# Set hardening link options on target
#
# Usage:
#   hipfile_set_linker_flags(<target>)
#
# NOTE: CMake ignores link options on static and object libraries, so
#       these only take effect on executables and shared libraries.
function(hipfile_set_linker_flags target)
    if(HIPFILE_LINKER_SUPPORTS_NOEXECSTACK)
        target_link_options(${target} PRIVATE "-Wl,-z,noexecstack")
    endif()
endfunction()
