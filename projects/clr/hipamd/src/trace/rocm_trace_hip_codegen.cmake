# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

# Regenerating the checked-in rocm_hip probes. Included in every build, with
# HIP_ENABLE_ROCM_TRACE on or off: hip_api_trace.cpp includes hip_trace_probes.h, which
# fails the build when a dispatch table gains an entry, and the error points here.
#
#   cmake --build <build> --target rocm_trace_hip_regenerate
#       rewrites hip_trace_probes.h, .cpp and .json in this directory; commit them.
#   -DCLR_ROCM_TRACE_CODEGEN_CHECK=ON
#       every build fails if the checked-in files differ from the generator's output.
#
# Both need Python with shared/rocm-trace/scripts/requirements.txt and a clang resource
# directory (libclang's builtin headers), found from the compiler or a clang in ROCM_PATH.

set(CLR_ROCM_TRACE_DIR
    "${CMAKE_CURRENT_LIST_DIR}/../../../../../shared/rocm-trace"
    CACHE PATH "Path to the shared rocm-trace component")

set(CLR_ROCM_TRACE_RESOURCE_DIR "" CACHE PATH
    "clang resource directory for the probe generator (clang -print-resource-dir)")
if(NOT CLR_ROCM_TRACE_RESOURCE_DIR)
  set(_rocm_trace_clang "")
  if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    set(_rocm_trace_clang "${CMAKE_CXX_COMPILER}")
  else()
    find_program(CLR_ROCM_TRACE_CLANG NAMES clang amdclang
                 HINTS "${ROCM_PATH}/lib/llvm/bin" "${ROCM_PATH}/llvm/bin" "${HIPCC_BIN_DIR}")
    if(CLR_ROCM_TRACE_CLANG)
      set(_rocm_trace_clang "${CLR_ROCM_TRACE_CLANG}")
    endif()
  endif()
  if(_rocm_trace_clang)
    execute_process(COMMAND "${_rocm_trace_clang}" -print-resource-dir
                    OUTPUT_VARIABLE _rocm_trace_resource_dir
                    OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
    set(CLR_ROCM_TRACE_RESOURCE_DIR "${_rocm_trace_resource_dir}")
  endif()
endif()

set(_rocm_trace_hip_generate
    "${Python3_EXECUTABLE}" "${CLR_ROCM_TRACE_DIR}/scripts/rocm_trace_gen.py"
    --config "${CMAKE_CURRENT_LIST_DIR}/rocm_trace_hip.yaml"
    --output-dir "${CMAKE_CURRENT_LIST_DIR}"
    # The sources first: the build tree's include directory also holds copies of the HIP
    # headers, made at build time, which go stale when a table entry is added. It is needed
    # only for the generated hip/hip_version.h.
    -I "${CMAKE_CURRENT_LIST_DIR}/../../include" -I "${HIP_COMMON_INCLUDE_DIR}"
    -I "${PROJECT_BINARY_DIR}/include" -D __HIP_PLATFORM_AMD__
    --resource-dir "${CLR_ROCM_TRACE_RESOURCE_DIR}")

if(CLR_ROCM_TRACE_RESOURCE_DIR)
  add_custom_target(
    rocm_trace_hip_regenerate
    COMMAND ${_rocm_trace_hip_generate}
    COMMENT "Regenerating the rocm_hip probes in ${CMAKE_CURRENT_LIST_DIR}"
    VERBATIM)
else()
  add_custom_target(
    rocm_trace_hip_regenerate
    COMMAND "${CMAKE_COMMAND}" -E echo
            "No clang resource directory: set CLR_ROCM_TRACE_RESOURCE_DIR to the output of clang -print-resource-dir"
    COMMAND "${CMAKE_COMMAND}" -E false
    VERBATIM)
endif()

option(CLR_ROCM_TRACE_CODEGEN_CHECK "Check that the checked-in rocm_hip probes are current" OFF)
if(CLR_ROCM_TRACE_CODEGEN_CHECK)
  if(NOT CLR_ROCM_TRACE_RESOURCE_DIR)
    message(FATAL_ERROR "CLR_ROCM_TRACE_CODEGEN_CHECK needs a clang resource directory: set "
                        "CLR_ROCM_TRACE_RESOURCE_DIR (clang -print-resource-dir)")
  endif()
  add_custom_target(
    rocm_trace_hip_codegen_check
    COMMAND ${_rocm_trace_hip_generate} --check
    COMMENT "Checking the generated rocm_hip probes"
    VERBATIM)
  add_dependencies(amdhip64 rocm_trace_hip_codegen_check)
endif()
