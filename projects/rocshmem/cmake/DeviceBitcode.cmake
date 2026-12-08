###############################################################################
# Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT
###############################################################################

# Device bitcode for JIT linking: librocshmem_device_{arch}.bc

find_program(LLVM_CLANG clang++
             PATHS
               ${ROCM_PATH}/llvm/bin
               ${THEROCK_TOOLCHAIN_ROOT}/lib/llvm/bin
             NO_DEFAULT_PATH QUIET)
find_program(LLVM_LINK llvm-link
             PATHS
               ${ROCM_PATH}/llvm/bin
               ${THEROCK_TOOLCHAIN_ROOT}/lib/llvm/bin
               NO_DEFAULT_PATH QUIET)
find_program(LLVM_OPT opt
             PATHS
               ${ROCM_PATH}/llvm/bin
               ${THEROCK_TOOLCHAIN_ROOT}/lib/llvm/bin
             NO_DEFAULT_PATH QUIET)

if(NOT LLVM_CLANG OR NOT LLVM_LINK OR NOT LLVM_OPT)
  message(WARNING "ROCm LLVM tools (clang++, llvm-link, opt) not found under "
                  "${ROCM_PATH}/llvm/bin; skipping device bitcode targets.")
  return()
endif()

# Strip feature suffixes (gfx942:sramecc+:xnack- → gfx942) and deduplicate.
function(strip_arch_features targets_list out_var)
  set(_result "")
  foreach(_t ${targets_list})
    string(REGEX REPLACE ":.*" "" _base "${_t}")
    list(APPEND _result "${_base}")
  endforeach()
  list(REMOVE_DUPLICATES _result)
  set(${out_var} "${_result}" PARENT_SCOPE)
endfunction()

# Resolve the target arch list: GPU_TARGETS CMake var -> auto-detect local GPUs.
# Both accept comma- or semicolon-separated lists.
if(GPU_TARGETS)
  # Convert comma-separated string to CMake list (semicolon-separated)
  # This handles both -DGPU_TARGETS=gfx942,gfx950 and -DGPU_TARGETS="gfx942;gfx950"
  string(REPLACE "," ";" _GPU_TARGETS_LIST "${GPU_TARGETS}")
  strip_arch_features("${_GPU_TARGETS_LIST}" _BITCODE_DEFAULT_ARCHS)
elseif(COMMAND rocm_local_targets)
  rocm_local_targets(_LOCAL_GPUS)
  if(_LOCAL_GPUS)
    strip_arch_features("${_LOCAL_GPUS}" _BITCODE_DEFAULT_ARCHS)
    message(STATUS "GPU_TARGETS not set; auto-detected local GPU(s) for device bitcode: ${_BITCODE_DEFAULT_ARCHS}")
  else()
    message(WARNING "GPU_TARGETS not set and no local GPU detected. "
      "Device bitcode will not be built. Set -DGPU_TARGETS=<arch> to enable.")
  endif()
endif()

set(BITCODE_GPU_ARCHS "${_BITCODE_DEFAULT_ARCHS}" CACHE STRING "GPU architectures for device bitcode (semicolon-separated)")

# BITCODE_GPU_ARCHS_FULL: full arch strings with feature suffixes (e.g.
# gfx950:sramecc+:xnack-), used by CMakeDeviceBitcodeTester to pass the correct
# -target-feature flags to clang. These are embedded in the HSACO amdhsa.target
# metadata string, which HIP validates when loading the module — a mismatch causes error 209.
#
# GPU_TARGETS_FULL is set by the main CMakeLists.txt from the user-supplied
# GPU_TARGETS value before rocm_check_target_ids strips feature suffixes.
# When available, use it as the source of truth for per-arch feature strings.
# Fall back to bare arch names when building with auto-detected GPUs (where
# no suffix information is available without querying the hardware directly).
if(GPU_TARGETS_FULL)
  string(REPLACE "," ";" _GPU_TARGETS_FULL_LIST "${GPU_TARGETS_FULL}")
  set(_BITCODE_FULL_LIST ${_GPU_TARGETS_FULL_LIST})
else()
  set(_BITCODE_FULL_LIST ${_BITCODE_DEFAULT_ARCHS})
endif()
set(BITCODE_GPU_ARCHS_FULL "${_BITCODE_FULL_LIST}" CACHE STRING
  "Full GPU arch strings with feature suffixes for device bitcode (e.g. gfx950:sramecc+:xnack-)")

# -fvisibility=hidden matches what hipcc uses for librocshmem.a. It does not
# hide anything a consumer needs:
#   - __device__/__constant__ variables (ROCSHMEM_CTX_DEFAULT, constmem, ...)
#     are emitted `protected` by clang, so hipModuleGetGlobal still finds them;
#   - functions, including the extern "C" API wrappers in
#     src/device/rocshmem_wrapper.cc, still resolve by name across
#     llvm-link/ld.lld inputs: hidden only keeps them out of the final code
#     object's dynamic symbol table, which device code cannot call through.
# With default visibility every internal device function stayed exported in
# the consumer's code object, so LTO could neither internalize nor drop it and
# could not prove callees `norecurse` -- which is what made every kernel that
# calls into rocSHMEM report uses_dynamic_stack=true (ROCM-35690). It also
# bloated the consumer's code object with unused library functions.
# -fgpu-rdc mirrors the flag used to build librocshmem.a in src/CMakeLists.txt.
# -Xclang -disable-llvm-passes (added per-arch below) is what actually stops
# per-TU DCE of these in-TU-uncalled __device__ functions.
set(BITCODE_COMPILE_FLAGS_BASE
    -Wall
    -Wextra
    -x hip
    --cuda-device-only
    -std=c++17
    -emit-llvm
    -fvisibility=hidden
    -O3
    -fgpu-rdc
    -Xclang -mcode-object-version=none
    -I${CMAKE_CURRENT_SOURCE_DIR}/include/rocshmem
    -I${CMAKE_CURRENT_SOURCE_DIR}/include
    -I${CMAKE_CURRENT_SOURCE_DIR}/src
    -I${CMAKE_BINARY_DIR}/include
    -I${CMAKE_BINARY_DIR}/include/rocshmem
)

if(${ROCM_MAJOR_VERSION} LESS 7)
  # ROCm 6.x requires us to explicitly enable warp sync builtins
  list(APPEND BITCODE_COMPILE_FLAGS_BASE -DHIP_ENABLE_WARP_SYNC_BUILTINS=1)
endif()

# This path invokes clang directly, so CMAKE_CXX_FLAGS_<CONFIG> (and its
# -DNDEBUG) never reach it. Without this, every device assert() stays live in
# the bitcode even in Release builds, unlike librocshmem.a: each one pulls in
# __assert_fail (printf hostcall machinery, ~50 VGPRs, stack) and keeps
# callers from being proven non-recursive (dynamic stack).
if(NOT CMAKE_BUILD_TYPE STREQUAL "Debug")
  list(APPEND BITCODE_COMPILE_FLAGS_BASE -DNDEBUG)
endif()

# Extra compile flags for the bitcode only, e.g. -gline-tables-only so
# scripts/analysis/resource_call_tree.py hotspots can map registers to lines.
set(ROCSHMEM_BITCODE_EXTRA_FLAGS "" CACHE STRING
  "Extra clang flags for librocshmem_device_<arch>.bc (semicolon-separated)")
if(ROCSHMEM_BITCODE_EXTRA_FLAGS)
  list(APPEND BITCODE_COMPILE_FLAGS_BASE ${ROCSHMEM_BITCODE_EXTRA_FLAGS})
endif()

# This path invokes clang directly and so inherits nothing from
# CMAKE_CXX_FLAGS. The compile below skips the pass pipeline, so this only
# marks functions sanitize_address; the asan pass runs in the opt step.
set(_BITCODE_OPT_PASSES -O3)
if(ASAN)
  list(APPEND BITCODE_COMPILE_FLAGS_BASE -fsanitize=address)
  set(_BITCODE_OPT_PASSES "-passes=default<O3>,asan")
endif()

# Add MPI include directories — rocshmem_config.h defines HAVE_EXTERNAL_MPI
# when MPI is found, causing rocshmem_mpi.hpp to #include <mpi.h> transitively.
if(MPI_CXX_FOUND)
  foreach(mpi_include_dir ${MPI_CXX_INCLUDE_DIRS})
    list(APPEND BITCODE_COMPILE_FLAGS_BASE -I${mpi_include_dir})
  endforeach()
endif()

# Include paths alone, for other device-only compiles (e.g. test mocks).
set(BITCODE_INCLUDE_FLAGS ${BITCODE_COMPILE_FLAGS_BASE})
list(FILTER BITCODE_INCLUDE_FLAGS INCLUDE REGEX "^-I")

# Core device sources (backend_bc.cpp is host-only; backend_bc_device.cpp provides
# the device-side create_ctx/destroy_ctx dispatchers)
set(BITCODE_SOURCES
    ${CMAKE_CURRENT_SOURCE_DIR}/src/rocshmem_gpu.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/rocshmem_tile_gpu.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/ipc_policy.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/team.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/sync/abql_block_mutex.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/util.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/context_device.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/backend_bc_device.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/device/rocshmem_wrapper.cc
)

# Backend-specific device sources. The bitcode MUST match the host library's
# backend selection because:
#   1. DISPATCH macros in backend_type.hpp produce different code (switch vs
#      direct static_cast) depending on which USE_* defines are active.
#   2. Context struct layouts differ per backend — static_cast reinterprets the
#      same pointer as different derived types, so ABI must match.
# A "universal" bitcode with all backends forced on would crash when paired
# with a host library compiled for a single backend (layout/ABI mismatch).
# TODO: refactor DISPATCH to remove this hard limitation

if(USE_RO)
  list(APPEND BITCODE_SOURCES
    ${CMAKE_CURRENT_SOURCE_DIR}/src/reverse_offload/backend_ro.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/reverse_offload/context_ro_device.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/reverse_offload/queue.cpp
  )
endif()

if(USE_IPC)
  list(APPEND BITCODE_SOURCES
    ${CMAKE_CURRENT_SOURCE_DIR}/src/ipc/backend_ipc.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/ipc/context_ipc_device.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/ipc/context_ipc_device_coll.cpp
  )
endif()

# GDA QueuePair implementations are guarded by GDA_MUX/GDA_IONIC/GDA_BNXT/GDA_MLX5
# in queue_pair_provider.hpp and (if GDA_MUX is enabled) queue_pair_mux.hpp.
# Only compile the backend(s) enabled for this build so that declarations and definitions match.
if(USE_GDA)
  list(APPEND BITCODE_SOURCES
    ${CMAKE_CURRENT_SOURCE_DIR}/src/gda/context_gda_device.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/gda/context_gda_device_coll.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/gda/backend_gda.cpp
  )
endif()

# Build bitcode for each GPU architecture
#
# __device__ API functions (rocshmem_quiet, rocshmem_barrier_wg, etc.) have no
# caller within their own TU -- they are public API for code that doesn't
# exist yet at build time. -Xclang -disable-llvm-passes skips per-TU DCE so
# these survive; -O3 optimization actually happens once, via opt -O3 below,
# after llvm-link merges all per-arch .bc files. Mirrors CMakeDeviceBitcodeTester.cmake.
set(ALL_BITCODE_OUTPUTS)
foreach(gpu_arch ${BITCODE_GPU_ARCHS})
  # Resolve the full arch string (with feature suffixes) for this base arch, so
  # the compile step below embeds the correct amdhsa.target metadata. Mirrors
  # the lookup in tests/functional_tests/CMakeDeviceBitcodeTester.cmake.
  set(_FULL_ARCH "${gpu_arch}")
  set(_FULL_ARCH_MATCHES "")
  foreach(_candidate ${BITCODE_GPU_ARCHS_FULL})
    string(REGEX REPLACE ":.*" "" _candidate_base "${_candidate}")
    if("${_candidate_base}" STREQUAL "${gpu_arch}")
      list(APPEND _FULL_ARCH_MATCHES "${_candidate}")
    endif()
  endforeach()
  list(LENGTH _FULL_ARCH_MATCHES _n_full_arch_matches)
  if(_n_full_arch_matches GREATER 0)
    list(GET _FULL_ARCH_MATCHES 0 _FULL_ARCH)
    if(_n_full_arch_matches GREATER 1)
      message(STATUS "Multiple feature variants requested for ${gpu_arch} "
        "(${_FULL_ARCH_MATCHES}); device bitcode will embed ${_FULL_ARCH}")
    endif()
  endif()

  set(_COMPILE_FLAGS ${BITCODE_COMPILE_FLAGS_BASE} --offload-arch=${_FULL_ARCH}
                     -Xclang -disable-llvm-passes)
  set(BITCODE_OBJECTS_${gpu_arch})
  foreach(src_file ${BITCODE_SOURCES})
    get_filename_component(src_name ${src_file} NAME_WE)
    set(bc_file ${CMAKE_CURRENT_BINARY_DIR}/bitcode/${gpu_arch}/${src_name}.bc)
    list(APPEND BITCODE_OBJECTS_${gpu_arch} ${bc_file})

    add_custom_command(
      OUTPUT ${bc_file}
      COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_CURRENT_BINARY_DIR}/bitcode/${gpu_arch}
      # clang drops -MD/-MF on --cuda-device-only compiles; the frontend
      # options below emit the header dependency file from the device compile.
      COMMAND ${LLVM_CLANG} ${_COMPILE_FLAGS}
              -Xclang -dependency-file -Xclang ${bc_file}.d -Xclang -MT -Xclang ${bc_file}
              -c ${src_file} -o ${bc_file}
      DEPENDS ${src_file}
      DEPFILE ${bc_file}.d
      COMMENT "Compiling ${src_name} to bitcode for ${gpu_arch}"
      VERBATIM
    )
  endforeach()

  set(_UNOPT_BC ${CMAKE_CURRENT_BINARY_DIR}/bitcode/${gpu_arch}/librocshmem_device_${gpu_arch}_unopt.bc)
  set(BITCODE_OUTPUT_${gpu_arch} ${CMAKE_CURRENT_BINARY_DIR}/librocshmem_device_${gpu_arch}.bc)
  list(APPEND ALL_BITCODE_OUTPUTS ${BITCODE_OUTPUT_${gpu_arch}})

  add_custom_command(
    OUTPUT ${_UNOPT_BC}
    COMMAND ${LLVM_LINK} ${BITCODE_OBJECTS_${gpu_arch}} -o ${_UNOPT_BC}
    DEPENDS ${BITCODE_OBJECTS_${gpu_arch}}
    COMMENT "Linking device bitcode for ${gpu_arch}"
    VERBATIM
  )

  add_custom_command(
    OUTPUT ${BITCODE_OUTPUT_${gpu_arch}}
    COMMAND ${LLVM_OPT} ${_BITCODE_OPT_PASSES} -mtriple=amdgcn-amd-amdhsa -mcpu=${gpu_arch}
            ${_UNOPT_BC} -o ${BITCODE_OUTPUT_${gpu_arch}}
    DEPENDS ${_UNOPT_BC}
    COMMENT "Optimizing device bitcode for ${gpu_arch}"
    VERBATIM
  )

  install(
    FILES ${BITCODE_OUTPUT_${gpu_arch}}
    DESTINATION ${CMAKE_INSTALL_LIBDIR}
    COMPONENT runtime
  )

  message(STATUS "Device bitcode for ${gpu_arch}: ${BITCODE_OUTPUT_${gpu_arch}}")
endforeach()

add_custom_target(rocshmem_device_bitcode ALL
  DEPENDS ${ALL_BITCODE_OUTPUTS}
)

message(STATUS "Device bitcode will be built for architectures: ${BITCODE_GPU_ARCHS}")
