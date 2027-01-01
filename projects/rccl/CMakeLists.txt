# Copyright (c) 2019-2023 Advanced Micro Devices, Inc. All rights reserved.
# Modifications Copyright (c) Microsoft Corporation. Licensed under the MIT License.

# CMake version minimum requirements
#==================================================================================================
cmake_minimum_required(VERSION 3.16)

# Locate the shared rocm-systems tree so standalone RCCL builds can pick up
# shared/ctest/TestCategories.cmake (the test-categories block in test/CMakeLists.txt
# is gated on ROCM_SYSTEMS_ROOT and is otherwise silently skipped).
if(NOT DEFINED ROCM_SYSTEMS_ROOT)
  set(ROCM_SYSTEMS_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../..")
endif()

# Determine version from makefiles/version.mk (NCCL-style version variables)
#==================================================================================================
file(READ makefiles/version.mk version_mk_text)
if("${version_mk_text}" MATCHES "NCCL_MAJOR *:= *([0-9]*)")
  set(NCCL_MAJOR ${CMAKE_MATCH_1})
else()
  message(FATAL_ERROR "Failed to parse NCCL_MAJOR")
endif()
if("${version_mk_text}" MATCHES "NCCL_MINOR *:= *([0-9]*)")
  set(NCCL_MINOR ${CMAKE_MATCH_1})
else()
  message(FATAL_ERROR "Failed to parse NCCL_MINOR")
endif()
if("${version_mk_text}" MATCHES "NCCL_PATCH *:= *([0-9]*)")
  set(NCCL_PATCH ${CMAKE_MATCH_1})
else()
  message(FATAL_ERROR "Failed to parse NCCL_PATCH")
endif()
if("${version_mk_text}" MATCHES "NCCL_SUFFIX *:= *([0-9]*)")
  set(NCCL_SUFFIX ${CMAKE_MATCH_1})
else()
  set(NCCL_SUFFIX)
endif()
if("${version_mk_text}" MATCHES "PKG_REVISION *:= *([0-9]*)")
  set(PKG_REVISION ${CMAKE_MATCH_1})
else()
  message(FATAL_ERROR "Failed to parse PKG_REVISION")
endif()
if("${NCCL_PATCH}" MATCHES "[0-9][0-9]")
  set(NCCL_VERSION "${NCCL_MAJOR}${NCCL_MINOR}${NCCL_PATCH}")
else()
  set(NCCL_VERSION "${NCCL_MAJOR}${NCCL_MINOR}0${NCCL_PATCH}")
endif()

add_compile_definitions(
  NCCL_USE_CMAKE
  NCCL_MAJOR=${NCCL_MAJOR}
  NCCL_MINOR=${NCCL_MINOR}
  NCCL_PATCH=${NCCL_PATCH}
  NCCL_VERSION_CODE=${NCCL_VERSION}
)

# CMake Toolchain file to define compilers and path to ROCm
#==================================================================================================
if (NOT CMAKE_TOOLCHAIN_FILE)
  set(CMAKE_TOOLCHAIN_FILE "${CMAKE_CURRENT_SOURCE_DIR}/toolchain-linux.cmake")
  message(STATUS "CMAKE_TOOLCHAIN_FILE: ${CMAKE_TOOLCHAIN_FILE}")
endif()

# RCCL project
#==================================================================================================
project(rccl CXX)

if(CMAKE_SYSTEM_NAME STREQUAL "Windows")
    set(NCCL_OS_WINDOWS ON)
    add_definitions(-DNCCL_OS_WINDOWS)
elseif(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    set(NCCL_OS_LINUX ON)
    add_definitions(-DNCCL_OS_LINUX)
endif()
set(ENV{NCCL_USE_CMAKE} "1")

# Build options
#==================================================================================================
include(cmake/NcclCompat.cmake)
rccl_define_nccl_compat_options()

option(BUILD_ADDRESS_SANITIZER                 "Enable address sanitizer"                      ${RCCL_DEFAULT_BUILD_ADDRESS_SANITIZER})
option(BUILD_ALL_UNROLLS                       "Also generate unroll factors 8 and 16 on top of the per-arch default set" OFF)
option(BUILD_BFD                               "Enable custom backtrace (if bfd.h exists)"     OFF)
option(BUILD_LOCAL_GPU_TARGET_ONLY             "Build only for GPUs detected on this machine"  OFF)
option(BUILD_SHARED_LIBS                       "Build as shared library"                       ON)
option(BUILD_TESTS                             "Build unit test programs"                      OFF)
option(BUILD_PROFILER_ACCL                     "Build the ACCL timing-decomposition profiler"  ${NCCL_OS_LINUX})
option(BUILD_PROFILER_INSPECTOR                "Build the NCCL Inspector profiler plugin"      ${BUILD_TESTS})
option(BUILD_PLUGIN_EXAMPLES                   "Build plugin example libraries (net, tuner, profiler, env, gin, mixed, proxytrace)" OFF)
option(DUMP_ASM                                "Disassemble and dump"                          OFF)
option(ENABLE_CODE_COVERAGE                    "Enable code coverage"                          OFF)
set(ENABLE_FULL_COVERAGE "OFF" CACHE STRING
  "Enable host and device coverage: AUTO, ON, or OFF")
set_property(CACHE ENABLE_FULL_COVERAGE PROPERTY STRINGS AUTO ON OFF)
string(TOUPPER "${ENABLE_FULL_COVERAGE}" ENABLE_FULL_COVERAGE)
set(_enable_full_coverage_request "${ENABLE_FULL_COVERAGE}")
if(NOT ENABLE_FULL_COVERAGE MATCHES "^(AUTO|ON|OFF)$")
  message(FATAL_ERROR
    "ENABLE_FULL_COVERAGE must be AUTO, ON, or OFF; "
    "received '${ENABLE_FULL_COVERAGE}'.")
endif()
option(ENABLE_IFC                              "Enable indirect function call"                 OFF)
option(ENABLE_NET_PROFILING                    "Emit NET_IB/NET_SOCK profiler events"          OFF)
option(ENABLE_DEVICE_LINKER                    "Build with assembly-extract device linker"     ON)
# EMIT_LLVM_IR is the name before NCCL 2.32.6. Consume it on every configure, so it still works in a build
# directory that already caches NCCL_EMIT_LLVM_IR. An entry left by the old option() carries its help string;
# it only seeds NCCL_EMIT_LLVM_IR. A value given with -DEMIT_LLVM_IR always wins, also over a -DNCCL_EMIT_LLVM_IR
# on the same command line, because CMake cannot tell that from a value cached by an earlier configure.
if(DEFINED EMIT_LLVM_IR)
  get_property(_emitLlvmIrHelp CACHE EMIT_LLVM_IR PROPERTY HELPSTRING)
  if(NOT (DEFINED NCCL_EMIT_LLVM_IR AND _emitLlvmIrHelp STREQUAL "Emit LLVM IR/bitcode for nccl_device APIs"))
    set(NCCL_EMIT_LLVM_IR ${EMIT_LLVM_IR} CACHE BOOL "Emit LLVM IR/bitcode for nccl_device APIs" FORCE)
  endif()
  unset(EMIT_LLVM_IR CACHE)
endif()
option(NCCL_EMIT_LLVM_IR                       "Emit LLVM IR/bitcode for nccl_device APIs"     OFF)
option(NCCL_EMIT_LTO_IR                        "Emit LTO IR for nccl_device APIs"              OFF)
option(DISABLE_KERNARG_PRELOAD                 "Disable amdgpu-kernarg-preload-count compile/link flag" OFF)
option(BUILD_NCCL4PY                           "Build the nccl4py Python bindings wheel"       OFF)
# Move .hip_fatbin to the end of librccl.so so that small-code-model host
# relocations (PC32/PLT32/GOTPCRELX/32S) between .text and the read-only /
# writable data clusters stay in range even when the bundled device fat
# binary exceeds ~2 GiB.  Default ON; disable only to reproduce the prior
# layout for diagnostics.  See cmake/linker_scripts/hip_fatbin_tail.ld.
option(RCCL_HIP_FATBIN_AT_TAIL                 "Place .hip_fatbin at the end of librccl.so"    ON)
option(GENERATE_SYM_KERNELS                    "Generate symmetric memory kernels"             ON)
option(ENABLE_TDM_SIMPLE                       "Build the experimental gfx1250 TDM SIMPLE copy and reduce paths" OFF)
option(ENABLE_TDM_PRIM_LL128                   "Build the experimental gfx1250 TDM LL128 user-buffer path" OFF)
option(ENABLE_STORE_FREE_STEP_BARRIER          "gfx1250 LL and LL128 step barriers skip waiting for remote stores" ON)
option(ENABLE_SIMPLE_STORE_FREE_STEP_START     "gfx1250 Simple's start-of-step barrier orders LDS only" ON)
option(ENABLE_SIMPLE_BUFFER_STORE              "gfx1250 reduceCopy issues 16-byte stores as buffer stores" ON)
# gfx1250 does not support gfx1251's packed 64-bit VALU ops, so OFF lets gfx1251 builds run on gfx1250 for testing.
option(ENABLE_GFX1251_PACKED_64BIT_OPS         "Let the compiler emit gfx1251 packed 64-bit VALU ops (v_pk_*_f64, v_pk_*_u64)" OFF)
option(INSTALL_DEPENDENCIES                    "Force install dependencies"                    OFF)
option(REPORT_KERNEL_RESOURCE_USE              "Append -Rpass-analysis=kernel to CXX flags"    OFF)
option(ROCTX                                   "Enable ROCTX"                                  ${RCCL_DEFAULT_ROCTX})
option(SQTT_ENABLED                            "Enable SQTT instrumentation"                   OFF)
option(TIMETRACE                               "Enable time-trace during compilation"          OFF)
option(TRACE                                   "Enable additional tracing"                     OFF)
option(QP_TRACKING                             "Enable per-device QP tracking"                 OFF)
option(FAULT_INJECTION                         "Enable fault injection"                        ON)
option(QUIET_WARNINGS                          "Supress compiler warnings"                     OFF)
option(RCCL_POISON_HIP_ATOMICS                 "Reject __hip_atomic_* builtins in RCCL sources" ON)
option(DWORDX4_INTRINSICS                      "Turn off compilation with dwordx4 intrinsics"  ON)
if(ENABLE_TDM_SIMPLE)
  add_compile_definitions(ENABLE_TDM_SIMPLE=1)
endif()

if(ENABLE_TDM_PRIM_LL128)
  add_compile_definitions(ENABLE_TDM_PRIM_LL128=1)
endif()

if(NOT ENABLE_STORE_FREE_STEP_BARRIER)
  add_compile_definitions(RCCL_DISABLE_STORE_FREE_STEP_BARRIER=1)
endif()

if(NOT ENABLE_SIMPLE_STORE_FREE_STEP_START)
  add_compile_definitions(RCCL_DISABLE_SIMPLE_STORE_FREE_STEP_START=1)
endif()

if(NOT ENABLE_SIMPLE_BUFFER_STORE)
  add_compile_definitions(RCCL_DISABLE_SIMPLE_BUFFER_STORE=1)
endif()

# rocSHMEM integration (mutually exclusive — enabling both causes duplicate
# rocshmem state between librccl.so and the executable at runtime):
#   ENABLE_ROCSHMEM: alltoall_wg offload.  Links librocshmem.a into librccl.so
#     via -fgpu-rdc --hip-link.  Does not enable GIN plugins.
#   ENABLE_ROCSHMEM_GIN: GIN plugins (GDA, SDMA).  Device symbols (QueuePair)
#     resolved via per-arch bitcode injection; host symbols resolved at runtime
#     from the executable.  Does not enable alltoall_wg offload.
option(ENABLE_ROCSHMEM                         "Full rocSHMEM: link librocshmem.a into librccl.so (alltoall_wg offload)" OFF)
option(ENABLE_ROCSHMEM_GIN                     "GIN plugins: device bitcode injected at build, host resolved at runtime" OFF)
if(ENABLE_ROCSHMEM AND ENABLE_ROCSHMEM_GIN)
  message(FATAL_ERROR "ENABLE_ROCSHMEM and ENABLE_ROCSHMEM_GIN are mutually exclusive")
endif()
set(ROCSHMEM_CMAKE_OPTIONS "" CACHE STRING     "Extra cmake options passed to the rocSHMEM ExternalProject build")
option(ENABLE_WARP_SPEED                       "Enable WARP_SPEED optimizations"               OFF)
option(ENABLE_RCCL_EP_TESTS                    "Build rccl_ep multi-GPU tests; needs ENABLE_MPI_TESTS and a runtime with working cuMem symmetric memory" OFF)
option(ENABLE_RCCL_EP_IN_LIBRCCL               "Compile rccl_ep into librccl.so instead of the standalone librccl_ep.so; gfx942 and gfx950 only" OFF)

# Default GPU architectures to build
#==================================================================================================
set(DEFAULT_GPUS
      gfx906
      gfx908
      gfx90a
      gfx942
      gfx950
      gfx1030
      gfx1100
      gfx1101
      gfx1102
      gfx1151
      gfx1170
      gfx1171
      gfx1200
      gfx1201
      gfx1250)

# Load CMake modules
#==================================================================================================
include(CheckIncludeFiles)
include(CheckIncludeFileCXX)
include(CheckSymbolExists)
include(CheckCXXCompilerFlag)
include(CheckCXXSourceCompiles)
include(GNUInstallDirs)
include(cmake/Dependencies.cmake) # GTest, rocm-cmake, rocm_local_targets
include(cmake/CheckSymbolExistsNoWarn.cmake)
# Include rocSHMEM build module only if enabled
if(ENABLE_ROCSHMEM OR ENABLE_ROCSHMEM_GIN)
  include(cmake/ROCSHMEM.cmake)
endif()

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")

option(ENABLE_COMPRESS                         "Enable GPU code compression"                   ON)
rccl_apply_nccl_compat_translations()

# Build only for local GPU architecture
if (BUILD_LOCAL_GPU_TARGET_ONLY)
  message(STATUS "Building only for local GPU target")
  if (COMMAND rocm_local_targets)
    rocm_local_targets(DEFAULT_GPUS)
  else()
    message(WARNING "Unable to determine local GPU targets. Falling back to default GPUs.")
  endif()
endif()

# Determine which GPU architectures to build for
set(GPU_TARGETS "${DEFAULT_GPUS}" CACHE STRING "Target default GPUs if GPU_TARGETS is not defined.")


# Adjust GPU architectures for Address Sanitizer builds; per-family rules are
# in cmake/AsanGpuTargets.cmake.
if (BUILD_ADDRESS_SANITIZER)
  include(cmake/AsanGpuTargets.cmake)
  set(_suffix "asan")
  set(_clang_rt_names "libclang_rt.${_suffix}.so" "libclang_rt.${_suffix}-x86_64.so")
  foreach(_clang_rt_name ${_clang_rt_names})
    execute_process(
      COMMAND ${CMAKE_CXX_COMPILER} -print-file-name=${_clang_rt_name}
      OUTPUT_VARIABLE _clang_rt_path OUTPUT_STRIP_TRAILING_WHITESPACE)
    # If _clang_rt_path is libclang_rt.asan-x86_64.so
    # rather than /path/to/libclang_rt.asan-x86_64.so then
    # we failed to locate it.
    if(IS_ABSOLUTE "${_clang_rt_path}" AND EXISTS "${_clang_rt_path}")
      get_filename_component(ASAN_RUNTIME_DIR "${_clang_rt_path}" DIRECTORY)
      break()
    endif()
  endforeach()
  if(NOT ASAN_RUNTIME_DIR)
    message(FATAL_ERROR "Failed to locate libclang_rt.asan-x86_64.so or libclang_rt.asan.so")
  endif()
  message(STATUS "ASAN runtime directory: ${ASAN_RUNTIME_DIR}")

  # Guarded so that "no targets at all" still reaches the curated diagnostic
  # below. rocm_local_targets() reports failure as the literal "NOTFOUND",
  # which if() treats as false along with the empty case.
  if(GPU_TARGETS)
    rccl_asan_adjust_gpu_targets(GPU_TARGETS ${GPU_TARGETS})
    message(STATUS "ASAN: GPU targets = ${GPU_TARGETS}")
  endif()
endif()

# Check if clang compiler can offload to GPU_TARGETS
if (COMMAND rocm_check_target_ids)
  message(STATUS "Checking for ROCm support for GPU targets: " "${GPU_TARGETS}")
  rocm_check_target_ids(SUPPORTED_GPUS TARGETS ${GPU_TARGETS})
else()
  message(WARNING "Unable to check for supported GPU targets. Falling back to default GPUs.")
  set(SUPPORTED_GPUS ${DEFAULT_GPUS})
endif()

# TLS backend for socket encryption (empty = disabled; OPENSSL3 = headers only, libssl is dlopen'd at runtime)
set(TLS_BACKEND "$ENV{TLS_BACKEND}" CACHE STRING "TLS backend (empty or OPENSSL3)")
set_property(CACHE TLS_BACKEND PROPERTY STRINGS "" OPENSSL3)

set(GPU_TARGETS "${SUPPORTED_GPUS}")

# Fail fast if we ended up with no GPU targets at all
if(NOT GPU_TARGETS OR "${GPU_TARGETS}" STREQUAL "NOTFOUND")
  message(FATAL_ERROR
    "GPU_TARGETS is empty (resolved to '${GPU_TARGETS}').\n"
    "This usually means ./install.sh -l was used on a host with no visible "
    "AMD GPU (no /dev/kfd, no /dev/dri), so local-arch detection found "
    "nothing to target.\n"
    "\n"
    "If you wish to build here anyway, re-run with an explicit GPU "
    "architecture, e.g.:\n"
    "    ./install.sh --amdgpu_targets gfx1201\n")
endif()

message(STATUS "Compiling for ${GPU_TARGETS}")

# gfx1251 packed 64-bit VALU ops (ENABLE_GFX1251_PACKED_64BIT_OPS).
# The compiler uses gfx1251's packed 64-bit ops (v_pk_add_f64, v_pk_fma_f64, v_pk_add_nc_u64, ...) throughout the
# device code. gfx1250 does not support them: gfx1251 code run on gfx1250 under HSA_OVERRIDE_GFX_VERSION=12.5.1 takes
# HSA_STATUS_ERROR_ILLEGAL_INSTRUCTION. To enable testing gfx1251 on gfx1250, that path is disabled by default.
# Every compile that emits gfx1251 device code must take these flags: the device linker's (cmake/DeviceLinker.cmake),
# the rccl target with ENABLE_DEVICE_LINKER=OFF (src/CMakeLists.txt) and the tests (test/CMakeLists.txt).
# Clang cannot pass -Xclang to a single offload arch (-Xarch_gfx1251 rejects it), so multi-arch compiles pass them to
# every arch. Disabling a feature the target lacks is a no-op; the x86 host compile prints "not a recognized feature"
# and ignores them.
# RCCL_GFX1251_FLAGS: for commands that build gfx1251 code.
# RCCL_GFX1251_COMPILE_OPTIONS: target_compile_options() form for targets built for all of GPU_TARGETS, empty unless
# GPU_TARGETS includes gfx1251. SHELL: keeps CMake from de-duplicating the repeated -Xclang.
set(RCCL_GFX1251_FLAGS "")
set(RCCL_GFX1251_COMPILE_OPTIONS "")
if(NOT ENABLE_GFX1251_PACKED_64BIT_OPS)
  set(_rccl_builds_gfx1251 OFF)
  foreach(_gpu IN LISTS GPU_TARGETS)
    if(_gpu MATCHES "^gfx1251(:|$)")
      set(_rccl_builds_gfx1251 ON)
    endif()
  endforeach()
  foreach(_feat packed-fp64-single-sgpr-ops packed-u64-single-sgpr-ops)
    list(APPEND RCCL_GFX1251_FLAGS -Xclang -target-feature -Xclang -${_feat})
    if(_rccl_builds_gfx1251)
      list(APPEND RCCL_GFX1251_COMPILE_OPTIONS "SHELL:-Xclang -target-feature -Xclang -${_feat}")
    endif()
  endforeach()
endif()

## NOTE: Reload rocm-cmake in order to update GPU_TARGETS
include(cmake/Dependencies.cmake) # Reloading to use desired GPU_TARGETS instead of defaults

# Try to establish ROCM_PATH (for find_package)
#==================================================================================================
if(NOT DEFINED ROCM_PATH)
  # Guess default location
  set(ROCM_PATH "/opt/rocm")
  message(WARNING "Unable to find ROCM_PATH: Falling back to ${ROCM_PATH}")
else()
  message(STATUS "ROCM_PATH found: ${ROCM_PATH}")
endif()
set(ENV{ROCM_PATH} ${ROCM_PATH})

if("${CMAKE_CXX_COMPILER}" MATCHES ".*amdclang\\+\\+")
  message(STATUS "Compiling with amdclang++")
  set(COMPILER_EXE_NAME amdclang++)
  set(COMPILER_GREP_STRING "AMD clang version")
  set(COMPILER_AWK_CMD "awk -F\" \" '{ printf $4}'")
elseif("${CMAKE_CXX_COMPILER}" MATCHES ".*clang\\+\\+")
  message(STATUS "Compiling with clang++")
  set(COMPILER_EXE_NAME clang++)
  set(COMPILER_GREP_STRING "AMD clang version")
  set(COMPILER_AWK_CMD "awk -F\" \" '{ printf $4}'")
else()
  message(FATAL_ERROR "RCCL can be built only with amdclang++")
endif()

# Set CMAKE flags
#==================================================================================================
set(CMAKE_INSTALL_PREFIX "${ROCM_PATH}" CACHE PATH "")
set(CMAKE_CXX_STANDARD   17)   # We use C++17 features, this will add compile option: -std=c++17
set(CMAKE_CXX_EXTENSIONS OFF)  # Without this line, it will add -std=gnu++20 instead, which has some issues.
if(ROCM_PATH)
  list(APPEND CMAKE_PREFIX_PATH  # Add ROCM_PATH to CMake search paths (for finding HIP / HSA
              ${ROCM_PATH}
              ${ROCM_PATH}/hip
              ${ROCM_PATH}/llvm)
endif()

set(CMAKE_CXX_FLAGS_RELEASE "-O3" CACHE STRING "Release flags" FORCE)
set(CMAKE_CXX_FLAGS_RELWITHDEBINFO "-O3 -g" CACHE STRING "RelWithDebInfo flags" FORCE)
set(CMAKE_C_FLAGS_RELEASE "-O3" CACHE STRING "Release flags" FORCE)
set(CMAKE_C_FLAGS_RELWITHDEBINFO "-O3 -g" CACHE STRING "RelWithDebInfo flags" FORCE)

# Check for required dependencies
#==================================================================================================
## Check for Threads
set(THREADS_PREFER_PTHREAD_FLAG ON)
find_package(Threads REQUIRED)

## Check for HIP
find_package(hip REQUIRED)
message(STATUS "HIP compiler:     ${HIP_COMPILER}")
message(STATUS "HIP runtime:      ${HIP_RUNTIME}")
if(NOT "${HIP_COMPILER}" MATCHES "clang")
  message(FATAL_ERROR "RCCL requires clang-based compiler (amdclang++ or hipcc)")
endif()

## Check for compiler version
# Keep version detection on the same toolchain selected for the build.
get_filename_component(_cxx_compiler_dir "${CMAKE_CXX_COMPILER}" DIRECTORY)
find_program(compiler_executable ${COMPILER_EXE_NAME}
  HINTS "${_cxx_compiler_dir}")
message(STATUS "${COMPILER_EXE_NAME} executable: ${compiler_executable}")
execute_process(
  COMMAND         bash "-c" "${compiler_executable} --version | grep \"${COMPILER_GREP_STRING}\" | ${COMPILER_AWK_CMD}"
  OUTPUT_VARIABLE compiler_version_string)
message(STATUS "${COMPILER_EXE_NAME} version:    ${compiler_version_string}")

## Check for HIP version
# Use hip_VERSION from find_package(hip) above
string(REGEX MATCH "^([0-9]+\\.[0-9]+\\.[0-9]+)" hip_version_string "${hip_VERSION}")
message(STATUS "${COMPILER_EXE_NAME} HIP version:    ${hip_version_string}")

## Check for ROCm version
set(EXPLICIT_ROCM_VERSION "" CACHE STRING "Explicit ROCM version to compile to (auto detect if empty)")
if(NOT DEFINED ROCMCORE_PATH)
  set(ROCMCORE_PATH "${ROCM_PATH}" CACHE PATH "Path to ROCm core")
endif()

if(EXPLICIT_ROCM_VERSION)
  set(rocm_version_string "${EXPLICIT_ROCM_VERSION}")
elseif(ROCMCORE_PATH)
  # Use .info/version directly, or under the 'core' symlink for multi-arch installs.
  set(rocm_info_version_file "${ROCMCORE_PATH}/.info/version")
  if(NOT EXISTS "${rocm_info_version_file}")
    set(rocm_info_version_file "${ROCMCORE_PATH}/core/.info/version")
  endif()
  if(NOT EXISTS "${rocm_info_version_file}")
    message(FATAL_ERROR "Could not determine ROCm version: expected '${ROCMCORE_PATH}/.info/version' or '${ROCMCORE_PATH}/core/.info/version' (set EXPLICIT_ROCM_VERSION or set ROCMCORE_PATH to a valid installation)")
  endif()
  message(STATUS "Reading ROCM version from ${rocm_info_version_file}")
  file(READ "${rocm_info_version_file}" rocm_version_string)
else()
  message(FATAL_ERROR "Could not determine ROCM version (set EXPLICIT_ROCM_VERSION or set ROCM_PATH to a valid installation)")
endif()
string(REGEX MATCH "([0-9]+)\\.([0-9]+)\\.([0-9]+)" rocm_version_matches ${rocm_version_string})
set(RCCL_DEVICE_PROFILE_RT "")
set(RCCL_HOST_ROCM_PROFILE_RT "")
set(_device_coverage_capability_error "")
if(NOT _enable_full_coverage_request STREQUAL "OFF")
  include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/DeviceCoverage.cmake")
  if(ENABLE_DEVICE_LINKER)
    rccl_find_device_profile_runtime(
      "${CMAKE_CXX_COMPILER}"
      RCCL_DEVICE_PROFILE_RT
      _device_coverage_capability_error)
    rccl_find_host_rocm_profile_runtime(
      "${CMAKE_CXX_COMPILER}"
      RCCL_HOST_ROCM_PROFILE_RT)
  endif()
endif()

if (rocm_version_matches)
    set(ROCM_MAJOR_VERSION ${CMAKE_MATCH_1})
    set(ROCM_MINOR_VERSION ${CMAKE_MATCH_2})
    set(ROCM_PATCH_VERSION ${CMAKE_MATCH_3})

    message(STATUS "ROCm version: ${ROCM_MAJOR_VERSION}.${ROCM_MINOR_VERSION}.${ROCM_PATCH_VERSION}")

    # Convert the version components to int for comparison
    math(EXPR ROCM_VERSION "(10000 * ${ROCM_MAJOR_VERSION}) + (100 * ${ROCM_MINOR_VERSION}) + ${ROCM_PATCH_VERSION}")
    add_definitions("-DROCM_VERSION=${ROCM_VERSION}")

    # SQTT instrumentation requires ROCm >= 7.13
    if(SQTT_ENABLED)
      set(ROCM_VERSION_STRING "${ROCM_MAJOR_VERSION}.${ROCM_MINOR_VERSION}")
      if(ROCM_VERSION_STRING VERSION_LESS "7.13")
        message(WARNING "SQTT instrumentation requires ROCm version >= 7.13. Current version: ${ROCM_VERSION_STRING}. Disabling SQTT_ENABLED.")
        set(SQTT_ENABLED OFF CACHE BOOL "Enable SQTT instrumentation" FORCE)
      else()
        message(STATUS "SQTT instrumentation enabled (ROCm ${ROCM_VERSION_STRING})")
        add_definitions("-DSQTT_ENABLED=1")
      endif()
    endif()

else()
    message(WARNING "Failed to extract ROCm version.")
endif()

set(_full_coverage_resolved "${ENABLE_FULL_COVERAGE}")
set(_full_coverage_blocker "")
if(NOT _enable_full_coverage_request STREQUAL "OFF")
  rccl_resolve_full_coverage(
    "${_enable_full_coverage_request}"
    "${ENABLE_DEVICE_LINKER}"
    "${rocm_version_matches}"
    "${ROCM_VERSION}"
    "${ROCM_MAJOR_VERSION}.${ROCM_MINOR_VERSION}.${ROCM_PATCH_VERSION}"
    "${_device_coverage_capability_error}"
    _full_coverage_resolved
    _full_coverage_blocker)
endif()

if(ENABLE_FULL_COVERAGE STREQUAL "AUTO")
  # FORCE the resolved ON/OFF into the cache so cmake -LAH matches the build.
  # Keep AUTO in _enable_full_coverage_request; a later cmake on this tree
  # without -DENABLE_FULL_COVERAGE=AUTO reads the answer, not the request.
  set(ENABLE_FULL_COVERAGE "${_full_coverage_resolved}" CACHE STRING
    "Enable host and device coverage: AUTO, ON, or OFF" FORCE)
  if(_full_coverage_blocker)
    message(STATUS
      "Full coverage is unavailable because ${_full_coverage_blocker}. "
      "Falling back to host-only coverage.")
  else()
    message(STATUS
      "Full coverage is supported by ROCm "
      "${ROCM_MAJOR_VERSION}.${ROCM_MINOR_VERSION}.${ROCM_PATCH_VERSION}; "
      "device profile runtime: ${RCCL_DEVICE_PROFILE_RT}")
    if(RCCL_HOST_ROCM_PROFILE_RT)
      message(STATUS "Host ROCm profile runtime: ${RCCL_HOST_ROCM_PROFILE_RT}")
    endif()
  endif()
endif()

if(NOT _enable_full_coverage_request STREQUAL "OFF" AND NOT ENABLE_CODE_COVERAGE)
  message(STATUS "Full coverage request implies ENABLE_CODE_COVERAGE=ON")
  set(ENABLE_CODE_COVERAGE ON CACHE BOOL "Enable code coverage" FORCE)
endif()

### Required for checking HIP device symbols when building with amdclang++
set(CMAKE_REQUIRED_LIBRARIES hip::device)

### Check for hipDeviceMallocUncached support
check_symbol_exists("hipDeviceMallocUncached" "hip/hip_runtime_api.h" HIP_UNCACHED_MEMORY)

### Check for hipHostMallocUncached support
check_symbol_exists("hipHostMallocUncached" "hip/hip_runtime_api.h" HIP_HOST_UNCACHED_MEMORY)

### Check for hipDeviceMallocContiguous support
check_symbol_exists("hipDeviceMallocContiguous" "hip/hip_runtime_api.h" HIP_CONTIGUOUS_MEMORY)

### Check for hipMemImportFromShareableHandle function support
check_symbol_exists("hipMemImportFromShareableHandle" "hip/hip_runtime_api.h" HIP_FABRIC_API_FUNC)

### Check for hipMemFabricHandle_t type (required for fabric API)
include(CheckCXXSourceCompiles)
check_cxx_source_compiles("
  #include <hip/hip_runtime_api.h>
  int main() {
    hipMemFabricHandle_t handle;
    (void)handle;
    return 0;
  }
" HIP_FABRIC_HANDLE_TYPE)

### Check for hipMemcpyBatchAsync support (Copy Engine batch API)
check_symbol_exists("hipMemcpyBatchAsync" "hip/hip_runtime_api.h" HIP_MEMCPY_BATCH_ASYNC)

### Check for cuMem VMM DMA-BUF export support (driver-level dmabuf export).
check_symbol_exists("hipMemGetHandleForAddressRange" "hip/hip_runtime_api.h" HIP_MEM_GET_HANDLE_FOR_ADDR_RANGE)

### Check for uncached VMM allocation type (hipMemAllocationTypeUncached).
check_cxx_source_compiles("
  #include <hip/hip_runtime_api.h>
  int main() {
    hipMemAllocationType t = hipMemAllocationTypeUncached;
    (void)t;
    return 0;
  }
" HIP_VMM_UNCACHED_MEMORY_AVAILABLE)

### Check for host VMM location types (hipMemLocationTypeHost). Stock ROCm 7.0.2
### shares the 7.0.2.x backport's HIP_VERSION but does not declare them.
check_cxx_source_compiles("
  #include <hip/hip_runtime_api.h>
  int main() {
    hipMemLocationType t = hipMemLocationTypeHost;
    (void)t;
    return 0;
  }
" HIP_MEM_LOCATION_TYPE_HOST)

unset(CMAKE_REQUIRED_LIBRARIES)

### Check for indirect function call support
if(ENABLE_IFC)
  if("${hip_version_string}" VERSION_GREATER_EQUAL "5.5.30201")
    set(IFC_ENABLED ON)
    message(STATUS "Indirect function call enabled")
  else()
    set(IFC_ENABLED OFF)
    message(WARNING "Indirect function call disabled - requires HIP version >= 5.5.30201")
  endif()
else()
  set(IFC_ENABLED OFF)
endif()

## Check for LL128 support
if("${hip_version_string}" VERSION_GREATER_EQUAL "6.1.33591")
  set(LL128_ENABLED ON)
  message(STATUS "RCCL LL128 protocol enabled")
else()
  message(STATUS "RCCL LL128 protocol disabled - requires HIP version >= 6.1.33591")
endif()

## Check for Copy Engine (CE) batch API support
## hipMemcpyBatchAsync symbol presence is the sole gate: if the SDK exposes the
## symbol, CE is supported regardless of the exact version string.
if(HIP_MEMCPY_BATCH_ASYNC)
  set(CE_ENABLED ON)
  message(STATUS "Copy Engine (CE) batch API enabled")
else()
  set(CE_ENABLED OFF)
  message(STATUS "Copy Engine (CE) batch API disabled - hipMemcpyBatchAsync not found in hip/hip_runtime_api.h")
endif()

## Check for cuMem VMM DMA-BUF export support
if(HIP_MEM_GET_HANDLE_FOR_ADDR_RANGE)
  set(CUMEM_DMABUF_EXPORT_ENABLED ON)
  message(STATUS "cuMem DMA-BUF export enabled - hipMemGetHandleForAddressRange found")
else()
  set(CUMEM_DMABUF_EXPORT_ENABLED OFF)
  message(STATUS "cuMem DMA-BUF export disabled - hipMemGetHandleForAddressRange not found in hip/hip_runtime_api.h")
endif()

## Check for hsa-runtime64
find_package(hsa-runtime64 REQUIRED)
get_target_property(HSA_INCLUDE_PATH hsa-runtime64::hsa-runtime64 INTERFACE_INCLUDE_DIRECTORIES)
message(STATUS "HSA runtime: ${HSA_INCLUDE_PATH}")

## Check for amd-smi if ROCm 7.11.0 or newer
if(ROCM_VERSION VERSION_GREATER_EQUAL "71100")
  find_package(amd_smi PATHS ${ROCM_PATH}/lib/cmake/amd_smi)
  if(amd_smi_FOUND)
    message(STATUS "amd_smi_INCLUDE_DIR: ${amd_smi_INCLUDE_DIR}")
    message(STATUS "amd_smi_LIB_DIR: ${amd_smi_LIB_DIR}")
    set(SMI_INCLUDE_DIR "${amd_smi_INCLUDE_DIR}" CACHE INTERNAL "amd-smi include directory")
    set(SMI_LIB_DIR "${amd_smi_LIB_DIR}" CACHE INTERNAL "amd-smi library directory")
    set(SMI_LIB_NAME "amd-smi-lib" CACHE INTERNAL "amd-smi-lib for packaging")
    if(NOT EXISTS "${SMI_INCLUDE_DIR}" OR NOT EXISTS "${SMI_LIB_DIR}")
      message(FATAL_ERROR "amd_smi not found in ${SMI_INCLUDE_DIR}")
    endif()
    message(STATUS "Found amd_smi at ${SMI_INCLUDE_DIR}")
    set(SMI_LIBRARIES amd_smi)

    ### Check whether the installed amdsmi headers expose UALoE fabric types.
    ### Classic UALoE headers define AMDSMI_FABRIC_MAX_LOCAL_GPUS plus
    ### amdsmi_fabric_info_t. ROCm 7.14 can ship fabric telemetry enumerators
    ### without that macro; requiring the macro then leaves AMDSMI_FABRIC_DIRECT
    ### off and amdsmi_wrap.h redefines the system enums.
    set(CMAKE_REQUIRED_INCLUDES "${SMI_INCLUDE_DIR}")
    unset(AMDSMI_HEADER_HAS_FABRIC_TELEMETRY CACHE)
    check_cxx_source_compiles("
      #include <amd_smi/amdsmi.h>
      int main() {
        amdsmi_fabric_telemetry_category_t cat = AMDSMI_FABRIC_TELEMETRY_CATEGORY_UNKNOWN;
        (void)cat;
        return 0;
      }
    " AMDSMI_HEADER_HAS_FABRIC_TELEMETRY)
    check_cxx_source_compiles("
      #include <amd_smi/amdsmi.h>
      #if !defined(AMDSMI_FABRIC_MAX_LOCAL_GPUS)
      #error amdsmi.h has no UALoE fabric types
      #endif
      int main() {
        amdsmi_fabric_info_t info{};
        amdsmi_fabric_info_v1_t v1{};
        (void)info;
        (void)v1;
        return 0;
      }
    " AMDSMI_FABRIC_API)
    unset(CMAKE_REQUIRED_INCLUDES)
    if(AMDSMI_HEADER_HAS_FABRIC_TELEMETRY AND NOT AMDSMI_FABRIC_API)
      set(AMDSMI_FABRIC_API TRUE)
      message(STATUS "amdsmi fabric telemetry types found (no AMDSMI_FABRIC_MAX_LOCAL_GPUS) - enabling AMDSMI_FABRIC_DIRECT")
    elseif(AMDSMI_FABRIC_API)
      message(STATUS "amdsmi UALoE fabric API found - enabling AMDSMI_FABRIC_DIRECT")
    else()
      message(STATUS "amdsmi UALoE fabric API not found - using compat types")
    endif()
  endif()
endif()

set(USE_AMDSMI ON CACHE INTERNAL "Force enable AMD SMI path since we use lazy loading, and rsmi path is available as fallback if AMD SMI is not enabled at runtime")

## Commenting this out for full deprecation in a future PR
# if(NOT USE_AMDSMI)
#   ## Fallback to rocm-smi if amd-smi not found or ROCm < 7.11.0
#   message(WARNING "Could not find amd_smi. Falling back to rocm_smi.")
#   find_package(rocm_smi PATHS ${ROCM_PATH}/lib/cmake/rocm_smi)
#   if(rocm_smi_FOUND)
#     set(SMI_INCLUDE_DIR "${rocm_smi_INCLUDE_DIR}" CACHE INTERNAL "rocm-smi include directory")
#     set(SMI_LIB_DIR "${rocm_smi_LIB_DIR}" CACHE INTERNAL "rocm-smi library directory")
#   else()
#     message(WARNING "CMake could not find rocm-smi. Checking old include directory structure for rocm_smi")
#     set(SMI_INCLUDE_DIR "${ROCM_PATH}/rocm_smi/include")
#     set(SMI_LIB_DIR     "${ROCM_PATH}/rocm_smi/lib")
#   endif()

#   if(NOT EXISTS "${SMI_INCLUDE_DIR}" OR NOT EXISTS "${SMI_LIB_DIR}")
#     message(FATAL_ERROR "rocm_smi not found in ${SMI_INCLUDE_DIR}")
#   endif()
#   message(STATUS "Found rocm_smi at ${SMI_INCLUDE_DIR}")
#   set(SMI_LIB_NAME "rocm-smi-lib" CACHE INTERNAL "rocm-smi-lib for packaging")
#   set(SMI_LIBRARIES rocm_smi64)

#   check_include_file_cxx("${SMI_INCLUDE_DIR}/rocm_smi/rocm_smi64Config.h" HAVE_ROCM_SMI64CONFIG)

#   ### Check for RSMI_INIT_FLAG_THRAD_ONLY_MUTEX support
#   file(READ "${SMI_INCLUDE_DIR}/rocm_smi/rocm_smi.h" rocm_smi_incl)
#   string(FIND "${rocm_smi_incl}" "RSMI_INIT_FLAG_THRAD_ONLY_MUTEX" matchres)
#   if(${matchres} EQUAL -1)
#     message(STATUS "RSMI_INIT_FLAG_THRAD_ONLY_MUTEX not supported")
#   else()
#     message(STATUS "RSMI_INIT_FLAG_THRAD_ONLY_MUTEX supported")
#     set(HAVE_ROCM_SMI_THREAD_ONLY_MUTEX True)
#   endif ()
# endif()

## Check for TLS backend (socket encryption, see src/misc/crypt.cc)
set(NCCL_TLS_INCLUDE_DIRS)
if(TLS_BACKEND STREQUAL "OPENSSL3")
  find_package(OpenSSL 3.0 REQUIRED COMPONENTS SSL Crypto)
  add_compile_definitions(NCCL_TLS_BACKEND_OPENSSL3=1)
  list(APPEND NCCL_TLS_INCLUDE_DIRS ${OPENSSL_INCLUDE_DIR})
  include_directories(${NCCL_TLS_INCLUDE_DIRS})
elseif(NOT TLS_BACKEND STREQUAL "")
  message(FATAL_ERROR "Unsupported TLS_BACKEND '${TLS_BACKEND}'; expected OPENSSL3 or empty")
endif()

## Check for BFD library if custom backtrace is requested
if(BUILD_BFD)
  enable_language(C)
  check_include_files(bfd.h HAVE_BFD)
  if (HAVE_BFD)
    message(STATUS "-- Found BFD support")

    ### Required for checking HIP device symbols when building with amdclang++
    set(CMAKE_REQUIRED_LIBRARIES hip::device)

    # Check for specific BFD feature support
    CHECK_SYMBOL_EXISTS(bfd_get_section_flags "bfd.h" HAVE_DECL_BFD_GET_SECTION_FLAGS)
    CHECK_SYMBOL_EXISTS(bfd_get_section_vma   "bfd.h" HAVE_DECL_BFD_GET_SECTION_VMA)
    CHECK_CXX_SOURCE_COMPILES(
      "#include <bfd.h>

       int main (int argc, char **argv){
           bfd_size_type size;
           bfd abfd;
           asection sec;
           size = bfd_section_size(&abfd, &sec);
           return (int)(size);
       }"
      HAVE_TWO_ARG_BFD_SECTION_SIZE)

    unset(CMAKE_REQUIRED_LIBRARIES)

    # Check for iberty support
    find_library(HAVE_IBERTY iberty PATHS /usr/lib64 /usr/lib/ PATH_SUFFIXES x86_64-linux-gnu)
    if(HAVE_IBERTY)
      message(STATUS "iberty found @ ${HAVE_IBERTY}")
    endif()

    # Check for demangle support
    find_path(DEMANGLE_DIR demangle.h PATHS /usr/include PATH_SUFFIXES libiberty)
    if(NOT DEMANGLE_DIR)
      message(WARNING "Could not find demangle.h ${DEMANGLE_DIR}")
    else()
      message(STATUS "Found demangle.h in ${DEMANGLE_DIR}")
    endif()
  else()
    message(WARNING "bfd.h header not found - Disabling custom backtrace")
  endif()
endif()



# Check for --amdgpu-kernarg-preload-count
check_cxx_compiler_flag("-mllvm --amdgpu-kernarg-preload-count=16" HAVE_KERNARG_PRELOAD)
if (HAVE_KERNARG_PRELOAD AND NOT DISABLE_KERNARG_PRELOAD)
  message(STATUS "Kernarg preloading to SGPR enabled")
elseif (HAVE_KERNARG_PRELOAD AND DISABLE_KERNARG_PRELOAD)
  message(STATUS "Kernarg preloading to SGPR disabled by DISABLE_KERNARG_PRELOAD=ON")
endif()

check_cxx_compiler_flag("-parallel-jobs=12" HAVE_PARALLEL_JOBS)
if (HAVE_PARALLEL_JOBS)
  message(STATUS "Parallel jobs enabled")
endif()

## Disable WARP_SPEED if the build environment is invalid
set(WARP_SPEED_SUPPORTED_ARCHS "gfx950" "gfx950:xnack-" "gfx950:xnack+")
set(ARCH_MATCH_FOUND OFF)
foreach(ARCH IN LISTS GPU_TARGETS)
  if(ARCH IN_LIST WARP_SPEED_SUPPORTED_ARCHS)
    set(ARCH_MATCH_FOUND ON)
  endif()
endforeach()
if (NOT ARCH_MATCH_FOUND)
  set(ENABLE_WARP_SPEED OFF)
  message(WARNING "Can only build WARP_SPEED for supported GPU_TARGETS: ${WARP_SPEED_SUPPORTED_ARCHS}; current GPU_TARGETS: ${GPU_TARGETS}; so disabling WARP_SPEED build")
endif()


# cmake_host_system_information(RESULT HOST_OS_ID QUERY DISTRIB_ID) ## Requires cmake 3.22
execute_process(
  COMMAND bash -c "grep '^ID=' /etc/os-release | cut -d'=' -f2 | cut -d'\"' -f2"
  OUTPUT_VARIABLE HOST_OS_ID
  OUTPUT_STRIP_TRAILING_WHITESPACE
)

execute_process(
  COMMAND bash -c "grep '^ID_LIKE=' /etc/os-release | cut -d'=' -f2 | cut -d'\"' -f2"
  OUTPUT_VARIABLE HOST_OS_FAMILY
  OUTPUT_STRIP_TRAILING_WHITESPACE
)

# Check for ROCTX
if(ROCTX)
  find_library(ROCTX_LIB NAMES roctx64)
  find_path(ROCTRACER_INCLUDE_DIR "roctracer/roctx.h")
  if(ROCTX_LIB AND ROCTRACER_INCLUDE_DIR)
    set(ROCTX_ENABLE ON)
    message(STATUS "ROCTX include directory found: ${ROCTRACER_INCLUDE_DIR}")
    message(STATUS "ROCTX library found: ${ROCTX_LIB}")
  else()
    message(WARNING "ROCTX library not found. Skipping ROCTX linking.")
  endif()
endif()

# Determine version from makefiles/version.mk and fill in templates
#==================================================================================================
## parse version from Makefile NCCL_MAJOR, NCCL_MINOR, NCCL_PATCH must exist
## NCCL_SUFFIX is optional
## NCCL_VERSION formatting is ((X) * 1000 + (Y) * 100 + (Z)) so we must first detect one or two digits first
if(NOT DEFINED NCCL_MAJOR)
file(READ makefiles/version.mk version_mk_text)
if("${version_mk_text}" MATCHES "NCCL_MAJOR *:= *([0-9]*)")
  set(NCCL_MAJOR ${CMAKE_MATCH_1})
else()
  message(FATAL_ERROR "Failed to parse NCCL_MAJOR")
endif()
if("${version_mk_text}" MATCHES "NCCL_MINOR *:= *([0-9]*)")
  set(NCCL_MINOR ${CMAKE_MATCH_1})
else()
  message(FATAL_ERROR "Failed to parse NCCL_MINOR")
endif()
if("${version_mk_text}" MATCHES "NCCL_PATCH *:= *([0-9]*)")
  set(NCCL_PATCH ${CMAKE_MATCH_1})
else()
  message(FATAL_ERROR "Failed to parse NCCL_PATCH")
endif()
# Parse NCCL_SUFFIX line-by-line to avoid multiline regex pitfalls.
set(NCCL_SUFFIX "")
string(REPLACE "\n" ";" _version_mk_lines "${version_mk_text}")
foreach(_line IN LISTS _version_mk_lines)
  if("${_line}" MATCHES "^NCCL_SUFFIX[ \t]*:=[ \t]*(.*)$")
    set(NCCL_SUFFIX "${CMAKE_MATCH_1}")
    string(STRIP "${NCCL_SUFFIX}" NCCL_SUFFIX)
    break()
  endif()
endforeach()
if("${version_mk_text}" MATCHES "PKG_REVISION *:= *([0-9]*)")
  set(PKG_REVISION ${CMAKE_MATCH_1})
else()
  message(FATAL_ERROR "Failed to parse PKG_REVISION")
endif()
if("${NCCL_PATCH}" MATCHES "[0-9][0-9]")
  set(NCCL_VERSION "${NCCL_MAJOR}${NCCL_MINOR}${NCCL_PATCH}")
else()
  set(NCCL_VERSION "${NCCL_MAJOR}${NCCL_MINOR}0${NCCL_PATCH}")
endif()
endif()

## Setup VERSION
set(VERSION_STRING "${NCCL_MAJOR}.${NCCL_MINOR}.${NCCL_PATCH}")
rocm_setup_version(VERSION ${VERSION_STRING})

## Fill in version information for main header file
file(MAKE_DIRECTORY "${PROJECT_BINARY_DIR}/include")
file(MAKE_DIRECTORY "${PROJECT_BINARY_DIR}/include/rccl")
configure_file(src/nccl.h.in ${PROJECT_BINARY_DIR}/include/rccl/rccl.h) # For external linking
configure_file(src/nccl.h.in ${PROJECT_BINARY_DIR}/include/nccl.h)      # Used by some internal files

find_package(Python3 COMPONENTS Interpreter REQUIRED)
if (NOT Python3_FOUND)
  message(FATAL_ERROR "RCCL requires Python3 for generating host/device tables")
endif()

## Compile tuner/*.csv into librccl.so so the built-in CSV tuner works without
## the files being staged on every node. Disk locations remain as overrides.
set(RCCL_EMBEDDED_TUNER_SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/tuner/embed_tuner_configs.py)
set(RCCL_EMBEDDED_TUNER_HEADER ${PROJECT_BINARY_DIR}/include/rccl_tuner_embedded_configs.h)
# Always run, like update_git_version: an OUTPUT/DEPENDS command re-runs only
# when an input is newer than the output, so deleting a CSV would leave it
# embedded. The script rewrites the header only when the content changes, so
# running every build does not churn rebuilds.
add_custom_target(rccl_embedded_tuner_configs
  ALL
  COMMAND ${Python3_EXECUTABLE} ${RCCL_EMBEDDED_TUNER_SCRIPT}
          ${CMAKE_CURRENT_SOURCE_DIR}/tuner
          ${RCCL_EMBEDDED_TUNER_HEADER}
  DEPENDS ${RCCL_EMBEDDED_TUNER_SCRIPT}
  BYPRODUCTS ${RCCL_EMBEDDED_TUNER_HEADER}
  COMMENT "Embedding RCCL tuner configurations"
  VERBATIM)

# Example plugins are C sources
if(BUILD_TESTS AND BUILD_PLUGIN_EXAMPLES)
  enable_language(C)
endif()

# Add subdirectories
#==================================================================================================
# Source directory contains library creation
# ENABLE_MPI_TESTS is consumed here as well as under test/: MPI tests poke
# librccl internals, so Release builds must export those symbols.
option(ENABLE_MPI_TESTS "Enable MPI-based tests" OFF)
add_subdirectory(src)

# ACCL timing-decomposition profiler plugin. This is a separately loaded,
# host-only shared library, so building it for every RCCL package does not add
# instrumentation or runtime overhead to librccl.so. Set BUILD_PROFILER_ACCL=OFF
# for installations that do not want to ship the optional plugin.
if(BUILD_PROFILER_ACCL)
  add_subdirectory(plugins/profiler/accl)
endif()

# NCCL Inspector profiler plugin. Built as its own .so and loaded at runtime via
# NCCL_PROFILER_PLUGIN; the MPI tests pick up the in-tree build automatically.
if(BUILD_PROFILER_INSPECTOR)
  add_subdirectory(plugins/profiler/inspector)
endif()

# LLVM IR / bitcode for nccl_device APIs (HIP / AMDGPU)
#==================================================================================================
# When NCCL_EMIT_LLVM_IR=ON, build a standalone LLVM bitcode artifact (librccl_device.bc)
# plus a C wrapper header (nccl_device_wrapper.h) from src/include/nccl_device/.
# The bitcode is generated from the hipify-staged headers that librccl.so itself
# is compiled from, so the IR is guaranteed to match the host library.
#
# When NCCL_EMIT_LTO_IR=ON, build librccl_device.ltoir from the same sources:
# the same public surface, but with the optimizer not yet run, so inlining is
# deferred to the consumer's device link. The two knobs are independent; either,
# both, or neither may be set.
if(NCCL_EMIT_LLVM_IR OR NCCL_EMIT_LTO_IR)
  add_subdirectory(bindings/ir)
endif()
if(NCCL_EMIT_LLVM_IR)
  # bindings/ir/ reads headers out of ${PROJECT_BINARY_DIR}/hipify, which is
  # populated by the copy_nccl_device_headers target defined in src/CMakeLists.txt.
  # nccl_device_header_symlinks provides the un-suffixed core.h/comm.h/gin.h
  # aliases (hipify renames them to *_tmp.h) that the verbatim IR wrapper needs.
  add_dependencies(llvm_ir copy_nccl_device_headers nccl_device_header_symlinks)
  # A GIN build's device headers include the rocSHMEM GDA headers that
  # copy_rocshmem_headers copies into the build tree.
  if(ENABLE_ROCSHMEM_GIN AND TARGET copy_rocshmem_headers)
    add_dependencies(llvm_ir copy_rocshmem_headers)
  endif()
  # Convenience aggregate target: builds librccl.so together with the bitcode.
  add_custom_target(rccl_with_ir ALL DEPENDS rccl llvm_ir)
endif()
if(NCCL_EMIT_LTO_IR)
  # Same staged-header dependency as llvm_ir: the LTO IR is compiled from the
  # identical translation unit, so it needs the hipify pass to have run too.
  add_dependencies(ltoir copy_nccl_device_headers nccl_device_header_symlinks)
  if(ENABLE_ROCSHMEM_GIN AND TARGET copy_rocshmem_headers)
    add_dependencies(ltoir copy_rocshmem_headers)
  endif()
  # Convenience aggregate target: builds librccl.so together with the LTO IR.
  add_custom_target(rccl_with_ltoir ALL DEPENDS rccl ltoir)
endif()

# nccl4py Python bindings (opt-in)
#==================================================================================================
# When BUILD_NCCL4PY=ON, expose the `uv`-driven wheel/dev targets defined in
# bindings/nccl4py/CMakeLists.txt. This is opt-in (OFF by default) so a normal
# RCCL build never requires `uv` or a managed Python toolchain. The wheel build
# itself is CUDA/HIP-header free (see bindings/nccl4py/setup.py); librccl.so is
# resolved at runtime via dlopen, so we only add a build-order dependency on the
# rccl target for convenience when running the bindings against a fresh build.
if(BUILD_NCCL4PY)
  add_subdirectory(bindings/nccl4py)
  if(TARGET nccl4py AND TARGET rccl)
    add_dependencies(nccl4py rccl)
  endif()
endif()

# Install settings
#==================================================================================================
## Specify install targets
rocm_install_targets(TARGETS rccl)
rocm_install(FILES       ${PROJECT_BINARY_DIR}/include/rccl/rccl.h src/include/plugin/nccl_net.h
             DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/rccl)
rocm_install(FILES       src/include/api_trace.h
             DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/rccl/amd_detail)
rocm_install(FILES       ${PROJECT_BINARY_DIR}/include/nccl.h
                         ${PROJECT_BINARY_DIR}/include/nccl_device.h
             DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
rocm_install(DIRECTORY   ${PROJECT_BINARY_DIR}/include/nccl_device/
             DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/nccl_device)
# Install SDMA device headers so consumers can compile GIN SDMA device templates
# without depending on ROCSHMEM_SOURCE_DIR.
if(ENABLE_ROCSHMEM_GIN AND ROCSHMEM_SOURCE_DIR)
  rocm_install(FILES
    ${ROCSHMEM_SOURCE_DIR}/src/sdma/anvil_device.hpp
    ${ROCSHMEM_SOURCE_DIR}/src/sdma/sdma_opcodes.h
    ${ROCSHMEM_SOURCE_DIR}/src/sdma/sdma_pkt_struct.h
    ${ROCSHMEM_SOURCE_DIR}/src/sdma/sdma_pkt_struct_mi4.h
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/nccl_device/gin/anvil_sdma/sdma)
endif()
## Optional: install device IR artifacts when NCCL_EMIT_LLVM_IR and/or
## NCCL_EMIT_LTO_IR is enabled. librccl_device.bc, librccl_device.ltoir,
## nccl_device_wrapper.h, hipified nccl_device headers, and nccl.h (same as
## rccl.h; nccl_device #includes <nccl.h>) are produced before install because
## rccl_with_ir / rccl_with_ltoir are part of ALL.
if(NCCL_EMIT_LLVM_IR OR NCCL_EMIT_LTO_IR)
  ## Header surface is identical for both artifacts, so install it once.
  rocm_install(FILES       ${PROJECT_BINARY_DIR}/include/nccl_device_wrapper.h
                           ${PROJECT_BINARY_DIR}/include/nccl_device.h
                           ${PROJECT_BINARY_DIR}/include/nccl.h
               DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/rccl)
  rocm_install(DIRECTORY   ${PROJECT_BINARY_DIR}/include/nccl_device
               DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/rccl)
endif()
if(NCCL_EMIT_LLVM_IR)
  rocm_install(FILES       ${PROJECT_BINARY_DIR}/lib/librccl_device.bc
               DESTINATION ${CMAKE_INSTALL_LIBDIR}/rccl)
endif()
if(NCCL_EMIT_LTO_IR)
  rocm_install(FILES       ${PROJECT_BINARY_DIR}/lib/librccl_device.ltoir
               DESTINATION ${CMAKE_INSTALL_LIBDIR}/rccl)
endif()
## tuner/*.csv is compiled into librccl.so (see rccl_embedded_tuner_configs above),
## so nothing is copied to the build tree or installed. A CSV placed in
## <libdir>/tuner/ or share/rccl/tuner/ still overrides the embedded defaults.
##
## Migration: dropping these rules does not delete copies an earlier build or
## install already wrote, and those still win over the embedded map. Package
## upgrades remove the installed copy, but `cmake --install` over an existing
## prefix does not, and an incremental build tree keeps <builddir>/tuner/ next
## to librccl.so. Delete those by hand to pick up the embedded defaults.
rocm_export_targets(
  NAMESPACE roc::
  TARGETS   rccl
  DEPENDS   hip)

## Set package dependencies
if(BUILD_ADDRESS_SANITIZER)
  set(DEPENDS_HIP_RUNTIME "hip-runtime-amd-asan" )
else()
  set(DEPENDS_HIP_RUNTIME "hip-runtime-amd" )
endif()

rocm_package_add_dependencies(DEPENDS "${DEPENDS_HIP_RUNTIME} >= 4.5.0" "${SMI_LIB_NAME}")
set(CPACK_DEB_COMPONENT_INSTALL ON)
set(CPACK_DEBIAN_PACKAGE_SHLIBDEPS ON)
set(CPACK_DEBIAN_PACKAGE_SHLIBDEPS_PRIVATE_DIRS "${ROCM_PATH}/lib")
set(CPACK_RPM_COMPONENT_INSTALL ON)
set(CPACK_RPM_EXCLUDE_FROM_AUTO_FILELIST_ADDITION "/opt" "${ROCM_PATH}")

find_file (DEBIAN debian_version debconf.conf PATHS /etc)
if(DEBIAN)
  # Write copyright file
  file(WRITE "${CMAKE_BINARY_DIR}/copyright"
  "Format: https://www.debian.org/doc/packaging-manuals/copyright-format/1.0/
Upstream-Name: rccl
Source: https://github.com/ROCm/rccl

Files: *
Copyright: (c) 2016-2020, NVIDIA CORPORATION. All rights reserved.
Modifications Copyright (c) 2020-2023 Advanced Micro Devices, Inc. All rights reserved.
Modifications Copyright (c) Microsoft Corporation. Licensed under the MIT License.
License: See LICENSE.txt for license information\n")
  rocm_install(FILES "${CMAKE_BINARY_DIR}/copyright" DESTINATION ${CMAKE_INSTALL_DATADIR}/rccl)
  # Write changelog file
  find_program( date_executable date )
  execute_process(COMMAND ${date_executable} -R OUTPUT_VARIABLE TIMESTAMP)
  file(WRITE "${CMAKE_BINARY_DIR}/changelog"
  "rccl (${VERSION_STRING}-1) unstable; urgency=medium

  * Initial release.

 -- RCCL Maintainer <rccl-maintainer@amd.com>  ${TIMESTAMP}\n")
  find_program( gzip_executable gzip )
  execute_process(COMMAND bash "-c" "${gzip_executable} -9 -c -n ${CMAKE_BINARY_DIR}/changelog"
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR} OUTPUT_FILE "${CMAKE_BINARY_DIR}/changelog.Debian.gz")
  rocm_install(FILES "${CMAKE_BINARY_DIR}/changelog.Debian.gz" DESTINATION ${CMAKE_INSTALL_DATADIR}/rccl)
  set(CPACK_DEBIAN_PACKAGE_DESCRIPTION "ROCm Communication Collectives Library
  Optimized primitives for collective multi-GPU communication")
endif()

## Install RCCL RAS client (built in src/CMakeLists.txt)
rocm_install(TARGETS rcclras)

if(BUILD_TESTS)
  enable_testing()
  rocm_package_setup_component(clients)
  rocm_package_setup_client_component(tests PACKAGE_NAME unittests)
  if(BUILD_PLUGIN_EXAMPLES)
    add_subdirectory(plugins/net/example)
    add_subdirectory(plugins/tuner/example)
    add_subdirectory(plugins/profiler/example)
    add_subdirectory(plugins/profiler/proxytrace)
    add_subdirectory(plugins/env/example)
    add_subdirectory(plugins/env/json)
    add_subdirectory(plugins/gin/example)
    add_subdirectory(plugins/mixed/example)
    add_subdirectory(plugins/rma/example)
  endif()
  add_subdirectory(test)

endif()

rocm_create_package(
  NAME        rccl
  DESCRIPTION "ROCm Communication Collectives Library"
  MAINTAINER  "RCCL Maintainer <rccl-maintainer@amd.com>"
  LDCONFIG)

rccl_add_nccl_compat_package_targets()

if(GENERATE_SYM_KERNELS)
  target_compile_definitions(rccl PRIVATE GENERATE_SYM_KERNELS)
endif()

# Off by default: the NET_IB/NET_SOCK profiler events instrument the network
# data path, so they are opt-in rather than always compiled in.
if(ENABLE_NET_PROFILING)
  target_compile_definitions(rccl PRIVATE NCCL_ENABLE_NET_PROFILING)
endif()

# Keep librccl outputs in the top-level build dir for existing scripts.
set_target_properties(rccl PROPERTIES
  ARCHIVE_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}"
  LIBRARY_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}"
  RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}")
