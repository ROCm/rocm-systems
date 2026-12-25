###############################################################################
# Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to
# deal in the Software without restriction, including without limitation the
# rights to use, copy, modify, merge, publish, distribute, sublicense, and/or
# sell copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
# FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
# IN THE SOFTWARE.
###############################################################################

cmake_minimum_required(VERSION 3.20 FATAL_ERROR)

# Set root directory for ROCm Systems shared files
set(ROCM_SYSTEMS_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../..")

###############################################################################
# AVOID IN SOURCE BUILD
###############################################################################
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_BINARY_DIR AND
   CMAKE_CURRENT_SOURCE_DIR STREQUAL CMAKE_SOURCE_DIR)
  set(MSG "")
  message(STATUS "Warning! Building from the source directory is not recommended")
  message(STATUS "If unintended, please remove 'CMakeCache.txt' and 'CMakeFiles'")
  message(STATUS "and build from a separate directory")
  message(FATAL_ERROR "In-source build")
endif()

###############################################################################
# CONFIGURATION OPTIONS
###############################################################################

option(PROFILE "Enable statistics and timing support" OFF)
option(USE_RO "Enable RO backend" OFF)
option(USE_HOST_VERBS "Enable host-side verbs networking layer (src/net)" OFF)
option(USE_IPC "Enable IPC support (using HIP)" ON)
option(USE_GDA "Enable GDA backend" OFF)
option(USE_SDMA "Enable SDMA transport (MI300X+). Implied by USE_IPC." ${USE_IPC})
option(USE_LDS_STAGE "Enable LDS-staged async IPC copy on gfx1250, using the portable async global<->LDS backend" OFF)
option(USE_TDM "Enable TDM (Tensor Data Mover) specifically for LDS-staged IPC transfers on gfx1250." OFF)
option(USE_THREADS "Enable workgroup threads to share network queues" OFF)
option(USE_WF_COAL "Enable wavefront message coalescing" OFF)
option(USE_FUNC_CALL "Force compiler to use function calls on library API" OFF)
option(USE_SHARED_CTX "Request support for shared ctx between WG" OFF)
option(USE_SINGLE_NODE "Enable single node support only." OFF)
option(USE_HDP_FLUSH "Force flush the HDP cache." OFF)
option(USE_HDP_FLUSH_HOST_SIDE "Use a polling thread to flush the HDP cache on the host." OFF)
option(USE_ROCPROFILER_REGISTER "Register rocSHMEM API tables with rocprofiler-register so rocprofiler-sdk tools can trace host-stream APIs." ON)

option(BUILD_FUNCTIONAL_TESTS "Build the functional tests (uses MPI if available, otherwise SLR)" OFF)
option(BUILD_EXAMPLES "Build the examples" OFF)
option(BUILD_UNIT_TESTS "Build the unit tests (Requires MPI)" OFF)
option(BUILD_TESTS_ONLY "Build only tests. Used to link against rocSHMEM in a ROCm Release" OFF)
option(BUILD_TOOLS "Build binary tools (e.g., rocshmem_info)" ON)

# Limit this control to final native executable device links. The HIP-wide
# HIP_CLANG_NUM_PARALLEL_JOBS control also changes compilation options.
set(ROCSHMEM_NATIVE_LINK_JOBS "31" CACHE STRING
    "Number of parallel jobs for final executable device links (maps to --offload-jobs)")
if(NOT ROCSHMEM_NATIVE_LINK_JOBS MATCHES "^[1-9][0-9]*$")
  message(FATAL_ERROR "ROCSHMEM_NATIVE_LINK_JOBS must be a positive integer")
endif()

function(_rocshmem_set_native_link_jobs target)
  if(NOT ROCSHMEM_NATIVE_LINK_JOBS GREATER 1)
    return()
  endif()
  if(NOT HIP_CLANG_SUPPORTS_PARALLEL_JOBS)
    message(WARNING
      "HIP --offload-jobs is unavailable; linking ${target} with one device-link job")
    return()
  endif()
  if(DEFINED HIP_CLANG_NUM_PARALLEL_JOBS AND HIP_CLANG_NUM_PARALLEL_JOBS GREATER 1)
    message(WARNING
      "HIP_CLANG_NUM_PARALLEL_JOBS already sets --offload-jobs; "
      "skipping ROCSHMEM_NATIVE_LINK_JOBS for ${target}")
    return()
  endif()
  target_link_options(${target} PRIVATE
    "--offload-jobs=${ROCSHMEM_NATIVE_LINK_JOBS}")
endfunction()

option(BUILD_CTESTS "Register tests with CTest for tier-based execution" ON)

option(BUILD_LOCAL_GPU_TARGET_ONLY "Build only for GPUs detected on this machine" OFF)
option(BUILD_CODE_COVERAGE "Build with code coverage flags (gcc only)" OFF)
option(BUILD_DEBUG_TRACE_HOST "Compile in host-side trace logging (LOG_API/TRACE)" OFF)
option(BUILD_DEBUG_TRACE_DEVICE "Compile in device-side trace logging (LOGD_API/TRACE)" OFF)
option(BUILD_DEBUG_DEVICE "Compile in device-side logging (LOGD_WARN/INFO and GDA error checking)" OFF)

option(GDA_IONIC "Build for AMD Pensando IONIC RDMA provider" OFF)
option(GDA_BNXT "Build for Broadcom BNXT RDMA provider" OFF)
option(GDA_MLX5 "Build for Mellanox MLX5 RDMA provider" OFF)
option(ASAN "Enable AddressSanitizer" ${ASAN})

set(GDA_PROVIDERS "")
foreach(gda_provider IN ITEMS IONIC BNXT MLX5)
  if(GDA_${gda_provider})
    list(APPEND GDA_PROVIDERS "${gda_provider}")
  endif()
endforeach()
list(LENGTH GDA_PROVIDERS GDA_PROVIDER_COUNT)

# default to provider multiplexer only when multiple providers enabled
if(GDA_PROVIDER_COUNT GREATER 1)
  set(GDA_MUX_DEFAULT ON)
else()
  set(GDA_MUX_DEFAULT OFF)
endif()
option(GDA_MUX "Build provider multiplexer with runtime dispatch to hardware-specific provider"
       ${GDA_MUX_DEFAULT})

# Gate the QueuePair device provider dispatch on __constant__ constmem. Always ON
# for rocSHMEM's own build; consumers that embed only the GDA QueuePair headers
# (e.g. RCCL's GIN path) set it OFF so device dispatch reads a per-instance
# provider member instead, carrying no __constant__ global. Internal, not a
# user-facing option — do not expose in ccmake.
set(USE_CONSTMEM ON CACHE INTERNAL "QueuePair device dispatch reads __constant__ constmem (internal)")

if(USE_GDA)
  if(GDA_PROVIDER_COUNT EQUAL 0)
    message(WARNING "GDA support requested, but no GDA provider enabled - disabling GDA")
    set(USE_GDA OFF)
    set(GDA_MUX OFF)
  elseif(GDA_PROVIDER_COUNT EQUAL 1 AND GDA_MUX)
    message(WARNING "GDA provider multiplexer enabled, but only ${GDA_PROVIDERS} provider enabled")
  elseif(GDA_PROVIDER_COUNT GREATER 1 AND NOT GDA_MUX)
    message(FATAL_ERROR "Multiple GDA providers enabled, but provider multiplexer support disabled")
  endif()
endif()

set(USE_EXTERNAL_MPI AUTO CACHE STRING "Link with an external MPI (required if used MPI is ABI incompatible with Open MPI v5)")
set_property(CACHE USE_EXTERNAL_MPI PROPERTY STRINGS AUTO ON OFF)

###############################################################################
# PROJECT
###############################################################################
include(${CMAKE_SOURCE_DIR}/cmake/setup_project.cmake)

## Setup VERSION
set(VERSION_STRING 3.10.0)
message(STATUS "rocSHMEM Version: " "${VERSION_STRING}")

project(rocshmem VERSION ${VERSION_STRING} LANGUAGES CXX)

# Must run after project(... LANGUAGES CXX) so CMAKE_CXX_COMPILER is populated;
# querying it any earlier silently returns an empty path here, which then
# corrupts the -Wl,-rpath, link flag added for ASAN builds below.
if (ASAN)
  execute_process(
    COMMAND ${CMAKE_CXX_COMPILER} -print-file-name=libclang_rt.asan-x86_64.so
    OUTPUT_VARIABLE ASAN_RUNTIME_PATH OUTPUT_STRIP_TRAILING_WHITESPACE)
  get_filename_component(ASAN_RUNTIME_DIR "${ASAN_RUNTIME_PATH}" DIRECTORY)
  message(STATUS "ASAN runtime directory: ${ASAN_RUNTIME_DIR}")
endif()

find_package(ROCmCMakeBuildTools)
include(ROCMCreatePackage)
include(ROCMInstallTargets)
include(ROCMCheckTargetIds)

rocm_setup_version(VERSION ${VERSION_STRING})

find_package(hip REQUIRED)

#############################################################################
# DETECT POD CAPABILITY
#############################################################################
# Try to find AMD SMI library
find_package(amd_smi QUIET)

set(HAVE_AMDSMI_GPU_FABRIC_INFO FALSE)

if(TARGET amd_smi)
  include(CheckLibraryExists)
  include(CheckCXXSourceCompiles)
  include(CMakePushCheckState)

  # Check if AMD SMI library has fabric info support
  cmake_push_check_state(RESET)
  set(CMAKE_REQUIRED_LIBRARIES amd_smi)
  check_library_exists(amd_smi amdsmi_get_gpu_fabric_info "" HAVE_AMDSMI_FABRIC_FUNC)
  cmake_pop_check_state()

  cmake_push_check_state(RESET)
  if(hip_INCLUDE_DIRS)
    set(CMAKE_REQUIRED_INCLUDES ${hip_INCLUDE_DIRS})
  endif()
  set(CMAKE_REQUIRED_DEFINITIONS -D__HIP_PLATFORM_AMD__)
  check_cxx_source_compiles("
    #include <hip/hip_runtime_api.h>
    int main() {
      hipMemFabricHandle_t handle;
      (void)handle;
      return 0;
    }
  " HAVE_HIP_FABRIC_HANDLE)
  cmake_pop_check_state()

  # Both conditions must be met for full fabric support
  if(HAVE_AMDSMI_FABRIC_FUNC AND HAVE_HIP_FABRIC_HANDLE)
    set(HAVE_AMDSMI_GPU_FABRIC_INFO TRUE)
    message(STATUS "AMD SMI library found with fabric info support - enabling pod-based IPC capability detection")
  else()
    if(NOT HAVE_AMDSMI_FABRIC_FUNC)
      message(STATUS "AMD SMI library found but lacks amdsmi_get_gpu_fabric_info - disabling pod-based IPC capability detection")
    endif()
    if(NOT HAVE_HIP_FABRIC_HANDLE)
      message(STATUS "HIP runtime lacks hipMemFabricHandle_t support (requires ROCm 7.14+) - disabling fabric handle features")
    endif()
  endif()
else()
  message(STATUS "AMD SMI library not found - disabling pod-based IPC capability detection")
endif()

#############################################################################
# SET GPU ARCHITECTURES
#############################################################################
include(cmake/rocm_local_targets.cmake)

set(DEFAULT_GPUS
    gfx90a;
    gfx1100;
    gfx1201;
    gfx942)

if(${ROCM_MAJOR_VERSION} GREATER 6)
  list(APPEND DEFAULT_GPUS gfx950)
endif()

if(${ROCM_MAJOR_VERSION} GREATER 7 OR (${ROCM_MAJOR_VERSION} EQUAL 7 AND ${ROCM_MINOR_VERSION} GREATER_EQUAL 14))
  list(APPEND DEFAULT_GPUS gfx1250 gfx1250-strict)
endif()

if($ENV{BUILD_LOCAL_GPU_TARGET_ONLY})
  set(BUILD_LOCAL_GPU_TARGET_ONLY ON)
endif()

if (BUILD_LOCAL_GPU_TARGET_ONLY)
  message(STATUS "Building only for local GPU target")
  if (COMMAND rocm_local_targets)
    rocm_local_targets(DEFAULT_GPUS)
  else()
    message(WARNING "Unable to determine local GPU targets. Falling back to default GPUs.")
  endif()
endif()

set(DEFAULT_GPU_TARGETS "${DEFAULT_GPUS}" CACHE STRING
    "Target default GPUs if GPU_TARGETS is not defined.")

# When the user supplies GPU_TARGETS:
#   - Normalise comma/semicolon separators
#   - Dedupe on the exact string, since the same base arch may legitimately
#     appear more than once with different feature suffixes (e.g.
#     gfx90a:xnack+;gfx90a:xnack-) to fat-binary both variants
# rocm_check_target_ids validates each entry with a real compiler-flag check
# (-xhip --offload-arch=<entry>), so feature-suffixed entries like
# gfx950:sramecc+:xnack- are validated natively and echoed back verbatim on
# success — no separate bare/full bookkeeping is needed.
if(GPU_TARGETS)
  string(REPLACE "," ";" GPU_TARGETS "${GPU_TARGETS}")
  list(REMOVE_DUPLICATES GPU_TARGETS)
endif()

include(cmake/AsanGpuTargets.cmake)

# GPU_TARGETS is FORCE-written from SUPPORTED_GPUS below, so the policy would
# otherwise feed on its own output and a later -DASAN=OFF would never bring
# back the dropped families. Re-derive from the request instead; still matching
# what we wrote last time means nobody edited it.
if(DEFINED ROCSHMEM_GPU_TARGETS_DERIVED AND GPU_TARGETS STREQUAL ROCSHMEM_GPU_TARGETS_DERIVED)
  set(GPU_TARGETS "${ROCSHMEM_GPU_TARGETS_REQUESTED}")
else()
  set(ROCSHMEM_GPU_TARGETS_REQUESTED "${GPU_TARGETS}" CACHE INTERNAL
      "GPU_TARGETS as requested, before ASAN normalisation and validation")
endif()

if(ASAN)
  if(GPU_TARGETS)
    rocshmem_asan_adjust_gpu_targets(GPU_TARGETS ${GPU_TARGETS})
  else()
    rocshmem_asan_adjust_gpu_targets(DEFAULT_GPU_TARGETS ${DEFAULT_GPU_TARGETS})
  endif()
endif()

if(GPU_TARGETS)
  set(_requested_gpus ${GPU_TARGETS})
else()
  set(_requested_gpus ${DEFAULT_GPU_TARGETS})
endif()

if(COMMAND rocm_check_target_ids)
  message(STATUS "Checking for ROCm support for GPU targets: " "${_requested_gpus}")
  rocm_check_target_ids(SUPPORTED_GPUS TARGETS ${_requested_gpus})
else()
  message(WARNING "Unable to check for supported GPU targets.")
  set(SUPPORTED_GPUS ${_requested_gpus})
endif()

# The ASAN policy already failed if it kept nothing; this catches the compiler
# rejecting everything it kept, e.g. because of conflicting CXXFLAGS.
if(ASAN AND NOT SUPPORTED_GPUS)
  message(FATAL_ERROR
    "ASAN requires a GPU target that supports xnack, but none of the "
    "requested GPU targets passed rocm_check_target_ids: ${_requested_gpus}")
endif()

# GPU_TARGETS_FULL: validated arch strings with feature suffixes intact.
# Consumed by DeviceBitcode.cmake to embed correct amdhsa.target metadata in
# the device bitcode — HIP error 209 occurs if the suffix in the bitcode
# metadata does not match the active feature configuration of the GPU.
# Keyed on whether SUPPORTED_GPUS carries a suffix, not on whether the user set
# GPU_TARGETS: under ASAN the defaults path produces :xnack+ too. Cleared
# otherwise, which costs nothing since the fallback is the same bare list.
if(SUPPORTED_GPUS MATCHES ":")
  set(GPU_TARGETS_FULL "${SUPPORTED_GPUS}" CACHE STRING
    "Validated GPU arch strings with feature suffixes (consumed by DeviceBitcode.cmake)" FORCE)
else()
  unset(GPU_TARGETS_FULL CACHE)
endif()

set(GPU_TARGETS "${SUPPORTED_GPUS}" CACHE STRING "GPU architectures to compile for" FORCE)
set(ROCSHMEM_GPU_TARGETS_DERIVED "${GPU_TARGETS}" CACHE INTERNAL
    "Last value written to GPU_TARGETS above, so the next configure can tell a user edit from this project's own output")

message(STATUS "Compiling for ${GPU_TARGETS}")

###############################################################################
# CREATE ROCSHMEM LIBRARY
###############################################################################
if (NOT BUILD_TESTS_ONLY)
  # Host-only shared library: librocshmem_host.so — no -fgpu-rdc.
  # Contains all purely host-side sources.
  add_library(rocshmem_host SHARED)
  add_library(roc::rocshmem_host ALIAS rocshmem_host)
  set_target_properties(rocshmem_host PROPERTIES
    OUTPUT_NAME rocshmem_host
    VERSION ${VERSION_STRING}
    SOVERSION ${PROJECT_VERSION_MAJOR}
  )

  # Device-capable static library: librocshmem_device.a — compiled with -fgpu-rdc.
  # Contains all sources that have __device__ / __global__ / __host__ __device__
  # definitions that device kernels reference via RDC linking.
  add_library(rocshmem_device STATIC)
  add_library(roc::rocshmem_device ALIAS rocshmem_device)

  # Convenience INTERFACE target: linking roc::rocshmem pulls in both libraries,
  # keeping all existing consumers (PyTorch, rocshmem4py, RCCL, examples) unchanged.
  add_library(rocshmem INTERFACE)
  add_library(roc::${PROJECT_NAME} ALIAS rocshmem)
  # rocshmem_device.a must be linked with --whole-archive so that object files
  # with no externally-referenced host symbols (e.g. rocshmem_gpu.cpp.o, which
  # contains rocshmem_device_sym_ptrs_init / rocshmem_kernel_ptrs_init) are still
  # pulled into the final binary.  Without this, dlsym() cannot find those
  # init functions at runtime and device symbols are never populated.
  target_link_libraries(rocshmem INTERFACE
    rocshmem_host
    $<BUILD_INTERFACE:$<LINK_LIBRARY:WHOLE_ARCHIVE,rocshmem_device>>
    $<INSTALL_INTERFACE:$<LINK_LIBRARY:WHOLE_ARCHIVE,roc::rocshmem_device>>
  )

  #############################################################################
  # PACKAGE DEPENDENCIES
  #############################################################################
  # GDA links libnuma directly; hsakmt (USE_SDMA) also depends on numa::numa
  if(USE_GDA OR USE_SDMA)
    find_package(NUMA QUIET HINTS "${ROCM_PATH}/lib/rocm_sysdeps")
    if(NOT TARGET numa::numa)
      find_package(PkgConfig QUIET)
      if(PKG_CONFIG_FOUND)
        pkg_check_modules(_NUMA_PC QUIET numa)
      endif()
      find_library(_NUMA_LIB NAMES numa HINTS ${_NUMA_PC_LIBDIR})
      find_path(_NUMA_INC NAMES numa.h HINTS ${_NUMA_PC_INCLUDEDIR})
      include(FindPackageHandleStandardArgs)
      find_package_handle_standard_args(NUMA DEFAULT_MSG _NUMA_LIB _NUMA_INC)
      if(NUMA_FOUND AND NOT TARGET numa::numa)
        add_library(numa::numa SHARED IMPORTED)
        set_target_properties(numa::numa PROPERTIES
          IMPORTED_LOCATION "${_NUMA_LIB}"
          INTERFACE_INCLUDE_DIRECTORIES "${_NUMA_INC}")
      endif()
    endif()

    if(NOT TARGET numa::numa AND (USE_GDA OR USE_SDMA))
      message(WARNING "libnuma not found. Unable to build GDA or SDMA")
      set(USE_SDMA OFF)
      set(USE_GDA OFF)
      set(GDA_IONIC OFF)
      set(GDA_BNXT OFF)
      set(GDA_MLX5 OFF)
      set(GDA_MUX OFF)
      set(GDA_PROVIDERS "")
      set(GDA_PROVIDER_COUNT 0)
    endif()
  endif()

  if (NOT USE_EXTERNAL_MPI STREQUAL "OFF")
    find_package(MPI)
  else()
    message ("-- External MPI detection disabled by user")
  endif()

  if (MPI_FOUND)
    set(HAVE_EXTERNAL_MPI ON)
  else()
    set(HAVE_EXTERNAL_MPI OFF)
    set(BUILD_UNIT_TESTS OFF)
    set(BUILD_EXAMPLES OFF)
  endif()

  if (USE_EXTERNAL_MPI STREQUAL "ON")
    if(NOT HAVE_EXTERNAL_MPI)
      message(FATAL_ERROR "External MPI support requested but MPI support not found. Build Aborted")
    endif()
  endif()

  # hip-config-amd.cmake caches GPU_BUILD_TARGETS without FORCE, so on a
  # reconfigure of an existing build directory it can retain a stale value
  # (e.g. from before ASAN was enabled, or from a previous GPU_TARGETS) even
  # though GPU_TARGETS itself was correctly refreshed above. Force it to match
  # on every configure so hip::device's --offload-arch flags stay in sync.
  set(GPU_BUILD_TARGETS "${GPU_TARGETS}" CACHE STRING "GPU targets to compile for" FORCE)

  # DeviceBitcode.cmake caches this without FORCE too, so it goes stale the
  # same way in both directions: a pre-ASAN directory loses the :xnack+, and
  # without the else arm a suffixed value outlives a bare-arch configure.
  if(GPU_TARGETS_FULL)
    set(BITCODE_GPU_ARCHS_FULL "${GPU_TARGETS_FULL}" CACHE STRING
      "Full GPU arch strings with feature suffixes for device bitcode" FORCE)
  else()
    unset(BITCODE_GPU_ARCHS_FULL CACHE)
  endif()

  # Same staleness, and this is the list DeviceBitcode.cmake iterates: a
  # pre-ASAN directory keeps the dropped families and builds them instrumented.
  set(_bitcode_archs "")
  foreach(_target ${GPU_TARGETS})
    string(REGEX REPLACE ":.*" "" _bare "${_target}")
    list(APPEND _bitcode_archs "${_bare}")
  endforeach()
  if(_bitcode_archs)
    list(REMOVE_DUPLICATES _bitcode_archs)
    set(BITCODE_GPU_ARCHS "${_bitcode_archs}" CACHE STRING
      "GPU architectures for device bitcode (semicolon-separated)" FORCE)
  endif()

  find_package(hip REQUIRED)
  find_package(hsa-runtime64 REQUIRED)

  if (USE_SDMA)
    find_package(hsakmt REQUIRED)
    # Workaround for RoCM 7.13/14
    # hsakmtTargets.cmake contains paths baked in from the ROCm RHEL CI build:
    #   /usr/lib64/libc.so      — bare libc path instead of -lc (always implicit)
    #   -L/__w/rockrel/...      — hardcoded CI search path for libdrm/libdrm_amdgpu
    # Strip both and inject the correct search path for libdrm.
    get_target_property(_hsakmt_iface_libs hsakmt::hsakmt INTERFACE_LINK_LIBRARIES)
    list(FILTER _hsakmt_iface_libs EXCLUDE REGEX "(/libc\\.so|/__w/)")
    find_library(_DRM_LIB drm HINTS "${ROCM_PATH}/lib/rocm_sysdeps/lib")
    if(_DRM_LIB)
      get_filename_component(_drm_dir "${_DRM_LIB}" DIRECTORY)
      list(PREPEND _hsakmt_iface_libs "-L${_drm_dir}")
      unset(_drm_dir)
    endif()
    set_target_properties(hsakmt::hsakmt PROPERTIES INTERFACE_LINK_LIBRARIES "${_hsakmt_iface_libs}")
    unset(_hsakmt_iface_libs)
  endif()

  if(USE_ROCPROFILER_REGISTER)
    find_package(rocprofiler-register QUIET)
    if(NOT rocprofiler-register_FOUND)
      message(STATUS "rocprofiler-register not found - rocSHMEM tracing disabled.")
    endif()
    # Set before configure_file so #cmakedefine picks it up in rocshmem_config.h
    if(TARGET rocprofiler-register::rocprofiler-register)
      set(ROCSHMEM_ROCPROFILER_REGISTER 1)
    endif()
  endif()

  set(CMAKE_THREAD_PREFER_PTHREAD TRUE)
  set(THREADS_PREFER_PTHREAD_FLAG TRUE)
  find_package(Threads REQUIRED)

  # Check if std::filesystem requires linking stdc++fs
  include(CheckCXXSourceCompiles)
  set(CMAKE_REQUIRED_QUIET TRUE)
  check_cxx_source_compiles("
    #include <filesystem>
    int main() {
      auto p = std::filesystem::current_path();
      return 0;
    }
  " FILESYSTEM_NO_LINK_NEEDED)
  set(CMAKE_REQUIRED_QUIET FALSE)

  if(${ROCM_MAJOR_VERSION} GREATER_EQUAL 6 )
    set(HAVE_DEVICE_MALLOC_UNCACHED ON)
  elseif (${ROCM_MAJOR_VERSION} EQUAL 5 AND ${ROCM_MINOR_VERSION} GREATER_EQUAL 5)
    set(HAVE_DEVICE_MALLOC_UNCACHED ON)
  else()
    set(HAVE_DEVICE_MALLOC_UNCACHED OFF)
  endif()

  execute_process(
    COMMAND git -C "${PROJECT_SOURCE_DIR}" rev-parse HEAD
    OUTPUT_VARIABLE ROCSHMEM_GIT_HASH
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_QUIET
  )
  if(NOT ROCSHMEM_GIT_HASH)
    set(ROCSHMEM_GIT_HASH "unknown")
  endif()

  string(REPLACE ";" " " ROCSHMEM_OFFLOAD_TARGETS "${GPU_TARGETS}")

  set(backends "")
  if(USE_GDA)
    list(JOIN GDA_PROVIDERS "/" gda_provider_string)
    if(GDA_MUX)
      string(PREPEND gda_provider_string "MUX:")
    endif()
    list(APPEND backends "GDA(${gda_provider_string})")
  endif()
  if(USE_RO)
    list(APPEND backends "RO")
  endif()
  if(USE_IPC)
    list(APPEND backends "IPC")
  endif()

  if(backends)
    list(JOIN backends "+" ROCSHMEM_BACKEND)
  else()
    set(ROCSHMEM_BACKEND "NONE")
  endif()
  set(ROCSHMEM_VENDOR_STRING "rocSHMEM_v${VERSION_STRING}_${ROCSHMEM_BACKEND}")

  # A TheRock build is relocated after install, so the configure-time prefix
  # (a CI staging directory) would be misleading.
  if(DEFINED THEROCK_SUBPROJECT_TARGET)
    set(ROCSHMEM_INSTALL_PREFIX_STR "relocatable")
  else()
    set(ROCSHMEM_INSTALL_PREFIX_STR "${CMAKE_INSTALL_PREFIX}")
  endif()

  configure_file(cmake/rocshmem_config.h.in include/rocshmem/rocshmem_config.h)

  # Embed rocshmem_config.h as a C++17 raw string literal so build_info.cpp
  # (and the rocshmem_info tool) can display it without reading the file at runtime.
  file(READ "${CMAKE_BINARY_DIR}/include/rocshmem/rocshmem_config.h" _config_content)
  file(WRITE "${CMAKE_BINARY_DIR}/include/rocshmem/rocshmem_config_embedded.hpp"
    "// Auto-generated from rocshmem_config.h — do not edit.\n"
    "#pragma once\n"
    "static const char rocshmem_config_h_content[] = R\"ROCSHMEM_CFG_END(\n"
    "${_config_content}"
    ")ROCSHMEM_CFG_END\";\n"
  )

  #############################################################################
  # LINKING AND INCLUDE DIRECTORIES
  #############################################################################
  target_compile_options(
    rocshmem_device
    PUBLIC
      -fgpu-rdc
      $<$<BOOL:${ASAN}>:-fsanitize=address -g>
    PRIVATE
      -Wall
      -Wextra
      -fmacro-prefix-map=${CMAKE_CURRENT_SOURCE_DIR}/=
  )

  # rocshmem_host: same warning/ASAN flags, but deliberately NO -fgpu-rdc so
  # the shared library does not impose device-link requirements on consumers.
  target_compile_options(
    rocshmem_host
    PUBLIC
      $<$<BOOL:${ASAN}>:-fsanitize=address -g>
    PRIVATE
      -Wall
      -Wextra
      -fmacro-prefix-map=${CMAKE_CURRENT_SOURCE_DIR}/=
  )

  target_include_directories(
    rocshmem_device
    PUBLIC
      $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
      $<BUILD_INTERFACE:${CMAKE_BINARY_DIR}/include>            # rocshmem_config.h
      $<BUILD_INTERFACE:${CMAKE_BINARY_DIR}/include/rocshmem>   # rocshmem_config.h from rocshmem.hpp
      $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src>
      $<INSTALL_INTERFACE:include>
  )

  target_include_directories(
    rocshmem_host
    PUBLIC
      $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
      $<BUILD_INTERFACE:${CMAKE_BINARY_DIR}/include>
      $<BUILD_INTERFACE:${CMAKE_BINARY_DIR}/include/rocshmem>
      $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src>
      $<INSTALL_INTERFACE:include>
  )

  target_link_libraries(
    rocshmem_device
    PUBLIC
      rocshmem_host
      hip::device
      -fgpu-rdc
  )

  # rocshmem_host (the .so) carries all host-runtime deps; rocshmem_device (the .a) inherits
  # them transitively via the PUBLIC link above, so they are not duplicated here.
  target_link_libraries(
    rocshmem_host
    PUBLIC
      $<$<BOOL:${HAVE_EXTERNAL_MPI}>:MPI::MPI_CXX>
      Threads::Threads
      hip::host
      dl
      hsa-runtime64::hsa-runtime64
      $<$<NOT:$<BOOL:${FILESYSTEM_NO_LINK_NEEDED}>>:stdc++fs>
      $<$<BOOL:${USE_SDMA}>:hsakmt::hsakmt>
    PRIVATE
      $<$<OR:$<BOOL:${USE_GDA}>,$<BOOL:${USE_SDMA}>>:numa::numa>
  )

  target_link_options(
    rocshmem_device
    PUBLIC
      $<$<BOOL:${ASAN}>:-fsanitize=address -g -shared-libsan>
  )

  target_link_options(
    rocshmem_host
    PUBLIC
      $<$<BOOL:${ASAN}>:-fsanitize=address -g -shared-libsan>
  )

  if (ASAN)
    # Add ASAN runtime directory to RPATH so executables can find libclang_rt.asan at runtime
    target_link_options(
      rocshmem_device
      PUBLIC
        -Wl,-rpath,${ASAN_RUNTIME_DIR}
    )
    target_link_options(
      rocshmem_host
      PUBLIC
        -Wl,-rpath,${ASAN_RUNTIME_DIR}
    )
  endif()

  # ROCSHMEM_ROCPROFILER_REGISTER comes from rocshmem_config.h (#cmakedefine, set above). Defining
  # it here as well redefines it in every source that includes that header (-Wmacro-redefined).
  if(USE_ROCPROFILER_REGISTER AND TARGET rocprofiler-register::rocprofiler-register)
    target_link_libraries(rocshmem_device
                          PRIVATE rocprofiler-register::rocprofiler-register)
    target_link_libraries(rocshmem_host
                          PRIVATE rocprofiler-register::rocprofiler-register)
  endif()

  if(${ROCM_MAJOR_VERSION} LESS 7)
    # ROCm 6.x requires us to explicitly enable warp sync builtins
    target_compile_definitions(rocshmem_device PUBLIC $<BUILD_INTERFACE:HIP_ENABLE_WARP_SYNC_BUILTINS=1>)
    target_compile_definitions(rocshmem_host PUBLIC $<BUILD_INTERFACE:HIP_ENABLE_WARP_SYNC_BUILTINS=1>)
  endif()

  #############################################################################
  # DEVICE BITCODE COMPILATION
  #############################################################################
  include(${CMAKE_SOURCE_DIR}/cmake/DeviceBitcode.cmake)

  #############################################################################
  # INSTALL
  #############################################################################
  include(ROCMInstallTargets)
  include(ROCMCreatePackage)

  rocm_install(TARGETS rocshmem_host rocshmem_device rocshmem)

  rocm_install(
    DIRECTORY ${CMAKE_SOURCE_DIR}/include/
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
  )

  rocm_install(
    FILES "${CMAKE_BINARY_DIR}/include/rocshmem/rocshmem_config.h"
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/rocshmem
  )

  if (BUILD_TOOLS)
    add_subdirectory(tools)
    # Install the target (not the built file) so the build RUNPATH is rewritten.
    rocm_install(TARGETS rocshmem_info)
  endif()

  rocm_package_add_dependencies(
    DEPENDS
      hsa-rocr
      hip-runtime-amd
      rocm-dev
  )

  set(_rocshmem_export_deps)
  if(USE_ROCPROFILER_REGISTER AND TARGET rocprofiler-register::rocprofiler-register)
    list(APPEND _rocshmem_export_deps PACKAGE rocprofiler-register)
  endif()

  # ROCm 7.13+ ships NUMAConfig.cmake in rocm_sysdeps so find_dependency(NUMA)
  # works cleanly for consumers. On older ROCm, bake the resolved paths into an
  # included file since no config-mode NUMA package exists.
  # For ROCm >= 7.13 NUMAConfig.cmake ships in rocm_sysdeps alongside the ROCm
  # install. Inject a CMAKE_PREFIX_PATH prepend into the generated config using
  # the hip package location (stable relative to rocm_sysdeps) so internal
  # find_dependency(NUMA) resolves without requiring downstream project awareness.
  # For older ROCm, bake the resolved numa::numa target directly.
  set(_rocshmem_numa_include)
  if(${ROCM_MAJOR_VERSION} GREATER 7 OR
     (${ROCM_MAJOR_VERSION} EQUAL 7 AND ${ROCM_MINOR_VERSION} GREATER_EQUAL 13))
    if(USE_GDA OR USE_SDMA)
      list(APPEND _rocshmem_export_deps PACKAGE NUMA)
    endif()
  elseif(TARGET numa::numa)
    # Older ROCm: bake resolved paths so consumers need no FindNUMA.cmake.
    get_target_property(_numa_lib numa::numa IMPORTED_LOCATION)
    get_target_property(_numa_inc numa::numa INTERFACE_INCLUDE_DIRECTORIES)
    file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/rocshmem-numa-targets.cmake"
      "if(NOT TARGET numa::numa)\n"
      "  add_library(numa::numa SHARED IMPORTED)\n"
      "  set_target_properties(numa::numa PROPERTIES\n"
      "    IMPORTED_LOCATION \"${_numa_lib}\"\n"
      "    INTERFACE_INCLUDE_DIRECTORIES \"${_numa_inc}\")\n"
      "endif()\n"
      "set(NUMA_FOUND TRUE)\n")
    unset(_numa_lib)
    unset(_numa_inc)
    set(_rocshmem_numa_include "${CMAKE_CURRENT_BINARY_DIR}/rocshmem-numa-targets.cmake")
  endif()

  if(USE_SDMA AND TARGET hsakmt::hsakmt)
    list(APPEND _rocshmem_export_deps PACKAGE hsakmt)
  endif()

  set(_rocshmem_include_arg)
  if(_rocshmem_numa_include)
    set(_rocshmem_include_arg INCLUDE "${_rocshmem_numa_include}")
  endif()
  rocm_export_targets(
    TARGETS roc::rocshmem_host roc::rocshmem_device roc::rocshmem
    NAMESPACE roc::
    DEPENDS ${_rocshmem_export_deps}
    ${_rocshmem_include_arg}
  )
  unset(_rocshmem_include_arg)
  unset(_rocshmem_export_deps)
  # Patch the generated config to expand CMAKE_PREFIX_PATH with rocm_sysdeps
  # before find_dependency(NUMA) so NUMAConfig.cmake is found on ROCm >= 7.13
  # without consumers needing to add rocm_sysdeps to their CMAKE_PREFIX_PATH.
  if(${ROCM_MAJOR_VERSION} GREATER 7 OR
     (${ROCM_MAJOR_VERSION} EQUAL 7 AND ${ROCM_MINOR_VERSION} GREATER_EQUAL 13))
    set(_config_out "${CMAKE_CURRENT_BINARY_DIR}/rocshmem-config.cmake")
    file(READ "${_config_out}" _config_content)
    string(REPLACE
      "find_dependency(NUMA)"
      "string(REGEX REPLACE \"/lib/cmake/hip$\" \"\" _rocshmem_rocm_root \"\${hip_DIR}\")\nlist(APPEND CMAKE_PREFIX_PATH \"\${_rocshmem_rocm_root}/lib/rocm_sysdeps\")\nunset(_rocshmem_rocm_root)\nfind_dependency(NUMA)\nlist(REMOVE_AT CMAKE_PREFIX_PATH -1)"
      _config_content "${_config_content}")
    file(WRITE "${_config_out}" "${_config_content}")
    unset(_config_out)
    unset(_config_content)
  endif()
  # The in-build fixup above (strip /libc.so and the frozen CI -L/__w/ path,
  # prepend the real libdrm search dir) only mutates hsakmt::hsakmt in our build
  # tree.  Consumers re-run find_dependency(hsakmt) and reload the pristine,
  # still-broken hsakmtTargets.cmake, so re-apply the same fixup in the generated
  # config.  rocm_sysdeps is located relative to the consumer's hip_DIR so the
  # path stays correct after relocation.
  if(USE_SDMA AND TARGET hsakmt::hsakmt)
    set(_config_out "${CMAKE_CURRENT_BINARY_DIR}/rocshmem-config.cmake")
    file(READ "${_config_out}" _config_content)
    string(REPLACE
      "find_dependency(hsakmt)"
      "find_dependency(hsakmt)\nif(TARGET hsakmt::hsakmt)\n  get_target_property(_rocshmem_hsakmt_libs hsakmt::hsakmt INTERFACE_LINK_LIBRARIES)\n  if(_rocshmem_hsakmt_libs)\n    list(FILTER _rocshmem_hsakmt_libs EXCLUDE REGEX \"(/libc\\\\.so|/__w/)\")\n    string(REGEX REPLACE \"/lib/cmake/hip$\" \"\" _rocshmem_rocm_root \"\${hip_DIR}\")\n    if(EXISTS \"\${_rocshmem_rocm_root}/lib/rocm_sysdeps/lib\")\n      list(PREPEND _rocshmem_hsakmt_libs \"-L\${_rocshmem_rocm_root}/lib/rocm_sysdeps/lib\")\n    endif()\n    unset(_rocshmem_rocm_root)\n    set_target_properties(hsakmt::hsakmt PROPERTIES INTERFACE_LINK_LIBRARIES \"\${_rocshmem_hsakmt_libs}\")\n  endif()\n  unset(_rocshmem_hsakmt_libs)\nendif()"
      _config_content "${_config_content}")
    file(WRITE "${_config_out}" "${_config_content}")
    unset(_config_out)
    unset(_config_content)
  endif()
  include(ROCMPackageConfigHelpers)
  include(ROCMClients)
  rocm_package_setup_component(clients)
  rocm_package_setup_client_component(tests PACKAGE_NAME tests)

  rocm_create_package(
    NAME "rocSHMEM"
    DESCRIPTION "ROCm OpenSHMEM (rocSHMEM)"
    MAINTAINER "rocSHMEM Maintainer <rocshmem-maintainer@amd.com>"
  )
endif (NOT BUILD_TESTS_ONLY)

###############################################################################
# TEST SUBDIRECTORIES
###############################################################################
if (NOT BUILD_TESTS_ONLY)
  add_subdirectory(src)
endif (NOT BUILD_TESTS_ONLY)

###############################################################################
# TEST SUBDIRECTORIES
###############################################################################
if(BUILD_CTESTS)
    enable_testing()
endif()
add_subdirectory(tests)

if (BUILD_EXAMPLES)
  add_subdirectory(examples)
endif()

# NOTE: The rocshmem4py Python binding is no longer built from this project.
# It now lives as a standalone Python project at rocm-systems/python/rocshmem
# and builds independently against an installed rocSHMEM via
# `find_package(rocshmem CONFIG)` (CMAKE_PREFIX_PATH). See that project's
# README for build/packaging.

