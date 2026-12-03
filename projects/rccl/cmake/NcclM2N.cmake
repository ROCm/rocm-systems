# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.

# Build contrib/nccl_m2n (libnccl_m2n.so) as part of the RCCL package
#==================================================================================================
# contrib/nccl_m2n carries two upstream build systems: the NVIDIA CMakeLists.txt, which is
# CUDA-only (find_package(CUDAToolkit REQUIRED), project(... LANGUAGES CXX CUDA)), and the AMD
# Makefile.rocm. Neither can be add_subdirectory()'d here, so this module reproduces the
# Makefile.rocm recipe as a CMake target against the librccl built in this tree: the pristine CUDA
# sources are hipified into the build tree and compiled as HIP, exactly as src/CMakeLists.txt does
# for RCCL itself.
#
# Keep the source lists and compile flags below in sync with Makefile.rocm; it stays the supported
# standalone/manylinux build (contrib/nccl_m2n/scripts/manylinux_lib.sh).

set(NCCL_M2N_SOURCE_DIR "${PROJECT_SOURCE_DIR}/contrib/nccl_m2n")

# The staging kernels partition roles across hardware wavefronts and reject anything but wave64
# (src/staging_kernel.cu: "#error ... require a wave64 (GFX9) target on AMD"), so M2N is built only
# for the GFX9 entries of GPU_TARGETS. Entries may carry target features (gfx950:xnack-), so match
# on the base architecture.
set(NCCL_M2N_GPU_TARGETS "")
foreach(_gpu IN LISTS GPU_TARGETS)
  string(REGEX REPLACE ":.*$" "" _gpu_base "${_gpu}")
  if(_gpu_base MATCHES "^gfx9")
    list(APPEND NCCL_M2N_GPU_TARGETS "${_gpu}")
  endif()
endforeach()

if(NOT EXISTS "${NCCL_M2N_SOURCE_DIR}/src/nccl_m2n.h")
  message(STATUS "BUILD_M2N: contrib/nccl_m2n is not present - skipping libnccl_m2n.so")
  return()
endif()
if(NOT NCCL_M2N_GPU_TARGETS)
  message(STATUS
    "BUILD_M2N: no wave64 (GFX9) architecture in GPU_TARGETS (${GPU_TARGETS}) "
    "- skipping libnccl_m2n.so")
  return()
endif()
message(STATUS "Building libnccl_m2n.so for ${NCCL_M2N_GPU_TARGETS}")

# Build-time hipify
#--------------------------------------------------------------------------------------------------
# The pristine CUDA tree is never hipified in place. .cu translation units become .cu.cpp so CMake
# compiles them as C++ (with -x hip below); .cuh headers keep their name because the hipified
# sources still include them under it.
set(NCCL_M2N_HIPIFY_DIR "${PROJECT_BINARY_DIR}/hipify/contrib/nccl_m2n/src")

file(GLOB _nccl_m2n_inputs CONFIGURE_DEPENDS "${NCCL_M2N_SOURCE_DIR}/src/*")
set(_nccl_m2n_hipify_outputs "")
foreach(_input IN LISTS _nccl_m2n_inputs)
  get_filename_component(_name "${_input}" NAME)
  if(_name MATCHES "\\.cu$")
    set(_output "${NCCL_M2N_HIPIFY_DIR}/${_name}.cpp")
  else()
    set(_output "${NCCL_M2N_HIPIFY_DIR}/${_name}")
  endif()
  add_custom_command(
    OUTPUT "${_output}"
    COMMAND ${CMAKE_COMMAND} -E make_directory "${NCCL_M2N_HIPIFY_DIR}"
    COMMAND ${hipify-perl_executable} -experimental -quiet-warnings "${_input}" -o "${_output}"
    MAIN_DEPENDENCY "${_input}"
    COMMENT "Hipifying contrib/nccl_m2n/src/${_name} -> ${_output}"
    VERBATIM)
  list(APPEND _nccl_m2n_hipify_outputs "${_output}")
endforeach()
## The staged headers have to exist before the first compile; after that the compiler-generated
## depfiles pick up header changes per translation unit.
add_custom_target(nccl_m2n_hipify DEPENDS ${_nccl_m2n_hipify_outputs})
## hipify_all is the contract for "the staged tree is ready to compile against", and consumers that
## stage without building rely on it: maint/run-clang-tidy.sh builds it and then analyses every
## entry of compile_commands.json, M2N's included.
add_dependencies(hipify_all nccl_m2n_hipify)

# Library
#--------------------------------------------------------------------------------------------------
## Same manifest as Makefile.rocm's LIB_CC_NAMES / LIB_CU_NAMES.
set(NCCL_M2N_SOURCES
  m2n_config.cc
  m2n_group.cc
  m2n_init.cc
  pack_staging.cc
  reshard_cache.cc
  reshard_call_setup.cc
  reshard_loadbalance.cc
  reshard_mesh.cc
  reshard_prepare.cc
  reshard_split_prepare.cc
  staging_buffer.cc
  staging_prepare.cc
  staging_profile.cc
  reshard_split_comm.cu.cpp
  reshard_split_user_window.cu.cpp
  reshard_staging.cu.cpp
  reshard_user_window.cu.cpp
  staging_kernel.cu.cpp)
list(TRANSFORM NCCL_M2N_SOURCES PREPEND "${NCCL_M2N_HIPIFY_DIR}/")

add_library(nccl_m2n SHARED ${NCCL_M2N_SOURCES})
add_dependencies(nccl_m2n nccl_m2n_hipify copy_nccl_device_headers)

## Built next to librccl.so, and installed next to it, so $ORIGIN resolves librccl in both trees.
set_target_properties(nccl_m2n PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}"
  INSTALL_RPATH "$ORIGIN")

## Only the NCCL_M2N_API entry points are exported: the library is loaded with RTLD_GLOBAL, so
## internal symbols would otherwise interpose on other libraries.
target_compile_options(nccl_m2n PRIVATE
  -x hip
  -fvisibility=hidden
  -fvisibility-inlines-hidden
  -Wall
  -Wno-unused-function
  -Wno-sign-compare
  -Wno-unused-result
  -Wno-unused-variable
  -Wno-unused-but-set-variable)
foreach(_gpu IN LISTS NCCL_M2N_GPU_TARGETS)
  target_compile_options(nccl_m2n PRIVATE "--offload-arch=${_gpu}")
endforeach()

## The hipified nccl.h / nccl_device headers staged by src/CMakeLists.txt, not the installed ROCm
## ones: M2N must see the API of the librccl it links against.
target_include_directories(nccl_m2n PRIVATE "${NCCL_M2N_HIPIFY_DIR}")
target_include_directories(nccl_m2n SYSTEM PRIVATE
  "${PROJECT_BINARY_DIR}/include"
  "${PROJECT_BINARY_DIR}/include/nccl_device"
  "${PROJECT_SOURCE_DIR}/external/nlohmann_json/include")

## hip::host rather than hip::device: --offload-arch is set above from NCCL_M2N_GPU_TARGETS, and
## hip::device would add every entry of GPU_TARGETS back, including the non-wave64 ones.
target_link_libraries(nccl_m2n PRIVATE rccl hip::host)

# Install
#--------------------------------------------------------------------------------------------------
# Same components as librccl.so, so libnccl_m2n.so lands in the RCCL runtime package and its public
# header in the devel one. No SOVERSION: consumers dlopen the plain "libnccl_m2n.so" name (see
# bindings/nccl_m2n), as they do for the standalone and wheel builds.
install(TARGETS nccl_m2n
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR} COMPONENT runtime)
rocm_install(FILES "${NCCL_M2N_HIPIFY_DIR}/nccl_m2n.h"
             DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
