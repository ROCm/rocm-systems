###############################################################################
# Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT
###############################################################################
# Builds the constmem mock HSACOs (one per arch in BITCODE_GPU_ARCHS) used by
# constmem_init_gtest.cpp. Included from tests/unit_tests/CMakeLists.txt.

if(NOT LLVM_CLANG OR NOT BITCODE_GPU_ARCHS)
  message(STATUS "constmem mock: LLVM_CLANG/BITCODE_GPU_ARCHS unset; module test will skip")
  return()
endif()

set(ALL_MOCK_HSACOS "")
foreach(GPU_ARCH ${BITCODE_GPU_ARCHS})
  rocshmem_bitcode_full_arch(${GPU_ARCH} _FULL_ARCH)
  set(HSACO_FILE ${CMAKE_CURRENT_BINARY_DIR}/constmem_mock_kernel_${GPU_ARCH}.hsaco)
  rocshmem_bitcode_depscan_command(_depscan ${GPU_ARCH}
    ${CMAKE_CURRENT_SOURCE_DIR}/constmem_mock_kernel.hip ${HSACO_FILE} ${HSACO_FILE}.d)
  add_custom_command(
    OUTPUT ${HSACO_FILE}
    COMMAND ${_depscan}
    COMMAND ${LLVM_CLANG} -x hip --cuda-device-only --no-gpu-bundle-output
            -std=c++17 -O1 -fvisibility=default --offload-arch=${_FULL_ARCH}
            ${BITCODE_INCLUDE_FLAGS}
            ${CMAKE_CURRENT_SOURCE_DIR}/constmem_mock_kernel.hip
            -o ${HSACO_FILE}
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/constmem_mock_kernel.hip
    DEPFILE ${HSACO_FILE}.d
    COMMENT "constmem mock: building HSACO for ${GPU_ARCH}"
    VERBATIM
  )
  list(APPEND ALL_MOCK_HSACOS ${HSACO_FILE})
  rocm_install(FILES ${HSACO_FILE} COMPONENT tests
    DESTINATION ${CMAKE_INSTALL_DATADIR}/rocshmem)
endforeach()

add_custom_target(constmem_mock_hsacos ALL DEPENDS ${ALL_MOCK_HSACOS})
add_dependencies(${PROJECT_NAME} constmem_mock_hsacos)
