# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

# Common Tests - Test independent of all platforms
set(TEST_SRC
    hipMalloc.cc
    hipMallocArraySysMem.cc
    hipMemMixedAllocation.cc
    memcpy.cc
    hipMemcpyMThreadMSize.cc
    hipMallocManagedStress.cc
    hipMemPrftchAsyncStressTst.cc
    hipHostMallocStress.cc
    hipHostRegisterStress.cc
    hipMallocConcurrency.cc
)

if(UNIX)
  set(TEST_SRC ${TEST_SRC}
               hipHmmOvrSubscriptionTst.cc)
  add_executable(hold_memory EXCLUDE_FROM_ALL hold_memory.cc)
  target_link_libraries(hold_memory hip::host)
  add_dependencies(stress_test hold_memory)
endif()

hip_add_exe_to_target(NAME memory_stress
                      TEST_SRC ${TEST_SRC}
                      TEST_TARGET_NAME stress_test
                      )

if(HIP_PLATFORM MATCHES "amd")
  # REMOTE_ALLOC places the array in system memory, and is only read before HIP init.
  add_test(NAME Stress_hipMallocArray_SysMemAboveMdlLimit_RemoteAlloc
    COMMAND ${CMAKE_COMMAND} -E env
      "REMOTE_ALLOC=1"
      $<TARGET_FILE:memory_stress>
      "Stress_hipMallocArray_SysMemAboveMdlLimit")
endif()
