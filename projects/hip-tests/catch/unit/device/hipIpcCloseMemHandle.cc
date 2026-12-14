/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#include <hip_test_common.hh>
#include <hip_test_process.hh>
#include <resource_guards.hh>

#include "hipIpcHandleHex.hh"
#include "hipIpcMemHandleTest.hh"

/**
 * @addtogroup hipIpcCloseMemHandle hipIpcCloseMemHandle
 * @{
 * @ingroup DeviceTest
 * `hipIpcCloseMemHandle(void* devPtr)` -
 * Close memory mapped with hipIpcOpenMemHandle.
 * Unmaps memory returned by hipIpcOpenMemHandle.
 * ________________________
 * Test cases from other modules:
 *  - @ref Unit_hipIpcMemAccess_Semaphores
 *  - @ref Unit_hipIpcMemAccess_ParameterValidation
 */

#if HT_LINUX
/**
 * Test Description
 * ------------------------
 *  - The imported pointer stays device memory until the final close, then becomes unregistered.
 *  - The exporter's allocation stays mapped after the importer closes the handle.
 * Test source
 * ------------------------
 *  - unit/device/hipIpcCloseMemHandle.cc
 * Test requirements
 * ------------------------
 *  - Host specific (LINUX)
 *  - HIP_VERSION >= 5.2
 */
HIP_TEST_CASE(Unit_hipIpcCloseMemHandle_Positive_Reference_Counting) {
  constexpr size_t kAllocationSize = 1024;
  const LinearAllocGuard<unsigned char> allocation(LinearAllocs::hipMalloc, kAllocationSize);
  hipIpcMemHandle_t handle{};
  HIP_CHECK(hipIpcGetMemHandle(&handle, allocation.ptr()));
  int device{};
  HIP_CHECK(hipGetDevice(&device));

  hip::SpawnProc child("hipIpcMemHandle_Exe", true, true);
  child.setEnv("HIP_IPC_HANDLE", ipcHandleToHex(handle));
  const auto* scenario =
      HipTest::ipcMemHandleScenarioArg(HipTest::IpcMemHandleScenario::closeReferenceCounting);
  const int status = child.run(std::string(scenario) + " " + std::to_string(device));
  INFO(child.getOutput());
  REQUIRE(status == 0);

  hipPointerAttribute_t attributes{};
  HIP_CHECK(hipPointerGetAttributes(&attributes, allocation.ptr()));
  REQUIRE(attributes.type == hipMemoryTypeDevice);
}
#endif

/**
 * Test Description
 * ------------------------
 *  - Closes the memory handle from the process that has created it.
 * Test source
 * ------------------------
 *  - unit/device/hipIpcCloseMemHandle.cc
 * Test requirements
 * ------------------------
 *  - Host specific
 *  - HIP_VERSION >= 5.2
 */
HIP_TEST_CASE(Unit_hipIpcCloseMemHandle_Negative_Close_In_Originating_Process) {
  void* ptr;
  hipIpcMemHandle_t handle;
  HIP_CHECK(hipMalloc(&ptr, 1024));
  HIP_CHECK(hipIpcGetMemHandle(&handle, ptr));

  HIP_CHECK_ERROR(hipIpcCloseMemHandle(ptr), hipErrorInvalidValue);
  HIP_CHECK(hipFree(ptr));
}

/**
 * End doxygen group DeviceTest.
 * @}
 */
