/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#include <hip_test_common.hh>
#include <hip_test_process.hh>
#include <resource_guards.hh>

#include "hipIpcHandleHex.hh"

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
  const int status = child.run(std::to_string(device));
  INFO(child.getOutput());
  REQUIRE(status == 0);

  hipPointerAttribute_t attributes{};
  HIP_CHECK(hipPointerGetAttributes(&attributes, allocation.ptr()));
  REQUIRE(attributes.type == hipMemoryTypeDevice);
}

/**
 * Test Description
 * ------------------------
 *  - Closes the memory handle with pointers inside of the mapping that were not returned by
 *    hipIpcOpenMemHandle.
 *  - Checks that the calls are rejected and that the reference count is not changed.
 * Test source
 * ------------------------
 *  - unit/device/hipIpcCloseMemHandle.cc
 * Test requirements
 * ------------------------
 *  - Host specific (LINUX)
 *  - HIP_VERSION >= 5.2
 */
HIP_TEST_CASE(Unit_hipIpcCloseMemHandle_Negative_Interior_Pointer) {
  constexpr size_t size = 1024;
  int fd[2];
  REQUIRE(pipe(fd) == 0);

  // The fork must be performed before the runtime is initialized(so before any API that implicitly
  // initializes it).
  auto pid = fork();
  REQUIRE(pid >= 0);
  if (pid == 0) {  // child
    REQUIRE(close(fd[1]) == 0);

    hipIpcMemHandle_t handle;
    REQUIRE(read(fd[0], &handle, sizeof(handle)) >= 0);
    REQUIRE(close(fd[0]) == 0);

    void *child_ptr1, *child_ptr2;
    HIP_CHECK(hipIpcOpenMemHandle(&child_ptr1, handle, hipIpcMemLazyEnablePeerAccess));
    HIP_CHECK(hipIpcOpenMemHandle(&child_ptr2, handle, hipIpcMemLazyEnablePeerAccess));

    char* base = reinterpret_cast<char*>(child_ptr1);
    HIP_CHECK_ERROR(hipIpcCloseMemHandle(base + 1), hipErrorInvalidValue);
    HIP_CHECK_ERROR(hipIpcCloseMemHandle(base + size / 2), hipErrorInvalidValue);
    HIP_CHECK_ERROR(hipIpcCloseMemHandle(base + size - 1), hipErrorInvalidValue);

    // Both references must still be valid
    HIP_CHECK(hipIpcCloseMemHandle(child_ptr1));
    char value;
    HIP_CHECK(hipMemcpy(&value, child_ptr2, sizeof(value), hipMemcpyDeviceToHost));
    HIP_CHECK(hipIpcCloseMemHandle(child_ptr2));

    exit(0);
  } else {  // parent
    REQUIRE(close(fd[0]) == 0);

    void* ptr;
    hipIpcMemHandle_t handle;
    HIP_CHECK(hipMalloc(&ptr, size));
    HIP_CHECK(hipIpcGetMemHandle(&handle, ptr));

    REQUIRE(write(fd[1], &handle, sizeof(handle)) >= 0);
    REQUIRE(close(fd[1]) == 0);

    // A failed assertion in the child is only visible through its exit status
    int status = 0;
    REQUIRE(wait(&status) >= 0);
    REQUIRE(WIFEXITED(status));
    REQUIRE(WEXITSTATUS(status) == 0);

    HIP_CHECK(hipFree(ptr));
  }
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
