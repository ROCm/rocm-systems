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
 * @addtogroup hipIpcOpenMemHandle hipIpcOpenMemHandle
 * @{
 * @ingroup DeviceTest
 * `hipIpcOpenMemHandle(void** devPtr, hipIpcMemHandle_t handle, unsigned int flags)` -
 * Opens an interprocess memory handle exported from another process
 * and returns a device pointer usable in the local process.
 */

/**
 * Test Description
 * ------------------------
 *  - Checks that `hipIpcOpenMemHandle` returns `hipErrorInvalidContext`
 *    when the exporting process tries to open its own IPC memory handle.
 * Test source
 * ------------------------
 *  - unit/device/hipIpcOpenMemHandle.cc
 * Test requirements
 * ------------------------
 *  - Host specific (LINUX)
 *  - HIP_VERSION >= 5.2
 */
HIP_TEST_CASE(Unit_hipIpcOpenMemHandle_Negative_Open_In_Creating_Process) {
  hipDeviceptr_t ptr1, ptr2;
  hipIpcMemHandle_t handle;
  HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&ptr1), 1024));
  HIP_CHECK(hipIpcGetMemHandle(&handle, reinterpret_cast<void*>(ptr1)));
  HIP_CHECK_ERROR(
      hipIpcOpenMemHandle(reinterpret_cast<void**>(&ptr2), handle, hipIpcMemLazyEnablePeerAccess),
      hipErrorInvalidContext);
  HIP_CHECK(hipFree(reinterpret_cast<void*>(ptr1)));
}


#if HT_LINUX
/**
 * Test Description
 * ------------------------
 *  - Checks that reopening the same IPC memory handle in a distinct context
 *    on the same GPU returns `hipErrorInvalidResourceHandle`.
 *  - On AMD, reopening in the retained primary context must return
 *    `hipSuccess` and the same pointer, adding a reference to the mapping.
 *    `hipPointerGetAttributes` must report `hipMemoryTypeDevice` after the
 *    first close and `hipMemoryTypeUnregistered` after the final close.
 *
 * BACKEND-DIFF: The importer calls `hipCtxCreate` on the same GPU between the
 * two opens. On NVIDIA, that call makes a new CUDA context current. On AMD,
 * it returns the same primary context that was current for the first open.
 *
 * Test source
 * ------------------------
 *  - unit/device/hipIpcOpenMemHandle.cc
 * Test requirements
 * ------------------------
 *  - Host specific (LINUX)
 *  - HIP_VERSION >= 5.2
 */
HIP_TEST_CASE(Unit_hipIpcOpenMemHandle_Negative_Open_In_Two_Contexts_Same_Device) {
  constexpr size_t kAllocationSize = 1024;
  const LinearAllocGuard<unsigned char> allocation(LinearAllocs::hipMalloc, kAllocationSize);
  hipIpcMemHandle_t handle{};
  HIP_CHECK(hipIpcGetMemHandle(&handle, allocation.ptr()));
  int device{};
  HIP_CHECK(hipGetDevice(&device));

  hip::SpawnProc child("hipIpcMemHandle_Exe", true, true);
  child.setEnv("HIP_IPC_HANDLE", ipcHandleToHex(handle));
  const auto* scenario =
      HipTest::ipcMemHandleScenarioArg(HipTest::IpcMemHandleScenario::openInTwoContexts);
  const int status = child.run(std::string(scenario) + " " + std::to_string(device));
  INFO(child.getOutput());
  REQUIRE(status == 0);
}
#endif

constexpr int DATA_SIZE = 1024 * 1024;
constexpr size_t BYTE_SIZE = DATA_SIZE * sizeof(int);
constexpr int THREADS_PER_BLOCK = 512;

static __global__ void square_kernel(int* buf) {
  int i = threadIdx.x + blockDim.x * blockIdx.x;
  buf[i] = buf[i] * buf[i];
}

/**
 * Test Description
 * ------------------------
 *  - Parent process: allocates device memory, fills with i%1024,
 *    exports the IPC handle via environment variable, spawns a child
 *    process that squares the data through the shared handle, then
 *    validates the result.
 * Test source
 * ------------------------
 *  - unit/device/hipIpcOpenMemHandle.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 5.2
 */
HIP_TEST_CASE(Unit_hipIpcOpenMemHandle_Multiproc) {
  int* d_buf;
  HIP_CHECK(hipMalloc(&d_buf, BYTE_SIZE));

  std::vector<int> h_buf(DATA_SIZE);
  for (int i = 0; i < DATA_SIZE; i++) {
    h_buf[i] = i % 1024;
  }
  HIP_CHECK(hipMemcpy(d_buf, h_buf.data(), BYTE_SIZE, hipMemcpyHostToDevice));

  hipIpcMemHandle_t handle;
  HIP_CHECK(hipIpcGetMemHandle(&handle, d_buf));

  std::string hex = ipcHandleToHex(handle);

  hip::SpawnProc child(getSelfExePath());
  child.setEnv("HIP_IPC_HANDLE", hex);
  REQUIRE(child.spawn("Unit_hipIpcOpenMemHandle_Multiproc_Child") == 0);
  REQUIRE(child.wait() == 0);

  HIP_CHECK(hipMemcpy(h_buf.data(), d_buf, BYTE_SIZE, hipMemcpyDeviceToHost));
  for (int i = 0; i < DATA_SIZE; i++) {
    int expected = (i % 1024) * (i % 1024);
    REQUIRE(h_buf[i] == expected);
  }

  HIP_CHECK(hipFree(d_buf));
}

/**
 * Test Description
 * ------------------------
 *  - Child process: reads the IPC handle from the HIP_IPC_HANDLE
 *    environment variable, opens the shared device memory, squares
 *    each element via a kernel, validates the result, then closes
 *    the handle. Skipped when not launched by the parent test.
 * Test source
 * ------------------------
 *  - unit/device/hipIpcOpenMemHandle.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 5.2
 */
HIP_TEST_CASE(Unit_hipIpcOpenMemHandle_Multiproc_Child) {
  const char* hex = std::getenv("HIP_IPC_HANDLE");
  if (hex == nullptr || hex[0] == '\0') {
    HIP_SKIP_TEST("This test must be launched by parent multiprocess test.");
  }

  hipIpcMemHandle_t handle = hexToIpcHandle<hipIpcMemHandle_t>(hex);

  void* devPtr = nullptr;
  HIP_CHECK(hipIpcOpenMemHandle(&devPtr, handle, hipIpcMemLazyEnablePeerAccess));

  square_kernel<<<dim3(DATA_SIZE / THREADS_PER_BLOCK), dim3(THREADS_PER_BLOCK)>>>(
      reinterpret_cast<int*>(devPtr));
  HIP_CHECK(hipDeviceSynchronize());

  std::vector<int> result(DATA_SIZE);
  HIP_CHECK(hipMemcpy(result.data(), devPtr, BYTE_SIZE, hipMemcpyDeviceToHost));
  for (int i = 0; i < DATA_SIZE; i++) {
    int expected = (i % 1024) * (i % 1024);
    REQUIRE(result[i] == expected);
  }

  HIP_CHECK(hipIpcCloseMemHandle(devPtr));
}

/**
 * End doxygen group DeviceTest.
 * @}
 */
