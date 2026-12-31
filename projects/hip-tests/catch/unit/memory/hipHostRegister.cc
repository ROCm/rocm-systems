/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

/**
 * @addtogroup hipHostRegister hipHostRegister
 * @{
 * @ingroup MemoryTest
 * `hipError_t hipHostRegister (void *hostPtr, size_t sizeBytes, unsigned int flags)` -
 * register host memory so it can be accessed from the current device.
 */

#include "hip/hip_runtime_api.h"
#include <hip_test_common.hh>
#include <hip_test_helper.hh>
#include <hip_test_process.hh>

#include <utils.hh>

#define OFFSET 128
#define INITIAL_VAL 1
#define EXPECTED_VAL 2
#define ITERATION 100

static constexpr auto LEN{1024};
static constexpr auto LARGE_CHUNK_LEN{128 * LEN};
static constexpr auto SMALL_CHUNK_LEN{8 * LEN};

template <typename T> __global__ void SetVal(T* in, T val) {
  int i = threadIdx.x + blockIdx.x * blockDim.x;
  in[i] = val;
}
template <typename T> __global__ void Inc(T* Ad) {
  int i = threadIdx.x + blockIdx.x * blockDim.x;
  Ad[i]++;
}

#if HT_AMD
__global__ void AtomicFAddKernelKernel(float* data, size_t n) {
  size_t i = blockDim.x * blockIdx.x + threadIdx.x;
  if (i < n) {
#if __has_builtin(__builtin_amdgcn_global_atomic_fadd_f32)
    __builtin_amdgcn_global_atomic_fadd_f32(data, 1.0f);
#else
    if (i == 0) {
      *data = -1.0;
    }
#endif
  }
}
#endif

template <typename T>
void doMemCopy(size_t numElements, int offset, T* A, T* Bh, T* Bd, bool internalRegister) {
  constexpr auto memsetval = 13.0f;
  A = A + offset;
  numElements -= offset;

  size_t sizeBytes = numElements * sizeof(T);

  if (internalRegister) {
    HIP_CHECK(hipHostRegister(A, sizeBytes, 0));
  }

  // Reset
  for (size_t i = 0; i < numElements; i++) {
    A[i] = static_cast<T>(i);
    Bh[i] = static_cast<T>(0);
  }

  HIP_CHECK(hipMemset(Bd, memsetval, sizeBytes));

  HIP_CHECK(hipMemcpy(Bd, A, sizeBytes, hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(Bh, Bd, sizeBytes, hipMemcpyDeviceToHost));

  // Make sure the copy worked
  ArrayMismatch(A, Bh, numElements);

  if (internalRegister) {
    HIP_CHECK(hipHostUnregister(A));
  }
}

/**
 * Test Description
 * ------------------------
 *    - This testcase verifies the hipHostRegister API by
 * 1. Allocating the memory using malloc
 * 2. hipHostRegister that variable
 * 3. Getting the corresponding device pointer of the registered variable
 * 4. Launching kernel and access the device pointer variable
 * 5. performing hipMemset on the device pointer variable
 * Test source
 * ------------------------
 *    - catch\unit\memory\hipHostRegister.cc
 * Test requirements
 * ------------------------
 *    - HIP_VERSION >= 5.2
 */
HIP_TEST_CASE(Unit_hipHostRegister_ReferenceFromKernelandhipMemset) {
  size_t sizeBytes{LEN * sizeof(int)};
  int *A, **Ad;
  int num_devices = 0;
  HIP_CHECK(hipGetDeviceCount(&num_devices));
  Ad = new int*[num_devices];
  A = reinterpret_cast<int*>(malloc(sizeBytes));
  SECTION("hipHostRegisterDefault") {
    HIP_CHECK(hipHostRegister(A, sizeBytes, hipHostRegisterDefault));
  }
#if (HT_AMD == 1) && (HT_LINUX == 1)
  if (!IsNavi4X()) {
    SECTION("hipExtHostRegisterUncached") {
      HIP_CHECK(hipHostRegister(A, sizeBytes, hipExtHostRegisterUncached));
    }
    SECTION("hipHostRegisterPortable | hipHostRegisterMapped | "
            "hipExtHostRegisterUncached | hipHostRegisterIoMemory") {
      HIP_CHECK(hipHostRegister(
          A, sizeBytes,
          hipHostRegisterPortable | hipHostRegisterMapped | hipExtHostRegisterUncached |
          hipHostRegisterIoMemory));
    }
  }
#endif
  for (int i = 0; i < LEN; i++) {
    A[i] = static_cast<int>(1);
  }

  for (int i = 0; i < num_devices; i++) {
    HIP_CHECK(hipSetDevice(i));
    HIP_CHECK(hipHostGetDevicePointer(reinterpret_cast<void**>(&Ad[i]), A, 0));
  }

  // Reference the registered device pointer Ad from inside the kernel:
  for (int i = 0; i < num_devices; i++) {
    HIP_CHECK(hipSetDevice(i));
    hipLaunchKernelGGL(Inc, dim3(LEN / 32), dim3(32), 0, 0, Ad[i]);
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipDeviceSynchronize());
  }
  REQUIRE(A[10] == 1 + static_cast<int>(num_devices));
  // Reference the registered device pointer Ad in hipMemset:
  for (int i = 0; i < num_devices; i++) {
    HIP_CHECK(hipSetDevice(i));
    HIP_CHECK(hipMemset(Ad[i], 0, sizeBytes));
  }
  REQUIRE(A[10] == 0);

  HIP_CHECK(hipHostUnregister(A));

  free(A);
  delete[] Ad;
}

/**
 * Test Description
 * ------------------------
 *    - This testcase verifies that the host pointer registered by hipHostRegister API
 * is accessible from current device using hipHostGetDevicePointer.
 * Test source
 * ------------------------
 *    - catch\unit\memory\hipHostRegister.cc
 * Test requirements
 * ------------------------
 *    - HIP_VERSION >= 5.6
 */
HIP_TEST_CASE(Unit_hipHostRegister_DirectReferenceFromKernel) {
  auto flags = GENERATE(hipHostRegisterDefault, hipHostRegisterPortable, hipHostRegisterMapped);
  size_t sizeBytes{LEN * sizeof(int)};
  int* A;
  int* dPtr = nullptr;
  A = reinterpret_cast<int*>(malloc(sizeBytes));
  REQUIRE(A != nullptr);
  // Initialize buffer with data
  int val = static_cast<int>(1);
  for (int i = 0; i < LEN; i++) {
    A[i] = val;
  }
  HIP_CHECK(hipHostRegister(A, sizeBytes, flags));
  HIP_CHECK(hipHostGetDevicePointer(reinterpret_cast<void**>(&dPtr), A, 0));

  // Reference the device pointer from inside the kernel:
  hipLaunchKernelGGL(Inc, dim3(LEN / 32), dim3(32), 0, 0, dPtr);
  HIP_CHECK(hipGetLastError());
  HIP_CHECK(hipDeviceSynchronize());
  for (int i = 0; i < LEN; i++) {
    REQUIRE(A[i] == (val + static_cast<int>(1)));
  }
  HIP_CHECK(hipHostUnregister(A));
  free(A);
}

/**
 * Test Description
 * ------------------------
 *    - This testcase verifies that the host pointer registered by hipHostRegister API
 * is usable from multiple devices using hipHostGetDevicePointer.
 * Test source
 * ------------------------
 *    - catch\unit\memory\hipHostRegister.cc
 * Test requirements
 * ------------------------
 *    - HIP_VERSION >= 5.6
 */
HIP_TEST_CASE(Unit_hipHostRegister_DirectReferenceMultGpu) {
  // 1 refers to doing hipHostRegister once for all devices
  // 0 refers to doing hipHostRegister for each device
  auto register_once = GENERATE(0, 1);
  int numDevices = HipTest::getDeviceCount();
  size_t sizeBytes{LEN * sizeof(int)};
  int* A;
  A = reinterpret_cast<int*>(malloc(sizeBytes));
  REQUIRE(A != nullptr);
  // Register host memory only once for all device
  if (register_once == 1) {
    HIP_CHECK(hipHostRegister(A, sizeBytes, 0));
  }
  // Reference the device pointer from inside all devices:
  for (int dev = 0; dev < numDevices; dev++) {
    // Initialize buffer with data
    int val = static_cast<int>(1);
    for (int i = 0; i < LEN; i++) {
      A[i] = val;
    }
    HIP_CHECK(hipSetDevice(dev));
    // Register host memory for each device
    if (register_once == 0) {
      HIP_CHECK(hipHostRegister(A, sizeBytes, 0));
    }
    int* dPtr = nullptr;
    HIP_CHECK(hipHostGetDevicePointer(reinterpret_cast<void**>(&dPtr), A, 0));
    hipLaunchKernelGGL(Inc, dim3(LEN / 32), dim3(32), 0, 0, dPtr);
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipDeviceSynchronize());
    for (int i = 0; i < LEN; i++) {
      REQUIRE(A[i] == (val + static_cast<int>(1)));
    }
    if (register_once == 0) {
      HIP_CHECK(hipHostUnregister(A));
    }
  }
  if (register_once == 1) {
    HIP_CHECK(hipHostUnregister(A));
  }
  free(A);
}

/**
 * Test Description
 * ------------------------
 *    - This testcase verifies functionality when same host pointer is repeatedly
 * registered and unregistered.
 * Test source
 * ------------------------
 *    - catch\unit\memory\hipHostRegister.cc
 * Test requirements
 * ------------------------
 *    - HIP_VERSION >= 5.6
 */
HIP_TEST_CASE(Unit_hipHostRegister_SameChunkRepeat) {
  size_t sizeBytes{LEN * sizeof(uint8_t)};
  uint8_t* A;
  A = reinterpret_cast<uint8_t*>(malloc(sizeBytes));
  REQUIRE(A != nullptr);
  for (int iter = 0; iter < ITERATION; iter++) {
    // Initialize buffer with data
    memset(A, INITIAL_VAL, sizeBytes);
    HIP_CHECK(hipHostRegister(A, sizeBytes, 0));

    uint8_t* dPtr = nullptr;
    HIP_CHECK(hipHostGetDevicePointer(reinterpret_cast<void**>(&dPtr), A, 0));
    // Reference the device pointer from inside the kernel:
    hipLaunchKernelGGL(Inc, dim3(LEN / 32), dim3(32), 0, 0, dPtr);
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipDeviceSynchronize());
    for (int i = 0; i < LEN; i++) {
      REQUIRE(A[i] == EXPECTED_VAL);
    }
    HIP_CHECK(hipHostUnregister(A));
  }
  free(A);
}

/**
 * Test Description
 * ------------------------
 *    - Allocate a large chunk of host memory. Divide the memory into smaller chunks.
 * Register each smaller chunk in one attempt. Access all the chunks in Kernel. Verify
 * results.
 * Test source
 * ------------------------
 *    - catch\unit\memory\hipHostRegister.cc
 * Test requirements
 * ------------------------
 *    - HIP_VERSION >= 5.6
 */
HIP_TEST_CASE(Unit_hipHostRegister_Chunks_SingleAttempt) {
  size_t sizeBytes{LARGE_CHUNK_LEN * sizeof(uint8_t)};
  size_t sizeBytesChunk{SMALL_CHUNK_LEN * sizeof(uint8_t)};
  uint8_t* A;
  A = reinterpret_cast<uint8_t*>(malloc(sizeBytes));
  REQUIRE(A != nullptr);
  // Initialize buffer with data
  memset(A, INITIAL_VAL, sizeBytes);
  uint8_t* arrPtr[LARGE_CHUNK_LEN / SMALL_CHUNK_LEN];
  uint8_t* arrDevPtr[LARGE_CHUNK_LEN / SMALL_CHUNK_LEN];
  for (int cnt = 0; cnt < (LARGE_CHUNK_LEN / SMALL_CHUNK_LEN); cnt++) {
    arrPtr[cnt] = A + (cnt * sizeBytesChunk);
    HIP_CHECK(hipHostRegister(arrPtr[cnt], sizeBytesChunk, 0));
    HIP_CHECK(hipHostGetDevicePointer(reinterpret_cast<void**>(&arrDevPtr[cnt]), arrPtr[cnt], 0));
  }
  // Reference each registered chunk using the device pointer inside the kernel:
  for (int cnt = 0; cnt < (LARGE_CHUNK_LEN / SMALL_CHUNK_LEN); cnt++) {
    uint8_t* hostPtr = arrPtr[cnt];
    uint8_t* devPtr = arrDevPtr[cnt];
    hipLaunchKernelGGL(Inc, dim3(SMALL_CHUNK_LEN / 32), dim3(32), 0, 0, devPtr);
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipDeviceSynchronize());
    for (int i = 0; i < SMALL_CHUNK_LEN; i++) {
      REQUIRE(hostPtr[i] == EXPECTED_VAL);
    }
  }
  for (int cnt = 0; cnt < (LARGE_CHUNK_LEN / SMALL_CHUNK_LEN); cnt++) {
    HIP_CHECK(hipHostUnregister(arrPtr[cnt]));
  }
  free(A);
}

/**
 * Test Description
 * ------------------------
 *    - Allocate a large chunk of host memory. Divide the memory into smaller chunks.
 * Register each smaller chunk, access the chunk in Kernel and unregister the chunk.
 * Verify results. Perform this series of operation in a round robin manner for
 * all chunks.
 * Test source
 * ------------------------
 *    - catch\unit\memory\hipHostRegister.cc
 * Test requirements
 * ------------------------
 *    - HIP_VERSION >= 5.6
 */
HIP_TEST_CASE(Unit_hipHostRegister_Chunks_RoundRobin) {
  size_t sizeBytes{LARGE_CHUNK_LEN * sizeof(int)};
  size_t sizeBytesChunk{SMALL_CHUNK_LEN * sizeof(int)};
  int* A;
  A = reinterpret_cast<int*>(malloc(sizeBytes));
  REQUIRE(A != nullptr);
  // Initialize buffer with data
  for (size_t i = 0; i < LARGE_CHUNK_LEN; i++) {
    A[i] = INITIAL_VAL;
  }
  for (int cnt = 0; cnt < (LARGE_CHUNK_LEN / SMALL_CHUNK_LEN); cnt++) {
    int* ptrA = A + (cnt * SMALL_CHUNK_LEN);
    HIP_CHECK(hipHostRegister(ptrA, sizeBytesChunk, 0));
    int* dPtr = nullptr;
    HIP_CHECK(hipHostGetDevicePointer(reinterpret_cast<void**>(&dPtr), ptrA, 0));
    hipLaunchKernelGGL(Inc, dim3(SMALL_CHUNK_LEN / 32), dim3(32), 0, 0, dPtr);
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipDeviceSynchronize());
    for (int i = 0; i < SMALL_CHUNK_LEN; i++) {
      REQUIRE(ptrA[i] == EXPECTED_VAL);
    }
    HIP_CHECK(hipHostUnregister(ptrA));
  }
  free(A);
}

/**
 * Test Description
 * ------------------------
 *    - This testcase verifies that the host pointer registered by hipHostRegister API
 * can be memset using hipMemset.
 * Test source
 * ------------------------
 *    - catch\unit\memory\hipHostRegister.cc
 * Test requirements
 * ------------------------
 *    - HIP_VERSION >= 5.6
 */
HIP_TEST_CASE(Unit_hipHostRegister_Perform_hipMemset) {
  size_t sizeBytes{LEN * sizeof(uint8_t)};
  uint8_t* A;
  uint8_t* dPtr = nullptr;
  A = reinterpret_cast<uint8_t*>(malloc(sizeBytes));
  REQUIRE(A != nullptr);
  // Register the host pointer
  HIP_CHECK(hipHostRegister(A, sizeBytes, 0));
  HIP_CHECK(hipHostGetDevicePointer(reinterpret_cast<void**>(&dPtr), A, 0));
  // Memset the registered pointer using the device pointer
  HIP_CHECK(hipMemset(dPtr, INITIAL_VAL, sizeBytes));
  // Reference the device pointer from inside the kernel:
  hipLaunchKernelGGL(Inc, dim3(LEN / 32), dim3(32), 0, 0, dPtr);
  HIP_CHECK(hipGetLastError());
  HIP_CHECK(hipDeviceSynchronize());
  for (int i = 0; i < LEN; i++) {
    REQUIRE(A[i] == EXPECTED_VAL);
  }
  HIP_CHECK(hipHostUnregister(A));
  free(A);
}

/**
 * Test Description
 * ------------------------
 *    - This testcase verifies that the host pointer registered by hipHostRegister API
 * can be used with hipMemcpy.
 * Test source
 * ------------------------
 *    - catch\unit\memory\hipHostRegister.cc
 * Test requirements
 * ------------------------
 *    - HIP_VERSION >= 5.6
 */
HIP_TEST_CASE(Unit_hipHostRegister_Perform_hipMemcpy) {
  size_t sizeBytes{LEN * sizeof(uint8_t)};
  uint8_t *A, *B, *dPtr;
  A = reinterpret_cast<uint8_t*>(malloc(sizeBytes));
  REQUIRE(A != nullptr);
  B = reinterpret_cast<uint8_t*>(malloc(sizeBytes));
  REQUIRE(B != nullptr);
  memset(B, INITIAL_VAL, sizeBytes);
  // Register the host pointer
  HIP_CHECK(hipHostRegister(A, sizeBytes, 0));
  HIP_CHECK(hipHostGetDevicePointer(reinterpret_cast<void**>(&dPtr), A, 0));
  // Memcpy from B to the device pointer
  HIP_CHECK(hipMemcpy(dPtr, B, sizeBytes, hipMemcpyDefault));
  // Reference the device pointer from inside the kernel:
  hipLaunchKernelGGL(Inc, dim3(LEN / 32), dim3(32), 0, 0, dPtr);
  HIP_CHECK(hipGetLastError());
  HIP_CHECK(hipDeviceSynchronize());
  // Verify if we can Memcpy from the device pointer to B
  HIP_CHECK(hipMemcpy(B, dPtr, sizeBytes, hipMemcpyDefault));
  for (int i = 0; i < LEN; i++) {
    REQUIRE(B[i] == EXPECTED_VAL);
  }
  HIP_CHECK(hipHostUnregister(A));
  free(A);
  free(B);
}

/**
 * Test Description
 * ------------------------
 *    - This testcase verifies that the host pointer registered by hipHostRegister API
 * can be used with Async APIs (hipMemsetAsync, hipMemcpyAsync and kernel) on a user
 * defined stream.
 * Test source
 * ------------------------
 *    - catch\unit\memory\hipHostRegister.cc
 * Test requirements
 * ------------------------
 *    - HIP_VERSION >= 5.6
 */
HIP_TEST_CASE(Unit_hipHostRegister_AsyncApis) {
  size_t sizeBytes{LEN * sizeof(uint32_t)};
  uint32_t *A, *B, *dPtr;
  A = reinterpret_cast<uint32_t*>(malloc(sizeBytes));
  REQUIRE(A != nullptr);
  B = reinterpret_cast<uint32_t*>(malloc(sizeBytes));
  REQUIRE(B != nullptr);
  for (int i = 0; i < LEN; i++) {
    B[i] = i;
  }
  // Register the host pointer
  HIP_CHECK(hipHostRegister(A, sizeBytes, 0));
  HIP_CHECK(hipHostGetDevicePointer(reinterpret_cast<void**>(&dPtr), A, 0));
  hipStream_t strm{nullptr};
  HIP_CHECK(hipStreamCreate(&strm));
  // Memcpy from B to the device pointer
  HIP_CHECK(hipMemcpyAsync(dPtr, B, sizeBytes, hipMemcpyHostToDevice, strm));
  // Reference the device pointer from inside the kernel:
  hipLaunchKernelGGL(Inc, dim3(LEN / 32), dim3(32), 0, strm, dPtr);
  HIP_CHECK(hipMemcpyAsync(B, dPtr, sizeBytes, hipMemcpyDeviceToHost, strm));
  HIP_CHECK(hipStreamSynchronize(strm));
  for (int i = 0; i < LEN; i++) {
    REQUIRE(B[i] == (i + 1));
  }
  HIP_CHECK(hipStreamDestroy(strm));
  HIP_CHECK(hipHostUnregister(A));
  free(A);
  free(B);
}

/**
 * Test Description
 * ------------------------
 *    - This testcase verifies the behaviour of host registered memory when
 * used with hipGraph.
 * Test source
 * ------------------------
 *    - catch\unit\memory\hipHostRegister.cc
 * Test requirements
 * ------------------------
 *    - HIP_VERSION >= 5.6
 */
HIP_TEST_CASE(Unit_hipHostRegister_Graphs) {
  size_t sizeBytes{LEN * sizeof(uint32_t)};
  uint32_t *A, *B, *dPtr;
  A = reinterpret_cast<uint32_t*>(malloc(sizeBytes));
  REQUIRE(A != nullptr);
  B = reinterpret_cast<uint32_t*>(malloc(sizeBytes));
  REQUIRE(B != nullptr);
  for (int i = 0; i < LEN; i++) {
    B[i] = i;
  }
  // Register the host pointer
  HIP_CHECK(hipHostRegister(A, sizeBytes, 0));
  HIP_CHECK(hipHostGetDevicePointer(reinterpret_cast<void**>(&dPtr), A, 0));
  // Use dPtr in graphs
  hipStream_t streamForGraph;
  HIP_CHECK(hipStreamCreate(&streamForGraph));
  hipGraph_t graph;
  HIP_CHECK(hipGraphCreate(&graph, 0));
  hipGraphNode_t memcpyH2D, memcpyD2H;
  hipGraphNode_t kernel_vecInc;
  void* kernelArgs1[] = {&dPtr};
  hipKernelNodeParams kernelNodeParams{};
  kernelNodeParams.func = reinterpret_cast<void*>(Inc<uint32_t>);
  kernelNodeParams.gridDim = dim3(LEN / 32);
  kernelNodeParams.blockDim = dim3(32);
  kernelNodeParams.sharedMemBytes = 0;
  kernelNodeParams.kernelParams = reinterpret_cast<void**>(kernelArgs1);
  kernelNodeParams.extra = nullptr;
  HIP_CHECK(hipGraphAddKernelNode(&kernel_vecInc, graph, nullptr, 0, &kernelNodeParams));
  HIP_CHECK(hipGraphAddMemcpyNode1D(&memcpyH2D, graph, nullptr, 0, dPtr, B, sizeBytes,
                                    hipMemcpyHostToDevice));
  HIP_CHECK(hipGraphAddMemcpyNode1D(&memcpyD2H, graph, nullptr, 0, B, dPtr, sizeBytes,
                                    hipMemcpyDeviceToHost));
  // Create dependencies
  HIP_CHECK(hipGraphAddDependencies(graph, &memcpyH2D, &kernel_vecInc, 1));
  HIP_CHECK(hipGraphAddDependencies(graph, &kernel_vecInc, &memcpyD2H, 1));
  // Instantiate and execute Graph
  hipGraphExec_t graphExec;
  HIP_CHECK(hipGraphInstantiate(&graphExec, graph, nullptr, nullptr, 0));
  HIP_CHECK(hipGraphLaunch(graphExec, streamForGraph));
  HIP_CHECK(hipStreamSynchronize(streamForGraph));
  // Verify Result
  for (int i = 0; i < LEN; i++) {
    REQUIRE(B[i] == (i + 1));
  }
  HIP_CHECK(hipGraphExecDestroy(graphExec));
  HIP_CHECK(hipGraphDestroy(graph));
  HIP_CHECK(hipStreamDestroy(streamForGraph));
  HIP_CHECK(hipHostUnregister(A));
  free(A);
  free(B);
}

#if HT_AMD

/**
 * Test Description
 * ------------------------
 *    - This testcase verifies whether hipMemAdvise can be used with
 * host memory registered with hipHostRegister.
 * registered and unregistered.
 * Test source
 * ------------------------
 *    - catch\unit\memory\hipHostRegister.cc
 * Test requirements
 * ------------------------
 *    - HIP_VERSION >= 5.6
 */
HIP_TEST_CASE(Unit_hipHostRegister_MemAdvise_SetGet) {
  hipDeviceProp_t prop;
  HIP_CHECK(hipGetDeviceProperties(&prop, 0));
  if (prop.concurrentManagedAccess == 0) {
    HIP_SKIP_TEST("concurrent managed access is not supported for this test.");
  }
  int numDevices = HipTest::getDeviceCount();
  size_t sizeBytes{LEN * sizeof(uint8_t)};
  uint8_t* A;
  A = reinterpret_cast<uint8_t*>(malloc(sizeBytes));
  REQUIRE(A != nullptr);
  memset(A, INITIAL_VAL, sizeBytes);
  HIP_CHECK(hipHostRegister(A, sizeBytes, 0));
  int out = 0;
  SECTION("Attribute = hipMemAdviseSetReadMostly") {
    HIP_CHECK(hipMemAdvise(A, sizeBytes, hipMemAdviseSetReadMostly, 0));
    HIP_CHECK(hipMemRangeGetAttribute(&out, 4, hipMemRangeAttributeReadMostly, A, sizeBytes));
    REQUIRE(out == 1);
    HIP_CHECK(hipMemAdvise(A, sizeBytes, hipMemAdviseUnsetReadMostly, 0));
    HIP_CHECK(hipMemRangeGetAttribute(&out, 4, hipMemRangeAttributeReadMostly, A, sizeBytes));
    REQUIRE(out == 0);
  }
  SECTION("Attribute = hipMemAdviseSetPreferredLocation") {
    HIP_CHECK(hipMemAdvise(A, sizeBytes, hipMemAdviseSetPreferredLocation, hipCpuDeviceId));
    HIP_CHECK(hipMemRangeGetAttribute(&out, sizeof(int), hipMemRangeAttributePreferredLocation, A,
                                      sizeBytes));
    REQUIRE(out == hipCpuDeviceId);
    for (int dev = 0; dev < numDevices; dev++) {
      HIP_CHECK(hipMemAdvise(A, sizeBytes, hipMemAdviseSetPreferredLocation, dev));
      HIP_CHECK(hipMemRangeGetAttribute(&out, sizeof(int), hipMemRangeAttributePreferredLocation, A,
                                        sizeBytes));
      REQUIRE(out == dev);
    }
    HIP_CHECK(hipMemAdvise(A, sizeBytes, hipMemAdviseUnsetPreferredLocation, 0));
    HIP_CHECK(hipMemRangeGetAttribute(&out, sizeof(int), hipMemRangeAttributePreferredLocation, A,
                                      sizeBytes));
    REQUIRE(out == hipInvalidDeviceId);
  }
  SECTION("Attribute = hipMemAdviseSetAccessedBy") {
    size_t size = numDevices * sizeof(int);
    int* chkOut = reinterpret_cast<int*>(malloc(size));
    HIP_CHECK(hipMemAdvise(A, sizeBytes, hipMemAdviseSetAccessedBy, hipCpuDeviceId));
    for (int dev = 0; dev < numDevices; dev++) {
      HIP_CHECK(hipMemAdvise(A, sizeBytes, hipMemAdviseSetAccessedBy, dev));
    }
    HIP_CHECK(hipMemRangeGetAttribute(chkOut, size, hipMemRangeAttributeAccessedBy, A, sizeBytes));
    for (int dev = 0; dev < numDevices; dev++) {
      REQUIRE(chkOut[dev] == dev);
    }
    free(chkOut);
  }
  HIP_CHECK(hipHostUnregister(A));
  free(A);
}
#endif
/**
 * Test Description
 * ------------------------
 *    - This testcase verifies hipHostRegister API by performing memcpy
 * on the hipHostRegistered variable.
 * Test source
 * ------------------------
 *    - catch\unit\memory\hipHostRegister.cc
 * Test requirements
 * ------------------------
 *    - HIP_VERSION >= 5.2
 */
HIP_TEST_CASE(Unit_hipHostRegister_Memcpy) {
  // 1 refers to hipHostRegister
  // 0 refers to malloc
  auto mem_type = GENERATE(0, 1);
  HIP_CHECK(hipSetDevice(0));

  size_t sizeBytes = LEN * sizeof(int);
  int* A = reinterpret_cast<int*>(malloc(sizeBytes));

  // Copy to B, this should be optimal pinned malloc copy:
  // Note we are using the host pointer here:
  int *Bh, *Bd;
  Bh = reinterpret_cast<int*>(malloc(sizeBytes));
  HIP_CHECK(hipMalloc(&Bd, sizeBytes));

  const size_t offset = isQuickLevel() ? 8 : OFFSET;
  REQUIRE(LEN > offset);
  if (mem_type) {
    for (size_t i = 0; i < offset; i++) {
      doMemCopy<int>(LEN, i, A, Bh, Bd, true /*internalRegister*/);
    }
  } else {
    HIP_CHECK(hipHostRegister(A, sizeBytes, 0));
    for (size_t i = 0; i < offset; i++) {
      doMemCopy<int>(LEN, i, A, Bh, Bd, false /*internalRegister*/);
    }
    HIP_CHECK(hipHostUnregister(A));
  }

  free(A);
  free(Bh);
  HIP_CHECK(hipFree(Bd));
}

/**
 * Test Description
 * ------------------------
 *    - This testcase verifies all the supported flags of hipHostRegister.
 * Test source
 * ------------------------
 *    - catch\unit\memory\hipHostRegister.cc
 * Test requirements
 * ------------------------
 *    - HIP_VERSION >= 5.2
 */
HIP_TEST_CASE(Unit_hipHostRegister_Flags) {
  size_t sizeBytes = 1 * sizeof(int);
  int* hostPtr = reinterpret_cast<int*>(malloc(sizeBytes));

  /* Flags aren't used for AMD devices currently */
  struct FlagType {
    unsigned int value;
    bool valid;
  };

  /* hipHostRegisterIoMemory is a valid flag but requires access to I/O mapped
  memory to be tested */
  FlagType flags = GENERATE(
      FlagType{hipHostRegisterDefault, true}, FlagType{hipHostRegisterPortable, true},
      FlagType{hipHostRegisterReadOnly, true}, FlagType{hipHostRegisterPortable | hipHostRegisterMapped, true},
      FlagType{hipHostRegisterPortable | hipHostRegisterMapped | hipHostRegisterReadOnly, true},
#if (HT_AMD == 1) && (HT_LINUX == 1)
      FlagType{hipHostRegisterIoMemory, true}, FlagType{hipExtHostRegisterCoarseGrained, true},
      FlagType{hipExtHostRegisterUncached, true},
      FlagType{hipHostRegisterPortable | hipHostRegisterMapped | hipExtHostRegisterUncached, true},
#endif
      FlagType{0xF0, false}, FlagType{0xFFF2, false}, FlagType{0xFFFFFFFF, false});

#if (HT_AMD == 1) && (HT_LINUX == 1)
  if (IsNavi4X() && (flags.value & hipExtHostRegisterUncached)) {
    free(hostPtr);
    return;
  }
#endif
  INFO("Testing hipHostRegister flag: " << flags.value);
  if (flags.valid) {
    HIP_CHECK(hipHostRegister(hostPtr, sizeBytes, flags.value));
    HIP_CHECK(hipHostUnregister(hostPtr));
  } else {
    HIP_CHECK_ERROR(hipHostRegister(hostPtr, sizeBytes, flags.value), hipErrorInvalidValue);
  }
  free(hostPtr);
}

/**
 * Test Description
 * ------------------------
 *    - These negative tests checks invalid parameter values.
 * Test source
 * ------------------------
 *    - catch\unit\memory\hipHostRegister.cc
 * Test requirements
 * ------------------------
 *    - HIP_VERSION >= 5.2
 */
HIP_TEST_CASE(Unit_hipHostRegister_Negative) {
  int* hostPtr = nullptr;

  size_t sizeBytes = 1 * sizeof(int);
  SECTION("hipHostRegister Negative Test - nullptr") {
    HIP_CHECK_ERROR(hipHostRegister(hostPtr, 1, 0), hipErrorInvalidValue);
  }

  hostPtr = reinterpret_cast<int*>(malloc(sizeBytes));
  SECTION("hipHostRegister Negative Test - zero size") {
    HIP_CHECK_ERROR(hipHostRegister(hostPtr, 0, 0), hipErrorInvalidValue);
  }

  size_t devMemAvail{0}, devMemFree{0};
  HIP_CHECK(hipMemGetInfo(&devMemFree, &devMemAvail));
  auto hostMemFree = HipTest::getAvailableSystemMemoryInMB() /* In MB */ * 1024 * 1024;  // In bytes
  REQUIRE(devMemFree > 0);
  REQUIRE(devMemAvail > 0);
  REQUIRE(hostMemFree > 0);

  // which is the limiter cpu or gpu
  size_t memFree = (devMemFree > hostMemFree) ? devMemFree: hostMemFree;

  SECTION("hipHostRegister Negative Test - invalid memory size") {
    INFO("Trying to allocate: " << memFree);
    INFO("Host: " << hostMemFree << " device: " << devMemFree);
    // The huge range could overlaps an already-mapped region as
    // hipErrorHostMemoryAlreadyRegistered.
    HIP_CHECK_ERRORS(hipHostRegister(hostPtr, memFree, 0), hipErrorInvalidValue,
                     hipErrorHostMemoryAlreadyRegistered);
  }

  free(hostPtr);
  SECTION("hipHostRegister Negative Test - freed memory") {
    HIP_CHECK_ERROR(hipHostRegister(hostPtr, 0, 0), hipErrorInvalidValue);
  }
}

/**
 * Verifies that hipHostRegister rejects a duplicate or overlapping registration
 * of a host range that is already registered, returning
 * hipErrorHostMemoryAlreadyRegistered.
 */
HIP_TEST_CASE(Unit_hipHostRegister_DuplicateAndDisjoint) {
  constexpr size_t pageSize = 4096;
  const size_t sizeBytes = 4 * pageSize;
  uint8_t* A = reinterpret_cast<uint8_t*>(malloc(sizeBytes));
  REQUIRE(A != nullptr);

  HIP_CHECK(hipHostRegister(A, sizeBytes, 0));

  SECTION("Same pointer, same size") {
    HIP_CHECK_ERROR(hipHostRegister(A, sizeBytes, 0), hipErrorHostMemoryAlreadyRegistered);
  }
  SECTION("Same pointer, smaller size") {
    HIP_CHECK_ERROR(hipHostRegister(A, sizeBytes / 2, 0), hipErrorHostMemoryAlreadyRegistered);
  }
  SECTION("Pointer inside an already-registered range") {
    HIP_CHECK_ERROR(hipHostRegister(A + pageSize, pageSize, 0),
                    hipErrorHostMemoryAlreadyRegistered);
  }
  SECTION("Disjoint segments of one allocation both register") {
    // A single allocation split into two non-overlapping segments: [B, half) and
    // [B + half, half). They are distinct byte ranges, so neither is falsely rejected
    // even though they come from the same malloc (and may share a boundary page, which
    // is handled underneath in ROCr/thunk).
    const size_t bufBytes = 10000;
    const size_t half = bufBytes / 2;  // 10000 -> [B, 5000) and [B + 5000, 5000)
    uint8_t* B = reinterpret_cast<uint8_t*>(malloc(bufBytes));
    REQUIRE(B != nullptr);
    HIP_CHECK(hipHostRegister(B, half, 0));
    HIP_CHECK(hipHostRegister(B + half, half, 0));
    HIP_CHECK(hipHostUnregister(B));
    HIP_CHECK(hipHostUnregister(B + half));
    free(B);
  }
  SECTION("New range overlapping an existing one from the left is rejected") {
    // Register an interior segment first, then a range that starts before it and
    // overlaps into it. A containment-only check on the start pointer would miss this;
    // the interval-overlap check must reject it (matches CUDA).
    const size_t bufBytes = 10000;
    const size_t half = bufBytes / 2;
    uint8_t* B = reinterpret_cast<uint8_t*>(malloc(bufBytes));
    REQUIRE(B != nullptr);
    HIP_CHECK(hipHostRegister(B + half, half, 0));  // [B+5000, 5000)
    // [B, 7000) starts before and overlaps [B+5000, B+7000).
    HIP_CHECK_ERROR(hipHostRegister(B, 7000, 0), hipErrorHostMemoryAlreadyRegistered);
    HIP_CHECK(hipHostUnregister(B + half));
    free(B);
  }
  SECTION("New range fully containing a smaller existing one is rejected") {
    const size_t bufBytes = 4 * pageSize;
    uint8_t* B = reinterpret_cast<uint8_t*>(malloc(bufBytes));
    REQUIRE(B != nullptr);
    HIP_CHECK(hipHostRegister(B + pageSize, 256, 0));  // small interior registration
    // [B, bufBytes) fully contains the small registration above.
    HIP_CHECK_ERROR(hipHostRegister(B, bufBytes, 0), hipErrorHostMemoryAlreadyRegistered);
    HIP_CHECK(hipHostUnregister(B + pageSize));
    free(B);
  }

  // The original registration must still be intact and unregister cleanly (a rejected
  // duplicate must not have consumed or leaked it).
  HIP_CHECK(hipHostUnregister(A));

  // After unregister, re-registering the same range must succeed (no stale state).
  HIP_CHECK(hipHostRegister(A, sizeBytes, 0));
  HIP_CHECK(hipHostUnregister(A));

  free(A);
}

HIP_TEST_CASE(Unit_hipHostRegister_Capture) {
  constexpr size_t kBufferSize = 1024;
  auto buffer = std::make_unique<int[]>(kBufferSize);
  hipError_t capture_error = hipSuccess;

  constexpr bool kRelaxedModeAllowed = true;
  BEGIN_CAPTURE_SYNC(capture_error, kRelaxedModeAllowed);
  HIP_CHECK_ERROR(hipHostRegister(buffer.get(), kBufferSize, 0), capture_error);
  END_CAPTURE_SYNC(capture_error);

  if (capture_error == hipSuccess) {
    HIP_CHECK(hipHostUnregister(buffer.get()));
  }
}

/**
 * Test Description
 * ------------------------
 *    - This testcase verifies hipExtHostRegisterCoarseGrained flags of hipHostRegister.
 *    - In this case L2 cache is enabled on device, atomic is valid on device only,
 *    - and perf will be better.
 * Test source
 * ------------------------
 *    - catch\unit\memory\hipHostRegister.cc
 * Test requirements
 * ------------------------
 *    - HIP_VERSION >= 5.2
 */
HIP_TEST_CASE(Unit_hipHostRegister_with_coarse_grain) {
#if HT_AMD
  const size_t count = 65536;
  const size_t threadsPerBlock = 64;
  size_t sizeBytes = sizeof(float);
  float* hostPtr = reinterpret_cast<float*>(malloc(sizeBytes));
  float* devicePtr = nullptr;
  *hostPtr = 0;
  HIP_CHECK(hipHostRegister(hostPtr, sizeBytes, hipExtHostRegisterCoarseGrained));
  HIP_CHECK(hipHostGetDevicePointer(reinterpret_cast<void**>(&devicePtr), hostPtr, 0));
  AtomicFAddKernelKernel<<<(count + threadsPerBlock - 1) / threadsPerBlock, threadsPerBlock>>>(
      devicePtr, count);
  HIP_CHECK(hipDeviceSynchronize());
  HIP_CHECK(hipHostUnregister(hostPtr));
  std::cout << "hostPtr=" << hostPtr << ", devicePtr=" << devicePtr << std::endl;
  if (*hostPtr == static_cast<float>(count)) {
    std::cout << "__builtin_amdgcn_global_atomic_fadd_f32 works well on coarse grain!"
              << std::endl;
    REQUIRE(true);
  } else if (*hostPtr == -1.0f) {
    std::cout << "__builtin_amdgcn_global_atomic_fadd_f32 not supported!" << std::endl;
    REQUIRE(true);
  } else {
    std::cout << count << " -> " << *hostPtr << std::endl;
    REQUIRE(false);
  }
  free(hostPtr);
#endif
}

/**
 * Test Description
 * ------------------------
 *    - This testcase verifies hipHostRegisterDefault (fine-grain) flags of hipHostRegister
 *    - with __builtin_amdgcn_global_atomic_fadd_f32.
 *    - The builtin hardcodes agent scope. Behavior varies by chip:
 *    - * Chips with AgentScopeFineGrainedRemoteMemoryAtomics (gfx942, gfx945, gfx950, GFX12+):
 *    -   native global_atomic_add_f32 at agent scope is coherent on fine-grain host memory;
 *    -   atomic succeeds and hostPtr equals count.
 *    - * Chips without the native instruction (GFX9 consumer, GFX10):
 *    -   backend expands to a CAS loop; global_atomic_cmpswap is PCIe-native so it
 *    -   works on fine-grain host memory; atomic succeeds and hostPtr equals count.
 *    - * Chips with the native instruction but without AgentScopeFineGrainedRemoteMemoryAtomics
 *    -   (gfx908, gfx90a, GFX11): agent-scope coherency on PCIe host memory is not
 *    -   guaranteed; result may be a partial sum.
 * Test source
 * ------------------------
 *    - catch\unit\memory\hipHostRegister.cc
 * Test requirements
 * ------------------------
 *    - HIP_VERSION >= 5.2
 */
HIP_TEST_CASE(Unit_hipHostRegister_with_fine_grain) {
#if HT_AMD
  const size_t count = 65536;
  const size_t threadsPerBlock = 64;
  size_t sizeBytes = sizeof(float);
  float* hostPtr = reinterpret_cast<float*>(malloc(sizeBytes));
  float* devicePtr = nullptr;
  *hostPtr = 0;
  HIP_CHECK(hipHostRegister(hostPtr, sizeBytes, hipHostRegisterDefault));
  HIP_CHECK(hipHostGetDevicePointer(reinterpret_cast<void**>(&devicePtr), hostPtr, 0));
  AtomicFAddKernelKernel<<<(count + threadsPerBlock - 1) / threadsPerBlock, threadsPerBlock>>>(
      devicePtr, count);
  HIP_CHECK(hipDeviceSynchronize());
  HIP_CHECK(hipHostUnregister(hostPtr));
  std::cout << "hostPtr=" << hostPtr << ", devicePtr=" << devicePtr << std::endl;

  hipDeviceProp_t prop;
  HIP_CHECK(hipGetDeviceProperties(&prop, 0));
  std::string archName(prop.gcnArchName);
  // Chips with native global_atomic_add_f32 but without
  // AgentScopeFineGrainedRemoteMemoryAtomics: agent-scope coherency on PCIe
  // host memory is not guaranteed, so a partial/racy result is acceptable.
  const bool partialResultExpected =
      archName.find("gfx908") != std::string::npos ||
      archName.find("gfx90a") != std::string::npos ||
      archName.find("gfx11") != std::string::npos;

  if (*hostPtr == static_cast<float>(count)) {
    // Atomic succeeded: either via native global_atomic_add_f32 (chips with
    // AgentScopeFineGrainedRemoteMemoryAtomics) or via CAS loop expansion
    // (all other chips, since global_atomic_cmpswap is PCIe-native).
    std::cout << "__builtin_amdgcn_global_atomic_fadd_f32 succeeded on fine grain!"
              << std::endl;
    REQUIRE(true);
  } else if (*hostPtr == -1.0f) {
    std::cout << "__builtin_amdgcn_global_atomic_fadd_f32 not supported!" << std::endl;
    REQUIRE(true);
  } else {
    // Partial/racy result: only expected on chips where agent-scope coherency
    // on PCIe host memory is not guaranteed (gfx908, gfx90a, GFX11 discrete).
    std::cout << count << " -> " << *hostPtr << std::endl;
    REQUIRE(partialResultExpected);
  }
  free(hostPtr);
#endif
}

/**
 * Test Description
 * ------------------------
 *    - Restricts the process to a two-device subset of the machine's visible GPUs via
 * HIP_VISIBLE_DEVICES (so the context used by hipHostRegister has more than one device,
 * exercising the multi-device shared-lock path, while at least one real GPU on the
 * machine is left entirely out of the context). Verifies end to end, in a child process,
 * that a single hipHostRegister call still gives every device in that subset a correctly
 * mapped, shared pointer: every device observes the same device pointer, a kernel on
 * every device can read/write through it, and hipHostUnregister followed immediately by
 * re-registering the same range works cleanly with no leaked or double-released lock.
 * Run in a child process because HIP_VISIBLE_DEVICES is only read once, at HIP's first
 * initialization in the process.
 * Known limitation: the excluded GPU is outside HIP_VISIBLE_DEVICES, so this test can't
 * directly confirm it received no mapping -- only that the visible subset shares one.
 * Test source
 * ------------------------
 *    - catch\unit\memory\hipHostRegister.cc
 *    - catch\unit\memory\hipHostRegisterSharedLockSubset_Exe.cc
 * Test requirements
 * ------------------------
 *    - HIP_VERSION >= 5.6
 */
#if (HT_AMD == 1) && (HT_LINUX == 1)
HIP_TEST_CASE(Unit_hipHostRegister_SharedLockDeviceSubset) {
  int totalDevices = HipTest::getDeviceCount();
  if (totalDevices < 3) {
    WARN("Skipping test: need at least 3 visible GPUs to form a genuine subset context "
         "(found "
         << totalDevices << ").");
    return;
  }

  // Save any pre-existing HIP_VISIBLE_DEVICES so it can be restored afterwards.
  const char* prevVisibleDevices = getenv("HIP_VISIBLE_DEVICES");
  const bool hadPrevVisibleDevices = (prevVisibleDevices != nullptr);
  const std::string prevVisibleDevicesValue = hadPrevVisibleDevices ? prevVisibleDevices : "";

  // Restrict the child process to the first two visible devices, so its context has
  // more than one device (exercises the shared/all-agent lock path) while leaving at
  // least one real GPU out of the context entirely.
  setenv("HIP_VISIBLE_DEVICES", "0,1", 1);
  hip::SpawnProc proc("hipHostRegisterSharedLockSubset_Exe", true, true);
  int exitCode = proc.run();
  INFO(proc.getOutput());

  // Restore before REQUIRE so a failing assertion can't leak the override.
  if (hadPrevVisibleDevices) {
    setenv("HIP_VISIBLE_DEVICES", prevVisibleDevicesValue.c_str(), 1);
  } else {
    unsetenv("HIP_VISIBLE_DEVICES");
  }

  REQUIRE(exitCode == 1);
}

/**
 * Test Description
 * ------------------------
 *    - Verifies that hipDeviceAttributeCanUseHostPointerForRegisteredMem agrees with what
 * hipHostRegister does: it is set exactly when the device pointer equals the host pointer, and a
 * kernel can then use the host pointer. HSA_USE_SVM=0 makes a discrete GPU map the memory at a
 * different address, so the attribute must be 0 there.
 * Run in a child process because HSA_USE_SVM is only read when the runtime initializes.
 * Test source
 * ------------------------
 *    - catch\unit\memory\hipHostRegister.cc
 *    - catch\unit\memory\hipHostRegisterHostPointerAttr_Exe.cc
 * Test requirements
 * ------------------------
 *    - HIP_VERSION >= 5.6
 */
HIP_TEST_CASE(Unit_hipHostRegister_CanUseHostPointerAttribute) {
  hip::SpawnProc proc("hipHostRegisterHostPointerAttr_Exe", true, true);

  SECTION("Default environment") {}
  SECTION("HSA_USE_SVM=0") {
    int numDevices = 0;
    HIP_CHECK(hipGetDeviceCount(&numDevices));
    for (int device = 0; device < numDevices; ++device) {
      int integrated = 0;
      HIP_CHECK(hipDeviceGetAttribute(&integrated, hipDeviceAttributeIntegrated, device));
      if (integrated != 0) {
        HIP_SKIP_TEST("HSA_USE_SVM=0 is only checked on discrete GPUs");
      }
    }
    proc.setEnv("HSA_USE_SVM", "0");
  }

  const int exitCode = proc.run();
  INFO(proc.getOutput());
  REQUIRE(exitCode == 1);
}
#endif

/**
 * End doxygen group MemoryTest.
 * @}
 */
