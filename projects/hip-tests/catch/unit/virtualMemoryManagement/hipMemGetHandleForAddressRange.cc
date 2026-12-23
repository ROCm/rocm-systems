/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

 #include "ipc_socket_com.hh"
#include <hip_test_common.hh>
#include <hip_test_helper.hh>
#include <utils.hh>

#if __linx__
#include <sys/shm.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

#include "hip_vmm_common.hh"
#define THREADS_PER_BLOCK 512

/**
 * Kernel to perform Square of input data.
 */
static __global__ void squareKernel(int* Buff) {
  int i = threadIdx.x + blockDim.x * blockIdx.x;
  int temp = Buff[i] * Buff[i];
  Buff[i] = temp;
}

/**
 * Helper function to get the granularity of the device
 */
size_t GetGranularity(hipDevice_t device) {
  hipMemAllocationProp prop{};
  prop.type = hipMemAllocationTypePinned;
  prop.location.type = hipMemLocationTypeDevice;
  prop.location.id = device;
  size_t granularity = 0;
  HIP_CHECK(
      hipMemGetAllocationGranularity(&granularity, &prop, hipMemAllocationGranularityMinimum));
  REQUIRE(granularity > 0);
  return granularity;
}

/**
 * Helper function to create the Physical memory of given size
 */

// Save memory handles
static std::vector<hipMemGenericAllocationHandle_t> saved_handles;
static std::mutex handle_mutex;
void RegisterHandle(hipMemGenericAllocationHandle_t& in) {
  std::scoped_lock lock(handle_mutex);
  saved_handles.push_back(in);
}

void ReleaseMemHandles() {
  std::scoped_lock lock(handle_mutex);
  for (auto& handle : saved_handles) {
    HIP_CHECK(hipMemRelease(handle));
  }
  saved_handles.clear();
}

hipMemGenericAllocationHandle_t GetPhysicalMemory(hipDevice_t device, size_t size_mem) {
  hipMemAllocationProp prop{};
  prop.type = hipMemAllocationTypePinned;
  prop.location.type = hipMemLocationTypeDevice;
  prop.location.id = device;

  hipMemGenericAllocationHandle_t handle;
  HIP_CHECK(hipMemCreate(&handle, size_mem, &prop, 0));
  RegisterHandle(handle);
  return handle;
}

/**
 * Test Description
 * ------------------------
 *  - This testcase checks following Negative scenarios,
 *  - 1) With device pointer as nullptr
 *  - 2) With size as 0
 *  - 3) With Invalid hipMemRangeHandleType
 *  - 4) With Invalid Flags
 *  - 5) With the valid PCIe flag OR'd with an undefined bit
 *  - 6) With device pointer as already freed memory
 *  - 7) With Host Memory
 *  - 8) With Unmapped Virtual memory
 * Test source
 * ------------------------
 *  - unit/virtualMemoryManagement/hipMemGetHandleForAddressRange.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 7.0
 */
HIP_TEST_CASE(Unit_hipMemGetHandleForAddressRange_Negative) {
  int handle = -1;
  int* dptr = nullptr;
  constexpr int size = 10;
  constexpr int sizeBytes = size * sizeof(int);
  HIP_CHECK(hipMalloc(&dptr, sizeBytes));

  #if HT_AMD
    hipDeviceptr_t nptr = nullptr;
  #else
    hipDeviceptr_t nptr = 0;
  #endif

  SECTION("nullptr") {
    HIP_CHECK_ERROR(hipMemGetHandleForAddressRange(&handle, nptr, sizeBytes,
                                                   hipMemRangeHandleTypeDmaBufFd, 0),
                    hipErrorInvalidValue);
  }

  SECTION("nullptr handle") {
    HIP_CHECK_ERROR(hipMemGetHandleForAddressRange(nullptr, reinterpret_cast<hipDeviceptr_t>(dptr),
                                                   sizeBytes, hipMemRangeHandleTypeDmaBufFd, 0),
                    hipErrorInvalidValue);
  }

  SECTION("size 0") {
    HIP_CHECK_ERROR(
        hipMemGetHandleForAddressRange(&handle, reinterpret_cast<hipDeviceptr_t>(dptr),
                                       0, hipMemRangeHandleTypeDmaBufFd, 0),
        hipErrorInvalidValue);
  }

  SECTION("Invalid Handle type") {
    HIP_CHECK_ERROR(hipMemGetHandleForAddressRange(&handle,
                    reinterpret_cast<hipDeviceptr_t>(dptr), sizeBytes,
                    static_cast<hipMemRangeHandleType>(-1), 0),
                    hipErrorInvalidValue);
  }

  SECTION("Invalid Flags") {
    HIP_CHECK_ERROR(hipMemGetHandleForAddressRange(&handle,
                    reinterpret_cast<hipDeviceptr_t>(dptr), sizeBytes,
                    hipMemRangeHandleTypeDmaBufFd, 0xFF),
                    hipErrorInvalidValue);
  }

  SECTION("Valid Flag Combined With Undefined Bit") {
    HIP_CHECK_ERROR(hipMemGetHandleForAddressRange(&handle,
                    reinterpret_cast<hipDeviceptr_t>(dptr), sizeBytes,
                    hipMemRangeHandleTypeDmaBufFd,
                    hipMemRangeFlagDmaBufMappingTypePcie | (1u << 16)),
                    hipErrorInvalidValue);
  }

  SECTION("With Freed Memory") {
    int* devMem = nullptr;
    HIP_CHECK(hipMalloc(&devMem, sizeBytes));
    HIP_CHECK(hipFree(devMem));

    HIP_CHECK_ERROR(hipMemGetHandleForAddressRange(&handle, reinterpret_cast<hipDeviceptr_t>(devMem), sizeBytes,
                                                   hipMemRangeHandleTypeDmaBufFd, 0),
                    hipErrorInvalidValue);
  }

  SECTION("With Host memory") {
    int* hptr = new int[size];
    HIP_CHECK_ERROR(
        hipMemGetHandleForAddressRange(&handle, reinterpret_cast<hipDeviceptr_t>(hptr), sizeBytes, hipMemRangeHandleTypeDmaBufFd, 0),
        hipErrorInvalidValue);
    delete[] hptr;
  }

  SECTION("With Unmapped Virtual Memory") {
    hipDevice_t device;
    constexpr int kDeviceId = 0;
    HIP_CHECK(hipDeviceGet(&device, kDeviceId));
    checkVMMSupported(device);

    size_t granularity = GetGranularity(kDeviceId);
    assert(granularity > 0);

    size_t size_mem = ((granularity + sizeBytes - 1) / granularity) * granularity;
    hipDeviceptr_t ptrA;
    HIP_CHECK(hipMemAddressReserve(reinterpret_cast<void**>(&ptrA), size_mem, granularity, 0, 0));

    REQUIRE(reinterpret_cast<void*>(ptrA) != nullptr);

    HIP_CHECK_ERROR(
        hipMemGetHandleForAddressRange(&handle, ptrA, size_mem, hipMemRangeHandleTypeDmaBufFd, 0),
        hipErrorInvalidValue);
    HIP_CHECK(hipMemAddressFree(reinterpret_cast<void*>(ptrA), size_mem));
  }

  HIP_CHECK(hipFree(dptr));
}

/**
 * Helper function to create a device memory, fills the data and
 * returns a devie memory pointer
 */
void* createDeviceMemoryAndFillData(int size) {
  int sizeBytes = size * sizeof(int);
  void* srcDevMem = nullptr;
  HIP_CHECK(hipMalloc(&srcDevMem, sizeBytes));
  REQUIRE(srcDevMem != nullptr);

  int* srcHostMem = nullptr;
  srcHostMem = reinterpret_cast<int*>(malloc(sizeBytes));
  REQUIRE(srcHostMem != nullptr);
  for (int i = 0; i < size; i++) {
    srcHostMem[i] = i;
  }

  HIP_CHECK(hipMemcpy(srcDevMem, srcHostMem, sizeBytes, hipMemcpyHostToDevice));

  free(srcHostMem);
  return srcDevMem;
}

void createDeviceMemoryAndFillData_thread(void** ptr, int size) {
  int sizeBytes = size * sizeof(int);
  void* srcDevMem = nullptr;
  HIP_CHECK_THREAD(hipMalloc(&srcDevMem, sizeBytes));
  REQUIRE_THREAD(srcDevMem != nullptr);

  int* srcHostMem = nullptr;
  srcHostMem = reinterpret_cast<int*>(malloc(sizeBytes));
  REQUIRE_THREAD(srcHostMem != nullptr);
  for (int i = 0; i < size; i++) {
    srcHostMem[i] = i;
  }

  HIP_CHECK_THREAD(hipMemcpy(srcDevMem, srcHostMem, sizeBytes, hipMemcpyHostToDevice));

  free(srcHostMem);
  *ptr = srcDevMem;
}

/**
 * Helper function to create a virtual memory, fills the data and
 * returns a devie pointer
 */
hipDeviceptr_t createVirtualMemoryAndFillData(int size, int* reservedAddrSize, int device = 0) {
  size_t granularity = GetGranularity(device);
  if (granularity <= 0) {
    return 0;
  }

  std::vector<int> srcHostMem(size, 0);
  for (int i = 0; i < size; i++) {
    srcHostMem[i] = i;
  }

  size_t size_mem = ((granularity + (size * sizeof(int)) - 1) / granularity) * granularity;
  hipDeviceptr_t ptrA;
  HIP_CHECK(hipMemAddressReserve(reinterpret_cast<void**>(&ptrA), size_mem, granularity, 0, 0));
  REQUIRE(reinterpret_cast<void*>(ptrA) != nullptr);

  hipMemGenericAllocationHandle_t handle = GetPhysicalMemory(device, size_mem);

  HIP_CHECK(hipMemMap(reinterpret_cast<void*>(ptrA), size_mem, 0, handle, 0));

  hipMemAccessDesc accessDesc = {};
  accessDesc.location.type = hipMemLocationTypeDevice;
  accessDesc.location.id = device;
  accessDesc.flags = hipMemAccessFlagsProtReadWrite;
  HIP_CHECK(hipMemSetAccess(reinterpret_cast<void*>(ptrA), size_mem, &accessDesc, 1));

  HIP_CHECK(hipMemcpy(reinterpret_cast<void*>(ptrA), srcHostMem.data(), size * sizeof(int), hipMemcpyHostToDevice));

  *reservedAddrSize = size_mem;
  return ptrA;
}

// thread safe version of the function
void createVirtualMemoryAndFillData_thread(hipDeviceptr_t* ptr, int size, int* reservedAddrSize,
                                           int device = 0) {
  size_t granularity = 0;
  hipMemAllocationProp prop{};
  prop.type = hipMemAllocationTypePinned;
  prop.location.type = hipMemLocationTypeDevice;
  prop.location.id = device;
  HIP_CHECK_THREAD(
      hipMemGetAllocationGranularity(&granularity, &prop, hipMemAllocationGranularityMinimum));
  REQUIRE_THREAD(granularity > 0);

  std::vector<int> srcHostMem(size, 0);
  for (int i = 0; i < size; i++) {
    srcHostMem[i] = i;
  }

  size_t size_mem = ((granularity + (size * sizeof(int)) - 1) / granularity) * granularity;
  hipDeviceptr_t ptrA;
  HIP_CHECK_THREAD(
      hipMemAddressReserve(reinterpret_cast<void**>(&ptrA), size_mem, granularity, 0, 0));
  REQUIRE_THREAD(reinterpret_cast<void*>(ptrA) != nullptr);

  hipMemGenericAllocationHandle_t handle;
  memset(&prop, 0, sizeof(prop));
  prop.type = hipMemAllocationTypePinned;
  prop.location.type = hipMemLocationTypeDevice;
  prop.location.id = device;
  HIP_CHECK_THREAD(hipMemCreate(&handle, size_mem, &prop, 0));
  RegisterHandle(handle);

  HIP_CHECK_THREAD(hipMemMap(reinterpret_cast<void*>(ptrA), size_mem, 0, handle, 0));

  hipMemAccessDesc accessDesc = {};
  accessDesc.location.type = hipMemLocationTypeDevice;
  accessDesc.location.id = device;
  accessDesc.flags = hipMemAccessFlagsProtReadWrite;
  HIP_CHECK_THREAD(hipMemSetAccess(reinterpret_cast<void*>(ptrA), size_mem, &accessDesc, 1));

  HIP_CHECK_THREAD(hipMemcpy(reinterpret_cast<void*>(ptrA), srcHostMem.data(), size * sizeof(int),
                             hipMemcpyHostToDevice));

  *reservedAddrSize = size_mem;
  *ptr = ptrA;
}

/**
 * Helper function to validate the handle from hipMemGetHandleForAddressRange
 * by extracting the data from the handle
 */
bool validateHandle(int handle, int size, int device = 0) {
  hipMemGenericAllocationHandle_t imported_handle;
  HIP_CHECK(hipMemImportFromShareableHandle(&imported_handle,
            reinterpret_cast<void*>(static_cast<uintptr_t>(handle)),
            hipMemHandleTypePosixFileDescriptor));

  size_t granularity = GetGranularity(device);
  if (granularity <= 0) {
    return false;
  }
  int sizeBytes = size * sizeof(int);
  size_t sizeMem = ((granularity + sizeBytes - 1) / granularity) * granularity;

  void* dstDevMem = nullptr;
  HIP_CHECK(hipMemAddressReserve(&dstDevMem, sizeMem, granularity, 0, 0));
  REQUIRE(dstDevMem != nullptr);
  HIP_CHECK(hipMemMap(dstDevMem, sizeMem, 0, imported_handle, 0));

  hipMemAccessDesc accessDesc = {};
  accessDesc.location.type = hipMemLocationTypeDevice;
  accessDesc.location.id = device;
  accessDesc.flags = hipMemAccessFlagsProtReadWrite;
  HIP_CHECK(hipMemSetAccess(dstDevMem, sizeMem, &accessDesc, 1));

  HIP_CHECK(hipDeviceSynchronize());

  int* dstHostMem = reinterpret_cast<int*>(malloc(sizeBytes));
  HIP_CHECK(hipMemcpy(dstHostMem, dstDevMem, sizeBytes, hipMemcpyDeviceToHost));

  for (int i = 0; i < size; i++) {
    if (dstHostMem[i] != i) {
      std::cout << "Mismatch at " << i << " : " << dstHostMem[i] << std::endl;
      return false;
    }
  }

  hipLaunchKernelGGL(squareKernel, dim3(size / THREADS_PER_BLOCK), dim3(THREADS_PER_BLOCK), 0, 0,
                     static_cast<int*>(dstDevMem));
  HIP_CHECK(hipDeviceSynchronize());
  HIP_CHECK(hipMemcpy(dstHostMem, dstDevMem, sizeBytes, hipMemcpyDeviceToHost));

  for (int i = 0; i < size; i++) {
    if (dstHostMem[i] != (i * i)) {
      std::cout << "Mismatch at " << i << " : " << dstHostMem[i] << std::endl;
      return false;
    }
  }

  HIP_CHECK(hipMemUnmap(dstDevMem, sizeMem));
  HIP_CHECK(hipMemAddressFree(dstDevMem, sizeMem));
  HIP_CHECK(hipMemRelease(imported_handle));
  free(dstHostMem);
  return true;
}

/**
 * Test Description
 * ------------------------
 *  - This testcase checks following scenario,
 *  - 1) Create the device memory
 *  - 2) Get handle from hipMemGetHandleForAddressRange
 *  - 3) Validate the handle by doing Read and Write operations
 * Test source
 * ------------------------
 *  - unit/virtualMemoryManagement/hipMemGetHandleForAddressRange.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 7.0
 */
HIP_TEST_CASE(Unit_hipMemGetHandleForAddressRange_DeviceMemory) {
  constexpr int size = 1024;
  constexpr int sizeBytes = size * sizeof(int);
  CTX_CREATE();

  hipDevice_t device;
  constexpr int kDeviceId = 0;
  HIP_CHECK(hipDeviceGet(&device, kDeviceId));
  checkDmaBufSupported(device);
  checkVMMSupported(device);

  void* srcDevMem = createDeviceMemoryAndFillData(size);
  REQUIRE(srcDevMem != nullptr);

  int handle = -1;
  HIP_CHECK(hipMemGetHandleForAddressRange(&handle, reinterpret_cast<hipDeviceptr_t>(srcDevMem), sizeBytes,
                                           hipMemRangeHandleTypeDmaBufFd, 0));
  REQUIRE(handle > 0);

  REQUIRE(validateHandle(handle, size) == true);

  HIP_CHECK(hipFree(srcDevMem));
  CTX_DESTROY();
}

/**
 * Test Description
 * ------------------------
 *  - This testcase checks the hipMemRangeFlagDmaBufMappingTypePcie flag,
 *  - 1) Create the device memory
 *  - 2) Get a DMA-BUF handle requesting the PCIe BAR1 mapping via
 *       hipMemRangeFlagDmaBufMappingTypePcie
 *  - 3) Validate the handle by doing Read and Write operations
 * Test source
 * ------------------------
 *  - unit/virtualMemoryManagement/hipMemGetHandleForAddressRange.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 7.0
 */
HIP_TEST_CASE(Unit_hipMemGetHandleForAddressRange_DeviceMemory_PcieFlag) {
  constexpr int size = 1024;
  constexpr int sizeBytes = size * sizeof(int);
  CTX_CREATE();

  hipDevice_t device;
  constexpr int kDeviceId = 0;
  HIP_CHECK(hipDeviceGet(&device, kDeviceId));
  checkDmaBufSupported(device);
  checkVMMSupported(device);

  void* srcDevMem = createDeviceMemoryAndFillData(size);
  REQUIRE(srcDevMem != nullptr);

  int handle = -1;
  const hipError_t status = hipMemGetHandleForAddressRange(
      &handle, reinterpret_cast<hipDeviceptr_t>(srcDevMem), sizeBytes,
      hipMemRangeHandleTypeDmaBufFd, hipMemRangeFlagDmaBufMappingTypePcie);

  if (status == hipSuccess) {
    REQUIRE(handle > 0);
    REQUIRE(validateHandle(handle, size) == true);
  }

  HIP_CHECK(hipFree(srcDevMem));
  CTX_DESTROY();
  
  if (status == hipErrorNotSupported) {
    HIP_SKIP_TEST("DMA-BUF PCIe mapping type not supported on this device.");
  }
  HIP_CHECK(status);
}

/**
 * Test Description
 * ------------------------
 *  - This testcase checks following scenario
 *  - 1) Create the Virtual memory
 *  - 2) Get handle from hipMemGetHandleForAddressRange
 *  - 3) Validate the handle by doing Read and Write operations
 * Test source
 * ------------------------
 *  - unit/virtualMemoryManagement/hipMemGetHandleForAddressRange.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 7.0
 */
HIP_TEST_CASE(Unit_hipMemGetHandleForAddressRange_VM) {
  CTX_CREATE();
  hipDevice_t device;
  constexpr int kDeviceId = 0;
  HIP_CHECK(hipDeviceGet(&device, kDeviceId));
  checkDmaBufSupported(device);
  checkVMMSupported(device);

  constexpr int size = 1024;
  constexpr int sizeBytes = size * sizeof(int);

  hipDeviceptr_t ptrA;
  int reservedAddrSize;
  ptrA = createVirtualMemoryAndFillData(size, &reservedAddrSize);
  REQUIRE(reinterpret_cast<void*>(ptrA) != nullptr);

  int handle = -1;
  HIP_CHECK(
      hipMemGetHandleForAddressRange(&handle, ptrA, sizeBytes, hipMemRangeHandleTypeDmaBufFd, 0));
  REQUIRE(handle > 0);

  REQUIRE(validateHandle(handle, size) == true);

  HIP_CHECK(hipMemUnmap(reinterpret_cast<void*>(ptrA), reservedAddrSize));
  HIP_CHECK(hipMemAddressFree(reinterpret_cast<void*>(ptrA), reservedAddrSize));
  CTX_DESTROY();
  ReleaseMemHandles();
}

/**
 * Test Description
 * ------------------------
 *  - This testcase checks the hipMemRangeFlagDmaBufMappingTypePcie flag,
 *  - 1) Create the Virtual memory
 *  - 2) Get a DMA-BUF handle requesting the PCIe BAR1 mapping via
 *       hipMemRangeFlagDmaBufMappingTypePcie
 *  - 3) Validate the handle by doing Read and Write operations
 * Test source
 * ------------------------
 *  - unit/virtualMemoryManagement/hipMemGetHandleForAddressRange.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 7.0
 */
HIP_TEST_CASE(Unit_hipMemGetHandleForAddressRange_VM_PcieFlag) {
  CTX_CREATE();
  hipDevice_t device;
  constexpr int kDeviceId = 0;
  HIP_CHECK(hipDeviceGet(&device, kDeviceId));
  checkDmaBufSupported(device);
  checkVMMSupported(device);

  constexpr int size = 1024;
  constexpr int sizeBytes = size * sizeof(int);

  hipDeviceptr_t ptrA;
  int reservedAddrSize;
  ptrA = createVirtualMemoryAndFillData(size, &reservedAddrSize);
  REQUIRE(reinterpret_cast<void*>(ptrA) != nullptr);

  int handle = -1;
  const hipError_t status = hipMemGetHandleForAddressRange(
      &handle, ptrA, sizeBytes, hipMemRangeHandleTypeDmaBufFd, hipMemRangeFlagDmaBufMappingTypePcie);

  if (status == hipSuccess) {
    REQUIRE(handle > 0);
    REQUIRE(validateHandle(handle, size) == true);
  }

  HIP_CHECK(hipMemUnmap(reinterpret_cast<void*>(ptrA), reservedAddrSize));
  HIP_CHECK(hipMemAddressFree(reinterpret_cast<void*>(ptrA), reservedAddrSize));
  CTX_DESTROY();
  ReleaseMemHandles();
  
  if (status == hipErrorNotSupported) {
    HIP_SKIP_TEST("DMA-BUF PCIe mapping type not supported on this device.");
  }
  HIP_CHECK(status);
}

/**
 * Test Description
 * ------------------------
 *  - This testcase checks following scenario
 *  - 1) Create the Device memory in a device
 *  - 2) Get handle from hipMemGetHandleForAddressRange in same device
 *  - 3) Using the handle do Read and Write operations in another device
 * Test source
 * ------------------------
 *  - unit/virtualMemoryManagement/hipMemGetHandleForAddressRange.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 7.0
 */
HIP_TEST_CASE(Unit_hipMemGetHandleForAddressRange_DeviceMemory_InAnotherDevice) {
  CTX_CREATE();
  int deviceCount = 0;
  HIP_CHECK(hipGetDeviceCount(&deviceCount));
  if (deviceCount < 2) {
    HIP_SKIP_TEST(HipTest::SkipReason::kFewerThanTwoGpus);
  }

  constexpr int srcDeviceId = 0;
  constexpr int dstDeviceId = 1;

  constexpr int size = 1024;
  constexpr int sizeBytes = size * sizeof(int);

  HIP_CHECK(hipSetDevice(srcDeviceId));
  hipDevice_t device;
  HIP_CHECK(hipDeviceGet(&device, srcDeviceId));
  checkDmaBufSupported(device);
  checkVMMSupported(device);

  void* srcDevMem = nullptr;
  srcDevMem = createDeviceMemoryAndFillData(size);
  REQUIRE(srcDevMem != nullptr);

  int handle = -1;
  HIP_CHECK(hipMemGetHandleForAddressRange(&handle, reinterpret_cast<hipDeviceptr_t>(srcDevMem), sizeBytes,
                                           hipMemRangeHandleTypeDmaBufFd, 0));
  REQUIRE(handle > 0);

  HIP_CHECK(hipSetDevice(dstDeviceId));

  HIP_CHECK(hipDeviceGet(&device, dstDeviceId));
  checkVMMSupported(device);
  REQUIRE(validateHandle(handle, size, dstDeviceId) == true);

  HIP_CHECK(hipFree(srcDevMem));
  HIP_CHECK(hipDeviceReset());
  CTX_DESTROY();
}

/**
 * Test Description
 * ------------------------
 *  - This testcase checks following scenario,
 *  - 1) Create the Virtual memory in a device
 *  - 2) Get handle from hipMemGetHandleForAddressRange in same device
 *  - 3) Using the handle do Read and Write operations in another device
 * Test source
 * ------------------------
 *  - unit/virtualMemoryManagement/hipMemGetHandleForAddressRange.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 7.0
 */
HIP_TEST_CASE(Unit_hipMemGetHandleForAddressRange_VM_InAnotherDevice) {
  CTX_CREATE();
  int deviceCount = 0;
  HIP_CHECK(hipGetDeviceCount(&deviceCount));
  if (deviceCount < 2) {
    HIP_SKIP_TEST(HipTest::SkipReason::kFewerThanTwoGpus);
  }

  constexpr int srcDeviceId = 0;
  constexpr int dstDeviceId = 1;

  HIP_CHECK(hipSetDevice(srcDeviceId));
  hipDevice_t device;
  HIP_CHECK(hipDeviceGet(&device, srcDeviceId));
  checkDmaBufSupported(device);
  checkVMMSupported(device);

  constexpr int kNumElemsSize = 1024;
  constexpr int size = 1024;
  constexpr int sizeBytes = kNumElemsSize * sizeof(int);

  hipDeviceptr_t ptrA;
  int reservedAddrSize;
  ptrA = createVirtualMemoryAndFillData(size, &reservedAddrSize);
  REQUIRE(reinterpret_cast<void*>(ptrA) != nullptr);

  int handle = 0;
  HIP_CHECK(
      hipMemGetHandleForAddressRange(&handle, ptrA, sizeBytes, hipMemRangeHandleTypeDmaBufFd, 0));
  REQUIRE(handle > 0);

  HIP_CHECK(hipSetDevice(dstDeviceId));

  HIP_CHECK(hipDeviceGet(&device, dstDeviceId));
  checkVMMSupported(device);

  REQUIRE(validateHandle(handle, size, dstDeviceId) == true);

  HIP_CHECK(hipMemUnmap(reinterpret_cast<void*>(ptrA), reservedAddrSize));
  HIP_CHECK(hipMemAddressFree(reinterpret_cast<void*>(ptrA), reservedAddrSize));

  HIP_CHECK(hipDeviceReset());
  CTX_DESTROY();
  ReleaseMemHandles();
}

#if __linux__
/**
 * Test Description
 * ------------------------
 *  - This testcase checks following scenario,
 *  - 1) Create the Device memory in Parent Process
 *  - 2) Get handle from hipMemGetHandleForAddressRange in Parent Process
 *  - 3) Share the handle to child process
 *  - 3) Do Read and Write operations Child process
 * Test source
 * ------------------------
 *  - unit/virtualMemoryManagement/hipMemGetHandleForAddressRange.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 7.0
 */
HIP_TEST_CASE(Unit_hipMemGetHandleForAddressRange_MulProc_Socket_DeviceMem) {
  int fd[2], fdSig[2];
  REQUIRE(pipe(fd) == 0);
  REQUIRE(pipe(fdSig) == 0);
  std::string socketName =
    ipcSocketCom<>::generateIPCObjPrefix(Catch::getResultCapture().getCurrentTestName());

  auto pid = fork();
  REQUIRE(pid >= 0);

  if (pid == 0) {  // child
    // A failing assertion throws a Catch exception, in that case we want to exit immediately and
    // let the parent clean up instead of us, so we use _exit()
    try {
      REQUIRE(close(fd[1]) == 0);
      REQUIRE(close(fdSig[0]) == 0);
      CTX_CREATE();

      // Wait for parent process to create the socket.
      int size_mem = 0;
      REQUIRE(read(fd[0], &size_mem, sizeof(int)) >= 0);
      // Open Socket as client
      ipcSocketCom<hipShareableHdl> sockObj(false, socketName);
      REQUIRE(sockObj.initialize());
      hipShareableHdl  shHandle;
      // Signal Parent process that Child is ready to receive msg
      int sig = 0;
      REQUIRE(write(fdSig[1], &sig, sizeof(int)) >= 0);

      // receive message from parent provess
      checkSysCallErrors(sockObj.recvShareableHdl(&shHandle));
      hipMemGenericAllocationHandle_t imported_handle;
      // import the sareable handle
      HIP_CHECK(hipMemImportFromShareableHandle(&imported_handle,
                reinterpret_cast<void*>(static_cast<uintptr_t>(shHandle)),
                hipMemHandleTypePosixFileDescriptor));

      hipDevice_t device;
      HIP_CHECK(hipDeviceGet(&device, 0));
      checkVMMSupported(device);

      HIP_CHECK(hipDeviceSynchronize());

      // Validate the handle
      REQUIRE(validateHandle(shHandle, size_mem / sizeof(int)));
      CTX_DESTROY();

      checkSysCallErrors(sockObj.closeThisSock());
      REQUIRE(close(fd[0]) == 0);
      REQUIRE(close(fdSig[1]) == 0);
      exit(0);
    } catch (...) {
      std::fprintf(stderr, "child: an assertion or HIP call failed, see the output above\n");
      _exit(1);
    }
  } else {  // parent
    REQUIRE(close(fd[0]) == 0);
    REQUIRE(close(fdSig[1]) == 0);

    CTX_CREATE();
    constexpr int size = 1024;
    constexpr int sizeBytes = size * sizeof(int);

    hipDevice_t device;
    HIP_CHECK(hipDeviceGet(&device, 0));
    checkDmaBufSupported(device);
    checkVMMSupported(device);

    void* srcDevMem = nullptr;
    srcDevMem = createDeviceMemoryAndFillData(size);
    REQUIRE(srcDevMem != nullptr);

    int handle = -1;
    HIP_CHECK(hipMemGetHandleForAddressRange(&handle, reinterpret_cast<hipDeviceptr_t>(srcDevMem), sizeBytes,
                                             hipMemRangeHandleTypeDmaBufFd, 0));

    int size_mem = sizeBytes;
    // Create the socket for communication as Server
    ipcSocketCom<hipShareableHdl> sockObj(true, socketName);
    REQUIRE(sockObj.initialize());
    // Signal child process that socket is ready
    REQUIRE(write(fd[1], &size_mem, sizeof(int)) >= 0);
    // Wait for the child process to receive msg
    int sig = 0;
    REQUIRE(read(fdSig[0], &sig, sizeof(int)) >= 0);
    checkSysCallErrors(sockObj.sendShareableHdl(handle, pid));
    // Wait for child process to exit.
    int status;
    REQUIRE(wait(&status) >= 0);
    REQUIRE(WIFEXITED(status));
    REQUIRE(WEXITSTATUS(status) == 0);
    CTX_DESTROY();
    // Free all resources
    checkSysCallErrors(sockObj.closeThisSock());
    // HIP_CHECK(hipMemRelease(handle));
    REQUIRE(close(fd[1]) == 0);
    REQUIRE(close(fdSig[0]) == 0);
  }
}

/**
 * Test Description
 * ------------------------
 *  - This testcase checks following scenario
 *  - 1) Create the Virtual memory in Parent Process
 *  - 2) Get handle from hipMemGetHandleForAddressRange in Parent Process
 *  - 3) Share the handle to child process
 *  - 3) Do Read and Write operations Child process
 * Test source
 * ------------------------
 *  - unit/virtualMemoryManagement/hipMemGetHandleForAddressRange.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 7.0
 */
HIP_TEST_CASE(Unit_hipMemGetHandleForAddressRange_MulProc_Socket_VM) {
  int fd[2], fdSig[2];
  REQUIRE(pipe(fd) == 0);
  REQUIRE(pipe(fdSig) == 0);
  std::string socketName =
    ipcSocketCom<>::generateIPCObjPrefix(Catch::getResultCapture().getCurrentTestName());

  auto pid = fork();
  REQUIRE(pid >= 0);

  if (pid == 0) {  // child
    // A failing assertion throws a Catch exception, which would otherwise make the forked child
    // go on running the remaining test cases. Report it and leave with a failure status instead.
    try {
      REQUIRE(close(fd[1]) == 0);
      REQUIRE(close(fdSig[0]) == 0);
      CTX_CREATE();
      // Wait for parent process to create the socket.
      int size_mem = 0;
      REQUIRE(read(fd[0], &size_mem, sizeof(int)) >= 0);
      // Open Socket as client
      ipcSocketCom<hipShareableHdl> sockObj(false, socketName);
      REQUIRE(sockObj.initialize());
      hipShareableHdl shHandle;
      // Signal Parent process that Child is ready to receive msg
      int sig = 0;
      REQUIRE(write(fdSig[1], &sig, sizeof(int)) >= 0);
      // receive message from parent provess
      checkSysCallErrors(sockObj.recvShareableHdl(&shHandle));
      hipMemGenericAllocationHandle_t imported_handle;
      // import the sareable handle
      HIP_CHECK(hipMemImportFromShareableHandle(&imported_handle,
                reinterpret_cast<void*>(static_cast<uintptr_t>(shHandle)),
                hipMemHandleTypePosixFileDescriptor));
      hipDevice_t device;
      HIP_CHECK(hipDeviceGet(&device, 0));
      checkVMMSupported(device);

      // Validate handle
      REQUIRE(validateHandle(shHandle, size_mem / sizeof(int)));
      CTX_DESTROY();

      checkSysCallErrors(sockObj.closeThisSock());
      REQUIRE(close(fd[0]) == 0);
      REQUIRE(close(fdSig[1]) == 0);
      exit(0);
    } catch (...) {
      std::fprintf(stderr, "child: an assertion or HIP call failed, see the output above\n");
      _exit(1);
    }
  } else {  // parent
    REQUIRE(close(fd[0]) == 0);
    REQUIRE(close(fdSig[1]) == 0);
    CTX_CREATE();

    constexpr int N = 1024;
    int buffer_size = N * sizeof(int);

    hipDevice_t device;
    HIP_CHECK(hipDeviceGet(&device, 0));
    checkDmaBufSupported(device);
    checkVMMSupported(device);

    hipDeviceptr_t ptrA;
    int reservedAddrSize;
    ptrA = createVirtualMemoryAndFillData(N, &reservedAddrSize);
    REQUIRE(reinterpret_cast<void*>(ptrA) != nullptr);

    int handle = -1;
    HIP_CHECK(hipMemGetHandleForAddressRange(&handle, ptrA, buffer_size,
                                             hipMemRangeHandleTypeDmaBufFd, 0));
    REQUIRE(handle > 0);

    // Create the socket for communication as Server
    ipcSocketCom<hipShareableHdl> sockObj(true, socketName);
    REQUIRE(sockObj.initialize());
    int size_mem = buffer_size;
    // Signal child process that socket is ready
    REQUIRE(write(fd[1], &size_mem, sizeof(int)) >= 0);
    // Wait for the child process to receive msg
    int sig = 0;
    REQUIRE(read(fdSig[0], &sig, sizeof(int)) >= 0);
    checkSysCallErrors(sockObj.sendShareableHdl(handle, pid));
    // Wait for child process to exit.
    int status;
    REQUIRE(wait(&status) >= 0);
    REQUIRE(WIFEXITED(status));
    REQUIRE(WEXITSTATUS(status) == 0);
    // Free all resources
    checkSysCallErrors(sockObj.closeThisSock());
    // HIP_CHECK(hipMemRelease(handle));
    REQUIRE(close(fd[1]) == 0);
    REQUIRE(close(fdSig[0]) == 0);

    HIP_CHECK(hipMemUnmap(reinterpret_cast<void*>(ptrA), reservedAddrSize));
    HIP_CHECK(hipMemAddressFree(reinterpret_cast<void*>(ptrA), reservedAddrSize));
    CTX_DESTROY();
    ReleaseMemHandles();
  }
}

#endif

/*
 * Helper function to create the Device Memory and get handle
 */
void launchForDevMem() {
  constexpr int size = 1024;
  constexpr int sizeBytes = size * sizeof(int);
  void* srcDevMem{};
  createDeviceMemoryAndFillData_thread(&srcDevMem, size);

  int handle = -1;
  HIP_CHECK_THREAD(hipMemGetHandleForAddressRange(&handle,
                                                  reinterpret_cast<hipDeviceptr_t>(srcDevMem),
                                                  sizeBytes, hipMemRangeHandleTypeDmaBufFd, 0));
  REQUIRE_THREAD(handle > 0);
  HIP_CHECK_THREAD(hipFree(srcDevMem));
}

/*
 * Helper function to create the Virtual Memory and get handle
 */
void launchForVM() {
  constexpr int size = 1024;
  constexpr int sizeBytes = size * sizeof(int);

  hipDeviceptr_t ptrA;
  int reservedAddrSize;
  createVirtualMemoryAndFillData_thread(&ptrA, size, &reservedAddrSize);
  REQUIRE_THREAD(reinterpret_cast<void*>(ptrA) != nullptr);

  int handle = -1;
  HIP_CHECK_THREAD(
      hipMemGetHandleForAddressRange(&handle, ptrA, sizeBytes, hipMemRangeHandleTypeDmaBufFd, 0));
  REQUIRE_THREAD(handle > 0);

  HIP_CHECK_THREAD(hipMemUnmap(reinterpret_cast<void*>(ptrA), reservedAddrSize));
  HIP_CHECK_THREAD(hipMemAddressFree(reinterpret_cast<void*>(ptrA), reservedAddrSize));
}

/**
 * Test Description
 * ------------------------
 *  - This testcase checks following behaviour of
 *  - hipMemGetHandleForAddressRange in the Multi threaded
 *  - scenario with both Device Memory and the Virtual Memory
 * Test source
 * ------------------------
 *  - unit/virtualMemoryManagement/hipMemGetHandleForAddressRange.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 7.0
 */
HIP_TEST_CASE(Unit_hipMemGetHandleForAddressRange_MultipleThreads) {
  hipDevice_t device;
  constexpr int kDeviceId = 0;
  HIP_CHECK(hipDeviceGet(&device, kDeviceId));
  checkDmaBufSupported(device);
  checkVMMSupported(device);

  const unsigned int threadsSupported = std::thread::hardware_concurrency();
  const int numberOfThreads = (threadsSupported >= 10) ? 10 : threadsSupported;

  std::vector<std::thread> threads;

  SECTION("For DeviceMemory") {
    for (int t = 0; t < numberOfThreads; t++) {
      threads.push_back(std::thread(launchForDevMem));
    }
  }

  SECTION("For VM") {
    for (int t = 0; t < numberOfThreads; t++) {
      threads.push_back(std::thread(launchForVM));
    }
  }

  for (int t = 0; (t < numberOfThreads) && (t < threads.size()); t++) {
    threads[t].join();
  }

  ReleaseMemHandles();

  HIP_CHECK_THREAD_FINALIZE();
}

/**
 * Test Description
 * ------------------------
 *  - This testcase checks following scenario
 *  - 1) Create the device memory of 5 integers
 *  - 2) Get handle from hipMemGetHandleForAddressRange for all offsets (0-4)
 *  - 3) Check the handle is valid or not
 * Test source
 * ------------------------
 *  - unit/virtualMemoryManagement/hipMemGetHandleForAddressRange.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 7.0
 */
HIP_TEST_CASE(Unit_hipMemGetHandleForAddressRange_DifferentOffsets) {
  hipDevice_t device;
  constexpr int kDeviceId = 0;
  HIP_CHECK(hipDeviceGet(&device, kDeviceId));
  checkDmaBufSupported(device);

  int handle;
  int size = 5;
  int sizeBytes = size * sizeof(int);
  int* dptr = nullptr;
  HIP_CHECK(hipMalloc(&dptr, sizeBytes));
  REQUIRE(dptr != nullptr);

  for (int i = 0; i < size; i++) {
    handle = -1;
    HIP_CHECK(hipMemGetHandleForAddressRange(&handle, reinterpret_cast<hipDeviceptr_t>(dptr + i), sizeBytes - (i * sizeof(int)),
                                             hipMemRangeHandleTypeDmaBufFd, 0));
    REQUIRE(handle > 0);
  }

  HIP_CHECK(hipFree(dptr));
}

/**
 * Test Description
 * ------------------------
 *  - Regression test for a leak in hipMemGetHandleForAddressRange(): exporting a DMA-BUF
 *  - handle for a VMM address range retained an internal HSA allocation reference that was
 *  - never released. Closing the returned fd, unmapping the address, and releasing the
 *  - hipMemCreate() handle therefore did not reclaim the physical allocation.
 *  - This test creates one VMM allocation, exports and closes its DMA-BUF handle, releases
 *  - the allocation, and checks via hipMemGetInfo() that the memory is actually reclaimed.
 * Test source
 * ------------------------
 *  - unit/virtualMemoryManagement/hipMemGetHandleForAddressRange.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 7.0
 */
HIP_TEST_CASE(Unit_hipMemGetHandleForAddressRange_NoLeakOnRelease) {
  hipDevice_t device;
  constexpr int kDeviceId = 0;
  HIP_CHECK(hipDeviceGet(&device, kDeviceId));
  checkDmaBufSupported(device);
  checkVMMSupported(device);

  size_t granularity = GetGranularity(kDeviceId);
  REQUIRE(granularity > 0);

  hipMemAllocationProp prop{};
  prop.type = hipMemAllocationTypePinned;
  prop.location.type = hipMemLocationTypeDevice;
  prop.location.id = kDeviceId;

  hipMemGenericAllocationHandle_t memHandle;
  HIP_CHECK(hipMemCreate(&memHandle, granularity, &prop, 0));

  hipDeviceptr_t ptr;
  HIP_CHECK(hipMemAddressReserve(reinterpret_cast<void**>(&ptr), granularity, granularity, 0, 0));
  HIP_CHECK(hipMemMap(reinterpret_cast<void*>(ptr), granularity, 0, memHandle, 0));

  hipMemAccessDesc accessDesc{};
  accessDesc.location.type = hipMemLocationTypeDevice;
  accessDesc.location.id = kDeviceId;
  accessDesc.flags = hipMemAccessFlagsProtReadWrite;
  HIP_CHECK(hipMemSetAccess(reinterpret_cast<void*>(ptr), granularity, &accessDesc, 1));

  HIP_CHECK(hipDeviceSynchronize());
  size_t freeBefore = 0, total = 0;
  HIP_CHECK(hipMemGetInfo(&freeBefore, &total));

  int dmaBufFd = -1;
  HIP_CHECK(hipMemGetHandleForAddressRange(&dmaBufFd, ptr, granularity,
                                           hipMemRangeHandleTypeDmaBufFd, 0));
  REQUIRE(dmaBufFd > 0);
  REQUIRE(close(dmaBufFd) == 0);

  HIP_CHECK(hipMemUnmap(reinterpret_cast<void*>(ptr), granularity));
  HIP_CHECK(hipMemAddressFree(reinterpret_cast<void*>(ptr), granularity));
  HIP_CHECK(hipMemRelease(memHandle));
  HIP_CHECK(hipDeviceSynchronize());

  size_t freeAfter = 0;
  HIP_CHECK(hipMemGetInfo(&freeAfter, &total));

  // Once the fd, VA and allocation handle are all released, the physical allocation must be
  // reclaimed. Before the fix, the retained-but-never-released HSA handle kept it resident,
  // so freeAfter stayed pinned at freeBefore.
  size_t reclaimed = (freeAfter > freeBefore) ? (freeAfter - freeBefore) : 0;
  REQUIRE(reclaimed >= granularity / 2);
}

/**
 * Helper: exports a dma-buf for [ptr, ptr+bytes), queries HIP_POINTER_ATTRIBUTE_AMD_DMABUF_OFFSET,
 * imports the fd, maps the whole dma-buf and reads bytes at the reported offset.
 */
static void ReadThroughDmaBuf(void* ptr, size_t bytes, std::vector<int>& out,
                              uint64_t* offset_out = nullptr) {
  int fd = -1;
  HIP_CHECK(hipMemGetHandleForAddressRange(&fd, reinterpret_cast<hipDeviceptr_t>(ptr), bytes,
                                           hipMemRangeHandleTypeDmaBufFd, 0));
  REQUIRE(fd > 0);
  uint64_t offset = ~0ull;
  HIP_CHECK(hipPointerGetAttribute(&offset, HIP_POINTER_ATTRIBUTE_AMD_DMABUF_OFFSET,
                                   reinterpret_cast<hipDeviceptr_t>(ptr)));
  const off_t dmabuf_size = lseek(fd, 0, SEEK_END);
  REQUIRE(dmabuf_size > 0);
  REQUIRE(offset + bytes <= static_cast<uint64_t>(dmabuf_size));
  if (offset_out != nullptr) *offset_out = offset;

  hipMemGenericAllocationHandle_t imported;
  HIP_CHECK(hipMemImportFromShareableHandle(&imported,
                                            reinterpret_cast<void*>(static_cast<uintptr_t>(fd)),
                                            hipMemHandleTypePosixFileDescriptor));
  const size_t granularity = GetGranularity(0);
  const size_t map_size = ((dmabuf_size + granularity - 1) / granularity) * granularity;
  void* view = nullptr;
  HIP_CHECK(hipMemAddressReserve(&view, map_size, granularity, 0, 0));
  HIP_CHECK(hipMemMap(view, map_size, 0, imported, 0));
  hipMemAccessDesc access{};
  access.location.type = hipMemLocationTypeDevice;
  access.location.id = 0;
  access.flags = hipMemAccessFlagsProtReadWrite;
  HIP_CHECK(hipMemSetAccess(view, map_size, &access, 1));

  out.resize(bytes / sizeof(int));
  HIP_CHECK(hipMemcpy(out.data(), static_cast<char*>(view) + offset, bytes, hipMemcpyDeviceToHost));

  HIP_CHECK(hipMemUnmap(view, map_size));
  HIP_CHECK(hipMemAddressFree(view, map_size));
  HIP_CHECK(hipMemRelease(imported));
  close(fd);
}

/**
 * Test Description
 * ------------------------
 *  - HIP_POINTER_ATTRIBUTE_AMD_DMABUF_OFFSET gives the offset of a pointer inside the dma-buf
 *  - hipMemGetHandleForAddressRange exports for it:
 *  - 1) Small hipMalloc allocations (may share one BO) and a pointer inside a large one
 *  - 2) Each gets its own pattern; reading the imported dma-buf at the reported offset
 *  -    must return that pattern
 * Test source
 * ------------------------
 *  - unit/virtualMemoryManagement/hipMemGetHandleForAddressRange.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 7.0
 */
HIP_TEST_CASE(Unit_hipMemGetHandleForAddressRange_AmdDmaBufOffset_DeviceMemory) {
  hipDevice_t device;
  HIP_CHECK(hipDeviceGet(&device, 0));
  checkDmaBufSupported(device);
  checkVMMSupported(device);

  constexpr size_t kSmall = 4096;
  constexpr size_t kLarge = 4 << 20;
  constexpr size_t kInterior = 1 << 20;
  std::vector<void*> ptrs;
  for (int i = 0; i < 8; i++) {
    void* p = nullptr;
    HIP_CHECK(hipMalloc(&p, kSmall));
    ptrs.push_back(p);
  }
  void* large = nullptr;
  HIP_CHECK(hipMalloc(&large, kLarge));
  HIP_CHECK(hipMemset(large, 0, kLarge));
  ptrs.push_back(static_cast<char*>(large) + kInterior);

  for (size_t i = 0; i < ptrs.size(); i++) {
    HIP_CHECK(
        hipMemsetD32(reinterpret_cast<hipDeviceptr_t>(ptrs[i]), 0x1000 + i, kSmall / sizeof(int)));
  }
  HIP_CHECK(hipDeviceSynchronize());

  for (size_t i = 0; i < ptrs.size(); i++) {
    INFO("allocation " << i);
    std::vector<int> data;
    ReadThroughDmaBuf(ptrs[i], kSmall, data);
    REQUIRE(data.front() == static_cast<int>(0x1000 + i));
    REQUIRE(data.back() == static_cast<int>(0x1000 + i));
  }

  for (int i = 0; i < 8; i++) HIP_CHECK(hipFree(ptrs[i]));
  HIP_CHECK(hipFree(large));
}

/**
 * Test Description
 * ------------------------
 *  - HIP_POINTER_ATTRIBUTE_AMD_DMABUF_OFFSET for a pointer inside a VMM mapping is the
 *  - offset inside the mapped physical handle, and the data read through it matches
 * Test source
 * ------------------------
 *  - unit/virtualMemoryManagement/hipMemGetHandleForAddressRange.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 7.0
 */
HIP_TEST_CASE(Unit_hipMemGetHandleForAddressRange_AmdDmaBufOffset_VM) {
  hipDevice_t device;
  HIP_CHECK(hipDeviceGet(&device, 0));
  checkDmaBufSupported(device);
  checkVMMSupported(device);

  const size_t granularity = GetGranularity(device);
  const size_t interior = granularity + 4096;
  const size_t size = ((interior + 4096 + granularity - 1) / granularity) * granularity;
  hipMemGenericAllocationHandle_t handle = GetPhysicalMemory(device, size);
  void* base = nullptr;
  HIP_CHECK(hipMemAddressReserve(&base, size, granularity, 0, 0));
  HIP_CHECK(hipMemMap(base, size, 0, handle, 0));
  hipMemAccessDesc access{};
  access.location.type = hipMemLocationTypeDevice;
  access.location.id = device;
  access.flags = hipMemAccessFlagsProtReadWrite;
  HIP_CHECK(hipMemSetAccess(base, size, &access, 1));

  void* ptr = static_cast<char*>(base) + interior;
  std::vector<int> pattern(4096 / sizeof(int), 0x5a5a);
  HIP_CHECK(hipMemcpy(ptr, pattern.data(), 4096, hipMemcpyHostToDevice));

  std::vector<int> data;
  uint64_t offset = 0;
  ReadThroughDmaBuf(ptr, 4096, data, &offset);
  REQUIRE(offset == interior);
  REQUIRE(data.front() == 0x5a5a);
  REQUIRE(data.back() == 0x5a5a);

  HIP_CHECK(hipMemUnmap(base, size));
  HIP_CHECK(hipMemAddressFree(base, size));
  ReleaseMemHandles();
}

/**
 * Test Description
 * ------------------------
 *  - HIP_POINTER_ATTRIBUTE_AMD_DMABUF_OFFSET for a pointer inside the second of two adjacent
 *  - VMM mappings of one reservation is the offset inside that mapping (the dma-buf covers the
 *  - second handle, mapped from its offset 0), not inside the reservation. The data read
 *  - through the dma-buf at the reported offset must be the second handle's pattern.
 * Test source
 * ------------------------
 *  - unit/virtualMemoryManagement/hipMemGetHandleForAddressRange.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 7.0
 */
HIP_TEST_CASE(Unit_hipMemGetHandleForAddressRange_AmdDmaBufOffset_VM_SecondMapping) {
  hipDevice_t device;
  HIP_CHECK(hipDeviceGet(&device, 0));
  checkDmaBufSupported(device);
  checkVMMSupported(device);

  const size_t granularity = GetGranularity(device);
  // Room for the interior pointer and the 4 KiB read behind it in each mapping
  const size_t size = ((64 << 10) + granularity - 1) / granularity * granularity;
  constexpr size_t interior = 16 << 10;
  hipMemGenericAllocationHandle_t handle0 = GetPhysicalMemory(device, size);
  hipMemGenericAllocationHandle_t handle1 = GetPhysicalMemory(device, size);
  void* base = nullptr;
  HIP_CHECK(hipMemAddressReserve(&base, 2 * size, granularity, 0, 0));
  void* second = static_cast<char*>(base) + size;
  HIP_CHECK(hipMemMap(base, size, 0, handle0, 0));
  HIP_CHECK(hipMemMap(second, size, 0, handle1, 0));
  hipMemAccessDesc access{};
  access.location.type = hipMemLocationTypeDevice;
  access.location.id = device;
  access.flags = hipMemAccessFlagsProtReadWrite;
  HIP_CHECK(hipMemSetAccess(base, 2 * size, &access, 1));

  HIP_CHECK(hipMemsetD32(reinterpret_cast<hipDeviceptr_t>(base), 0x1111, size / sizeof(int)));
  HIP_CHECK(hipMemsetD32(reinterpret_cast<hipDeviceptr_t>(second), 0x2222, size / sizeof(int)));
  HIP_CHECK(hipDeviceSynchronize());

  void* ptr = static_cast<char*>(second) + interior;
  std::vector<int> data;
  uint64_t offset = 0;
  ReadThroughDmaBuf(ptr, 4096, data, &offset);
  REQUIRE(offset == interior);
  REQUIRE(data.front() == 0x2222);
  REQUIRE(data.back() == 0x2222);

  HIP_CHECK(hipMemUnmap(second, size));
  HIP_CHECK(hipMemUnmap(base, size));
  HIP_CHECK(hipMemAddressFree(base, 2 * size));
  ReleaseMemHandles();
}

/**
 * Test Description
 * ------------------------
 *  - HIP_POINTER_ATTRIBUTE_AMD_DMABUF_OFFSET for stream-ordered allocations: the pool maps its
 *  - allocations from shared physical chunks, so the offset is the one inside the chunk the
 *  - dma-buf covers, not inside the allocation. Reading the imported dma-buf at the reported
 *  - offset must return each allocation's own pattern.
 * Test source
 * ------------------------
 *  - unit/virtualMemoryManagement/hipMemGetHandleForAddressRange.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 7.0
 */
HIP_TEST_CASE(Unit_hipMemGetHandleForAddressRange_AmdDmaBufOffset_MemPool) {
  hipDevice_t device;
  HIP_CHECK(hipDeviceGet(&device, 0));
  checkDmaBufSupported(device);
  checkVMMSupported(device);
  int pools_supported = 0;
  HIP_CHECK(hipDeviceGetAttribute(&pools_supported, hipDeviceAttributeMemoryPoolsSupported, device));
  if (!pools_supported) {
    HIP_SKIP_TEST("Memory pools are not supported");
  }

  constexpr size_t kSize = 64 << 10;
  constexpr size_t kInterior = 16 << 10;
  std::vector<void*> allocs;
  for (int i = 0; i < 4; i++) {
    void* p = nullptr;
    HIP_CHECK(hipMallocAsync(&p, kSize, nullptr));
    allocs.push_back(p);
  }
  std::vector<void*> ptrs(allocs);
  ptrs.push_back(static_cast<char*>(allocs.back()) + kInterior);
  for (size_t i = 0; i < ptrs.size(); i++) {
    HIP_CHECK(hipMemsetD32Async(reinterpret_cast<hipDeviceptr_t>(ptrs[i]), 0x2000 + i,
                                4096 / sizeof(int), nullptr));
  }
  HIP_CHECK(hipStreamSynchronize(nullptr));

  for (size_t i = 0; i < ptrs.size(); i++) {
    INFO("allocation " << i);
    std::vector<int> data;
    ReadThroughDmaBuf(ptrs[i], 4096, data);
    REQUIRE(data.front() == static_cast<int>(0x2000 + i));
    REQUIRE(data.back() == static_cast<int>(0x2000 + i));
  }

  for (void* p : allocs) HIP_CHECK(hipFreeAsync(p, nullptr));
  HIP_CHECK(hipStreamSynchronize(nullptr));
}

/**
 * Test Description
 * ------------------------
 *  - HIP_POINTER_ATTRIBUTE_AMD_DMABUF_OFFSET on host memory fails with hipErrorInvalidValue
 * Test source
 * ------------------------
 *  - unit/virtualMemoryManagement/hipMemGetHandleForAddressRange.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 7.0
 */
HIP_TEST_CASE(Unit_hipMemGetHandleForAddressRange_AmdDmaBufOffset_Negative) {
  std::vector<int> host(1024);
  uint64_t offset = 0;
  HIP_CHECK_ERROR(hipPointerGetAttribute(&offset, HIP_POINTER_ATTRIBUTE_AMD_DMABUF_OFFSET,
                                         reinterpret_cast<hipDeviceptr_t>(host.data())),
                  hipErrorInvalidValue);

  // The bulk query always succeeds and reports the default value, 0
  uint64_t bulk_offset = ~0ull;
  hipPointer_attribute attr = HIP_POINTER_ATTRIBUTE_AMD_DMABUF_OFFSET;
  void* data[] = {&bulk_offset};
  HIP_CHECK(hipDrvPointerGetAttributes(1, &attr, data,
                                       reinterpret_cast<hipDeviceptr_t>(host.data())));
  REQUIRE(bulk_offset == 0);
}
