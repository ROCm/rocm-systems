/*
 * Copyright Advanced Micro Devices, Inc.
 *
 * SPDX-License-Identifier: MIT
 */

#include <cstddef>
#include <cstdint>

#include <hip/hip_runtime_api.h>
#include <hip_test_common.hh>
#include <contract_cleanup.hh>

namespace {
constexpr size_t kAllocationBytes = 4096;
constexpr size_t kInteriorOffset = 128;

// Converts a driver device pointer to an integer address for range comparisons.
// hipDeviceptr_t is a pointer (void*) on AMD but an integer (unsigned long long)
// on the NVIDIA backend, so a single reinterpret_cast is not portable: cast
// through the pointer/integer form each backend actually uses.
std::uintptr_t DevPtrToUint(hipDeviceptr_t p) {
#if HT_AMD
  return reinterpret_cast<std::uintptr_t>(p);
#else
  return static_cast<std::uintptr_t>(p);
#endif
}

bool IsDeviceMemoryType(hipMemoryType type) {
  return type == hipMemoryTypeDevice || type == hipMemoryTypeUnified;
}

bool IsHostMemoryType(hipMemoryType type) {
  return type == hipMemoryTypeHost || type == hipMemoryTypeUnified;
}

bool IsManagedMemoryType(hipMemoryType type) {
  return type == hipMemoryTypeManaged || type == hipMemoryTypeUnified;
}

bool ManagedMemorySupported() {
  void* ptr = nullptr;
  const hipError_t status = hipMallocManaged(&ptr, sizeof(int), hipMemAttachGlobal);
  if (status == hipSuccess) {
    HIP_CHECK(hipFree(ptr));
    return true;
  }
  if (status == hipErrorNotSupported || status == hipErrorOutOfMemory) {
    return false;
  }
  HIP_CHECK(status);
  return false;
}

void SkipIfManagedMemoryUnsupported() {
  if (!ManagedMemorySupported()) {
    HIP_SKIP_TEST("hipMallocManaged is not supported by this device/runtime path.");
  }
}

bool QueryPointerAttributeOrSkip(void* data, hipPointer_attribute attribute, hipDeviceptr_t ptr) {
  const hipError_t status = hipPointerGetAttribute(data, attribute, ptr);
  if (status == hipErrorNotSupported) {
    return false;
  }
  HIP_CHECK(status);
  return true;
}

void SkipIfMemoryPoolsUnsupported() {
  int device = 0;
  HIP_CHECK(hipGetDevice(&device));
  int supported = 0;
  HIP_CHECK(hipDeviceGetAttribute(&supported, hipDeviceAttributeMemoryPoolsSupported, device));
  if (supported == 0) {
    HIP_SKIP_TEST(HipTest::SkipReason::kMemoryPoolUnsupported);
  }
}
}  // namespace

// @asserts: hipPointerGetAttributes - a device allocation reports device memory type, its owning device, and matching devicePointer
HIP_TEST_CASE(Contract_PointerInfo_HipPointerGetAttributes_DeviceAllocation_ReportsDeviceType) {
  hip::contract::ContractCleanup cleanup;
  int device = 0;
  HIP_CHECK(hipGetDevice(&device));

  void* data = nullptr;
  HIP_CHECK(hipMalloc(&data, kAllocationBytes));
  cleanup.Add([data] { (void)hipFree(data); });

  hipPointerAttribute_t attributes{};
  HIP_CHECK(hipPointerGetAttributes(&attributes, data));

  REQUIRE(IsDeviceMemoryType(attributes.type));
  REQUIRE(attributes.device == device);
  REQUIRE(attributes.devicePointer == data);
}

// @asserts: hipPointerGetAttributes - a pinned host allocation reports host memory type and a matching hostPointer
HIP_TEST_CASE(Contract_PointerInfo_HipPointerGetAttributes_HostAllocation_ReportsHostType) {
  hip::contract::ContractCleanup cleanup;
  void* data = nullptr;
  HIP_CHECK(hipHostMalloc(&data, kAllocationBytes, hipHostMallocDefault));
  cleanup.Add([data] { (void)hipHostFree(data); });

  hipPointerAttribute_t attributes{};
  HIP_CHECK(hipPointerGetAttributes(&attributes, data));

  REQUIRE(IsHostMemoryType(attributes.type));
  REQUIRE(attributes.hostPointer == data);
}

// @asserts: hipPointerGetAttributes - a managed allocation reports managed/unified memory type and its owning device (or managed memory is skipped)
HIP_TEST_CASE(Contract_PointerInfo_HipPointerGetAttributes_ManagedAllocation_ReportsManagedOrUnified) {
  SkipIfManagedMemoryUnsupported();
  hip::contract::ContractCleanup cleanup;

  int device = 0;
  HIP_CHECK(hipGetDevice(&device));

  void* data = nullptr;
  HIP_CHECK(hipMallocManaged(&data, kAllocationBytes, hipMemAttachGlobal));
  cleanup.Add([data] { (void)hipFree(data); });

  hipPointerAttribute_t attributes{};
  HIP_CHECK(hipPointerGetAttributes(&attributes, data));

  REQUIRE(IsManagedMemoryType(attributes.type));
  REQUIRE(attributes.device == device);
}

// @asserts: hipPointerGetAttribute - the single MEMORY_TYPE query agrees with hipPointerGetAttributes for the same device pointer (or is cleanly unsupported)
HIP_TEST_CASE(Contract_PointerInfo_HipPointerGetAttribute_MemoryType_MatchesGetAttributes) {
  hip::contract::ContractCleanup cleanup;
  void* data = nullptr;
  HIP_CHECK(hipMalloc(&data, kAllocationBytes));
  cleanup.Add([data] { (void)hipFree(data); });

  hipPointerAttribute_t attributes{};
  HIP_CHECK(hipPointerGetAttributes(&attributes, data));

  unsigned int memory_type = 0;
  if (!QueryPointerAttributeOrSkip(&memory_type, HIP_POINTER_ATTRIBUTE_MEMORY_TYPE,
                                   reinterpret_cast<hipDeviceptr_t>(data))) {
    HIP_SKIP_TEST("HIP_POINTER_ATTRIBUTE_MEMORY_TYPE query is not supported by this runtime path.");
  }

  REQUIRE(IsDeviceMemoryType(static_cast<hipMemoryType>(memory_type)));
  REQUIRE(IsDeviceMemoryType(attributes.type));
}

// @asserts: hipPointerGetAttribute - MEMPOOL_HANDLE returns the owning pool for any address in a live hipMallocFromPoolAsync allocation
HIP_TEST_CASE(Contract_PointerInfo_HipPointerGetAttribute_MempoolHandleLivePoolAllocation_ReturnsOwningPool) {
  SkipIfMemoryPoolsUnsupported();
  hip::contract::ContractCleanup cleanup;
  int device = 0;
  HIP_CHECK(hipGetDevice(&device));
  hipMemPoolProps props{};
  props.allocType = hipMemAllocationTypePinned;
  props.location.type = hipMemLocationTypeDevice;
  props.location.id = device;
  hipMemPool_t mem_pool = nullptr;
  HIP_CHECK(hipMemPoolCreate(&mem_pool, &props));
  cleanup.Add([mem_pool] { (void)hipMemPoolDestroy(mem_pool); });
  char* data = nullptr;
  HIP_CHECK(hipMallocFromPoolAsync(reinterpret_cast<void**>(&data), kAllocationBytes, mem_pool,
                                   nullptr));
  cleanup.Add([data] {
    (void)hipFreeAsync(data, nullptr);
    (void)hipStreamSynchronize(nullptr);
  });
  HIP_CHECK(hipStreamSynchronize(nullptr));

  for (size_t offset : {size_t{0}, kInteriorOffset}) {
    hipMemPool_t pool = nullptr;
    HIP_CHECK(hipPointerGetAttribute(&pool, HIP_POINTER_ATTRIBUTE_MEMPOOL_HANDLE,
                                     reinterpret_cast<hipDeviceptr_t>(data + offset)));
    REQUIRE(pool == mem_pool);
  }
}

// @asserts: hipPointerGetAttribute - MEMPOOL_HANDLE succeeds and returns nullptr for a hipMalloc allocation, which belongs to no pool
HIP_TEST_CASE(Contract_PointerInfo_HipPointerGetAttribute_MempoolHandleNonPoolAllocation_ReturnsNull) {
  hip::contract::ContractCleanup cleanup;
  void* data = nullptr;
  HIP_CHECK(hipMalloc(&data, kAllocationBytes));
  cleanup.Add([data] { (void)hipFree(data); });

  int sentinel = 0;
  hipMemPool_t pool = reinterpret_cast<hipMemPool_t>(&sentinel);
  HIP_CHECK(hipPointerGetAttribute(&pool, HIP_POINTER_ATTRIBUTE_MEMPOOL_HANDLE,
                                   reinterpret_cast<hipDeviceptr_t>(data)));
  REQUIRE(pool == nullptr);
}

// @asserts: hipPointerGetAttribute - MEMPOOL_HANDLE rejects a pool allocation after hipFreeAsync with hipErrorInvalidValue
HIP_TEST_CASE(Contract_PointerInfo_HipPointerGetAttribute_MempoolHandleFreedPoolAllocation_IsRejected) {
  SkipIfMemoryPoolsUnsupported();
  void* data = nullptr;
  HIP_CHECK(hipMallocAsync(&data, kAllocationBytes, nullptr));
  HIP_CHECK(hipFreeAsync(data, nullptr));
  HIP_CHECK(hipStreamSynchronize(nullptr));

  hipMemPool_t pool = nullptr;
  REQUIRE(hipPointerGetAttribute(&pool, HIP_POINTER_ATTRIBUTE_MEMPOOL_HANDLE,
                                 reinterpret_cast<hipDeviceptr_t>(data)) == hipErrorInvalidValue);
  (void)hipGetLastError();
}

// @asserts: hipMemGetAddressRange - an interior device pointer resolves to the allocation base and a size spanning the interior offset
HIP_TEST_CASE(Contract_PointerInfo_HipMemGetAddressRange_Default_ReturnsBaseAndSize) {
  hip::contract::ContractCleanup cleanup;
  char* data = nullptr;
  HIP_CHECK(hipMalloc(&data, kAllocationBytes));
  cleanup.Add([data] { (void)hipFree(data); });

  hipDeviceptr_t base = 0;
  size_t size = 0;
  HIP_CHECK(hipMemGetAddressRange(&base, &size,
                                  reinterpret_cast<hipDeviceptr_t>(data + kInteriorOffset)));

  REQUIRE(base == reinterpret_cast<hipDeviceptr_t>(data));
  REQUIRE(size >= kAllocationBytes);
  REQUIRE(reinterpret_cast<std::uintptr_t>(data + kInteriorOffset) <
          DevPtrToUint(base) + size);
}

// @asserts: hipMemGetInfo - reports a positive total and free memory never exceeding total
HIP_TEST_CASE(Contract_PointerInfo_HipMemGetInfo_Default_FreeNotGreaterThanTotal) {
  size_t free_bytes = 0;
  size_t total_bytes = 0;

  HIP_CHECK(hipMemGetInfo(&free_bytes, &total_bytes));

  REQUIRE(total_bytes > 0);
  REQUIRE(free_bytes <= total_bytes);
}

// @asserts: hipPointerGetAttributes - a null output attributes pointer is rejected with a defined error (AMD only; skipped on NVIDIA)
HIP_TEST_CASE(Contract_PointerInfo_HipPointerGetAttributes_NullOutput_IsRejected) {
  // BACKEND-DIFF: The null-output rejection contract is only exercised on AMD. On
  // NVIDIA hipPointerGetAttributes maps to cudaPointerGetAttributes, which does
  // not validate the output-attributes pointer and dereferences it - a null
  // output faults (SIGSEGV) instead of returning a defined error - so the
  // rejection cannot be evaluated safely there. Parity would require matching
  // null-output validation.
#if HT_AMD
  hip::contract::ContractCleanup cleanup;
  void* data = nullptr;
  HIP_CHECK(hipMalloc(&data, sizeof(int)));
  cleanup.Add([data] { (void)hipFree(data); });

  const hipError_t status = hipPointerGetAttributes(nullptr, data);
  REQUIRE(status != hipSuccess);
  (void)hipGetLastError();
#else
  HIP_SKIP_TEST("hipPointerGetAttributes does not validate the output pointer on the NVIDIA "
                "backend; the null-output rejection contract cannot be exercised safely.");
#endif
}
