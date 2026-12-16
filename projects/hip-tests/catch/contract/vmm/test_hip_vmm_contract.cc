/*
 * Copyright Advanced Micro Devices, Inc.
 *
 * SPDX-License-Identifier: MIT
 */

#include <array>
#include <cstddef>
#include <cstdint>

#include <hip/hip_runtime_api.h>
#include <hip_test_common.hh>
#include <contract_cleanup.hh>
#include <resource_guards.hh>

namespace {
constexpr size_t kElementCount = 128;

std::array<uint8_t, kElementCount> MakePattern(uint8_t seed) {
  std::array<uint8_t, kElementCount> pattern{};
  for (size_t i = 0; i < pattern.size(); ++i) {
    pattern[i] = static_cast<uint8_t>(seed + i);
  }
  return pattern;
}

int CurrentDevice() {
  int device = 0;
  HIP_CHECK(hipGetDevice(&device));
  return device;
}

hipMemAllocationProp DeviceAllocationProp() {
  hipMemAllocationProp prop{};
  prop.type = hipMemAllocationTypePinned;
  prop.requestedHandleTypes = hipMemHandleTypeNone;
  prop.location.type = hipMemLocationTypeDevice;
  prop.location.id = CurrentDevice();
  return prop;
}

bool VmmSupported(hipDeviceAttribute_t attribute) {
  int supported = 0;
  HIP_CHECK(hipDeviceGetAttribute(&supported, attribute, CurrentDevice()));
  return supported != 0;
}

void SkipIfVmmUnsupported() {
  if (!VmmSupported(hipDeviceAttributeVirtualMemoryManagementSupported)) {
    HIP_SKIP_TEST("HIP virtual memory management is not supported by this device/runtime path.");
  }
}

size_t AllocationGranularity(const hipMemAllocationProp& prop = DeviceAllocationProp()) {
  size_t granularity = 0;
  HIP_CHECK(hipMemGetAllocationGranularity(&granularity, &prop, hipMemAllocationGranularityMinimum));
  return granularity;
}

bool CreateAllocationHandle(hipMemGenericAllocationHandle_t* handle, size_t size) {
  const auto prop = DeviceAllocationProp();
  const hipError_t status = hipMemCreate(handle, size, &prop, 0);
  if (status == hipSuccess) {
    return true;
  }
  if (status == hipErrorNotSupported) {
    return false;
  }
  HIP_CHECK(status);
  return false;
}
}

// @asserts: hipMemGetAllocationGranularity - reports a positive minimum allocation granularity when VMM is supported
HIP_TEST_CASE(Contract_Vmm_HipMemGetAllocationGranularity_Default_ReturnsPositiveValue) {
  SkipIfVmmUnsupported();
  const size_t granularity = AllocationGranularity();

  REQUIRE(granularity > 0);
}

// @asserts: hipMemAddressReserve - reserving a virtual address range yields a non-null address that frees cleanly
HIP_TEST_CASE(Contract_Vmm_HipMemAddressReserve_Free_Succeeds) {
  SkipIfVmmUnsupported();
  hip::contract::ContractCleanup cleanup;
  const size_t size = AllocationGranularity();
  void* address = nullptr;

  HIP_CHECK(hipMemAddressReserve(&address, size, 0, nullptr, 0));
  cleanup.Add([address, size] { (void)hipMemAddressFree(address, size); });

  REQUIRE(address != nullptr);
}

// @asserts: hipMemCreate - supported allocations succeed and unsupported host locations return hipErrorNotSupported
HIP_TEST_CASE(Contract_Vmm_HipMemCreate_ReleaseAllocationHandle_SucceedsWhenSupported) {
  SkipIfVmmUnsupported();
  hip::contract::ContractCleanup cleanup;
  const size_t size = AllocationGranularity();
  hipMemGenericAllocationHandle_t handle{};

  if (!CreateAllocationHandle(&handle, size)) {
    HIP_SKIP_TEST("hipMemCreate is not supported by this device/runtime path.");
  }
  cleanup.Add([handle] { (void)hipMemRelease(handle); });

#if HT_AMD || (defined(CUDA_VERSION) && CUDA_VERSION >= CUDA_13000)
  hipMemAllocationProp host{};
  host.type = hipMemAllocationTypePinned;
  host.location.type = hipMemLocationTypeHost;
  const size_t hostSize = AllocationGranularity(host);
  REQUIRE(hostSize > 0);
  hipMemGenericAllocationHandle_t hostHandle{};
  if (VmmSupported(hipDeviceAttributeHostVirtualMemoryManagementSupported)) {
    HIP_CHECK(hipMemCreate(&hostHandle, hostSize, &host, 0));
    cleanup.Add([hostHandle] { (void)hipMemRelease(hostHandle); });
  } else {
    HIP_CHECK_ERROR(hipMemCreate(&hostHandle, hostSize, &host, 0), hipErrorNotSupported);
    consumeLastError();
  }
#endif  // HT_AMD || (defined(CUDA_VERSION) && CUDA_VERSION >= CUDA_13000)
}

// @asserts: hipMemMap - mapping a handle into a reserved address range succeeds and unmaps cleanly when supported
HIP_TEST_CASE(Contract_Vmm_HipMemMap_MapUnmap_SucceedsWhenSupported) {
  SkipIfVmmUnsupported();
  hip::contract::ContractCleanup cleanup;
  const size_t size = AllocationGranularity();
  void* address = nullptr;
  hipMemGenericAllocationHandle_t handle{};

  if (!CreateAllocationHandle(&handle, size)) {
    HIP_SKIP_TEST("hipMemCreate is not supported by this device/runtime path.");
  }
  cleanup.Add([handle] { (void)hipMemRelease(handle); });

  HIP_CHECK(hipMemAddressReserve(&address, size, 0, nullptr, 0));
  cleanup.Add([address, size] { (void)hipMemAddressFree(address, size); });

  const hipError_t map_status = hipMemMap(address, size, 0, handle, 0);
  if (map_status == hipErrorNotSupported) {
    HIP_SKIP_TEST("hipMemMap is not supported by this device/runtime path.");
  }
  HIP_CHECK(map_status);
  cleanup.Add([address, size] { (void)hipMemUnmap(address, size); });
}

// @asserts: hipMemSetAccess - unsupported host access leaves device permissions unchanged and a device grant allows a round trip
HIP_TEST_CASE(Contract_Vmm_HipMemSetAccess_Default_AllowsRoundTripWhenSupported) {
  SkipIfVmmUnsupported();
  hip::contract::ContractCleanup cleanup;
  const auto src = MakePattern(0x33);
  std::array<uint8_t, kElementCount> dst{};
  const size_t size = AllocationGranularity();
  void* address = nullptr;
  hipMemGenericAllocationHandle_t handle{};

  if (!CreateAllocationHandle(&handle, size)) {
    HIP_SKIP_TEST("hipMemCreate is not supported by this device/runtime path.");
  }
  cleanup.Add([handle] { (void)hipMemRelease(handle); });

  HIP_CHECK(hipMemAddressReserve(&address, size, 0, nullptr, 0));
  cleanup.Add([address, size] { (void)hipMemAddressFree(address, size); });

  const hipError_t map_status = hipMemMap(address, size, 0, handle, 0);
  if (map_status == hipErrorNotSupported) {
    HIP_SKIP_TEST("hipMemMap is not supported by this device/runtime path.");
  }
  HIP_CHECK(map_status);
  cleanup.Add([address, size] { (void)hipMemUnmap(address, size); });

  hipMemAccessDesc access{};
  access.location.type = hipMemLocationTypeDevice;
  access.location.id = CurrentDevice();
  access.flags = hipMemAccessFlagsProtReadWrite;
#if HT_AMD || (defined(CUDA_VERSION) && CUDA_VERSION >= CUDA_13000)
  if (!VmmSupported(hipDeviceAttributeHostVirtualMemoryManagementSupported)) {
    // A later unsupported descriptor must not leave the earlier GPU grant in effect.
    hipMemAccessDesc host{};
    host.location.type = hipMemLocationTypeHost;
    host.flags = hipMemAccessFlagsProtReadWrite;
    const std::array grants{access, host};
    HIP_CHECK_ERROR(hipMemSetAccess(address, size, grants.data(), grants.size()),
                    hipErrorNotSupported);
    consumeLastError();
    unsigned long long flags = hipMemAccessFlagsProtReadWrite;
    HIP_CHECK(hipMemGetAccess(&flags, &access.location, address));
    REQUIRE(flags == hipMemAccessFlagsProtNone);
  }
#endif  // HT_AMD || (defined(CUDA_VERSION) && CUDA_VERSION >= CUDA_13000)
  HIP_CHECK(hipMemSetAccess(address, size, &access, 1));

  HIP_CHECK(hipMemcpy(address, src.data(), src.size(), hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(dst.data(), address, dst.size(), hipMemcpyDeviceToHost));

  REQUIRE(dst == src);
}
