/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

/**
 * @addtogroup hipMemExportToShareableHandle hipMemExportToShareableHandle
 * @{
 * @ingroup VirtualMemoryManagementTest
 * Lifetime and ownership of OS handles exported with hipMemExportToShareableHandle and imported
 * with hipMemImportFromShareableHandle, on every host OS.
 */

#include <hip_test_common.hh>
#include "hip_vmm_common.hh"

#include <cstdint>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#else
#include <dirent.h>
#include <unistd.h>
#endif

namespace {

constexpr size_t kSize = 32ull << 20;
constexpr uint32_t kPattern = 0x5a5a5a5a;

// Open OS handles (Windows) or file descriptors (Linux) in this process. Fails the test if the
// count cannot be read, so a broken query cannot pass a growth check.
size_t OpenOsHandleCount() {
#ifdef _WIN32
  DWORD count = 0;
  REQUIRE(GetProcessHandleCount(GetCurrentProcess(), &count) != 0);
  return count;
#else
  DIR* dir = opendir("/proc/self/fd");
  REQUIRE(dir != nullptr);
  size_t count = 0;
  while (readdir(dir) != nullptr) ++count;
  closedir(dir);
  return count;
#endif
}

// Closes an exported handle the way an application must. Fails if the runtime already closed it.
bool CloseOsHandle(intptr_t handle) {
#ifdef _WIN32
  return CloseHandle(reinterpret_cast<HANDLE>(handle)) != 0;
#else
  return close(static_cast<int>(handle)) == 0;
#endif
}

// A device allocation created with a shareable handle type.
struct Shareable {
  hipMemAllocationHandleType type = hipMemHandleTypeNone;
  hipMemGenericAllocationHandle_t handle{};
};

hipMemAllocationProp ShareableProp(hipMemAllocationHandleType type) {
  hipMemAllocationProp prop{};
  prop.type = hipMemAllocationTypePinned;
  prop.location.type = hipMemLocationTypeDevice;
  prop.location.id = 0;
  prop.requestedHandleTypes = type;
  return prop;
}

bool IsUnsupported(hipError_t err) {
  return err == hipErrorNotSupported || err == hipErrorInvalidValue;
}

// Returns the first shareable handle type the runtime can create and export: the POSIX file
// descriptor type, or on Windows the Win32 handle type. Returns hipMemHandleTypeNone only if every
// candidate is rejected as unsupported; any other error fails the test. Call once, before any
// loop, so a later failure (out of memory, out of handles) is a failure and not a skip.
hipMemAllocationHandleType FindShareableType() {
  std::vector<hipMemAllocationHandleType> types = {hipMemHandleTypePosixFileDescriptor};
#ifdef _WIN32
  types.push_back(hipMemHandleTypeWin32);
#endif
  for (auto type : types) {
    hipMemAllocationProp prop = ShareableProp(type);
    hipMemGenericAllocationHandle_t handle{};
    hipError_t err = hipMemCreate(&handle, kSize, &prop, 0);
    if (IsUnsupported(err)) {
      (void)hipGetLastError();
      continue;
    }
    HIP_CHECK(err);
    intptr_t os_handle = 0;
    err = hipMemExportToShareableHandle(&os_handle, handle, type, 0);
    HIP_CHECK(hipMemRelease(handle));
    if (IsUnsupported(err)) {
      (void)hipGetLastError();
      continue;
    }
    HIP_CHECK(err);
    if (type == hipMemHandleTypePosixFileDescriptor) os_handle = static_cast<int>(os_handle);
    REQUIRE(CloseOsHandle(os_handle));
    return type;
  }
  return hipMemHandleTypeNone;
}

intptr_t Export(const Shareable& s) {
  intptr_t os_handle = 0;
  HIP_CHECK(hipMemExportToShareableHandle(&os_handle, s.handle, s.type, 0));
  if (s.type == hipMemHandleTypePosixFileDescriptor) os_handle = static_cast<int>(os_handle);
  return os_handle;
}

// Creates a shareable allocation of a type FindShareableType() returned and exports it once.
// Every failure fails the test.
Shareable CreateShareable(hipMemAllocationHandleType type, intptr_t* exported) {
  Shareable s;
  s.type = type;
  hipMemAllocationProp prop = ShareableProp(type);
  HIP_CHECK(hipMemCreate(&s.handle, kSize, &prop, 0));
  *exported = Export(s);
  return s;
}

// Maps @p handle at a new VA with read/write access on device 0.
void* MapReadWrite(hipMemGenericAllocationHandle_t handle) {
  void* va = nullptr;
  HIP_CHECK(hipMemAddressReserve(&va, kSize, 0, nullptr, 0));
  HIP_CHECK(hipMemMap(va, kSize, 0, handle, 0));
  hipMemAccessDesc access{};
  access.location.type = hipMemLocationTypeDevice;
  access.location.id = 0;
  access.flags = hipMemAccessFlagsProtReadWrite;
  HIP_CHECK(hipMemSetAccess(va, kSize, &access, 1));
  return va;
}

void Unmap(void* va) {
  HIP_CHECK(hipMemUnmap(va, kSize));
  HIP_CHECK(hipMemAddressFree(va, kSize));
}

// Imports @p os_handle, reads the first word through a new mapping and releases the import.
uint32_t ImportAndRead(intptr_t os_handle, hipMemAllocationHandleType type) {
  hipMemGenericAllocationHandle_t imported{};
  HIP_CHECK(hipMemImportFromShareableHandle(&imported, reinterpret_cast<void*>(os_handle), type));
  void* va = MapReadWrite(imported);
  uint32_t value = 0;
  HIP_CHECK(hipMemcpy(&value, va, sizeof(value), hipMemcpyDeviceToHost));
  Unmap(va);
  HIP_CHECK(hipMemRelease(imported));
  return value;
}

}  // namespace

/**
 * Test Description
 * ------------------------
 *  - An exported handle keeps the memory alive after the exporter unmaps and releases its
 *    allocation: importing it afterwards sees the data written before the release, and the
 *    application can still close the handle (the runtime did not close it).
 * Test source
 * ------------------------
 *  - unit/virtualMemoryManagement/hipMemShareableHandleLifetime.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 7.14
 */
HIP_TEST_CASE(Unit_hipMemShareableHandle_ExportOutlivesRelease) {
  checkVMMSupported(0);
  HIP_CHECK(hipSetDevice(0));
  const hipMemAllocationHandleType type = FindShareableType();
  if (type == hipMemHandleTypeNone) HIP_SKIP_TEST("No exportable shareable handle type");
  intptr_t exported = 0;
  Shareable s = CreateShareable(type, &exported);

  void* va = MapReadWrite(s.handle);
  HIP_CHECK(hipMemsetD32(reinterpret_cast<hipDeviceptr_t>(va), kPattern, 1024));
  HIP_CHECK(hipDeviceSynchronize());
  Unmap(va);
  HIP_CHECK(hipMemRelease(s.handle));

  REQUIRE(ImportAndRead(exported, s.type) == kPattern);
  REQUIRE(CloseOsHandle(exported));
}

/**
 * Test Description
 * ------------------------
 *  - Every export of an allocation returns a separate handle owned by the caller: the handles
 *    differ and each can be closed independently. Repeating create, export several times, close
 *    all and release does not grow the number of open OS handles.
 * Test source
 * ------------------------
 *  - unit/virtualMemoryManagement/hipMemShareableHandleLifetime.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 7.14
 */
HIP_TEST_CASE(Unit_hipMemShareableHandle_RepeatedExportsAreIndependent) {
  checkVMMSupported(0);
  HIP_CHECK(hipSetDevice(0));
  constexpr int kWarmup = 2;
  constexpr int kRounds = 8;
  constexpr int kExports = 4;
  // Allow for a handle or two the runtime opens lazily on its own.
  constexpr size_t kSlack = 2;
  const hipMemAllocationHandleType type = FindShareableType();
  if (type == hipMemHandleTypeNone) HIP_SKIP_TEST("No exportable shareable handle type");

  size_t baseline = 0;
  for (int round = 0; round < kWarmup + kRounds; ++round) {
    if (round == kWarmup) baseline = OpenOsHandleCount();
    INFO("round " << round);
    intptr_t first = 0;
    Shareable s = CreateShareable(type, &first);
    std::vector<intptr_t> exports = {first};
    for (int i = 1; i < kExports; ++i) exports.push_back(Export(s));
    for (size_t i = 0; i < exports.size(); ++i) {
      for (size_t j = i + 1; j < exports.size(); ++j) REQUIRE(exports[i] != exports[j]);
    }
    for (intptr_t h : exports) REQUIRE(CloseOsHandle(h));
    HIP_CHECK(hipMemRelease(s.handle));
  }
  const size_t final_count = OpenOsHandleCount();
  INFO("open OS handles " << baseline << " -> " << final_count << " over " << kRounds << " rounds");
  REQUIRE(final_count <= baseline + kSlack);
}

/**
 * Test Description
 * ------------------------
 *  - Repeats create, map, set access, write, export, import, read, close and release. Each
 *    iteration must give back every OS handle it opened; a handle that keeps the allocation alive
 *    also leaks its memory.
 * Test source
 * ------------------------
 *  - unit/virtualMemoryManagement/hipMemShareableHandleLifetime.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 7.14
 */
HIP_TEST_CASE(Unit_hipMemShareableHandle_RepeatedCycleNoHandleGrowth) {
  checkVMMSupported(0);
  HIP_CHECK(hipSetDevice(0));
  // The runtime grows its pools of wait events while the first ~100 dispatches run; measure only
  // after they settle.
  constexpr int kWarmup = 120;
  constexpr int kIterations = 150;
  // Allow for a few handles the runtime opens lazily on its own.
  constexpr size_t kSlack = 8;
  const hipMemAllocationHandleType type = FindShareableType();
  if (type == hipMemHandleTypeNone) HIP_SKIP_TEST("No exportable shareable handle type");

  size_t baseline = 0;
  for (int i = 0; i < kWarmup + kIterations; ++i) {
    if (i == kWarmup) baseline = OpenOsHandleCount();
    INFO("iteration " << i);
    intptr_t exported = 0;
    Shareable s = CreateShareable(type, &exported);
    void* va = MapReadWrite(s.handle);
    HIP_CHECK(hipMemsetD32(reinterpret_cast<hipDeviceptr_t>(va), kPattern + i, 1024));
    HIP_CHECK(hipDeviceSynchronize());
    REQUIRE(ImportAndRead(exported, s.type) == kPattern + i);
    REQUIRE(CloseOsHandle(exported));
    Unmap(va);
    HIP_CHECK(hipMemRelease(s.handle));
  }
  const size_t final_count = OpenOsHandleCount();
  INFO("open OS handles " << baseline << " -> " << final_count << " over " << kIterations
                          << " iterations");
  REQUIRE(final_count <= baseline + kSlack);
}

/**
 * End doxygen group VirtualMemoryManagementTest.
 * @}
 */
