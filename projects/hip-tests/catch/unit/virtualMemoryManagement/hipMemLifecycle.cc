/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

/**
 * @addtogroup hipMemLifecycle hipMemLifecycle
 * @{
 * @ingroup VirtualMemoryManagementTest
 * Regression coverage for ROCM-26939: on affected runtimes an address range that had physical
 * memory mapped into it was never returned to the runtime's virtual address arena (about 256 GiB),
 * so `hipMemAddressReserve` crashed once the arena was used up. An application that keeps and
 * reuses one reservation hides the problem, so the test reserves and frees the range every cycle.
 */

#include <hip_test_common.hh>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

#include "hip_vmm_common.hh"

#if defined(_WIN32) && HT_AMD
#include <windows.h>
#include <psapi.h>
#endif

namespace {
constexpr size_t kReservationSize = size_t{16} << 30;  // 16 GiB of virtual address space
constexpr size_t kChunkSize = size_t{16} << 20;        // 16 MiB per physical allocation
constexpr size_t kChunkCount = 32;
constexpr size_t kCycles = 40;
constexpr size_t kCumulativeCycles = 600;  // 9.6 TiB cumulative, beyond any known arena

enum class Lifecycle { Full, ReserveOnly, ReuseReservation };

// Unique per (cycle, chunk, word), so an aliased, misplaced or stale mapping is detected.
uint32_t patternWord(size_t cycle, size_t chunk, size_t index) {
  uint32_t x = static_cast<uint32_t>(index) * 2654435761u;
  x ^= static_cast<uint32_t>(cycle * kChunkCount + chunk) * 0x9E3779B1u;
  return x ^ (x >> 15);
}

// Releases whatever was created, so a failed check does not leak into later test cases.
struct Reservation {
  void* address = nullptr;
  hipMemGenericAllocationHandle_t handles[kChunkCount];
  size_t created = 0;
  size_t mapped = 0;

  char* chunk(size_t i) const { return static_cast<char*>(address) + i * kChunkSize; }

  void releaseMappings() {
    for (size_t i = 0; i < mapped; ++i) CHECK(hipMemUnmap(chunk(i), kChunkSize) == hipSuccess);
    for (size_t i = 0; i < created; ++i) CHECK(hipMemRelease(handles[i]) == hipSuccess);
    mapped = created = 0;
  }

  void releaseAddress() {
    if (address != nullptr) CHECK(hipMemAddressFree(address, kReservationSize) == hipSuccess);
    address = nullptr;
  }

  ~Reservation() {
    releaseMappings();
    releaseAddress();
  }
};

#if defined(_WIN32) && HT_AMD
// Prints the loaded HIP and COMGR DLLs so a log identifies the tested binaries.
void printLoadedModules() {
  HMODULE modules[1024];
  DWORD needed = 0;
  if (!K32EnumProcessModules(GetCurrentProcess(), modules, sizeof(modules), &needed)) return;
  for (size_t i = 0; i < std::min<size_t>(needed / sizeof(HMODULE), 1024); ++i) {
    char path[MAX_PATH]{};
    if (K32GetModuleFileNameExA(GetCurrentProcess(), modules[i], path, MAX_PATH) == 0) continue;
    std::string lower(path);
    std::transform(lower.begin(), lower.end(), lower.begin(),
                   [](unsigned char c) { return static_cast<char>(::tolower(c)); });
    if (lower.find("amdhip64") != std::string::npos || lower.find("comgr") != std::string::npos) {
      std::cout << "hipMemLifecycle: loaded " << path << std::endl;
    }
  }
}
#endif

// ReserveOnly never maps; ReuseReservation keeps one reservation (the application workaround)
// instead of reserving and freeing the range every cycle. verify: write and compare data.
void runLifecycle(Lifecycle mode, size_t cycles, bool verify = true) {
  constexpr int device = 0;
  HIP_CHECK(hipSetDevice(device));
  checkVMMSupported(device);
  hipMemAllocationProp prop{};
  prop.type = hipMemAllocationTypePinned;
  prop.location.type = hipMemLocationTypeDevice;
  prop.location.id = device;
  size_t granularity = 0;
  HIP_CHECK(
      hipMemGetAllocationGranularity(&granularity, &prop, hipMemAllocationGranularityMinimum));
  REQUIRE(granularity != 0);
  if (kChunkSize % granularity != 0 || kReservationSize % granularity != 0) {
    HIP_SKIP_TEST("The 16 MiB / 16 GiB fixture requires compatible VMM granularity.");
  }

  hipDeviceProp_t dev{};
  HIP_CHECK(hipGetDeviceProperties(&dev, device));
  std::cout << "hipMemLifecycle: GPU " << dev.name << std::endl;
#if defined(_WIN32) && HT_AMD
  printLoadedModules();
#endif

  hipMemAccessDesc access{};
  access.location = prop.location;
  access.flags = hipMemAccessFlagsProtReadWrite;
  std::vector<uint32_t> host(kChunkSize / sizeof(uint32_t));
  Reservation r;
  for (size_t cycle = 0; cycle < cycles; ++cycle) {
    INFO("cycle " << cycle);
    // Flushed on purpose: the failure being guarded against is a hard crash, which discards INFO.
    if (cycles <= kCycles || cycle % 50 == 0) {
      std::cout << "hipMemLifecycle: cycle " << cycle << "/" << cycles << std::endl;
    }
    if (r.address == nullptr) {
      HIP_CHECK(hipMemAddressReserve(&r.address, kReservationSize, 0, nullptr, 0));
    }
    for (size_t i = 0; mode != Lifecycle::ReserveOnly && i < kChunkCount; ++i) {
      INFO("chunk " << i);
      HIP_CHECK(hipMemCreate(&r.handles[i], kChunkSize, &prop, 0));
      ++r.created;
      HIP_CHECK(hipMemMap(r.chunk(i), kChunkSize, 0, r.handles[i], 0));
      ++r.mapped;
      HIP_CHECK(hipMemSetAccess(r.chunk(i), kChunkSize, &access, 1));
      if (verify) {
        for (size_t w = 0; w < host.size(); ++w) host[w] = patternWord(cycle, i, w);
        HIP_CHECK(hipMemcpy(r.chunk(i), host.data(), kChunkSize, hipMemcpyHostToDevice));
      }
    }
    if (verify && mode != Lifecycle::ReserveOnly) {
      for (size_t i = 0; i < kChunkCount; ++i) {
        INFO("chunk " << i);
        HIP_CHECK(hipMemcpy(host.data(), r.chunk(i), kChunkSize, hipMemcpyDeviceToHost));
        size_t bad = 0;  // first mismatching word, instead of asserting on 4M elements
        while (bad < host.size() && host[bad] == patternWord(cycle, i, bad)) ++bad;
        INFO("first mismatch at byte offset " << bad * sizeof(uint32_t));
        REQUIRE(bad == host.size());
      }
    }
    r.releaseMappings();
    if (mode != Lifecycle::ReuseReservation) r.releaseAddress();
  }
}

#if defined(_WIN32) && HT_AMD
// Loads the COMGR DLL named by HIP_TEST_COMGR_PATH, then runs the lifecycle. HIP loads COMGR itself
// during initialization, so when the variable names the DLL HIP already uses (the usual layout),
// this equals the plain case. COMGR-before-HIP load order needs a binary that delay-loads HIP.
void runWithComgr(Lifecycle mode) {
  const char* path = std::getenv("HIP_TEST_COMGR_PATH");
  if (path == nullptr) HIP_SKIP_TEST("Set HIP_TEST_COMGR_PATH to an absolute amd_comgr.dll path.");
  REQUIRE(std::strlen(path) > 3);
  REQUIRE(((path[1] == ':' && (path[2] == '\\' || path[2] == '/')) ||
           (path[0] == '\\' && path[1] == '\\')));
  const char* name = path + std::strlen(path);
  while (name > path && name[-1] != '\\' && name[-1] != '/') --name;
  const bool alreadyLoaded = GetModuleHandleA(name) != nullptr;

  struct Module {
    HMODULE handle;
    ~Module() {
      if (handle != nullptr) CHECK(FreeLibrary(handle) != 0);
    }
  } module{LoadLibraryExA(path, nullptr,
                          LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS)};
  INFO("COMGR path: " << path << "; loader error: " << GetLastError());
  REQUIRE(module.handle != nullptr);
  using GetVersion = void (*)(size_t*, size_t*);
  auto getVersion =
      reinterpret_cast<GetVersion>(GetProcAddress(module.handle, "amd_comgr_get_version"));
  REQUIRE(getVersion != nullptr);
  size_t major = 0, minor = 0;
  getVersion(&major, &minor);
  std::cout << "hipMemLifecycle: COMGR " << path << " version " << major << "." << minor
            << (alreadyLoaded ? ", already loaded before this test" : ", loaded by this test")
            << std::endl;
  runLifecycle(mode, kCycles);
}
#endif
}  // namespace

/**
 * Test Description
 * ------------------------
 *    - 40 cycles of: reserve 16 GiB, create/map/set-access 32 x 16 MiB, write and verify a
 *      pattern, unmap, release, free the range. Crashes on affected runtimes.
 * ------------------------
 *    - unit/virtualMemoryManagement/hipMemLifecycle.cc
 * Test requirements
 * ------------------------
 *    - Device supports virtual memory management
 *    - HIP_VERSION >= 7.0
 */
HIP_TEST_CASE(Unit_hipMemLifecycle_Full) {
  CTX_CREATE();
  runLifecycle(Lifecycle::Full, kCycles);
  CTX_DESTROY();
}

/**
 * Test Description
 * ------------------------
 *    - Control: 40 cycles of reserving and freeing 16 GiB without mapping anything.
 * ------------------------
 *    - unit/virtualMemoryManagement/hipMemLifecycle.cc
 * Test requirements
 * ------------------------
 *    - Device supports virtual memory management
 *    - HIP_VERSION >= 7.0
 */
HIP_TEST_CASE(Unit_hipMemLifecycle_ReserveOnly) {
  CTX_CREATE();
  runLifecycle(Lifecycle::ReserveOnly, kCycles);
  CTX_DESTROY();
}

/**
 * Test Description
 * ------------------------
 *    - Control: one reservation reused for 40 map/unmap cycles. Passes on affected runtimes.
 * ------------------------
 *    - unit/virtualMemoryManagement/hipMemLifecycle.cc
 * Test requirements
 * ------------------------
 *    - Device supports virtual memory management
 *    - HIP_VERSION >= 7.0
 */
HIP_TEST_CASE(Unit_hipMemLifecycle_ReuseReservation) {
  CTX_CREATE();
  runLifecycle(Lifecycle::ReuseReservation, kCycles);
  CTX_DESTROY();
}

/**
 * Test Description
 * ------------------------
 *    - 600 reserve/map/unmap/free cycles (9.6 TiB cumulative) without data checks, to catch a
 *      runtime whose arena is larger than the 40 cycle case needs.
 * ------------------------
 *    - unit/virtualMemoryManagement/hipMemLifecycle.cc
 * Test requirements
 * ------------------------
 *    - Device supports virtual memory management
 *    - HIP_VERSION >= 7.0
 */
HIP_TEST_CASE(Unit_hipMemLifecycle_CumulativeAddressSpace) {
  CTX_CREATE();
  runLifecycle(Lifecycle::Full, kCumulativeCycles, false);
  CTX_DESTROY();
}

#if defined(_WIN32) && HT_AMD
/**
 * Test Description
 * ------------------------
 *    - The Full, ReserveOnly and ReuseReservation cases with the COMGR DLL named by
 *      HIP_TEST_COMGR_PATH loaded first. Skipped if the variable is not set.
 * ------------------------
 *    - unit/virtualMemoryManagement/hipMemLifecycle.cc
 * Test requirements
 * ------------------------
 *    - Device supports virtual memory management
 *    - HIP_VERSION >= 7.0
 */
HIP_TEST_CASE(Unit_hipMemLifecycle_Full_Comgr) { runWithComgr(Lifecycle::Full); }
HIP_TEST_CASE(Unit_hipMemLifecycle_ReserveOnly_Comgr) { runWithComgr(Lifecycle::ReserveOnly); }
HIP_TEST_CASE(Unit_hipMemLifecycle_ReuseReservation_Comgr) {
  runWithComgr(Lifecycle::ReuseReservation);
}
#endif

/**
 * End doxygen group hipMemLifecycle.
 * @}
 */
