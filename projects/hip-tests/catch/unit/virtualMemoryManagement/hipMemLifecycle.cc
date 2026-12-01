/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

/**
 * @addtogroup hipMemLifecycle hipMemLifecycle
 * @{
 * @ingroup VirtualMemoryManagementTest
 * Repeated virtual memory lifecycles:
 * `hipMemAddressReserve` -> `hipMemCreate` -> `hipMemMap` -> `hipMemSetAccess` -> data check ->
 * `hipMemUnmap` -> `hipMemRelease` -> `hipMemAddressFree`.
 *
 * Regression coverage for ROCM-26939: on affected runtimes every address range that had physical
 * memory mapped into it was never returned to the runtime's virtual address arena (about 256 GiB),
 * so `hipMemAddressReserve` crashed (access violation reading 0xE0) once the arena was used up.
 * An application that keeps and reuses one reservation hides the problem, hence the three
 * separate cases below.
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
constexpr size_t kChunkCount = 32;                     // 512 MiB of physical memory per cycle
constexpr size_t kCycles = 40;
// 600 cycles of 16 GiB (9.6 TiB) exceed the virtual address arena of every runtime known so far.
constexpr size_t kCumulativeCycles = 600;

enum class Lifecycle { Full, ReserveOnly, ReuseReservation };

// Each 32-bit word of a chunk is unique within a (cycle, chunk) pair, and differs between chunks
// and between cycles. A mapping that is aliased, misplaced or stale therefore shows up as a
// mismatch, which a single repeated byte per chunk could not detect.
inline uint32_t patternWord(size_t cycle, size_t chunk, size_t index) {
  uint32_t x = static_cast<uint32_t>(index) * 2654435761u;
  x ^= static_cast<uint32_t>(cycle) * 0x9E3779B1u;
  x ^= static_cast<uint32_t>(chunk) * 0x85EBCA6Bu;
  x ^= 0xA5A5A5A5u;
  x ^= x >> 15;
  x *= 0x2C1B3C6Du;
  x ^= x >> 12;
  return x;
}

// Track partial construction as well as the successful path. Nonfatal checks allow all releases
// to be attempted if a preceding operation failed, so one failure does not leak the rest.
struct Reservation {
  void* address = nullptr;
  std::vector<hipMemGenericAllocationHandle_t> handles =
      std::vector<hipMemGenericAllocationHandle_t>(kChunkCount);
  size_t created = 0;
  size_t mapped = 0;

  void* chunkAddress(size_t chunk) const {
    return static_cast<char*>(address) + chunk * kChunkSize;
  }

  // Same order as the original report: unmap every chunk, then release every handle.
  void releaseMappings() {
    for (size_t chunk = 0; chunk < mapped; ++chunk) {
      CHECK(hipMemUnmap(chunkAddress(chunk), kChunkSize) == hipSuccess);
    }
    mapped = 0;
    for (size_t chunk = 0; chunk < created; ++chunk) {
      CHECK(hipMemRelease(handles[chunk]) == hipSuccess);
    }
    created = 0;
  }

  void releaseAddress() {
    if (address != nullptr) {
      CHECK(hipMemAddressFree(address, kReservationSize) == hipSuccess);
      address = nullptr;
    }
  }

  ~Reservation() {
    releaseMappings();
    releaseAddress();
  }
};

#if defined(_WIN32) && HT_AMD
// Prints the loaded HIP and COMGR DLLs (the HIP runtime may be amdhip64_6.dll, amdhip64_7.dll...).
void printLoadedRuntimeModules() {
  HMODULE modules[1024];
  DWORD needed = 0;
  if (!K32EnumProcessModules(GetCurrentProcess(), modules, sizeof(modules), &needed)) return;
  const size_t count = std::min<size_t>(needed / sizeof(HMODULE), 1024);
  for (size_t i = 0; i < count; ++i) {
    char path[MAX_PATH]{};
    const DWORD length = K32GetModuleFileNameExA(GetCurrentProcess(), modules[i], path, MAX_PATH);
    std::string lower(path, length < MAX_PATH ? length : 0);
    std::transform(lower.begin(), lower.end(), lower.begin(), ::tolower);
    if (lower.find("amdhip64") != std::string::npos || lower.find("comgr") != std::string::npos) {
      std::cout << "hipMemLifecycle: loaded " << path << std::endl;
    }
  }
}
#endif

// Printed before the first cycle so that a log of a crashed run still identifies the setup.
void printEnvironment(int device) {
  hipDeviceProp_t prop{};
  HIP_CHECK(hipGetDeviceProperties(&prop, device));
  int runtimeVersion = 0;
  HIP_CHECK(hipRuntimeGetVersion(&runtimeVersion));
  std::cout << "hipMemLifecycle: GPU " << device << " " << prop.name;
#if HT_AMD
  std::cout << " (" << prop.gcnArchName << ")";
#endif
  std::cout << ", HIP runtime version " << runtimeVersion << std::endl;
#if defined(_WIN32) && HT_AMD
  printLoadedRuntimeModules();
#endif
}

// `verifyData` is false only for the cumulative-address-space case, which exists to exhaust the
// runtime's address arena quickly and therefore skips the 512 MiB copy and compare of every cycle.
void runLifecycle(Lifecycle mode, size_t cycles, bool verifyData = true) {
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
    // Leaves the test case (see HIP_SKIP_TEST in runWithComgr); the fixture below does not run.
    HIP_SKIP_TEST("The 16 MiB / 16 GiB regression fixture requires compatible VMM granularity.");
  }
  printEnvironment(device);

  hipMemAccessDesc access{};
  access.location = prop.location;
  access.flags = hipMemAccessFlagsProtReadWrite;
  std::vector<uint32_t> pattern(kChunkSize / sizeof(uint32_t));
  std::vector<uint32_t> readback(kChunkSize / sizeof(uint32_t));
  Reservation reservation;
  for (size_t cycle = 0; cycle < cycles; ++cycle) {
    INFO("cycle " << cycle);
    // Flushed on purpose: the failure being guarded against is a hard crash, which discards INFO.
    if (cycles <= kCycles || cycle % 50 == 0 || cycle + 1 == cycles) {
      std::cout << "hipMemLifecycle: cycle " << cycle << "/" << cycles << std::endl;
    }
    if (reservation.address == nullptr) {
      HIP_CHECK(hipMemAddressReserve(&reservation.address, kReservationSize, 0, nullptr, 0));
    }
    if (mode != Lifecycle::ReserveOnly) {
      for (size_t chunk = 0; chunk < kChunkCount; ++chunk) {
        INFO("chunk " << chunk);
        HIP_CHECK(hipMemCreate(&reservation.handles[chunk], kChunkSize, &prop, 0));
        ++reservation.created;
        void* address = reservation.chunkAddress(chunk);
        HIP_CHECK(hipMemMap(address, kChunkSize, 0, reservation.handles[chunk], 0));
        ++reservation.mapped;
        HIP_CHECK(hipMemSetAccess(address, kChunkSize, &access, 1));
        if (verifyData) {
          for (size_t i = 0; i < pattern.size(); ++i) pattern[i] = patternWord(cycle, chunk, i);
          HIP_CHECK(hipMemcpy(address, pattern.data(), kChunkSize, hipMemcpyHostToDevice));
        }
      }
      if (verifyData) {
        HIP_CHECK(hipDeviceSynchronize());
        for (size_t chunk = 0; chunk < kChunkCount; ++chunk) {
          INFO("chunk " << chunk);
          HIP_CHECK(hipMemcpy(readback.data(), reservation.chunkAddress(chunk), kChunkSize,
                              hipMemcpyDeviceToHost));
          // Find the first bad word instead of asserting on 4M elements.
          size_t bad = 0;
          while (bad < readback.size() && readback[bad] == patternWord(cycle, chunk, bad)) ++bad;
          INFO("first mismatch at byte offset " << bad * sizeof(uint32_t));
          REQUIRE(bad == readback.size());
        }
      }
      reservation.releaseMappings();
    }
    if (mode != Lifecycle::ReuseReservation) {
      reservation.releaseAddress();
    }
  }
}

#if defined(_WIN32) && HT_AMD
// COMGR is loaded from the file named by HIP_TEST_COMGR_PATH before the lifecycle starts.
//
// The normal test executable already imports HIP, and HIP loads COMGR itself during its own
// initialization. When HIP_TEST_COMGR_PATH names the file HIP loads anyway (the usual CI layout:
// amd_comgr*.dll copied next to the executable), these cases are the same configuration as the
// plain ones, and the log says so. They do not test "COMGR loaded before HIP"; that needs a binary
// that delay-loads the HIP DLL.
void runWithComgr(Lifecycle mode) {
  const char* path = std::getenv("HIP_TEST_COMGR_PATH");
  if (path == nullptr) {
    // HIP_SKIP_TEST expands to Catch2's SKIP(), which throws Catch::TestSkipException and leaves
    // this function, so `path` is never dereferenced when it is null (no `return` needed).
    HIP_SKIP_TEST("Set HIP_TEST_COMGR_PATH to an absolute amd_comgr.dll path.");
  }
  const size_t length = std::strlen(path);
  REQUIRE(length > 3);
  REQUIRE(((path[1] == ':' && (path[2] == '\\' || path[2] == '/')) ||
           (path[0] == '\\' && path[1] == '\\')));
  const char* name = path + length;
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
  char loaded[MAX_PATH]{};
  const DWORD loadedLength = GetModuleFileNameA(module.handle, loaded, MAX_PATH);
  REQUIRE(loadedLength > 0);
  REQUIRE(loadedLength < MAX_PATH);
  std::cout << "hipMemLifecycle: COMGR " << loaded << " version " << major << "." << minor
            << (alreadyLoaded
                    ? ", already loaded before this test (same configuration as the plain case)"
                    : ", loaded by this test")
            << std::endl;
  runLifecycle(mode, kCycles);
}
#endif
}  // namespace

/**
 * Test Description
 * ------------------------
 *    - Reserves 16 GiB of address space, maps 32 separate 16 MiB allocations, writes a distinct
 *      pattern to every 32-bit word of every chunk, reads everything back, then unmaps, releases
 *      and frees the address range. Repeats for 40 cycles.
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
 *    - Control: reserves once, then maps, checks, unmaps and releases 32 x 16 MiB for 40 cycles
 *      inside the same reservation. This is the application workaround for ROCM-26939 and passes
 *      even on affected runtimes.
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
 *    - Full lifecycle for 600 cycles without data checks. The cumulative reservation (9.6 TiB)
 *      exceeds the address arena of any runtime known so far, so a runtime that does not give
 *      freed ranges back fails here even if its arena is too large for the 40 cycle case.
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
 *    - The three cases above with the COMGR DLL named by HIP_TEST_COMGR_PATH loaded first.
 *      Skipped if the variable is not set.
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
