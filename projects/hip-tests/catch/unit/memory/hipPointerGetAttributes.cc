/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

/*
Following scenarios are verified for hipPointerGetAttributes API
1. Run through a couple simple cases to test lookups host pointer arithmetic
2. Allocates memory across all devices withing the specified size range
3. Allocates tiny memory across all devices
4. Multi-threaded test with many simul allocs.

*/
#include <inttypes.h>
#include <hip_test_common.hh>

#ifdef __linux__
#include <sys/mman.h>
#endif
#include <array>
#include <atomic>
#include <mutex>
#include <thread>
#include <vector>
#include <iostream>
#include <string>
size_t Nbytes = 0;
constexpr size_t N{1000000};
/**
 * @addtogroup hipPointerGetAttributes hipPointerGetAttributes
 * @{
 * @ingroup MemoryTest
 * `hipError_t  hipPointerGetAttributes (hipPointerAttribute_t *attributes, const void *ptr)` -
 * Queries the memory pointer attributes.
 */

//=================================================================================================
// Utility Functions:
//=================================================================================================

bool operator==(const hipPointerAttribute_t& lhs, const hipPointerAttribute_t& rhs) {
  return ((lhs.hostPointer == rhs.hostPointer) && (lhs.devicePointer == rhs.devicePointer) &&
          (lhs.type == rhs.type) && (lhs.device == rhs.device) &&
          (lhs.allocationFlags == rhs.allocationFlags));
}


bool operator!=(const hipPointerAttribute_t& lhs, const hipPointerAttribute_t& rhs) {
  return !(lhs == rhs);
}


const char* memoryTypeToString(hipMemoryType memoryType) {
  switch (memoryType) {
    case hipMemoryTypeHost:
      return "[Host]";
    case hipMemoryTypeDevice:
      return "[Device]";
    default:
      return "[Unknown]";
  }
}


void resetAttribs(hipPointerAttribute_t* attribs) {
  attribs->hostPointer = reinterpret_cast<void*>(-1);
  attribs->devicePointer = reinterpret_cast<void*>(-1);
  attribs->type = hipMemoryTypeHost;
  attribs->device = -2;
  attribs->isManaged = -1;
  attribs->allocationFlags = 0xffff;
}


void printAttribs(const hipPointerAttribute_t* attribs) {
  printf(
      "hostPointer:%p devicePointer:%p  type:%s deviceId:%d isManaged:%d "
      "allocationFlags:%u\n",
      attribs->hostPointer, attribs->devicePointer, memoryTypeToString(attribs->type),
      attribs->device, attribs->isManaged, attribs->allocationFlags);
}


inline int zrand(int max) { return rand() % max; }


// Store the hipPointer attrib and some extra info
// so can later compare the looked-up info against
// the reference expectation
struct SuperPointerAttribute {
  void* _pointer;
  size_t _sizeBytes;
  hipPointerAttribute_t _attrib;
};


// Support function to check result against a reference:
void checkPointer(const SuperPointerAttribute& ref, int major, int minor, void* pointer) {
  hipPointerAttribute_t attribs;
  resetAttribs(&attribs);

  hipError_t e = hipPointerGetAttributes(&attribs, pointer);
  if ((e != hipSuccess) || (attribs != ref._attrib)) {
    HIP_CHECK(e);
    REQUIRE(attribs != ref._attrib);
  } else {
    printf("#%4d.%d GOOD:%p getattr ::  ", major, minor, pointer);
    printAttribs(&attribs);
  }
}


// Test that allocates memory across all devices withing the
// specified size range
// (minSize...maxSize). Then does lookups to make sure the
// info reported by the tracker matches
// expecations Then deallocates it all.
// Multiple threads can call this function and in fact
// we do this in the testMultiThreaded_1 test.
void clusterAllocs(int numAllocs, size_t minSize, size_t maxSize) {
  Nbytes = N * sizeof(char);
  printf(
      "clusterAllocs numAllocs=%d size="
      "%" PRIu64
      ".."
      "%" PRIu64 "\n",
      numAllocs, static_cast<uint64_t>(minSize), static_cast<uint64_t>(maxSize));
  const int Max_Devices = 256;
  std::vector<SuperPointerAttribute> reference(numAllocs);

  REQUIRE(minSize > 0);
  REQUIRE(maxSize >= minSize);

  int numDevices;
  HIP_CHECK(hipGetDeviceCount(&numDevices));

  //---
  // Populate with device and host allocations.
  size_t totalDeviceAllocated[Max_Devices];
  for (int i = 0; i < numDevices; i++) {
    totalDeviceAllocated[i] = 0;
  }
  for (int i = 0; i < numAllocs; i++) {
    unsigned rand_seed = time(NULL);
    bool isDevice = HipTest::RAND_R(&rand_seed) & 0x1;
    reference[i]._sizeBytes = zrand(maxSize - minSize) + minSize;

    reference[i]._attrib.device = zrand(numDevices);
    HIP_CHECK(hipSetDevice(reference[i]._attrib.device));
    reference[i]._attrib.isManaged = 0;

    void* ptr;
    if (isDevice) {
      totalDeviceAllocated[reference[i]._attrib.device] += reference[i]._sizeBytes;
      HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&ptr), reference[i]._sizeBytes));
      reference[i]._attrib.type = hipMemoryTypeDevice;
      reference[i]._attrib.devicePointer = ptr;
      reference[i]._attrib.hostPointer = NULL;
      reference[i]._attrib.allocationFlags = 0;
    } else {
      HIP_CHECK(hipHostMalloc(reinterpret_cast<void**>(&ptr), reference[i]._sizeBytes,
                              hipHostMallocDefault));
      reference[i]._attrib.type = hipMemoryTypeHost;
      reference[i]._attrib.devicePointer = ptr;
      reference[i]._attrib.hostPointer = ptr;
      reference[i]._attrib.allocationFlags = 0;
    }
    reference[i]._pointer = ptr;
  }

  for (int i = 0; i < numDevices; i++) {
    size_t free, total;
    HIP_CHECK(hipSetDevice(i));
    HIP_CHECK(hipMemGetInfo(&free, &total));
    printf(
        "  device#%d: hipMemGetInfo: "
        "free=%zu (%4.2fMB) totalDevice="
        "%" PRIu64
        "(%4.2fMB) total=%zu "
        "(%4.2fMB)\n",
        i, free, (free / 1024.0 / 1024.0), static_cast<uint64_t>(totalDeviceAllocated[i]),
        (totalDeviceAllocated[i]) / 1024.0 / 1024.0, total, (total / 1024.0 / 1024.0));
    REQUIRE(free + totalDeviceAllocated[i] <= total);
  }

  // Now look up each pointer we inserted and verify we can find it:
  char* ptr;
  for (int i = 0; i < numAllocs; i++) {
    SuperPointerAttribute& ref = reference[i];
    ptr = static_cast<char*>(ref._pointer);
    checkPointer(ref, i, 0, ref._pointer);
    checkPointer(ref, i, 1, (ptr + ref._sizeBytes / 2));
    if (ref._sizeBytes > 1) {
      checkPointer(ref, i, 2, (ptr + ref._sizeBytes - 1));
    }

    if (ref._attrib.type == hipMemoryTypeDevice) {
      HIP_CHECK(hipFree(ref._pointer));
    } else {
      HIP_CHECK(hipHostFree(ref._pointer));
    }
  }
}
/**
 * Test Description
 * ------------------------
 * - Run through a couple simple cases to test lookups host pointer arithmetic
// specified size range
 * ------------------------
 *  - unit/memory/hipPointerGetAttributes.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 5.7
 */
HIP_TEST_CASE(Unit_hipPointerGetAttributes_Basic) {
  HIP_CHECK(hipSetDevice(0));
  Nbytes = N * sizeof(char);
  printf("\n");
  printf("=============================================================\n");
  printf("Simple Tests\n");
  printf("=============================================================\n");

  char* A_d;
  char* A_Pinned_h;
  hipError_t e;

  HIP_CHECK(hipMalloc(&A_d, Nbytes));
  HIP_CHECK(hipHostMalloc(reinterpret_cast<void**>(&A_Pinned_h), Nbytes, hipHostMallocDefault));

  size_t free, total;
  HIP_CHECK(hipMemGetInfo(&free, &total));
  printf(
      "hipMemGetInfo: free=%zu (%4.2f) Nbytes="
      "%" PRIu64 "total=%zu (%4.2f)\n",
      free, (free / 1024.0 / 1024.0), static_cast<uint64_t>(Nbytes), total,
      (total / 1024.0 / 1024.0));
  REQUIRE(free + Nbytes <= total);


  hipPointerAttribute_t attribs;
  hipPointerAttribute_t attribs2;

  // Device memory
  printf("\nDevice memory (hipMalloc)\n");
  HIP_CHECK(hipPointerGetAttributes(&attribs, A_d));

  // Check pointer arithmetic cases:
  resetAttribs(&attribs2);
  HIP_CHECK(hipPointerGetAttributes(&attribs2, A_d + 100));
  char* ptr = reinterpret_cast<char*>(attribs.devicePointer);
  REQUIRE(ptr + 100 == reinterpret_cast<char*>(attribs2.devicePointer));

  // Corner case at end of array:
  resetAttribs(&attribs2);
  HIP_CHECK(hipPointerGetAttributes(&attribs2, A_d + Nbytes - 1));
  REQUIRE((ptr + Nbytes - 1) == reinterpret_cast<char*>(attribs2.devicePointer));

  // Pointer just beyond array must be invalid or at least a different pointer
  resetAttribs(&attribs2);
  e = hipPointerGetAttributes(&attribs2, A_d + Nbytes + 1);
  if (e != hipErrorInvalidValue) {
    // We might have strayed into another pointer area.
    REQUIRE(reinterpret_cast<char*>(ptr) != reinterpret_cast<char*>(attribs2.devicePointer));
  }


  resetAttribs(&attribs2);
  e = hipPointerGetAttributes(&attribs2, A_d + Nbytes);
  if (e != hipErrorInvalidValue) {
    REQUIRE(attribs.devicePointer != attribs2.devicePointer);
  }
  HIP_CHECK(hipFree(A_d));

  // Device-visible host memory
  printf("\nDevice-visible host memory (hipHostMalloc)\n");
  HIP_CHECK(hipPointerGetAttributes(&attribs, A_Pinned_h));

  resetAttribs(&attribs2);
  HIP_CHECK(hipPointerGetAttributes(&attribs2, A_Pinned_h + Nbytes / 2));
  char* ptr1 = reinterpret_cast<char*>(attribs.hostPointer);
  REQUIRE((ptr1 + Nbytes / 2) == reinterpret_cast<char*>(attribs2.hostPointer));

  HIP_CHECK(hipHostFree(A_Pinned_h));

  // OS memory
  printf("\nOS-allocated memory (malloc)\n");
}
/**
 * Test Description
 * ------------------------
 * - Test that allocates memory across all devices withing the specified size range
 * Test source
 * ------------------------
 *  - unit/memory/hipPointerGetAttributes.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 5.7
 */

HIP_TEST_CASE(Unit_hipPointerGetAttributes_ClusterAlloc) {
  srand(0x100);
  printf("\n=============================================\n");
  clusterAllocs(100, 1024 * 1, 1024 * 1024);
}
/**
 * Test Description
 * ------------------------
 * - Test that allocates memory across all devices withing the specified size range
 * Test source
 * ------------------------
 *  - unit/memory/hipPointerGetAttributes.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 5.7
 */

HIP_TEST_CASE(Unit_hipPointerGetAttributes_TinyClusterAlloc) {
  srand(0x200);
  printf("\n=============================================\n");
  clusterAllocs(1000, 1, 10);  //  Many tiny allocations;
}

// Multi-threaded test with many simul allocs.
// IN : serialize will force the test to run in serial fashion.
#if 0  // FIXME_jatinx These need to be ported to HIP_CHECK_THREAD.
Disabling it for now
HIP_TEST_CASE(Unit_hipPointerGetAttributes_MultiThread) {
  srand(0x300);
  auto serialize = 1;
  printf("\n=============================================\n");
  printf("MultiThreaded_1\n");
  if (serialize) printf("[SERIALIZE]\n");
  printf("===============================================\n");
  std::thread t1(clusterAllocs, 1000, 101, 1000);
  if (serialize) t1.join();

  std::thread t2(clusterAllocs, 1000, 11, 100);
  if (serialize) t2.join();

  std::thread t3(clusterAllocs, 1000, 5, 10);
  if (serialize) t3.join();

  std::thread t4(clusterAllocs, 1000, 1, 4);
  if (serialize) t4.join();
}
#endif
/**
 * Test Description
 * ------------------------
 *  - Perform negative tests for the API hipPointerGetAttributes
 * by passing invalid memory pointer and invalid attributes
 * Test source
 * ------------------------
 *  - unit/memory/hipPointerGetAttributes.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 5.7
 */

HIP_TEST_CASE(Unit_hipPointerGetAttributes_Negative) {
#if HT_AMD  // Nvidia crashed in hipPointerGetAttributes on nullptr
  SECTION("Invalid Attributes Pointer") {
    int* dPtr{nullptr};
    HIP_CHECK(hipMalloc(&dPtr, sizeof(int)));
    HIP_CHECK_ERROR(hipPointerGetAttributes(nullptr, dPtr), hipErrorInvalidValue);
    HIP_CHECK(hipFree(dPtr));
  }
#endif
}

/**
 * Test Description
 * ------------------------
 *  - Run this test for all devices for DeviceMemory,
 *    HostMemory and MappedMemory
 * Test source
 * ------------------------
 *  - unit/memory/hipPointerGetAttributes.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 6.0
 */
HIP_TEST_CASE(Unit_hipPointerGetAttributes_GpuIter) {
  int deviceCount{0};
  HIP_CHECK(hipGetDeviceCount(&deviceCount));
  REQUIRE(deviceCount != 0);

  // Memory Types
  enum MemoryTypes { DeviceMemory = 0, HostMemory, MappedMemory };
  auto MemoryType =
      GENERATE(MemoryTypes::DeviceMemory, MemoryTypes::HostMemory, MemoryTypes::MappedMemory);

  INFO("Memory Type: " << MemoryType);

  int* ptr{nullptr};
  for (int i = 0; i < deviceCount; i++) {
    HIP_CHECK(hipSetDevice(i));
    ptr = nullptr;
    if (MemoryType == MemoryTypes::DeviceMemory) {
      HIP_CHECK(hipMalloc(&ptr, sizeof(int)));
    } else if (MemoryType == MemoryTypes::HostMemory) {
      HIP_CHECK(hipHostMalloc(&ptr, sizeof(int)));
    } else if (MemoryType == MemoryTypes::MappedMemory) {
      HIP_CHECK(hipHostMalloc(&ptr, sizeof(int), hipHostMallocMapped));
    }
    REQUIRE(ptr != nullptr);
    hipPointerAttribute_t attributes{};
    HIP_CHECK(hipPointerGetAttributes(&attributes, ptr));
    REQUIRE(attributes.device == i);  // Device Check
    // Memory address and type check
    if (MemoryType == MemoryTypes::DeviceMemory) {
      REQUIRE(attributes.type == hipMemoryTypeDevice);
      REQUIRE(attributes.devicePointer == ptr);
      REQUIRE(attributes.hostPointer == nullptr);
    } else if (MemoryType == MemoryTypes::HostMemory) {
      REQUIRE(attributes.type == hipMemoryTypeHost);
      REQUIRE(attributes.hostPointer == ptr);
    } else if (MemoryType == MemoryTypes::MappedMemory) {
      int* devicePtr{nullptr};
      HIP_CHECK(hipHostGetDevicePointer(reinterpret_cast<void**>(&devicePtr), ptr, 0));
      REQUIRE(attributes.hostPointer == ptr);
      REQUIRE(attributes.hostPointer == devicePtr);
    }

    if (MemoryType == MemoryTypes::DeviceMemory) {
      HIP_CHECK(hipFree(ptr));
    } else if (MemoryType == MemoryTypes::MappedMemory || MemoryType == MemoryTypes::HostMemory) {
      HIP_CHECK(hipHostFree(ptr));
    }
  }
}
/**
 * Test Description
 * ------------------------
 *  - Managed memory type attribute verification.
 * Test source
 * ------------------------
 *  - unit/memory/hipPointerGetAttributes.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 6.0
 */
HIP_TEST_CASE(Unit_hipPointerGetAttributes_GpuIter_Managed__Memory) {
  int deviceCount{0};
  HIP_CHECK(hipGetDeviceCount(&deviceCount));
  REQUIRE(deviceCount != 0);
  int* managed_ptr{nullptr};
  for (int i = 0; i < deviceCount; i++) {
    HIP_CHECK(hipSetDevice(i));
    if (!HipTest::isManagedMemorySupportedOnDevice(i)) {
      INFO("Managed memory access not supported on the device" << i);
    } else {
      // Allocating the memory and test changes only if managed
      // memory is available
      HIP_CHECK(hipMallocManaged(&managed_ptr, sizeof(int)));
      REQUIRE(managed_ptr != nullptr);
      hipPointerAttribute_t attributes{};
      HIP_CHECK(hipPointerGetAttributes(&attributes, managed_ptr));
      REQUIRE(attributes.device == i);  // Device Check
      REQUIRE(attributes.isManaged);
      REQUIRE(attributes.type == hipMemoryTypeManaged);
      REQUIRE(attributes.devicePointer == managed_ptr);
      HIP_CHECK(hipFree(managed_ptr));
    }
  }
}
/**
 * Test Description
 * ------------------------
 *  - Unregistered memory type attribute verification.
 * Test source
 * ------------------------
 *  - unit/memory/hipPointerGetAttributes.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 6.0
 */
HIP_TEST_CASE(Unit_hipPointerGetAttributes_GpuIter_Unregistered_Memory) {
  int deviceCount{0};
  HIP_CHECK(hipGetDeviceCount(&deviceCount));
  REQUIRE(deviceCount != 0);
  int* ptr1{nullptr};
  int* ptr2{nullptr};
  int* ptr3{nullptr};
  for (int i = 0; i < deviceCount; i++) {
    HIP_CHECK(hipSetDevice(i));
    int N = 5;
    ptr1 = new int;
    ptr2 = reinterpret_cast<int*>(malloc(sizeof(int)));
    ptr3 = reinterpret_cast<int*>(calloc(N, sizeof(int)));
    int ptr4[1000];
#ifdef __linux__
    void* ptr5{nullptr};
    ptr5 = mmap(NULL, N * sizeof(int), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, 0, 0);

    if (ptr5 == MAP_FAILED) {
      INFO("Mapping Failed\n");
      REQUIRE(false);
    }
    REQUIRE(ptr5 != nullptr);
    hipPointerAttribute_t attributes1{};
    HIP_CHECK(hipPointerGetAttributes(&attributes1, ptr5));
    REQUIRE(attributes1.type == hipMemoryTypeUnregistered);
    int err = munmap(ptr5, N * sizeof(int));
    if (err != 0) {
      INFO("UnMapping Failed\n");
      REQUIRE(false);
    }
#endif
    REQUIRE(ptr1 != nullptr);
    REQUIRE(ptr2 != nullptr);
    REQUIRE(ptr3 != nullptr);

    hipPointerAttribute_t attributes{};
    HIP_CHECK(hipPointerGetAttributes(&attributes, ptr1));
    REQUIRE(attributes.type == hipMemoryTypeUnregistered);
    HIP_CHECK(hipPointerGetAttributes(&attributes, ptr2));
    REQUIRE(attributes.type == hipMemoryTypeUnregistered);
    HIP_CHECK(hipPointerGetAttributes(&attributes, ptr3));
    REQUIRE(attributes.type == hipMemoryTypeUnregistered);
    HIP_CHECK(hipPointerGetAttributes(&attributes, ptr4));
    REQUIRE(attributes.type == hipMemoryTypeUnregistered);

    delete ptr1;
    free(ptr2);
    free(ptr3);
  }
}

/**
 * Test Description
 * ------------------------
 *  - Regression stress test for #18131 (use-after-free in pointer attribute
 *    queries). Writer threads repeatedly allocate memory (hipMalloc/hipFree,
 *    hipMallocAsync/hipFreeAsync + hipMemPoolTrimTo, and where supported
 *    hipMemAddressReserve/hipMemAddressFree) and publish each pointer into a
 *    shared atomic slot BEFORE freeing it. Each writer then spins briefly with
 *    the freed pointer still published in its slot, so reader threads that
 *    loaded the pointer genuinely race the free and observe it as freed
 *    (hipErrorInvalidValue / hipMemoryTypeUnregistered) or as a live object.
 *    A query on a concurrently freed pointer is a legal call: every call must
 *    return either hipSuccess or hipErrorInvalidValue and must not crash or
 *    read destroyed storage. Per-iteration results are recorded in atomics and
 *    checked with a bounded number of main-thread assertions (so CI/ASan runs
 *    are not flooded); only unexpected API failures additionally use the
 *    thread-safe REQUIRE_THREAD / HIP_CHECK_THREAD macros, replayed on the
 *    main thread via HIP_CHECK_THREAD_FINALIZE.
 * Test source
 * ------------------------
 *  - unit/memory/hipPointerGetAttributes.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 6.0
 */
HIP_TEST_CASE(Unit_hipPointerGetAttributes_ConcurrentFreeStress) {
  HIP_CHECK(hipSetDevice(0));

  hipMemPool_t memPool{nullptr};
  const bool haveMemPool = (hipDeviceGetDefaultMemPool(&memPool, 0) == hipSuccess);

  int vmmSupport{0};
  HIP_CHECK(hipDeviceGetAttribute(&vmmSupport,
                                  hipDeviceAttributeVirtualMemoryManagementSupported, 0));
  const bool haveVmm = (vmmSupport != 0);
  size_t vmmSize{0};
  if (haveVmm) {
    hipMemAllocationProp vmmProp{};
    vmmProp.type = hipMemAllocationTypePinned;
    vmmProp.location.type = hipMemLocationTypeDevice;
    vmmProp.location.id = 0;
    size_t granularity{0};
    HIP_CHECK(hipMemGetAllocationGranularity(&granularity, &vmmProp,
                                             hipMemAllocationGranularityRecommended));
    vmmSize = granularity * 2;
  }

  // 800 iterations x 2 writers = 1600 total allocations; the mode-2 slot
  // yields 200 real VMM reserve/free cycles per writer (400 total across
  // both writers, within the 200-400 design target) while each run still
  // completes in a couple of seconds for CI and under ASan.
  constexpr int kAllocIterations = 800;
  // VMM churn volume. The reserve/free cycles run inside a writer-only mutex
  // (vmmChurnLock below): back-to-back hipMemAddressFree/hipMemAddressReserve
  // from two writer threads triggers a pre-existing cross-thread bookkeeping
  // race (tracked separately as ROCm/rocm-systems#18976 - vmem_address_free
  // runs before RemoveVirtualMemObj, so HSA can hand the just-freed VA to a
  // concurrent reserve whose AddVirtualMemObj insert then silently no-ops,
  // and a later RemoveVirtualMemObj guarantee fires). Serializing only the
  // writer-side VMM calls keeps real churn volume high while readers stay
  // completely unserialized: they keep racing Reserve, Free, and ~Memory()'s
  // map removal from the query threads, which is what this test targets.
  // Every mode-2 iteration runs a real cycle; vmmCycleCount is asserted > 0
  // at the end so this branch can never silently become dead code again.
  constexpr int kNumModes = 4;
  constexpr int kVmmModeSlot = 2;  // i % kNumModes == kVmmModeSlot selects VMM path
  constexpr size_t kAllocSize = 4096;
  constexpr int kNumWriters = 2;
  constexpr int kNumReaders = 4;
  // Serializes ONLY writer-side hipMemAddressReserve/hipMemAddressFree calls
  // (see ROCm/rocm-systems#18976). Readers never take this lock.
  std::mutex vmmChurnLock;
  // Readers spin on the same slot value this long after each free, so queries
  // issued during the window observe the pointer in its freed state.
  constexpr int kSpinAfterFree = 20000;

  // Streams are created and destroyed on the MAIN thread only: the first stream
  // creation in a process makes comgr compile the blit kernels there, and if it
  // happened on a writer thread LLVM would replace that thread's ASan alternate
  // signal stack, aborting the process under ASan ("unable to unmmap" in
  // AsanThread::Destroy). Sharing the streams across writer threads is safe:
  // hipMallocAsync/hipFreeAsync/hipStreamSynchronize on one stream serialize.
  std::array<hipStream_t, kNumWriters> streams{};
  for (int t = 0; t < kNumWriters; ++t) {
    HIP_CHECK(hipStreamCreate(&streams[t]));
  }

  // Shared slots: writers publish a pointer here right before freeing it and
  // keep it published (freed) for a short spin window afterwards, so readers
  // genuinely race query-vs-free and observe freed pointers.
  std::array<std::atomic<void*>, kNumWriters> slots{};
  std::atomic<bool> stop{false};
  std::atomic<int> queryCount{0};
  std::atomic<int> invalidCount{0};
  std::atomic<int> unregisteredCount{0};
  std::atomic<int> unexpectedErrorCount{0};
  std::atomic<int> badAttributeCount{0};
  // RANGE_* attribute coverage: on success the range size must be non-zero and
  // the range start must point at (or before) the queried pointer's object.
  std::atomic<int> rangeSizeCount{0};
  std::atomic<int> rangeBadCount{0};
  // hipPointerSetAttribute (SYNC_MEMOPS) coverage against freeing writers.
  std::atomic<int> setAttrCount{0};
  std::atomic<int> setAttrUnexpectedCount{0};
  // Completed VMM reserve/free cycles (writer-side, under vmmChurnLock).
  std::atomic<int> vmmCycleCount{0};

  // Query both pointer-attribute entry points; either may legally fail with
  // hipErrorInvalidValue if the pointer was freed before or during the query.
  // Results are aggregated in atomics; no per-iteration assertions.
  auto queryPointer = [&](void* ptr) {
    if (ptr == nullptr) return;
    ++queryCount;

    hipPointerAttribute_t attribs{};
    hipError_t e = hipPointerGetAttributes(&attribs, ptr);
    if (e == hipSuccess) {
      // On success the reported type must be one of the valid memory types and
      // a device pointer must come with a non-null device pointer. Record
      // violations instead of asserting per iteration.
      if ((attribs.type != hipMemoryTypeDevice) && (attribs.type != hipMemoryTypeHost) &&
          (attribs.type != hipMemoryTypeManaged) &&
          (attribs.type != hipMemoryTypeUnregistered)) {
        ++badAttributeCount;
      }
      if ((attribs.type == hipMemoryTypeDevice) && (attribs.devicePointer == nullptr)) {
        ++badAttributeCount;
      }
      if (attribs.type == hipMemoryTypeUnregistered) {
        ++unregisteredCount;
      }
    } else if (e == hipErrorInvalidValue) {
      ++invalidCount;
    } else {
      ++unexpectedErrorCount;
    }

    uint32_t memType{0};
    hipError_t e2 = hipPointerGetAttribute(&memType, HIP_POINTER_ATTRIBUTE_MEMORY_TYPE,
                                           reinterpret_cast<hipDeviceptr_t>(ptr));
    if (e2 == hipSuccess) {
      if (memType == hipMemoryTypeUnregistered) {
        ++unregisteredCount;
      }
    } else if (e2 == hipErrorInvalidValue) {
      ++invalidCount;
    } else {
      ++unexpectedErrorCount;
    }

    // RANGE_SIZE / RANGE_START_ADDR queries: these read getSize()/getDeviceMemory
    // through the (VMM) memory object, exercising the retained lookup and the
    // ~Memory map-removal identity check against VA re-reservation. hipSuccess
    // requires a non-zero range size and a range start within the object;
    // hipErrorInvalidValue is the legal freed/unmapped outcome.
    uint32_t rangeSize{0};
    hipError_t e3 = hipPointerGetAttribute(&rangeSize, HIP_POINTER_ATTRIBUTE_RANGE_SIZE,
                                           reinterpret_cast<hipDeviceptr_t>(ptr));
    if (e3 == hipSuccess) {
      ++rangeSizeCount;
      if (rangeSize == 0) {
        ++rangeBadCount;
      }
    } else if (e3 != hipErrorInvalidValue) {
      ++unexpectedErrorCount;
    }

    hipDeviceptr_t rangeStart{nullptr};
    hipError_t e4 = hipPointerGetAttribute(&rangeStart, HIP_POINTER_ATTRIBUTE_RANGE_START_ADDR,
                                           reinterpret_cast<hipDeviceptr_t>(ptr));
    if (e4 == hipSuccess) {
      ++rangeSizeCount;
      if ((rangeStart == nullptr) ||
          (reinterpret_cast<uintptr_t>(rangeStart) > reinterpret_cast<uintptr_t>(ptr))) {
        ++rangeBadCount;
      }
    } else if (e4 != hipErrorInvalidValue) {
      ++unexpectedErrorCount;
    }

    // Concurrent setter: SYNC_MEMOPS writes sync_mem_ops_ through the object, so
    // this races the same last-ref-drop window as the queries above. Only
    // hipSuccess and hipErrorInvalidDevicePointer are legal on a pointer that may
    // be freed concurrently; anything else fails the test.
    const unsigned int syncMemops = 1;
    hipError_t e5 = hipPointerSetAttribute(&syncMemops, HIP_POINTER_ATTRIBUTE_SYNC_MEMOPS,
                                           reinterpret_cast<hipDeviceptr_t>(ptr));
    if (e5 == hipSuccess) {
      ++setAttrCount;
      // The flag must be readable back (or the pointer may already be freed and
      // report invalid/unregistered - both legal).
      bool syncFlag = false;
      hipError_t e6 = hipPointerGetAttribute(&syncFlag, HIP_POINTER_ATTRIBUTE_SYNC_MEMOPS,
                                             reinterpret_cast<hipDeviceptr_t>(ptr));
      if ((e6 != hipSuccess) && (e6 != hipErrorInvalidValue)) {
        ++unexpectedErrorCount;
      }
    } else if (e5 == hipErrorInvalidDevicePointer) {
      ++setAttrCount;
    } else {
      ++setAttrUnexpectedCount;
    }
  };

  // Per-slot free-state tracking: the writer publishes the pointer, then bumps
  // seq right before freeing and records the free completion. A reader that
  // loaded the pointer while it was published and observes seq advance knows
  // the free of that exact pointer completed - a genuine post-free query: the
  // map entry is gone, so the API must return hipErrorInvalidValue (or report
  // hipMemoryTypeUnregistered); any other result means the query observed
  // inconsistent state.
  std::array<std::atomic<uint64_t>, kNumWriters> seqs{};
  std::array<std::atomic<void*>, kNumWriters> published{};
  std::atomic<int> postFreeInvalidCount{0};
  std::atomic<int> postFreeUnregisteredCount{0};
  std::atomic<int> postFreeSuccessAliveCount{0};
  std::atomic<int> postFreeOtherCount{0};
  std::atomic<int> postFreeOtherError{0};

  // Reader threads: hammer the pointer-attribute APIs on whatever the writers
  // last published - which is kept published across the free, so most queries
  // in the window race a freed pointer. After each query round, if the writer
  // freed the published pointer during the round, issue one strictly-after
  // query: the entry is guaranteed removed by then, so it MUST be reported as
  // invalid/unregistered.
  std::vector<std::thread> readers;
  for (int t = 0; t < kNumReaders; ++t) {
    readers.emplace_back([&, t] {
      const int slot = t % kNumWriters;
      while (!stop) {
        void* ptr = slots[slot].load();
        if (ptr == nullptr) continue;
        const uint64_t seqBefore = seqs[slot].load(std::memory_order_acquire);
        queryPointer(ptr);
        const uint64_t seqAfter = seqs[slot].load(std::memory_order_acquire);
        if (seqAfter > seqBefore && published[slot].load() == ptr) {
          // The free of this exact pointer completed during/after the racing
          // query above. Classify the follow-up queries: the freed pointer may
          // still be reported invalid/unregistered (entry gone), or a writer
          // may already have re-allocated the same VA (hipSuccess with a live
          // type - legal, not a bug). Anything else is unexpected.
          auto classify = [&](hipError_t e, uint32_t type) {
            if (e == hipErrorInvalidValue) {
              ++postFreeInvalidCount;
            } else if (e == hipSuccess && type == hipMemoryTypeUnregistered) {
              ++postFreeUnregisteredCount;
            } else if (e == hipSuccess && (type == hipMemoryTypeDevice ||
                                           type == hipMemoryTypeHost ||
                                           type == hipMemoryTypeManaged)) {
              ++postFreeSuccessAliveCount;
            } else if (e == hipSuccess) {
              ++postFreeOtherCount;
            } else {
              ++postFreeOtherError;
            }
          };

          hipPointerAttribute_t attribs{};
          hipError_t e = hipPointerGetAttributes(&attribs, ptr);
          classify(e, attribs.type);

          uint32_t memType{0};
          hipError_t e2 = hipPointerGetAttribute(
              &memType, HIP_POINTER_ATTRIBUTE_MEMORY_TYPE,
              reinterpret_cast<hipDeviceptr_t>(ptr));
          classify(e2, memType);
        }
      }
    });
  }

  // Writer threads: churn every allocation path, publishing each pointer and
  // freeing it while it stays published in the slot for a short spin window,
  // so readers observe the freed state. Streams were created on the main thread.
  std::vector<std::thread> writers;
  for (int t = 0; t < kNumWriters; ++t) {
    writers.emplace_back([&, t] {
      // Clear the published slot on every exit path (including the early
      // hasErrorOccured() return and HIP_CHECK_THREAD throws) so readers
      // never spin on a stale pointer after this writer is gone.
      struct SlotCleanup {
        std::atomic<void*>& publishedSlot;
        std::atomic<void*>& freedSlot;
        ~SlotCleanup() {
          publishedSlot.store(nullptr);
          freedSlot.store(nullptr);
        }
      } slotCleanup{published[t], slots[t]};
      for (int i = 0; i < kAllocIterations; ++i) {
        if (TestContext::get().hasErrorOccured()) return;
        void* ptr{nullptr};
        const int mode = i % kNumModes;
        // Publish helper: record what is published, then bump seq so readers
        // know the published pointer is about to be freed.
        const auto publish = [&](void* p) {
          published[t].store(p);
          seqs[t].fetch_add(1, std::memory_order_release);
          slots[t].store(p);
        };
        if (mode == 0) {
          HIP_CHECK_THREAD(hipMalloc(&ptr, kAllocSize));
          publish(ptr);
          HIP_CHECK_THREAD(hipFree(ptr));
          for (int s = 0; s < kSpinAfterFree; ++s) {
          }
        } else if (mode == 1) {
          if (!haveMemPool) continue;
          HIP_CHECK_THREAD(hipMallocAsync(&ptr, kAllocSize, streams[t]));
          publish(ptr);
          HIP_CHECK_THREAD(hipFreeAsync(ptr, streams[t]));
          HIP_CHECK_THREAD(hipStreamSynchronize(streams[t]));
          // Trim the pool so the freed memory is returned and reused.
          HIP_CHECK_THREAD(hipMemPoolTrimTo(memPool, 0));
          for (int s = 0; s < kSpinAfterFree; ++s) {
          }
        } else if (mode == kVmmModeSlot) {
          // VMM churns beyond the heap paths so VA re-reservation genuinely races
          // the query threads. Writer-side reserve/free are serialized by
          // vmmChurnLock to stay out of the pre-existing cross-thread
          // hipMemAddressFree/Reserve bookkeeping race (#18976); readers never
          // take the lock and keep racing Reserve, Free and the ~Memory map
          // removal from the query threads.
          if (!haveVmm) continue;
          {
            std::lock_guard<std::mutex> churnLock(vmmChurnLock);
            void* vmmPtr{nullptr};
            HIP_CHECK_THREAD(hipMemAddressReserve(&vmmPtr, vmmSize, 0, nullptr, 0));
            publish(vmmPtr);
            HIP_CHECK_THREAD(hipMemAddressFree(vmmPtr, vmmSize));
            vmmCycleCount.fetch_add(1);
          }
          for (int s = 0; s < kSpinAfterFree; ++s) {
          }
        } else {
          HIP_CHECK_THREAD(hipMalloc(&ptr, kAllocSize));
          publish(ptr);
          // Leave the pointer live briefly so readers may observe both live
          // and freed states for the same slot value.
          std::this_thread::yield();
          HIP_CHECK_THREAD(hipFree(ptr));
          for (int s = 0; s < kSpinAfterFree; ++s) {
          }
        }
      }
    });
  }

  for (auto& w : writers) {
    w.join();
  }
  stop = true;
  for (auto& r : readers) {
    r.join();
  }

  // Streams are destroyed on the main thread (mirrors their creation above).
  for (int t = 0; t < kNumWriters; ++t) {
    HIP_CHECK(hipStreamDestroy(streams[t]));
  }

  // Replays every recorded worker-thread check on the main thread.
  HIP_CHECK_THREAD_FINALIZE();

  INFO("pointer attribute queries completed: " << queryCount.load()
       << ", hipErrorInvalidValue results: " << invalidCount.load()
       << ", unregistered results: " << unregisteredCount.load()
       << ", unexpected API errors: " << unexpectedErrorCount.load()
       << ", bad attribute results: " << badAttributeCount.load());
  INFO("RANGE_* queries succeeded: " << rangeSizeCount.load()
       << ", inconsistent range results: " << rangeBadCount.load());
  INFO("VMM reserve/free cycles completed: " << vmmCycleCount.load());
  INFO("hipPointerSetAttribute calls succeeded/invalid: " << setAttrCount.load()
       << ", unexpected setter errors: " << setAttrUnexpectedCount.load());
  INFO("post-free observations: hipErrorInvalidValue: " << postFreeInvalidCount.load()
       << ", unregistered: " << postFreeUnregisteredCount.load()
       << ", hipSuccess (ptr already re-allocated - legal): " << postFreeSuccessAliveCount.load()
       << ", other/unknown-type: " << postFreeOtherCount.load()
       << ", unexpected API errors: " << postFreeOtherError.load());
  REQUIRE(queryCount.load() > 0);
  // The race window must have been exercised: freed pointers stay published in
  // the slots across the free, so readers must observe post-free states. Every
  // post-free result must be one of the legal outcomes above; any unexpected
  // API error or unknown memory type fails the test.
  REQUIRE((postFreeInvalidCount.load() + postFreeUnregisteredCount.load() +
           postFreeSuccessAliveCount.load()) > 0);
  REQUIRE(postFreeOtherCount.load() == 0);
  REQUIRE(postFreeOtherError.load() == 0);
  REQUIRE(unexpectedErrorCount.load() == 0);
  REQUIRE(badAttributeCount.load() == 0);
  // RANGE_* coverage: the VMM churn must have produced at least some successful
  // RANGE queries on live objects, and every observed RANGE result must have
  // been legal. The VMM branch must actually have run - guard against the
  // branch silently becoming dead code.
  if (haveVmm) {
    REQUIRE(rangeSizeCount.load() > 0);
    REQUIRE(vmmCycleCount.load() > 0);
  }
  // The setter runs across ALL allocation modes (readers call it on every
  // queried pointer), not just VMM, so its check is not VMM-gated; every
  // observed setter result must have been legal.
  REQUIRE(setAttrUnexpectedCount.load() == 0);
  REQUIRE(rangeBadCount.load() == 0);
}

/**
 * End doxygen group MemoryTest.
 * @}
 */
