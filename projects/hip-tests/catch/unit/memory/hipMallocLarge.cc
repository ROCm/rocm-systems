/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

/*
Large-size and memory-pressure tests for the allocation APIs: hipMalloc, hipExtMallocWithFlags,
hipMallocFromPoolAsync, hipMallocPitch, hipMemAllocPitch, hipMalloc3D, hipHostMalloc,
hipHostAlloc, hipMallocHost and hipMemAllocHost.

The large cases allocate more than 4 GiB and check that every byte of the allocation is backed
and distinct: the whole allocation is filled with a pattern that has no power-of-two period and
read back, so missing, aliased or truncated backing is detected. The pressure cases allocate
close to the free device memory and check that hipMemGetInfo agrees with what can be allocated,
that running out of memory is reported cleanly, and that freeing returns the memory.
*/

#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

#include <hip_test_common.hh>
#include <large_memory_common.hh>
#include <resource_guards.hh>

namespace {
using large_memory::kGiB;
using large_memory::kMiB;

// 4 GiB + 5: an odd size past 2^32.
constexpr size_t kLargeBytes = 4 * kGiB + 5;
// Row width and height of the pitched allocations: 65539 x 65540 bytes is just over 4 GiB.
// hipMemAllocPitch needs a width that is a multiple of its element size, so it uses 65540.
constexpr size_t kPitchedWidth = 65539;
constexpr size_t kPitchedHeight = 65540;
// 65539 x 1024 x 65 bytes, about 4.06 GiB.
constexpr size_t kVolumeHeight = 1024;
constexpr size_t kVolumeDepth = 65;

enum class DeviceApi {
  kMalloc,
  kExtMallocDefault,
  kExtMallocFinegrained,
  kExtMallocUncached,
  kMallocFromPoolAsync,
  kMallocPitch,
  kMemAllocPitch,
  kMalloc3D,
};

const char* ApiName(DeviceApi api) {
  switch (api) {
    case DeviceApi::kMalloc:
      return "hipMalloc";
    case DeviceApi::kExtMallocDefault:
      return "hipExtMallocWithFlags(hipDeviceMallocDefault)";
    case DeviceApi::kExtMallocFinegrained:
      return "hipExtMallocWithFlags(hipDeviceMallocFinegrained)";
    case DeviceApi::kExtMallocUncached:
      return "hipExtMallocWithFlags(hipDeviceMallocUncached)";
    case DeviceApi::kMallocFromPoolAsync:
      return "hipMallocFromPoolAsync";
    case DeviceApi::kMallocPitch:
      return "hipMallocPitch";
    case DeviceApi::kMemAllocPitch:
      return "hipMemAllocPitch";
    case DeviceApi::kMalloc3D:
      return "hipMalloc3D";
  }
  return "unknown";
}

// One device allocation, freed on destruction. `bytes` is the usable size: for pitched
// allocations, the pitch times the number of rows.
class DeviceAllocation {
 public:
  // Allocates about `bytes` with a linear API, or a pitched region of about `bytes` with a
  // pitched API, and returns hipErrorOutOfMemory (without failing) when the allocation does not
  // fit. Any other error fails the test.
  static hipError_t Create(DeviceApi api, size_t bytes, hipStream_t stream,
                           std::unique_ptr<DeviceAllocation>* out) {
    auto allocation = std::unique_ptr<DeviceAllocation>(new DeviceAllocation(api, stream));
    const hipError_t status = allocation->Allocate(bytes);
    if (status == hipErrorOutOfMemory) {
      // The failure is reported once by hipGetLastError, then cleared.
      REQUIRE(hipGetLastError() == hipErrorOutOfMemory);
      REQUIRE(hipGetLastError() == hipSuccess);
      return status;
    }
    HIP_CHECK(status);
    *out = std::move(allocation);
    return hipSuccess;
  }

  ~DeviceAllocation() {
    // Nothing to free after a failed allocation, and hipFreeAsync(nullptr) is an error.
    if (ptr_ == nullptr) {
      return;
    }
    if (api_ == DeviceApi::kMallocFromPoolAsync) {
      static_cast<void>(hipFreeAsync(ptr_, stream_));
      static_cast<void>(hipStreamSynchronize(stream_));
    } else {
      static_cast<void>(hipFree(ptr_));
    }
  }

  DeviceAllocation(const DeviceAllocation&) = delete;
  DeviceAllocation& operator=(const DeviceAllocation&) = delete;

  unsigned char* ptr() const { return ptr_; }
  size_t bytes() const { return bytes_; }
  size_t width() const { return width_; }
  size_t pitch() const { return pitch_; }
  // How far the usable size may fall short of the requested size: a pitched allocation holds
  // whole rows, and a hipMalloc3D allocation whole layers of kVolumeHeight rows.
  size_t max_shortfall() const { return max_shortfall_; }

 private:
  DeviceAllocation(DeviceApi api, hipStream_t stream) : api_(api), stream_(stream) {}

  hipError_t Allocate(size_t bytes) {
    void* ptr = nullptr;
    hipError_t status = hipSuccess;
    width_ = bytes;
    pitch_ = bytes;
    size_t rows = 1;
    switch (api_) {
      case DeviceApi::kMalloc:
        status = hipMalloc(&ptr, bytes);
        break;
#if HT_AMD
      case DeviceApi::kExtMallocDefault:
        status = hipExtMallocWithFlags(&ptr, bytes, hipDeviceMallocDefault);
        break;
      case DeviceApi::kExtMallocFinegrained:
        status = hipExtMallocWithFlags(&ptr, bytes, hipDeviceMallocFinegrained);
        break;
      case DeviceApi::kExtMallocUncached:
        status = hipExtMallocWithFlags(&ptr, bytes, hipDeviceMallocUncached);
        break;
#else
      // hipExtMallocWithFlags is AMD only; the tests do not generate these APIs elsewhere.
      case DeviceApi::kExtMallocDefault:
      case DeviceApi::kExtMallocFinegrained:
      case DeviceApi::kExtMallocUncached:
        status = hipErrorNotSupported;
        break;
#endif
      case DeviceApi::kMallocFromPoolAsync: {
        int device = 0;
        hipMemPool_t pool = nullptr;
        HIP_CHECK(hipGetDevice(&device));
        HIP_CHECK(hipDeviceGetDefaultMemPool(&pool, device));
        status = hipMallocFromPoolAsync(&ptr, bytes, pool, stream_);
        if (status == hipSuccess) {
          HIP_CHECK(hipStreamSynchronize(stream_));
        }
        break;
      }
      case DeviceApi::kMallocPitch:
        width_ = kPitchedWidth;
        rows = bytes / kPitchedWidth;
        status = hipMallocPitch(&ptr, &pitch_, width_, rows);
        max_shortfall_ = pitch_;
        break;
      case DeviceApi::kMemAllocPitch:
        width_ = kPitchedWidth + 1;
        rows = bytes / width_;
        status = hipMemAllocPitch(reinterpret_cast<hipDeviceptr_t*>(&ptr), &pitch_, width_, rows,
                                  4);
        max_shortfall_ = pitch_;
        break;
      case DeviceApi::kMalloc3D: {
        width_ = kPitchedWidth;
        rows = bytes / kPitchedWidth;
        // Split the rows into layers of kVolumeHeight rows.
        const size_t depth = std::max<size_t>(1, rows / kVolumeHeight);
        hipPitchedPtr pitched{};
        status = hipMalloc3D(&pitched, make_hipExtent(width_, kVolumeHeight, depth));
        ptr = pitched.ptr;
        pitch_ = pitched.pitch;
        rows = kVolumeHeight * depth;
        max_shortfall_ = pitch_ * kVolumeHeight;
        break;
      }
    }
    ptr_ = static_cast<unsigned char*>(ptr);
    bytes_ = pitch_ * rows;
    return status;
  }

  DeviceApi api_;
  hipStream_t stream_;
  unsigned char* ptr_ = nullptr;
  size_t bytes_ = 0;
  size_t width_ = 0;
  size_t pitch_ = 0;
  size_t max_shortfall_ = 0;
};

// Fills `bytes` of device memory with the pattern for `salt`.
void FillDevice(unsigned char* ptr, size_t bytes, unsigned int salt) {
  large_memory::FillPattern<<<4096, 256>>>(ptr, bytes, salt);
  HIP_CHECK(hipGetLastError());
}

// Returns the number of bytes of device memory that differ from the pattern for `salt`.
unsigned long long CountDevicePatternMismatches(const unsigned char* ptr, size_t bytes,
                                                unsigned int salt) {
  large_memory::MismatchCounter bad;
  large_memory::CountLinearMismatches<<<4096, 256>>>(ptr, bytes, 0, bytes, 0, salt, bad.ptr());
  HIP_CHECK(hipGetLastError());
  return bad.Read();
}

// Allocates `bytes` with `api`, checks the pitch for pitched APIs, and fills and verifies every
// usable byte of the allocation on the device.
void CheckDeviceAllocation(DeviceApi api, size_t bytes) {
  INFO(ApiName(api) << " bytes " << bytes);
  large_memory::RequireFreeDeviceMemory(bytes + 64 * kMiB);
  StreamGuard stream(Streams::created);
  std::unique_ptr<DeviceAllocation> allocation;
  if (DeviceAllocation::Create(api, bytes, stream.stream(), &allocation) == hipErrorOutOfMemory) {
    HIP_SKIP_TEST("Device allocation failed with hipErrorOutOfMemory");
  }
  INFO("width " << allocation->width() << " pitch " << allocation->pitch() << " usable "
                << allocation->bytes());
  REQUIRE(allocation->ptr() != nullptr);
  REQUIRE(allocation->pitch() >= allocation->width());
  REQUIRE(allocation->bytes() + allocation->max_shortfall() >= bytes);

  const auto salt = static_cast<unsigned int>(allocation->bytes());
  FillDevice(allocation->ptr(), allocation->bytes(), salt);
  REQUIRE(CountDevicePatternMismatches(allocation->ptr(), allocation->bytes(), salt) == 0);
}

// Host allocation APIs.
enum class HostApi {
  kHostMallocDefault,
  kHostMallocMapped,
  kHostMallocNonCoherent,
  kHostAllocDefault,
  kHostAllocMapped,
  kMallocHost,
  kMemAllocHost,
};

const char* ApiName(HostApi api) {
  switch (api) {
    case HostApi::kHostMallocDefault:
      return "hipHostMalloc(hipHostMallocDefault)";
    case HostApi::kHostMallocMapped:
      return "hipHostMalloc(hipHostMallocMapped)";
    case HostApi::kHostMallocNonCoherent:
      return "hipHostMalloc(hipHostMallocNonCoherent)";
    case HostApi::kHostAllocDefault:
      return "hipHostAlloc(hipHostAllocDefault)";
    case HostApi::kHostAllocMapped:
      return "hipHostAlloc(hipHostAllocMapped)";
    case HostApi::kMallocHost:
      return "hipMallocHost";
    case HostApi::kMemAllocHost:
      return "hipMemAllocHost";
  }
  return "unknown";
}

hipError_t HostAllocate(HostApi api, void** ptr, size_t bytes) {
  switch (api) {
    case HostApi::kHostMallocDefault:
      return hipHostMalloc(ptr, bytes, hipHostMallocDefault);
    case HostApi::kHostMallocMapped:
      return hipHostMalloc(ptr, bytes, hipHostMallocMapped);
    case HostApi::kHostMallocNonCoherent:
      return hipHostMalloc(ptr, bytes, hipHostMallocNonCoherent);
    case HostApi::kHostAllocDefault:
      return hipHostAlloc(ptr, bytes, hipHostAllocDefault);
    case HostApi::kHostAllocMapped:
      return hipHostAlloc(ptr, bytes, hipHostAllocMapped);
    case HostApi::kMallocHost:
      return hipMallocHost(ptr, bytes);
    case HostApi::kMemAllocHost:
      return hipMemAllocHost(ptr, bytes);
  }
  return hipErrorInvalidValue;
}

// Pinned host memory from one of the host allocation APIs, freed on destruction.
class HostAllocation {
 public:
  HostAllocation(HostApi api, size_t bytes) {
    const hipError_t status = HostAllocate(api, reinterpret_cast<void**>(&ptr_), bytes);
    if (status == hipErrorOutOfMemory) {
      static_cast<void>(hipGetLastError());
      HIP_SKIP_TEST("Pinned host allocation failed with hipErrorOutOfMemory");
    }
    HIP_CHECK(status);
  }
  ~HostAllocation() { static_cast<void>(hipHostFree(ptr_)); }
  HostAllocation(const HostAllocation&) = delete;
  HostAllocation& operator=(const HostAllocation&) = delete;
  unsigned char* ptr() const { return ptr_; }

 private:
  unsigned char* ptr_ = nullptr;
};

// hipMemGetInfo free memory, in bytes.
size_t FreeDeviceMemory() {
  size_t free_mem = 0, total_mem = 0;
  HIP_CHECK(hipMemGetInfo(&free_mem, &total_mem));
  return free_mem;
}

// Fraction of the free device memory that hipMemGetInfo reports, in percent, that must be
// allocatable before hipMalloc runs out of memory.
constexpr size_t kAllocatablePercent = 90;
// How far hipMemGetInfo may drift from the expected free memory, to allow for runtime
// allocations made alongside the test's own.
constexpr size_t kMemGetInfoSlack = 256 * kMiB;
// Device memory held back while filling the device, so the chunks can be verified afterwards.
constexpr size_t kVerifyHeadroom = 64 * kMiB;
}  // namespace

/**
 * Test Description
 * ------------------------
 *  - Allocates just over 4 GiB with each device allocation API: 4 GiB + 5 bytes with hipMalloc,
 *    hipExtMallocWithFlags (default, fine-grained and uncached) and hipMallocFromPoolAsync from
 *    the default pool; 65539 x 65540 bytes with hipMallocPitch and hipMemAllocPitch; and a
 *    65539 x 1024 x 65 volume with hipMalloc3D. Checks that the pitch is at least the width, and
 *    fills and verifies every usable byte on the device. hipExtMallocWithFlags is tested on AMD
 *    only.
 * Test source
 * ------------------------
 *  - unit/memory/hipMallocLarge.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 7.2
 */
HIP_TEST_CASE(Unit_hipMallocLarge_DeviceApis) {
#if HT_AMD
  const DeviceApi api = GENERATE(DeviceApi::kMalloc, DeviceApi::kExtMallocDefault,
                                 DeviceApi::kExtMallocFinegrained, DeviceApi::kExtMallocUncached,
                                 DeviceApi::kMallocFromPoolAsync, DeviceApi::kMallocPitch,
                                 DeviceApi::kMemAllocPitch, DeviceApi::kMalloc3D);
#else
  const DeviceApi api = GENERATE(DeviceApi::kMalloc, DeviceApi::kMallocFromPoolAsync,
                                 DeviceApi::kMallocPitch, DeviceApi::kMemAllocPitch,
                                 DeviceApi::kMalloc3D);
#endif
  size_t bytes = kLargeBytes;
  if (api == DeviceApi::kMallocPitch || api == DeviceApi::kMemAllocPitch) {
    bytes = kPitchedWidth * kPitchedHeight;
  } else if (api == DeviceApi::kMalloc3D) {
    bytes = kPitchedWidth * kVolumeHeight * kVolumeDepth;
  }
  CheckDeviceAllocation(api, bytes);
}

/**
 * Test Description
 * ------------------------
 *  - Allocates 4 GiB + 5 bytes of pinned host memory with each host allocation API
 *    (hipHostMalloc with default, mapped and non-coherent flags, hipHostAlloc with default and
 *    mapped flags, hipMallocHost and hipMemAllocHost). Writes a pattern on the host and
 *    verifies it on the device through the device pointer, then writes a second pattern on the
 *    device and verifies it on the host, so every byte is checked in both directions.
 * Test source
 * ------------------------
 *  - unit/memory/hipMallocLarge.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 7.2
 */
HIP_TEST_CASE(Unit_hipHostMallocLarge_HostApis) {
  const HostApi api =
      GENERATE(HostApi::kHostMallocDefault, HostApi::kHostMallocMapped,
               HostApi::kHostMallocNonCoherent, HostApi::kHostAllocDefault,
               HostApi::kHostAllocMapped, HostApi::kMallocHost, HostApi::kMemAllocHost);
  INFO(ApiName(api) << " bytes " << kLargeBytes);
  large_memory::RequireFreeHostMemory(kLargeBytes);
  HostAllocation host(api, kLargeBytes);
  unsigned char* device_view = nullptr;
  HIP_CHECK(hipHostGetDevicePointer(reinterpret_cast<void**>(&device_view), host.ptr(), 0));

  constexpr unsigned int kHostSalt = 0x11;
  large_memory::FillHostPattern(host.ptr(), kLargeBytes, kHostSalt);
  REQUIRE(CountDevicePatternMismatches(device_view, kLargeBytes, kHostSalt) == 0);

  constexpr unsigned int kDeviceSalt = 0x22;
  FillDevice(device_view, kLargeBytes, kDeviceSalt);
  HIP_CHECK(hipDeviceSynchronize());
  REQUIRE(large_memory::CountHostLinearMismatches(host.ptr(), kLargeBytes, 0, kLargeBytes, 0,
                                                  kDeviceSalt) == 0);
}

/**
 * Test Description
 * ------------------------
 *  - Allocates one buffer of about 80% of free device memory with each device allocation API,
 *    fills and verifies every usable byte on the device, frees it, and checks that
 *    hipMemGetInfo reports the memory as free again. hipExtMallocWithFlags is tested on AMD
 *    only.
 * Test source
 * ------------------------
 *  - unit/memory/hipMallocLarge.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 7.2
 */
HIP_TEST_CASE(Unit_hipMallocLarge_NearCapacity) {
#if HT_AMD
  const DeviceApi api = GENERATE(DeviceApi::kMalloc, DeviceApi::kExtMallocDefault,
                                 DeviceApi::kExtMallocFinegrained, DeviceApi::kExtMallocUncached,
                                 DeviceApi::kMallocFromPoolAsync, DeviceApi::kMallocPitch,
                                 DeviceApi::kMemAllocPitch, DeviceApi::kMalloc3D);
#else
  const DeviceApi api = GENERATE(DeviceApi::kMalloc, DeviceApi::kMallocFromPoolAsync,
                                 DeviceApi::kMallocPitch, DeviceApi::kMemAllocPitch,
                                 DeviceApi::kMalloc3D);
#endif
  const size_t free_before = FreeDeviceMemory();
  CheckDeviceAllocation(api, large_memory::NearCapacityBufferBytes(1));
  if (api == DeviceApi::kMallocFromPoolAsync) {
    // The pool may keep the freed memory until it is trimmed.
    int device = 0;
    hipMemPool_t pool = nullptr;
    HIP_CHECK(hipGetDevice(&device));
    HIP_CHECK(hipDeviceGetDefaultMemPool(&pool, device));
    HIP_CHECK(hipMemPoolTrimTo(pool, 0));
  }
  const size_t free_after = FreeDeviceMemory();
  INFO("free before " << free_before << " after " << free_after);
  REQUIRE(free_after + kMemGetInfoSlack >= free_before);
}

/**
 * Test Description
 * ------------------------
 *  - Allocates device memory in equal chunks (1/64 of the total, at least 256 MiB) with
 *    hipMalloc, hipExtMallocWithFlags (AMD only) or hipMallocFromPoolAsync until the allocation
 *    fails. Checks that:
 *    - the failure is hipErrorOutOfMemory, and hipGetLastError reports it once;
 *    - at least 90% of the free memory that hipMemGetInfo reported at the start was allocated;
 *    - after each allocation, hipMemGetInfo reports the free memory reduced by the chunk size,
 *      and it never reports less than a chunk free while an allocation still succeeds;
 *    - every chunk is backed and distinct (each is filled with its own pattern and verified
 *      after all are allocated);
 *    - after everything is freed, hipMemGetInfo reports the starting free memory again, and
 *      the same amount can be allocated a second time.
 * Test source
 * ------------------------
 *  - unit/memory/hipMallocLarge.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 7.2
 */
HIP_TEST_CASE(Unit_hipMallocLarge_FillUntilOutOfMemory) {
#if HT_AMD
  const DeviceApi api = GENERATE(DeviceApi::kMalloc, DeviceApi::kExtMallocDefault,
                                 DeviceApi::kMallocFromPoolAsync);
#else
  const DeviceApi api = GENERATE(DeviceApi::kMalloc, DeviceApi::kMallocFromPoolAsync);
#endif
  INFO(ApiName(api));
  size_t free_start = 0, total = 0;
  HIP_CHECK(hipMemGetInfo(&free_start, &total));
  const size_t chunk = std::max<size_t>(256 * kMiB, (total / 64) & ~(kMiB - 1));
  StreamGuard stream(Streams::created);
  int device = 0;
  hipMemPool_t pool = nullptr;
  HIP_CHECK(hipGetDevice(&device));
  HIP_CHECK(hipDeviceGetDefaultMemPool(&pool, device));
  INFO("total " << total << " free at start " << free_start << " chunk " << chunk);

  size_t allocated_first_round = 0;
  for (int round = 0; round < 2; ++round) {
    INFO("round " << round);
    // Verifying the chunks needs device memory (the kernels' code objects, the mismatch
    // counters), and none is left once the allocations fail. Reserve some first, and use it to
    // load both kernels; it is freed before the chunks are verified.
    std::optional<large_memory::SkippingDeviceAlloc> headroom;
    headroom.emplace(kVerifyHeadroom);
    FillDevice(headroom->ptr(), kVerifyHeadroom, 0);
    REQUIRE(CountDevicePatternMismatches(headroom->ptr(), kVerifyHeadroom, 0) == 0);
    std::vector<std::unique_ptr<DeviceAllocation>> chunks;
    size_t free_prev = FreeDeviceMemory();
    hipError_t status = hipSuccess;
    // Steps where hipMemGetInfo disagreed with the allocation, and the first of them.
    size_t accounting_errors = 0;
    std::string first_accounting_error;
    for (;;) {
      std::unique_ptr<DeviceAllocation> allocation;
      status = DeviceAllocation::Create(api, chunk, stream.stream(), &allocation);
      if (status != hipSuccess) {
        break;
      }
      chunks.push_back(std::move(allocation));
      const size_t free_now = FreeDeviceMemory();
      // The memory just allocated was free, so hipMemGetInfo must have reported it, and the
      // free memory must then drop by about one chunk.
      const bool reported = free_prev + kMemGetInfoSlack >= chunk;
      const bool dropped_by_chunk = free_prev < chunk ||
                                    (free_now + chunk <= free_prev + kMemGetInfoSlack &&
                                     free_now + chunk + kMemGetInfoSlack >= free_prev);
      if (!reported || !dropped_by_chunk) {
        if (accounting_errors++ == 0) {
          std::ostringstream message;
          message << "after " << chunks.size() << " chunks, hipMemGetInfo free went from "
                  << free_prev << " to " << free_now;
          first_accounting_error = message.str();
        }
      }
      free_prev = free_now;
    }
    REQUIRE(status == hipErrorOutOfMemory);
    INFO("chunks allocated " << chunks.size() << "; first hipMemGetInfo disagreement: "
                             << first_accounting_error);
    CHECK(accounting_errors == 0);
    const size_t allocated = chunks.size() * chunk;
    INFO("allocated " << allocated);
    if (round == 0) {
      allocated_first_round = allocated;
      CHECK(allocated >= free_start / 100 * kAllocatablePercent);
    } else {
      CHECK(allocated + chunk >= allocated_first_round);
    }

    headroom.reset();
    for (size_t i = 0; i < chunks.size(); ++i) {
      FillDevice(chunks[i]->ptr(), chunks[i]->bytes(), static_cast<unsigned int>(i));
    }
    size_t bad_chunks = 0;
    for (size_t i = 0; i < chunks.size(); ++i) {
      bad_chunks += CountDevicePatternMismatches(chunks[i]->ptr(), chunks[i]->bytes(),
                                                 static_cast<unsigned int>(i)) != 0;
    }
    REQUIRE(bad_chunks == 0);

    chunks.clear();
    if (api == DeviceApi::kMallocFromPoolAsync) {
      HIP_CHECK(hipMemPoolTrimTo(pool, 0));
    }
    const size_t free_end = FreeDeviceMemory();
    INFO("free after freeing everything " << free_end);
    CHECK(free_end + kMemGetInfoSlack >= free_start);
  }
}
