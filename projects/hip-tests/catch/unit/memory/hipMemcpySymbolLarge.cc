/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

/*
Large-size tests for hipMemcpyToSymbol, hipMemcpyToSymbolAsync, hipMemcpyFromSymbol and
hipMemcpyFromSymbolAsync.

The symbol is 1.5 GiB + 4099 bytes. Its size is fixed at compile time, so there is no
near-capacity case. It is not larger because a __device__ variable also has a host shadow of the
same size in the executable: on Windows an image of 2 GiB or more does not load, and at 4 GiB the
host section size wraps. This file is built as its own executable so that the symbol is only
allocated on the device while these tests run.
*/

#include <cstring>
#include <optional>

#include <hip_test_common.hh>
#include <large_memory_common.hh>
#include <resource_guards.hh>

namespace {
using large_memory::kGiB;
using large_memory::kGuard;
using large_memory::kSentinel;

constexpr size_t kSymbolBytes = 3 * (kGiB / 2) + 4099;
// Offsets into the symbol and into the source buffer that are not a multiple of any copy
// granularity.
constexpr size_t kSymbolOffset = 17;
constexpr size_t kSrcOffset = 3;
constexpr size_t kCopyBytes = kSymbolBytes - kSymbolOffset;

__device__ unsigned char gLargeSymbol[kSymbolBytes];

unsigned char* SymbolAddress() {
  void* ptr = nullptr;
  HIP_CHECK(hipGetSymbolAddress(&ptr, HIP_SYMBOL(gLargeSymbol)));
  return static_cast<unsigned char*>(ptr);
}

// Host (pageable or pinned) or device memory for the non-symbol side of a copy.
class Buffer {
 public:
  Buffer(size_t bytes, bool host, bool pinned) {
    if (host) {
      host_.emplace(bytes, pinned);
    } else {
      device_.emplace(bytes);
    }
  }
  unsigned char* ptr() const { return host_ ? host_->ptr() : device_->ptr(); }

 private:
  std::optional<large_memory::SkippingHostAlloc> host_;
  std::optional<large_memory::SkippingDeviceAlloc> device_;
};

// Skips unless the device can hold the symbol, then fails unless the symbol has its full size; a
// size truncated by the toolchain or the loader would make the offsets below invalid.
// The symbol is allocated when the code object loads, on the first symbol call, so a device that
// cannot hold it fails that call. The check uses total memory: once the code object is loaded,
// free memory no longer includes the symbol.
void RequireFullSymbolSize() {
  size_t free_mem = 0, total_mem = 0;
  HIP_CHECK(hipMemGetInfo(&free_mem, &total_mem));
  if (total_mem < kSymbolBytes + kGiB) {
    HIP_SKIP_TEST(HipTest::SkipReason::kNotEnoughFreeGpuMemory);
  }
  size_t size = 0;
  const hipError_t status = hipGetSymbolSize(&size, HIP_SYMBOL(gLargeSymbol));
  if (status == hipErrorOutOfMemory) {
    static_cast<void>(hipGetLastError());
    HIP_SKIP_TEST(HipTest::SkipReason::kNotEnoughFreeGpuMemory);
  }
  HIP_CHECK(status);
  REQUIRE(size == kSymbolBytes);
}
}  // namespace

/**
 * Test Description
 * ------------------------
 *  - Copies 1.5 GiB + 4082 bytes into a 1.5 GiB + 4099-byte __device__ symbol at an unaligned
 *    offset, from pageable host, pinned host and device memory, with hipMemcpyToSymbol and
 *    hipMemcpyToSymbolAsync. Verifies on the device that the copied range of the symbol matches
 *    the source and that the bytes before it are unchanged.
 * Test source
 * ------------------------
 *  - unit/memory/hipMemcpySymbolLarge.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 7.2
 */
HIP_TEST_CASE(Unit_hipMemcpyToSymbolLarge_AllSources) {
  const bool use_async = GENERATE(false, true);
  const int source = GENERATE(0, 1, 2);  // pageable host, pinned host, device
  const bool host = source != 2;
  const hipMemcpyKind kind = host ? hipMemcpyHostToDevice : hipMemcpyDeviceToDevice;
  INFO((use_async ? "hipMemcpyToSymbolAsync" : "hipMemcpyToSymbol") << " source " << source);
  const size_t src_total = kSrcOffset + kCopyBytes;
  const auto salt = static_cast<unsigned int>(kCopyBytes);

  RequireFullSymbolSize();
  if (host) {
    large_memory::RequireFreeHostMemory(src_total);
  } else {
    large_memory::RequireFreeDeviceMemory(src_total);
  }
  Buffer src(src_total, host, source == 1);
  StreamGuard stream(Streams::created);
  unsigned char* const symbol = SymbolAddress();

  if (host) {
    large_memory::FillHostPattern(src.ptr(), src_total, salt);
  } else {
    large_memory::FillPattern<<<4096, 256>>>(src.ptr(), src_total, salt);
    HIP_CHECK(hipGetLastError());
  }
  HIP_CHECK(hipMemset(symbol, kSentinel, kSymbolBytes));
  HIP_CHECK(hipDeviceSynchronize());

  if (use_async) {
    HIP_CHECK(hipMemcpyToSymbolAsync(HIP_SYMBOL(gLargeSymbol), src.ptr() + kSrcOffset, kCopyBytes,
                                     kSymbolOffset, kind, stream.stream()));
    HIP_CHECK(hipStreamSynchronize(stream.stream()));
  } else {
    HIP_CHECK(hipMemcpyToSymbol(HIP_SYMBOL(gLargeSymbol), src.ptr() + kSrcOffset, kCopyBytes,
                                kSymbolOffset, kind));
  }

  large_memory::MismatchCounter bad;
  large_memory::CountLinearMismatches<<<4096, 256>>>(symbol, kSymbolBytes, kSymbolOffset,
                                                     kCopyBytes, kSrcOffset, salt, bad.ptr());
  HIP_CHECK(hipGetLastError());
  REQUIRE(bad.Read() == 0);
}

/**
 * Test Description
 * ------------------------
 *  - Copies 1.5 GiB + 4082 bytes out of a 1.5 GiB + 4099-byte __device__ symbol from an
 *    unaligned offset, to pageable host, pinned host and device memory, with
 *    hipMemcpyFromSymbol and hipMemcpyFromSymbolAsync. Verifies that the copied range matches
 *    the symbol and that the guard bytes on both sides of the destination are unchanged.
 * Test source
 * ------------------------
 *  - unit/memory/hipMemcpySymbolLarge.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 7.2
 */
HIP_TEST_CASE(Unit_hipMemcpyFromSymbolLarge_AllDestinations) {
  const bool use_async = GENERATE(false, true);
  const int destination = GENERATE(0, 1, 2);  // pageable host, pinned host, device
  const bool host = destination != 2;
  const hipMemcpyKind kind = host ? hipMemcpyDeviceToHost : hipMemcpyDeviceToDevice;
  INFO((use_async ? "hipMemcpyFromSymbolAsync" : "hipMemcpyFromSymbol") << " destination "
                                                                         << destination);
  const size_t dst_total = kGuard + kCopyBytes + kGuard;
  const auto salt = static_cast<unsigned int>(kCopyBytes);

  RequireFullSymbolSize();
  if (host) {
    large_memory::RequireFreeHostMemory(dst_total);
  } else {
    large_memory::RequireFreeDeviceMemory(dst_total);
  }
  Buffer dst(dst_total, host, destination == 1);
  StreamGuard stream(Streams::created);

  large_memory::FillPattern<<<4096, 256>>>(SymbolAddress(), kSymbolBytes, salt);
  HIP_CHECK(hipGetLastError());
  if (host) {
    std::memset(dst.ptr(), kSentinel, dst_total);
  } else {
    HIP_CHECK(hipMemset(dst.ptr(), kSentinel, dst_total));
  }
  HIP_CHECK(hipDeviceSynchronize());

  if (use_async) {
    HIP_CHECK(hipMemcpyFromSymbolAsync(dst.ptr() + kGuard, HIP_SYMBOL(gLargeSymbol), kCopyBytes,
                                       kSymbolOffset, kind, stream.stream()));
    HIP_CHECK(hipStreamSynchronize(stream.stream()));
  } else {
    HIP_CHECK(hipMemcpyFromSymbol(dst.ptr() + kGuard, HIP_SYMBOL(gLargeSymbol), kCopyBytes,
                                  kSymbolOffset, kind));
  }

  unsigned long long bad = 0;
  if (host) {
    bad = large_memory::CountHostLinearMismatches(dst.ptr(), dst_total, kGuard, kCopyBytes,
                                                  kSymbolOffset, salt);
  } else {
    large_memory::MismatchCounter counter;
    large_memory::CountLinearMismatches<<<4096, 256>>>(dst.ptr(), dst_total, kGuard, kCopyBytes,
                                                       kSymbolOffset, salt, counter.ptr());
    HIP_CHECK(hipGetLastError());
    bad = counter.Read();
  }
  REQUIRE(bad == 0);
}
