/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

// Helpers for large-size (>= 4 GiB) and memory-pressure tests: a fill pattern with no
// power-of-two period, device-side verification kernels, and allocations that skip the test
// instead of failing it when memory runs out.

#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <thread>
#include <vector>

#include <hip_test_common.hh>
#include <hip_test_helper.hh>

namespace large_memory {

constexpr size_t kMiB = size_t{1} << 20;
constexpr size_t kGiB = size_t{1} << 30;
// Bytes kept untouched around a destination range so out-of-range writes are detected.
constexpr size_t kGuard = 4096;
constexpr unsigned char kSentinel = 0xA5;
// Fraction of free device memory the near-capacity cases use in total, in percent. The rest is
// headroom for runtime and scratch allocations.
constexpr size_t kNearCapacityPercent = 80;

// floor(2^64 / golden ratio), the 64-bit multiplicative-hash constant. The top byte of the
// product depends on every bit of the index, so the pattern has no power-of-two period and a
// source offset that is wrong by any amount (including one truncated at 2^32) is detected.
constexpr uint64_t kFillHashMultiplier = 0x9E3779B97F4A7C15ull;

__host__ __device__ inline unsigned char PatternByte(uint64_t index, unsigned int salt) {
  // Shift by 56 (64 - 8) to keep the top byte of the 64-bit product.
  return static_cast<unsigned char>((index * kFillHashMultiplier) >> 56) ^
         static_cast<unsigned char>(salt);
}

[[maybe_unused]] static __global__ void FillPattern(unsigned char* buf, size_t n,
                                                    unsigned int salt) {
  for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n;
       i += static_cast<size_t>(gridDim.x) * blockDim.x) {
    buf[i] = PatternByte(i, salt);
  }
}

// dst holds `total` bytes. Bytes in [dst_start, dst_start + len) must equal the pattern at
// src_start + (i - dst_start); all other bytes must still be the sentinel.
[[maybe_unused]] static __global__ void CountLinearMismatches(const unsigned char* dst,
                                                              size_t total, size_t dst_start,
                                                              size_t len, size_t src_start,
                                                              unsigned int salt,
                                                              unsigned long long* bad) {
  for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < total;
       i += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const bool in_range = i >= dst_start && i < dst_start + len;
    const unsigned char expected =
        in_range ? PatternByte(src_start + (i - dst_start), salt) : kSentinel;
    if (dst[i] != expected) {
      atomicAdd(bad, 1ull);
    }
  }
}

// dst is a pitched allocation of `total` bytes (dst_pitch bytes per row, dst_rows rows per
// layer). Bytes inside the width x height x depth volume must equal the pattern at the same
// (x, y, z) of a source with src_pitch and src_rows; padding bytes must still be the sentinel.
[[maybe_unused]] static __global__ void CountPitchedMismatches(
    const unsigned char* dst, size_t dst_pitch, size_t dst_rows, size_t src_pitch,
    size_t src_rows, size_t width, size_t height, size_t depth, size_t total, unsigned int salt,
    unsigned long long* bad) {
  const size_t dst_layer = dst_pitch * dst_rows;
  for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < total;
       i += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const size_t z = i / dst_layer;
    const size_t y = (i % dst_layer) / dst_pitch;
    const size_t x = i % dst_pitch;
    const bool in_volume = x < width && y < height && z < depth;
    const unsigned char expected =
        in_volume ? PatternByte(z * src_pitch * src_rows + y * src_pitch + x, salt) : kSentinel;
    if (dst[i] != expected) {
      atomicAdd(bad, 1ull);
    }
  }
}

// Skips the test unless at least `bytes` plus 64 MiB of device memory is free.
inline void RequireFreeDeviceMemory(size_t bytes) {
  size_t free_mem = 0, total_mem = 0;
  HIP_CHECK(hipMemGetInfo(&free_mem, &total_mem));
  if (free_mem < bytes + 64 * kMiB) {
    HIP_SKIP_TEST(HipTest::SkipReason::kNotEnoughFreeGpuMemory);
  }
}

// Skips the test unless at least `bytes` plus 1 GiB of host memory is available.
inline void RequireFreeHostMemory(size_t bytes) {
  if (HipTest::getAvailableSystemMemoryInMB() * kMiB < bytes + kGiB) {
    HIP_SKIP_TEST(HipTest::SkipReason::kNotEnoughFreeHostMemory);
  }
}

// Size of one buffer when `buffers` buffers together take kNearCapacityPercent of free device
// memory, rounded down to a page. Skips the test when that is too small to be meaningful.
inline size_t NearCapacityBufferBytes(size_t buffers) {
  size_t free_mem = 0, total_mem = 0;
  HIP_CHECK(hipMemGetInfo(&free_mem, &total_mem));
  const size_t bytes = (free_mem / 100 * kNearCapacityPercent / buffers) & ~size_t{4095};
  if (bytes < 64 * kMiB) {
    HIP_SKIP_TEST(HipTest::SkipReason::kNotEnoughFreeGpuMemory);
  }
  return bytes;
}

// A device allocation that skips the test when hipMalloc returns hipErrorOutOfMemory. Free-memory
// checks are only a snapshot, so the allocation itself can still run out of memory.
class SkippingDeviceAlloc {
 public:
  explicit SkippingDeviceAlloc(size_t bytes) {
    const hipError_t status = hipMalloc(reinterpret_cast<void**>(&ptr_), bytes);
    if (status == hipErrorOutOfMemory) {
      static_cast<void>(hipGetLastError());
      HIP_SKIP_TEST("Device allocation failed with hipErrorOutOfMemory");
    }
    HIP_CHECK(status);
  }
  ~SkippingDeviceAlloc() { static_cast<void>(hipFree(ptr_)); }
  SkippingDeviceAlloc(const SkippingDeviceAlloc&) = delete;
  SkippingDeviceAlloc& operator=(const SkippingDeviceAlloc&) = delete;
  unsigned char* ptr() const { return ptr_; }

 private:
  unsigned char* ptr_ = nullptr;
};

// Restores the device that was current at construction, so a test that switches devices leaves
// device 0 current even when it skips, fails a HIP_CHECK, or fails a REQUIRE. Declare it before
// any allocation so it is destroyed last.
class CurrentDeviceGuard {
 public:
  CurrentDeviceGuard() { HIP_CHECK(hipGetDevice(&device_)); }
  ~CurrentDeviceGuard() { static_cast<void>(hipSetDevice(device_)); }
  CurrentDeviceGuard(const CurrentDeviceGuard&) = delete;
  CurrentDeviceGuard& operator=(const CurrentDeviceGuard&) = delete;

 private:
  int device_ = 0;
};

// A pageable (malloc) or pinned (hipHostMalloc) host allocation that skips the test when the
// allocation fails for lack of memory.
class SkippingHostAlloc {
 public:
  SkippingHostAlloc(size_t bytes, bool pinned) : pinned_(pinned) {
    if (pinned_) {
      const hipError_t status = hipHostMalloc(reinterpret_cast<void**>(&ptr_), bytes);
      if (status == hipErrorOutOfMemory) {
        static_cast<void>(hipGetLastError());
        HIP_SKIP_TEST("Pinned host allocation failed with hipErrorOutOfMemory");
      }
      HIP_CHECK(status);
    } else {
      ptr_ = static_cast<unsigned char*>(std::malloc(bytes));
      if (ptr_ == nullptr) {
        HIP_SKIP_TEST("Pageable host allocation failed");
      }
    }
  }
  ~SkippingHostAlloc() {
    if (pinned_) {
      static_cast<void>(hipHostFree(ptr_));
    } else {
      std::free(ptr_);
    }
  }
  SkippingHostAlloc(const SkippingHostAlloc&) = delete;
  SkippingHostAlloc& operator=(const SkippingHostAlloc&) = delete;
  unsigned char* ptr() const { return ptr_; }

 private:
  bool pinned_;
  unsigned char* ptr_ = nullptr;
};

// Runs fn(begin, end) over [0, n) split across the host's hardware threads.
template <typename Fn> void ParallelFor(size_t n, Fn fn) {
  const size_t threads = std::max<size_t>(1, std::thread::hardware_concurrency());
  const size_t chunk = (n + threads - 1) / threads;
  std::vector<std::thread> workers;
  for (size_t begin = 0; begin < n; begin += chunk) {
    workers.emplace_back(fn, begin, std::min(n, begin + chunk));
  }
  for (auto& worker : workers) {
    worker.join();
  }
}

// Fills host memory with the pattern, using all host threads.
inline void FillHostPattern(unsigned char* buf, size_t n, unsigned int salt) {
  ParallelFor(n, [=](size_t begin, size_t end) {
    for (size_t i = begin; i < end; ++i) {
      buf[i] = PatternByte(i, salt);
    }
  });
}

// Host-side counterpart of CountLinearMismatches.
inline unsigned long long CountHostLinearMismatches(const unsigned char* dst, size_t total,
                                                    size_t dst_start, size_t len,
                                                    size_t src_start, unsigned int salt) {
  std::vector<unsigned long long> counts(std::max<size_t>(1, std::thread::hardware_concurrency()) +
                                         1);
  std::atomic<size_t> slot{0};
  ParallelFor(total, [&](size_t begin, size_t end) {
    unsigned long long bad = 0;
    for (size_t i = begin; i < end; ++i) {
      const bool in_range = i >= dst_start && i < dst_start + len;
      const unsigned char expected =
          in_range ? PatternByte(src_start + (i - dst_start), salt) : kSentinel;
      bad += dst[i] != expected;
    }
    counts[slot++] = bad;
  });
  unsigned long long total_bad = 0;
  for (auto c : counts) {
    total_bad += c;
  }
  return total_bad;
}

// Host-side counterpart of CountPitchedMismatches.
inline unsigned long long CountHostPitchedMismatches(const unsigned char* dst, size_t dst_pitch,
                                                     size_t dst_rows, size_t src_pitch,
                                                     size_t src_rows, size_t width, size_t height,
                                                     size_t depth, size_t total,
                                                     unsigned int salt) {
  std::vector<unsigned long long> counts(std::max<size_t>(1, std::thread::hardware_concurrency()) +
                                         1);
  std::atomic<size_t> slot{0};
  const size_t dst_layer = dst_pitch * dst_rows;
  ParallelFor(total, [&](size_t begin, size_t end) {
    unsigned long long bad = 0;
    for (size_t i = begin; i < end; ++i) {
      const size_t z = i / dst_layer;
      const size_t y = (i % dst_layer) / dst_pitch;
      const size_t x = i % dst_pitch;
      const bool in_volume = x < width && y < height && z < depth;
      const unsigned char expected =
          in_volume ? PatternByte(z * src_pitch * src_rows + y * src_pitch + x, salt) : kSentinel;
      bad += dst[i] != expected;
    }
    counts[slot++] = bad;
  });
  unsigned long long total_bad = 0;
  for (auto c : counts) {
    total_bad += c;
  }
  return total_bad;
}

// Device mismatch counter: a zeroed device counter read back after a verification kernel.
class MismatchCounter {
 public:
  MismatchCounter() {
    HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&ptr_), sizeof(unsigned long long)));
    HIP_CHECK(hipMemset(ptr_, 0, sizeof(unsigned long long)));
  }
  ~MismatchCounter() { static_cast<void>(hipFree(ptr_)); }
  MismatchCounter(const MismatchCounter&) = delete;
  MismatchCounter& operator=(const MismatchCounter&) = delete;
  unsigned long long* ptr() const { return ptr_; }
  unsigned long long Read() const {
    unsigned long long value = 0;
    HIP_CHECK(hipMemcpy(&value, ptr_, sizeof(value), hipMemcpyDeviceToHost));
    return value;
  }

 private:
  unsigned long long* ptr_ = nullptr;
};

}  // namespace large_memory
