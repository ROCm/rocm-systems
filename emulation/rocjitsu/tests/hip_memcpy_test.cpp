// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file hip_memcpy_test.cpp
/// @brief Validates hipMemcpy H2D and D2H data correctness on simulated GPU.
///
/// Compiled with hipcc. Requires LD_PRELOAD=librocjitsu.so.

#include <algorithm>
#include <array>
#include <hip/hip_runtime.h>
#include <vector>

#include <gtest/gtest.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <unistd.h>

int main(int argc, char **argv) {
  ::testing::InitGoogleTest(&argc, argv);
  int rc = RUN_ALL_TESTS();
  (void)hipDeviceReset();
  return rc;
}

#define HIP_ASSERT(call)                                                                           \
  do {                                                                                             \
    hipError_t err = (call);                                                                       \
    ASSERT_EQ(err, hipSuccess) << "HIP error: " << hipGetErrorString(err);                         \
  } while (0)

TEST(HipMemcpyTest, RoundTripFloat) {
  constexpr int N = 16;
  constexpr size_t bytes = N * sizeof(float);

  std::vector<float> src(N), dst(N, 0.0f);
  for (int i = 0; i < N; ++i) {
    src[i] = static_cast<float>(i + 1) * 1.5f;
  }

  float *d_buf = nullptr;
  HIP_ASSERT(hipMalloc(&d_buf, bytes));

  HIP_ASSERT(hipMemcpy(d_buf, src.data(), bytes, hipMemcpyHostToDevice));
  HIP_ASSERT(hipMemcpy(dst.data(), d_buf, bytes, hipMemcpyDeviceToHost));

  for (int i = 0; i < N; ++i) {
    EXPECT_FLOAT_EQ(dst[i], src[i]) << "mismatch at index " << i;
  }

  (void)hipFree(d_buf);
}

namespace {

__global__ void add_to_host_counter(uint32_t *target) { atomicAdd(target, 1u); }

__global__ void write_reused_lds(uint32_t words, uint32_t cookie) {
  extern __shared__ volatile uint32_t lds[];
  for (uint32_t i = threadIdx.x; i < words; i += blockDim.x) {
    lds[i] = cookie ^ i;
  }
}

__global__ void read_reused_lds(uint32_t *output, uint32_t words) {
  extern __shared__ volatile uint32_t lds[];
  for (uint32_t i = threadIdx.x; i < words; i += blockDim.x) {
    output[i] = lds[i];
  }
}

} // namespace

// This probes physical LDS reuse, not a HIP guarantee about uninitialized
// shared memory. A matching RDNA4 hardware probe retains a full allocation
// between dispatches pinned to one WGP. Distinct masks must also keep the
// streams' patterns separate, even when their queue owner is another XCD.
TEST(HipMemcpyTest, MaskedStreamLdsReuse) {
  hipDeviceProp_t props{};
  HIP_ASSERT(hipGetDeviceProperties(&props, 0));
  const size_t bytes = props.sharedMemPerBlock;
  const uint32_t words = static_cast<uint32_t>(bytes / sizeof(uint32_t));
  // HIP expands each mask bit to a complete CU pair in RDNA WGP mode.
  // One HIP bit pins one LDS allocation: a WGP on RDNA, or a CU on CDNA.
  std::array<hipStream_t, 2> streams{};
  for (uint32_t i = 0; i < streams.size(); ++i) {
    const uint32_t mask = 1u << i;
    HIP_ASSERT(hipExtStreamCreateWithCUMask(&streams[i], 1, &mask));
  }
  uint32_t *output = nullptr;
  HIP_ASSERT(hipMalloc(&output, bytes));
  std::vector<uint32_t> host(words);
  for (uint32_t round = 0; round < 3; ++round) {
    for (uint32_t i = 0; i < streams.size(); ++i) {
      const uint32_t cookie = 0xFAB1FAB1u + round * 17 + i;
      write_reused_lds<<<1, 64, bytes, streams[i]>>>(words, cookie);
      HIP_ASSERT(hipGetLastError());
      HIP_ASSERT(hipStreamSynchronize(streams[i]));
    }
    for (uint32_t i = 0; i < streams.size(); ++i) {
      const uint32_t cookie = 0xFAB1FAB1u + round * 17 + i;
      read_reused_lds<<<1, 64, bytes, streams[i]>>>(output, words);
      HIP_ASSERT(hipGetLastError());
      HIP_ASSERT(hipStreamSynchronize(streams[i]));
      HIP_ASSERT(hipMemcpy(host.data(), output, bytes, hipMemcpyDeviceToHost));
      for (uint32_t word = 0; word < words; ++word) {
        ASSERT_EQ(host[word], cookie ^ word)
            << "round=" << round << " stream=" << i << " word=" << word;
      }
    }
  }
  HIP_ASSERT(hipFree(output));
  for (hipStream_t stream : streams) {
    HIP_ASSERT(hipStreamDestroy(stream));
  }
}

TEST(HipMemcpyTest, RoundTripInt) {
  constexpr int N = 256;
  constexpr size_t bytes = N * sizeof(int);

  std::vector<int> src(N), dst(N, 0);
  for (int i = 0; i < N; ++i) {
    src[i] = i * 42 + 7;
  }

  int *d_buf = nullptr;
  HIP_ASSERT(hipMalloc(&d_buf, bytes));

  HIP_ASSERT(hipMemcpy(d_buf, src.data(), bytes, hipMemcpyHostToDevice));
  HIP_ASSERT(hipMemcpy(dst.data(), d_buf, bytes, hipMemcpyDeviceToHost));

  for (int i = 0; i < N; ++i) {
    EXPECT_EQ(dst[i], src[i]) << "mismatch at index " << i;
  }

  (void)hipFree(d_buf);
}

// A transient failure to read kernel permissions would fault SDMA and
// poison subsequent copies on the same queue.
TEST(HipMemcpyTest, RegisteredCopyDuringStandardClose) {
  using Hook = void (*)(void (*)(int, void *), void *);
  const auto hook = reinterpret_cast<Hook>(dlsym(RTLD_DEFAULT, "rj_interposer_test_next_fd"));
  ASSERT_NE(hook, nullptr);
  constexpr size_t bytes = 1024 * 1024;
  std::vector<uint32_t> source(bytes / sizeof(uint32_t)), target(source.size());
  for (size_t i = 0; i != source.size(); ++i) {
    source[i] = static_cast<uint32_t>((i * 29) ^ (i >> 12));
  }
  uint32_t *device = nullptr;
  HIP_ASSERT(hipMalloc(&device, bytes));
  HIP_ASSERT(hipMemcpy(device, source.data(), bytes, hipMemcpyHostToDevice));
  HIP_ASSERT(hipHostRegister(target.data(), bytes, hipHostRegisterDefault));
  void *mapped = nullptr;
  HIP_ASSERT(hipHostGetDevicePointer(&mapped, target.data(), 0));
  auto update = [&] {
    add_to_host_counter<<<1, 64>>>(static_cast<uint32_t *>(mapped));
    HIP_ASSERT(hipGetLastError());
    HIP_ASSERT(hipDeviceSynchronize());
    EXPECT_EQ(target[0], 64u);
  };
  update(); // Initialize the compute queue before pausing the close.
  bool overlapped = false;
  auto copy = [&] {
    overlapped = true;
    HIP_ASSERT(hipMemcpy(target.data(), device, bytes, hipMemcpyDeviceToHost));
    EXPECT_EQ(target, source);
    update();
  };
  const int saved = dup(STDIN_FILENO);
  ASSERT_GE(saved, 0);
  hook(
      [](int slot, void *arg) {
        EXPECT_EQ(slot, STDIN_FILENO);
        // HIP may request a scratch allocation during the copy. Keep
        // this recursive request on the closing thread while the SDMA
        // and compute workers access the registered pages.
        (*static_cast<decltype(copy) *>(arg))();
      },
      &copy);
  ASSERT_EQ(close(STDIN_FILENO), 0);
  ASSERT_EQ(dup2(saved, STDIN_FILENO), STDIN_FILENO);
  ASSERT_EQ(close(saved), 0);
  EXPECT_TRUE(overlapped);
  std::fill(target.begin(), target.end(), 0);
  HIP_ASSERT(hipMemcpy(target.data(), device, bytes, hipMemcpyDeviceToHost));
  EXPECT_EQ(target, source);
  HIP_ASSERT(hipHostUnregister(target.data()));
  HIP_ASSERT(hipFree(device));
}

TEST(HipMemcpyTest, VmmShareableAliasesRoundTrip) {
  hipMemAllocationProp property{};
  property.type = hipMemAllocationTypePinned;
  property.location.type = hipMemLocationTypeDevice;
  property.location.id = 0;
  property.requestedHandleType = hipMemHandleTypePosixFileDescriptor;
  size_t granularity = 0;
  HIP_ASSERT(
      hipMemGetAllocationGranularity(&granularity, &property, hipMemAllocationGranularityMinimum));
  ASSERT_GT(granularity, 0u);

  hipMemGenericAllocationHandle_t allocation{}, imported{};
  HIP_ASSERT(hipMemCreate(&allocation, granularity, &property, 0));
  int shared_fd = -1;
  HIP_ASSERT(hipMemExportToShareableHandle(&shared_fd, allocation,
                                           hipMemHandleTypePosixFileDescriptor, 0));
  ASSERT_GE(shared_fd, 0);
  HIP_ASSERT(hipMemImportFromShareableHandle(
      &imported, reinterpret_cast<void *>(static_cast<intptr_t>(shared_fd)),
      hipMemHandleTypePosixFileDescriptor));

  void *original_address = nullptr;
  void *imported_address = nullptr;
  HIP_ASSERT(hipMemAddressReserve(&original_address, granularity, 0, nullptr, 0));
  HIP_ASSERT(hipMemAddressReserve(&imported_address, granularity, 0, nullptr, 0));
  HIP_ASSERT(hipMemMap(original_address, granularity, 0, allocation, 0));
  HIP_ASSERT(hipMemMap(imported_address, granularity, 0, imported, 0));
  hipMemAccessDesc access{};
  access.location = property.location;
  access.flags = hipMemAccessFlagsProtReadWrite;
  HIP_ASSERT(hipMemSetAccess(original_address, granularity, &access, 1));
  HIP_ASSERT(hipMemSetAccess(imported_address, granularity, &access, 1));

  std::vector<uint8_t> source(granularity), result(granularity);
  for (size_t index = 0; index < granularity; ++index) {
    source[index] = static_cast<uint8_t>(index * 17 + index / 4096);
  }
  HIP_ASSERT(hipMemcpy(original_address, source.data(), granularity, hipMemcpyHostToDevice));
  HIP_ASSERT(hipMemcpy(result.data(), imported_address, granularity, hipMemcpyDeviceToHost));
  EXPECT_EQ(result, source);

  HIP_ASSERT(hipMemUnmap(imported_address, granularity));
  HIP_ASSERT(hipMemUnmap(original_address, granularity));
  HIP_ASSERT(hipMemAddressFree(imported_address, granularity));
  HIP_ASSERT(hipMemAddressFree(original_address, granularity));
  HIP_ASSERT(hipMemRelease(imported));
  // The exporting allocation may close this descriptor during its teardown.
  ASSERT_EQ(close(shared_fd), 0);
  HIP_ASSERT(hipMemRelease(allocation));
}

/// @brief Round-trips a pageable buffer large enough to take HIP's pinned path.
/// @details A staged copy travels through a buffer HIP allocated from the
/// driver, which the daemon has mapped. A pinned one instead has SDMA address
/// the caller's own pageable memory, which the runtime registers through the
/// KFD SVM API -- a registration that creates no shared backing, so the daemon
/// can only service the transfer by reaching into the client. Only the second
/// kind exercises that path.
///
/// @note The transfer size is load-bearing. GPU_PINNED_MIN_XFER_SIZE (64 KiB)
/// is the documented pinning threshold, but a transfer that still fits one
/// staging buffer is staged regardless of it, and GPU_STAGING_BUFFER_SIZE
/// defaults to 1 MiB. Measured against this reproducer with the fix reverted:
/// 1 MiB still passes, 1.5 MiB already hangs. The 4 MiB used here keeps ~2.5x
/// margin over that boundary, so a shift in staging behaviour cannot quietly
/// turn this into a no-op. The margin is nearly free -- it costs ~0.3 s in
/// daemon mode -- whereas shrinking toward 64 KiB stops testing anything.
TEST(HipMemcpyTest, RoundTripPageableAbovePinThreshold) {
  constexpr size_t bytes = 4 * 1024 * 1024;
  constexpr size_t N = bytes / sizeof(int);

  std::vector<int> src(N), dst(N, 0);
  // Knuth's multiplicative hash. The index is narrowed first so the multiply
  // wraps in 32 bits; computing it in size_t would leave a 64-bit product whose
  // top half survives the shift and cannot be represented as an int.
  for (size_t i = 0; i < N; ++i) {
    src[i] = static_cast<int>((static_cast<uint32_t>(i) * 2654435761u) >> 1);
  }

  int *d_buf = nullptr;
  HIP_ASSERT(hipMalloc(&d_buf, bytes));

  HIP_ASSERT(hipMemcpy(d_buf, src.data(), bytes, hipMemcpyHostToDevice));
  HIP_ASSERT(hipMemcpy(dst.data(), d_buf, bytes, hipMemcpyDeviceToHost));

  size_t mismatches = 0;
  for (size_t i = 0; i < N; ++i) {
    mismatches += static_cast<size_t>(dst[i] != src[i]);
  }
  EXPECT_EQ(mismatches, 0u);

  (void)hipFree(d_buf);
}

TEST(HipMemcpyTest, DeviceToDevice) {
  constexpr int N = 64;
  constexpr size_t bytes = N * sizeof(float);

  std::vector<float> src(N), dst(N, 0.0f);
  for (int i = 0; i < N; ++i) {
    src[i] = static_cast<float>(i) * 3.14f;
  }

  float *d_src = nullptr, *d_dst = nullptr;
  HIP_ASSERT(hipMalloc(&d_src, bytes));
  HIP_ASSERT(hipMalloc(&d_dst, bytes));

  HIP_ASSERT(hipMemcpy(d_src, src.data(), bytes, hipMemcpyHostToDevice));
  HIP_ASSERT(hipMemcpy(d_dst, d_src, bytes, hipMemcpyDeviceToDevice));
  HIP_ASSERT(hipMemcpy(dst.data(), d_dst, bytes, hipMemcpyDeviceToHost));

  for (int i = 0; i < N; ++i) {
    EXPECT_FLOAT_EQ(dst[i], src[i]) << "mismatch at index " << i;
  }

  (void)hipFree(d_src);
  (void)hipFree(d_dst);
}
