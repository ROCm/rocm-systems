/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#include <hip/hip_cooperative_groups.h>
#include <hip_test_common.hh>
#include <resource_guards.hh>

#include <algorithm>
#include <thread>
#include <vector>

namespace cg = cooperative_groups;

static constexpr int kMaxDevices = 4;
static constexpr int kBlocks = 8;
static constexpr int kThreads = 32;

// Every block writes its iteration to phase before the barrier. After the barrier no block, on any
// device, can be behind.
static __global__ void barrier_kernel(int* phase, int* error, int iterations) {
  auto grid = cg::this_grid();
  auto multi_grid = cg::this_multi_grid();
  const int num_blocks = multi_grid.num_grids() * kBlocks;

  for (int i = 1; i <= iterations; ++i) {
    if (threadIdx.x == 0) {
      __atomic_store_n(&phase[multi_grid.grid_rank() * kBlocks + blockIdx.x], i, __ATOMIC_RELEASE);
    }
    multi_grid.sync();
    if (threadIdx.x == 0) {
      for (int block = 0; block < num_blocks; ++block) {
        if (__atomic_load_n(&phase[block], __ATOMIC_ACQUIRE) < i) {
          *error = 1;
        }
      }
    }
    // Uses the barrier state from the runtime on all ASICs, while sync() can use GWS
    grid.barrier_wait(grid.barrier_arrive());
  }
}

// Launches barrier_kernel on the first num_devices streams without any synchronization
static hipError_t launch_no_sync(const std::vector<StreamGuard>& streams, int num_devices,
                                 int* phase, int* error, int iterations) {
  void* args[] = {&phase, &error, &iterations};
  std::vector<hipLaunchParams> params(num_devices);
  for (int i = 0; i < num_devices; ++i) {
    params[i].func = reinterpret_cast<void*>(barrier_kernel);
    params[i].gridDim = dim3(kBlocks);
    params[i].blockDim = dim3(kThreads);
    params[i].sharedMem = 0;
    params[i].args = args;
    params[i].stream = streams[i].stream();
  }

  return hipLaunchCooperativeKernelMultiDevice(
      params.data(), num_devices,
      hipCooperativeLaunchMultiDeviceNoPreSync | hipCooperativeLaunchMultiDeviceNoPostSync);
}

/**
 * Test Description
 * ------------------------
 *  - Submits multi-device cooperative launches on all devices while another one is still running
 *    on the first two. The launches must not affect the barriers of each other. If they do, the
 *    kernels can hang.
 * Test source
 * ------------------------
 *  - unit/cooperativeGrps/hipLaunchCooperativeKernelMultiDevice.cc
 */
HIP_TEST_CASE(Unit_hipLaunchCooperativeKernelMultiDevice_Positive_Overlap) {
  const int num_devices = std::min(HipTest::getDeviceCount(), kMaxDevices);
  if (num_devices < 2) {
    HIP_SKIP_TEST(HipTest::SkipReason::kFewerThanTwoGpus);
  }

  std::vector<StreamGuard> running_streams;
  std::vector<StreamGuard> streams;
  for (int i = 0; i < num_devices; ++i) {
    HIP_CHECK(hipSetDevice(i));
    CHECK_COOPERATIVE_MULTI_DEVICE_LAUNCH_SUPPORT
    running_streams.emplace_back(Streams::created);
    streams.emplace_back(Streams::created);
  }

  constexpr int kRunningDevices = 2;
  constexpr int kRunningIterations = 10000;
  constexpr int kLaunches = 16;
  constexpr int kIterations = 100;
  const int blocks_per_launch = num_devices * kBlocks;
  const size_t phase_size = (kLaunches + 1) * blocks_per_launch * sizeof(int);

  LinearAllocGuard<int> phase(LinearAllocs::hipHostMalloc, phase_size, hipHostMallocCoherent);
  LinearAllocGuard<int> error(LinearAllocs::hipHostMalloc, sizeof(int), hipHostMallocCoherent);
  std::fill_n(phase.ptr(), phase_size / sizeof(int), 0);
  *error.ptr() = 0;

  int* running_phase = phase.ptr() + kLaunches * blocks_per_launch;
  HIP_CHECK(launch_no_sync(running_streams, kRunningDevices, running_phase, error.ptr(),
                           kRunningIterations));
  // The second iteration starts after all devices passed the first barrier
  while (__atomic_load_n(&running_phase[0], __ATOMIC_ACQUIRE) < 2) {
    std::this_thread::yield();
  }

  for (int i = 0; i < kLaunches; ++i) {
    HIP_CHECK(launch_no_sync(streams, num_devices, phase.ptr() + i * blocks_per_launch,
                             error.ptr(), kIterations));
  }

  for (int i = 0; i < num_devices; ++i) {
    HIP_CHECK(hipStreamSynchronize(running_streams[i].stream()));
    HIP_CHECK(hipStreamSynchronize(streams[i].stream()));
  }

  REQUIRE(*error.ptr() == 0);
  for (int i = 0; i < kRunningDevices * kBlocks; ++i) {
    REQUIRE(running_phase[i] == kRunningIterations);
  }
  for (int i = 0; i < kLaunches * blocks_per_launch; ++i) {
    REQUIRE(phase.ptr()[i] == kIterations);
  }
}

/**
 * Test Description
 * ------------------------
 *  - Submits multi-device cooperative launches from several threads without any synchronization.
 *    All devices must run the launches in the same order, otherwise the kernels hang.
 * Test source
 * ------------------------
 *  - unit/cooperativeGrps/hipLaunchCooperativeKernelMultiDevice.cc
 */
HIP_TEST_CASE(Unit_hipLaunchCooperativeKernelMultiDevice_Positive_MultiThread) {
  const int num_devices = std::min(HipTest::getDeviceCount(), kMaxDevices);
  if (num_devices < 2) {
    HIP_SKIP_TEST(HipTest::SkipReason::kFewerThanTwoGpus);
  }

  constexpr int kNumThreads = 4;
  constexpr int kLaunches = 100;
  constexpr int kIterations = 10;

  std::vector<std::vector<StreamGuard>> streams(kNumThreads);
  for (int i = 0; i < num_devices; ++i) {
    HIP_CHECK(hipSetDevice(i));
    CHECK_COOPERATIVE_MULTI_DEVICE_LAUNCH_SUPPORT
    for (auto& thread_streams : streams) {
      thread_streams.emplace_back(Streams::created);
    }
  }

  const int blocks_per_launch = num_devices * kBlocks;
  const int total_blocks = kNumThreads * kLaunches * blocks_per_launch;
  LinearAllocGuard<int> phase(LinearAllocs::hipHostMalloc, total_blocks * sizeof(int),
                              hipHostMallocCoherent);
  LinearAllocGuard<int> error(LinearAllocs::hipHostMalloc, sizeof(int), hipHostMallocCoherent);
  std::fill_n(phase.ptr(), total_blocks, 0);
  *error.ptr() = 0;

  std::vector<std::thread> threads;
  for (int t = 0; t < kNumThreads; ++t) {
    threads.emplace_back([&, t] {
      for (int i = 0; i < kLaunches; ++i) {
        int* launch_phase = phase.ptr() + (t * kLaunches + i) * blocks_per_launch;
        HIP_CHECK_THREAD(
            launch_no_sync(streams[t], num_devices, launch_phase, error.ptr(), kIterations));
      }
      for (auto& stream : streams[t]) {
        HIP_CHECK_THREAD(hipStreamSynchronize(stream.stream()));
      }
    });
  }
  for (auto& thread : threads) {
    thread.join();
  }
  HIP_CHECK_THREAD_FINALIZE();

  REQUIRE(*error.ptr() == 0);
  for (int i = 0; i < total_blocks; ++i) {
    REQUIRE(phase.ptr()[i] == kIterations);
  }
}
