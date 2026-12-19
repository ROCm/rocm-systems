/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#include <hip_test_common.hh>

#include <atomic>
#include <chrono>
#include <functional>
#include <thread>

/**
 * @addtogroup hipDeviceSynchronize hipDeviceSynchronize
 * @{
 * @ingroup DeviceTest
 */

namespace {

// Spins until the host sets *release. *started tells the host that the kernel is running
__global__ void Gate(volatile int* release, volatile int* started) {
  if (threadIdx.x == 0) {
    *started = 1;
    __threadfence_system();
    while (*release == 0) {
    }
  }
}

// Checks that a call which synchronizes all streams of the device waits for the work submitted
// before it, and not for work other threads submit while it waits. One round per stream a:
// 1. a gate kernel holds stream a; thread F calls sync
// 2. 100 ms later thread L launches a gate kernel on each other stream: work submitted during
//    the call
// 3. 100 ms later gate a is released
// F must return while the other gates are still closed. Waiting stream by stream instead also
// waits for a later gate once it reaches that stream after L's launch; which stream comes first
// is up to the runtime, so every stream takes a turn as a. 100 ms leaves F time to enter the
// call; a launch that waits until F returns (as cudaFree does) still lets F return first.
void CheckSyncSkipsLaterWork(const std::function<hipError_t()>& sync) {
  using namespace std::chrono_literals;
  constexpr int kStreams = 4;
  hipStream_t streams[kStreams];
  for (auto& s : streams) {
    HIP_CHECK(hipStreamCreate(&s));
  }
  int* h_release = nullptr;
  int* h_started = nullptr;
  HIP_CHECK(hipHostMalloc(reinterpret_cast<void**>(&h_release), kStreams * sizeof(int)));
  HIP_CHECK(hipHostMalloc(reinterpret_cast<void**>(&h_started), kStreams * sizeof(int)));
  volatile int* release = h_release;
  volatile int* started = h_started;
  int* d_release = nullptr;
  int* d_started = nullptr;
  HIP_CHECK(hipHostGetDevicePointer(reinterpret_cast<void**>(&d_release), h_release, 0));
  HIP_CHECK(hipHostGetDevicePointer(reinterpret_cast<void**>(&d_started), h_started, 0));

  for (int a = 0; a < kStreams; ++a) {
    INFO("gated stream " << a);
    for (int i = 0; i < kStreams; ++i) {
      release[i] = 0;
      started[i] = 0;
    }
    Gate<<<1, 64, 0, streams[a]>>>(d_release + a, d_started + a);
    HIP_CHECK(hipGetLastError());
    while (started[a] == 0) {
    }

    std::atomic<bool> f_done{false};
    hipError_t f_status = hipSuccess;
    std::thread f([&] {
      f_status = sync();
      f_done = true;
    });
    std::this_thread::sleep_for(100ms);
    hipError_t l_status = hipSuccess;
    std::thread l([&] {
      for (int i = 0; i < kStreams; ++i) {
        if (i != a) {
          Gate<<<1, 64, 0, streams[i]>>>(d_release + i, d_started + i);
        }
      }
      l_status = hipGetLastError();
    });
    std::this_thread::sleep_for(100ms);
    release[a] = 1;

    // The later gates stay closed for up to 5 s; F must return within that time
    const auto deadline = std::chrono::steady_clock::now() + 5s;
    while (!f_done && std::chrono::steady_clock::now() < deadline) {
      std::this_thread::sleep_for(1ms);
    }
    const bool returned_before_later_gates = f_done;
    for (int i = 0; i < kStreams; ++i) {
      release[i] = 1;
    }
    f.join();
    l.join();
    HIP_CHECK(f_status);
    HIP_CHECK(l_status);
    HIP_CHECK(hipDeviceSynchronize());
    CHECK(returned_before_later_gates);
  }

  HIP_CHECK(hipHostFree(h_release));
  HIP_CHECK(hipHostFree(h_started));
  for (auto& s : streams) {
    HIP_CHECK(hipStreamDestroy(s));
  }
}

}  // namespace

/**
 * Test Description
 * ------------------------
 *  - hipDeviceSynchronize waits for the work submitted before it, not for work another thread
 *    submits to another stream while it waits.
 * Test source
 * ------------------------
 *  - unit/synchronization/device_wide_sync.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 7.19
 */
HIP_TEST_CASE(Unit_hipDeviceSynchronize_SkipsWorkSubmittedDuringCall) {
  CheckSyncSkipsLaterWork([] { return hipDeviceSynchronize(); });
}

/**
 * Test Description
 * ------------------------
 *  - hipStreamSynchronize on the null stream waits for the blocking streams' work submitted
 *    before it, not for work another thread submits while it waits.
 * Test source
 * ------------------------
 *  - unit/synchronization/device_wide_sync.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 7.19
 */
HIP_TEST_CASE(Unit_hipStreamSynchronize_NullStream_SkipsWorkSubmittedDuringCall) {
  CheckSyncSkipsLaterWork([] { return hipStreamSynchronize(nullptr); });
}

/**
 * Test Description
 * ------------------------
 *  - hipFree, which synchronizes the device, waits for the work submitted before it, not for
 *    work another thread submits while it waits.
 * Test source
 * ------------------------
 *  - unit/synchronization/device_wide_sync.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 7.19
 */
HIP_TEST_CASE(Unit_hipFree_SkipsWorkSubmittedDuringCall) {
  constexpr int kRounds = 4;  // one allocation per round of CheckSyncSkipsLaterWork
  void* ptrs[kRounds] = {};
  for (auto& p : ptrs) {
    HIP_CHECK(hipMalloc(&p, 1 << 20));
  }
  int round = 0;
  CheckSyncSkipsLaterWork([&] { return hipFree(ptrs[round++]); });
}

/**
 * End doxygen group hipDeviceSynchronize.
 * @}
 */
