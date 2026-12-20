/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#include <hip_test_common.hh>
#include <resource_guards.hh>

#include <atomic>
#include <chrono>
#include <functional>
#include <thread>
#include <vector>

namespace {
using namespace std::chrono_literals;

constexpr int kStreams = 4;
// How long the host waits for a gate kernel to start or for the sync call to return
constexpr auto kTimeout = 5s;

// Spins until the host sets *release, then sets *done. *started tells the host that the kernel
// is running
__global__ void Gate(volatile int* release, volatile int* started, volatile int* done) {
  if (threadIdx.x == 0) {
    *started = 1;
    __threadfence_system();
    while (*release == 0) {
    }
    *done = 1;
    __threadfence_system();
  }
}

// kStreams streams and, per stream, the host memory flags of its gate kernel. The destructor
// releases every gate first, so a failed check does not leave a kernel spinning when the streams
// are destroyed
class Gates {
 public:
  Gates() : flags_(LinearAllocs::hipHostMalloc, 3 * kStreams * sizeof(int)), streams_(kStreams) {
    Reset();
  }
  ~Gates() { ReleaseAll(); }

  void Reset() {
    for (int i = 0; i < 3 * kStreams; ++i) {
      flag(i) = 0;
    }
  }
  void Launch(int i) {
    int* p = flags_.ptr();
    Gate<<<1, 64, 0, streams_[i]>>>(p + i, p + kStreams + i, p + 2 * kStreams + i);
  }
  // A runtime may hold launched work until something flushes it: in Windows (PAL) CI, gate a did
  // not start within kTimeout without this. hipStreamQuery makes the runtime submit the stream's
  // work; it returns hipErrorNotReady while the gate runs, which doesn't set the last error
  void Submit(int i) { static_cast<void>(hipStreamQuery(streams_[i])); }
  void Release(int i) { flag(i) = 1; }
  void ReleaseAll() {
    for (int i = 0; i < kStreams; ++i) {
      Release(i);
    }
  }
  bool Started(int i) { return flag(kStreams + i) != 0; }
  bool Done(int i) { return flag(2 * kStreams + i) != 0; }

 private:
  volatile int& flag(int i) { return flags_.host_ptr()[i]; }

  LinearAllocGuard<int> flags_;
  StreamsGuard streams_;
};

// Polls pred every 1 ms until it is true or kTimeout passes; returns its last value
bool WaitFor(const std::function<bool()>& pred) {
  const auto deadline = std::chrono::steady_clock::now() + kTimeout;
  while (!pred() && std::chrono::steady_clock::now() < deadline) {
    std::this_thread::sleep_for(1ms);
  }
  return pred();
}

// The sync call under test. call numbers the calls one check makes (0, 1, ...), so the hipFree
// tests can free a different buffer each time
using SyncFn = std::function<hipError_t(int call)>;

// Checks that a call which synchronizes all streams of the device waits for the work submitted
// before it, and not for work other threads submit while it waits. One round per stream a:
// 1. a gate kernel holds stream a; thread F calls sync
// 2. 100 ms later thread L launches a gate kernel on each other stream: work submitted during
//    the call
// 3. 100 ms later F must still be waiting for gate a; gate a is released
// F must return while the other gates are still closed. Waiting stream by stream instead also
// waits for a later gate once it reaches that stream after L's launch; which stream comes first
// is up to the runtime, so every stream takes a turn as a. 100 ms leaves F time to enter the
// call; a launch that waits until F returns (as cudaFree does) still lets F return first.
void CheckSyncSkipsLaterWork(const SyncFn& sync) {
  Gates gates;
  for (int a = 0; a < kStreams; ++a) {
    INFO("gated stream " << a);
    gates.Reset();
    gates.Launch(a);
    HIP_CHECK(hipGetLastError());
    gates.Submit(a);
    REQUIRE(WaitFor([&] { return gates.Started(a); }));

    std::atomic<bool> f_done{false};
    hipError_t f_status = hipSuccess;
    std::thread f([&] {
      f_status = sync(a);
      f_done = true;
    });
    std::this_thread::sleep_for(100ms);
    hipError_t l_status = hipSuccess;
    std::thread l([&] {
      for (int i = 0; i < kStreams; ++i) {
        if (i != a) {
          gates.Launch(i);
        }
      }
      l_status = hipGetLastError();
    });
    std::this_thread::sleep_for(100ms);
    const bool waited_for_gate_a = !f_done;
    gates.Release(a);

    // The later gates stay closed for up to kTimeout; F must return within that time
    const bool returned_before_later_gates = WaitFor([&] { return f_done.load(); });
    gates.ReleaseAll();
    f.join();
    l.join();
    HIP_CHECK(f_status);
    HIP_CHECK(l_status);
    HIP_CHECK(hipDeviceSynchronize());
    CHECK(waited_for_gate_a);
    CHECK(returned_before_later_gates);
  }
}

// Checks that a call which synchronizes all streams of the device waits for every stream that
// has work when it starts. One round per stream r: a gate kernel holds each stream, thread F
// calls sync, then the gates are released one by one, 20 ms apart, gate r last. F must still be
// waiting before each release, and every gate kernel must have finished when F returns. The
// order in which the runtime waits for the streams is up to it, so every stream takes a turn as
// the last one. The gates need not run at the same time (two streams may share a hardware
// queue): a gate released before it starts ends as soon as it starts.
void CheckSyncWaitsForAllBusyStreams(const SyncFn& sync) {
  Gates gates;
  for (int r = 0; r < kStreams; ++r) {
    INFO("stream released last " << r);
    gates.Reset();
    for (int i = 0; i < kStreams; ++i) {
      gates.Launch(i);
    }
    HIP_CHECK(hipGetLastError());

    std::atomic<bool> f_done{false};
    hipError_t f_status = hipSuccess;
    std::thread f([&] {
      f_status = sync(r);
      f_done = true;
    });
    std::this_thread::sleep_for(100ms);  // F enters the call
    bool waited_before_each_release = true;
    for (int k = 1; k <= kStreams; ++k) {
      if (f_done) {
        waited_before_each_release = false;
      }
      gates.Release((r + k) % kStreams);  // k == kStreams releases r
      std::this_thread::sleep_for(20ms);
    }
    const bool returned = WaitFor([&] { return f_done.load(); });
    bool all_gates_done = true;
    for (int i = 0; i < kStreams; ++i) {
      all_gates_done = all_gates_done && gates.Done(i);
    }
    gates.ReleaseAll();
    f.join();
    HIP_CHECK(f_status);
    HIP_CHECK(hipDeviceSynchronize());
    CHECK(waited_before_each_release);
    REQUIRE(returned);
    CHECK(all_gates_done);
  }
}

// Device buffers for the hipFree tests: Free(i) frees buffer i, the destructor frees the ones a
// failed check left
class Buffers {
 public:
  explicit Buffers(int count) : ptrs_(count, nullptr) {
    for (auto& p : ptrs_) {
      HIP_CHECK(hipMalloc(&p, 1 << 20));
    }
  }
  ~Buffers() {
    for (auto* p : ptrs_) {
      if (p != nullptr) {
        static_cast<void>(hipFree(p));
      }
    }
  }
  hipError_t Free(int i) {
    void* p = ptrs_.at(i);
    ptrs_.at(i) = nullptr;
    return hipFree(p);
  }

 private:
  std::vector<void*> ptrs_;
};

}  // namespace

/**
 * @addtogroup hipDeviceSynchronize hipDeviceSynchronize
 * @{
 * @ingroup DeviceTest
 */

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
  CheckSyncSkipsLaterWork([](int) { return hipDeviceSynchronize(); });
}

/**
 * Test Description
 * ------------------------
 *  - hipDeviceSynchronize waits for every stream that has work when it is called.
 * Test source
 * ------------------------
 *  - unit/synchronization/device_wide_sync.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 7.19
 */
HIP_TEST_CASE(Unit_hipDeviceSynchronize_WaitsForAllBusyStreams) {
  CheckSyncWaitsForAllBusyStreams([](int) { return hipDeviceSynchronize(); });
}

/**
 * End doxygen group hipDeviceSynchronize.
 * @}
 */

/**
 * @addtogroup hipStreamSynchronize hipStreamSynchronize
 * @{
 * @ingroup StreamTest
 */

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
  CheckSyncSkipsLaterWork([](int) { return hipStreamSynchronize(nullptr); });
}

/**
 * Test Description
 * ------------------------
 *  - hipStreamSynchronize on the null stream waits for every blocking stream that has work when
 *    it is called.
 * Test source
 * ------------------------
 *  - unit/synchronization/device_wide_sync.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 7.19
 */
HIP_TEST_CASE(Unit_hipStreamSynchronize_NullStream_WaitsForAllBusyStreams) {
  CheckSyncWaitsForAllBusyStreams([](int) { return hipStreamSynchronize(nullptr); });
}

/**
 * End doxygen group hipStreamSynchronize.
 * @}
 */

/**
 * @addtogroup hipFree hipFree
 * @{
 * @ingroup MemoryTest
 */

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
  Buffers buffers(kStreams);  // CheckSyncSkipsLaterWork makes one call per stream
  CheckSyncSkipsLaterWork([&](int call) { return buffers.Free(call); });
}

/**
 * Test Description
 * ------------------------
 *  - hipFree, which synchronizes the device, waits for every stream that has work when it is
 *    called.
 * Test source
 * ------------------------
 *  - unit/synchronization/device_wide_sync.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 7.19
 */
HIP_TEST_CASE(Unit_hipFree_WaitsForAllBusyStreams) {
  Buffers buffers(kStreams);  // CheckSyncWaitsForAllBusyStreams makes one call per stream
  CheckSyncWaitsForAllBusyStreams([&](int call) { return buffers.Free(call); });
}

/**
 * End doxygen group hipFree.
 * @}
 */
