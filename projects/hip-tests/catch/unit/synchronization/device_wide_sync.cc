/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#include <hip_test_common.hh>
#include <resource_guards.hh>

#include <atomic>
#include <chrono>
#include <cstdlib>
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
  bool AllDone() {
    bool done = true;
    for (int i = 0; i < kStreams; ++i) {
      done = done && Done(i);
    }
    return done;
  }
  hipStream_t stream(int i) { return streams_[i]; }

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
// waiting before each release, and F reads every gate's done flag right after the call returns:
// all must be set. The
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
    bool all_gates_done = false;
    std::thread f([&] {
      f_status = sync(r);
      all_gates_done = gates.AllDone();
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
    gates.ReleaseAll();
    f.join();
    HIP_CHECK(f_status);
    HIP_CHECK(hipDeviceSynchronize());
    CHECK(waited_before_each_release);
    REQUIRE(returned);
    CHECK(all_gates_done);
  }
}

// Checks that other threads can synchronize the same streams while a call which synchronizes all
// streams of the device waits for them. One round per stream: a gate kernel holds each stream and
// thread F calls sync. 100 ms later F has taken every stream's tail (with direct dispatch, a
// marker whose CPU wait is left to the first thread that waits for it). Thread G then calls
// hipDeviceSynchronize and one thread per stream calls hipStreamSynchronize on it, so several
// threads wait for the same tails. 100 ms later none of them may have returned, since every gate
// is still closed; then all gates are released. Every call must succeed, and F must see every
// gate's done flag set when its call returns.
void CheckConcurrentSyncsOfSameStreams(const SyncFn& sync) {
  Gates gates;
  for (int round = 0; round < kStreams; ++round) {
    INFO("round " << round);
    gates.Reset();
    for (int i = 0; i < kStreams; ++i) {
      gates.Launch(i);
    }
    HIP_CHECK(hipGetLastError());

    std::atomic<int> returned{0};
    hipError_t f_status = hipSuccess;
    bool all_gates_done = false;
    std::thread f([&] {
      f_status = sync(round);
      all_gates_done = gates.AllDone();
      ++returned;
    });
    std::this_thread::sleep_for(100ms);  // F takes the tails

    hipError_t g_status = hipSuccess;
    std::thread g([&] {
      g_status = hipDeviceSynchronize();
      ++returned;
    });
    std::vector<hipError_t> s_status(kStreams, hipSuccess);
    std::vector<std::thread> s;
    for (int i = 0; i < kStreams; ++i) {
      s.emplace_back([&, i] {
        s_status[i] = hipStreamSynchronize(gates.stream(i));
        ++returned;
      });
    }
    std::this_thread::sleep_for(100ms);  // G and the stream threads wait for the same tails
    const bool none_returned_early = (returned == 0);
    gates.ReleaseAll();

    f.join();
    g.join();
    for (auto& t : s) {
      t.join();
    }
    HIP_CHECK(f_status);
    HIP_CHECK(g_status);
    for (int i = 0; i < kStreams; ++i) {
      HIP_CHECK(s_status[i]);
    }
    HIP_CHECK(hipDeviceSynchronize());
    CHECK(none_returned_early);
    CHECK(all_gates_done);
  }
}

// Buffers for the tests of the APIs that free or unregister memory. Release(i) calls the API under
// test on buffer i; the destructor releases the buffers a failed check left
class Buffers {
 public:
  enum class Kind {
    kDevice,      // hipMalloc, released by hipFree
    kHost,        // hipHostMalloc, released by hipHostFree
    kRegistered,  // malloc + hipHostRegister, released by hipHostUnregister (then free)
  };
  static constexpr size_t kSize = 1 << 20;

  Buffers(Kind kind, int count) : kind_(kind), ptrs_(count, nullptr) {
    for (auto& p : ptrs_) {
      switch (kind_) {
        case Kind::kDevice:
          HIP_CHECK(hipMalloc(&p, kSize));
          break;
        case Kind::kHost:
          HIP_CHECK(hipHostMalloc(&p, kSize));
          break;
        case Kind::kRegistered:
          p = std::malloc(kSize);
          REQUIRE(p != nullptr);
          HIP_CHECK(hipHostRegister(p, kSize, hipHostRegisterDefault));
          break;
      }
    }
  }
  ~Buffers() {
    for (int i = 0; i < static_cast<int>(ptrs_.size()); ++i) {
      if (ptrs_[i] != nullptr) {
        static_cast<void>(Release(i));
      }
    }
  }
  hipError_t Release(int i) {
    void* p = ptrs_.at(i);
    ptrs_.at(i) = nullptr;
    switch (kind_) {
      case Kind::kDevice:
        return hipFree(p);
      case Kind::kHost:
        return hipHostFree(p);
      case Kind::kRegistered: {
        const hipError_t status = hipHostUnregister(p);
        std::free(p);
        return status;
      }
    }
    return hipErrorInvalidValue;
  }

 private:
  Kind kind_;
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
 * Test Description
 * ------------------------
 *  - Other threads can synchronize the device and each stream while hipDeviceSynchronize waits for
 *    the same streams; every call succeeds and returns after the work submitted before it.
 * Test source
 * ------------------------
 *  - unit/synchronization/device_wide_sync.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 7.19
 */
HIP_TEST_CASE(Unit_hipDeviceSynchronize_ConcurrentSyncsOfSameStreams) {
  CheckConcurrentSyncsOfSameStreams([](int) { return hipDeviceSynchronize(); });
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
  // One buffer per call: the check makes one call per stream
  Buffers buffers(Buffers::Kind::kDevice, kStreams);
  CheckSyncSkipsLaterWork([&](int call) { return buffers.Release(call); });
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
  // One buffer per call: the check makes one call per stream
  Buffers buffers(Buffers::Kind::kDevice, kStreams);
  CheckSyncWaitsForAllBusyStreams([&](int call) { return buffers.Release(call); });
}

/**
 * Test Description
 * ------------------------
 *  - Other threads can synchronize the device and each stream while hipFree waits for
 *    the same streams; every call succeeds and returns after the work submitted before it.
 * Test source
 * ------------------------
 *  - unit/synchronization/device_wide_sync.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 7.19
 */
HIP_TEST_CASE(Unit_hipFree_ConcurrentSyncsOfSameStreams) {
  // One buffer per call: the check makes one call per stream
  Buffers buffers(Buffers::Kind::kDevice, kStreams);
  CheckConcurrentSyncsOfSameStreams([&](int call) { return buffers.Release(call); });
}

/**
 * End doxygen group hipFree.
 * @}
 */

/**
 * @addtogroup hipHostFree hipHostFree
 * @{
 * @ingroup MemoryTest
 */

/**
 * Test Description
 * ------------------------
 *  - hipHostFree, which synchronizes the device, waits for the work submitted before it, not for
 *    work another thread submits while it waits.
 * Test source
 * ------------------------
 *  - unit/synchronization/device_wide_sync.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 7.19
 */
HIP_TEST_CASE(Unit_hipHostFree_SkipsWorkSubmittedDuringCall) {
  // One buffer per call: the check makes one call per stream
  Buffers buffers(Buffers::Kind::kHost, kStreams);
  CheckSyncSkipsLaterWork([&](int call) { return buffers.Release(call); });
}

/**
 * Test Description
 * ------------------------
 *  - hipHostFree, which synchronizes the device, waits for every stream that has work when it is
 *    called.
 * Test source
 * ------------------------
 *  - unit/synchronization/device_wide_sync.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 7.19
 */
HIP_TEST_CASE(Unit_hipHostFree_WaitsForAllBusyStreams) {
  // One buffer per call: the check makes one call per stream
  Buffers buffers(Buffers::Kind::kHost, kStreams);
  CheckSyncWaitsForAllBusyStreams([&](int call) { return buffers.Release(call); });
}

/**
 * End doxygen group hipHostFree.
 * @}
 */

/**
 * @addtogroup hipHostUnregister hipHostUnregister
 * @{
 * @ingroup MemoryTest
 */

/**
 * Test Description
 * ------------------------
 *  - hipHostUnregister, which synchronizes the device, waits for the work submitted before it,
 *    not for work another thread submits while it waits.
 * Test source
 * ------------------------
 *  - unit/synchronization/device_wide_sync.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 7.19
 */
HIP_TEST_CASE(Unit_hipHostUnregister_SkipsWorkSubmittedDuringCall) {
  // One buffer per call: the check makes one call per stream
  Buffers buffers(Buffers::Kind::kRegistered, kStreams);
  CheckSyncSkipsLaterWork([&](int call) { return buffers.Release(call); });
}

/**
 * Test Description
 * ------------------------
 *  - hipHostUnregister, which synchronizes the device, waits for every stream that has work when
 *    it is called.
 * Test source
 * ------------------------
 *  - unit/synchronization/device_wide_sync.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 7.19
 */
HIP_TEST_CASE(Unit_hipHostUnregister_WaitsForAllBusyStreams) {
  // One buffer per call: the check makes one call per stream
  Buffers buffers(Buffers::Kind::kRegistered, kStreams);
  CheckSyncWaitsForAllBusyStreams([&](int call) { return buffers.Release(call); });
}

/**
 * End doxygen group hipHostUnregister.
 * @}
 */
