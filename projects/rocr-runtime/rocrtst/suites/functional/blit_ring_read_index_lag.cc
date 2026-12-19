/*
 * Copyright © Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

/*
 * Regression test: a device-to-device copy with 300 dependency signals needs 60 barrier
 * packets plus its dispatch, close to the whole 64-packet internal blit ring. A queue may
 * publish its read index only in steps of several packets and leave the last partial step
 * unpublished while idle, so a request of that size can wait for room that never appears.
 * At every ring offset the copy must complete promptly, the call must not wait for the
 * copy's own dependencies, and every dependency must still gate the copy.
 *
 * SDMA is disabled for the test so these copies always use the blit kernel; some targets
 * otherwise route same-device copies to SDMA.
 */

#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

#include "gtest/gtest.h"

namespace {

constexpr uint32_t kNumDepSignals = 300;
constexpr uint32_t kMaxPrefill = 15;
// At or above the runtime's default small-copy SDMA threshold, so a same-device copy is not
// routed to SDMA for its size alone.
constexpr size_t kCopyBytes = 1024 * 1024;
constexpr size_t kCopyDwords = kCopyBytes / sizeof(uint32_t);
// Lets the queue go idle, which is when an unpublished partial read step persists.
constexpr auto kIdle = std::chrono::milliseconds(20);
// A 1 MiB device copy takes well under a millisecond. A copy stuck on ring room waits forever,
// or about one second where kernel NUMA balancing happens to disturb the process; the bound
// leaves margin over that second for a loaded machine. The held-dependency test catches the
// one-second stall through the call time instead.
constexpr auto kCopyBound = std::chrono::milliseconds(3000);
constexpr auto kReleaseDelay = std::chrono::milliseconds(100);
// The call only reserves ring room and writes packets; it must not wait for a dependency.
constexpr double kMaxCallMs = 50.0;
constexpr uint32_t kMaxNudges = 64;

// Joins its thread in the destructor, so a failing ASSERT that returns early
// from the test body still joins instead of calling std::terminate.
class JoiningThread {
 public:
  explicit JoiningThread(std::thread t) : thread_(std::move(t)) {}
  ~JoiningThread() {
    if (thread_.joinable()) thread_.join();
  }
  void join() {
    if (thread_.joinable()) thread_.join();
  }
  JoiningThread(const JoiningThread&) = delete;
  JoiningThread& operator=(const JoiningThread&) = delete;

 private:
  std::thread thread_;
};

hsa_status_t FindGpu(hsa_agent_t agent, void* data) {
  hsa_device_type_t type;
  hsa_status_t err = hsa_agent_get_info(agent, HSA_AGENT_INFO_DEVICE, &type);
  if (err != HSA_STATUS_SUCCESS) return err;
  if (type != HSA_DEVICE_TYPE_GPU) return HSA_STATUS_SUCCESS;
  *static_cast<hsa_agent_t*>(data) = agent;
  return HSA_STATUS_INFO_BREAK;
}

hsa_status_t FindCoarsePool(hsa_amd_memory_pool_t pool, void* data) {
  hsa_amd_segment_t segment;
  if (hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_SEGMENT, &segment) !=
          HSA_STATUS_SUCCESS ||
      segment != HSA_AMD_SEGMENT_GLOBAL)
    return HSA_STATUS_SUCCESS;
  bool alloc_allowed = false;
  if (hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_RUNTIME_ALLOC_ALLOWED,
                                   &alloc_allowed) != HSA_STATUS_SUCCESS ||
      !alloc_allowed)
    return HSA_STATUS_SUCCESS;
  uint32_t flags = 0;
  if (hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS, &flags) !=
          HSA_STATUS_SUCCESS ||
      (flags & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_COARSE_GRAINED) == 0)
    return HSA_STATUS_SUCCESS;
  *static_cast<hsa_amd_memory_pool_t*>(data) = pool;
  return HSA_STATUS_INFO_BREAK;
}

uint64_t TicksFor(std::chrono::milliseconds ms) {
  uint64_t ticks_per_second = 0;
  if (hsa_system_get_info(HSA_SYSTEM_INFO_TIMESTAMP_FREQUENCY, &ticks_per_second) !=
          HSA_STATUS_SUCCESS ||
      ticks_per_second == 0)
    return UINT64_MAX;
  return ticks_per_second / 1000 * uint64_t(ms.count());
}

double MsSince(std::chrono::steady_clock::time_point start) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
      .count();
}

class BlitRingReadIndexLag : public ::testing::Test {
 protected:
  void SetUp() override {
    const char* sdma = getenv("HSA_ENABLE_SDMA");
    had_sdma_ = (sdma != nullptr);
    saved_sdma_ = had_sdma_ ? sdma : "";
    setenv("HSA_ENABLE_SDMA", "0", 1);
    ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_init());
    initialized_ = true;
    ASSERT_EQ(HSA_STATUS_INFO_BREAK, hsa_iterate_agents(FindGpu, &gpu_)) << "no GPU agent";
    ASSERT_EQ(HSA_STATUS_INFO_BREAK,
              hsa_amd_agent_iterate_memory_pools(gpu_, FindCoarsePool, &pool_))
        << "no allocatable coarse-grained device pool";
    ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_amd_memory_pool_allocate(pool_, kCopyBytes, 0, &src_));
    ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_amd_memory_pool_allocate(pool_, kCopyBytes, 0, &dst_));
    ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_amd_memory_pool_allocate(pool_, kCopyBytes, 0, &scratch_));
    ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_signal_create(1, 0, nullptr, &done_));
    deps_.resize(kNumDepSignals);
    for (hsa_signal_t& sig : deps_)
      ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_signal_create(0, 0, nullptr, &sig));
  }

  void TearDown() override {
    for (hsa_signal_t sig : deps_)
      if (sig.handle != 0) hsa_signal_destroy(sig);
    if (done_.handle != 0) hsa_signal_destroy(done_);
    if (scratch_ != nullptr) hsa_amd_memory_pool_free(scratch_);
    if (dst_ != nullptr) hsa_amd_memory_pool_free(dst_);
    if (src_ != nullptr) hsa_amd_memory_pool_free(src_);
    if (initialized_) {
      EXPECT_EQ(HSA_STATUS_SUCCESS, hsa_shut_down());
    }
    if (had_sdma_)
      setenv("HSA_ENABLE_SDMA", saved_sdma_.c_str(), 1);
    else
      unsetenv("HSA_ENABLE_SDMA");
  }

  // One dependency-free copy on the same path as the copy under test, waited to completion.
  // Each one also moves the internal ring on, which is how a stuck reservation is freed.
  bool SmallCopy() {
    hsa_signal_store_relaxed(done_, 1);
    if (hsa_amd_memory_async_copy(scratch_, gpu_, src_, gpu_, kCopyBytes, 0, nullptr, done_) !=
        HSA_STATUS_SUCCESS)
      return false;
    return hsa_signal_wait_scacquire(done_, HSA_SIGNAL_CONDITION_EQ, 0,
                                     TicksFor(std::chrono::seconds(5)),
                                     HSA_WAIT_STATE_BLOCKED) == 0;
  }

  // Leaves the internal ring at offset @p p from where the previous copy left it, then idle.
  void Prefill(uint32_t p) {
    for (uint32_t i = 0; i < p; ++i) ASSERT_TRUE(SmallCopy()) << "prefill copy failed";
    std::this_thread::sleep_for(kIdle);
  }

  bool Holds(const void* buffer, uint32_t value) {
    std::vector<uint32_t> readback(kCopyDwords, 0);
    if (hsa_memory_copy(readback.data(), buffer, kCopyBytes) != HSA_STATUS_SUCCESS) return false;
    size_t bad = 0;
    for (uint32_t v : readback) bad += (v != value);
    return bad == 0;
  }

  struct Outcome {
    hsa_status_t status = HSA_STATUS_ERROR;
    double call_ms = 0;
    double complete_ms = 0;
    bool in_bound = false;
    bool released_early = false;  // completed before a held dependency was released
  };

  // Issues the 300-dependency copy from a worker thread, so a call stuck waiting for ring room
  // cannot hang the test: past the bound, dependency-free copies are queued from this thread
  // until the call gets its room, and the copy is reported late instead. @p hold_first keeps
  // deps_[0] - in the first barrier packet, so the farthest from the dispatch - unsatisfied
  // until kReleaseDelay after the call starts.
  Outcome BigCopy(uint32_t fill_value, bool hold_first) {
    Outcome out;
    hsa_signal_t copy_done;
    if (hsa_signal_create(1, 0, nullptr, &copy_done) != HSA_STATUS_SUCCESS) return out;
    if (hold_first) hsa_signal_store_screlease(deps_[0], 1);

    std::atomic<bool> returned(false);
    const auto start = std::chrono::steady_clock::now();
    JoiningThread releaser(std::thread([&] {
      if (!hold_first) return;
      std::this_thread::sleep_for(kReleaseDelay);
      if (hsa_signal_load_scacquire(copy_done) == 0) out.released_early = true;
      hsa_signal_store_screlease(deps_[0], 0);
    }));
    JoiningThread caller(std::thread([&] {
      out.status = hsa_amd_memory_async_copy(dst_, gpu_, src_, gpu_, kCopyBytes, kNumDepSignals,
                                             deps_.data(), copy_done);
      out.call_ms = MsSince(start);
      returned.store(true);
    }));

    const auto bound = kCopyBound + (hold_first ? kReleaseDelay : std::chrono::milliseconds(0));
    hsa_signal_value_t left = hsa_signal_wait_scacquire(copy_done, HSA_SIGNAL_CONDITION_EQ, 0,
                                                        TicksFor(bound), HSA_WAIT_STATE_BLOCKED);
    out.in_bound = (left == 0 && returned.load());
    for (uint32_t n = 0; !returned.load() && n < kMaxNudges; ++n) {
      if (!SmallCopy()) break;
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    if (!returned.load()) {
      // Neither the bound nor kMaxNudges extra copies freed the call. Its thread cannot be
      // joined or the runtime shut down under it, so end the process rather than hang the suite.
      std::cerr << "BlitRingReadIndexLag: async copy call still blocked after " << kMaxNudges
                << " extra copies; aborting the test process" << std::endl;
      std::_Exit(EXIT_FAILURE);
    }
    caller.join();
    if (out.status == HSA_STATUS_SUCCESS)
      left = hsa_signal_wait_scacquire(copy_done, HSA_SIGNAL_CONDITION_EQ, 0,
                                       TicksFor(std::chrono::seconds(10)), HSA_WAIT_STATE_BLOCKED);
    out.complete_ms = MsSince(start);
    releaser.join();
    hsa_signal_destroy(copy_done);

    if (out.status == HSA_STATUS_SUCCESS && left == 0) {
      EXPECT_TRUE(Holds(dst_, fill_value))
          << "destination not holding the source value " << fill_value;
    } else {
      out.in_bound = false;
    }
    return out;
  }

  // Submits @p op with all 300 dependencies through the batch API. A gated batch call refuses
  // with OUT_OF_RESOURCES, retryably, when the ring lacks room for it, so it is retried until
  // kCopyBound; it must be admitted and complete within that bound.
  void BatchWithManyDependencies(hsa_amd_memory_copy_op_t op, uint32_t p) {
    hsa_signal_t op_done;
    ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_signal_create(1, 0, nullptr, &op_done));
    op.completion_signal = op_done;
    const auto start = std::chrono::steady_clock::now();
    hsa_status_t status;
    uint32_t refusals = 0;
    while (true) {
      status = hsa_amd_memory_async_batch_copy(&op, 1, kNumDepSignals, deps_.data());
      if (status != HSA_STATUS_ERROR_OUT_OF_RESOURCES ||
          std::chrono::steady_clock::now() - start > kCopyBound)
        break;
      ++refusals;
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    const double admitted_ms = MsSince(start);
    hsa_signal_value_t left = 1;
    if (status == HSA_STATUS_SUCCESS)
      left = hsa_signal_wait_scacquire(op_done, HSA_SIGNAL_CONDITION_EQ, 0, TicksFor(kCopyBound),
                                       HSA_WAIT_STATE_BLOCKED);
    std::cout << "prefill " << p << ": status 0x" << std::hex << status << std::dec
              << " refusals " << refusals << " admitted_ms " << admitted_ms << " complete_ms "
              << MsSince(start) << std::endl;
    EXPECT_EQ(HSA_STATUS_SUCCESS, status) << "prefill " << p << ": not admitted within "
                                          << kCopyBound.count() << " ms";
    EXPECT_EQ(0, left) << "prefill " << p << ": not complete within bound";
    hsa_signal_destroy(op_done);
  }

  bool initialized_ = false;
  bool had_sdma_ = false;
  std::string saved_sdma_;
  hsa_agent_t gpu_ = {0};
  hsa_amd_memory_pool_t pool_ = {0};
  void* src_ = nullptr;
  void* dst_ = nullptr;
  void* scratch_ = nullptr;
  hsa_signal_t done_ = {0};
  std::vector<hsa_signal_t> deps_;
};

// The ring offset left by earlier traffic decides whether one large request fits, so the
// copy is repeated after 0..kMaxPrefill dependency-free copies, each followed by an idle gap.
TEST_F(BlitRingReadIndexLag, ManyDependenciesCompleteAtEveryRingOffset) {
  ASSERT_TRUE(SmallCopy()) << "warm-up copy failed";
  uint32_t late = 0;
  for (uint32_t p = 0; p <= kMaxPrefill; ++p) {
    const uint32_t value = 0x5a5a0000u + p;
    ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_amd_memory_fill(src_, value, kCopyDwords));
    ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_amd_memory_fill(dst_, 0, kCopyDwords));
    Prefill(p);

    const Outcome out = BigCopy(value, false);
    std::cout << "prefill " << p << ": status 0x" << std::hex << out.status << std::dec
              << " call_ms " << out.call_ms << " complete_ms " << out.complete_ms << std::endl;
    EXPECT_EQ(HSA_STATUS_SUCCESS, out.status) << "prefill " << p;
    EXPECT_TRUE(out.in_bound) << "prefill " << p << ": copy with " << kNumDepSignals
                              << " dependencies took " << out.complete_ms << " ms";
    if (!out.in_bound) ++late;
  }
  EXPECT_EQ(0u, late) << late << " of " << (kMaxPrefill + 1) << " ring offsets were late";
}

// With its first dependency held by another thread, the call must still return at once - it
// must not wait for its own dependencies - and the copy must not complete before the release.
TEST_F(BlitRingReadIndexLag, HeldDependencyDoesNotBlockTheCall) {
  ASSERT_TRUE(SmallCopy()) << "warm-up copy failed";
  for (uint32_t p = 0; p <= kMaxPrefill; ++p) {
    const uint32_t value = 0xa5a50000u + p;
    ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_amd_memory_fill(src_, value, kCopyDwords));
    ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_amd_memory_fill(dst_, 0, kCopyDwords));
    Prefill(p);

    const Outcome out = BigCopy(value, true);
    std::cout << "held prefill " << p << ": status 0x" << std::hex << out.status << std::dec
              << " call_ms " << out.call_ms << " complete_ms " << out.complete_ms << std::endl;
    EXPECT_EQ(HSA_STATUS_SUCCESS, out.status) << "prefill " << p;
    EXPECT_LT(out.call_ms, kMaxCallMs) << "prefill " << p << ": the call waited";
    EXPECT_FALSE(out.released_early)
        << "prefill " << p << ": copy completed before its first dependency was released";
    EXPECT_TRUE(out.in_bound) << "prefill " << p << ": took " << out.complete_ms << " ms";
  }
}

// A single-dispatch shader swap carrying all 300 dependencies, at every ring offset.
TEST_F(BlitRingReadIndexLag, BatchSwapWithManyDependencies) {
  ASSERT_TRUE(SmallCopy()) << "warm-up copy failed";
  hsa_amd_memory_copy_op_t op = {};
  op.version = HSA_AMD_MEMORY_COPY_OP_VERSION;
  op.type = HSA_AMD_MEMORY_COPY_OP_LINEAR_SWAP;
  op.num_entries = 0;
  op.src = src_;
  op.src_agent = gpu_;
  op.dst = dst_;
  op.dst_agent = gpu_;
  op.src_size = kCopyBytes;
  op.dst_size = kCopyBytes;

  // Capability: a dependency-free swap. Without SDMA the agent reports no copy properties, so
  // whether the shader swap exists is only observable this way.
  {
    hsa_signal_t probe_done;
    ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_signal_create(1, 0, nullptr, &probe_done));
    op.completion_signal = probe_done;
    const hsa_status_t probe = hsa_amd_memory_async_batch_copy(&op, 1, 0, nullptr);
    if (probe == HSA_STATUS_SUCCESS) {
      EXPECT_EQ(0, hsa_signal_wait_scacquire(probe_done, HSA_SIGNAL_CONDITION_EQ, 0,
                                             TicksFor(kCopyBound), HSA_WAIT_STATE_BLOCKED));
    }
    hsa_signal_destroy(probe_done);
    if (probe == HSA_STATUS_ERROR_INVALID_ARGUMENT) {
      // The vendored gtest predates GTEST_SKIP(); emit the grep-able marker instead.
      std::cout << "[ SKIPPED ] shader swap not available on this agent." << std::endl;
      return;
    }
    ASSERT_EQ(HSA_STATUS_SUCCESS, probe);
  }

  for (uint32_t p = 0; p <= kMaxPrefill; ++p) {
    const uint32_t a = 0x11110000u + p, b = 0x22220000u + p;
    ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_amd_memory_fill(src_, a, kCopyDwords));
    ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_amd_memory_fill(dst_, b, kCopyDwords));
    Prefill(p);
    BatchWithManyDependencies(op, p);
    EXPECT_TRUE(Holds(src_, b) && Holds(dst_, a)) << "prefill " << p << ": not swapped";
  }
}

// A single-dispatch shader broadcast to two destinations carrying all 300 dependencies, at
// every ring offset.
TEST_F(BlitRingReadIndexLag, BatchBroadcastWithManyDependencies) {
  uint32_t max_dst = 0;
  ASSERT_EQ(HSA_STATUS_SUCCESS,
            hsa_agent_get_info(gpu_, static_cast<hsa_agent_info_t>(
                                         HSA_AMD_AGENT_INFO_MAX_BROADCAST_DESTINATIONS),
                               &max_dst));
  if (max_dst < 2) {
    std::cout << "[ SKIPPED ] agent reports " << max_dst << " broadcast destinations." << std::endl;
    return;
  }
  ASSERT_TRUE(SmallCopy()) << "warm-up copy failed";

  // A destination of its own: the prefill copies write scratch_.
  void* dst2 = nullptr;
  ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_amd_memory_pool_allocate(pool_, kCopyBytes, 0, &dst2));
  void* dsts[2] = {dst_, dst2};
  hsa_agent_t dst_agents[2] = {gpu_, gpu_};
  hsa_amd_memory_copy_op_t op = {};
  op.version = HSA_AMD_MEMORY_COPY_OP_VERSION;
  op.type = HSA_AMD_MEMORY_COPY_OP_LINEAR_BROADCAST;
  op.num_entries = 2;
  op.src = src_;
  op.src_agent = gpu_;
  op.dst_list = dsts;
  op.dst_agent_list = dst_agents;
  op.size = kCopyBytes;

  for (uint32_t p = 0; p <= kMaxPrefill; ++p) {
    const uint32_t value = 0x33330000u + p;
    ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_amd_memory_fill(src_, value, kCopyDwords));
    ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_amd_memory_fill(dst_, 0, kCopyDwords));
    ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_amd_memory_fill(dst2, 0, kCopyDwords));
    Prefill(p);
    BatchWithManyDependencies(op, p);
    EXPECT_TRUE(Holds(dst_, value) && Holds(dst2, value))
        << "prefill " << p << ": destinations not written";
  }
  hsa_amd_memory_pool_free(dst2);
}

}  // namespace
