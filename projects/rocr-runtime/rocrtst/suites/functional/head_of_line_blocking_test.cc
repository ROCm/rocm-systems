/*
 * Copyright © Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#include "suites/functional/head_of_line_blocking_test.h"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <memory>
#include <thread>
#include <vector>

#include "common/base_rocr_utils.h"
#include "common/common.h"
#include "common/helper_funcs.h"
#include "common/os.h"
#include "gtest/gtest.h"
#include "hsa/hsa.h"
#include "hsa/hsa_ext_amd.h"
#include "suites/test_common/test_common.h"

namespace {

constexpr size_t kCopyBytes = 4 * 1024;

// The call that saturates the ring must return well inside this bound even
// when the ring stays full for the whole test; a caller that is still
// blocked after this long has not been bounded at all.
constexpr std::chrono::seconds kBoundedCallBudget(7);

// How long the probe calls' dependency stays held: under kBoundedCallBudget,
// so a probe that waits for the release still returns inside the budget.
constexpr std::chrono::seconds kHeldDependencyDuration(3);

// Threads enough to saturate a 64-slot ring with 2 packets (one barrier, one
// dispatch) each, with margin.
constexpr int kSaturatingThreads = 48;

// DrainingRingDoesNotTimeOut: enough gated copies to fill the internal ring
// twice over, a ring-wait timeout (set by the test's main.cc entry through
// HSA_BLIT_RING_WAIT_TIMEOUT_MS) well above the drain interval, and a wide copy
// whose barrier packets need several drained copies' worth of room.
constexpr int kMaxGatedCopies = 128;  // the internal ring is 64 packets (minimum AQL size)
constexpr int kWideCopyDeps = 60;  // 12 barrier packets + 1 dispatch
constexpr std::chrono::milliseconds kDrainInterval(1000);
constexpr std::chrono::milliseconds kStallDetect(500);
// Above the fixed 5 s total-wait bound an earlier revision of the fix used.
constexpr std::chrono::milliseconds kMinWideWait(5500);

class Signal {
 public:
  explicit Signal(hsa_signal_value_t initial) {
    created_ = hsa_signal_create(initial, 0, nullptr, &signal_) == HSA_STATUS_SUCCESS;
  }
  ~Signal() {
    if (created_) hsa_signal_destroy(signal_);
  }
  Signal(const Signal&) = delete;
  Signal& operator=(const Signal&) = delete;
  bool ok() const { return created_; }
  hsa_signal_t get() const { return signal_; }
  // See batch_copy_dep_signal_limit_test.cc: skip the destructor's
  // hsa_signal_destroy when a copy that references this signal may still be
  // outstanding at test teardown.
  void Leak() { created_ = false; }

 private:
  hsa_signal_t signal_ = {0};
  bool created_ = false;
};

class DeviceBuf {
 public:
  DeviceBuf() = default;
  ~DeviceBuf() {
    if (ptr_ != nullptr) hsa_amd_memory_pool_free(ptr_);
  }
  DeviceBuf(const DeviceBuf&) = delete;
  DeviceBuf& operator=(const DeviceBuf&) = delete;

  hsa_status_t Allocate(hsa_amd_memory_pool_t pool, size_t bytes,
                       const std::vector<hsa_agent_t>& agents) {
    hsa_status_t err = hsa_amd_memory_pool_allocate(pool, bytes, 0, &ptr_);
    if (err != HSA_STATUS_SUCCESS) {
      ptr_ = nullptr;
      return err;
    }
    return hsa_amd_agents_allow_access(static_cast<uint32_t>(agents.size()), agents.data(),
                                       nullptr, ptr_);
  }
  void* get() const { return ptr_; }
  void Leak() { ptr_ = nullptr; }

 private:
  void* ptr_ = nullptr;
};

}  // namespace

HeadOfLineBlockingTest::HeadOfLineBlockingTest() : TestBase() {
  set_title("RocR Head-of-Line Blocking On The Internal Kernel Blit Queue");
  set_description(
      "Checks that a submission on the internal kernel-blit queue returns in "
      "bounded time instead of spinning indefinitely behind another "
      "caller's still-pending dependency, whether the hazard is ring room "
      "(a saturated queue) or the blit's own lazy first-use initialization.");
}

HeadOfLineBlockingTest::~HeadOfLineBlockingTest() {}

void HeadOfLineBlockingTest::SetUp() {
  TestBase::SetUp();
  if (test_skipped_) return;
  ASSERT_SUCCESS(rocrtst::SetDefaultAgents(this));
  ASSERT_SUCCESS(rocrtst::SetPoolsTypical(this));
}

void HeadOfLineBlockingTest::Run() { TestBase::Run(); }
void HeadOfLineBlockingTest::Close() { TestBase::Close(); }
void HeadOfLineBlockingTest::DisplayResults() const { TestBase::DisplayResults(); }
void HeadOfLineBlockingTest::DisplayTestInfo() { TestBase::DisplayTestInfo(); }

namespace {
// Never used with an infinite timeout in this test: a wait that could itself
// hang would defeat the point of a test about bounded waits. Generous enough
// to drain every retired packet after the held dependency releases.
constexpr uint64_t kCleanupWaitSeconds = 20;

bool BoundedWaitForZero(hsa_signal_t signal, uint64_t timeout_s) {
  uint64_t freq = 0;
  if (hsa_system_get_info(HSA_SYSTEM_INFO_TIMESTAMP_FREQUENCY, &freq) != HSA_STATUS_SUCCESS)
    return false;
  return hsa_signal_wait_scacquire(signal, HSA_SIGNAL_CONDITION_EQ, 0, freq * timeout_s,
                                   HSA_WAIT_STATE_BLOCKED) == 0;
}
}  // namespace

void HeadOfLineBlockingTest::QueueFullBoundedWaitTest() {
  const hsa_agent_t gpu = *gpu_device1();
  const hsa_agent_t cpu = *cpu_device();
  const std::vector<hsa_agent_t> agents = {gpu, cpu};

  DeviceBuf src, dst;
  ASSERT_SUCCESS(src.Allocate(device_pool(), kCopyBytes, agents));
  ASSERT_SUCCESS(dst.Allocate(device_pool(), kCopyBytes, agents));

  // One held-open dependency gates every saturating copy, so none of their
  // barrier packets retires until it is released below, and the ring stays
  // full for as long as that takes.
  Signal held(1);
  ASSERT_TRUE(held.ok());

  // Every signal is created before any thread starts: a fatal assertion after
  // that point would return with joinable threads and call std::terminate.
  std::vector<std::unique_ptr<Signal>> completions;
  for (int i = 0; i < kSaturatingThreads; ++i) {
    completions.push_back(std::make_unique<Signal>(1));
    ASSERT_TRUE(completions.back()->ok());
  }
  Signal probe_done(1);
  ASSERT_TRUE(probe_done.ok());

  // Per-thread outcome: a submission call that returns HSA_STATUS_SUCCESS
  // queued a packet and its completion signal must eventually be waited on;
  // one that returns an error queued nothing, and waiting on its signal
  // would hang forever. Recording status per thread, rather than assuming
  // success, is the only way to join cleanly either way.
  struct Outcome {
    hsa_status_t status = HSA_STATUS_ERROR;
    std::chrono::steady_clock::duration elapsed{};
  };
  std::vector<Outcome> outcomes(kSaturatingThreads);
  std::atomic<int> returned(0);
  std::vector<std::thread> submitters;
  for (int i = 0; i < kSaturatingThreads; ++i) {
    hsa_signal_t dep = held.get();
    hsa_signal_t comp = completions[i]->get();
    Outcome* outcome = &outcomes[i];
    submitters.emplace_back([&dst, &src, &returned, gpu, dep, comp, outcome]() {
      const auto start = std::chrono::steady_clock::now();
      outcome->status =
          hsa_amd_memory_async_copy(dst.get(), gpu, src.get(), gpu, kCopyBytes, 1, &dep, comp);
      outcome->elapsed = std::chrono::steady_clock::now() - start;
      returned.fetch_add(1, std::memory_order_release);
    });
  }

  // Watchdog: a join has no time limit, so wait for the calls to return for
  // at most twice the budget. A library without the bound keeps them blocked
  // until the held dependency is released; release it here so the threads can
  // be joined and the test fails the bound instead of hanging.
  const auto watchdog = std::chrono::steady_clock::now() + 2 * kBoundedCallBudget;
  while (returned.load(std::memory_order_acquire) < kSaturatingThreads &&
         std::chrono::steady_clock::now() < watchdog) {
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  const int returned_in_time = returned.load(std::memory_order_acquire);
  if (returned_in_time < kSaturatingThreads) {
    ADD_FAILURE() << "HANG: " << (kSaturatingThreads - returned_in_time)
                  << " saturating submissions still blocked after "
                  << (2 * kBoundedCallBudget).count() << " s; releasing the held dependency";
    hsa_signal_store_relaxed(held.get(), 0);
  }
  for (auto& t : submitters) t.join();

  // Every saturating submission call must itself have returned in bounded
  // time: on an unfixed ring the ones that found no room would still be
  // spinning. At least one must have found no room and been failed by the
  // bound; otherwise the ring was never saturated and the test proved nothing.
  int timed_out = 0;
  for (int i = 0; i < kSaturatingThreads; ++i) {
    if (outcomes[i].status == HSA_STATUS_ERROR_OUT_OF_RESOURCES) ++timed_out;
  }
  EXPECT_GT(timed_out, 0) << "no saturating submission was bounded: the ring never filled";
  for (int i = 0; i < kSaturatingThreads; ++i) {
    EXPECT_LT(outcomes[i].elapsed, kBoundedCallBudget)
        << "saturating submission " << i << " did not return in bounded time";
    EXPECT_TRUE(outcomes[i].status == HSA_STATUS_SUCCESS ||
               outcomes[i].status == HSA_STATUS_ERROR_OUT_OF_RESOURCES)
        << "saturating submission " << i << " returned unexpected status "
        << outcomes[i].status;
  }

  bool outstanding = false;
  // The probe below is only meaningful against a ring still held full.
  if (returned_in_time == kSaturatingThreads) {
    // Releases the held dependency after kHeldDependencyDuration. The probe,
    // issued on the still-full ring, then either waits for that release or is
    // failed by the bound; both must return inside kBoundedCallBudget. This
    // checks the ring recovers once the dependency resolves; the bound itself
    // is checked by the saturating submissions above.
    std::thread releaser([&held]() {
      std::this_thread::sleep_for(kHeldDependencyDuration);
      hsa_signal_store_relaxed(held.get(), 0);
    });

    const auto start = std::chrono::steady_clock::now();
    hsa_status_t status = hsa_amd_memory_async_copy(dst.get(), gpu, src.get(), gpu, kCopyBytes,
                                                    0, nullptr, probe_done.get());
    const auto elapsed = std::chrono::steady_clock::now() - start;
    releaser.join();

    // The probe's own submission call must return in bounded time regardless
    // of whether the ring opened up (HSA_STATUS_SUCCESS) or the bounded
    // timeout fired first (HSA_STATUS_ERROR_OUT_OF_RESOURCES): either is an
    // acceptable outcome post-fix, an unbounded wait is not.
    EXPECT_LT(elapsed, kBoundedCallBudget)
        << "submission on a saturated ring did not return in bounded time";
    EXPECT_TRUE(status == HSA_STATUS_SUCCESS || status == HSA_STATUS_ERROR_OUT_OF_RESOURCES)
        << "submission on a saturated ring returned unexpected status " << status;

    if (status == HSA_STATUS_SUCCESS &&
        !BoundedWaitForZero(probe_done.get(), kCleanupWaitSeconds)) {
      ADD_FAILURE() << "probe copy was queued but never completed";
      outstanding = true;
      probe_done.Leak();
    }
  }

  for (int i = 0; i < kSaturatingThreads; ++i) {
    if (outcomes[i].status != HSA_STATUS_SUCCESS) continue;  // nothing was queued
    if (!BoundedWaitForZero(completions[i]->get(), kCleanupWaitSeconds)) {
      ADD_FAILURE() << "saturating copy " << i << " was queued but never completed";
      outstanding = true;
      completions[i]->Leak();
    }
  }
  // A copy that may still run must not see its buffers or dependency freed.
  if (outstanding) {
    src.Leak();
    dst.Leak();
    held.Leak();
  }
}

void HeadOfLineBlockingTest::DrainingRingDoesNotTimeOutTest() {
  const hsa_agent_t gpu = *gpu_device1();
  const hsa_agent_t cpu = *cpu_device();
  const std::vector<hsa_agent_t> agents = {gpu, cpu};

  DeviceBuf src, dst;
  ASSERT_SUCCESS(src.Allocate(device_pool(), kCopyBytes, agents));
  ASSERT_SUCCESS(dst.Allocate(device_pool(), kCopyBytes, agents));

  // Each gated copy has its own dependency, so the ring can be drained one
  // copy (two packets) at a time, in submission order.
  std::vector<std::unique_ptr<Signal>> deps, completions;
  for (int i = 0; i < kMaxGatedCopies; ++i) {
    deps.push_back(std::make_unique<Signal>(1));
    ASSERT_TRUE(deps.back()->ok());
    completions.push_back(std::make_unique<Signal>(1));
    ASSERT_TRUE(completions.back()->ok());
  }
  // The wide copy's dependencies are already satisfied; they only make its
  // reservation need many slots, so it waits across several releases.
  std::vector<std::unique_ptr<Signal>> wide_dep_owners;
  std::vector<hsa_signal_t> wide_deps;
  for (int i = 0; i < kWideCopyDeps; ++i) {
    wide_dep_owners.push_back(std::make_unique<Signal>(0));
    ASSERT_TRUE(wide_dep_owners.back()->ok());
    wide_deps.push_back(wide_dep_owners.back()->get());
  }
  Signal wide_done(1);
  ASSERT_TRUE(wide_done.ok());

  // No fatal assertion from here until the submitter is joined.
  std::atomic<int> submitted(0);
  std::atomic<bool> stop(false);
  std::atomic<bool> submitter_done(false);
  std::vector<hsa_status_t> statuses(kMaxGatedCopies, HSA_STATUS_ERROR);
  hsa_status_t wide_status = HSA_STATUS_ERROR;
  std::chrono::steady_clock::duration wide_elapsed{};
  std::thread submitter([&]() {
    for (int i = 0; i < kMaxGatedCopies && !stop.load(std::memory_order_acquire); ++i) {
      hsa_signal_t dep = deps[i]->get();
      statuses[i] = hsa_amd_memory_async_copy(dst.get(), gpu, src.get(), gpu, kCopyBytes, 1,
                                              &dep, completions[i]->get());
      submitted.fetch_add(1, std::memory_order_release);
      if (statuses[i] != HSA_STATUS_SUCCESS) {
        submitter_done.store(true, std::memory_order_release);
        return;
      }
    }
    const auto start = std::chrono::steady_clock::now();
    wide_status = hsa_amd_memory_async_copy(dst.get(), gpu, src.get(), gpu, kCopyBytes,
                                            static_cast<uint32_t>(wide_deps.size()),
                                            wide_deps.data(), wide_done.get());
    wide_elapsed = std::chrono::steady_clock::now() - start;
    submitter_done.store(true, std::memory_order_release);
  });

  // The ring is full once the submitter stops making progress.
  int last = -1;
  auto last_change = std::chrono::steady_clock::now();
  const auto fill_deadline = last_change + std::chrono::seconds(30);
  while (std::chrono::steady_clock::now() < fill_deadline) {
    const int now_submitted = submitted.load(std::memory_order_acquire);
    if (now_submitted != last) {
      last = now_submitted;
      last_change = std::chrono::steady_clock::now();
    } else if (std::chrono::steady_clock::now() - last_change > kStallDetect) {
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  const int filled = submitted.load(std::memory_order_acquire);
  const bool ring_filled = filled < kMaxGatedCopies;
  EXPECT_TRUE(ring_filled) << "ring never filled with " << kMaxGatedCopies << " gated copies";

  // Let the blocked gated copy in, then make the submitter's next call the
  // wide copy, which needs several retired copies' worth of room.
  stop.store(true, std::memory_order_release);
  int released = 0;
  if (ring_filled) hsa_signal_store_relaxed(deps[released++]->get(), 0);

  // Drain one copy per kDrainInterval: the ring makes progress well inside
  // the configured ring-wait timeout every time, while the wide copy's call as
  // a whole waits several times that timeout.
  const auto drain_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(60);
  while (!submitter_done.load(std::memory_order_acquire) &&
         std::chrono::steady_clock::now() < drain_deadline) {
    std::this_thread::sleep_for(kDrainInterval);
    if (released < kMaxGatedCopies) hsa_signal_store_relaxed(deps[released++]->get(), 0);
  }
  const bool wide_in_time = submitter_done.load(std::memory_order_acquire);
  EXPECT_TRUE(wide_in_time) << "HANG: the submitter did not return while the ring drained";

  // Release everything left, then join.
  for (int i = released; i < kMaxGatedCopies; ++i) hsa_signal_store_relaxed(deps[i]->get(), 0);
  submitter.join();

  bool outstanding = false;
  const int total = submitted.load(std::memory_order_acquire);
  for (int i = 0; i < total; ++i) {
    EXPECT_EQ(statuses[i], HSA_STATUS_SUCCESS) << "gated copy " << i << " failed";
    if (statuses[i] != HSA_STATUS_SUCCESS) continue;
    if (!BoundedWaitForZero(completions[i]->get(), kCleanupWaitSeconds)) {
      ADD_FAILURE() << "gated copy " << i << " was queued but never completed";
      outstanding = true;
      completions[i]->Leak();
    }
  }

  // A ring that keeps draining is ordinary backpressure, never a stall: the
  // wide copy must be admitted, however long its call took in total.
  EXPECT_EQ(wide_status, HSA_STATUS_SUCCESS)
      << "a submission waiting on a draining ring failed after "
      << std::chrono::duration_cast<std::chrono::milliseconds>(wide_elapsed).count() << " ms";
  if (wide_status == HSA_STATUS_SUCCESS &&
      !BoundedWaitForZero(wide_done.get(), kCleanupWaitSeconds)) {
    ADD_FAILURE() << "wide copy was queued but never completed";
    outstanding = true;
    wide_done.Leak();
  }
  // A copy that may still run must not see its buffers or dependencies freed.
  if (outstanding) {
    src.Leak();
    dst.Leak();
    for (auto& d : deps) d->Leak();
    for (auto& d : wide_dep_owners) d->Leak();
  }
  // Proves the call really waited across more than one timeout period, so a
  // bound measured as total wait time (not stall time) would have failed it.
  if (wide_in_time && ring_filled) {
    EXPECT_GT(wide_elapsed, kMinWideWait)
        << "the wide copy never waited long enough to exercise the bound";
  }
}

void HeadOfLineBlockingTest::LazyBlitInitNotBlockedByPendingDependencyTest() {
  const hsa_agent_t gpu = *gpu_device1();
  const hsa_agent_t cpu = *cpu_device();
  const std::vector<hsa_agent_t> agents = {gpu, cpu};

  DeviceBuf host_backed_src, host_backed_dst, dev_src, dev_dst;
  ASSERT_SUCCESS(host_backed_src.Allocate(cpu_pool(), kCopyBytes, agents));
  ASSERT_SUCCESS(host_backed_dst.Allocate(cpu_pool(), kCopyBytes, agents));
  ASSERT_SUCCESS(dev_src.Allocate(device_pool(), kCopyBytes, agents));
  ASSERT_SUCCESS(dev_dst.Allocate(device_pool(), kCopyBytes, agents));

  // Held open for kHeldDependencyDuration: gates a D2H copy, which with SDMA
  // disabled constructs and uses the kernel blit before the D2D probe below
  // ever runs, leaving its BARRIER_AND pending on the shared internal queue.
  Signal held(1);
  ASSERT_TRUE(held.ok());
  Signal d2h_done(1);
  ASSERT_TRUE(d2h_done.ok());
  hsa_signal_t dep = held.get();
  hsa_status_t status = hsa_amd_memory_async_copy(host_backed_dst.get(), cpu, dev_src.get(), gpu,
                                                  kCopyBytes, 1, &dep, d2h_done.get());
  ASSERT_SUCCESS(status);

  // Created before the releaser starts: a fatal assertion after that point
  // would return with a joinable thread and call std::terminate.
  Signal d2d_done(1);
  ASSERT_TRUE(d2d_done.ok());

  std::thread releaser([&held]() {
    std::this_thread::sleep_for(kHeldDependencyDuration);
    hsa_signal_store_relaxed(held.get(), 0);
  });

  // First-ever same-GPU copy in this process: forces the device-to-device
  // kernel blit to construct lazily right now, while the D2H copy's
  // dependency above is still unreleased. The test's main.cc entry sets
  // HSA_FORCE_SDMA_SIZE=0; otherwise this small copy would reuse the
  // device-to-host blit and construct nothing.
  const auto start = std::chrono::steady_clock::now();
  status = hsa_amd_memory_async_copy(dev_dst.get(), gpu, dev_src.get(), gpu, kCopyBytes, 0,
                                     nullptr, d2d_done.get());
  const auto elapsed = std::chrono::steady_clock::now() - start;
  EXPECT_SUCCESS(status);

  EXPECT_LT(elapsed, kHeldDependencyDuration)
      << "first-use construction of the device-to-device blit waited for an "
         "unrelated caller's still-pending dependency";

  bool outstanding = false;
  if (status == HSA_STATUS_SUCCESS &&
      !BoundedWaitForZero(d2d_done.get(), kCleanupWaitSeconds)) {
    ADD_FAILURE() << "device-to-device probe copy was queued but never completed";
    outstanding = true;
    d2d_done.Leak();
  }
  releaser.join();
  if (!BoundedWaitForZero(d2h_done.get(), kCleanupWaitSeconds)) {
    ADD_FAILURE() << "device-to-host copy was queued but never completed";
    outstanding = true;
    d2h_done.Leak();
  }
  // A copy that may still run must not see its buffers or dependency freed.
  if (outstanding) {
    host_backed_src.Leak();
    host_backed_dst.Leak();
    dev_src.Leak();
    dev_dst.Leak();
    held.Leak();
  }
}
