/*
 * Copyright © Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#include <errno.h>
#include <stdlib.h>

#include <atomic>
#include <chrono>  // NOLINT(build/c++11)
#include <exception>
#include <iostream>
#include <string>
#include <thread>  // NOLINT(build/c++11)
#include <vector>

#include "suites/functional/signal_wait_race.h"
#include "common/base_rocr_utils.h"
#include "common/common.h"
#include "gtest/gtest.h"
#include "hsa/hsa.h"

namespace {

// Number of threads that block on the same signal in each round. The point of
// the test is contention on one wake-up path, so this is deliberately well
// above any plausible agent count rather than derived from the agent list.
const uint32_t kDefaultWaiterCount = 32;

// Number of create / block / release / destroy rounds. A lost wake-up lives in
// a window of a few microseconds, so it is the round count, not the thread
// count, that decides whether the test ever lands inside that window.
const uint32_t kDefaultRoundCount = 500;

// Upper bounds, so that an operator supplied value cannot turn the test into
// something that outlives a CI slot.
const uint32_t kMaxWaiterCount = 1024;
const uint32_t kMaxRoundCount = 100000;

const hsa_signal_value_t kInitialValue = 0;
const hsa_signal_value_t kReleaseValue = 1;

// Wall clock budget for every waiter of one round to observe the release.
// Generous: this is not a performance threshold, it is the line between
// "woke up" and "did not wake up at all".
const std::chrono::seconds kRoundBudget(5);

// Additional budget in which the release store is repeated. Entering this
// phase already means the round has failed; the repeated store exists only so
// that a lost wake-up ends as a reported failure instead of as a hung job.
const std::chrono::seconds kRecoveryBudget(5);

// Length of one blocked wait call, in seconds. Every wait the test issues is
// bounded by this, and the waiter re-checks its own wall clock deadline
// between calls. A regression therefore surfaces as a failing test rather
// than as a test that never returns.
const double kWaitSliceSeconds = 0.25;

// Spread of the delay between releasing the waiters and storing the release
// value, in microseconds, and the per-round step across that spread. Reaches
// past the 200 us hardware memory-monitor spin window in
// InterruptSignal::WaitRelaxed, so some rounds release while a waiter is
// genuinely parked on the kernel event. Both are prime, and stepping by
// kReleaseDelayStrideUsec instead of 1 covers the full spread across a run far
// shorter than kReleaseDelaySpreadUsec rounds.
const uint32_t kReleaseDelaySpreadUsec = 4001;
const uint32_t kReleaseDelayStrideUsec = 1009;

// Bound on how long a waiter may take to report the release, measured from
// the release timestamp below. A real kernel wake-up returns in well under a
// millisecond; a lost one only surfaces at the next wait-slice timeout, i.e.
// after most of kWaitSliceSeconds. Half of that slice is ample margin against
// scheduler jitter without risking a false pass.
const std::chrono::milliseconds kMaxWakeLatency(125);

// State shared between the waiter threads and the thread that releases them.
struct RaceContext {
  hsa_signal_t signal;
  uint64_t wait_slice_ticks;
  std::atomic<uint32_t> ready;
  std::atomic<uint32_t> woken;
  std::atomic<uint32_t> missed;
  std::atomic<bool> go;

  // steady_clock epoch nanoseconds at which the release value was stored, set
  // by the main thread just before the store. A waiter only reads this after
  // observing the release, so the store's own scacquire/screlease ordering
  // already covers it.
  std::atomic<int64_t> release_time_ns;
};

// Read an unsigned override from the environment, clamped to a sane range.
uint32_t ReadCountOverride(const char* name, uint32_t fallback, uint32_t max_value) {
  const char* raw = getenv(name);

  if (raw == nullptr || *raw == '\0') {
    return fallback;
  }

  errno = 0;
  char* end = nullptr;
  uint64_t parsed = strtoull(raw, &end, 10);

  if (errno != 0 || end == raw || *end != '\0' || parsed == 0 || parsed > max_value) {
    std::cout << "Ignoring out of range value for " << name << ": " << raw << std::endl;
    return fallback;
  }

  return static_cast<uint32_t>(parsed);
}

// Busy wait, used instead of sleeping because the delays being swept are
// shorter than the granularity of a sleep on a loaded system.
void SpinMicroseconds(uint32_t usec) {
  if (usec == 0) {
    return;
  }

  const std::chrono::steady_clock::time_point end =
      std::chrono::steady_clock::now() + std::chrono::microseconds(usec);

  while (std::chrono::steady_clock::now() < end) {
  }
}

// One waiter. Blocks on the shared signal until it observes the release value
// or until its own deadline passes, re-testing the condition in a loop since
// the timeout is only a hint. A slice that only times out before observing
// the release still reports the value once it is set, so woke_promptly below
// is what actually tells a real wake-up apart from a lost one.
void WaiterThread(RaceContext* ctx) {
  ctx->ready.fetch_add(1, std::memory_order_release);

  while (!ctx->go.load(std::memory_order_acquire)) {
    std::this_thread::yield();
  }

  const std::chrono::steady_clock::time_point deadline =
      std::chrono::steady_clock::now() + kRoundBudget + kRecoveryBudget;
  hsa_signal_value_t observed = kInitialValue;
  bool woke_promptly = false;

  do {
    observed = hsa_signal_wait_scacquire(ctx->signal, HSA_SIGNAL_CONDITION_EQ, kReleaseValue,
                                         ctx->wait_slice_ticks, HSA_WAIT_STATE_BLOCKED);

    if (observed == kReleaseValue) {
      const int64_t release_ns = ctx->release_time_ns.load(std::memory_order_relaxed);
      const std::chrono::steady_clock::time_point release_time(
          std::chrono::duration_cast<std::chrono::steady_clock::duration>(
              std::chrono::nanoseconds(release_ns)));
      const std::chrono::steady_clock::duration latency =
          std::chrono::steady_clock::now() - release_time;
      woke_promptly = (release_ns != 0) && (latency <= kMaxWakeLatency);
    }
  } while (observed != kReleaseValue && std::chrono::steady_clock::now() < deadline);

  if (observed == kReleaseValue && woke_promptly) {
    ctx->woken.fetch_add(1, std::memory_order_release);
  } else {
    ctx->missed.fetch_add(1, std::memory_order_release);
  }
}

// Wait for an atomic counter to reach a target, bounded by a wall clock
// budget. Returns true if the target was reached.
bool AwaitCount(const std::atomic<uint32_t>& counter, uint32_t target,
                std::chrono::steady_clock::duration budget) {
  const std::chrono::steady_clock::time_point deadline =
      std::chrono::steady_clock::now() + budget;

  while (counter.load(std::memory_order_acquire) < target) {
    if (std::chrono::steady_clock::now() >= deadline) {
      return false;
    }
    std::this_thread::sleep_for(std::chrono::microseconds(100));
  }

  return true;
}

}  // namespace

SignalWaitRaceTest::SignalWaitRaceTest(void)
    : TestBase(),
      waiter_count_(kDefaultWaiterCount),
      round_count_(kDefaultRoundCount),
      wait_slice_ticks_(0),
      rounds_passed_(0),
      missed_wakeups_(0) {
  set_title("RocR Signal Concurrent Wait Race Test");
  set_description("This test repeatedly blocks many threads on one signal and releases them "
                  "with a single store, checking that no waiter misses the wake-up");
}

SignalWaitRaceTest::~SignalWaitRaceTest(void) {
}

// Any 1-time setup involving member variables used in the rest of the test
// should be done here.
void SignalWaitRaceTest::SetUp(void) {
  hsa_status_t err;

  TestBase::SetUp();
  if (test_skipped_) return;

  err = rocrtst::SetDefaultAgents(this);
  ASSERT_EQ(HSA_STATUS_SUCCESS, err);

  waiter_count_ = ReadCountOverride("ROCRTST_SIGNAL_RACE_WAITERS", kDefaultWaiterCount,
                                    kMaxWaiterCount);
  round_count_ = ReadCountOverride("ROCRTST_SIGNAL_RACE_ROUNDS", kDefaultRoundCount,
                                   kMaxRoundCount);

  // Convert the per-call wait bound from seconds into the tick domain that the
  // signal wait interfaces use.
  uint64_t frequency = 0;
  err = hsa_system_get_info(HSA_SYSTEM_INFO_TIMESTAMP_FREQUENCY, &frequency);
  ASSERT_EQ(HSA_STATUS_SUCCESS, err);
  ASSERT_NE(0u, frequency);

  wait_slice_ticks_ = static_cast<uint64_t>(frequency * kWaitSliceSeconds);
  ASSERT_NE(0u, wait_slice_ticks_);

  return;
}

void SignalWaitRaceTest::Run(void) {
  if (!rocrtst::CheckProfile(this)) {
    return;
  }

  TestBase::Run();
}

void SignalWaitRaceTest::DisplayTestInfo(void) {
  TestBase::DisplayTestInfo();
}

void SignalWaitRaceTest::DisplayResults(void) const {
  if (!rocrtst::CheckProfile(this)) {
    return;
  }

  std::cout << "Rounds completed with every waiter woken: " << rounds_passed_ << " of "
            << round_count_ << std::endl;
  std::cout << "Waiters that missed the wake-up: " << missed_wakeups_ << std::endl;

  return;
}

void SignalWaitRaceTest::Close(void) {
  // This will close handles opened within rocrtst utility calls and call
  // hsa_shut_down(), so it should be done after other hsa cleanup
  TestBase::Close();
}

/*
 * Test Name: TestConcurrentWaitRace
 * Scope: Conformance, stress
 *
 * Purpose: Verifies that a single store that satisfies a wait condition wakes
 * every host thread blocked on that signal. The runtime and the thunk share
 * one kernel event per signal, so a waiter that is still being registered when
 * the store lands has historically been at risk of never being woken. That is
 * a lost wake-up, and it shows up to the application as a thread that is stuck
 * forever.
 *
 * Test Description:
 * 1) Create one signal with the initial value.
 * 2) Start many waiter threads, well above the number of agents, and hold them
 *    at a start gate until all of them exist.
 * 3) Open the gate, wait a delay that is swept across rounds and reaches past
 *    the memory-monitor spin window every wait call starts with, record the
 *    release timestamp, then store the release value once from the main
 *    thread.
 * 4) Give the waiters a bounded budget to report the release value promptly,
 *    measured from the recorded timestamp; one that only notices it at its
 *    own wait-slice timeout is counted as missed, since that is what a lost
 *    kernel notification looks like to the caller.
 * 5) If any waiter has not reported in time, repeat the store for a further
 *    bounded period. This is recovery only: having to do it is the failure.
 * 6) Join the waiters, check the counts and destroy the signal.
 * 7) Repeat for many rounds.
 *
 * Every wait in this test is bounded, in the waiters and in the main thread
 * alike, so a regression is reported as a failing test rather than as a job
 * that never finishes, and a waiter thread that fails to create is an orderly
 * test failure rather than a crash.
 *
 * Whether a waiter reaches the kernel wait, rather than the hardware
 * memory-monitor spin path, depends both on the swept delay landing past the
 * 200 us spin window and, for any waiter past the first, on KFD event-age
 * support that is not visible through the public HSA API.
 *
 * Expected Results: Every waiter in every round observes the release value
 * promptly, and the recovery phase is never entered.
 */
void SignalWaitRaceTest::TestConcurrentWaitRace(void) {
  hsa_status_t status;

  if (verbosity() > 0) {
    std::cout << "Waiter threads per round: " << waiter_count_ << std::endl;
    std::cout << "Rounds: " << round_count_ << std::endl;
  }

  std::vector<std::thread> waiters;
  waiters.reserve(waiter_count_);

  for (uint32_t round = 0; round < round_count_; ++round) {
    RaceContext ctx;

    status = hsa_signal_create(kInitialValue, 0, NULL, &ctx.signal);
    ASSERT_EQ(HSA_STATUS_SUCCESS, status);

    ctx.wait_slice_ticks = wait_slice_ticks_;
    ctx.ready.store(0, std::memory_order_relaxed);
    ctx.woken.store(0, std::memory_order_relaxed);
    ctx.missed.store(0, std::memory_order_relaxed);
    ctx.go.store(false, std::memory_order_relaxed);
    ctx.release_time_ns.store(0, std::memory_order_relaxed);

    waiters.clear();
    bool creation_failed = false;
    try {
      for (uint32_t i = 0; i < waiter_count_; ++i) {
        waiters.push_back(std::thread(WaiterThread, &ctx));
      }
    } catch (const std::exception& e) {
      std::cout << "Round " << round << ": failed to create waiter thread "
                << waiters.size() << " of " << waiter_count_ << ": " << e.what() << std::endl;
      creation_failed = true;
    }

    if (creation_failed) {
      // Threads already created are parked at the start gate. Release them so
      // they exit instead of leaking, then join only the threads that were
      // actually created -- letting a vector of joinable std::thread objects
      // go out of scope calls std::terminate and takes down the whole binary.
      ctx.go.store(true, std::memory_order_release);
      ctx.release_time_ns.store(
          std::chrono::duration_cast<std::chrono::nanoseconds>(
              std::chrono::steady_clock::now().time_since_epoch()).count(),
          std::memory_order_relaxed);
      hsa_signal_store_screlease(ctx.signal, kReleaseValue);

      for (uint32_t i = 0; i < waiters.size(); ++i) {
        waiters[i].join();
      }

      status = hsa_signal_destroy(ctx.signal);
      ASSERT_EQ(HSA_STATUS_SUCCESS, status);

      ADD_FAILURE() << "Round " << round << ": could not create all " << waiter_count_
                    << " waiter threads, stopping the test";
      break;
    }

    // All waiter threads exist before any of them is allowed to wait, so that
    // thread creation cost does not spread them out.
    const bool all_ready = AwaitCount(ctx.ready, waiter_count_, kRoundBudget);
    EXPECT_TRUE(all_ready) << "Round " << round << ": only "
                           << ctx.ready.load(std::memory_order_acquire) << " of "
                           << waiter_count_ << " waiter threads reached the start gate";

    ctx.go.store(true, std::memory_order_release);

    SpinMicroseconds((round * kReleaseDelayStrideUsec) % kReleaseDelaySpreadUsec);

    // Recorded strictly before the store it times: the two are sequenced in
    // program order here, and the store's own scacquire/screlease pairing
    // carries that ordering to any waiter that later observes the release.
    ctx.release_time_ns.store(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count(),
        std::memory_order_relaxed);

    hsa_signal_store_screlease(ctx.signal, kReleaseValue);

    const uint32_t expected = waiter_count_;
    bool released_in_budget = AwaitCount(ctx.woken, expected, kRoundBudget);

    if (!released_in_budget) {
      // The round has already failed. Repeat the store so that any waiter that
      // missed the first one can still exit, which keeps the failure reportable
      // instead of turning it into a hang.
      const std::chrono::steady_clock::time_point recovery_deadline =
          std::chrono::steady_clock::now() + kRecoveryBudget;

      // release_time_ns keeps the original timestamp here, on purpose: a
      // waiter only freed during recovery is already well past kMaxWakeLatency
      // and belongs in missed, not woken.
      while (ctx.woken.load(std::memory_order_acquire) +
                 ctx.missed.load(std::memory_order_acquire) < expected &&
             std::chrono::steady_clock::now() < recovery_deadline) {
        hsa_signal_store_screlease(ctx.signal, kReleaseValue);
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
      }
    }

    for (uint32_t i = 0; i < waiters.size(); ++i) {
      waiters[i].join();
    }

    const uint32_t woken = ctx.woken.load(std::memory_order_acquire);
    const uint32_t missed = ctx.missed.load(std::memory_order_acquire);
    missed_wakeups_ += missed;

    EXPECT_TRUE(released_in_budget) << "Round " << round << ": only " << woken << " of "
                                    << expected << " waiters observed the release within the "
                                    << "round budget";
    EXPECT_EQ(0u, missed) << "Round " << round << ": " << missed << " of " << expected
                          << " waiters never observed the release, or only observed it "
                          << "after their wait slice timed out rather than being woken";
    EXPECT_EQ(expected, woken) << "Round " << round << ": " << woken << " of " << expected
                               << " waiters observed the release";

    status = hsa_signal_destroy(ctx.signal);
    ASSERT_EQ(HSA_STATUS_SUCCESS, status);

    if (released_in_budget && missed == 0 && woken == expected) {
      ++rounds_passed_;
    } else {
      // Keep the log readable and the job short: one reported round is enough
      // to characterise the regression.
      std::cout << "Stopping after the first failing round" << std::endl;
      break;
    }
  }

  EXPECT_EQ(round_count_, rounds_passed_);
}
