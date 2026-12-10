// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/kmd/linux/host_signal_wait.h"

#include <gtest/gtest.h>

#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <dlfcn.h>
#include <filesystem>
#include <functional>
#include <future>
#include <limits>
#include <optional>
#include <pthread.h>
#include <string>
#include <sys/wait.h>
#include <system_error>
#include <thread>
#include <unistd.h>
#include <utility>
#include <vector>

namespace {

using namespace std::chrono_literals;
using rocjitsu::HostSignalCondition;
using rocjitsu::HostSignalWaitMode;
using rocjitsu::HostSignalWaitNotifier;

/// A signal stand-in that counts how often the waiter sampled it.
struct FakeSignal {
  std::atomic<int64_t> value{1};
  /// Samples taken, each counted after its value was read.
  std::atomic<uint64_t> loads{0};

  static int64_t load(void *context) {
    FakeSignal *signal = static_cast<FakeSignal *>(context);
    const int64_t value = signal->value.load(std::memory_order_acquire);
    signal->loads.fetch_add(1, std::memory_order_release);
    return value;
  }

  /// Wait until @p count samples have read the value, for at most @p limit.
  /// @returns False if the waiter took fewer samples within the limit.
  bool wait_for_loads(uint64_t count, std::chrono::steady_clock::duration limit = 10s) const {
    const std::chrono::steady_clock::time_point deadline = std::chrono::steady_clock::now() + limit;
    while (loads.load(std::memory_order_acquire) < count) {
      if (std::chrono::steady_clock::now() >= deadline) {
        return false;
      }
      std::this_thread::sleep_for(100us);
    }
    return true;
  }
};

TEST(HostSignalWaitModeTest, UnsetDefaultsToSleep) {
  util::StringDiagnostic diagnostic;
  util::FailureOr<HostSignalWaitMode> mode =
      rocjitsu::host_signal_wait_mode_from_value(nullptr, diagnostic.emitter());
  ASSERT_TRUE(mode.succeeded());
  EXPECT_EQ(mode.value(), HostSignalWaitMode::Sleep);
}

TEST(HostSignalWaitModeTest, ParsesSleepAndSpin) {
  util::StringDiagnostic diagnostic;
  util::FailureOr<HostSignalWaitMode> sleep =
      rocjitsu::host_signal_wait_mode_from_value("sleep", diagnostic.emitter());
  ASSERT_TRUE(sleep.succeeded());
  EXPECT_EQ(sleep.value(), HostSignalWaitMode::Sleep);
  util::FailureOr<HostSignalWaitMode> spin =
      rocjitsu::parse_host_signal_wait_mode("spin", diagnostic.emitter());
  ASSERT_TRUE(spin.succeeded());
  EXPECT_EQ(spin.value(), HostSignalWaitMode::Spin);
}

TEST(HostSignalWaitModeTest, RejectsUnknownValueWithReason) {
  for (const char *text : {"", "Sleep", "busy", "1"}) {
    util::StringDiagnostic diagnostic;
    EXPECT_TRUE(rocjitsu::host_signal_wait_mode_from_value(text, diagnostic.emitter()).failed())
        << text;
    EXPECT_NE(diagnostic.message().find(rocjitsu::kHostSignalWaitEnv), std::string::npos);
    EXPECT_NE(diagnostic.message().find("'sleep' or 'spin'"), std::string::npos);
  }
}

// ROCr enables its watchdog for any value that atoi() reads as nonzero.
TEST(HostSignalWaitModeTest, DetectsRocrAbortTimeout) {
  for (const char *disabled : {static_cast<const char *>(nullptr), "", "0", "off"}) {
    EXPECT_FALSE(rocjitsu::hsa_signal_wait_abort_timeout_enabled(disabled))
        << (disabled ? disabled : "unset");
  }
  for (const char *enabled : {"1", "30", "-1", "5s"}) {
    EXPECT_TRUE(rocjitsu::hsa_signal_wait_abort_timeout_enabled(enabled)) << enabled;
  }
}

TEST(HostSignalWaitConditionTest, MatchesHsaConditions) {
  EXPECT_EQ(rocjitsu::host_signal_condition_met(HostSignalCondition::Eq, 3, 3), true);
  EXPECT_EQ(rocjitsu::host_signal_condition_met(HostSignalCondition::Eq, 2, 3), false);
  EXPECT_EQ(rocjitsu::host_signal_condition_met(HostSignalCondition::Ne, 2, 3), true);
  EXPECT_EQ(rocjitsu::host_signal_condition_met(HostSignalCondition::Ne, 3, 3), false);
  EXPECT_EQ(rocjitsu::host_signal_condition_met(HostSignalCondition::Lt, 0, 1), true);
  EXPECT_EQ(rocjitsu::host_signal_condition_met(HostSignalCondition::Lt, 1, 1), false);
  EXPECT_EQ(rocjitsu::host_signal_condition_met(HostSignalCondition::Gte, 1, 1), true);
  EXPECT_EQ(rocjitsu::host_signal_condition_met(HostSignalCondition::Gte, -1, 0), false);
  EXPECT_FALSE(
      rocjitsu::host_signal_condition_met(static_cast<HostSignalCondition>(4), 0, 0).has_value());
}

// wait_hsa_signal() forwards any condition this check rejects to ROCr, which
// reports it, instead of sleeping on a condition the override cannot evaluate.
TEST(HostSignalWaitConditionTest, ValidatesNumericConditions) {
  for (uint32_t condition = 0; condition <= 3; ++condition) {
    EXPECT_TRUE(rocjitsu::is_valid_host_signal_condition(condition)) << condition;
  }
  EXPECT_FALSE(rocjitsu::is_valid_host_signal_condition(4));
  EXPECT_FALSE(rocjitsu::is_valid_host_signal_condition(std::numeric_limits<uint32_t>::max()));
}

TEST(HostSignalWaitDeadlineTest, ConvertsTimestampTicks) {
  const std::chrono::steady_clock::time_point now = std::chrono::steady_clock::now();
  EXPECT_FALSE(
      rocjitsu::host_signal_deadline(now, std::numeric_limits<uint64_t>::max(), 100).has_value());
  EXPECT_FALSE(rocjitsu::host_signal_deadline(now, 5, 0).has_value());
  const std::optional<std::chrono::steady_clock::time_point> deadline =
      rocjitsu::host_signal_deadline(now, 250'000, 100'000'000);
  ASSERT_TRUE(deadline.has_value());
  EXPECT_EQ(*deadline - now, 2500us);
  EXPECT_EQ(rocjitsu::host_signal_deadline(now, 0, 100'000'000), now);
  // Far beyond any real timeout: treated as unbounded instead of overflowing.
  EXPECT_FALSE(
      rocjitsu::host_signal_deadline(now, std::numeric_limits<uint64_t>::max() - 1, 1).has_value());
}

TEST(HostSignalWaitNotifierTest, NotifyWithoutWaitersAdvances) {
  HostSignalWaitNotifier notifier;
  const uint32_t before = notifier.generation();
  notifier.notify();
  notifier.notify();
  EXPECT_EQ(notifier.generation(), before + 2);
}

TEST(HostSignalWaitNotifierTest, SleepReturnsAtOnceForStaleGeneration) {
  HostSignalWaitNotifier notifier;
  const uint32_t stale = notifier.generation();
  notifier.notify();
  const std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
  notifier.sleep_until(stale, start + 10s);
  EXPECT_LT(std::chrono::steady_clock::now() - start, 5s);
}

TEST(HostSignalWaitTest, SatisfiedConditionReturnsWithoutSleeping) {
  HostSignalWaitNotifier notifier;
  FakeSignal signal;
  signal.value = 0;
  const rocjitsu::HostSignalWaitResult result = rocjitsu::sleep_until_signal(
      notifier, FakeSignal::load, &signal, HostSignalCondition::Lt, 1, std::nullopt, 10s);
  EXPECT_TRUE(result.satisfied);
  EXPECT_EQ(result.value, 0);
  EXPECT_EQ(signal.loads.load(), 1u);
}

// The production case: a simulator thread stores the signal, then notifies.
// The poll interval is far longer than the test, so only notify() can end it.
TEST(HostSignalWaitTest, NotifyWakesSleepingWaiter) {
  HostSignalWaitNotifier notifier;
  FakeSignal signal;
  std::thread completer([&] {
    std::this_thread::sleep_for(50ms);
    signal.value.store(0, std::memory_order_release);
    notifier.notify();
  });
  const std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
  const rocjitsu::HostSignalWaitResult result = rocjitsu::sleep_until_signal(
      notifier, FakeSignal::load, &signal, HostSignalCondition::Lt, 1, std::nullopt, 1h);
  const std::chrono::steady_clock::duration elapsed = std::chrono::steady_clock::now() - start;
  completer.join();
  EXPECT_TRUE(result.satisfied);
  EXPECT_EQ(result.value, 0);
  EXPECT_LT(elapsed, 30s);
  // Slept rather than spun: one sample before the sleep, one after the wake,
  // plus slack for spurious wake-ups.
  EXPECT_LE(signal.loads.load(), 8u);
}

// A notification for an unrelated completion wakes the waiter, which
// re-checks and goes back to sleep until its own signal changes. The
// completer follows the waiter's samples, so the notification arrives after
// an unsatisfied sample and the store after a second one. The poll interval
// is far longer than the bound on the wake, so a waiter that slept through
// the final notification fails the bound.
TEST(HostSignalWaitTest, UnrelatedNotificationsDoNotEndWait) {
  HostSignalWaitNotifier notifier;
  FakeSignal signal;
  bool sampled = false;
  bool woken = false;
  std::chrono::steady_clock::time_point stored;
  std::thread completer([&] {
    sampled = signal.wait_for_loads(1);
    notifier.notify();
    woken = signal.wait_for_loads(2);
    stored = std::chrono::steady_clock::now();
    signal.value.store(7, std::memory_order_release);
    notifier.notify();
  });
  const rocjitsu::HostSignalWaitResult result = rocjitsu::sleep_until_signal(
      notifier, FakeSignal::load, &signal, HostSignalCondition::Eq, 7, std::nullopt, 20s);
  const std::chrono::steady_clock::time_point returned = std::chrono::steady_clock::now();
  completer.join();
  EXPECT_TRUE(sampled) << "the waiter never sampled the signal";
  EXPECT_TRUE(woken) << "the unrelated notification did not wake the waiter";
  EXPECT_TRUE(result.satisfied);
  EXPECT_EQ(result.value, 7);
  EXPECT_EQ(signal.loads.load(), 3u);
  EXPECT_LT(returned - stored, 5s)
      << "the waiter slept until its poll instead of waking on the notification";
}

// A host thread that stores the signal never notifies; the poll interval
// bounds how long the waiter can miss it. The store follows the waiter's
// first unsatisfied sample, so only a later poll can observe it, well before
// the deadline.
TEST(HostSignalWaitTest, PollIntervalObservesHostStoreWithoutNotify) {
  HostSignalWaitNotifier notifier;
  FakeSignal signal;
  bool sampled = false;
  std::chrono::steady_clock::time_point stored;
  std::thread storer([&] {
    sampled = signal.wait_for_loads(1);
    stored = std::chrono::steady_clock::now();
    signal.value.store(0, std::memory_order_release);
  });
  const rocjitsu::HostSignalWaitResult result =
      rocjitsu::sleep_until_signal(notifier, FakeSignal::load, &signal, HostSignalCondition::Lt, 1,
                                   std::chrono::steady_clock::now() + 20s, 2ms);
  const std::chrono::steady_clock::time_point returned = std::chrono::steady_clock::now();
  storer.join();
  EXPECT_TRUE(sampled) << "the waiter never sampled the signal";
  EXPECT_TRUE(result.satisfied);
  EXPECT_EQ(result.value, 0);
  EXPECT_LT(returned - stored, 5s) << "the waiter did not poll before the deadline";
}

TEST(HostSignalWaitTest, DeadlineReturnsLastValueUnsatisfied) {
  HostSignalWaitNotifier notifier;
  FakeSignal signal;
  signal.value = 5;
  const std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
  const rocjitsu::HostSignalWaitResult result = rocjitsu::sleep_until_signal(
      notifier, FakeSignal::load, &signal, HostSignalCondition::Lt, 1, start + 40ms, 1ms);
  const std::chrono::steady_clock::duration elapsed = std::chrono::steady_clock::now() - start;
  EXPECT_FALSE(result.satisfied);
  EXPECT_EQ(result.value, 5);
  EXPECT_GE(elapsed, 40ms);
  // Roughly one sample per poll interval; a spinning wait would take
  // millions in 40 ms.
  EXPECT_LT(signal.loads.load(), 1000u);
}

TEST(HostSignalWaitTest, ZeroTimeoutSamplesOnce) {
  HostSignalWaitNotifier notifier;
  FakeSignal signal;
  const std::chrono::steady_clock::time_point now = std::chrono::steady_clock::now();
  const rocjitsu::HostSignalWaitResult result = rocjitsu::sleep_until_signal(
      notifier, FakeSignal::load, &signal, HostSignalCondition::Lt, 1, now, 1ms);
  EXPECT_FALSE(result.satisfied);
  EXPECT_EQ(result.value, 1);
  EXPECT_EQ(signal.loads.load(), 1u);
}

// One notification wakes every sleeper. Each waiter has its own signal and
// takes an unsatisfied sample before the completer stores them all and
// notifies once. The poll interval is far longer than the bound on the wake,
// so a waiter the notification misses fails the bound.
TEST(HostSignalWaitTest, ManyWaitersAllWake) {
  HostSignalWaitNotifier notifier;
  std::array<FakeSignal, 4> signals;
  std::atomic<size_t> satisfied{0};
  std::vector<std::thread> waiters;
  for (FakeSignal &signal : signals) {
    waiters.emplace_back([&notifier, &signal, &satisfied] {
      if (rocjitsu::sleep_until_signal(notifier, FakeSignal::load, &signal, HostSignalCondition::Lt,
                                       1, std::nullopt, 20s)
              .satisfied) {
        ++satisfied;
      }
    });
  }
  bool sampled = true;
  for (const FakeSignal &signal : signals) {
    sampled = signal.wait_for_loads(1) && sampled;
  }
  for (FakeSignal &signal : signals) {
    signal.value.store(0, std::memory_order_release);
  }
  const std::chrono::steady_clock::time_point notified = std::chrono::steady_clock::now();
  notifier.notify();
  for (std::thread &waiter : waiters) {
    waiter.join();
  }
  const std::chrono::steady_clock::duration elapsed = std::chrono::steady_clock::now() - notified;
  EXPECT_TRUE(sampled) << "a waiter never sampled its signal";
  EXPECT_EQ(satisfied.load(), signals.size());
  EXPECT_LT(elapsed, 5s) << "a waiter slept until its poll instead of waking on the notification";
}

/// The child process of CancelledSleeperReleasesTheNotifier.
/// @returns 0 when a wait after the cancellation completes, the failed step otherwise.
int cancel_sleeper_then_wait_again() {
  HostSignalWaitNotifier notifier;
  FakeSignal cancelled;
  struct Sleeper {
    HostSignalWaitNotifier *notifier;
    FakeSignal *signal;
  } sleeper{&notifier, &cancelled};
  const auto sleep = +[](void *argument) -> void * {
    const Sleeper &sleeper = *static_cast<const Sleeper *>(argument);
    static_cast<void>(rocjitsu::sleep_until_signal(*sleeper.notifier, FakeSignal::load,
                                                   sleeper.signal, HostSignalCondition::Lt, 1,
                                                   std::nullopt, 1h));
    return nullptr;
  };
  pthread_t thread;
  if (pthread_create(&thread, nullptr, sleep, &sleeper) != 0) {
    return 1;
  }
  // Cancellation is deferred, and the condition wait is the wait's only
  // cancellation point, so the sleeper is cancelled there.
  const bool sampled = cancelled.wait_for_loads(1);
  void *exit_value = nullptr;
  if (pthread_cancel(thread) != 0 || pthread_join(thread, &exit_value) != 0) {
    return 2;
  }
  if (!sampled || exit_value != PTHREAD_CANCELED) {
    return 3;
  }
  if (notifier.waiters() != 0) {
    return 4;
  }

  FakeSignal next;
  std::thread completer([&] {
    static_cast<void>(next.wait_for_loads(1));
    next.value.store(0, std::memory_order_release);
    notifier.notify();
  });
  const rocjitsu::HostSignalWaitResult result = rocjitsu::sleep_until_signal(
      notifier, FakeSignal::load, &next, HostSignalCondition::Lt, 1, std::nullopt, 1h);
  completer.join();
  return result.satisfied && notifier.waiters() == 0 ? 0 : 5;
}

// A thread cancelled while asleep in a wait exits without C++ destructors, but
// must still release the notifier's lock and its registration, or the next
// wait or notify() blocks for the rest of the process. The child process
// bounds that hang with an alarm.
TEST(HostSignalWaitTest, CancelledSleeperReleasesTheNotifier) {
  const pid_t child = ::fork();
  ASSERT_GE(child, 0);
  if (child == 0) {
    ::alarm(30);
    ::_exit(cancel_sleeper_then_wait_again());
  }
  int status = 0;
  pid_t waited = -1;
  do {
    waited = ::waitpid(child, &status, 0);
  } while (waited < 0 && errno == EINTR);
  ASSERT_EQ(waited, child);
  ASSERT_TRUE(WIFEXITED(status)) << "the child hung or crashed: signal "
                                 << (WIFSIGNALED(status) ? WTERMSIG(status) : 0);
  EXPECT_EQ(WEXITSTATUS(status), 0) << "failed at step " << WEXITSTATUS(status);
}

TEST(HostSignalWaitNotifierTest, ProcessInstanceIsStable) {
  EXPECT_EQ(&HostSignalWaitNotifier::instance(), &HostSignalWaitNotifier::instance());
}

/// Fake ROCr signal entry points. A handle is the address of a FakeSignal;
/// every call is recorded by entry point name.
struct FakeRocr {
  static constexpr hsa_signal_value_t kForwardedResult = 42;

  struct ForwardedWait {
    std::string entry_point;
    uint64_t handle = 0;
    hsa_signal_condition_t condition = HSA_SIGNAL_CONDITION_EQ;
    hsa_signal_value_t compare_value = 0;
    uint64_t timeout_hint = 0;
    hsa_wait_state_t wait_state_hint = HSA_WAIT_STATE_BLOCKED;
  };

  static inline std::vector<ForwardedWait> waits;
  static inline std::vector<std::string> loads;

  FakeRocr() {
    waits.clear();
    loads.clear();
  }

  static hsa_signal_value_t wait(const char *entry_point, hsa_signal_t signal,
                                 hsa_signal_condition_t condition, hsa_signal_value_t compare_value,
                                 uint64_t timeout_hint, hsa_wait_state_t wait_state_hint) {
    waits.push_back(
        {entry_point, signal.handle, condition, compare_value, timeout_hint, wait_state_hint});
    return kForwardedResult;
  }
  static hsa_signal_value_t wait_scacquire(hsa_signal_t signal, hsa_signal_condition_t condition,
                                           hsa_signal_value_t compare_value, uint64_t timeout_hint,
                                           hsa_wait_state_t wait_state_hint) {
    return wait("wait_scacquire", signal, condition, compare_value, timeout_hint, wait_state_hint);
  }
  static hsa_signal_value_t wait_relaxed(hsa_signal_t signal, hsa_signal_condition_t condition,
                                         hsa_signal_value_t compare_value, uint64_t timeout_hint,
                                         hsa_wait_state_t wait_state_hint) {
    return wait("wait_relaxed", signal, condition, compare_value, timeout_hint, wait_state_hint);
  }
  static hsa_signal_value_t load(const char *entry_point, hsa_signal_t signal) {
    loads.emplace_back(entry_point);
    return reinterpret_cast<FakeSignal *>(signal.handle)->value.load(std::memory_order_acquire);
  }
  static hsa_signal_value_t load_scacquire(hsa_signal_t signal) {
    return load("load_scacquire", signal);
  }
  static hsa_signal_value_t load_relaxed(hsa_signal_t signal) {
    return load("load_relaxed", signal);
  }

  static rocjitsu::HsaSignalEntryPoints entry_points() {
    rocjitsu::HsaSignalEntryPoints points;
    points.wait_scacquire = wait_scacquire;
    points.wait_relaxed = wait_relaxed;
    points.load_scacquire = load_scacquire;
    points.load_relaxed = load_relaxed;
    return points;
  }
};

hsa_signal_t fake_hsa_signal(FakeSignal &signal) {
  return hsa_signal_t{reinterpret_cast<uint64_t>(&signal)};
}

/// Settings that sleep on @p notifier with a 1 kHz timestamp clock.
rocjitsu::HsaSignalWaitSettings sleeping_settings(HostSignalWaitNotifier &notifier) {
  rocjitsu::HsaSignalWaitSettings settings;
  settings.sleep = true;
  settings.notifier = &notifier;
  settings.timestamp_frequency = 1000;
  settings.poll_interval = 1ms;
  return settings;
}

struct WaitOrderCase {
  rocjitsu::HsaSignalWaitOrder order;
  const char *wait;
  const char *load;
};

constexpr WaitOrderCase kWaitOrders[] = {
    {rocjitsu::HsaSignalWaitOrder::Acquire, "wait_scacquire", "load_scacquire"},
    {rocjitsu::HsaSignalWaitOrder::Relaxed, "wait_relaxed", "load_relaxed"},
};

TEST(HsaSignalWaitTest, ForwardsUnchangedWhenNotSleeping) {
  for (const WaitOrderCase &order : kWaitOrders) {
    SCOPED_TRACE(order.wait);
    FakeRocr rocr;
    FakeSignal signal;
    const hsa_signal_value_t result = rocjitsu::wait_hsa_signal(
        FakeRocr::entry_points(), rocjitsu::HsaSignalWaitSettings{}, order.order,
        fake_hsa_signal(signal), HSA_SIGNAL_CONDITION_LT, 1, 77, HSA_WAIT_STATE_ACTIVE);
    EXPECT_EQ(result, FakeRocr::kForwardedResult);
    ASSERT_EQ(FakeRocr::waits.size(), 1u);
    const FakeRocr::ForwardedWait &forwarded = FakeRocr::waits.front();
    EXPECT_EQ(forwarded.entry_point, order.wait);
    EXPECT_EQ(forwarded.handle, fake_hsa_signal(signal).handle);
    EXPECT_EQ(forwarded.condition, HSA_SIGNAL_CONDITION_LT);
    EXPECT_EQ(forwarded.compare_value, 1);
    EXPECT_EQ(forwarded.timeout_hint, 77u);
    EXPECT_EQ(forwarded.wait_state_hint, HSA_WAIT_STATE_ACTIVE);
    EXPECT_TRUE(FakeRocr::loads.empty());
  }
}

// ROCr reports an invalid handle itself; the override must not sample
// through a null handle.
TEST(HsaSignalWaitTest, ForwardsZeroHandle) {
  HostSignalWaitNotifier notifier;
  FakeRocr rocr;
  EXPECT_EQ(rocjitsu::wait_hsa_signal(FakeRocr::entry_points(), sleeping_settings(notifier),
                                      rocjitsu::HsaSignalWaitOrder::Acquire, hsa_signal_t{0},
                                      HSA_SIGNAL_CONDITION_LT, 1, UINT64_MAX,
                                      HSA_WAIT_STATE_BLOCKED),
            FakeRocr::kForwardedResult);
  ASSERT_EQ(FakeRocr::waits.size(), 1u);
  EXPECT_EQ(FakeRocr::waits.front().handle, 0u);
  EXPECT_EQ(FakeRocr::waits.front().condition, HSA_SIGNAL_CONDITION_LT);
  EXPECT_TRUE(FakeRocr::loads.empty());
}

// Without the timestamp frequency a finite timeout cannot be converted, so
// ROCr keeps it; an unbounded wait needs no conversion and still sleeps.
TEST(HsaSignalWaitTest, UnknownTimestampFrequencyForwardsOnlyFiniteTimeouts) {
  HostSignalWaitNotifier notifier;
  FakeSignal signal;
  signal.value = 0;
  rocjitsu::HsaSignalWaitSettings settings = sleeping_settings(notifier);
  settings.timestamp_frequency = 0;

  FakeRocr finite;
  EXPECT_EQ(rocjitsu::wait_hsa_signal(
                FakeRocr::entry_points(), settings, rocjitsu::HsaSignalWaitOrder::Relaxed,
                fake_hsa_signal(signal), HSA_SIGNAL_CONDITION_LT, 1, 20, HSA_WAIT_STATE_BLOCKED),
            FakeRocr::kForwardedResult);
  ASSERT_EQ(FakeRocr::waits.size(), 1u);
  EXPECT_EQ(FakeRocr::waits.front().timeout_hint, 20u);

  FakeRocr unbounded;
  EXPECT_EQ(rocjitsu::wait_hsa_signal(FakeRocr::entry_points(), settings,
                                      rocjitsu::HsaSignalWaitOrder::Relaxed,
                                      fake_hsa_signal(signal), HSA_SIGNAL_CONDITION_LT, 1,
                                      UINT64_MAX, HSA_WAIT_STATE_BLOCKED),
            0);
  EXPECT_TRUE(FakeRocr::waits.empty());
  EXPECT_EQ(FakeRocr::loads, std::vector<std::string>{"load_relaxed"});
}

// Each override samples through ROCr's load of its own memory order, so the
// acquire waits (scacquire and its deprecated alias) keep acquire semantics.
TEST(HsaSignalWaitTest, SleepingWaitSamplesThroughLoadOfItsOrder) {
  HostSignalWaitNotifier notifier;
  for (const WaitOrderCase &order : kWaitOrders) {
    SCOPED_TRACE(order.wait);
    FakeRocr rocr;
    FakeSignal signal;
    std::thread completer([&] {
      std::this_thread::sleep_for(20ms);
      signal.value.store(0, std::memory_order_release);
      notifier.notify();
    });
    const hsa_signal_value_t result = rocjitsu::wait_hsa_signal(
        FakeRocr::entry_points(), sleeping_settings(notifier), order.order, fake_hsa_signal(signal),
        HSA_SIGNAL_CONDITION_LT, 1, UINT64_MAX, HSA_WAIT_STATE_BLOCKED);
    completer.join();
    EXPECT_EQ(result, 0);
    EXPECT_TRUE(FakeRocr::waits.empty());
    ASSERT_FALSE(FakeRocr::loads.empty());
    EXPECT_EQ(FakeRocr::loads, std::vector<std::string>(FakeRocr::loads.size(), order.load));
  }
}

// The timeout hint is in system timestamp ticks: 20 ticks at 1 kHz is 20 ms.
TEST(HsaSignalWaitTest, TimeoutHintBoundsSleepingWait) {
  HostSignalWaitNotifier notifier;
  FakeRocr rocr;
  FakeSignal signal;
  signal.value = 5;
  const std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
  const hsa_signal_value_t result = rocjitsu::wait_hsa_signal(
      FakeRocr::entry_points(), sleeping_settings(notifier), rocjitsu::HsaSignalWaitOrder::Acquire,
      fake_hsa_signal(signal), HSA_SIGNAL_CONDITION_LT, 1, 20, HSA_WAIT_STATE_BLOCKED);
  const std::chrono::steady_clock::duration elapsed = std::chrono::steady_clock::now() - start;
  EXPECT_EQ(result, 5);
  EXPECT_GE(elapsed, 20ms);
  EXPECT_LT(elapsed, 10s);
  EXPECT_TRUE(FakeRocr::waits.empty());
}

/// Sets or unsets one environment variable and restores it on destruction.
class ScopedEnv {
public:
  ScopedEnv(const char *name, const char *value) : name_(name) {
    if (const char *old = std::getenv(name)) {
      old_ = old;
    }
    set(value);
  }
  ~ScopedEnv() { set(old_ ? old_->c_str() : nullptr); }
  ScopedEnv(const ScopedEnv &) = delete;
  ScopedEnv &operator=(const ScopedEnv &) = delete;

  void set(const char *value) {
    if (value != nullptr) {
      ::setenv(name_, value, 1);
    } else {
      ::unsetenv(name_);
    }
  }

private:
  const char *name_;
  std::optional<std::string> old_;
};

/// Fake ROCr runtime lifetime. Like ROCr, the first hsa_init() and the first
/// after the last hsa_shut_down() load the runtime and read the watchdog
/// variable; hsa_system_get_info() fails with HSA_STATUS_ERROR_NOT_INITIALIZED
/// while the runtime is not loaded; and the last hsa_shut_down() calls the
/// system event handlers with HSA_AMD_SYSTEM_SHUTDOWN_EVENT, then drops them.
/// Calling init() directly stands for a client that reaches ROCr's hsa_init()
/// through a library handle, without the override.
struct FakeRuntime {
  using Handler = std::pair<hsa_amd_system_event_callback_t, void *>;

  static inline uint32_t references = 0;
  /// The watchdog setting the loaded runtime read, if loaded.
  static inline std::optional<bool> watchdog;
  static inline hsa_status_t init_status = HSA_STATUS_SUCCESS;
  /// Runs once at the start of the next init(), before it takes a reference.
  static inline std::function<void()> before_init;
  /// System event handlers registered with the loaded runtime.
  static inline std::vector<Handler> handlers;
  /// The AMD extension minor version; the shutdown event needs 15 or later.
  static inline uint16_t extension_minor = 15;

  FakeRuntime() {
    references = 0;
    watchdog.reset();
    init_status = HSA_STATUS_SUCCESS;
    before_init = nullptr;
    handlers.clear();
    extension_minor = 15;
  }

  static hsa_status_t init() {
    if (before_init) {
      const std::function<void()> hook = std::move(before_init);
      before_init = nullptr;
      hook();
    }
    if (init_status != HSA_STATUS_SUCCESS) {
      return init_status;
    }
    if (references++ == 0) {
      watchdog = rocjitsu::hsa_signal_wait_abort_timeout_enabled(
          std::getenv(rocjitsu::kHsaSignalWaitAbortTimeoutEnv));
    }
    return HSA_STATUS_SUCCESS;
  }
  static void shut_down() {
    if (references > 0 && --references == 0) {
      if (extension_minor >= 15) {
        raise(HSA_AMD_SYSTEM_SHUTDOWN_EVENT);
      }
      handlers.clear();
      watchdog.reset();
    }
  }
  static hsa_status_t system_get_info(hsa_system_info_t attribute, void *value) {
    if (references == 0) {
      return HSA_STATUS_ERROR_NOT_INITIALIZED;
    }
    switch (attribute) {
    case HSA_SYSTEM_INFO_VERSION_MAJOR:
    case HSA_AMD_SYSTEM_INFO_EXT_VERSION_MAJOR:
      *static_cast<uint16_t *>(value) = 1;
      return HSA_STATUS_SUCCESS;
    case HSA_AMD_SYSTEM_INFO_EXT_VERSION_MINOR:
      *static_cast<uint16_t *>(value) = extension_minor;
      return HSA_STATUS_SUCCESS;
    default:
      return HSA_STATUS_ERROR_INVALID_ARGUMENT;
    }
  }
  static hsa_status_t register_system_event_handler(hsa_amd_system_event_callback_t callback,
                                                    void *data) {
    if (references == 0) {
      return HSA_STATUS_ERROR_NOT_INITIALIZED;
    }
    handlers.emplace_back(callback, data);
    return HSA_STATUS_SUCCESS;
  }
  /// Call every handler with an event of @p type, as ROCr does.
  /// @returns HSA_STATUS_SUCCESS if any handler handled the event.
  static hsa_status_t raise(hsa_amd_event_type_t type) {
    hsa_amd_event_t event{};
    event.event_type = type;
    hsa_status_t status = HSA_STATUS_ERROR;
    for (const Handler &handler : handlers) {
      if (handler.first(&event, handler.second) == HSA_STATUS_SUCCESS) {
        status = HSA_STATUS_SUCCESS;
      }
    }
    return status;
  }

  static rocjitsu::HsaRuntimeEntryPoints entry_points() {
    rocjitsu::HsaRuntimeEntryPoints points;
    points.init = init;
    points.system_get_info = system_get_info;
    points.register_system_event_handler = register_system_event_handler;
    return points;
  }
};

/// Whether waits may sleep in the default mode with the current environment.
bool waits_may_sleep(const rocjitsu::RocrWatchdogSetting &watchdog) {
  return rocjitsu::host_signal_waits_may_sleep(HostSignalWaitMode::Sleep, watchdog);
}

/// Load or reference the fake runtime through the override.
hsa_status_t init_through_override(rocjitsu::RocrWatchdogSetting &watchdog) {
  return rocjitsu::init_hsa_runtime(FakeRuntime::entry_points(), watchdog);
}

// A client may enable the watchdog only around hsa_init(): the loaded runtime
// keeps it, so waits keep forwarding after the variable is unset.
TEST(RocrWatchdogTest, VariableSetOnlyAroundInitForwardsWaits) {
  FakeRuntime rocr;
  rocjitsu::RocrWatchdogSetting watchdog;
  ScopedEnv env(rocjitsu::kHsaSignalWaitAbortTimeoutEnv, "1");
  ASSERT_EQ(init_through_override(watchdog), HSA_STATUS_SUCCESS);
  env.set(nullptr);
  ASSERT_EQ(FakeRuntime::watchdog, true);
  EXPECT_FALSE(waits_may_sleep(watchdog));
  EXPECT_FALSE(rocjitsu::host_signal_waits_may_sleep(HostSignalWaitMode::Spin, watchdog));
}

// A value set or changed while the runtime is loaded takes effect only when
// the runtime loads again.
TEST(RocrWatchdogTest, ReloadAppliesNewValue) {
  FakeRuntime rocr;
  rocjitsu::RocrWatchdogSetting watchdog;
  ScopedEnv env(rocjitsu::kHsaSignalWaitAbortTimeoutEnv, nullptr);
  ASSERT_EQ(init_through_override(watchdog), HSA_STATUS_SUCCESS);
  env.set("5");
  EXPECT_TRUE(waits_may_sleep(watchdog)) << "the loaded runtime has no watchdog";

  FakeRuntime::shut_down();
  ASSERT_EQ(init_through_override(watchdog), HSA_STATUS_SUCCESS);
  env.set(nullptr);
  ASSERT_EQ(FakeRuntime::watchdog, true);
  EXPECT_FALSE(waits_may_sleep(watchdog));

  FakeRuntime::shut_down();
  env.set("0");
  ASSERT_EQ(init_through_override(watchdog), HSA_STATUS_SUCCESS);
  env.set("1");
  ASSERT_EQ(FakeRuntime::watchdog, false);
  EXPECT_TRUE(waits_may_sleep(watchdog));
}

// A nested hsa_init() only takes another reference to the loaded runtime, so
// it keeps the setting of the load, as does an hsa_shut_down() that leaves a
// reference.
TEST(RocrWatchdogTest, NestedInitKeepsLoadedSetting) {
  FakeRuntime rocr;
  rocjitsu::RocrWatchdogSetting watchdog;
  ScopedEnv env(rocjitsu::kHsaSignalWaitAbortTimeoutEnv, "1");
  ASSERT_EQ(init_through_override(watchdog), HSA_STATUS_SUCCESS);
  env.set("0");
  ASSERT_EQ(init_through_override(watchdog), HSA_STATUS_SUCCESS);
  EXPECT_FALSE(waits_may_sleep(watchdog));
  EXPECT_EQ(FakeRuntime::handlers.size(), 1u) << "one shutdown handler per load";
  FakeRuntime::shut_down();
  ASSERT_EQ(FakeRuntime::watchdog, true);
  EXPECT_FALSE(waits_may_sleep(watchdog));
}

// Without a recorded load, as after an hsa_init() that failed, waits forward
// whatever the variable's current value.
TEST(RocrWatchdogTest, FailedInitForwardsWaits) {
  FakeRuntime rocr;
  rocjitsu::RocrWatchdogSetting watchdog;
  FakeRuntime::init_status = HSA_STATUS_ERROR_OUT_OF_RESOURCES;
  ScopedEnv env(rocjitsu::kHsaSignalWaitAbortTimeoutEnv, nullptr);
  EXPECT_EQ(init_through_override(watchdog), HSA_STATUS_ERROR_OUT_OF_RESOURCES);
  EXPECT_EQ(watchdog.recorded(), std::nullopt);
  EXPECT_FALSE(waits_may_sleep(watchdog));
}

// A host loads the runtime through a library handle, then code linked to ROCr,
// such as a plugin, calls hsa_init() through the override. The nested call
// only takes a reference and cannot tell how the runtime loaded.
TEST(RocrWatchdogTest, LoadThatBypassedOverrideForwardsWaits) {
  FakeRuntime rocr;
  rocjitsu::RocrWatchdogSetting watchdog;
  ScopedEnv env(rocjitsu::kHsaSignalWaitAbortTimeoutEnv, "1");
  ASSERT_EQ(FakeRuntime::init(), HSA_STATUS_SUCCESS);
  env.set(nullptr);
  ASSERT_EQ(init_through_override(watchdog), HSA_STATUS_SUCCESS);
  ASSERT_EQ(FakeRuntime::watchdog, true);
  EXPECT_EQ(watchdog.recorded(), std::nullopt);
  EXPECT_FALSE(waits_may_sleep(watchdog));
}

// The setting of a load ends when that load unloads, however the client shuts
// it down, so a reload that bypasses the override does not inherit it.
TEST(RocrWatchdogTest, UnloadForgetsSetting) {
  FakeRuntime rocr;
  rocjitsu::RocrWatchdogSetting watchdog;
  ScopedEnv env(rocjitsu::kHsaSignalWaitAbortTimeoutEnv, nullptr);
  ASSERT_EQ(init_through_override(watchdog), HSA_STATUS_SUCCESS);
  EXPECT_TRUE(waits_may_sleep(watchdog));
  FakeRuntime::shut_down();
  EXPECT_EQ(watchdog.recorded(), std::nullopt);
  EXPECT_FALSE(waits_may_sleep(watchdog));

  env.set("1");
  ASSERT_EQ(FakeRuntime::init(), HSA_STATUS_SUCCESS);
  ASSERT_EQ(FakeRuntime::watchdog, true);
  EXPECT_FALSE(waits_may_sleep(watchdog));
}

// The shutdown handler leaves every other event, such as a GPU memory fault,
// unhandled, so ROCr's default handling still runs.
TEST(RocrWatchdogTest, ShutdownHandlerLeavesOtherEventsUnhandled) {
  FakeRuntime rocr;
  rocjitsu::RocrWatchdogSetting watchdog;
  ScopedEnv env(rocjitsu::kHsaSignalWaitAbortTimeoutEnv, nullptr);
  ASSERT_EQ(init_through_override(watchdog), HSA_STATUS_SUCCESS);
  ASSERT_EQ(FakeRuntime::handlers.size(), 1u);
  EXPECT_EQ(FakeRuntime::raise(HSA_AMD_GPU_MEMORY_FAULT_EVENT), HSA_STATUS_ERROR);
  EXPECT_EQ(FakeRuntime::raise(HSA_AMD_GPU_HW_EXCEPTION_EVENT), HSA_STATUS_ERROR);
  EXPECT_EQ(FakeRuntime::raise(HSA_AMD_GPU_MEMORY_ERROR_EVENT), HSA_STATUS_ERROR);
  EXPECT_TRUE(waits_may_sleep(watchdog));
}

// A runtime too old to report its unload would leave a stale setting behind,
// so its loads are not recorded at all.
TEST(RocrWatchdogTest, RuntimeWithoutShutdownEventForwardsWaits) {
  FakeRuntime rocr;
  rocjitsu::RocrWatchdogSetting watchdog;
  FakeRuntime::extension_minor = 14;
  ScopedEnv env(rocjitsu::kHsaSignalWaitAbortTimeoutEnv, nullptr);
  ASSERT_EQ(init_through_override(watchdog), HSA_STATUS_SUCCESS);
  EXPECT_TRUE(FakeRuntime::handlers.empty());
  EXPECT_EQ(watchdog.recorded(), std::nullopt);
  EXPECT_FALSE(waits_may_sleep(watchdog));
}

// Concurrent init and shutdown: an hsa_init() through the override finds the
// runtime loaded, then another thread releases the last reference before
// ROCr's init runs, so the call loads a new runtime, which reads the variable
// as it is now.
TEST(RocrWatchdogTest, ShutdownRacingInitRecordsTheNewLoad) {
  FakeRuntime rocr;
  rocjitsu::RocrWatchdogSetting watchdog;
  ScopedEnv env(rocjitsu::kHsaSignalWaitAbortTimeoutEnv, nullptr);
  ASSERT_EQ(init_through_override(watchdog), HSA_STATUS_SUCCESS);
  ASSERT_TRUE(waits_may_sleep(watchdog));

  env.set("1");
  FakeRuntime::before_init = [] { std::thread(FakeRuntime::shut_down).join(); };
  ASSERT_EQ(init_through_override(watchdog), HSA_STATUS_SUCCESS);
  ASSERT_EQ(FakeRuntime::references, 1u);
  ASSERT_EQ(FakeRuntime::watchdog, true);
  EXPECT_FALSE(waits_may_sleep(watchdog));
}

// The same race in the other direction: the call sees the new load begin, so
// it records that load's disabled watchdog and tracks its unload.
TEST(RocrWatchdogTest, ShutdownRacingInitTracksTheNewLoad) {
  FakeRuntime rocr;
  rocjitsu::RocrWatchdogSetting watchdog;
  ScopedEnv env(rocjitsu::kHsaSignalWaitAbortTimeoutEnv, "1");
  ASSERT_EQ(init_through_override(watchdog), HSA_STATUS_SUCCESS);
  ASSERT_FALSE(waits_may_sleep(watchdog));

  env.set(nullptr);
  FakeRuntime::before_init = [] { std::thread(FakeRuntime::shut_down).join(); };
  ASSERT_EQ(init_through_override(watchdog), HSA_STATUS_SUCCESS);
  ASSERT_EQ(FakeRuntime::references, 1u);
  ASSERT_EQ(FakeRuntime::watchdog, false);
  EXPECT_TRUE(waits_may_sleep(watchdog));
  EXPECT_EQ(FakeRuntime::handlers.size(), 1u);

  FakeRuntime::shut_down();
  EXPECT_FALSE(waits_may_sleep(watchdog));
}

// Two hsa_init() calls through the override that would both find the runtime
// unloaded: only the call that loads it registers a shutdown handler.
TEST(RocrWatchdogTest, ConcurrentInitsRegisterOneHandler) {
  FakeRuntime rocr;
  rocjitsu::RocrWatchdogSetting watchdog;
  ScopedEnv env(rocjitsu::kHsaSignalWaitAbortTimeoutEnv, nullptr);
  std::thread second;
  std::future<hsa_status_t> second_status;
  FakeRuntime::before_init = [&] {
    std::packaged_task<hsa_status_t()> task([&] { return init_through_override(watchdog); });
    second_status = task.get_future();
    second = std::thread(std::move(task));
    // The override serializes the calls, so the second one cannot finish while
    // this one loads the runtime.
    second_status.wait_for(std::chrono::milliseconds(100));
  };
  EXPECT_EQ(init_through_override(watchdog), HSA_STATUS_SUCCESS);
  second.join();
  EXPECT_EQ(second_status.get(), HSA_STATUS_SUCCESS);
  EXPECT_EQ(FakeRuntime::references, 2u);
  EXPECT_EQ(FakeRuntime::handlers.size(), 1u);
  EXPECT_TRUE(waits_may_sleep(watchdog));
}

// A client that opens the runtime with RTLD_LOCAL keeps it out of the
// RTLD_NEXT search; the lookup must still find the already-loaded library,
// and must never load it itself.
TEST(FindHiddenSymbolTest, FallsBackToAlreadyLoadedLocalLibrary) {
  std::error_code error;
  const std::filesystem::path executable = std::filesystem::read_symlink("/proc/self/exe", error);
  ASSERT_FALSE(error) << error.message();
  const std::string path = executable.parent_path() / RJ_OPERAND_DELEGATE_PROBE_MODULE;
  constexpr const char *kSymbol = "rj_probe_operand_delegate";
  void *preloaded = ::dlopen(path.c_str(), RTLD_LAZY | RTLD_NOLOAD);
  if (preloaded == nullptr) {
    EXPECT_EQ(rocjitsu::find_hidden_symbol(kSymbol, path.c_str()), nullptr);
    EXPECT_EQ(::dlopen(path.c_str(), RTLD_LAZY | RTLD_NOLOAD), nullptr)
        << "the lookup must not load the library";
  } else {
    ::dlclose(preloaded);
  }

  void *module = ::dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
  ASSERT_NE(module, nullptr) << ::dlerror();
  void *expected = ::dlsym(module, kSymbol);
  ASSERT_NE(expected, nullptr) << ::dlerror();
  EXPECT_EQ(::dlsym(RTLD_NEXT, kSymbol), nullptr) << "RTLD_LOCAL must hide the module";
  EXPECT_EQ(rocjitsu::find_hidden_symbol(kSymbol, path.c_str()), expected);
  EXPECT_EQ(rocjitsu::find_hidden_symbol("rj_no_such_symbol", path.c_str()), nullptr);
  ::dlclose(module);
}

} // namespace
