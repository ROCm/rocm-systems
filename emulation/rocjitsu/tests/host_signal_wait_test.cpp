// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/kmd/linux/host_signal_wait.h"

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <dlfcn.h>
#include <limits>
#include <optional>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace std::chrono_literals;
using rocjitsu::HostSignalCondition;
using rocjitsu::HostSignalWaitMode;
using rocjitsu::HostSignalWaitNotifier;

/// A signal stand-in that counts how often the waiter sampled it.
struct FakeSignal {
  std::atomic<int64_t> value{1};
  std::atomic<uint64_t> loads{0};

  static int64_t load(void *context) {
    FakeSignal *signal = static_cast<FakeSignal *>(context);
    signal->loads.fetch_add(1, std::memory_order_relaxed);
    return signal->value.load(std::memory_order_acquire);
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

// Notifications for unrelated completions wake the waiter, which re-checks
// and goes back to sleep until its own signal changes.
TEST(HostSignalWaitTest, UnrelatedNotificationsDoNotEndWait) {
  HostSignalWaitNotifier notifier;
  FakeSignal signal;
  std::thread completer([&] {
    for (int notification = 0; notification < 5; ++notification) {
      std::this_thread::sleep_for(5ms);
      notifier.notify();
    }
    signal.value.store(7, std::memory_order_release);
    notifier.notify();
  });
  const rocjitsu::HostSignalWaitResult result = rocjitsu::sleep_until_signal(
      notifier, FakeSignal::load, &signal, HostSignalCondition::Eq, 7, std::nullopt, 1h);
  completer.join();
  EXPECT_TRUE(result.satisfied);
  EXPECT_EQ(result.value, 7);
  EXPECT_GE(signal.loads.load(), 2u);
}

// A host thread that stores the signal never notifies; the poll interval
// bounds how long the waiter can miss it.
TEST(HostSignalWaitTest, PollIntervalObservesHostStoreWithoutNotify) {
  HostSignalWaitNotifier notifier;
  FakeSignal signal;
  std::thread storer([&] {
    std::this_thread::sleep_for(20ms);
    signal.value.store(0, std::memory_order_release);
  });
  const rocjitsu::HostSignalWaitResult result =
      rocjitsu::sleep_until_signal(notifier, FakeSignal::load, &signal, HostSignalCondition::Lt, 1,
                                   std::chrono::steady_clock::now() + 60s, 2ms);
  storer.join();
  EXPECT_TRUE(result.satisfied);
  EXPECT_EQ(result.value, 0);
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

TEST(HostSignalWaitTest, ManyWaitersAllWake) {
  HostSignalWaitNotifier notifier;
  FakeSignal signal;
  std::atomic<int> satisfied{0};
  std::vector<std::thread> waiters;
  for (int waiter_index = 0; waiter_index < 4; ++waiter_index) {
    waiters.emplace_back([&] {
      if (rocjitsu::sleep_until_signal(notifier, FakeSignal::load, &signal, HostSignalCondition::Lt,
                                       1, std::nullopt, 1h)
              .satisfied) {
        ++satisfied;
      }
    });
  }
  std::this_thread::sleep_for(20ms);
  signal.value.store(0, std::memory_order_release);
  notifier.notify();
  for (std::thread &waiter : waiters) {
    waiter.join();
  }
  EXPECT_EQ(satisfied.load(), 4);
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

// A client that opens the runtime with RTLD_LOCAL keeps it out of the
// RTLD_NEXT search; the lookup must still find the already-loaded library,
// and must never load it itself.
TEST(FindHiddenSymbolTest, FallsBackToAlreadyLoadedLocalLibrary) {
  const std::string path = RJ_FORCE_SCALAR_PROBE_MODULE;
  constexpr const char *kSymbol = "rj_probe_force_scalar";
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
