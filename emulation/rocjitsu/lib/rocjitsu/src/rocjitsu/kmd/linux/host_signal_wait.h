// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

/// @file host_signal_wait.h
/// @brief Sleeping host-side waits on HSA signals completed by the simulated GPU.
///
/// @details HIP waits for kernel completion with an active (spinning) HSA
/// signal wait by default. On real hardware that costs one host core for the
/// duration of the wait. Under the in-process simulator it costs one host core
/// for the whole simulated kernel, and that core competes with the engine
/// threads.
///
/// The simulated KFD bumps the process-wide HostSignalWaitNotifier whenever a
/// simulated engine may have completed a signal: on every interrupt, which the
/// command processor raises after each signal-decrementing AQL completion
/// (kernel dispatch, barrier) even for GPU-only signals whose event id is
/// zero, and on every SDMA signal decrement, which interrupts only for signals
/// with an event id. The interposer's overrides of hsa_signal_wait_scacquire,
/// hsa_signal_wait_relaxed and the deprecated hsa_signal_wait_acquire sleep on
/// that notifier instead of spinning. A bounded poll interval covers values
/// that other host threads store, which never notify. hsa_amd_signal_wait_any
/// and hsa_amd_signal_wait_all are not overridden and keep ROCr's own wait.
///
/// The behaviour is selected at run time by the @c RJ_HOST_SIGNAL_WAIT
/// environment variable: @c sleep (the default) or @c spin (forward every wait
/// to ROCr's own wait, which spins for GPU-only signals). Waits are also
/// forwarded while the loaded runtime has ROCr's signal wait watchdog,
/// @c HSA_SIGNAL_WAIT_ABORT_TIMEOUT, enabled, because only ROCr's own wait can
/// abort the process when it fires. The interposer's hsa_init() override
/// records the setting each time ROCr loads the runtime.

#include "util/diagnostic.h"
#include "util/result.h"

#include "hsa/hsa.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <optional>
#include <string_view>

namespace rocjitsu {

/// @brief Environment variable selecting the host signal wait mode.
inline constexpr const char *kHostSignalWaitEnv = "RJ_HOST_SIGNAL_WAIT";

/// @brief ROCr's environment variable that bounds a signal wait, in seconds,
/// before ROCr aborts the process.
inline constexpr const char *kHsaSignalWaitAbortTimeoutEnv = "HSA_SIGNAL_WAIT_ABORT_TIMEOUT";

/// @brief Whether a @c HSA_SIGNAL_WAIT_ABORT_TIMEOUT value enables ROCr's watchdog.
/// @details ROCr reads the value with atoi() and enables the watchdog for any
/// nonzero result.
/// @param value The raw environment value, or nullptr when unset.
[[nodiscard]] bool hsa_signal_wait_abort_timeout_enabled(const char *value);

/// @brief Soname of the HSA runtime whose signal waits the interposer overrides.
inline constexpr const char *kHsaRuntimeLibrary = "libhsa-runtime64.so.1";

/// @brief How host threads wait on HSA signals while the simulator runs.
enum class HostSignalWaitMode : uint8_t {
  /// Sleep on the simulated-completion notifier (default).
  Sleep,
  /// Forward to ROCr's own wait, which spins for GPU-only signals.
  Spin,
};

/// @brief Parse a @c RJ_HOST_SIGNAL_WAIT value.
/// @param text Either @c "sleep" or @c "spin".
/// @param diagnostic Receives the reason for a rejected value.
/// @returns The selected mode, or failure for any other text.
util::FailureOr<HostSignalWaitMode> parse_host_signal_wait_mode(std::string_view text,
                                                                util::DiagnosticEmitter diagnostic);

/// @brief Resolve the mode from an optional environment value.
/// @param value The raw environment value, or nullptr when unset.
/// @param diagnostic Receives the reason for a rejected value.
/// @returns HostSignalWaitMode::Sleep when unset, the parsed mode otherwise.
util::FailureOr<HostSignalWaitMode>
host_signal_wait_mode_from_value(const char *value, util::DiagnosticEmitter diagnostic);

/// @brief Whether the loaded HSA runtime has ROCr's signal wait watchdog enabled.
///
/// @details ROCr reads @c HSA_SIGNAL_WAIT_ABORT_TIMEOUT each time hsa_init()
/// loads the runtime, that is on the first hsa_init() and on the first one
/// after the last hsa_shut_down(), and keeps the value until the runtime
/// unloads. A client may set the variable only around hsa_init(), or change it
/// between loads, so init_hsa_runtime() records the value of each load here
/// instead of a wait reading it.
class RocrWatchdogSetting {
public:
  /// @brief Record whether the watchdog is enabled in the runtime just loaded.
  void record_load(bool enabled);

  /// @brief Whether the watchdog of the last recorded load is enabled, or
  /// std::nullopt before any load is recorded, as for a runtime loaded without
  /// init_hsa_runtime().
  [[nodiscard]] std::optional<bool> recorded() const;

private:
  enum class State : uint8_t { Unrecorded, Disabled, Enabled };
  std::atomic<State> state_{State::Unrecorded};
};

/// @brief ROCr's entry points that load the runtime and report whether it is loaded.
struct HsaRuntimeEntryPoints {
  using Init = hsa_status_t (*)();
  using SystemGetInfo = hsa_status_t (*)(hsa_system_info_t, void *);

  Init init = nullptr;
  /// Reports HSA_STATUS_ERROR_NOT_INITIALIZED while the runtime is not loaded.
  SystemGetInfo system_get_info = nullptr;
};

/// @brief Call ROCr's hsa_init(), recording the watchdog setting when the call loads the runtime.
/// @details The variable is read before the call, as ROCr reads it while
/// loading. A call made while the runtime is already loaded only takes another
/// reference, as in ROCr, and records nothing.
/// @returns ROCr's status.
hsa_status_t init_hsa_runtime(const HsaRuntimeEntryPoints &rocr, RocrWatchdogSetting &watchdog);

/// @brief Whether HSA signal waits may sleep under @p mode and the loaded runtime's watchdog.
/// @details Only ROCr's own wait can abort the process when the watchdog fires,
/// so waits keep it while the watchdog is enabled. Until a load is recorded,
/// the variable's current value decides.
[[nodiscard]] bool host_signal_waits_may_sleep(HostSignalWaitMode mode,
                                               const RocrWatchdogSetting &watchdog);

/// @brief Process-wide wake source for host threads waiting on GPU completions.
///
/// @details A 32-bit generation counter, a waiter count, and a condition
/// variable. notify() is called by the simulated KFD on simulator threads. It
/// bumps the generation and wakes the condition variable only when a waiter is
/// registered, so a completion with nobody waiting costs a few atomic
/// operations. The process instance is never destroyed, so late completions
/// during process exit never touch freed memory.
class HostSignalWaitNotifier {
public:
  HostSignalWaitNotifier() = default;
  HostSignalWaitNotifier(const HostSignalWaitNotifier &) = delete;
  HostSignalWaitNotifier &operator=(const HostSignalWaitNotifier &) = delete;

  /// @brief The notifier shared by the simulated KFD and the interposer.
  static HostSignalWaitNotifier &instance();

  /// @brief Publish that some signal may have changed and wake all sleepers.
  /// @details Memory written before notify() (the signal value) is visible to
  /// a waiter that observes the new generation.
  void notify();

  /// @brief Current generation; read it before checking the wait condition.
  [[nodiscard]] uint32_t generation() const { return generation_.load(std::memory_order_seq_cst); }

  /// @brief Register the caller as a sleeper. Pair with end_wait().
  /// @details Must precede the generation() read that guards the sleep, so a
  /// concurrent notify() either sees the waiter or changes the generation
  /// before the read.
  void begin_wait() { waiters_.fetch_add(1, std::memory_order_seq_cst); }

  /// @brief Unregister a sleeper registered with begin_wait().
  void end_wait() { waiters_.fetch_sub(1, std::memory_order_seq_cst); }

  /// @brief Sleepers registered with begin_wait() and not yet unregistered.
  [[nodiscard]] uint32_t waiters() const { return waiters_.load(std::memory_order_seq_cst); }

  /// @brief Sleep while the generation equals @p observed, until @p deadline.
  /// @details May return early on a spurious wake; callers re-check.
  void sleep_until(uint32_t observed, std::chrono::steady_clock::time_point deadline);

private:
  std::atomic<uint32_t> generation_{0};
  std::atomic<uint32_t> waiters_{0};
  /// Orders a waiter's generation check before its sleep against notify().
  std::mutex wake_mutex_;
  std::condition_variable wake_;
};

/// @brief HSA signal wait conditions, numerically equal to hsa_signal_condition_t.
enum class HostSignalCondition : uint32_t { Eq = 0, Ne = 1, Lt = 2, Gte = 3 };

static_assert(static_cast<uint32_t>(HostSignalCondition::Eq) == HSA_SIGNAL_CONDITION_EQ);
static_assert(static_cast<uint32_t>(HostSignalCondition::Ne) == HSA_SIGNAL_CONDITION_NE);
static_assert(static_cast<uint32_t>(HostSignalCondition::Lt) == HSA_SIGNAL_CONDITION_LT);
static_assert(static_cast<uint32_t>(HostSignalCondition::Gte) == HSA_SIGNAL_CONDITION_GTE);

/// @brief True when @p condition names one of the four HSA signal conditions.
[[nodiscard]] constexpr bool is_valid_host_signal_condition(uint32_t condition) {
  return condition <= static_cast<uint32_t>(HostSignalCondition::Gte);
}

/// @brief Evaluate @p condition for an observed signal value.
/// @returns std::nullopt when @p condition is not one of the four HSA conditions.
std::optional<bool> host_signal_condition_met(HostSignalCondition condition, int64_t value,
                                              int64_t compare);

/// @brief Outcome of sleep_until_signal().
struct HostSignalWaitResult {
  /// Last observed signal value.
  int64_t value = 0;
  /// True when @c value satisfied the condition; false on deadline expiry.
  bool satisfied = false;
};

/// @brief Function used to sample the signal value.
using HostSignalLoad = int64_t (*)(void *context);

/// @brief Wait for a signal condition without spinning.
/// @param notifier Generation source bumped on every simulated completion.
/// @param load Samples the current signal value; called with @p context.
/// @param context Opaque argument for @p load.
/// @param condition Condition to wait for.
/// @param compare Value to compare the signal against.
/// @param deadline Give up after this time point; std::nullopt waits forever.
/// @param poll_interval Upper bound on one sleep, so values stored by host
///        threads (which never notify) are still observed.
/// @returns The last observed value and whether it satisfied the condition.
/// @pre is_valid_host_signal_condition() accepts @p condition.
HostSignalWaitResult
sleep_until_signal(HostSignalWaitNotifier &notifier, HostSignalLoad load, void *context,
                   HostSignalCondition condition, int64_t compare,
                   std::optional<std::chrono::steady_clock::time_point> deadline,
                   std::chrono::nanoseconds poll_interval);

/// @brief Default upper bound on one sleep inside sleep_until_signal().
inline constexpr std::chrono::milliseconds kHostSignalPollInterval{1};

/// @brief Convert an HSA timeout hint to an absolute steady-clock deadline.
/// @param now Current steady-clock time.
/// @param timeout_ticks HSA timeout hint in system timestamp ticks; UINT64_MAX
///        means wait forever.
/// @param ticks_per_second HSA_SYSTEM_INFO_TIMESTAMP_FREQUENCY; zero (unknown) is
///        treated as an unbounded wait.
/// @returns std::nullopt for an unbounded wait, the deadline otherwise.
std::optional<std::chrono::steady_clock::time_point>
host_signal_deadline(std::chrono::steady_clock::time_point now, uint64_t timeout_ticks,
                     uint64_t ticks_per_second);

/// @brief ROCr's signal entry points that an overridden HSA signal wait uses.
struct HsaSignalEntryPoints {
  using Wait = hsa_signal_value_t (*)(hsa_signal_t, hsa_signal_condition_t, hsa_signal_value_t,
                                      uint64_t, hsa_wait_state_t);
  using Load = hsa_signal_value_t (*)(hsa_signal_t);

  /// Receives waits that keep ROCr's own wait, by memory order.
  Wait wait_scacquire = nullptr;
  Wait wait_relaxed = nullptr;
  /// Samples the signal while a wait sleeps, by memory order.
  Load load_scacquire = nullptr;
  Load load_relaxed = nullptr;
};

/// @brief Memory order of an HSA signal wait, which selects ROCr's matching entry points.
enum class HsaSignalWaitOrder : uint8_t {
  /// hsa_signal_wait_scacquire and its deprecated alias hsa_signal_wait_acquire.
  Acquire,
  /// hsa_signal_wait_relaxed.
  Relaxed,
};

/// @brief How one overridden HSA signal wait proceeds.
struct HsaSignalWaitSettings {
  /// Sleep on @c notifier; false forwards the wait to ROCr unchanged.
  bool sleep = false;
  /// Bumped on every simulated completion; required when @c sleep is true.
  HostSignalWaitNotifier *notifier = nullptr;
  /// HSA_SYSTEM_INFO_TIMESTAMP_FREQUENCY, or zero when ROCr cannot report it.
  /// A wait with a finite timeout and an unknown frequency is forwarded.
  uint64_t timestamp_frequency = 0;
  /// Upper bound on one sleep; see sleep_until_signal().
  std::chrono::nanoseconds poll_interval = kHostSignalPollInterval;
};

/// @brief Perform one HSA signal wait, sleeping on the notifier where it applies.
/// @details A zero handle, an invalid condition, settings that do not sleep,
/// and a finite timeout without a known timestamp frequency forward to ROCr's
/// wait of the same memory order, so ROCr keeps its own handling of them.
/// Otherwise the wait samples the signal through ROCr's load of that order and
/// sleeps until the condition holds or the timeout hint expires.
/// @returns The signal value the wait observed last, as ROCr's wait does.
hsa_signal_value_t wait_hsa_signal(const HsaSignalEntryPoints &rocr,
                                   const HsaSignalWaitSettings &settings, HsaSignalWaitOrder order,
                                   hsa_signal_t signal, hsa_signal_condition_t condition,
                                   hsa_signal_value_t compare_value, uint64_t timeout_hint,
                                   hsa_wait_state_t wait_state_hint);

/// @brief Find the definition of @p name that the caller's own export hides.
/// @details Searches the objects loaded after the caller first (RTLD_NEXT).
/// A client that opens @p library with RTLD_LOCAL keeps it out of that search
/// while a preloaded interposer still receives the client's calls, so the
/// search falls back to @p library if it is already loaded. @p library is never
/// loaded here. A library found this way stays loaded for the rest of the
/// process, because callers keep the returned address.
/// @returns The symbol's address, or nullptr when neither search finds it.
void *find_hidden_symbol(const char *name, const char *library);

} // namespace rocjitsu
