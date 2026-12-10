// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/kmd/linux/host_signal_wait.h"

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <dlfcn.h>
#include <limits>
#include <new>
#include <pthread.h>

namespace rocjitsu {
namespace {

/// @brief Context for load_hsa_signal(): ROCr's load of the wait's order and the signal.
struct HsaSignalLoadContext {
  HsaSignalEntryPoints::Load load;
  hsa_signal_t signal;
};

int64_t load_hsa_signal(void *context) {
  const auto *load = static_cast<const HsaSignalLoadContext *>(context);
  return load->load(load->signal);
}

/// @brief AMD extension version from which ROCr calls system event handlers
/// with HSA_AMD_SYSTEM_SHUTDOWN_EVENT on the last release of a load.
constexpr uint16_t kShutdownEventMajor = 1;
constexpr uint16_t kShutdownEventMinor = 15;

/// @brief Whether the loaded runtime reports its unload to system event handlers.
bool reports_unload(const HsaRuntimeEntryPoints &rocr) {
  uint16_t major = 0;
  uint16_t minor = 0;
  if (rocr.system_get_info(HSA_AMD_SYSTEM_INFO_EXT_VERSION_MAJOR, &major) != HSA_STATUS_SUCCESS ||
      rocr.system_get_info(HSA_AMD_SYSTEM_INFO_EXT_VERSION_MINOR, &minor) != HSA_STATUS_SUCCESS) {
    return false;
  }
  return major > kShutdownEventMajor ||
         (major == kShutdownEventMajor && minor >= kShutdownEventMinor);
}

/// @brief System event handler registered with each recorded load.
/// @details ROCr calls it with the shutdown event while it releases the last
/// reference, holding its own locks. Any other event, such as a GPU memory
/// fault, is left unhandled so that ROCr's default handling still runs.
hsa_status_t forget_watchdog_on_unload(const hsa_amd_event_t *event, void *watchdog) {
  if (event == nullptr || event->event_type != HSA_AMD_SYSTEM_SHUTDOWN_EVENT) {
    return HSA_STATUS_ERROR;
  }
  static_cast<RocrWatchdogSetting *>(watchdog)->record_unload();
  return HSA_STATUS_SUCCESS;
}

/// @brief Cleanup handler that releases a sleeper's lock if its thread exits mid-wait.
void unlock_wake_mutex(void *lock) {
  auto *held = static_cast<std::unique_lock<std::mutex> *>(lock);
  if (held->owns_lock()) {
    held->unlock();
  }
}

/// @brief Cleanup handler that unregisters a sleeper; see HostSignalWaitNotifier::end_wait().
void end_notifier_wait(void *notifier) {
  static_cast<HostSignalWaitNotifier *>(notifier)->end_wait();
}

/// @brief The sample-and-sleep loop of sleep_until_signal(), for a registered waiter.
HostSignalWaitResult
poll_until_signal(HostSignalWaitNotifier &notifier, HostSignalLoad load, void *context,
                  HostSignalCondition condition, int64_t compare,
                  std::optional<std::chrono::steady_clock::time_point> deadline,
                  std::chrono::nanoseconds poll_interval) {
  const std::chrono::nanoseconds interval = std::max(poll_interval, std::chrono::nanoseconds(1));
  for (;;) {
    // Generation before value: a completion published after this read either
    // changes the generation (the sleep returns at once) or happened
    // before the load below.
    const uint32_t observed = notifier.generation();
    HostSignalWaitResult result;
    result.value = load(context);
    // An invalid condition violates the precondition; end the wait rather than hang.
    result.satisfied = host_signal_condition_met(condition, result.value, compare).value_or(true);
    if (result.satisfied) {
      return result;
    }
    const std::chrono::steady_clock::time_point now = std::chrono::steady_clock::now();
    if (deadline && now >= *deadline) {
      return result;
    }
    std::chrono::steady_clock::time_point wake = now + interval;
    if (deadline && *deadline < wake) {
      wake = *deadline;
    }
    notifier.sleep_until(observed, wake);
  }
}

} // namespace

util::FailureOr<HostSignalWaitMode>
parse_host_signal_wait_mode(std::string_view text, util::DiagnosticEmitter diagnostic) {
  if (text == "sleep") {
    return HostSignalWaitMode::Sleep;
  }
  if (text == "spin") {
    return HostSignalWaitMode::Spin;
  }
  return diagnostic.emit() << kHostSignalWaitEnv << "='" << text
                           << "' is not a host signal wait mode; expected 'sleep' or 'spin'";
}

util::FailureOr<HostSignalWaitMode>
host_signal_wait_mode_from_value(const char *value, util::DiagnosticEmitter diagnostic) {
  if (value == nullptr) {
    return HostSignalWaitMode::Sleep;
  }
  return parse_host_signal_wait_mode(value, diagnostic);
}

bool hsa_signal_wait_abort_timeout_enabled(const char *value) {
  return value != nullptr && std::atoi(value) != 0;
}

void RocrWatchdogSetting::record_load(bool enabled) {
  state_.store(enabled ? State::Enabled : State::Disabled, std::memory_order_release);
}

void RocrWatchdogSetting::record_unload() {
  state_.store(State::Unrecorded, std::memory_order_release);
  unloads_.fetch_add(1, std::memory_order_acq_rel);
}

std::optional<bool> RocrWatchdogSetting::recorded() const {
  switch (state_.load(std::memory_order_acquire)) {
  case State::Enabled:
    return true;
  case State::Disabled:
    return false;
  case State::Unrecorded:
    break;
  }
  return std::nullopt;
}

hsa_status_t init_hsa_runtime(const HsaRuntimeEntryPoints &rocr, RocrWatchdogSetting &watchdog) {
  // Without this, two calls could both find the runtime unloaded and register
  // two handlers with the same load.
  const std::lock_guard<std::mutex> lock(watchdog.init_mutex());
  const uint64_t unloads = watchdog.unloads();
  // ROCr reports HSA_STATUS_ERROR_NOT_INITIALIZED while it holds no reference.
  // Any other result counts as loaded, which can only record less.
  uint16_t major = 0;
  const bool unloaded = rocr.system_get_info(HSA_SYSTEM_INFO_VERSION_MAJOR, &major) ==
                        HSA_STATUS_ERROR_NOT_INITIALIZED;
  // Copied before the call: ROCr reads the variable while loading, and a
  // client may change it as soon as hsa_init() returns.
  const bool enabled =
      hsa_signal_wait_abort_timeout_enabled(std::getenv(kHsaSignalWaitAbortTimeoutEnv));
  const hsa_status_t status = rocr.init();
  if (status != HSA_STATUS_SUCCESS) {
    return status;
  }
  // This call's reference now keeps the current load alive. The load began
  // during the call if none existed before it, or if the recorded load that
  // existed ended during it, when another thread released its last reference.
  const bool loaded_here = unloaded || watchdog.unloads() != unloads;
  if (loaded_here && reports_unload(rocr) &&
      rocr.register_system_event_handler(forget_watchdog_on_unload, &watchdog) ==
          HSA_STATUS_SUCCESS) {
    watchdog.record_load(enabled);
  }
  return status;
}

bool host_signal_waits_may_sleep(HostSignalWaitMode mode, const RocrWatchdogSetting &watchdog) {
  const std::optional<bool> enabled = watchdog.recorded();
  return mode == HostSignalWaitMode::Sleep && enabled.has_value() && !*enabled;
}

HostSignalWaitNotifier &HostSignalWaitNotifier::instance() {
  // Never destroyed: usable from completions that arrive before main() or
  // after static destructors have started. Built in this library's static
  // storage rather than on the heap, so a library that dlclose() unloads
  // leaves no allocation behind.
  alignas(HostSignalWaitNotifier) static std::byte storage[sizeof(HostSignalWaitNotifier)];
  static HostSignalWaitNotifier &notifier = *new (storage) HostSignalWaitNotifier();
  return notifier;
}

void HostSignalWaitNotifier::notify() {
  generation_.fetch_add(1, std::memory_order_seq_cst);
  if (waiters_.load(std::memory_order_seq_cst) == 0) {
    return;
  }
  // A waiter checks the generation and starts sleeping under the mutex, so
  // taking it here orders the bump either before that check or after the
  // waiter sleeps, where notify_all() reaches it.
  { const std::lock_guard<std::mutex> lock(wake_mutex_); }
  wake_.notify_all();
}

void HostSignalWaitNotifier::sleep_until(uint32_t observed,
                                         std::chrono::steady_clock::time_point deadline) {
  std::unique_lock<std::mutex> lock(wake_mutex_);
  // The condition wait is a cancellation point. Cancellation, or a signal
  // handler that calls pthread_exit(), reacquires the mutex before the thread
  // exits, and -fno-exceptions skips the lock's destructor; release the mutex
  // from a native cleanup handler so the next notify() does not block on it.
  pthread_cleanup_push(unlock_wake_mutex, &lock);
  static_cast<void>(wake_.wait_until(lock, deadline, [this, observed] {
    return generation_.load(std::memory_order_seq_cst) != observed;
  }));
  pthread_cleanup_pop(0);
}

std::optional<bool> host_signal_condition_met(HostSignalCondition condition, int64_t value,
                                              int64_t compare) {
  switch (condition) {
  case HostSignalCondition::Eq:
    return value == compare;
  case HostSignalCondition::Ne:
    return value != compare;
  case HostSignalCondition::Lt:
    return value < compare;
  case HostSignalCondition::Gte:
    return value >= compare;
  }
  return std::nullopt;
}

HostSignalWaitResult
sleep_until_signal(HostSignalWaitNotifier &notifier, HostSignalLoad load, void *context,
                   HostSignalCondition condition, int64_t compare,
                   std::optional<std::chrono::steady_clock::time_point> deadline,
                   std::chrono::nanoseconds poll_interval) {
  // Registered for the whole wait, before the first generation() read. A
  // thread cancelled or exited in the sleep runs no C++ destructors under
  // -fno-exceptions, so a native cleanup handler unregisters it instead.
  notifier.begin_wait();
  HostSignalWaitResult result;
  pthread_cleanup_push(end_notifier_wait, &notifier);
  result = poll_until_signal(notifier, load, context, condition, compare, deadline, poll_interval);
  pthread_cleanup_pop(1);
  return result;
}

std::optional<std::chrono::steady_clock::time_point>
host_signal_deadline(std::chrono::steady_clock::time_point now, uint64_t timeout_ticks,
                     uint64_t ticks_per_second) {
  if (timeout_ticks == std::numeric_limits<uint64_t>::max() || ticks_per_second == 0) {
    return std::nullopt;
  }
  // Anything beyond a century is indistinguishable from forever and would
  // overflow the steady-clock representation.
  constexpr uint64_t kForeverSeconds = 100ull * 365 * 24 * 3600;
  const uint64_t seconds = timeout_ticks / ticks_per_second;
  if (seconds >= kForeverSeconds) {
    return std::nullopt;
  }
  // The remainder is below one second, so double precision is ample and the
  // product cannot overflow for any frequency.
  const uint64_t remainder = timeout_ticks % ticks_per_second;
  const auto fraction = static_cast<int64_t>(static_cast<double>(remainder) * 1e9 /
                                             static_cast<double>(ticks_per_second));
  const int64_t nanoseconds = static_cast<int64_t>(seconds) * 1'000'000'000 + fraction;
  return now + std::chrono::nanoseconds(nanoseconds);
}

hsa_signal_value_t wait_hsa_signal(const HsaSignalEntryPoints &rocr,
                                   const HsaSignalWaitSettings &settings, HsaSignalWaitOrder order,
                                   hsa_signal_t signal, hsa_signal_condition_t condition,
                                   hsa_signal_value_t compare_value, uint64_t timeout_hint,
                                   hsa_wait_state_t wait_state_hint) {
  const bool acquire = order == HsaSignalWaitOrder::Acquire;
  const HsaSignalEntryPoints::Wait forward = acquire ? rocr.wait_scacquire : rocr.wait_relaxed;
  if (!settings.sleep || settings.notifier == nullptr || signal.handle == 0 ||
      !is_valid_host_signal_condition(static_cast<uint32_t>(condition))) {
    return forward(signal, condition, compare_value, timeout_hint, wait_state_hint);
  }
  const std::chrono::steady_clock::time_point now = std::chrono::steady_clock::now();
  std::optional<std::chrono::steady_clock::time_point> deadline;
  if (timeout_hint != std::numeric_limits<uint64_t>::max()) {
    if (settings.timestamp_frequency == 0) {
      return forward(signal, condition, compare_value, timeout_hint, wait_state_hint);
    }
    deadline = host_signal_deadline(now, timeout_hint, settings.timestamp_frequency);
  }
  HsaSignalLoadContext load{acquire ? rocr.load_scacquire : rocr.load_relaxed, signal};
  return sleep_until_signal(*settings.notifier, load_hsa_signal, &load,
                            static_cast<HostSignalCondition>(condition), compare_value, deadline,
                            settings.poll_interval)
      .value;
}

void *find_hidden_symbol(const char *name, const char *library) {
  if (void *next = ::dlsym(RTLD_NEXT, name)) {
    return next;
  }
  void *loaded = ::dlopen(library, RTLD_LAZY | RTLD_NOLOAD);
  if (loaded == nullptr) {
    return nullptr;
  }
  return ::dlsym(loaded, name);
}

} // namespace rocjitsu
