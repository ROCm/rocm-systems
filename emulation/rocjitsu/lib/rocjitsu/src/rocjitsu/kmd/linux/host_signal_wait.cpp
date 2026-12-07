// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/kmd/linux/host_signal_wait.h"

#include "rocjitsu/kmd/linux/host_futex.h"

#include <algorithm>
#include <ctime>
#include <dlfcn.h>
#include <limits>

namespace rocjitsu {
namespace {

// Trivially destructible and constant-initialized: usable from completions
// that arrive before main() or after static destructors have started.
constinit HostSignalWaitNotifier g_host_signal_wait_notifier;

/// @brief Context for load_hsa_signal(): ROCr's load of the wait's order and the signal.
struct HsaSignalLoadContext {
  HsaSignalEntryPoints::Load load;
  hsa_signal_t signal;
};

int64_t load_hsa_signal(void *context) {
  const auto *load = static_cast<const HsaSignalLoadContext *>(context);
  return load->load(load->signal);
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

HostSignalWaitNotifier &HostSignalWaitNotifier::instance() { return g_host_signal_wait_notifier; }

void HostSignalWaitNotifier::notify() {
  generation_.fetch_add(1, std::memory_order_seq_cst);
  if (waiters_.load(std::memory_order_seq_cst) != 0) {
    host_futex_wake_all(generation_);
  }
}

void HostSignalWaitNotifier::sleep_until(uint32_t observed,
                                         std::chrono::steady_clock::time_point deadline) {
  // std::chrono::steady_clock is CLOCK_MONOTONIC, the clock FUTEX_WAIT_BITSET
  // interprets absolute timeouts against.
  const std::chrono::steady_clock::duration since_epoch = deadline.time_since_epoch();
  if (since_epoch <= std::chrono::nanoseconds::zero()) {
    return;
  }
  const std::chrono::seconds seconds =
      std::chrono::duration_cast<std::chrono::seconds>(since_epoch);
  timespec absolute{};
  absolute.tv_sec = static_cast<time_t>(seconds.count());
  absolute.tv_nsec = static_cast<long>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(since_epoch - seconds).count());
  static_cast<void>(host_futex_wait_until(generation_, observed, &absolute));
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
  // Registered for the whole wait, before the first generation() read.
  class WaiterRegistration {
  public:
    explicit WaiterRegistration(HostSignalWaitNotifier &registered) : registered_(registered) {
      registered_.begin_wait();
    }
    ~WaiterRegistration() { registered_.end_wait(); }
    WaiterRegistration(const WaiterRegistration &) = delete;
    WaiterRegistration &operator=(const WaiterRegistration &) = delete;

  private:
    HostSignalWaitNotifier &registered_;
  } registration(notifier);

  const std::chrono::nanoseconds interval = std::max(poll_interval, std::chrono::nanoseconds(1));
  for (;;) {
    // Generation before value: a completion published after this read either
    // changes the generation (the futex wait returns at once) or happened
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
