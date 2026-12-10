// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file hsa_signal_wait_watchdog_test.cpp
/// @brief ROCr's signal wait watchdog fires for the runtime load that enabled it.
///
/// @details ROCr reads HSA_SIGNAL_WAIT_ABORT_TIMEOUT when hsa_init() loads the
/// runtime. The interposer may let a wait sleep only while it knows that the
/// loaded runtime has the watchdog disabled; otherwise it must forward the wait
/// to ROCr. Each case loads the runtime with the watchdog enabled, in a way the
/// interposer must not misread, then waits on a GPU-only signal that nothing
/// completes, with a timeout well past the one-second watchdog. ROCr aborts the
/// process, while a sleeping wait returns at the timeout.
///
/// Requires the simulator interposer via LD_PRELOAD=librocjitsu.so.

#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>

#include <gtest/gtest.h>

#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <unistd.h>

namespace {

constexpr int kSetupFailed = 10;
constexpr int kWaitReturned = 11;
constexpr const char *kAbortTimeoutEnv = "HSA_SIGNAL_WAIT_ABORT_TIMEOUT";

/// Printed to stderr just before the wait that only the watchdog can end, so
/// a death test that matches it rejects an abort anywhere earlier.
constexpr const char *kWaitMarker = "waiting past the watchdog";

using HsaInit = hsa_status_t (*)();

/// Load the runtime through @p init with the watchdog variable set to @p value
/// only for the call.
void init_with_abort_timeout(const char *value, HsaInit init = hsa_init) {
  if (value != nullptr) {
    ::setenv(kAbortTimeoutEnv, value, 1);
  } else {
    ::unsetenv(kAbortTimeoutEnv);
  }
  const hsa_status_t status = init();
  ::unsetenv(kAbortTimeoutEnv);
  if (status != HSA_STATUS_SUCCESS) {
    std::_Exit(kSetupFailed);
  }
}

/// ROCr's own hsa_init(), looked up through a library handle as a client that
/// opens the runtime with dlopen() does. Calls through it bypass the
/// interposer's override.
HsaInit rocr_init_by_handle() {
  void *rocr = ::dlopen("libhsa-runtime64.so.1", RTLD_NOW | RTLD_LOCAL);
  if (rocr == nullptr) {
    std::_Exit(kSetupFailed);
  }
  void *init = ::dlsym(rocr, "hsa_init");
  // Without the interposer both lookups find ROCr, and the case would not
  // exercise a load the override missed.
  if (init == nullptr || init == ::dlsym(RTLD_DEFAULT, "hsa_init")) {
    std::_Exit(kSetupFailed);
  }
  return reinterpret_cast<HsaInit>(init);
}

hsa_signal_t create_gpu_only_signal(hsa_signal_value_t value) {
  hsa_signal_t signal{};
  if (hsa_amd_signal_create(value, 0, nullptr, HSA_AMD_SIGNAL_AMD_GPU_ONLY, &signal) !=
      HSA_STATUS_SUCCESS) {
    std::_Exit(kSetupFailed);
  }
  return signal;
}

/// Wait ten seconds for a signal that nothing completes. Exits with
/// kWaitReturned if the wait returns instead of the watchdog aborting.
[[noreturn]] void wait_past_watchdog() {
  uint64_t frequency = 0;
  if (hsa_system_get_info(HSA_SYSTEM_INFO_TIMESTAMP_FREQUENCY, &frequency) != HSA_STATUS_SUCCESS ||
      frequency == 0) {
    std::_Exit(kSetupFailed);
  }
  const hsa_signal_t signal = create_gpu_only_signal(1);
  // The initial value satisfies this wait at once. Reaching the marker shows
  // that the overrides resolved ROCr and accepted the wait mode.
  if (hsa_signal_wait_scacquire(signal, HSA_SIGNAL_CONDITION_EQ, 1, 10 * frequency,
                                HSA_WAIT_STATE_ACTIVE) != 1) {
    std::_Exit(kSetupFailed);
  }
  std::fprintf(stderr, "%s\n", kWaitMarker);
  hsa_signal_wait_scacquire(signal, HSA_SIGNAL_CONDITION_EQ, 0, 10 * frequency,
                            HSA_WAIT_STATE_ACTIVE);
  std::_Exit(kWaitReturned);
}

/// Load the runtime without the watchdog, complete one wait, and unload it.
void load_without_watchdog_and_unload() {
  init_with_abort_timeout(nullptr);
  const hsa_signal_t signal = create_gpu_only_signal(0);
  if (hsa_signal_wait_scacquire(signal, HSA_SIGNAL_CONDITION_EQ, 0, UINT64_MAX,
                                HSA_WAIT_STATE_ACTIVE) != 0 ||
      hsa_signal_destroy(signal) != HSA_STATUS_SUCCESS || hsa_shut_down() != HSA_STATUS_SUCCESS) {
    std::_Exit(kSetupFailed);
  }
}

/// Bound the child even if a wait ignores its timeout.
void arm_alarm() { ::alarm(60); }

TEST(HsaSignalWaitWatchdogTest, VariableSetOnlyAroundInitAborts) {
  // Re-exec so the child owns its runtime and interposer state.
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  EXPECT_EXIT(
      {
        arm_alarm();
        init_with_abort_timeout("1");
        wait_past_watchdog();
      },
      ::testing::KilledBySignal(SIGABRT), kWaitMarker);
}

// The first load has no watchdog and its waits sleep; the reload enables it.
TEST(HsaSignalWaitWatchdogTest, ReloadWithVariableAborts) {
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  EXPECT_EXIT(
      {
        arm_alarm();
        load_without_watchdog_and_unload();
        init_with_abort_timeout("1");
        wait_past_watchdog();
      },
      ::testing::KilledBySignal(SIGABRT), kWaitMarker);
}

// A host loads the runtime through a library handle, then code linked to ROCr,
// such as a plugin, initializes it again through the override. The nested
// hsa_init() only takes a reference, so it cannot tell how the runtime loaded.
TEST(HsaSignalWaitWatchdogTest, HandleInitThenLinkedInitAborts) {
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  EXPECT_EXIT(
      {
        arm_alarm();
        init_with_abort_timeout("1", rocr_init_by_handle());
        init_with_abort_timeout(nullptr);
        wait_past_watchdog();
      },
      ::testing::KilledBySignal(SIGABRT), kWaitMarker);
}

// After a load through the override without the watchdog unloads, a reload
// through a library handle enables it.
TEST(HsaSignalWaitWatchdogTest, HandleReloadAfterInterceptedLoadAborts) {
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  EXPECT_EXIT(
      {
        arm_alarm();
        load_without_watchdog_and_unload();
        ::setenv(kAbortTimeoutEnv, "1", 1);
        if (rocr_init_by_handle()() != HSA_STATUS_SUCCESS) {
          std::_Exit(kSetupFailed);
        }
        wait_past_watchdog();
      },
      ::testing::KilledBySignal(SIGABRT), kWaitMarker);
}

} // namespace
