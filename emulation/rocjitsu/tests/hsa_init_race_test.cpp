// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file hsa_init_race_test.cpp
/// @brief hsa_init() under the interposer survives a concurrent final shutdown.
///
/// @details Until hsa_init() takes its reference, another thread's last
/// hsa_shut_down() may free the runtime, so the interposer must not call into
/// the runtime on the way in. The fake runtime preloaded after librocjitsu.so
/// releases the other thread's last reference at the first point where the
/// call enters the runtime without one; a call that reads the runtime there
/// faults.

#include <hsa/hsa.h>

#include <gtest/gtest.h>

#include <cstdint>
#include <dlfcn.h>
#include <thread>

namespace {

using HsaFn = hsa_status_t (*)();
using SetRaceHook = void (*)(void (*)());
using References = uint32_t (*)();

/// Look up @p name in the global scope, as a client linked to the runtime
/// would bind it: the interposer's definition comes first.
template <typename Fn> Fn global_symbol(const char *name) {
  return reinterpret_cast<Fn>(::dlsym(RTLD_DEFAULT, name));
}

HsaFn hsa_shut_down_fn = nullptr;

TEST(HsaInitRaceTest, FinalShutdownDuringInit) {
  const auto init = global_symbol<HsaFn>("hsa_init");
  hsa_shut_down_fn = global_symbol<HsaFn>("hsa_shut_down");
  const auto set_race_hook = global_symbol<SetRaceHook>("fake_hsa_runtime_set_race_hook");
  const auto references = global_symbol<References>("fake_hsa_runtime_references");
  ASSERT_NE(init, nullptr);
  ASSERT_NE(hsa_shut_down_fn, nullptr);
  ASSERT_NE(set_race_hook, nullptr) << "the fake runtime is not preloaded";
  ASSERT_NE(references, nullptr);

  // Another thread's reference, which it releases during the next hsa_init().
  ASSERT_EQ(init(), HSA_STATUS_SUCCESS);
  ASSERT_EQ(references(), 1u);
  set_race_hook([] { std::thread([] { hsa_shut_down_fn(); }).join(); });

  ASSERT_EQ(init(), HSA_STATUS_SUCCESS);
  EXPECT_EQ(references(), 1u) << "the call loads a new runtime";
  EXPECT_EQ(hsa_shut_down_fn(), HSA_STATUS_SUCCESS);
  EXPECT_EQ(references(), 0u);
}

} // namespace
