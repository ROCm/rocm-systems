// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Check raw register transport, masked stores and the VM dispatch override.
// Numerical instruction behavior is tested through rj-arith.

#include "util/simd_control.h"
#include "util/simd_test_hooks.h"

#include "util/host_target.h"

#include <gtest/gtest.h>

#include <dlfcn.h>

#include <array>
#include <atomic>
#include <bit>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>

namespace {

TEST(UtilSimd, ForceScalar_StableAcrossThreadsWithinImage) {
  // force_scalar() is seeded once from RJ_FORCE_SCALAR at image load. Absent
  // the test-only setter (util/simd_test_hooks.h), it is stable across calls
  // and identical on every thread; this test exercises that steady-state
  // behaviour without flipping the gate.
  //
  // Scope note: the gate has local binding per shared object (see
  // util::detail::g_force_scalar), so this only covers the copy linked into
  // this test executable. It deliberately does NOT assert process-wide
  // behaviour -- a same-image thread check cannot observe the DSO boundary,
  // where each image carries its own copy.
  const bool v = util::force_scalar();
  EXPECT_EQ(util::force_scalar(), v) << "force_scalar() must be stable within an image";

  std::atomic<bool> other{!v};
  std::thread t([&]() { other.store(util::force_scalar()); });
  t.join();
  EXPECT_EQ(other.load(), v) << "force_scalar() must be identical on all threads in this image";
}

// The documented contract for RJ_FORCE_SCALAR, driven through the parser with
// literal expectations. Restating the parser to compute the expected value
// cannot fail, so these cases name the answers instead.
TEST(UtilSimd, ForceScalar_EnvContract) {
  struct EnvCase {
    const char *value; // nullptr means unset.
    bool expected;
  };
  static constexpr EnvCase kCases[] = {
      {nullptr, false}, {"", false}, {"0", false}, {"1", true}, {"00", true}, {"false", true},
  };

  const char *saved = std::getenv("RJ_FORCE_SCALAR");
  const bool was_set = saved != nullptr;
  const std::string saved_value = was_set ? saved : std::string();

  for (const EnvCase &test_case : kCases) {
    SCOPED_TRACE(test_case.value ? test_case.value : "<unset>");
    if (test_case.value == nullptr) {
      ASSERT_EQ(::unsetenv("RJ_FORCE_SCALAR"), 0);
    } else {
      ASSERT_EQ(::setenv("RJ_FORCE_SCALAR", test_case.value, 1), 0);
    }
    EXPECT_EQ(util::detail::init_force_scalar(), test_case.expected);
  }

  if (was_set) {
    ASSERT_EQ(::setenv("RJ_FORCE_SCALAR", saved_value.c_str(), 1), 0);
  } else {
    ASSERT_EQ(::unsetenv("RJ_FORCE_SCALAR"), 0);
  }
}

// Positive control for the test seam. Without this, a setter that did nothing
// would leave every scalar/SIMD comparison in this suite passing, because both
// halves of each comparison would run the same path.
TEST(UtilSimd, ForceScalar_SeamActuallyMovesTheGate) {
  const bool original = util::force_scalar();

  util::set_force_scalar_for_testing(!original);
  EXPECT_EQ(util::force_scalar(), !original) << "the seam must move the gate";

  util::set_force_scalar_for_testing(original);
  EXPECT_EQ(util::force_scalar(), original) << "the seam must restore the gate";
}

// The gate is an inline variable with hidden visibility, so a module the process
// loads carries its own copy and the seam cannot reach it. This is the scope the
// headers document; pinning it here keeps a later test from flipping the gate and
// expecting a loaded module to follow, which would silently assert nothing.
TEST(UtilSimd, ForceScalarOverrideDoesNotReachADlopenedModule) {
  void *module = ::dlopen(RJ_FORCE_SCALAR_PROBE_MODULE, RTLD_NOW | RTLD_LOCAL);
  ASSERT_NE(module, nullptr) << ::dlerror();
  auto *probe = reinterpret_cast<bool (*)()>(::dlsym(module, "rj_probe_force_scalar"));
  ASSERT_NE(probe, nullptr) << ::dlerror();

  const bool original = util::force_scalar();
  const bool module_before = probe();

  util::set_force_scalar_for_testing(!original);
  EXPECT_EQ(util::force_scalar(), !original) << "the host gate must have moved";
  EXPECT_EQ(probe(), module_before) << "a loaded module must keep its own gate";

  util::set_force_scalar_for_testing(original);
  ::dlclose(module);
}

} // namespace
