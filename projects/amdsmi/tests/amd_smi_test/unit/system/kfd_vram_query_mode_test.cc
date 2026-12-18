// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// The KFD available-memory query must run in the calling process unless
// AMDSMI_KFD_USE_ORIG_VRAM=0 asks for the short-lived child: every child exit
// preempts running GPU work, so a polling monitor must not get it by default.
// No GPU required.

#include <gtest/gtest.h>

#include <cstdlib>
#include <optional>
#include <string>

#include "rocm_smi/rocm_smi_kfd_data_manager.h"
#include "test_fixture_utils.h"

namespace {

using amd::smi::kfd::KFDManagerConfig;
using amd::smi::kfd::LoadConfigFromEnvironment;
using amd::smi::testing::ScopedEnvVar;

constexpr const char* kVar = "AMDSMI_KFD_USE_ORIG_VRAM";

bool InProcessWith(const char* value) {
  ScopedEnvVar guard(kVar, value);
  KFDManagerConfig cfg;
  LoadConfigFromEnvironment(cfg);
  return cfg.use_original_vram_fcn;
}

TEST(SystemUnit, KFD_VRAM_QUERY_MODE__InProcessWhenUnset) {
  std::optional<std::string> saved;
  if (const char* old = std::getenv(kVar)) {
    saved = old;
  }
  ASSERT_EQ(unsetenv(kVar), 0);

  KFDManagerConfig cfg;
  LoadConfigFromEnvironment(cfg);
  EXPECT_TRUE(cfg.use_original_vram_fcn);

  if (saved) {
    setenv(kVar, saved->c_str(), /*overwrite=*/1);
  }
}

TEST(SystemUnit, KFD_VRAM_QUERY_MODE__ZeroSelectsIsolatedChild) {
  EXPECT_FALSE(InProcessWith("0"));
}

TEST(SystemUnit, KFD_VRAM_QUERY_MODE__NonZeroKeepsInProcess) {
  EXPECT_TRUE(InProcessWith("1"));
  EXPECT_TRUE(InProcessWith("2"));
}

// An unparsable or negative value must not switch a monitor to the child.
TEST(SystemUnit, KFD_VRAM_QUERY_MODE__InvalidValueKeepsInProcess) {
  EXPECT_TRUE(InProcessWith("yes"));
  EXPECT_TRUE(InProcessWith("-1"));
  EXPECT_TRUE(InProcessWith(""));
}

}  // namespace
