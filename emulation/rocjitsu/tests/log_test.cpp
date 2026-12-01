// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Compile VM and CP in regardless of the build's RJ_LOG_GROUPS. Safe because
// this file is its own test binary (see tests/CMakeLists.txt).
#undef RJ_LOG_GROUPS
#define RJ_LOG_GROUPS 0x3
#include "util/log.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <cstdlib>
#include <string>

namespace {

void emit_vm_cp_output() {
  util::Logger::vm("vm-variadic");
  util::Logger::vm([](auto &os) { os << "vm-lambda"; });
  util::Logger::cp("cp-variadic");
  util::Logger::cp([](auto &os) { os << "cp-lambda"; });
}

std::string capture_vm_cp_output() {
  testing::internal::CaptureStderr();
  emit_vm_cp_output();
  return testing::internal::GetCapturedStderr();
}

class LoggerRuntimeTest : public ::testing::Test {
protected:
  void SetUp() override {
    prev_level_ = util::Logger::runtime_level();
    prev_groups_ = util::Logger::runtime_groups();
  }

  void TearDown() override {
    util::Logger::set_runtime_level(prev_level_);
    util::Logger::set_runtime_groups(prev_groups_);
  }

  util::Logger::Level prev_level_ = util::Logger::Level::WARN;
  unsigned prev_groups_ = 0;
};

TEST_F(LoggerRuntimeTest, ParsesLogLevelsCaseInsensitively) {
  using Level = util::Logger::Level;
  EXPECT_EQ(util::Logger::parse_level(""), Level::WARN);
  EXPECT_EQ(util::Logger::parse_level("1"), Level::WARN);
  EXPECT_EQ(util::Logger::parse_level("quiet"), Level::QUIET);
  EXPECT_EQ(util::Logger::parse_level("QUIET"), Level::QUIET);
  EXPECT_EQ(util::Logger::parse_level("error"), Level::ERROR);
  EXPECT_EQ(util::Logger::parse_level("warn"), Level::WARN);
  EXPECT_EQ(util::Logger::parse_level("INFO"), Level::INFO);
  EXPECT_EQ(util::Logger::parse_level("  Debug  "), Level::DEBUG);
}

TEST_F(LoggerRuntimeTest, ParsesLogGroupMasks) {
  EXPECT_EQ(util::Logger::parse_groups(""), 0u);
  EXPECT_EQ(util::Logger::parse_groups("OFF"), 0u);
  EXPECT_EQ(util::Logger::parse_groups("0"), 0u);
  EXPECT_EQ(util::Logger::parse_groups("ALL"), util::Logger::kAllGroupsMask);
  EXPECT_EQ(util::Logger::parse_groups("VM"), (1u << util::Logger::GROUP_VM));
  EXPECT_EQ(util::Logger::parse_groups("CP"), (1u << util::Logger::GROUP_CP));
  EXPECT_EQ(util::Logger::parse_groups("VM, CP, DRIVER"), (1u << util::Logger::GROUP_VM) |
                                                              (1u << util::Logger::GROUP_CP) |
                                                              (1u << util::Logger::GROUP_DRIVER));
  EXPECT_EQ(util::Logger::parse_groups("dbt_hooks,Plugins"),
            (1u << util::Logger::GROUP_DBT_HOOKS) | (1u << util::Logger::GROUP_PLUGINS));
  EXPECT_EQ(util::Logger::parse_groups("vm,all"), util::Logger::kAllGroupsMask);
  EXPECT_EQ(util::Logger::parse_groups("bogus"), 0u);
  EXPECT_EQ(util::Logger::parse_groups("0x3"), 0x3u);
}

TEST_F(LoggerRuntimeTest, FiltersSeverityLevelsAtRuntime) {
  util::Logger::set_runtime_level(util::Logger::Level::QUIET);
  testing::internal::CaptureStderr();
  util::Logger::error("err");
  util::Logger::warn("wrn");
  util::Logger::info("inf");
  EXPECT_TRUE(testing::internal::GetCapturedStderr().empty());

  util::Logger::set_runtime_level(util::Logger::Level::WARN);
  testing::internal::CaptureStderr();
  util::Logger::error("err");
  util::Logger::warn("wrn");
  util::Logger::info("inf");
  const std::string warn_out = testing::internal::GetCapturedStderr();
  EXPECT_NE(warn_out.find("[rj error] err\n"), std::string::npos);
  EXPECT_NE(warn_out.find("[rj warn] wrn\n"), std::string::npos);
  EXPECT_EQ(warn_out.find("[rj info]"), std::string::npos);

  util::Logger::set_runtime_level(util::Logger::Level::INFO);
  testing::internal::CaptureStderr();
  util::Logger::info("inf");
  const std::string info_out = testing::internal::GetCapturedStderr();
  EXPECT_NE(info_out.find("[rj info] inf\n"), std::string::npos);
}

TEST_F(LoggerRuntimeTest, GroupHelpersSilentAtWarn) {
  util::Logger::set_runtime_level(util::Logger::Level::WARN);
  util::Logger::set_runtime_groups(util::Logger::kAllGroupsMask);
  EXPECT_EQ(capture_vm_cp_output(), "");
}

TEST_F(LoggerRuntimeTest, GroupHelpersSilentWhenRuntimeGroupsOff) {
  util::Logger::set_runtime_level(util::Logger::Level::INFO);
  util::Logger::set_runtime_groups(util::Logger::parse_groups("OFF"));
  EXPECT_EQ(capture_vm_cp_output(), "");
}

TEST_F(LoggerRuntimeTest, GroupHelpersPrintOnlySelectedGroup) {
  util::Logger::set_runtime_level(util::Logger::Level::INFO);
  util::Logger::set_runtime_groups(util::Logger::parse_groups("CP"));
  EXPECT_EQ(capture_vm_cp_output(), "[rj log CP] cp-variadic\n[rj log CP] cp-lambda\n");
}

TEST_F(LoggerRuntimeTest, RespectsCompileTimeUpperBoundForGroups) {
  util::Logger::set_runtime_level(util::Logger::Level::DEBUG);
  util::Logger::set_runtime_groups(util::Logger::kAllGroupsMask);
  EXPECT_TRUE(util::Logger::runtime_group_enabled(util::Logger::GROUP_VM));
  // DRIVER is not compiled in, so the runtime mask cannot enable it.
  EXPECT_FALSE(util::Logger::runtime_group_enabled(util::Logger::GROUP_DRIVER));
  testing::internal::CaptureStderr();
  util::Logger::driver("drv");
  util::Logger::driver([](auto &os) { os << "drv"; });
  EXPECT_EQ(testing::internal::GetCapturedStderr(), "");
}

// Logger reads RJ_LOG and RJ_LOG_GROUPS once per process, so this runs in a
// re-executed child where nothing has touched Logger before the env is set.
TEST(LoggerEnvTest, DocumentedEnvSelectsCpAndSuppressesVm) {
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  EXPECT_EXIT(
      {
        setenv("RJ_LOG", "info", 1);
        setenv("RJ_LOG_GROUPS", "CP", 1);
        emit_vm_cp_output();
        std::exit(0);
      },
      testing::ExitedWithCode(0),
      testing::AllOf(testing::HasSubstr("[rj log CP] cp-variadic\n"),
                     testing::HasSubstr("[rj log CP] cp-lambda\n"),
                     testing::Not(testing::HasSubstr("[rj log VM]"))));
}

// With neither variable set, compiled-in groups must stay quiet (default WARN).
TEST(LoggerEnvTest, UnsetEnvSuppressesGroupOutput) {
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  EXPECT_EXIT(
      {
        unsetenv("RJ_LOG");
        unsetenv("RJ_LOG_GROUPS");
        emit_vm_cp_output();
        std::exit(0);
      },
      testing::ExitedWithCode(0), testing::Not(testing::HasSubstr("[rj log")));
}

} // namespace
