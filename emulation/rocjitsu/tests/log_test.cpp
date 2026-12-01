// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "util/log.h"

#include <gtest/gtest.h>

#include <string>

namespace {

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
  EXPECT_EQ(util::Logger::parse_groups("VM"),
            (1u << util::Logger::GROUP_VM));
  EXPECT_EQ(util::Logger::parse_groups("CP"),
            (1u << util::Logger::GROUP_CP));
  EXPECT_EQ(util::Logger::parse_groups("VM, CP, DRIVER"),
            (1u << util::Logger::GROUP_VM) | (1u << util::Logger::GROUP_CP) |
                (1u << util::Logger::GROUP_DRIVER));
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

TEST_F(LoggerRuntimeTest, RespectsCompileTimeUpperBoundForGroups) {
  util::Logger::set_runtime_level(util::Logger::Level::DEBUG);
  util::Logger::set_runtime_groups(util::Logger::kAllGroupsMask);
  if constexpr ((util::Logger::groups & (1u << util::Logger::GROUP_VM)) == 0) {
    EXPECT_FALSE(util::Logger::runtime_group_enabled(util::Logger::GROUP_VM));
  } else {
    EXPECT_TRUE(util::Logger::runtime_group_enabled(util::Logger::GROUP_VM));
  }
}

} // namespace
