// Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT

#include "agent_config.h"

#include <gtest/gtest.h>

#include <variant>

using namespace amd::debug_agent;

/* The usage text documents -e and the actual default log level.  */
TEST (AgentConfigTest, PrintUsageDocumentsPreciseAluAndDefaultLevel)
{
  testing::internal::CaptureStderr ();
  print_usage ();
  const std::string out = testing::internal::GetCapturedStderr ();

  EXPECT_NE (out.find ("-e, --precise-alu-exceptions"), std::string::npos);
  EXPECT_NE (out.find ("The default log level is 'warning'."),
             std::string::npos);
  EXPECT_EQ (out.find ("obects"), std::string::npos);
}

/* -h only sets help_requested and stops parsing; printing the usage and
   exiting are left to the caller.  */
TEST (AgentConfigTest, HelpRequested)
{
  auto result = parse_debug_agent_options ("-h");
  ASSERT_TRUE (std::holds_alternative<debug_agent_options_t> (result));
  EXPECT_TRUE (std::get<debug_agent_options_t> (result).help_requested);
}
