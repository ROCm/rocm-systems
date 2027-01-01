// Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT

#include "agent_utils.h"

#include <gtest/gtest.h>

#include <cstdint>
#include <string>
#include <vector>

using namespace amd::debug_agent;

/* The bytes are stored least significant first, and hex_string prints the
   most significant byte first.  */
TEST (AgentUtilsTest, HexStringReversesBytes)
{
  EXPECT_EQ (hex_string (std::vector<uint8_t>{ 0x01, 0xab }), "ab01");
}

/* A parameter without '=' is kept with an empty value, and empty parameters
   from a leading, trailing or doubled '&' are ignored.  */
TEST (AgentUtilsTest, ParseUriParamWithoutValue)
{
  using params_t = std::unordered_map<std::string, std::string>;

  const params_t flag_and_value = { { "flag", "" }, { "k", "v" } };
  EXPECT_EQ (parse_code_object_uri ("file:///a#flag&k=v").params,
             flag_and_value);

  const params_t flag_only = { { "flag", "" } };
  EXPECT_EQ (parse_code_object_uri ("file:///a#flag").params, flag_only);

  const params_t value_only = { { "k", "v" } };
  EXPECT_EQ (parse_code_object_uri ("file:///a#&k=v&").params, value_only);

  const params_t two_values = { { "k", "v" }, { "j", "w" } };
  EXPECT_EQ (parse_code_object_uri ("file:///a#k=v&&j=w").params, two_values);

  EXPECT_TRUE (parse_code_object_uri ("file:///a#").params.empty ());
}

/* A file:// URI has protocol "file" and the decoded path after "://".  */
TEST (AgentUtilsTest, ParseFileUri)
{
  parsed_uri_t uri = parse_code_object_uri ("file:///tmp/a.out");
  EXPECT_EQ (uri.protocol, "file");
  EXPECT_EQ (uri.decoded_path, "/tmp/a.out");
}
