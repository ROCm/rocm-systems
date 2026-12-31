// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "json_serializers.hpp"

#include <gtest/gtest.h>

#include <string>

namespace
{

using namespace profiler_hub;

TEST(json_serializer_test, deserialize_call_stack_empty_json)
{
    auto result = json_serializers::deserialize_call_stack("{}");
    ASSERT_TRUE(result.empty());
}

TEST(json_serializer_test, deserialize_call_stack_empty_string)
{
    auto result = json_serializers::deserialize_call_stack("");
    ASSERT_TRUE(result.empty());
}

TEST(json_serializer_test, deserialize_call_stack_malformed_json)
{
    auto result = json_serializers::deserialize_call_stack("not json");
    ASSERT_TRUE(result.empty());
}

TEST(json_serializer_test, deserialize_call_stack_single_frame)
{
    const std::string json =
        R"({"frames":[{"address_range":{"address_base":4096,"address_high":8192,)"
        R"("address_low":4096},"program_counter":{"filename":"/path/to/main.cpp",)"
        R"("function":"main","line_number":42}}]})";
    const auto deserialized = json_serializers::deserialize_call_stack(json);

    ASSERT_EQ(deserialized.size(), 1);
    ASSERT_TRUE(deserialized[0].program_counter.has_value());
    EXPECT_EQ(deserialized[0].program_counter->function, "main");
    EXPECT_EQ(deserialized[0].program_counter->filename, "/path/to/main.cpp");
    ASSERT_TRUE(deserialized[0].program_counter->line_number.has_value());
    EXPECT_EQ(deserialized[0].program_counter->line_number.value(), 42);

    ASSERT_TRUE(deserialized[0].address_range.has_value());
    EXPECT_EQ(deserialized[0].address_range->address_base, 0x1000);
    EXPECT_EQ(deserialized[0].address_range->address_low, 0x1000);
    EXPECT_EQ(deserialized[0].address_range->address_high, 0x2000);
}

TEST(json_serializer_test, deserialize_call_stack_multiple_frames)
{
    const std::string json =
        R"({"frames":[{"program_counter":{"function":"func_0","line_number":0}},)"
        R"({"program_counter":{"function":"func_1","line_number":10}},)"
        R"({"program_counter":{"function":"func_2","line_number":20}}]})";
    const auto deserialized = json_serializers::deserialize_call_stack(json);

    ASSERT_EQ(deserialized.size(), 3);
    EXPECT_EQ(deserialized[0].program_counter->function, "func_0");
    EXPECT_EQ(deserialized[1].program_counter->function, "func_1");
    EXPECT_EQ(deserialized[2].program_counter->function, "func_2");
}

TEST(json_serializer_test, deserialize_source_context_empty_json)
{
    auto result = json_serializers::deserialize_source_context("{}");
    ASSERT_TRUE(result.empty());
}

TEST(json_serializer_test, deserialize_source_context_empty_string)
{
    auto result = json_serializers::deserialize_source_context("");
    ASSERT_TRUE(result.empty());
}

TEST(json_serializer_test, deserialize_source_context_with_source_code)
{
    const std::string json =
        R"({"entries":[{"program_counter":{"filename":"/path/to/source.cpp",)"
        R"("function":"test_func","line_number":10},)"
        R"("source_code":{"assembly_instruction_lines":["mov rax, rbx","ret"],)"
        R"("filename":"/path/to/source.cpp",)"
        R"("source_code_lines":["line 10 content","line 11 content"],)"
        R"("starting_line_number":10}}]})";
    const auto deserialized = json_serializers::deserialize_source_context(json);

    ASSERT_EQ(deserialized.size(), 1);

    ASSERT_TRUE(deserialized[0].source_code.has_value());
    ASSERT_TRUE(deserialized[0].source_code->filename.has_value());
    EXPECT_EQ(deserialized[0].source_code->filename.value(), "/path/to/source.cpp");
    ASSERT_TRUE(deserialized[0].source_code->starting_line_number.has_value());
    EXPECT_EQ(deserialized[0].source_code->starting_line_number.value(), 10);
    ASSERT_EQ(deserialized[0].source_code->source_code_lines.size(), 2);
    EXPECT_EQ(deserialized[0].source_code->source_code_lines[0], "line 10 content");
    ASSERT_EQ(deserialized[0].source_code->assembly_instruction_lines.size(), 2);
    EXPECT_EQ(deserialized[0].source_code->assembly_instruction_lines[0], "mov rax, rbx");

    ASSERT_TRUE(deserialized[0].program_counter.has_value());
    EXPECT_EQ(deserialized[0].program_counter->function, "test_func");
}

}  // namespace
