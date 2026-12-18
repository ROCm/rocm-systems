// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "kineto_fixture.hpp"
#include "profiler-hub/cpp/reader_types.hpp"
#include "trace_fixtures.hpp"
#include "trace_trim.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <filesystem>
#include <string>
#include <vector>

namespace
{

using namespace profiler_hub;

void
make_rocpd_v3(const std::filesystem::path& path)
{
    test::write_thread_track_with_two_regions(path.string());
}

std::vector<std::string>
entry_names(const std::filesystem::path& dir)
{
    std::vector<std::string> names;
    for(const auto& entry : std::filesystem::directory_iterator{ dir })
    {
        names.push_back(entry.path().filename().string());
    }
    std::sort(names.begin(), names.end());
    return names;
}

// TTX-01: the output path is a directory that already holds a file. The trim cannot
// replace it, reports the file as invalid, and leaves the directory, its file and the
// input as they were.
TEST(TraceTrim, OutputIsNonEmptyDirectory)
{
    const test::scoped_test_dir dir;
    const auto                  input = dir.path() / "input.db";
    make_rocpd_v3(input);

    const auto output = dir.path() / "output";
    test::write_text(output, "keep.txt", "keep this file");
    const auto kept           = output / "keep.txt";
    const auto entries_before = entry_names(output);
    const auto bytes_before   = test::read_binary(kept);
    const auto input_before   = test::read_binary(input);
    ASSERT_EQ(entries_before.size(), 1U);
    ASSERT_FALSE(input_before.empty());

    const ph_result_t status = trim_trace_file(input.string(),
                                               output.string(),
                                               reader_types::trace_schema_t::rocpd,
                                               version_t{ 3, 0, 1 },
                                               1000,
                                               2000,
                                               nullptr);

    EXPECT_EQ(status, PH_RESULT_INVALID_FILE);
    EXPECT_TRUE(std::filesystem::is_directory(output));
    EXPECT_EQ(entry_names(output), entries_before);
    EXPECT_EQ(test::read_binary(kept), bytes_before);
    EXPECT_FALSE(std::filesystem::exists(output.string() + ".partial"))
        << "the partial file is removed";
    EXPECT_EQ(test::read_binary(input), input_before);
}

}  // namespace
