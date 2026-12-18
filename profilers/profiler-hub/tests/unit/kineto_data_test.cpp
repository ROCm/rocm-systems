// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "kineto_fixture.hpp"

#include <gtest/gtest.h>
#include <zlib.h>

#include <cstdint>
#include <filesystem>
#include <string>

namespace
{

namespace fs = std::filesystem;
using namespace profiler_hub::test;

struct committed_file_t
{
    const char* name;
    uintmax_t   size;
};

constexpr committed_file_t committed_files[] = {
    { "g1_linear_relu.json.gz", 40004 },  { "cpu_only.json.gz", 2464 },
    { "event_sync.json.gz", 2877 },       { "event_sync_multi_stream.json.gz", 3481 },
    { "backward_thread.json", 4369 },     { "amd_trace.json.gz", 6785 },
    { "triton_example.json.gz", 2221 },   { "trace_compare_base.json.gz", 1594 },
    { "simple_add_trace.json.gz", 3040 }, { "simple_add_et.json.gz", 1724 },
    { "g2_resnet50.json.gz", 790029 },
};

constexpr uintmax_t committed_total = 858588;

// H-06
TEST(KinetoData, CommittedFilesMatchManifest)
{
    const fs::path dir = kineto_data_dir();
    ASSERT_FALSE(dir.empty()) << kineto_data_env << " is not set";
    const std::string manifest = read_binary(kineto_data(dir, "MANIFEST.md"));
    EXPECT_FALSE(manifest.empty()) << "MANIFEST.md is missing or empty";

    uintmax_t total = 0;
    for(const auto& file : committed_files)
    {
        const fs::path  path = kineto_data(dir, file.name);
        std::error_code ec;
        ASSERT_TRUE(fs::is_regular_file(path, ec)) << path;
        const uintmax_t size = fs::file_size(path, ec);
        EXPECT_EQ(size, file.size) << file.name;
        total += size;

        const std::string row =
            std::string{ "| `" } + file.name + "` | " + std::to_string(file.size) + " |";
        EXPECT_NE(manifest.find(row), std::string::npos)
            << "MANIFEST.md has no row '" << row << "'";
    }
    EXPECT_EQ(total, committed_total);
}

// H-10
TEST_F(KinetoFixture, SetUpFailsWithoutData)
{
    const std::string missing = kineto_data_guard(per_test_dir());
    EXPECT_FALSE(missing.empty());
    EXPECT_NE(missing.find("g1_linear_relu.json.gz"), std::string::npos) << missing;

    const std::string unset = kineto_data_guard(fs::path{});
    EXPECT_FALSE(unset.empty());
    EXPECT_NE(unset.find(kineto_data_env), std::string::npos) << unset;

    EXPECT_EQ(kineto_data_guard(kineto_data_dir()), std::string{});
}

// H-11
TEST_F(KinetoFixture, GzipHelpers)
{
    const fs::path single = write_gz(per_test_dir(), "single.gz", "abc");
    gzFile         file   = gzopen(single.string().c_str(), "rb");
    ASSERT_NE(file, nullptr);
    char buffer[16] = {};
    EXPECT_EQ(gzread(file, buffer, sizeof(buffer)), 3);
    EXPECT_EQ(std::string(buffer, 3), "abc");
    gzclose(file);

    const fs::path multi = write_gz_members(per_test_dir(), "multi.gz", { "abc", "def" });
    file                 = gzopen(multi.string().c_str(), "rb");
    ASSERT_NE(file, nullptr);
    char joined[16] = {};
    EXPECT_EQ(gzread(file, joined, sizeof(joined)), 6);
    EXPECT_EQ(std::string(joined, 6), "abcdef");
    gzclose(file);

    EXPECT_EQ(read_gz(single), "abc");
    EXPECT_EQ(read_gz(multi), "abcdef");
}

// Two cases that each run this check see the other one's directory: the first to run
// records its path, the second finds it different and already removed.
fs::path&
previous_dir()
{
    static fs::path path;
    return path;
}

void
check_dir_pair(const fs::path& dir)
{
    EXPECT_TRUE(fs::is_directory(dir)) << dir;
    const fs::path previous = previous_dir();
    if(!previous.empty() && previous != dir)
    {
        EXPECT_FALSE(fs::exists(previous)) << previous << " outlived its test";
    }
    previous_dir() = dir;
}

// H-12
TEST_F(KinetoFixture, PerTestDirsDiffer)
{
    check_dir_pair(per_test_dir());
    const std::string leaf = per_test_dir().filename().string();
    EXPECT_NE(leaf.find("PerTestDirsDiffer"), std::string::npos) << leaf;
}

// H-12, second case of the pair
TEST_F(KinetoFixture, PerTestDirsDifferPeer)
{
    check_dir_pair(per_test_dir());
    const std::string leaf = per_test_dir().filename().string();
    EXPECT_NE(leaf.find("PerTestDirsDifferPeer"), std::string::npos) << leaf;
}

}  // namespace
