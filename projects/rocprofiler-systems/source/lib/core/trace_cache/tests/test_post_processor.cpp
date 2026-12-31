// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "core/agent.hpp"
#include "core/trace_cache/data_types.hpp"
#include "core/trace_cache/metadata_registry.hpp"
#include "core/trace_cache/post_processor.hpp"

#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>
#include <memory>
#include <string>
#include <sys/types.h>
#include <unistd.h>
#include <vector>

// post_processor.cpp needs these symbols to link. They are defined in
// library/runtime.cpp, which the unit tests do not link. make_configs() does not call
// them.
namespace rocprofsys
{
bool
push_enable_sampling_on_child_threads(bool)
{
    return false;
}

bool
pop_enable_sampling_on_child_threads()
{
    return false;
}
}  // namespace rocprofsys

namespace
{
using rocprofsys::trace_cache::metadata_registry;
using rocprofsys::trace_cache::post_processor;
using rocprofsys::trace_cache::data::mapped_cache_files_t;

constexpr pid_t k_root_pid       = 100;
constexpr pid_t k_valid_pid      = 200;
constexpr pid_t k_unreadable_pid = 300;
}  // namespace

class post_processor_make_configs_test_interface : public ::testing::Test
{
protected:
    void SetUp() override
    {
        m_directory = std::filesystem::temp_directory_path() /
                      ("post_processor_test_" + std::to_string(::getpid()));
        std::filesystem::create_directories(m_directory);
    }

    void TearDown() override { std::filesystem::remove_all(m_directory); }

    [[nodiscard]] std::string path_of(const std::string& filename) const
    {
        return (m_directory / filename).string();
    }

private:
    std::filesystem::path m_directory;
};

TEST_F(post_processor_make_configs_test_interface, skips_process_with_unreadable_metadata)
{
    const auto        valid_metadata = path_of("valid.json");
    metadata_registry registry;
    registry.set_process({ .pid               = k_valid_pid,
                           .ppid              = k_root_pid,
                           .command           = "child",
                           .start_timeline_ns = 1,
                           .start_realtime_ns = 2 });
    const std::vector<std::shared_ptr<rocprofsys::agent>> no_agents;
    ASSERT_TRUE(registry.save_to_file(valid_metadata, no_agents));

    const auto truncated_metadata = path_of("truncated.json");
    std::ofstream{ truncated_metadata } << R"({"process": {"pid": 3)";

    // make_configs() does not open the storage files.
    const mapped_cache_files_t cache_files{
        { k_valid_pid, { .buff_storage = "unused.bin", .metadata = valid_metadata } },
        { k_unreadable_pid,
          { .buff_storage = "unused.bin", .metadata = truncated_metadata } },
    };

    const auto configs = post_processor::make_configs(cache_files, k_root_pid);

    ASSERT_EQ(configs.size(), 1U);
    EXPECT_EQ(configs.front()->_pid, k_valid_pid);
}
