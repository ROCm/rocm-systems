// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "core/agent.hpp"
#include "core/trace_cache/metadata_registry.hpp"

#include <cstddef>
#include <cstdint>
#include <gtest/gtest.h>
#include <optional>
#include <rocprofiler-sdk/callback_tracing.h>
#include <string>
#include <string_view>
#include <utility>

namespace rocprofsys::trace_cache
{

namespace
{
constexpr std::size_t   k_second_thread_id = 7;
constexpr std::size_t   k_thread_id        = 42;
constexpr std::uint64_t k_code_object_id   = 7;
constexpr std::uint64_t k_kernel_symbol_id = 9;
constexpr std::uint64_t k_missing_counter  = 9;

info::pmc
nic_row(std::size_t agent_type_index, std::uint64_t counter_id, std::string symbol)
{
    info::pmc row{};
    row.type             = agent_type::nic;
    row.agent_type_index = agent_type_index;
    row.event_code       = counter_id;
    row.symbol           = std::move(symbol);
    return row;
}

std::size_t
occurrences(std::string_view text, std::string_view needle)
{
    std::size_t count = 0;
    for(auto pos = text.find(needle); pos != std::string_view::npos;
        pos      = text.find(needle, pos + needle.size()))
    {
        ++count;
    }
    return count;
}
}  // namespace

TEST(metadata_registry_test, ensure_track_keeps_first_registration)
{
    metadata_registry registry;

    registry.ensure_track("track", std::nullopt);
    registry.ensure_track("track", k_second_thread_id, "{\"second\":1}");

    auto const tracks = registry.get_track_info_list();
    ASSERT_EQ(tracks.size(), 1U);
    EXPECT_EQ(tracks.front().track_name, "track");
    EXPECT_FALSE(tracks.front().thread_id.has_value());
    EXPECT_EQ(tracks.front().extdata, "{}");
}

TEST(metadata_registry_test, ensure_thread_builds_only_when_unknown)
{
    metadata_registry registry;
    int               builds = 0;
    auto const        make   = [&builds] {
        ++builds;
        return info::thread{ .parent_process_id = 1,
                                      .process_id        = 2,
                                      .thread_id         = k_thread_id,
                                      .start             = 0,
                                      .end               = 0,
                                      .extdata           = "{}" };
    };

    registry.ensure_thread(k_thread_id, make);
    registry.ensure_thread(k_thread_id, make);

    EXPECT_EQ(builds, 1);
    EXPECT_EQ(registry.get_thread_info_list().size(), 1U);
}

TEST(metadata_registry_test, add_queue_stream_string_ignore_duplicates)
{
    metadata_registry registry;
    registry.add_queue(1);
    registry.add_queue(1);
    registry.add_stream(2);
    registry.add_stream(2);
    registry.add_string("name");
    registry.add_string(std::string_view{ "name" });
    registry.add_string("other");

    EXPECT_EQ(registry.get_queue_list().size(), 1U);
    EXPECT_EQ(registry.get_stream_list().size(), 1U);
    EXPECT_EQ(registry.get_string_list().size(), 2U);
}

TEST(metadata_registry_test, add_pmc_code_object_kernel_symbol_ignore_duplicates)
{
    metadata_registry registry;
    info::pmc         pmc{};
    pmc.name = "counter";
    registry.add_pmc_info(pmc);
    registry.add_pmc_info(pmc);

    rocprofiler_callback_tracing_code_object_load_data_t code_object{};
    code_object.code_object_id = k_code_object_id;
    registry.add_code_object(code_object);
    registry.add_code_object(code_object);

    rocprofiler_callback_tracing_code_object_kernel_symbol_register_data_t symbol{};
    symbol.kernel_id = k_kernel_symbol_id;
    registry.add_kernel_symbol(symbol);
    registry.add_kernel_symbol(symbol);

    EXPECT_EQ(registry.get_pmc_info_list().size(), 1U);
    EXPECT_EQ(registry.get_code_object_list().size(), 1U);
    EXPECT_EQ(registry.get_kernel_symbol_list().size(), 1U);
}

TEST(nic_pmc_index_test, finds_a_counter_on_its_own_nic)
{
    nic_pmc_index index{ { nic_row(0, 0, "eth0 tx_bytes"), nic_row(0, 1, "eth0 rx_bytes"),
                           nic_row(1, 0, "eth1 tx_bytes") } };

    const auto* second_nic_counter = index.find(1, 0);
    ASSERT_NE(second_nic_counter, nullptr);
    EXPECT_EQ(second_nic_counter->symbol, "eth1 tx_bytes");

    const auto* second_counter = index.find(0, 1);
    ASSERT_NE(second_counter, nullptr);
    EXPECT_EQ(second_counter->symbol, "eth0 rx_bytes");
}

TEST(nic_pmc_index_test, ignores_rows_of_other_agent_types)
{
    auto gpu_row = nic_row(0, 0, "gpu counter");
    gpu_row.type = agent_type::gpu;
    nic_pmc_index index{ { gpu_row } };

    testing::internal::CaptureStdout();
    EXPECT_EQ(index.find(0, 0), nullptr);
    const auto output = testing::internal::GetCapturedStdout();

    EXPECT_EQ(occurrences(output, "no pmc_info for NIC agent 0, counter id 0"), 1U)
        << output;
}

TEST(nic_pmc_index_test, logs_one_error_per_missing_counter)
{
    nic_pmc_index index{ { nic_row(0, 0, "eth0 tx_bytes") } };

    testing::internal::CaptureStdout();
    EXPECT_EQ(index.find(0, k_missing_counter), nullptr);
    EXPECT_EQ(index.find(0, k_missing_counter), nullptr);
    EXPECT_EQ(index.find(1, 0), nullptr);
    const auto output = testing::internal::GetCapturedStdout();

    EXPECT_EQ(occurrences(output, "no pmc_info for NIC agent 0, counter id 9"), 1U)
        << output;
    EXPECT_EQ(occurrences(output, "no pmc_info for NIC agent 1, counter id 0"), 1U)
        << output;
}

}  // namespace rocprofsys::trace_cache
