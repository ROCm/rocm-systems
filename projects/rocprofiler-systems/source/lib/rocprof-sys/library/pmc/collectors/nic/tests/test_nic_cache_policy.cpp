// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "core/agent.hpp"
#include "core/categories.hpp"
#include "core/trace_cache/cacheable.hpp"
#include "core/trace_cache/metadata_registry.hpp"
#include "library/pmc/collectors/nic/cache_policy.hpp"
#include "library/pmc/collectors/nic/counter_selection.hpp"
#include "library/pmc/collectors/nic/sample.hpp"
#include "library/pmc/collectors/nic/types.hpp"

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <nlohmann/json_fwd.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

using ::testing::AllOf;
using ::testing::ElementsAre;
using ::testing::Field;
using ::testing::StrictMock;

namespace rocprofsys::pmc::collectors::nic::testing
{
namespace
{
using trace_cache::metadata_registry;

struct gmock_sample_store
{
    MOCK_METHOD(void, store, (const port_sample& sample));
};

std::unique_ptr<metadata_registry>              g_registry;
std::unique_ptr<StrictMock<gmock_sample_store>> g_sample_store;

struct test_sink
{
    static metadata_registry& metadata() { return *g_registry; }

    static void store(const port_sample& sample) { g_sample_store->store(sample); }
};

using policy = basic_cache_policy<test_sink>;

constexpr std::size_t   k_agent_index = 2;
constexpr std::uint64_t k_timestamp   = 1000;
constexpr std::uint64_t k_value       = 42;

const rdma_port k_port{ .index       = 1,
                        .rdma_device = "rocep86s0",
                        .port_number = 1,
                        .netdev      = "enp86s0np0" };

MATCHER_P2(is_counter_value, counter_id, value, "")
{
    return arg.counter_id == static_cast<std::uint64_t>(counter_id) &&
           arg.value == static_cast<std::uint64_t>(value);
}

class nic_cache_policy_test_interface : public ::testing::Test
{
protected:
    void SetUp() override
    {
        g_registry     = std::make_unique<metadata_registry>();
        g_sample_store = std::make_unique<StrictMock<gmock_sample_store>>();
    }

    void TearDown() override
    {
        g_sample_store.reset();
        g_registry.reset();
    }

    // The row registered under @p name, which must exist.
    static trace_cache::info::pmc pmc_row(const std::string& name)
    {
        const auto rows  = g_registry->get_pmc_info_list();
        const auto found = std::ranges::find(rows, name, &trace_cache::info::pmc::name);
        if(found == rows.end())
        {
            throw std::runtime_error("no pmc_info row named " + name);
        }
        return *found;
    }
};

}  // namespace

TEST_F(nic_cache_policy_test_interface,
       initialize_pmc_metadata_registers_a_row_per_counter)
{
    const auto counters = std::to_array<counter>({
        { .id = 0, .name = "tx_bytes", .port = k_port },
        { .id = 1, .name = "rx_pkts", .port = k_port },
    });

    policy::initialize_pmc_metadata(k_agent_index, counters);

    ASSERT_EQ(g_registry->get_pmc_info_list().size(), 2U);
    const auto bytes = pmc_row("tx_bytes[port=1]");
    EXPECT_EQ(bytes.type, agent_type::nic);
    EXPECT_EQ(bytes.agent_type_index, k_agent_index);
    EXPECT_EQ(bytes.target_arch, "NIC");
    EXPECT_EQ(bytes.event_code, 0U);
    EXPECT_EQ(bytes.symbol, "enp86s0np0 tx_bytes");
    EXPECT_EQ(bytes.description, "RDMA port hardware counter");
    EXPECT_EQ(bytes.units, "bytes");
    EXPECT_EQ(bytes.value_type, trace_cache::k_absolute);
    EXPECT_EQ(nlohmann::json::parse(bytes.extdata),
              (nlohmann::json{ { "rdma_dev", "rocep86s0" },
                               { "rdma_port", 1 },
                               { "netdev", "enp86s0np0" } }));

    const auto packets = pmc_row("rx_pkts[port=1]");
    EXPECT_EQ(packets.event_code, 1U);
    EXPECT_EQ(packets.symbol, "enp86s0np0 rx_pkts");
    EXPECT_EQ(packets.units, "count");
}

TEST_F(nic_cache_policy_test_interface,
       initialize_pmc_metadata_registers_a_track_per_counter)
{
    const auto counters = std::to_array<counter>({
        { .id = 0, .name = "tx_bytes", .port = k_port },
        { .id = 1, .name = "rx_pkts", .port = k_port },
    });

    policy::initialize_pmc_metadata(k_agent_index, counters);

    const auto tracks = g_registry->get_track_info_list();
    EXPECT_THAT(tracks, ElementsAre(AllOf(Field(&trace_cache::info::track::track_name,
                                                "NIC [2] enp86s0np0 rx_pkts (S)"),
                                          Field(&trace_cache::info::track::thread_id,
                                                std::optional<std::size_t>{})),
                                    AllOf(Field(&trace_cache::info::track::track_name,
                                                "NIC [2] enp86s0np0 tx_bytes (S)"),
                                          Field(&trace_cache::info::track::thread_id,
                                                std::optional<std::size_t>{}))));
}

TEST_F(nic_cache_policy_test_interface,
       initialize_category_metadata_registers_the_category)
{
    policy::initialize_category_metadata();

    EXPECT_THAT(
        g_registry->get_string_list(),
        ElementsAre(std::string_view{ trait::name<category::amd_smi_nic>::value }));
}

TEST_F(nic_cache_policy_test_interface, store_sample_stores_only_samples_with_entries)
{
    // The second port's read failed, so its sample has no entries.
    const std::vector<port_sample> samples{
        { .device_id = k_agent_index,
          .timestamp = k_timestamp,
          .entries   = { { .counter_id = 0, .value = k_value } } },
        { .device_id = k_agent_index, .timestamp = k_timestamp + 1, .entries = {} },
    };
    EXPECT_CALL(*g_sample_store,
                store(AllOf(Field(&port_sample::device_id, k_agent_index),
                            Field(&port_sample::timestamp, k_timestamp),
                            Field(&port_sample::entries,
                                  ElementsAre(is_counter_value(0, k_value))))))
        .Times(1);

    policy::store_sample(0, "enp86s0np0", counter_selection{}, counter_selection{},
                         samples, 0);
}

TEST_F(nic_cache_policy_test_interface, store_sample_stores_nothing_while_paused)
{
    // StrictMock: a store fails the test. A paused collector passes no sample.
    policy::store_sample(0, "enp86s0np0", counter_selection{}, counter_selection{}, {},
                         0);
}

TEST(nic_track_key, same_counter_on_two_nics_has_two_keys)
{
    // Both NICs number their counters from 0, so the agent must be part of the key.
    EXPECT_NE(track_key(0, 3), track_key(1, 3));
}

TEST(nic_track_key, two_counters_of_one_nic_have_two_keys)
{
    EXPECT_NE(track_key(1, 3), track_key(1, 4));
}

TEST(nic_track_key, key_packs_agent_above_the_low_16_bits_of_the_counter_id)
{
    EXPECT_EQ(track_key(2, 5), (2U << 16U) | 5U);
    EXPECT_EQ(track_key(0, 0xFFFFU), 0xFFFFU);
}

}  // namespace rocprofsys::pmc::collectors::nic::testing
