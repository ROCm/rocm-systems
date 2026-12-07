// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "core/agent.hpp"
#include "core/agent_manager.hpp"
#include "library/pmc/collectors/nic/device.hpp"
#include "library/pmc/collectors/nic/nic_traits.hpp"
#include "library/pmc/collectors/nic/types.hpp"
#include "library/pmc/common/types.hpp"
#include "mock_nic_backend.hpp"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

using ::rocprofsys::agent;
using ::rocprofsys::agent_manager;
using ::rocprofsys::pmc::device_selection_mode;
using ::rocprofsys::pmc::nic_device_filter;

using namespace rocprofsys::pmc::collectors::nic;
using ::testing::ElementsAre;
using ::testing::Return;
using ::testing::StrictMock;

using mock_backend = StrictMock<rocprofsys::backends::amd_smi::testing::mock_nic_backend>;
using test_device_t = device<mock_backend>;

namespace rocprofsys::pmc::collectors::nic::testing
{

// AMD SMI's enumeration index, which the device carries but no agent field holds.
constexpr size_t k_smi_index_1   = 1;
constexpr size_t k_smi_index_2   = 2;
constexpr size_t k_smi_index_5   = 5;
constexpr size_t k_smi_index_7   = 7;
constexpr size_t k_smi_index_9   = 9;
constexpr size_t k_smi_index_100 = 100;
constexpr size_t k_smi_index_101 = 101;
constexpr size_t k_smi_index_102 = 102;
constexpr size_t k_smi_index_110 = 110;
constexpr size_t k_smi_index_111 = 111;
constexpr size_t k_smi_index_112 = 112;
constexpr size_t k_smi_index_120 = 120;
constexpr size_t k_smi_index_130 = 130;
constexpr size_t k_smi_index_131 = 131;

constexpr auto k_rdma_stats = std::to_array<stat_view>({
    { .name = "rx_rdma_ucast_bytes", .value = 0 },
});

// The PCI device id two Thor cards in one host would both report.
constexpr std::uint16_t k_pci_device_id = 0x1760;

// What a test NIC reports before discovery.
struct nic_identity
{
    std::string   port_name;
    std::string   vendor_name;
    std::uint16_t device_id = k_pci_device_id;
    pci_address   address;
};

// Records the agent type index each NIC's PMC metadata is registered under.
struct stub_cache
{
    inline static std::vector<size_t> agent_type_indices{};

    static void initialize_pmc_metadata(size_t agent_type_index,
                                        const std::string& /*nic_name*/)
    {
        agent_type_indices.push_back(agent_type_index);
    }
};

struct stub_settings
{
    inline static nic_device_filter filter{};

    static void reset()
    {
        filter      = nic_device_filter{};
        filter.mode = device_selection_mode::all;
        filter.names.clear();
    }

    static nic_device_filter get_nic_device_filter() { return filter; }
};

struct stub_provider
{
    std::vector<std::shared_ptr<test_device_t>> devices;

    template <typename Device>
    std::vector<std::shared_ptr<Device>> get_nic_devices()
    {
        static_assert(std::is_same_v<Device, test_device_t>,
                      "stub_provider only serves the device type under test");
        return devices;
    }
};

using traits_t = nic_traits<stub_provider, test_device_t>;

class nic_traits_register_agents_test_interface : public ::testing::Test
{
protected:
    void SetUp() override
    {
        stub_settings::reset();
        stub_cache::agent_type_indices.clear();
    }

    // Every test NIC gets its own PCI address, so it never matches an agent that an
    // earlier test left in the process-wide agent manager.
    static pci_address unique_pci_address()
    {
        static std::uint32_t s_location_id = 0;
        return pci_address{ .domain = 0, .location_id = ++s_location_id };
    }

    static size_t nic_agent_count()
    {
        return ::rocprofsys::get_agent_manager_instance()
            .get_agents_by_type(agent_type::nic)
            .size();
    }

    // Two NICs of the same model share a PCI device id, so a NIC is counted by the
    // netdev that names it.
    static size_t nic_agent_count_named(std::string_view netdev)
    {
        const auto& agents =
            ::rocprofsys::get_agent_manager_instance().get_agents_by_type(
                agent_type::nic);
        return static_cast<size_t>(std::ranges::count_if(
            agents, [&](const auto& agent_ptr) { return agent_ptr->name == netdev; }));
    }

    // The netdev fills every field that would otherwise hold a product name.
    static void expect_nic_agent_fields(const agent& agent, std::string_view netdev,
                                        size_t expected_type_index)
    {
        EXPECT_EQ(agent.name, netdev);
        EXPECT_EQ(agent.model_name, netdev);
        EXPECT_EQ(agent.product_name, netdev);
        EXPECT_EQ(agent.device_id, k_pci_device_id);
        EXPECT_EQ(agent.device_type_index, expected_type_index);
    }

    // Construction reads each of these exactly once.
    static void expect_nic_identity(mock_backend& backend, const nic_identity& nic)
    {
        EXPECT_CALL(backend, get_nic_asic_info())
            .Times(1)
            .WillOnce(Return(
                asic_info{ .vendor_name = nic.vendor_name, .device_id = nic.device_id }));

        EXPECT_CALL(backend, get_nic_port_info())
            .Times(1)
            .WillOnce(Return(port_info{ .device_name = nic.port_name }));

        EXPECT_CALL(backend, get_nic_pci_address())
            .Times(1)
            .WillOnce(Return(nic.address));
    }

    static void expect_supported_nic_backend(mock_backend&       backend,
                                             const nic_identity& nic)
    {
        expect_nic_identity(backend, nic);

        EXPECT_CALL(backend, get_nic_rdma_info())
            .Times(1)
            .WillOnce(
                Return(rdma_info{ .ports = { { .index       = 0,
                                               .rdma_device = "rdma_" + nic.port_name,
                                               .port_number = 1,
                                               .netdev      = nic.port_name } } }));

        EXPECT_CALL(backend, read_nic_rdma_port_statistics(0))
            .Times(1)
            .WillOnce(Return(std::span<const stat_view>{ k_rdma_stats }));
    }

    static void expect_unsupported_nic_backend(mock_backend&      backend,
                                               const std::string& port_name)
    {
        expect_nic_identity(backend, { .port_name   = port_name,
                                       .vendor_name = "AMD",
                                       .address     = unique_pci_address() });

        EXPECT_CALL(backend, get_nic_rdma_info()).Times(1).WillOnce(Return(rdma_info{}));
    }

    // A NIC that is never discovered: StrictMock fails the test on any RDMA read.
    static std::shared_ptr<test_device_t> make_undiscovered_nic_device(
        size_t hardware_index, const std::string& port_name)
    {
        auto backend = std::make_shared<mock_backend>();
        expect_nic_identity(*backend, { .port_name   = port_name,
                                        .vendor_name = "AMD",
                                        .address     = unique_pci_address() });
        return std::make_shared<test_device_t>(backend, hardware_index);
    }

    std::shared_ptr<test_device_t> make_nic_device(
        size_t hardware_index, const std::string& port_name,
        const std::string& vendor_name = "AMD",
        const pci_address& address     = unique_pci_address())
    {
        auto backend = std::make_shared<mock_backend>();
        expect_supported_nic_backend(
            *backend,
            { .port_name = port_name, .vendor_name = vendor_name, .address = address });
        return std::make_shared<test_device_t>(backend, hardware_index);
    }

    std::shared_ptr<test_device_t> make_unsupported_nic_device(
        size_t hardware_index, const std::string& port_name)
    {
        auto backend = std::make_shared<mock_backend>();
        expect_unsupported_nic_backend(*backend, port_name);
        return std::make_shared<test_device_t>(backend, hardware_index);
    }

    static std::shared_ptr<stub_provider> make_provider(
        std::vector<std::shared_ptr<test_device_t>> devices)
    {
        auto provider     = std::make_shared<stub_provider>();
        provider->devices = std::move(devices);
        return provider;
    }

    static std::vector<traits_t::device_entry> enumerate_nics(
        const std::shared_ptr<stub_provider>& provider)
    {
        return traits_t::enumerate_devices<stub_settings>(provider);
    }

    static std::set<size_t> entry_indices(
        const std::vector<traits_t::device_entry>& entries)
    {
        std::set<size_t> indices;
        for(const auto& entry : entries)
        {
            indices.insert(entry.device->get_index());
        }
        return indices;
    }
};

TEST_F(nic_traits_register_agents_test_interface, each_nic_gets_an_agent_named_by_netdev)
{
    const auto nic_before = nic_agent_count();

    auto       provider = make_provider({
        make_nic_device(k_smi_index_2, "rdma2"),
        make_nic_device(k_smi_index_5, "rdma5"),
    });
    const auto entries  = enumerate_nics(provider);
    ASSERT_EQ(entries.size(), 2U);
    EXPECT_EQ(entry_indices(entries), (std::set<size_t>{ k_smi_index_2, k_smi_index_5 }));

    EXPECT_EQ(nic_agent_count(), nic_before + 2);
    EXPECT_EQ(nic_agent_count_named("rdma2"), 1U);
    EXPECT_EQ(nic_agent_count_named("rdma5"), 1U);
}

TEST_F(nic_traits_register_agents_test_interface,
       sampling_disabled_does_not_register_agents)
{
    const auto nic_before      = nic_agent_count();
    stub_settings::filter.mode = device_selection_mode::none;

    auto       provider = make_provider({ make_undiscovered_nic_device(0, "rdma0") });
    const auto entries  = enumerate_nics(provider);

    EXPECT_TRUE(entries.empty());
    EXPECT_EQ(nic_agent_count(), nic_before);
}

TEST_F(nic_traits_register_agents_test_interface, empty_discovery_registers_no_agents)
{
    const auto nic_before = nic_agent_count();

    const auto entries = enumerate_nics(make_provider({}));

    EXPECT_TRUE(entries.empty());
    EXPECT_EQ(nic_agent_count(), nic_before);
}

TEST_F(nic_traits_register_agents_test_interface,
       specific_filter_registers_only_matching_port_name)
{
    const auto nic_before      = nic_agent_count();
    const auto rdma0_before    = nic_agent_count_named("rdma0");
    const auto rdma1_before    = nic_agent_count_named("rdma1");
    stub_settings::filter.mode = device_selection_mode::specific;
    stub_settings::filter.names.insert("rdma1");

    auto       provider = make_provider({
        make_undiscovered_nic_device(k_smi_index_2, "rdma0"),
        make_nic_device(k_smi_index_5, "rdma1"),
    });
    const auto entries  = enumerate_nics(provider);

    ASSERT_EQ(entries.size(), 1U);
    EXPECT_EQ(entry_indices(entries), (std::set<size_t>{ k_smi_index_5 }));
    EXPECT_EQ(nic_agent_count(), nic_before + 1);
    EXPECT_EQ(nic_agent_count_named("rdma0"), rdma0_before);
    EXPECT_EQ(nic_agent_count_named("rdma1"), rdma1_before + 1);
}

TEST_F(nic_traits_register_agents_test_interface, unsupported_nic_skipped_under_all_mode)
{
    const auto nic_before     = nic_agent_count();
    const auto rdma0_before   = nic_agent_count_named("rdma0");
    const auto no_rdma_before = nic_agent_count_named("rdma-no-rdma");

    auto       provider = make_provider({
        make_nic_device(k_smi_index_2, "rdma0"),
        make_unsupported_nic_device(k_smi_index_5, "rdma-no-rdma"),
    });
    const auto entries  = enumerate_nics(provider);

    ASSERT_EQ(entries.size(), 1U);
    EXPECT_EQ(entry_indices(entries), (std::set<size_t>{ k_smi_index_2 }));
    EXPECT_EQ(nic_agent_count(), nic_before + 1);
    EXPECT_EQ(nic_agent_count_named("rdma0"), rdma0_before + 1);
    EXPECT_EQ(nic_agent_count_named("rdma-no-rdma"), no_rdma_before);
}

TEST_F(nic_traits_register_agents_test_interface,
       device_type_index_is_sequential_and_independent_of_the_amd_smi_index)
{
    const auto nic_before = nic_agent_count();

    auto provider = make_provider({
        make_nic_device(k_smi_index_2, "rdma0"),
        make_nic_device(k_smi_index_5, "rdma1"),
    });
    ASSERT_EQ(enumerate_nics(provider).size(), 2U);

    const agent_manager& mgr  = ::rocprofsys::get_agent_manager_instance();
    const agent&         at_2 = mgr.get_agent_by_type_index(nic_before, agent_type::nic);
    const agent& at_5 = mgr.get_agent_by_type_index(nic_before + 1, agent_type::nic);

    expect_nic_agent_fields(at_2, "rdma0", nic_before);
    expect_nic_agent_fields(at_5, "rdma1", nic_before + 1);
}

TEST_F(nic_traits_register_agents_test_interface,
       get_agent_by_type_index_matches_registered_nics)
{
    const auto nic_before = nic_agent_count();

    auto provider = make_provider({
        make_nic_device(k_smi_index_7, "rdma7"),
        make_nic_device(k_smi_index_9, "rdma9"),
    });
    ASSERT_EQ(enumerate_nics(provider).size(), 2U);

    const agent_manager& mgr   = ::rocprofsys::get_agent_manager_instance();
    const agent& by_type_first = mgr.get_agent_by_type_index(nic_before, agent_type::nic);
    const agent& by_type_second =
        mgr.get_agent_by_type_index(nic_before + 1, agent_type::nic);

    expect_nic_agent_fields(by_type_first, "rdma7", nic_before);
    expect_nic_agent_fields(by_type_second, "rdma9", nic_before + 1);

    EXPECT_THROW(mgr.get_agent_by_type_index(nic_before + 2, agent_type::nic),
                 std::out_of_range);
}

// Two cards of one model report the same PCI device id, so that id cannot tell them
// apart; their PCI addresses can, and each gets its own agent.
TEST_F(nic_traits_register_agents_test_interface,
       two_nics_of_the_same_model_get_separate_agents)
{
    const auto nic_before = nic_agent_count();

    auto provider = make_provider({
        make_nic_device(k_smi_index_5, "rdma-twin-a"),
        make_nic_device(k_smi_index_2, "rdma-twin-b"),
    });
    ASSERT_EQ(enumerate_nics(provider).size(), 2U);

    EXPECT_EQ(nic_agent_count(), nic_before + 2);
    const agent_manager& mgr = ::rocprofsys::get_agent_manager_instance();
    EXPECT_EQ(mgr.get_agent_by_type_index(nic_before, agent_type::nic).device_id,
              mgr.get_agent_by_type_index(nic_before + 1, agent_type::nic).device_id);
    EXPECT_EQ(nic_agent_count_named("rdma-twin-a"), 1U);
    EXPECT_EQ(nic_agent_count_named("rdma-twin-b"), 1U);
}

TEST_F(nic_traits_register_agents_test_interface, agent_metadata_populated_from_device)
{
    const auto nic_before = nic_agent_count();
    const auto address    = unique_pci_address();

    enumerate_nics(
        make_provider({ make_nic_device(k_smi_index_1, "rdma0", "Vendor-Y", address) }));

    const agent_manager& mgr = ::rocprofsys::get_agent_manager_instance();
    const agent&         nic = mgr.get_agent_by_type_index(nic_before, agent_type::nic);

    expect_nic_agent_fields(nic, "rdma0", nic_before);
    EXPECT_EQ(nic.vendor_name, "Vendor-Y");
    EXPECT_EQ(nic.domain, address.domain);
    EXPECT_EQ(nic.location_id, address.location_id);
}

TEST_F(nic_traits_register_agents_test_interface,
       reenumerated_nics_keep_their_agents_after_pmc_resetup)
{
    const auto first      = unique_pci_address();
    const auto second     = unique_pci_address();
    const auto nic_before = nic_agent_count();
    // Each PMC setup builds new device objects for the same NICs.
    const auto same_nics = [&] {
        return make_provider(
            { make_nic_device(k_smi_index_100, "rdma100", "AMD", first),
              make_nic_device(k_smi_index_101, "rdma101", "AMD", second) });
    };

    ASSERT_EQ(enumerate_nics(same_nics()).size(), 2U);
    ASSERT_EQ(nic_agent_count(), nic_before + 2);

    EXPECT_EQ(enumerate_nics(same_nics()).size(), 2U);
    EXPECT_EQ(nic_agent_count(), nic_before + 2);
}

TEST_F(nic_traits_register_agents_test_interface,
       same_index_with_another_pci_address_gets_new_agent)
{
    const auto nic_before = nic_agent_count();
    // Every call builds the NIC at a new PCI address.
    const auto nic_at_new_address = [&] {
        return make_provider({ make_nic_device(k_smi_index_102, "rdma102") });
    };

    ASSERT_EQ(enumerate_nics(nic_at_new_address()).size(), 1U);
    ASSERT_EQ(enumerate_nics(nic_at_new_address()).size(), 1U);

    EXPECT_EQ(nic_agent_count(), nic_before + 2);
}

TEST_F(nic_traits_register_agents_test_interface,
       init_pmc_metadata_uses_agent_type_index_when_first_nic_is_filtered)
{
    const auto nic_before       = nic_agent_count();
    stub_settings::filter.mode  = device_selection_mode::specific;
    stub_settings::filter.names = { "rdma111", "rdma112" };

    const auto entries = enumerate_nics(make_provider({
        make_undiscovered_nic_device(k_smi_index_110, "rdma110"),
        make_nic_device(k_smi_index_111, "rdma111"),
        make_nic_device(k_smi_index_112, "rdma112"),
    }));
    ASSERT_EQ(entries.size(), 2U);

    for(const auto& entry : entries)
    {
        traits_t::init_pmc_metadata<stub_cache>(entry.device);
    }

    EXPECT_THAT(stub_cache::agent_type_indices, ElementsAre(nic_before, nic_before + 1));
}

TEST_F(nic_traits_register_agents_test_interface,
       init_pmc_metadata_throws_for_nic_without_agent)
{
    const auto unregistered = make_undiscovered_nic_device(k_smi_index_120, "rdma120");

    EXPECT_THROW(traits_t::init_pmc_metadata<stub_cache>(unregistered), std::logic_error);
    EXPECT_TRUE(stub_cache::agent_type_indices.empty());
}

TEST_F(nic_traits_register_agents_test_interface,
       filtered_out_nic_reads_no_rdma_information)
{
    stub_settings::filter.mode = device_selection_mode::specific;
    stub_settings::filter.names.insert("rdma131");

    // StrictMock: an RDMA read on the filtered-out NIC fails the test.
    const auto entries = enumerate_nics(make_provider({
        make_undiscovered_nic_device(k_smi_index_130, "rdma130"),
        make_nic_device(k_smi_index_131, "rdma131"),
    }));

    EXPECT_EQ(entry_indices(entries), (std::set<size_t>{ k_smi_index_131 }));
}

}  // namespace rocprofsys::pmc::collectors::nic::testing
