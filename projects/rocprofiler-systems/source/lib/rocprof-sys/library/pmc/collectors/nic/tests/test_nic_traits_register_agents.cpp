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

constexpr size_t k_hw_nic_device_id_1   = 1;
constexpr size_t k_hw_nic_device_id_2   = 2;
constexpr size_t k_hw_nic_device_id_5   = 5;
constexpr size_t k_hw_nic_device_id_7   = 7;
constexpr size_t k_hw_nic_device_id_9   = 9;
constexpr size_t k_hw_nic_device_id_100 = 100;
constexpr size_t k_hw_nic_device_id_101 = 101;
constexpr size_t k_hw_nic_device_id_102 = 102;
constexpr size_t k_hw_nic_device_id_110 = 110;
constexpr size_t k_hw_nic_device_id_111 = 111;
constexpr size_t k_hw_nic_device_id_112 = 112;
constexpr size_t k_hw_nic_device_id_120 = 120;
constexpr size_t k_hw_nic_device_id_130 = 130;
constexpr size_t k_hw_nic_device_id_131 = 131;

constexpr auto k_rdma_stats = std::to_array<stat_view>({
    { .name = "rx_rdma_ucast_bytes", .value = 0 },
});

// What a test NIC reports before discovery.
struct nic_identity
{
    std::string port_name;
    std::string product_name;
    std::string vendor_name;
    pci_address address;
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

    static size_t nic_agent_count_with_device_id(size_t device_id)
    {
        size_t count = 0;
        for(const auto& agent_ptr :
            ::rocprofsys::get_agent_manager_instance().get_agents_by_type(
                agent_type::nic))
        {
            if(agent_ptr->device_id == device_id)
            {
                ++count;
            }
        }
        return count;
    }

    static bool has_nic_agent_with_id_and_name(size_t device_id, std::string_view name)
    {
        const auto& agents =
            ::rocprofsys::get_agent_manager_instance().get_agents_by_type(
                agent_type::nic);
        return std::ranges::any_of(agents, [&](const auto& agent_ptr) {
            return agent_ptr->device_id == device_id && agent_ptr->name == name;
        });
    }

    static void expect_nic_agent_by_hardware_id(size_t           device_id,
                                                std::string_view expected_name)
    {
        const agent& found = ::rocprofsys::get_agent_manager_instance().get_agent_by_id(
            device_id, agent_type::nic);
        EXPECT_EQ(found.device_id, static_cast<std::uint64_t>(device_id));
        EXPECT_EQ(found.name, expected_name);
    }

    static void expect_nic_agent_fields(const agent& agent, size_t device_id,
                                        std::string_view expected_name,
                                        size_t           expected_type_index)
    {
        EXPECT_EQ(agent.device_id, static_cast<std::uint64_t>(device_id));
        EXPECT_EQ(agent.name, expected_name);
        EXPECT_EQ(agent.device_type_index, expected_type_index);
    }

    // Construction reads each of these exactly once.
    static void expect_nic_identity(mock_backend& backend, const nic_identity& nic)
    {
        EXPECT_CALL(backend, get_nic_asic_info())
            .Times(1)
            .WillOnce(Return(asic_info{ .product_name = nic.product_name,
                                        .vendor_name  = nic.vendor_name }));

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
        expect_nic_identity(backend, { .port_name    = port_name,
                                       .product_name = "No RDMA NIC",
                                       .vendor_name  = "AMD",
                                       .address      = unique_pci_address() });

        EXPECT_CALL(backend, get_nic_rdma_info()).Times(1).WillOnce(Return(rdma_info{}));
    }

    // A NIC that is never discovered: StrictMock fails the test on any RDMA read.
    static std::shared_ptr<test_device_t> make_undiscovered_nic_device(
        size_t hardware_index, const std::string& port_name)
    {
        auto backend = std::make_shared<mock_backend>();
        expect_nic_identity(*backend, { .port_name    = port_name,
                                        .product_name = "AMD AINIC Test",
                                        .vendor_name  = "AMD",
                                        .address      = unique_pci_address() });
        return std::make_shared<test_device_t>(backend, hardware_index);
    }

    std::shared_ptr<test_device_t> make_nic_device(
        size_t hardware_index, const std::string& port_name,
        const std::string& product_name = "AMD AINIC Test",
        const std::string& vendor_name  = "AMD",
        const pci_address& address      = unique_pci_address())
    {
        auto backend = std::make_shared<mock_backend>();
        expect_supported_nic_backend(*backend, { .port_name    = port_name,
                                                 .product_name = product_name,
                                                 .vendor_name  = vendor_name,
                                                 .address      = address });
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

TEST_F(nic_traits_register_agents_test_interface,
       register_nic_agents_lookup_by_hardware_device_id)
{
    const auto nic_before = nic_agent_count();

    auto       provider = make_provider({
        make_nic_device(k_hw_nic_device_id_2, "rdma2", "AINIC-2"),
        make_nic_device(k_hw_nic_device_id_5, "rdma5", "AINIC-5"),
    });
    const auto entries  = enumerate_nics(provider);
    ASSERT_EQ(entries.size(), 2U);
    EXPECT_EQ(entry_indices(entries),
              (std::set<size_t>{ k_hw_nic_device_id_2, k_hw_nic_device_id_5 }));

    EXPECT_EQ(nic_agent_count(), nic_before + 2);

    expect_nic_agent_by_hardware_id(k_hw_nic_device_id_2, "AINIC-2");
    expect_nic_agent_by_hardware_id(k_hw_nic_device_id_5, "AINIC-5");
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
    const auto id2_before      = nic_agent_count_with_device_id(k_hw_nic_device_id_2);
    const auto id5_before      = nic_agent_count_with_device_id(k_hw_nic_device_id_5);
    stub_settings::filter.mode = device_selection_mode::specific;
    stub_settings::filter.names.insert("rdma1");

    auto       provider = make_provider({
        make_undiscovered_nic_device(k_hw_nic_device_id_2, "rdma0"),
        make_nic_device(k_hw_nic_device_id_5, "rdma1", "AINIC-5"),
    });
    const auto entries  = enumerate_nics(provider);

    ASSERT_EQ(entries.size(), 1U);
    EXPECT_EQ(entry_indices(entries), (std::set<size_t>{ k_hw_nic_device_id_5 }));
    EXPECT_EQ(nic_agent_count(), nic_before + 1);
    EXPECT_EQ(nic_agent_count_with_device_id(k_hw_nic_device_id_2), id2_before);
    EXPECT_EQ(nic_agent_count_with_device_id(k_hw_nic_device_id_5), id5_before + 1);

    EXPECT_TRUE(has_nic_agent_with_id_and_name(k_hw_nic_device_id_5, "AINIC-5"));
}

TEST_F(nic_traits_register_agents_test_interface, unsupported_nic_skipped_under_all_mode)
{
    const auto nic_before = nic_agent_count();
    const auto id2_before = nic_agent_count_with_device_id(k_hw_nic_device_id_2);
    const auto id5_before = nic_agent_count_with_device_id(k_hw_nic_device_id_5);

    auto       provider = make_provider({
        make_nic_device(k_hw_nic_device_id_2, "rdma0"),
        make_unsupported_nic_device(k_hw_nic_device_id_5, "rdma-no-rdma"),
    });
    const auto entries  = enumerate_nics(provider);

    ASSERT_EQ(entries.size(), 1U);
    EXPECT_EQ(entry_indices(entries), (std::set<size_t>{ k_hw_nic_device_id_2 }));
    EXPECT_EQ(nic_agent_count(), nic_before + 1);
    EXPECT_EQ(nic_agent_count_with_device_id(k_hw_nic_device_id_2), id2_before + 1);
    EXPECT_EQ(nic_agent_count_with_device_id(k_hw_nic_device_id_5), id5_before);
}

TEST_F(nic_traits_register_agents_test_interface,
       device_type_index_is_sequential_per_type_device_id_is_hardware)
{
    const auto nic_before = nic_agent_count();

    auto provider = make_provider({
        make_nic_device(k_hw_nic_device_id_2, "rdma0"),
        make_nic_device(k_hw_nic_device_id_5, "rdma1"),
    });
    ASSERT_EQ(enumerate_nics(provider).size(), 2U);

    const agent_manager& mgr = ::rocprofsys::get_agent_manager_instance();
    // Use type_index: earlier tests may have registered the same hardware device_id.
    const agent& at_2 = mgr.get_agent_by_type_index(nic_before, agent_type::nic);
    const agent& at_5 = mgr.get_agent_by_type_index(nic_before + 1, agent_type::nic);

    EXPECT_EQ(at_2.device_id, static_cast<std::uint64_t>(k_hw_nic_device_id_2));
    EXPECT_EQ(at_5.device_id, static_cast<std::uint64_t>(k_hw_nic_device_id_5));
    EXPECT_EQ(at_2.device_type_index, nic_before);
    EXPECT_EQ(at_5.device_type_index, nic_before + 1);
}

TEST_F(nic_traits_register_agents_test_interface,
       get_agent_by_type_index_matches_registered_nics)
{
    const auto nic_before = nic_agent_count();

    auto provider = make_provider({
        make_nic_device(k_hw_nic_device_id_7, "rdma0", "AINIC-by-id-7"),
        make_nic_device(k_hw_nic_device_id_9, "rdma1", "AINIC-by-id-9"),
    });
    ASSERT_EQ(enumerate_nics(provider).size(), 2U);

    const agent_manager& mgr   = ::rocprofsys::get_agent_manager_instance();
    const agent& by_type_first = mgr.get_agent_by_type_index(nic_before, agent_type::nic);
    const agent& by_type_second =
        mgr.get_agent_by_type_index(nic_before + 1, agent_type::nic);

    expect_nic_agent_fields(by_type_first, k_hw_nic_device_id_7, "AINIC-by-id-7",
                            nic_before);
    expect_nic_agent_fields(by_type_second, k_hw_nic_device_id_9, "AINIC-by-id-9",
                            nic_before + 1);

    EXPECT_EQ(by_type_first.device_id,
              mgr.get_agent_by_id(k_hw_nic_device_id_7, agent_type::nic).device_id);
    EXPECT_EQ(by_type_second.device_id,
              mgr.get_agent_by_id(k_hw_nic_device_id_9, agent_type::nic).device_id);

    // type_index is the per-type ordinal from insert_agent, not hardware device_id.
    EXPECT_NE(by_type_first.device_id, static_cast<std::uint64_t>(nic_before));
    EXPECT_NE(by_type_second.device_id, static_cast<std::uint64_t>(nic_before + 1));

    EXPECT_THROW(mgr.get_agent_by_type_index(nic_before + 2, agent_type::nic),
                 std::out_of_range);
}

TEST_F(nic_traits_register_agents_test_interface,
       single_nic_at_index_zero_uses_hardware_device_id)
{
    const auto nic_before = nic_agent_count();

    ASSERT_EQ(enumerate_nics(make_provider({ make_nic_device(0, "rdma0") })).size(), 1U);
    EXPECT_EQ(nic_agent_count(), nic_before + 1);

    const agent_manager& mgr = ::rocprofsys::get_agent_manager_instance();
    const agent&         nic = mgr.get_agent_by_id(0, agent_type::nic);
    EXPECT_EQ(nic.device_id, 0U);
}

TEST_F(nic_traits_register_agents_test_interface,
       provider_order_does_not_change_hardware_device_id)
{
    const auto nic_before = nic_agent_count();

    auto provider = make_provider({
        make_nic_device(k_hw_nic_device_id_5, "rdma1"),
        make_nic_device(k_hw_nic_device_id_2, "rdma0"),
    });
    ASSERT_EQ(enumerate_nics(provider).size(), 2U);

    const agent_manager& mgr = ::rocprofsys::get_agent_manager_instance();
    EXPECT_EQ(mgr.get_agent_by_id(k_hw_nic_device_id_2, agent_type::nic).device_id,
              static_cast<std::uint64_t>(k_hw_nic_device_id_2));
    EXPECT_EQ(mgr.get_agent_by_id(k_hw_nic_device_id_5, agent_type::nic).device_id,
              static_cast<std::uint64_t>(k_hw_nic_device_id_5));
    EXPECT_EQ(nic_agent_count(), nic_before + 2);
}

TEST_F(nic_traits_register_agents_test_interface, agent_metadata_populated_from_device)
{
    const auto nic_before = nic_agent_count();
    const auto address    = unique_pci_address();

    enumerate_nics(make_provider({ make_nic_device(k_hw_nic_device_id_1, "rdma0",
                                                   "Product-X", "Vendor-Y", address) }));

    const agent_manager& mgr = ::rocprofsys::get_agent_manager_instance();
    const agent&         nic = mgr.get_agent_by_type_index(nic_before, agent_type::nic);

    EXPECT_EQ(nic.device_id, static_cast<std::uint64_t>(k_hw_nic_device_id_1));
    EXPECT_EQ(nic.name, "Product-X");
    EXPECT_EQ(nic.model_name, "Product-X");
    EXPECT_EQ(nic.vendor_name, "Vendor-Y");
    EXPECT_EQ(nic.product_name, "Product-X");
    EXPECT_EQ(nic.domain, address.domain);
    EXPECT_EQ(nic.location_id, address.location_id);
    EXPECT_EQ(nic.device_type_index, nic_before);
}

TEST_F(nic_traits_register_agents_test_interface,
       reenumerated_nics_keep_their_agents_after_pmc_resetup)
{
    const auto first      = unique_pci_address();
    const auto second     = unique_pci_address();
    const auto nic_before = nic_agent_count();
    // Each PMC setup builds new device objects for the same NICs.
    const auto same_nics = [&] {
        return make_provider({ make_nic_device(k_hw_nic_device_id_100, "rdma100",
                                               "AINIC-100", "AMD", first),
                               make_nic_device(k_hw_nic_device_id_101, "rdma101",
                                               "AINIC-101", "AMD", second) });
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
        return make_provider({ make_nic_device(k_hw_nic_device_id_102, "rdma102") });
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
        make_undiscovered_nic_device(k_hw_nic_device_id_110, "rdma110"),
        make_nic_device(k_hw_nic_device_id_111, "rdma111"),
        make_nic_device(k_hw_nic_device_id_112, "rdma112"),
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
    const auto unregistered =
        make_undiscovered_nic_device(k_hw_nic_device_id_120, "rdma120");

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
        make_undiscovered_nic_device(k_hw_nic_device_id_130, "rdma130"),
        make_nic_device(k_hw_nic_device_id_131, "rdma131"),
    }));

    EXPECT_EQ(entry_indices(entries), (std::set<size_t>{ k_hw_nic_device_id_131 }));
}

}  // namespace rocprofsys::pmc::collectors::nic::testing
