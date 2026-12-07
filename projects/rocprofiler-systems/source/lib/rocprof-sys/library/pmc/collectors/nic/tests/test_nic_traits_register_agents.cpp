// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "common/delimit.hpp"
#include "core/agent.hpp"
#include "core/agent_manager.hpp"
#include "library/pmc/collectors/nic/counter_selection.hpp"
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
using ::testing::Contains;
using ::testing::ElementsAre;
using ::testing::HasSubstr;
using ::testing::IsEmpty;
using ::testing::Not;
using ::testing::Return;
using ::testing::StrictMock;
using ::testing::Throw;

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
constexpr size_t k_hw_nic_device_id_140 = 140;
constexpr size_t k_hw_nic_device_id_141 = 141;
constexpr size_t k_hw_nic_device_id_142 = 142;
constexpr size_t k_hw_nic_device_id_143 = 143;
constexpr size_t k_hw_nic_device_id_144 = 144;
constexpr size_t k_hw_nic_device_id_145 = 145;
constexpr size_t k_hw_nic_device_id_146 = 146;

// AMD SMI 27.3.0 is the first version that reads every RDMA port of a NIC correctly.
constexpr std::uint32_t k_amd_smi_major            = 27;
constexpr std::uint32_t k_amd_smi_first_all_ports  = 3;
constexpr std::uint32_t k_amd_smi_before_all_ports = 2;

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
                                        std::span<const counter> /*counters*/)
    {
        agent_type_indices.push_back(agent_type_index);
    }
};

struct stub_settings
{
    inline static nic_device_filter filter{};
    inline static counter_selection selection{};

    static void reset()
    {
        filter      = nic_device_filter{};
        filter.mode = device_selection_mode::all;
        filter.names.clear();
        selection = counter_selection::parse("");
    }

    static nic_device_filter        get_nic_device_filter() { return filter; }
    static const counter_selection& get_nic_enabled_metrics() { return selection; }
};

pmc::version
amd_smi_version(std::uint32_t minor)
{
    pmc::version result;
    result.numeric_representation.major = k_amd_smi_major;
    result.numeric_representation.minor = minor;
    return result;
}

struct stub_provider
{
    std::vector<std::shared_ptr<test_device_t>> devices;
    pmc::version lib_version = amd_smi_version(k_amd_smi_first_all_ports);

    template <typename Device>
    std::vector<std::shared_ptr<Device>> get_nic_devices()
    {
        static_assert(std::is_same_v<Device, test_device_t>,
                      "stub_provider only serves the device type under test");
        return devices;
    }

    [[nodiscard]] const pmc::version& get_version() const { return lib_version; }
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

    // Discovery reads the one RDMA port once; each sample reads it once more.
    static void expect_supported_nic_backend(mock_backend&       backend,
                                             const nic_identity& nic,
                                             int                 sample_reads = 0)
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
            .Times(1 + sample_reads)
            .WillRepeatedly(Return(std::span<const stat_view>{ k_rdma_stats }));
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

    // A supported NIC that is sampled once after its discovery.
    static std::shared_ptr<test_device_t> make_sampled_nic_device(
        size_t hardware_index, const std::string& port_name)
    {
        auto backend = std::make_shared<mock_backend>();
        expect_supported_nic_backend(*backend,
                                     { .port_name    = port_name,
                                       .product_name = "AMD AINIC Test",
                                       .vendor_name  = "AMD",
                                       .address      = unique_pci_address() },
                                     1);
        return std::make_shared<test_device_t>(backend, hardware_index);
    }

    // StrictMock: an RDMA read fails the test, since such a NIC is never discovered.
    static std::shared_ptr<test_device_t> make_nic_device_without_pci_address(
        size_t hardware_index, const std::string& port_name)
    {
        auto backend = std::make_shared<mock_backend>();
        EXPECT_CALL(*backend, get_nic_asic_info())
            .Times(1)
            .WillOnce(Return(
                asic_info{ .product_name = "AMD AINIC Test", .vendor_name = "AMD" }));
        EXPECT_CALL(*backend, get_nic_port_info())
            .Times(1)
            .WillOnce(Return(port_info{ .device_name = port_name }));
        EXPECT_CALL(*backend, get_nic_pci_address())
            .Times(1)
            .WillOnce(Throw(std::runtime_error("amdsmi_get_nic_bus_info failed")));
        return std::make_shared<test_device_t>(backend, hardware_index);
    }

    // The NIC filter selects only @p names.
    static void select_nics(std::set<std::string> names)
    {
        stub_settings::filter.mode  = device_selection_mode::specific;
        stub_settings::filter.names = std::move(names);
    }

    struct logged_enumeration
    {
        std::vector<traits_t::device_entry> entries;
        std::vector<std::string>            log_lines;  ///< what the logger wrote
    };

    // The logger writes to stdout.
    static logged_enumeration enumerate_nics_logged(
        const std::shared_ptr<stub_provider>& provider)
    {
        ::testing::internal::CaptureStdout();
        auto entries = enumerate_nics(provider);
        return { .entries   = std::move(entries),
                 .log_lines = delimit(::testing::internal::GetCapturedStdout(), "\n") };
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

    auto provider                   = make_provider({
        make_nic_device(k_hw_nic_device_id_2, "rdma0"),
        make_unsupported_nic_device(k_hw_nic_device_id_5, "rdma-no-rdma"),
    });
    const auto [entries, log_lines] = enumerate_nics_logged(provider);

    ASSERT_EQ(entries.size(), 1U);
    EXPECT_EQ(entry_indices(entries), (std::set<size_t>{ k_hw_nic_device_id_2 }));
    EXPECT_EQ(nic_agent_count(), nic_before + 1);
    EXPECT_EQ(nic_agent_count_with_device_id(k_hw_nic_device_id_2), id2_before + 1);
    EXPECT_EQ(nic_agent_count_with_device_id(k_hw_nic_device_id_5), id5_before);
    // A NIC without RDMA is normal under "all".
    EXPECT_THAT(log_lines, Not(Contains(HasSubstr("[error]"))));
    EXPECT_THAT(log_lines, Not(Contains(HasSubstr("[warning]"))));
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
       rows_and_samples_use_agent_type_index_when_first_nic_is_filtered)
{
    const auto nic_before = nic_agent_count();
    select_nics({ "rdma111", "rdma112" });

    const auto entries = enumerate_nics(make_provider({
        make_undiscovered_nic_device(k_hw_nic_device_id_110, "rdma110"),
        make_sampled_nic_device(k_hw_nic_device_id_111, "rdma111"),
        make_sampled_nic_device(k_hw_nic_device_id_112, "rdma112"),
    }));
    ASSERT_EQ(entries.size(), 2U);

    for(const auto& entry : entries)
    {
        traits_t::init_pmc_metadata<stub_cache>(entry.device);
    }
    const auto& first_samples  = traits_t::get_metrics(entries[0].device, {}, 0);
    const auto& second_samples = traits_t::get_metrics(entries[1].device, {}, 0);

    EXPECT_THAT(stub_cache::agent_type_indices, ElementsAre(nic_before, nic_before + 1));
    ASSERT_EQ(first_samples.size(), 1U);
    ASSERT_EQ(second_samples.size(), 1U);
    EXPECT_EQ(first_samples[0].device_id, nic_before);
    EXPECT_EQ(second_samples[0].device_id, nic_before + 1);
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

TEST_F(nic_traits_register_agents_test_interface,
       requested_nic_that_is_not_found_logs_one_error)
{
    select_nics({ "rdma140", "rdma-missing" });

    const auto [entries, log_lines] = enumerate_nics_logged(
        make_provider({ make_nic_device(k_hw_nic_device_id_140, "rdma140") }));

    EXPECT_EQ(entry_indices(entries), (std::set<size_t>{ k_hw_nic_device_id_140 }));
    EXPECT_THAT(log_lines, Contains(HasSubstr("[error]")).Times(1));
    EXPECT_THAT(log_lines, Contains(HasSubstr("Requested NIC 'rdma-missing' is not "
                                              "sampled: not found. Available NICs: "
                                              "[rdma140]"))
                               .Times(1));
}

TEST_F(nic_traits_register_agents_test_interface,
       requested_nic_without_rdma_logs_one_error_with_the_reason)
{
    select_nics({ "rdma-no-rdma" });

    const auto [entries, log_lines] = enumerate_nics_logged(make_provider(
        { make_unsupported_nic_device(k_hw_nic_device_id_141, "rdma-no-rdma") }));

    EXPECT_THAT(entries, IsEmpty());
    EXPECT_THAT(log_lines, Contains(HasSubstr("[error]")).Times(1));
    EXPECT_THAT(log_lines, Contains(HasSubstr("Requested NIC 'rdma-no-rdma' is not "
                                              "sampled: no RDMA port"))
                               .Times(1));
}

TEST_F(nic_traits_register_agents_test_interface,
       requested_nic_without_pci_address_logs_one_error_with_the_reason)
{
    select_nics({ "rdma-no-pci" });

    const auto [entries, log_lines] = enumerate_nics_logged(make_provider(
        { make_nic_device_without_pci_address(k_hw_nic_device_id_142, "rdma-no-pci") }));

    EXPECT_THAT(entries, IsEmpty());
    EXPECT_THAT(log_lines, Contains(HasSubstr("[error]")).Times(1));
    EXPECT_THAT(log_lines, Contains(HasSubstr("Requested NIC 'rdma-no-pci' is not "
                                              "sampled: no PCI address"))
                               .Times(1));
}

TEST_F(nic_traits_register_agents_test_interface,
       nic_with_no_selected_counter_warns_with_its_counters)
{
    stub_settings::selection = counter_selection::parse("no_such_counter");

    const auto [entries, log_lines] = enumerate_nics_logged(
        make_provider({ make_nic_device(k_hw_nic_device_id_143, "rdma143") }));

    EXPECT_THAT(entries, IsEmpty());
    EXPECT_THAT(log_lines, Not(Contains(HasSubstr("[error]"))));
    EXPECT_THAT(log_lines,
                Contains(HasSubstr("(rdma143) is not sampled: ROCPROFSYS_AINIC_METRICS "
                                   "selects none of its counters: [rx_rdma_ucast_bytes]"))
                    .Times(1));
}

TEST_F(nic_traits_register_agents_test_interface,
       metric_entry_that_matches_no_counter_warns_once_with_the_counters)
{
    stub_settings::selection =
        counter_selection::parse("rx_rdma_ucast_bytes, no_such_counter");

    const auto [entries, log_lines] = enumerate_nics_logged(
        make_provider({ make_nic_device(k_hw_nic_device_id_144, "rdma144") }));

    EXPECT_EQ(entry_indices(entries), (std::set<size_t>{ k_hw_nic_device_id_144 }));
    EXPECT_THAT(log_lines,
                Contains(HasSubstr("ROCPROFSYS_AINIC_METRICS entries [no_such_counter] "
                                   "match no counter of the selected NICs. Available "
                                   "counters: [rx_rdma_ucast_bytes]"))
                    .Times(1));
}

TEST_F(nic_traits_register_agents_test_interface,
       metrics_none_reads_no_nic_and_warns_once)
{
    // StrictMock: an RDMA read fails the test.
    stub_settings::selection = counter_selection::parse("none");

    const auto [entries, log_lines] = enumerate_nics_logged(make_provider(
        { make_undiscovered_nic_device(k_hw_nic_device_id_145, "rdma145") }));

    EXPECT_THAT(entries, IsEmpty());
    EXPECT_THAT(log_lines, Contains(HasSubstr("ROCPROFSYS_AINIC_METRICS selects no NIC "
                                              "counter, so no NIC is sampled"))
                               .Times(1));
}

TEST_F(nic_traits_register_agents_test_interface,
       amd_smi_older_than_27_3_reads_only_rdma_port_zero)
{
    // StrictMock: reading port 1 fails the test.
    auto backend = std::make_shared<mock_backend>();
    expect_nic_identity(*backend, { .port_name    = "rdma146",
                                    .product_name = "AMD AINIC Test",
                                    .vendor_name  = "AMD",
                                    .address      = unique_pci_address() });
    EXPECT_CALL(*backend, get_nic_rdma_info())
        .Times(1)
        .WillOnce(Return(rdma_info{
            .ports = {
                { .index = 0, .rdma_device = "rdma_0", .netdev = "rdma146" },
                { .index = 1, .rdma_device = "rdma_1", .netdev = "rdma146p1" } } }));
    EXPECT_CALL(*backend, read_nic_rdma_port_statistics(0))
        .Times(1)
        .WillOnce(Return(std::span<const stat_view>{ k_rdma_stats }));
    auto provider = make_provider(
        { std::make_shared<test_device_t>(backend, k_hw_nic_device_id_146) });
    provider->lib_version = amd_smi_version(k_amd_smi_before_all_ports);

    const auto [entries, log_lines] = enumerate_nics_logged(provider);

    ASSERT_EQ(entries.size(), 1U);
    EXPECT_THAT(entries[0].device->get_counters(),
                ElementsAre(::testing::Field(&counter::port,
                                             ::testing::Field(&rdma_port::index, 0U))));
    EXPECT_THAT(log_lines, Contains(HasSubstr("AMD SMI 27.2.0 is older than 27.3.0, so "
                                              "only RDMA port 0 of each NIC is sampled"))
                               .Times(1));
}

}  // namespace rocprofsys::pmc::collectors::nic::testing
