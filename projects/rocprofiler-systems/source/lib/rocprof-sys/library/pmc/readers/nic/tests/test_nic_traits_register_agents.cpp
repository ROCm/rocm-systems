// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "common/delimit.hpp"
#include "core/agent.hpp"
#include "core/agent_manager.hpp"
#include "library/pmc/common/types.hpp"
#include "library/pmc/readers/nic/counter_selection.hpp"
#include "library/pmc/readers/nic/device.hpp"
#include "library/pmc/readers/nic/nic_traits.hpp"
#include "library/pmc/readers/nic/types.hpp"
#include "mock_nic_backend.hpp"

#include <fmt/format.h>
#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <atomic>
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

using namespace rocprofsys::pmc::readers::nic;
using ::testing::Contains;
using ::testing::ElementsAre;
using ::testing::HasSubstr;
using ::testing::IsEmpty;
using ::testing::Not;
using ::testing::Return;
using ::testing::StrictMock;
using ::testing::Throw;

using ::rocprofsys::backends::amd_smi::testing::unique_pci_address;
using mock_backend = StrictMock<rocprofsys::backends::amd_smi::testing::mock_nic_backend>;
using test_device_t = device<mock_backend>;

namespace rocprofsys::pmc::readers::nic::testing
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
constexpr size_t k_smi_index_130 = 130;
constexpr size_t k_smi_index_131 = 131;
constexpr size_t k_smi_index_140 = 140;
constexpr size_t k_smi_index_141 = 141;
constexpr size_t k_smi_index_142 = 142;
constexpr size_t k_smi_index_143 = 143;
constexpr size_t k_smi_index_144 = 144;
constexpr size_t k_smi_index_145 = 145;
constexpr size_t k_smi_index_146 = 146;
constexpr size_t k_smi_index_147 = 147;
constexpr size_t k_smi_index_148 = 148;
constexpr size_t k_smi_index_149 = 149;
constexpr size_t k_smi_index_150 = 150;
constexpr size_t k_smi_index_151 = 151;

// AMD SMI 27.3.0 is the first version that reads every RDMA port of a NIC correctly.
constexpr std::uint32_t k_amd_smi_major            = 27;
constexpr std::uint32_t k_amd_smi_first_all_ports  = 3;
constexpr std::uint32_t k_amd_smi_before_all_ports = 2;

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

// Every test reads the report of its own enumeration, which the production policy would
// give to whichever test in the binary enumerated first.
struct report_always
{
    [[nodiscard]] static bool should_report() noexcept { return true; }
};

// What the production policy does, over a flag that each test starts over, so that the
// test of the once-only behaviour does not depend on the order the tests run in.
struct report_once
{
    static inline std::atomic<bool> reported{ false };

    [[nodiscard]] static bool should_report() noexcept
    {
        return !reported.exchange(true);
    }
};

using traits_t      = nic_traits<stub_provider, test_device_t, report_always>;
using once_traits_t = nic_traits<stub_provider, test_device_t, report_once>;

// report_once stands in for the policy an enumeration uses when it is not given one.
static_assert(
    std::is_same_v<nic_traits<stub_provider, test_device_t>,
                   nic_traits<stub_provider, test_device_t, report_once_per_process>>);

class nic_traits_register_agents_test_interface : public ::testing::Test
{
protected:
    void SetUp() override
    {
        stub_settings::reset();
        report_once::reported = false;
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

    // The netdev names the agent in every field a user sees.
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

    // Discovery reads the one RDMA port once; each sample reads it once more.
    static void expect_supported_nic_backend(mock_backend&       backend,
                                             const nic_identity& nic,
                                             int                 sample_reads = 0)
    {
        expect_nic_identity(backend, nic);

        EXPECT_CALL(backend, get_nic_rdma_info())
            .Times(1)
            .WillOnce(Return(
                rdma_info{ .ports = { { .index = 0, .netdev = nic.port_name } } }));

        EXPECT_CALL(backend, read_nic_rdma_port_statistics(0))
            .Times(1 + sample_reads)
            .WillRepeatedly(Return(std::span<const stat_view>{ k_rdma_stats }));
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

    // A supported NIC that is sampled once after its discovery.
    static std::shared_ptr<test_device_t> make_sampled_nic_device(
        size_t hardware_index, const std::string& port_name)
    {
        auto backend = std::make_shared<mock_backend>();
        expect_supported_nic_backend(*backend,
                                     { .port_name   = port_name,
                                       .vendor_name = "AMD",
                                       .address     = unique_pci_address() },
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
            .WillOnce(
                Return(asic_info{ .vendor_name = "AMD", .device_id = k_pci_device_id }));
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

    auto provider                   = make_provider({
        make_nic_device(k_smi_index_2, "rdma0"),
        make_unsupported_nic_device(k_smi_index_5, "rdma-no-rdma"),
    });
    const auto [entries, log_lines] = enumerate_nics_logged(provider);

    ASSERT_EQ(entries.size(), 1U);
    EXPECT_EQ(entry_indices(entries), (std::set<size_t>{ k_smi_index_2 }));
    EXPECT_EQ(nic_agent_count(), nic_before + 1);
    EXPECT_EQ(nic_agent_count_named("rdma0"), rdma0_before + 1);
    EXPECT_EQ(nic_agent_count_named("rdma-no-rdma"), no_rdma_before);
    // A NIC without RDMA is normal under "all".
    EXPECT_THAT(log_lines, Not(Contains(HasSubstr("[error]"))));
    EXPECT_THAT(log_lines, Not(Contains(HasSubstr("[warning]"))));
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

    const auto first_setup = enumerate_nics(same_nics());
    ASSERT_EQ(first_setup.size(), 2U);
    ASSERT_EQ(nic_agent_count(), nic_before + 2);

    const auto second_setup = enumerate_nics(same_nics());
    EXPECT_EQ(second_setup.size(), 2U);
    EXPECT_EQ(nic_agent_count(), nic_before + 2);

    // The new device objects bind the agents the first setup made, which is what keeps
    // a NIC's counters on the track they were on before.
    EXPECT_EQ(second_setup[0].device->get_agent_type_index(),
              first_setup[0].device->get_agent_type_index());
    EXPECT_EQ(second_setup[1].device->get_agent_type_index(),
              first_setup[1].device->get_agent_type_index());
}

TEST_F(nic_traits_register_agents_test_interface,
       a_nic_keeps_its_agent_index_when_a_later_setup_finds_fewer_nics)
{
    const auto first  = unique_pci_address();
    const auto second = unique_pci_address();

    const auto both = enumerate_nics(
        make_provider({ make_nic_device(k_smi_index_100, "rdma100", "AMD", first),
                        make_nic_device(k_smi_index_101, "rdma101", "AMD", second) }));
    ASSERT_EQ(both.size(), 2U);
    const auto second_nic_index = both[1].device->get_agent_type_index();

    // Only the second NIC is found now, so its place in the list is 0 and its agent is
    // what still tells it apart.
    const auto survivor = enumerate_nics(
        make_provider({ make_nic_device(k_smi_index_101, "rdma101", "AMD", second) }));
    ASSERT_EQ(survivor.size(), 1U);
    EXPECT_EQ(survivor[0].device->get_agent_type_index(), second_nic_index);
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
       agent_type_index_skips_the_filtered_out_nic)
{
    const auto nic_before = nic_agent_count();
    select_nics({ "rdma111", "rdma112" });

    const auto entries = enumerate_nics(make_provider({
        make_undiscovered_nic_device(k_smi_index_110, "rdma110"),
        make_nic_device(k_smi_index_111, "rdma111"),
        make_nic_device(k_smi_index_112, "rdma112"),
    }));
    ASSERT_EQ(entries.size(), 2U);

    EXPECT_EQ(entries[0].device->get_agent_type_index(), nic_before);
    EXPECT_EQ(entries[1].device->get_agent_type_index(), nic_before + 1);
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

TEST_F(nic_traits_register_agents_test_interface,
       requested_nic_that_is_not_found_logs_one_error)
{
    select_nics({ "rdma140", "rdma-missing" });

    const auto [entries, log_lines] = enumerate_nics_logged(
        make_provider({ make_nic_device(k_smi_index_140, "rdma140") }));

    EXPECT_EQ(entry_indices(entries), (std::set<size_t>{ k_smi_index_140 }));
    EXPECT_THAT(log_lines, Contains(HasSubstr("[error]")).Times(1));
    EXPECT_THAT(log_lines, Contains(HasSubstr("Requested NIC rdma-missing is not "
                                              "sampled: not found. Available NICs: "
                                              "[rdma140]"))
                               .Times(1));
}

// The names the user got wrong share one error, and the list of what they could have
// asked for is printed once rather than after every name.
TEST_F(nic_traits_register_agents_test_interface,
       requested_nics_that_are_not_found_share_one_error)
{
    select_nics({ "rdma147", "rdma-missing-a", "rdma-missing-b" });

    const auto [entries, log_lines] = enumerate_nics_logged(
        make_provider({ make_nic_device(k_smi_index_147, "rdma147") }));

    EXPECT_EQ(entry_indices(entries), (std::set<size_t>{ k_smi_index_147 }));
    EXPECT_THAT(log_lines, Contains(HasSubstr("[error]")).Times(1));
    EXPECT_THAT(log_lines,
                Contains(HasSubstr("Requested NICs [rdma-missing-a, rdma-missing-b] are "
                                   "not sampled: not found. Available NICs: [rdma147]"))
                    .Times(1));
}

TEST_F(nic_traits_register_agents_test_interface,
       requested_nic_without_rdma_logs_one_error_with_the_reason)
{
    select_nics({ "rdma-no-rdma" });

    const auto [entries, log_lines] = enumerate_nics_logged(
        make_provider({ make_unsupported_nic_device(k_smi_index_141, "rdma-no-rdma") }));

    EXPECT_THAT(entries, IsEmpty());
    EXPECT_THAT(log_lines, Contains(HasSubstr("[error]")).Times(1));
    EXPECT_THAT(log_lines, Contains(HasSubstr("Requested NIC rdma-no-rdma is not "
                                              "sampled: no RDMA port"))
                               .Times(1));
}

TEST_F(nic_traits_register_agents_test_interface,
       requested_nic_without_pci_address_logs_one_error_with_the_reason)
{
    select_nics({ "rdma-no-pci" });

    const auto [entries, log_lines] = enumerate_nics_logged(make_provider(
        { make_nic_device_without_pci_address(k_smi_index_142, "rdma-no-pci") }));

    EXPECT_THAT(entries, IsEmpty());
    EXPECT_THAT(log_lines, Contains(HasSubstr("[error]")).Times(1));
    EXPECT_THAT(log_lines, Contains(HasSubstr("Requested NIC rdma-no-pci is not "
                                              "sampled: no PCI address"))
                               .Times(1));
}

// The warning says how many counters the NIC has, not which: the list is a debug
// detail, and a NIC can report more than fifty.
TEST_F(nic_traits_register_agents_test_interface,
       nic_with_no_selected_counter_warns_with_the_counter_count)
{
    stub_settings::selection = counter_selection::parse("no_such_counter");

    const auto [entries, log_lines] = enumerate_nics_logged(
        make_provider({ make_nic_device(k_smi_index_143, "rdma143") }));

    EXPECT_THAT(entries, IsEmpty());
    EXPECT_THAT(log_lines, Not(Contains(HasSubstr("[error]"))));
    EXPECT_THAT(log_lines,
                Contains(HasSubstr("NIC device rdma143 is not sampled: "
                                   "ROCPROFSYS_AINIC_METRICS matched none of the 1 "
                                   "counter reported"))
                    .Times(1));
    EXPECT_THAT(log_lines, Not(Contains(HasSubstr("rx_rdma_ucast_bytes"))));
}

// NICs that report the same counters are one problem, so they get one warning.
TEST_F(nic_traits_register_agents_test_interface,
       nics_that_report_the_same_counters_share_one_warning)
{
    stub_settings::selection = counter_selection::parse("no_such_counter");

    const auto [entries, log_lines] = enumerate_nics_logged(make_provider({
        make_nic_device(k_smi_index_148, "rdma148"),
        make_nic_device(k_smi_index_149, "rdma149"),
    }));

    EXPECT_THAT(entries, IsEmpty());
    EXPECT_THAT(log_lines,
                Contains(HasSubstr("NIC devices [rdma148, rdma149] are not sampled: "
                                   "ROCPROFSYS_AINIC_METRICS matched none of the 1 "
                                   "counter reported"))
                    .Times(1));
}

TEST_F(nic_traits_register_agents_test_interface,
       metric_entry_that_matches_no_counter_warns_once_without_the_counters)
{
    stub_settings::selection =
        counter_selection::parse("rx_rdma_ucast_bytes, no_such_counter");

    const auto [entries, log_lines] = enumerate_nics_logged(
        make_provider({ make_nic_device(k_smi_index_144, "rdma144") }));

    EXPECT_EQ(entry_indices(entries), (std::set<size_t>{ k_smi_index_144 }));
    EXPECT_THAT(log_lines,
                Contains(HasSubstr("ROCPROFSYS_AINIC_METRICS entries [no_such_counter] "
                                   "match no counter of the selected NICs"))
                    .Times(1));
    EXPECT_THAT(log_lines, Not(Contains(HasSubstr("Available counters"))));
}

// A sampled NIC is reported with the number its tracks carry, which it has only after
// its agent binds.
TEST_F(nic_traits_register_agents_test_interface,
       a_sampled_nic_is_reported_with_its_track_index)
{
    const auto nic_before = nic_agent_count();

    const auto [entries, log_lines] = enumerate_nics_logged(
        make_provider({ make_nic_device(k_smi_index_150, "rdma150") }));

    ASSERT_EQ(entries.size(), 1U);
    EXPECT_THAT(log_lines,
                Contains(HasSubstr(fmt::format(
                             "NIC [{}] (rdma150) is enabled for PMC sampling with 1 "
                             "counter(s)",
                             nic_before)))
                    .Times(1));
}

// The report describes a run, not a setup: a later PMC setup enumerates
// the same NICs and would otherwise repeat every message.
TEST_F(nic_traits_register_agents_test_interface, the_report_is_emitted_once_per_process)
{
    select_nics({ "rdma151", "rdma-missing" });
    const auto enumerate_twice = [this] {
        ::testing::internal::CaptureStdout();
        static_cast<void>(once_traits_t::enumerate_devices<stub_settings>(
            make_provider({ make_nic_device(k_smi_index_151, "rdma151") })));
        return delimit(::testing::internal::GetCapturedStdout(), "\n");
    };

    const auto first  = enumerate_twice();
    const auto second = enumerate_twice();

    EXPECT_THAT(first, Contains(HasSubstr("Requested NIC rdma-missing is not sampled")));
    EXPECT_THAT(second,
                Not(Contains(HasSubstr("Requested NIC rdma-missing is not sampled"))));
}

TEST_F(nic_traits_register_agents_test_interface,
       metrics_none_reads_no_nic_and_warns_once)
{
    // StrictMock: an RDMA read fails the test.
    stub_settings::selection = counter_selection::parse("none");

    const auto [entries, log_lines] = enumerate_nics_logged(
        make_provider({ make_undiscovered_nic_device(k_smi_index_145, "rdma145") }));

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
    expect_nic_identity(*backend, { .port_name   = "rdma146",
                                    .vendor_name = "AMD",
                                    .address     = unique_pci_address() });
    EXPECT_CALL(*backend, get_nic_rdma_info())
        .Times(1)
        .WillOnce(
            Return(rdma_info{ .ports = { { .index = 0, .netdev = "rdma146" },
                                         { .index = 1, .netdev = "rdma146p1" } } }));
    EXPECT_CALL(*backend, read_nic_rdma_port_statistics(0))
        .Times(1)
        .WillOnce(Return(std::span<const stat_view>{ k_rdma_stats }));
    auto provider =
        make_provider({ std::make_shared<test_device_t>(backend, k_smi_index_146) });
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

}  // namespace rocprofsys::pmc::readers::nic::testing
