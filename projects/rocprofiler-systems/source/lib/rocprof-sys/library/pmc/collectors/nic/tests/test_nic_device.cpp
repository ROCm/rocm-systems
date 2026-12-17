// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "common/delimit.hpp"
#include "counter_name_fixtures.hpp"
#include "library/pmc/collectors/nic/counter_selection.hpp"
#include "library/pmc/collectors/nic/device.hpp"
#include "library/pmc/collectors/nic/sample.hpp"
#include "library/pmc/collectors/nic/types.hpp"
#include "mock_nic_backend.hpp"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <numeric>
#include <ranges>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

using ::testing::Contains;
using ::testing::ElementsAre;
using ::testing::HasSubstr;
using ::testing::IsEmpty;
using ::testing::Return;
using ::testing::StrictMock;
using ::testing::Throw;

namespace rocprofsys::pmc::collectors::nic::testing
{
namespace
{
using mock_backend =
    StrictMock<::rocprofsys::backends::amd_smi::testing::mock_nic_backend>;

// Each reading is k_step later than the one before.
struct fake_clock
{
    static constexpr std::uint64_t k_step = 1000;

    inline static std::uint64_t now = 0;

    static std::uint64_t now_ns()
    {
        now += k_step;
        return now;
    }
};

using test_device = device<mock_backend, fake_clock>;

constexpr pci_address   k_pci_address{ .domain = 0x0001, .location_id = 0x8601 };
constexpr const char*   k_pci_bdf     = "0001:86:00.1";  // k_pci_address, decoded
constexpr std::uint16_t k_device_id   = 0x1760;
constexpr std::size_t   k_every_port  = std::numeric_limits<std::size_t>::max();
constexpr std::size_t   k_agent_index = 3;

// What the defaults select on Thor2.
constexpr auto k_thor2_defaults = std::to_array<std::string_view>({
    "implied_nak_seq_err",
    "local_ack_timeout_err",
    "np_cnp_pkts",
    "out_of_sequence",
    "packet_seq_err",
    "rp_cnp_handled",
    "rx_bytes",
    "rx_pkts",
    "tx_bytes",
    "tx_pkts",
});

MATCHER_P3(is_counter, id, name, port_index, "")
{
    return arg.id == static_cast<std::uint64_t>(id) && arg.name == name &&
           arg.port.index == static_cast<std::uint32_t>(port_index);
}

MATCHER_P2(is_counter_value, counter_id, value, "")
{
    return arg.counter_id == static_cast<std::uint64_t>(counter_id) &&
           arg.value == static_cast<std::uint64_t>(value);
}

rdma_port
port_at(std::uint32_t index, const std::string& netdev)
{
    return rdma_port{ .index       = index,
                      .rdma_device = "rdma_" + netdev,
                      .port_number = 1,
                      .netdev      = netdev };
}

std::vector<stat_view>
stats_of(std::span<const std::string_view> names)
{
    auto stats = names | std::views::transform([](std::string_view name) {
                     return stat_view{ .name = name };
                 });
    return { stats.begin(), stats.end() };
}

std::vector<std::string>
sorted(std::span<const std::string_view> names)
{
    std::vector<std::string> result(names.begin(), names.end());
    std::ranges::sort(result);
    return result;
}

std::vector<std::string>
names_of(const std::vector<counter>& counters)
{
    auto names = counters | std::views::transform(&counter::name);
    return { names.begin(), names.end() };
}

std::vector<std::uint64_t>
ids_of(const std::vector<counter>& counters)
{
    auto ids = counters | std::views::transform(&counter::id);
    return { ids.begin(), ids.end() };
}

std::vector<std::uint64_t>
first_ids(std::size_t count)
{
    std::vector<std::uint64_t> ids(count);
    std::iota(ids.begin(), ids.end(), std::uint64_t{ 0 });
    return ids;
}

class nic_device_test_interface : public ::testing::Test
{
protected:
    void SetUp() override
    {
        fake_clock::now = 0;
        m_backend       = std::make_shared<mock_backend>();
    }

    [[nodiscard]] test_device make_device() const { return test_device{ m_backend, 0 }; }

    // Construction reads each of these exactly once.
    static void expect_identity(mock_backend& backend)
    {
        EXPECT_CALL(backend, get_nic_asic_info())
            .Times(1)
            .WillOnce(
                Return(asic_info{ .vendor_name = "AMD", .device_id = k_device_id }));
        EXPECT_CALL(backend, get_nic_port_info())
            .Times(1)
            .WillOnce(Return(port_info{ .device_name = "enp226s0" }));
        EXPECT_CALL(backend, get_nic_pci_address())
            .Times(1)
            .WillOnce(Return(k_pci_address));
    }

    static void expect_rdma_ports(mock_backend& backend, std::vector<rdma_port> ports)
    {
        EXPECT_CALL(backend, get_nic_rdma_info())
            .Times(1)
            .WillOnce(Return(rdma_info{ .ports = std::move(ports) }));
    }

    static void expect_port_reads(mock_backend& backend, std::uint32_t port_index,
                                  int times, std::span<const stat_view> stats)
    {
        EXPECT_CALL(backend, read_nic_rdma_port_statistics(port_index))
            .Times(times)
            .WillRepeatedly(Return(stats));
    }

    std::shared_ptr<mock_backend> m_backend;
};

}  // namespace

TEST_F(nic_device_test_interface, construction_reads_only_the_identity)
{
    // StrictMock: reading RDMA information or counters here fails the test.
    expect_identity(*m_backend);

    const auto nic = make_device();

    EXPECT_EQ(nic.get_name(), "enp226s0");
    EXPECT_EQ(nic.get_device_id(), k_device_id);
    EXPECT_EQ(nic.get_vendor_name(), "AMD");
    EXPECT_EQ(nic.get_pci_address().domain, k_pci_address.domain);
    EXPECT_EQ(nic.get_pci_address().location_id, k_pci_address.location_id);
}

// A NIC's messages name it by its netdev, which is the name the user passes to
// ROCPROFSYS_SAMPLING_AINICS, and carry a number only once that number is the one its
// tracks show.
TEST_F(nic_device_test_interface, an_unbound_nic_is_named_by_its_netdev_alone)
{
    expect_identity(*m_backend);

    const auto nic = make_device();

    EXPECT_EQ(nic.get_display_name(), "enp226s0");
    EXPECT_EQ(nic.describe(), "NIC device enp226s0");
}

TEST_F(nic_device_test_interface, bind_agent_puts_the_track_index_in_the_name)
{
    expect_identity(*m_backend);

    auto nic = make_device();
    nic.bind_agent(k_agent_index);

    EXPECT_EQ(nic.describe(), "NIC [3] (enp226s0)");
    EXPECT_EQ(nic.get_display_name(), "enp226s0");
}

TEST_F(nic_device_test_interface, a_nic_without_a_netdev_is_named_by_its_pci_address)
{
    EXPECT_CALL(*m_backend, get_nic_asic_info())
        .Times(1)
        .WillOnce(Return(asic_info{ .vendor_name = "AMD", .device_id = k_device_id }));
    EXPECT_CALL(*m_backend, get_nic_port_info())
        .Times(1)
        .WillOnce(Throw(std::runtime_error("get_nic_port_info failed")));
    EXPECT_CALL(*m_backend, get_nic_pci_address())
        .Times(1)
        .WillOnce(Return(k_pci_address));

    const auto nic = make_device();

    EXPECT_EQ(nic.get_display_name(), k_pci_bdf);
    EXPECT_EQ(nic.describe(), "NIC device 0001:86:00.1");
}

// With neither a netdev nor a PCI address the AMD SMI index is all that is left, and it
// is spelled out: a bare "[2]" would read as the track index, which this NIC has none.
TEST_F(nic_device_test_interface, a_nic_without_any_address_spells_out_its_amd_smi_index)
{
    EXPECT_CALL(*m_backend, get_nic_asic_info())
        .Times(1)
        .WillOnce(Throw(std::runtime_error("get_nic_asic_info failed")));
    EXPECT_CALL(*m_backend, get_nic_port_info())
        .Times(1)
        .WillOnce(Throw(std::runtime_error("get_nic_port_info failed")));
    EXPECT_CALL(*m_backend, get_nic_pci_address())
        .Times(1)
        .WillOnce(Throw(std::runtime_error("amdsmi_get_nic_bus_info failed")));

    const test_device nic{ m_backend, 2 };

    EXPECT_EQ(nic.get_display_name(), "AMD SMI index 2");
    EXPECT_EQ(nic.describe(), "NIC device AMD SMI index 2");
}

TEST_F(nic_device_test_interface, discover_selects_every_thor2_counter_under_all)
{
    const auto stats = stats_of(k_thor2_counters);
    expect_identity(*m_backend);
    expect_rdma_ports(*m_backend, { port_at(0, "enp226s0") });
    expect_port_reads(*m_backend, 0, 1, stats);

    auto       nic    = make_device();
    const auto result = nic.discover(counter_selection::parse("all"), k_every_port);

    EXPECT_EQ(result.outcome, discovery_outcome::sampled);
    EXPECT_EQ(result.counter_names, sorted(k_thor2_counters));
    const auto counters = nic.get_counters();
    EXPECT_EQ(names_of(counters), sorted(k_thor2_counters));
    EXPECT_EQ(ids_of(counters), first_ids(k_thor2_counters.size()));
}

TEST_F(nic_device_test_interface, discover_selects_the_default_thor2_counters)
{
    const auto stats = stats_of(k_thor2_counters);
    expect_identity(*m_backend);
    expect_rdma_ports(*m_backend, { port_at(0, "enp226s0") });
    expect_port_reads(*m_backend, 0, 1, stats);

    auto       nic    = make_device();
    const auto result = nic.discover(counter_selection::parse(""), k_every_port);

    EXPECT_EQ(result.outcome, discovery_outcome::sampled);
    const auto counters = nic.get_counters();
    EXPECT_EQ(names_of(counters), sorted(k_thor2_defaults));
    EXPECT_EQ(ids_of(counters), first_ids(k_thor2_defaults.size()));
}

TEST_F(nic_device_test_interface, discover_selects_every_vulcano_counter_under_all)
{
    const auto stats = stats_of(k_vulcano_counters);
    expect_identity(*m_backend);
    expect_rdma_ports(*m_backend, { port_at(0, "enp9s0") });
    expect_port_reads(*m_backend, 0, 1, stats);

    auto       nic    = make_device();
    const auto result = nic.discover(counter_selection::parse("all"), k_every_port);

    EXPECT_EQ(result.outcome, discovery_outcome::sampled);
    EXPECT_EQ(names_of(nic.get_counters()), sorted(k_vulcano_counters));
}

TEST_F(nic_device_test_interface, discover_selects_only_the_listed_counters)
{
    const auto stats = stats_of(k_thor2_counters);
    expect_identity(*m_backend);
    expect_rdma_ports(*m_backend, { port_at(0, "enp226s0") });
    expect_port_reads(*m_backend, 0, 1, stats);

    auto       nic = make_device();
    const auto result =
        nic.discover(counter_selection::parse("tx_bytes; RX_PKTS"), k_every_port);

    EXPECT_EQ(result.outcome, discovery_outcome::sampled);
    EXPECT_THAT(nic.get_counters(),
                ElementsAre(is_counter(0, "rx_pkts", 0), is_counter(1, "tx_bytes", 0)));
}

TEST_F(nic_device_test_interface, discover_skips_a_nic_whose_counters_are_all_unselected)
{
    constexpr auto k_names = std::to_array<std::string_view>({ "tx_bytes", "rx_bytes" });
    const auto     stats   = stats_of(k_names);
    expect_identity(*m_backend);
    expect_rdma_ports(*m_backend, { port_at(0, "enp226s0") });
    expect_port_reads(*m_backend, 0, 1, stats);

    auto       nic = make_device();
    const auto result =
        nic.discover(counter_selection::parse("no_such_counter"), k_every_port);

    EXPECT_EQ(result.outcome, discovery_outcome::no_selected_counters);
    EXPECT_EQ(result.counter_names, sorted(k_names));
    EXPECT_THAT(nic.get_counters(), IsEmpty());
}

TEST_F(nic_device_test_interface, discover_numbers_counters_by_port_then_by_name)
{
    constexpr auto k_names =
        std::to_array<std::string_view>({ "tx_bytes", "rx_pkts", "rx_bytes" });
    const auto stats = stats_of(k_names);
    expect_identity(*m_backend);
    expect_rdma_ports(*m_backend, { port_at(0, "eth0"), port_at(1, "eth1") });
    expect_port_reads(*m_backend, 0, 1, stats);
    expect_port_reads(*m_backend, 1, 1, stats);

    auto       nic = make_device();
    const auto result =
        nic.discover(counter_selection::parse("[tr]x_bytes"), k_every_port);

    EXPECT_EQ(result.outcome, discovery_outcome::sampled);
    EXPECT_THAT(nic.get_counters(),
                ElementsAre(is_counter(0, "rx_bytes", 0), is_counter(1, "tx_bytes", 0),
                            is_counter(2, "rx_bytes", 1), is_counter(3, "tx_bytes", 1)));
}

TEST_F(nic_device_test_interface, discover_gives_a_resetup_nic_the_same_ids)
{
    // A PMC re-setup builds a new device, whose counters must keep the ids of the
    // pmc_info rows registered before, even if AMD SMI lists them in another order.
    constexpr auto k_names =
        std::to_array<std::string_view>({ "tx_bytes", "rx_pkts", "rx_bytes" });
    constexpr auto k_reordered =
        std::to_array<std::string_view>({ "rx_bytes", "tx_bytes", "rx_pkts" });
    const auto first_stats  = stats_of(k_names);
    const auto second_stats = stats_of(k_reordered);
    const auto resetup      = std::make_shared<mock_backend>();
    for(auto* backend : { m_backend.get(), resetup.get() })
    {
        expect_identity(*backend);
        expect_rdma_ports(*backend, { port_at(0, "eth0") });
    }
    expect_port_reads(*m_backend, 0, 1, first_stats);
    expect_port_reads(*resetup, 0, 1, second_stats);

    auto first = make_device();
    ASSERT_EQ(first.discover(counter_selection::parse("all"), k_every_port).outcome,
              discovery_outcome::sampled);
    test_device second{ resetup, 0 };
    ASSERT_EQ(second.discover(counter_selection::parse("all"), k_every_port).outcome,
              discovery_outcome::sampled);

    const auto expected =
        ElementsAre(is_counter(0, "rx_bytes", 0), is_counter(1, "rx_pkts", 0),
                    is_counter(2, "tx_bytes", 0));
    EXPECT_THAT(first.get_counters(), expected);
    EXPECT_THAT(second.get_counters(), expected);
}

TEST_F(nic_device_test_interface, discover_reports_no_rdma_port_for_a_nic_without_ports)
{
    // StrictMock: a counter read fails the test.
    expect_identity(*m_backend);
    expect_rdma_ports(*m_backend, {});

    auto       nic    = make_device();
    const auto result = nic.discover(counter_selection::parse(""), k_every_port);

    EXPECT_EQ(result.outcome, discovery_outcome::no_rdma_port);
    EXPECT_THAT(result.error, IsEmpty());
}

TEST_F(nic_device_test_interface, discover_reports_amd_smi_error_when_listing_ports_fails)
{
    expect_identity(*m_backend);
    EXPECT_CALL(*m_backend, get_nic_rdma_info())
        .Times(1)
        .WillOnce(Throw(std::runtime_error("get_nic_rdma_dev_info failed: 2")));

    auto       nic    = make_device();
    const auto result = nic.discover(counter_selection::parse(""), k_every_port);

    EXPECT_EQ(result.outcome, discovery_outcome::no_rdma_port);
    EXPECT_EQ(result.error, "get_nic_rdma_dev_info failed: 2");
}

TEST_F(nic_device_test_interface, discover_reports_no_rdma_counters_when_no_port_has_one)
{
    expect_identity(*m_backend);
    expect_rdma_ports(*m_backend, { port_at(0, "enp226s0") });
    expect_port_reads(*m_backend, 0, 1, {});

    auto       nic    = make_device();
    const auto result = nic.discover(counter_selection::parse("all"), k_every_port);

    EXPECT_EQ(result.outcome, discovery_outcome::no_rdma_counters);
    EXPECT_THAT(result.counter_names, IsEmpty());
}

TEST_F(nic_device_test_interface, discover_leaves_out_a_port_whose_read_fails)
{
    constexpr auto k_names = std::to_array<std::string_view>({ "tx_bytes" });
    const auto     stats   = stats_of(k_names);
    expect_identity(*m_backend);
    expect_rdma_ports(*m_backend, { port_at(0, "eth0"), port_at(1, "eth1") });
    EXPECT_CALL(*m_backend, read_nic_rdma_port_statistics(0))
        .Times(1)
        .WillOnce(Throw(std::runtime_error("read failed")));
    expect_port_reads(*m_backend, 1, 1, stats);

    auto nic = make_device();
    ::testing::internal::CaptureStdout();
    const auto result    = nic.discover(counter_selection::parse("all"), k_every_port);
    const auto log_lines = delimit(::testing::internal::GetCapturedStdout(), "\n");

    EXPECT_EQ(result.outcome, discovery_outcome::sampled);
    EXPECT_THAT(nic.get_counters(), ElementsAre(is_counter(0, "tx_bytes", 1)));
    EXPECT_THAT(log_lines,
                Contains(HasSubstr("RDMA port 0 is not sampled: read failed")).Times(1));
}

TEST_F(nic_device_test_interface, discover_reports_no_pci_address_without_reading_rdma)
{
    // StrictMock: any RDMA read fails the test.
    EXPECT_CALL(*m_backend, get_nic_asic_info())
        .Times(1)
        .WillOnce(Return(asic_info{ .vendor_name = "AMD", .device_id = k_device_id }));
    EXPECT_CALL(*m_backend, get_nic_port_info())
        .Times(1)
        .WillOnce(Return(port_info{ .device_name = "enp226s0" }));
    EXPECT_CALL(*m_backend, get_nic_pci_address())
        .Times(1)
        .WillOnce(Throw(std::runtime_error("amdsmi_get_nic_bus_info failed")));

    auto nic = make_device();

    EXPECT_EQ(nic.discover(counter_selection::parse(""), k_every_port).outcome,
              discovery_outcome::no_pci_address);
}

TEST_F(nic_device_test_interface, discover_reads_only_the_first_max_ports_ports)
{
    // StrictMock: reading port 1 fails the test.
    constexpr auto k_names = std::to_array<std::string_view>({ "tx_bytes" });
    const auto     stats   = stats_of(k_names);
    expect_identity(*m_backend);
    expect_rdma_ports(*m_backend, { port_at(0, "eth0"), port_at(1, "eth1") });
    expect_port_reads(*m_backend, 0, 1, stats);

    auto nic = make_device();
    ASSERT_EQ(nic.discover(counter_selection::parse("all"), 1).outcome,
              discovery_outcome::sampled);

    EXPECT_THAT(nic.get_counters(), ElementsAre(is_counter(0, "tx_bytes", 0)));
}

TEST_F(nic_device_test_interface, discover_samples_a_nic_whose_asic_info_is_unavailable)
{
    constexpr auto k_names = std::to_array<std::string_view>({ "tx_bytes" });
    const auto     stats   = stats_of(k_names);
    EXPECT_CALL(*m_backend, get_nic_asic_info())
        .Times(1)
        .WillOnce(Throw(std::runtime_error("get_nic_asic_info failed")));
    EXPECT_CALL(*m_backend, get_nic_port_info())
        .Times(1)
        .WillOnce(Return(port_info{ .device_name = "enp226s0" }));
    EXPECT_CALL(*m_backend, get_nic_pci_address())
        .Times(1)
        .WillOnce(Return(k_pci_address));
    expect_rdma_ports(*m_backend, { port_at(0, "enp226s0") });
    expect_port_reads(*m_backend, 0, 1, stats);

    auto nic = make_device();

    EXPECT_EQ(nic.discover(counter_selection::parse("all"), k_every_port).outcome,
              discovery_outcome::sampled);
    EXPECT_THAT(nic.get_vendor_name(), IsEmpty());
    EXPECT_EQ(nic.get_device_id(), 0);
    EXPECT_EQ(nic.get_name(), "enp226s0");
}

TEST_F(nic_device_test_interface, discover_samples_a_nic_whose_netdev_is_unavailable)
{
    constexpr auto k_names = std::to_array<std::string_view>({ "tx_bytes" });
    const auto     stats   = stats_of(k_names);
    EXPECT_CALL(*m_backend, get_nic_asic_info())
        .Times(1)
        .WillOnce(Return(asic_info{ .vendor_name = "AMD", .device_id = k_device_id }));
    EXPECT_CALL(*m_backend, get_nic_port_info())
        .Times(1)
        .WillOnce(Throw(std::runtime_error("get_nic_port_info failed")));
    EXPECT_CALL(*m_backend, get_nic_pci_address())
        .Times(1)
        .WillOnce(Return(k_pci_address));
    expect_rdma_ports(*m_backend, { port_at(0, "enp226s0") });
    expect_port_reads(*m_backend, 0, 1, stats);

    auto nic = make_device();

    EXPECT_EQ(nic.discover(counter_selection::parse("all"), k_every_port).outcome,
              discovery_outcome::sampled);
    EXPECT_THAT(nic.get_name(), IsEmpty());
    EXPECT_EQ(nic.get_display_name(), k_pci_bdf);
}

TEST_F(nic_device_test_interface, sample_ports_stamps_each_port_when_its_read_returns)
{
    constexpr auto k_names = std::to_array<std::string_view>({ "rx_bytes" });
    const auto     stats   = stats_of(k_names);
    expect_identity(*m_backend);
    expect_rdma_ports(*m_backend, { port_at(0, "eth0"), port_at(1, "eth1") });
    expect_port_reads(*m_backend, 0, 2, stats);
    expect_port_reads(*m_backend, 1, 2, stats);

    auto nic = make_device();
    ASSERT_EQ(nic.discover(counter_selection::parse("all"), k_every_port).outcome,
              discovery_outcome::sampled);
    nic.bind_agent(k_agent_index);
    const auto& samples = nic.sample_ports();

    ASSERT_EQ(samples.size(), 2U);
    EXPECT_EQ(samples[0].timestamp, fake_clock::k_step);
    EXPECT_EQ(samples[1].timestamp, 2 * fake_clock::k_step);
    EXPECT_EQ(samples[0].device_id, k_agent_index);
    EXPECT_EQ(samples[1].device_id, k_agent_index);
}

TEST_F(nic_device_test_interface, sample_ports_stores_the_selected_counters_by_id)
{
    constexpr std::uint64_t k_tx_bytes = 7000;
    constexpr std::uint64_t k_rx_pkts  = 30;
    constexpr std::uint64_t k_rx_bytes = 5000;
    const auto              stats      = std::to_array<stat_view>({
        { .name = "tx_bytes", .value = k_tx_bytes },
        { .name = "rx_pkts", .value = k_rx_pkts },
        { .name = "rx_bytes", .value = k_rx_bytes },
    });
    expect_identity(*m_backend);
    expect_rdma_ports(*m_backend, { port_at(0, "eth0") });
    expect_port_reads(*m_backend, 0, 2, stats);

    auto nic = make_device();
    ASSERT_EQ(nic.discover(counter_selection::parse("[tr]x_bytes"), k_every_port).outcome,
              discovery_outcome::sampled);
    nic.bind_agent(k_agent_index);
    const auto& samples = nic.sample_ports();

    ASSERT_EQ(samples.size(), 1U);
    EXPECT_THAT(samples[0].entries, ElementsAre(is_counter_value(1, k_tx_bytes),
                                                is_counter_value(0, k_rx_bytes)));
}

TEST_F(nic_device_test_interface, sample_ports_stores_nothing_for_a_port_whose_read_fails)
{
    // The read before the failure succeeds, so a stale read buffer would show.
    constexpr std::uint64_t k_value = 42;
    const auto              stats =
        std::to_array<stat_view>({ { .name = "rx_bytes", .value = k_value } });
    expect_identity(*m_backend);
    expect_rdma_ports(*m_backend, { port_at(0, "eth0"), port_at(1, "eth1") });
    EXPECT_CALL(*m_backend, read_nic_rdma_port_statistics(0))
        .Times(4)
        .WillOnce(Return(std::span<const stat_view>{ stats }))
        .WillOnce(Return(std::span<const stat_view>{ stats }))
        .WillRepeatedly(Throw(std::runtime_error("read failed")));
    expect_port_reads(*m_backend, 1, 4, stats);

    auto nic = make_device();
    ASSERT_EQ(nic.discover(counter_selection::parse("all"), k_every_port).outcome,
              discovery_outcome::sampled);
    nic.bind_agent(k_agent_index);
    static_cast<void>(nic.sample_ports());
    ::testing::internal::CaptureStdout();
    const std::vector<port_sample> after_failure = nic.sample_ports();
    static_cast<void>(nic.sample_ports());
    const auto log_lines = delimit(::testing::internal::GetCapturedStdout(), "\n");

    ASSERT_EQ(after_failure.size(), 2U);
    EXPECT_THAT(after_failure[0].entries, IsEmpty());
    EXPECT_THAT(after_failure[1].entries, ElementsAre(is_counter_value(1, k_value)));
    EXPECT_THAT(log_lines, Contains(HasSubstr("reading RDMA port 0 failed")).Times(1));
}

TEST_F(nic_device_test_interface, sample_ports_throws_when_every_port_read_fails)
{
    constexpr auto k_names = std::to_array<std::string_view>({ "rx_bytes" });
    const auto     stats   = stats_of(k_names);
    expect_identity(*m_backend);
    expect_rdma_ports(*m_backend, { port_at(0, "eth0") });
    EXPECT_CALL(*m_backend, read_nic_rdma_port_statistics(0))
        .Times(2)
        .WillOnce(Return(std::span<const stat_view>{ stats }))
        .WillOnce(Throw(std::runtime_error("read failed")));

    auto nic = make_device();
    ASSERT_EQ(nic.discover(counter_selection::parse("all"), k_every_port).outcome,
              discovery_outcome::sampled);
    nic.bind_agent(k_agent_index);

    EXPECT_THROW(static_cast<void>(nic.sample_ports()), std::runtime_error);
}

TEST_F(nic_device_test_interface,
       sample_ports_warns_once_about_a_counter_new_since_discovery)
{
    constexpr std::uint64_t k_value = 42;
    const auto discovery_stats = std::to_array<stat_view>({ { .name = "rx_bytes" } });
    const auto sample_stats    = std::to_array<stat_view>({
        { .name = "rx_bytes", .value = k_value },
        { .name = "rx_new", .value = k_value },
    });
    expect_identity(*m_backend);
    expect_rdma_ports(*m_backend, { port_at(0, "eth0") });
    EXPECT_CALL(*m_backend, read_nic_rdma_port_statistics(0))
        .Times(3)
        .WillOnce(Return(std::span<const stat_view>{ discovery_stats }))
        .WillRepeatedly(Return(std::span<const stat_view>{ sample_stats }));

    auto nic = make_device();
    ASSERT_EQ(nic.discover(counter_selection::parse("all"), k_every_port).outcome,
              discovery_outcome::sampled);
    nic.bind_agent(k_agent_index);
    ::testing::internal::CaptureStdout();
    const std::vector<port_sample> first = nic.sample_ports();
    static_cast<void>(nic.sample_ports());
    const auto log_lines = delimit(::testing::internal::GetCapturedStdout(), "\n");

    ASSERT_EQ(first.size(), 1U);
    EXPECT_THAT(first[0].entries, ElementsAre(is_counter_value(0, k_value)));
    EXPECT_THAT(log_lines, Contains(HasSubstr("reports counter 'rx_new'")).Times(1));
}

TEST_F(nic_device_test_interface, sample_ports_throws_logic_error_without_an_agent)
{
    constexpr auto k_names = std::to_array<std::string_view>({ "rx_bytes" });
    const auto     stats   = stats_of(k_names);
    expect_identity(*m_backend);
    expect_rdma_ports(*m_backend, { port_at(0, "eth0") });
    expect_port_reads(*m_backend, 0, 1, stats);

    auto nic = make_device();
    ASSERT_EQ(nic.discover(counter_selection::parse("all"), k_every_port).outcome,
              discovery_outcome::sampled);

    EXPECT_THROW(static_cast<void>(nic.sample_ports()), std::logic_error);
}

}  // namespace rocprofsys::pmc::collectors::nic::testing
