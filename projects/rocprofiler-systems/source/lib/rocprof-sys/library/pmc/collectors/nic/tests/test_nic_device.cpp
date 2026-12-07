// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "library/pmc/collectors/nic/device.hpp"
#include "library/pmc/collectors/nic/types.hpp"
#include "mock_nic_backend.hpp"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>

using namespace rocprofsys::pmc::collectors::nic;
using ::testing::Return;
using ::testing::StrictMock;
using ::testing::Throw;

using MockBackend = StrictMock<rocprofsys::backends::amd_smi::testing::mock_nic_backend>;

namespace rocprofsys::pmc::collectors::nic::testing
{

constexpr pci_address   k_pci_address{ .domain = 0x0001, .location_id = 0x8601 };
constexpr const char*   k_pci_bdf   = "0001:86:00.1";  // k_pci_address, decoded
constexpr std::uint16_t k_device_id = 0x1760;

constexpr auto k_zero_stats = std::to_array<stat_view>({
    { .name = "rx_rdma_ucast_bytes", .value = 0 },
    { .name = "tx_rdma_ucast_bytes", .value = 0 },
    { .name = "rx_rdma_ucast_pkts", .value = 0 },
    { .name = "tx_rdma_ucast_pkts", .value = 0 },
    { .name = "rx_rdma_cnp_pkts", .value = 0 },
    { .name = "tx_rdma_cnp_pkts", .value = 0 },
    { .name = "tx_rdma_ack_timeout", .value = 0 },
    { .name = "resp_tx_pkt_seq_err", .value = 0 },
    { .name = "req_rx_pkt_seq_err", .value = 0 },
    { .name = "req_rx_impl_nak_seq_err", .value = 0 },
});

// Distinct per-counter values, so a counter copied into the wrong field shows.
constexpr std::uint64_t k_rx_bytes           = 1000000;
constexpr std::uint64_t k_tx_bytes           = 2000000;
constexpr std::uint64_t k_rx_pkts            = 5000;
constexpr std::uint64_t k_tx_pkts            = 6000;
constexpr std::uint64_t k_rx_cnp_pkts        = 100;
constexpr std::uint64_t k_tx_cnp_pkts        = 200;
constexpr std::uint64_t k_tx_ack_timeout     = 50;
constexpr std::uint64_t k_resp_tx_seq_err    = 150;
constexpr std::uint64_t k_req_rx_seq_err     = 250;
constexpr std::uint64_t k_req_rx_nak_seq_err = 350;

constexpr auto k_sample_stats = std::to_array<stat_view>({
    { .name = "rx_rdma_ucast_bytes", .value = k_rx_bytes },
    { .name = "tx_rdma_ucast_bytes", .value = k_tx_bytes },
    { .name = "rx_rdma_ucast_pkts", .value = k_rx_pkts },
    { .name = "tx_rdma_ucast_pkts", .value = k_tx_pkts },
    { .name = "rx_rdma_cnp_pkts", .value = k_rx_cnp_pkts },
    { .name = "tx_rdma_cnp_pkts", .value = k_tx_cnp_pkts },
    { .name = "tx_rdma_ack_timeout", .value = k_tx_ack_timeout },
    { .name = "resp_tx_pkt_seq_err", .value = k_resp_tx_seq_err },
    { .name = "req_rx_pkt_seq_err", .value = k_req_rx_seq_err },
    { .name = "req_rx_impl_nak_seq_err", .value = k_req_rx_nak_seq_err },
});

constexpr auto k_stats_with_unknown_names = std::to_array<stat_view>({
    { .name = "rx_rdma_ucast_bytes", .value = k_rx_bytes },
    { .name = "unknown_stat_1", .value = 9999 },
    { .name = "tx_rdma_ucast_bytes", .value = k_tx_bytes },
    { .name = "some_other_counter", .value = 8888 },
});

constexpr auto k_partial_stats = std::to_array<stat_view>({
    { .name = "rx_rdma_ucast_bytes", .value = k_rx_bytes },
    { .name = "tx_rdma_cnp_pkts", .value = k_tx_cnp_pkts },
});

constexpr auto k_single_stat = std::to_array<stat_view>({
    { .name = "rx_rdma_ucast_bytes", .value = 0 },
});

/**
 * @brief Test fixture for NIC device tests.
 */
class NicDeviceTest : public ::testing::Test
{
protected:
    std::shared_ptr<MockBackend> mock_backend;
    size_t                       test_index = 0;

    void SetUp() override { mock_backend = std::make_shared<MockBackend>(); }

    // Construction reads each of these exactly once.
    void expect_identity(const std::string& netdev      = "enp226s0",
                         const std::string& vendor_name = "AMD")
    {
        EXPECT_CALL(*mock_backend, get_nic_asic_info())
            .Times(1)
            .WillOnce(Return(
                asic_info{ .vendor_name = vendor_name, .device_id = k_device_id }));
        EXPECT_CALL(*mock_backend, get_nic_port_info())
            .Times(1)
            .WillOnce(Return(port_info{ .device_name = netdev }));
        EXPECT_CALL(*mock_backend, get_nic_pci_address())
            .Times(1)
            .WillOnce(Return(k_pci_address));
    }

    // A NIC with one RDMA port, as each Thor2 NIC has.
    static rdma_info one_rdma_port()
    {
        return rdma_info{ .ports = { { .index       = 0,
                                       .rdma_device = "rocep226s0",
                                       .port_number = 1,
                                       .netdev      = "enp226s0" } } };
    }

    void expect_rdma_info(const rdma_info& info)
    {
        EXPECT_CALL(*mock_backend, get_nic_rdma_info()).Times(1).WillOnce(Return(info));
    }

    void expect_port_reads(int times, std::span<const stat_view> stats)
    {
        EXPECT_CALL(*mock_backend, read_nic_rdma_port_statistics(0))
            .Times(times)
            .WillRepeatedly(Return(stats));
    }
};

TEST_F(NicDeviceTest, DeviceIsSupported_WhenRdmaAvailable)
{
    expect_identity();
    expect_rdma_info(one_rdma_port());
    expect_port_reads(1, k_zero_stats);

    device<MockBackend> dev(mock_backend, test_index);

    EXPECT_TRUE(dev.discover());
    EXPECT_EQ(dev.get_index(), test_index);
    EXPECT_EQ(dev.get_name(), "enp226s0");
    EXPECT_EQ(dev.get_display_name(), "enp226s0");
    EXPECT_EQ(dev.get_device_id(), k_device_id);
    EXPECT_EQ(dev.get_vendor_name(), "AMD");
    EXPECT_EQ(dev.get_pci_address().domain, k_pci_address.domain);
    EXPECT_EQ(dev.get_pci_address().location_id, k_pci_address.location_id);
}

TEST_F(NicDeviceTest, Construction_ReadsOnlyIdentity)
{
    // StrictMock: reading RDMA information or counters here fails the test.
    expect_identity();

    const device<MockBackend> dev(mock_backend, test_index);

    EXPECT_EQ(dev.get_name(), "enp226s0");
    EXPECT_EQ(dev.get_display_name(), "enp226s0");
    EXPECT_EQ(dev.get_device_id(), k_device_id);
    EXPECT_EQ(dev.get_vendor_name(), "AMD");
}

TEST_F(NicDeviceTest, DeviceIsNotSupported_WhenPciAddressThrows)
{
    EXPECT_CALL(*mock_backend, get_nic_asic_info())
        .Times(1)
        .WillOnce(Return(asic_info{ .vendor_name = "AMD", .device_id = k_device_id }));
    EXPECT_CALL(*mock_backend, get_nic_port_info())
        .Times(1)
        .WillOnce(Return(port_info{ "enp226s0" }));
    EXPECT_CALL(*mock_backend, get_nic_pci_address())
        .Times(1)
        .WillOnce(Throw(std::runtime_error("amdsmi_get_nic_bus_info failed")));

    device<MockBackend> dev(mock_backend, test_index);

    EXPECT_FALSE(dev.discover());
    EXPECT_THROW(static_cast<void>(dev.get_pci_address()), std::bad_optional_access);
}

TEST_F(NicDeviceTest, DeviceIsNotSupported_WhenNoRdma)
{
    expect_identity("eth0", "Unknown");
    EXPECT_CALL(*mock_backend, get_nic_rdma_info())
        .Times(1)
        .WillOnce(Throw(std::runtime_error("get_nic_rdma_dev_info failed: 2")));

    device<MockBackend> dev(mock_backend, test_index);

    EXPECT_FALSE(dev.discover());
}

TEST_F(NicDeviceTest, GetSupportedMetrics_AllEnabled)
{
    expect_identity();
    expect_rdma_info(one_rdma_port());
    expect_port_reads(1, k_zero_stats);

    device<MockBackend> dev(mock_backend, test_index);
    ASSERT_TRUE(dev.discover());
    auto const supported = dev.get_supported_metrics();

    EXPECT_TRUE(supported.bits.rx_rdma_ucast_bytes);
    EXPECT_TRUE(supported.bits.tx_rdma_ucast_bytes);
    EXPECT_TRUE(supported.bits.rx_rdma_ucast_pkts);
    EXPECT_TRUE(supported.bits.tx_rdma_ucast_pkts);
    EXPECT_TRUE(supported.bits.rx_rdma_cnp_pkts);
    EXPECT_TRUE(supported.bits.tx_rdma_cnp_pkts);
    EXPECT_TRUE(supported.bits.tx_rdma_ack_timeout);
    EXPECT_TRUE(supported.bits.resp_tx_pkt_seq_err);
    EXPECT_TRUE(supported.bits.req_rx_pkt_seq_err);
    EXPECT_TRUE(supported.bits.req_rx_impl_nak_seq_err);
}

TEST_F(NicDeviceTest, GetNicMetrics_ReturnsCorrectValues)
{
    expect_identity();
    expect_rdma_info(one_rdma_port());
    expect_port_reads(2, k_sample_stats);

    device<MockBackend> dev(mock_backend, test_index);
    ASSERT_TRUE(dev.discover());
    auto const sampled = dev.get_nic_metrics();

    EXPECT_EQ(sampled.rx_rdma_ucast_bytes, k_rx_bytes);
    EXPECT_EQ(sampled.tx_rdma_ucast_bytes, k_tx_bytes);
    EXPECT_EQ(sampled.rx_rdma_ucast_pkts, k_rx_pkts);
    EXPECT_EQ(sampled.tx_rdma_ucast_pkts, k_tx_pkts);
    EXPECT_EQ(sampled.rx_rdma_cnp_pkts, k_rx_cnp_pkts);
    EXPECT_EQ(sampled.tx_rdma_cnp_pkts, k_tx_cnp_pkts);
    EXPECT_EQ(sampled.tx_rdma_ack_timeout, k_tx_ack_timeout);
    EXPECT_EQ(sampled.resp_tx_pkt_seq_err, k_resp_tx_seq_err);
    EXPECT_EQ(sampled.req_rx_pkt_seq_err, k_req_rx_seq_err);
    EXPECT_EQ(sampled.req_rx_impl_nak_seq_err, k_req_rx_nak_seq_err);
}

TEST_F(NicDeviceTest, GetNicMetrics_ReturnsZeros_WhenNoRdmaPorts)
{
    expect_identity("enp226s0", "Test Vendor");
    expect_rdma_info({});

    device<MockBackend> dev(mock_backend, test_index);

    EXPECT_FALSE(dev.discover());

    auto const sampled = dev.get_nic_metrics();
    EXPECT_EQ(sampled.rx_rdma_ucast_bytes, 0ULL);
    EXPECT_EQ(sampled.tx_rdma_ucast_bytes, 0ULL);
}

TEST_F(NicDeviceTest, GetNicMetrics_ReturnsZeros_WhenStatisticsQueryThrows)
{
    expect_identity();
    expect_rdma_info(one_rdma_port());
    EXPECT_CALL(*mock_backend, read_nic_rdma_port_statistics(0))
        .Times(2)
        .WillOnce(Return(std::span<const stat_view>{ k_zero_stats }))
        .WillOnce(Throw(std::runtime_error("stats query failed")));

    device<MockBackend> dev(mock_backend, test_index);
    EXPECT_TRUE(dev.discover());

    auto const sampled = dev.get_nic_metrics();
    EXPECT_EQ(sampled.rx_rdma_ucast_bytes, 0ULL);
    EXPECT_EQ(sampled.tx_rdma_ucast_bytes, 0ULL);
    EXPECT_EQ(sampled.rx_rdma_ucast_pkts, 0ULL);
    EXPECT_EQ(sampled.tx_rdma_ucast_pkts, 0ULL);
    EXPECT_EQ(sampled.rx_rdma_cnp_pkts, 0ULL);
    EXPECT_EQ(sampled.tx_rdma_cnp_pkts, 0ULL);
    EXPECT_EQ(sampled.tx_rdma_ack_timeout, 0ULL);
    EXPECT_EQ(sampled.resp_tx_pkt_seq_err, 0ULL);
    EXPECT_EQ(sampled.req_rx_pkt_seq_err, 0ULL);
    EXPECT_EQ(sampled.req_rx_impl_nak_seq_err, 0ULL);
}

TEST_F(NicDeviceTest, GetNicMetrics_IgnoresUnknownStatNames)
{
    expect_identity();
    expect_rdma_info(one_rdma_port());
    expect_port_reads(2, k_stats_with_unknown_names);

    device<MockBackend> dev(mock_backend, test_index);
    ASSERT_TRUE(dev.discover());
    auto const sampled = dev.get_nic_metrics();

    EXPECT_EQ(sampled.rx_rdma_ucast_bytes, k_rx_bytes);
    EXPECT_EQ(sampled.tx_rdma_ucast_bytes, k_tx_bytes);
    EXPECT_EQ(sampled.rx_rdma_ucast_pkts, 0ULL);
    EXPECT_EQ(sampled.tx_rdma_ucast_pkts, 0ULL);
    EXPECT_EQ(sampled.rx_rdma_cnp_pkts, 0ULL);
    EXPECT_EQ(sampled.tx_rdma_cnp_pkts, 0ULL);
    EXPECT_EQ(sampled.tx_rdma_ack_timeout, 0ULL);
    EXPECT_EQ(sampled.resp_tx_pkt_seq_err, 0ULL);
    EXPECT_EQ(sampled.req_rx_pkt_seq_err, 0ULL);
    EXPECT_EQ(sampled.req_rx_impl_nak_seq_err, 0ULL);
}

TEST_F(NicDeviceTest, GetNicMetrics_HandlesPartialStats)
{
    expect_identity();
    expect_rdma_info(one_rdma_port());
    expect_port_reads(2, k_partial_stats);

    device<MockBackend> dev(mock_backend, test_index);
    ASSERT_TRUE(dev.discover());
    auto const sampled = dev.get_nic_metrics();

    EXPECT_EQ(sampled.rx_rdma_ucast_bytes, k_rx_bytes);
    EXPECT_EQ(sampled.tx_rdma_cnp_pkts, k_tx_cnp_pkts);
    EXPECT_EQ(sampled.tx_rdma_ucast_bytes, 0ULL);
    EXPECT_EQ(sampled.rx_rdma_ucast_pkts, 0ULL);
    EXPECT_EQ(sampled.tx_rdma_ucast_pkts, 0ULL);
    EXPECT_EQ(sampled.rx_rdma_cnp_pkts, 0ULL);
    EXPECT_EQ(sampled.tx_rdma_ack_timeout, 0ULL);
    EXPECT_EQ(sampled.resp_tx_pkt_seq_err, 0ULL);
    EXPECT_EQ(sampled.req_rx_pkt_seq_err, 0ULL);
    EXPECT_EQ(sampled.req_rx_impl_nak_seq_err, 0ULL);
}

TEST_F(NicDeviceTest, DeviceInitializes_WhenAsicInfoThrows)
{
    EXPECT_CALL(*mock_backend, get_nic_asic_info())
        .Times(1)
        .WillOnce(Throw(std::runtime_error("get_nic_asic_info failed")));
    EXPECT_CALL(*mock_backend, get_nic_port_info())
        .Times(1)
        .WillOnce(Return(port_info{ "enp226s0" }));
    EXPECT_CALL(*mock_backend, get_nic_pci_address())
        .Times(1)
        .WillOnce(Return(k_pci_address));
    expect_rdma_info(one_rdma_port());
    expect_port_reads(1, k_single_stat);

    device<MockBackend> dev(mock_backend, test_index);

    EXPECT_TRUE(dev.discover());
    EXPECT_EQ(dev.get_device_id(), 0);
    EXPECT_TRUE(dev.get_vendor_name().empty());
    EXPECT_EQ(dev.get_name(), "enp226s0");
}

TEST_F(NicDeviceTest, DeviceInitializes_WhenPortInfoThrows)
{
    EXPECT_CALL(*mock_backend, get_nic_asic_info())
        .Times(1)
        .WillOnce(Return(asic_info{ .vendor_name = "AMD", .device_id = k_device_id }));
    EXPECT_CALL(*mock_backend, get_nic_port_info())
        .Times(1)
        .WillOnce(Throw(std::runtime_error("get_nic_port_info failed")));
    EXPECT_CALL(*mock_backend, get_nic_pci_address())
        .Times(1)
        .WillOnce(Return(k_pci_address));
    expect_rdma_info(one_rdma_port());
    expect_port_reads(1, k_single_stat);

    device<MockBackend> dev(mock_backend, test_index);

    EXPECT_TRUE(dev.discover());
    EXPECT_TRUE(dev.get_name().empty());
    // Without a netdev the PCI address names the NIC, so its agent is never nameless.
    EXPECT_EQ(dev.get_display_name(), k_pci_bdf);
    EXPECT_EQ(dev.get_device_id(), k_device_id);
    EXPECT_EQ(dev.get_vendor_name(), "AMD");
}

TEST_F(NicDeviceTest, DeviceNotSupported_WhenStatsEmpty)
{
    expect_identity();
    expect_rdma_info(one_rdma_port());
    expect_port_reads(1, {});

    device<MockBackend> dev(mock_backend, test_index);

    EXPECT_FALSE(dev.discover());
}

}  // namespace rocprofsys::pmc::collectors::nic::testing
