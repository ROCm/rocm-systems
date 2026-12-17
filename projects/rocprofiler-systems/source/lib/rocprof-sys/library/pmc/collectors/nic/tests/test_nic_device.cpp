// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "library/pmc/collectors/nic/device.hpp"
#include "library/pmc/collectors/nic/types.hpp"
#include "mock_nic_backend.hpp"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <cstdint>
#include <stdexcept>

using namespace rocprofsys::pmc::collectors::nic;
using ::testing::AtLeast;
using ::testing::Return;
using ::testing::StrictMock;
using ::testing::Throw;

using MockBackend = StrictMock<rocprofsys::backends::amd_smi::testing::mock_nic_backend>;

namespace rocprofsys::pmc::collectors::nic::testing
{

constexpr pci_address   k_pci_address{ .domain = 0x0001, .location_id = 0x8601 };
constexpr const char*   k_pci_bdf   = "0001:86:00.1";  // k_pci_address, decoded
constexpr std::uint16_t k_device_id = 0x1760;

/**
 * @brief Test fixture for NIC device tests.
 */
class NicDeviceTest : public ::testing::Test
{
protected:
    std::shared_ptr<MockBackend> mock_backend;
    size_t                       test_index = 0;

    void SetUp() override { mock_backend = std::make_shared<MockBackend>(); }

    void expect_pci_address()
    {
        EXPECT_CALL(*mock_backend, get_nic_pci_address())
            .Times(1)
            .WillOnce(Return(k_pci_address));
    }

    void SetupBaseNicInfo()
    {
        EXPECT_CALL(*mock_backend, get_nic_asic_info())
            .Times(AtLeast(1))
            .WillRepeatedly(
                Return(asic_info{ .vendor_name = "AMD", .device_id = k_device_id }));

        EXPECT_CALL(*mock_backend, get_nic_port_info())
            .Times(AtLeast(1))
            .WillRepeatedly(Return(port_info{ "enp226s0" }));

        expect_pci_address();

        EXPECT_CALL(*mock_backend, get_nic_rdma_info())
            .Times(AtLeast(1))
            .WillRepeatedly(Return(rdma_info{ 1 }));
    }

    void SetupFullRdmaSupport()
    {
        SetupBaseNicInfo();

        EXPECT_CALL(*mock_backend, get_nic_rdma_port_statistics(0))
            .Times(AtLeast(1))
            .WillRepeatedly(Return(std::vector<stat_entry>{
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
            }));
    }

    void SetupStatisticsData()
    {
        SetupBaseNicInfo();

        EXPECT_CALL(*mock_backend, get_nic_rdma_port_statistics(0))
            .Times(AtLeast(1))
            .WillRepeatedly(Return(std::vector<stat_entry>{
                { .name = "rx_rdma_ucast_bytes", .value = 1000000 },
                { .name = "tx_rdma_ucast_bytes", .value = 2000000 },
                { .name = "rx_rdma_ucast_pkts", .value = 5000 },
                { .name = "tx_rdma_ucast_pkts", .value = 6000 },
                { .name = "rx_rdma_cnp_pkts", .value = 100 },
                { .name = "tx_rdma_cnp_pkts", .value = 200 },
                { .name = "tx_rdma_ack_timeout", .value = 50 },
                { .name = "resp_tx_pkt_seq_err", .value = 150 },
                { .name = "req_rx_pkt_seq_err", .value = 250 },
                { .name = "req_rx_impl_nak_seq_err", .value = 350 },
            }));
    }

    /**
     * @brief Configure mock to simulate no RDMA support.
     */
    void SetupNoRdmaSupport()
    {
        EXPECT_CALL(*mock_backend, get_nic_asic_info())
            .Times(AtLeast(1))
            .WillRepeatedly(
                Return(asic_info{ .vendor_name = "Unknown", .device_id = k_device_id }));

        EXPECT_CALL(*mock_backend, get_nic_port_info())
            .Times(AtLeast(1))
            .WillRepeatedly(Return(port_info{ "eth0" }));

        expect_pci_address();

        EXPECT_CALL(*mock_backend, get_nic_rdma_info())
            .Times(AtLeast(1))
            .WillRepeatedly(Throw(std::runtime_error("get_nic_rdma_dev_info failed: 2")));
    }
};

TEST_F(NicDeviceTest, DeviceIsSupported_WhenRdmaAvailable)
{
    SetupFullRdmaSupport();

    const device<MockBackend> dev(mock_backend, test_index);

    EXPECT_TRUE(dev.is_supported());
    EXPECT_EQ(dev.get_index(), test_index);
    EXPECT_EQ(dev.get_name(), "enp226s0");
    EXPECT_EQ(dev.get_display_name(), "enp226s0");
    EXPECT_EQ(dev.get_device_id(), k_device_id);
    EXPECT_EQ(dev.get_vendor_name(), "AMD");
    EXPECT_EQ(dev.get_pci_address().domain, k_pci_address.domain);
    EXPECT_EQ(dev.get_pci_address().location_id, k_pci_address.location_id);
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

    const device<MockBackend> dev(mock_backend, test_index);

    EXPECT_FALSE(dev.is_supported());
}

TEST_F(NicDeviceTest, DeviceIsNotSupported_WhenNoRdma)
{
    SetupNoRdmaSupport();

    const device<MockBackend> dev(mock_backend, test_index);

    EXPECT_FALSE(dev.is_supported());
}

TEST_F(NicDeviceTest, GetSupportedMetrics_AllEnabled)
{
    SetupFullRdmaSupport();

    const device<MockBackend> dev(mock_backend, test_index);
    auto const                supported = dev.get_supported_metrics();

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
    SetupStatisticsData();

    const device<MockBackend> dev(mock_backend, test_index);
    auto const                m = dev.get_nic_metrics();

    EXPECT_EQ(m.rx_rdma_ucast_bytes, 1000000ULL);
    EXPECT_EQ(m.tx_rdma_ucast_bytes, 2000000ULL);
    EXPECT_EQ(m.rx_rdma_ucast_pkts, 5000ULL);
    EXPECT_EQ(m.tx_rdma_ucast_pkts, 6000ULL);
    EXPECT_EQ(m.rx_rdma_cnp_pkts, 100ULL);
    EXPECT_EQ(m.tx_rdma_cnp_pkts, 200ULL);
    EXPECT_EQ(m.tx_rdma_ack_timeout, 50ULL);
    EXPECT_EQ(m.resp_tx_pkt_seq_err, 150ULL);
    EXPECT_EQ(m.req_rx_pkt_seq_err, 250ULL);
    EXPECT_EQ(m.req_rx_impl_nak_seq_err, 350ULL);
}

TEST_F(NicDeviceTest, GetNicMetrics_ReturnsZeros_WhenNoRdmaPorts)
{
    EXPECT_CALL(*mock_backend, get_nic_asic_info())
        .Times(AtLeast(1))
        .WillRepeatedly(
            Return(asic_info{ .vendor_name = "Test Vendor", .device_id = k_device_id }));

    EXPECT_CALL(*mock_backend, get_nic_port_info())
        .Times(AtLeast(1))
        .WillRepeatedly(Return(port_info{ "enp226s0" }));

    expect_pci_address();

    EXPECT_CALL(*mock_backend, get_nic_rdma_info())
        .Times(AtLeast(1))
        .WillRepeatedly(Return(rdma_info{ 0 }));

    const device<MockBackend> dev(mock_backend, test_index);

    EXPECT_FALSE(dev.is_supported());

    auto const m = dev.get_nic_metrics();
    EXPECT_EQ(m.rx_rdma_ucast_bytes, 0ULL);
    EXPECT_EQ(m.tx_rdma_ucast_bytes, 0ULL);
}

TEST_F(NicDeviceTest, GetNicMetrics_ReturnsZeros_WhenStatisticsQueryThrows)
{
    EXPECT_CALL(*mock_backend, get_nic_asic_info())
        .WillOnce(Return(asic_info{ .vendor_name = "AMD", .device_id = k_device_id }));

    EXPECT_CALL(*mock_backend, get_nic_port_info())
        .WillOnce(Return(port_info{ "enp226s0" }));

    expect_pci_address();

    EXPECT_CALL(*mock_backend, get_nic_rdma_info()).WillOnce(Return(rdma_info{ 1 }));

    EXPECT_CALL(*mock_backend, get_nic_rdma_port_statistics(0))
        .WillOnce(Return(std::vector<stat_entry>{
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
        }))
        .WillOnce(Throw(std::runtime_error("stats query failed")));

    const device<MockBackend> dev(mock_backend, test_index);
    EXPECT_TRUE(dev.is_supported());

    auto const m = dev.get_nic_metrics();
    EXPECT_EQ(m.rx_rdma_ucast_bytes, 0ULL);
    EXPECT_EQ(m.tx_rdma_ucast_bytes, 0ULL);
    EXPECT_EQ(m.rx_rdma_ucast_pkts, 0ULL);
    EXPECT_EQ(m.tx_rdma_ucast_pkts, 0ULL);
    EXPECT_EQ(m.rx_rdma_cnp_pkts, 0ULL);
    EXPECT_EQ(m.tx_rdma_cnp_pkts, 0ULL);
    EXPECT_EQ(m.tx_rdma_ack_timeout, 0ULL);
    EXPECT_EQ(m.resp_tx_pkt_seq_err, 0ULL);
    EXPECT_EQ(m.req_rx_pkt_seq_err, 0ULL);
    EXPECT_EQ(m.req_rx_impl_nak_seq_err, 0ULL);
}

TEST_F(NicDeviceTest, GetNicMetrics_IgnoresUnknownStatNames)
{
    SetupBaseNicInfo();

    EXPECT_CALL(*mock_backend, get_nic_rdma_port_statistics(0))
        .Times(AtLeast(1))
        .WillRepeatedly(Return(std::vector<stat_entry>{
            { .name = "rx_rdma_ucast_bytes", .value = 1000 },
            { .name = "unknown_stat_1", .value = 9999 },
            { .name = "tx_rdma_ucast_bytes", .value = 2000 },
            { .name = "some_other_counter", .value = 8888 },
        }));

    const device<MockBackend> dev(mock_backend, test_index);
    auto const                m = dev.get_nic_metrics();

    EXPECT_EQ(m.rx_rdma_ucast_bytes, 1000ULL);
    EXPECT_EQ(m.tx_rdma_ucast_bytes, 2000ULL);
    EXPECT_EQ(m.rx_rdma_ucast_pkts, 0ULL);
    EXPECT_EQ(m.tx_rdma_ucast_pkts, 0ULL);
    EXPECT_EQ(m.rx_rdma_cnp_pkts, 0ULL);
    EXPECT_EQ(m.tx_rdma_cnp_pkts, 0ULL);
    EXPECT_EQ(m.tx_rdma_ack_timeout, 0ULL);
    EXPECT_EQ(m.resp_tx_pkt_seq_err, 0ULL);
    EXPECT_EQ(m.req_rx_pkt_seq_err, 0ULL);
    EXPECT_EQ(m.req_rx_impl_nak_seq_err, 0ULL);
}

TEST_F(NicDeviceTest, GetNicMetrics_HandlesPartialStats)
{
    SetupBaseNicInfo();

    EXPECT_CALL(*mock_backend, get_nic_rdma_port_statistics(0))
        .Times(AtLeast(1))
        .WillRepeatedly(Return(std::vector<stat_entry>{
            { .name = "rx_rdma_ucast_bytes", .value = 500 },
            { .name = "tx_rdma_cnp_pkts", .value = 10 },
        }));

    const device<MockBackend> dev(mock_backend, test_index);
    auto const                m = dev.get_nic_metrics();

    EXPECT_EQ(m.rx_rdma_ucast_bytes, 500ULL);
    EXPECT_EQ(m.tx_rdma_cnp_pkts, 10ULL);
    EXPECT_EQ(m.tx_rdma_ucast_bytes, 0ULL);
    EXPECT_EQ(m.rx_rdma_ucast_pkts, 0ULL);
    EXPECT_EQ(m.tx_rdma_ucast_pkts, 0ULL);
    EXPECT_EQ(m.rx_rdma_cnp_pkts, 0ULL);
    EXPECT_EQ(m.tx_rdma_ack_timeout, 0ULL);
    EXPECT_EQ(m.resp_tx_pkt_seq_err, 0ULL);
    EXPECT_EQ(m.req_rx_pkt_seq_err, 0ULL);
    EXPECT_EQ(m.req_rx_impl_nak_seq_err, 0ULL);
}

TEST_F(NicDeviceTest, DeviceInitializes_WhenAsicInfoThrows)
{
    EXPECT_CALL(*mock_backend, get_nic_asic_info())
        .WillOnce(Throw(std::runtime_error("get_nic_asic_info failed")));

    EXPECT_CALL(*mock_backend, get_nic_port_info())
        .WillOnce(Return(port_info{ "enp226s0" }));

    expect_pci_address();

    EXPECT_CALL(*mock_backend, get_nic_rdma_info()).WillOnce(Return(rdma_info{ 1 }));

    EXPECT_CALL(*mock_backend, get_nic_rdma_port_statistics(0))
        .WillOnce(Return(std::vector<stat_entry>{
            { .name = "rx_rdma_ucast_bytes", .value = 0 },
        }));

    const device<MockBackend> dev(mock_backend, test_index);

    EXPECT_TRUE(dev.is_supported());
    EXPECT_EQ(dev.get_device_id(), 0);
    EXPECT_TRUE(dev.get_vendor_name().empty());
    EXPECT_EQ(dev.get_name(), "enp226s0");
}

TEST_F(NicDeviceTest, DeviceInitializes_WhenPortInfoThrows)
{
    EXPECT_CALL(*mock_backend, get_nic_asic_info())
        .WillOnce(Return(asic_info{ .vendor_name = "AMD", .device_id = k_device_id }));

    EXPECT_CALL(*mock_backend, get_nic_port_info())
        .WillOnce(Throw(std::runtime_error("get_nic_port_info failed")));

    expect_pci_address();

    EXPECT_CALL(*mock_backend, get_nic_rdma_info()).WillOnce(Return(rdma_info{ 1 }));

    EXPECT_CALL(*mock_backend, get_nic_rdma_port_statistics(0))
        .WillOnce(Return(std::vector<stat_entry>{
            { .name = "rx_rdma_ucast_bytes", .value = 0 },
        }));

    const device<MockBackend> dev(mock_backend, test_index);

    EXPECT_TRUE(dev.is_supported());
    EXPECT_TRUE(dev.get_name().empty());
    // Without a netdev the PCI address names the NIC, so its agent is never nameless.
    EXPECT_EQ(dev.get_display_name(), k_pci_bdf);
    EXPECT_EQ(dev.get_device_id(), k_device_id);
    EXPECT_EQ(dev.get_vendor_name(), "AMD");
}

TEST_F(NicDeviceTest, DeviceNotSupported_WhenStatsEmpty)
{
    SetupBaseNicInfo();

    EXPECT_CALL(*mock_backend, get_nic_rdma_port_statistics(0))
        .Times(AtLeast(1))
        .WillRepeatedly(Return(std::vector<stat_entry>{}));

    const device<MockBackend> dev(mock_backend, test_index);

    EXPECT_FALSE(dev.is_supported());
}

}  // namespace rocprofsys::pmc::collectors::nic::testing
