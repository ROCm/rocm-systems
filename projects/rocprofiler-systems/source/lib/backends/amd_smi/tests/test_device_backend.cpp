// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "backends/amd_smi/backend.hpp"
#include "backends/amd_smi/device.hpp"
#include "backends/amd_smi/nic_types.hpp"
#include "mock_wrapper.hpp"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <vector>

using ::testing::_;
using ::testing::AnyNumber;
using ::testing::DoAll;
using ::testing::HasSubstr;
using ::testing::InSequence;
using ::testing::IsNull;
using ::testing::NotNull;
using ::testing::Pointee;
using ::testing::Pointwise;
using ::testing::Return;
using ::testing::SetArgPointee;
using ::testing::SetArrayArgument;
using ::testing::StrictMock;

namespace rocprofsys::backends::amd_smi
{

using MockApi   = StrictMock<testing::gmock_backend_api>;
using factory_t = backend_factory<testing::mock_backend>;
using sut_t     = factory_t::backend_t;
using DeviceSut = device<sut_t>;

constexpr testing::mock_status_t k_ok     = testing::mock_backend::STATUS_SUCCESS;
constexpr testing::mock_status_t k_err    = 1;
constexpr std::uint64_t          k_handle = 0xABCDABCDULL;

class DeviceBackendTest : public ::testing::Test
{
protected:
    void SetUp() override
    {
        testing::g_mock_backend = std::make_unique<MockApi>();
        m_session               = std::make_shared<sut_t>();

        // get_metrics() always probes SDMA support via get_gpu_process_list.
        // Tests that verify specific SDMA behaviour override this with their own
        // EXPECT_CALL.
        EXPECT_CALL(*testing::g_mock_backend,
                    get_gpu_process_list(_, NotNull(), IsNull()))
            .Times(AnyNumber())
            .WillRepeatedly(Return(k_ok));
    }

    void TearDown() override { testing::g_mock_backend.reset(); }

    std::shared_ptr<sut_t> m_session;
};

// ── get_gpu_asic_info ─────────────────────────────────────────────────────────

TEST_F(DeviceBackendTest, get_gpu_asic_info_maps_market_name_to_product_name)
{
    const testing::mock_asic_info_t raw{ .market_name = "Radeon RX 7900 XTX",
                                         .vendor_name = "AMD" };
    EXPECT_CALL(*testing::g_mock_backend, get_gpu_asic_info(k_handle, NotNull()))
        .WillOnce(DoAll(SetArgPointee<1>(raw), Return(k_ok)));

    const DeviceSut sut{ m_session, k_handle };
    const auto      info = sut.get_gpu_asic_info();
    EXPECT_EQ(info.product_name, "Radeon RX 7900 XTX");
    EXPECT_EQ(info.vendor_name, "AMD");
}

TEST_F(DeviceBackendTest, get_gpu_asic_info_throws_on_backend_error)
{
    EXPECT_CALL(*testing::g_mock_backend, get_gpu_asic_info(k_handle, _))
        .WillOnce(Return(k_err));

    const DeviceSut sut{ m_session, k_handle };
    EXPECT_THROW(static_cast<void>(sut.get_gpu_asic_info()), std::runtime_error);
}

TEST_F(DeviceBackendTest, get_gpu_asic_info_error_message_contains_function_name)
{
    EXPECT_CALL(*testing::g_mock_backend, get_gpu_asic_info(k_handle, _))
        .WillOnce(Return(k_err));

    const DeviceSut sut{ m_session, k_handle };
    EXPECT_THROW(
        {
            try
            {
                static_cast<void>(sut.get_gpu_asic_info());
            } catch(const std::runtime_error& ex)
            {
                EXPECT_THAT(ex.what(), HasSubstr("amdsmi_get_gpu_asic_info"));
                throw;
            }
        },
        std::runtime_error);
}

// ── get_bdf ───────────────────────────────────────────────────────────────

TEST_F(DeviceBackendTest, get_bdf_formats_canonical_string)
{
    testing::mock_bdf_t raw{};
    raw.domain_number   = 0x0000;
    raw.bus_number      = 0x03;
    raw.device_number   = 0x00;
    raw.function_number = 0x0;

    EXPECT_CALL(*testing::g_mock_backend, get_gpu_device_bdf(k_handle, NotNull()))
        .WillOnce(DoAll(SetArgPointee<1>(raw), Return(k_ok)));

    const DeviceSut sut{ m_session, k_handle };
    EXPECT_EQ(sut.get_bdf(), "0000:03:00.0");
}

TEST_F(DeviceBackendTest, get_bdf_throws_on_backend_error)
{
    EXPECT_CALL(*testing::g_mock_backend, get_gpu_device_bdf(k_handle, _))
        .WillOnce(Return(k_err));

    const DeviceSut sut{ m_session, k_handle };
    EXPECT_THROW(static_cast<void>(sut.get_bdf()), std::runtime_error);
}

// ── get_metrics — power ───────────────────────────────────────────────────

TEST_F(DeviceBackendTest, get_metrics_maps_power_fields)
{
    testing::mock_gpu_metrics_t raw{};
    raw.current_socket_power = 150;
    raw.average_socket_power = 120;

    EXPECT_CALL(*testing::g_mock_backend, get_metrics_info(k_handle, NotNull()))
        .WillOnce(DoAll(SetArgPointee<1>(raw), Return(k_ok)));

    const DeviceSut sut{ m_session, k_handle };
    const auto      m = sut.get_metrics();
    EXPECT_EQ(m.current_socket_power, 150U);
    EXPECT_EQ(m.average_socket_power, 120U);
}

// ── get_metrics — temperature ────────────────────────────────────────────

TEST_F(DeviceBackendTest, get_metrics_maps_temperature_fields)
{
    testing::mock_gpu_metrics_t raw{};
    raw.temperature_hotspot = 85;
    raw.temperature_edge    = 72;

    EXPECT_CALL(*testing::g_mock_backend, get_metrics_info(k_handle, NotNull()))
        .WillOnce(DoAll(SetArgPointee<1>(raw), Return(k_ok)));

    const DeviceSut sut{ m_session, k_handle };
    const auto      m = sut.get_metrics();
    EXPECT_EQ(m.hotspot_temperature, 85U);
    EXPECT_EQ(m.edge_temperature, 72U);
}

// ── get_metrics — activity ────────────────────────────────────────────────

TEST_F(DeviceBackendTest, get_metrics_maps_activity_fields)
{
    testing::mock_gpu_metrics_t raw{};
    raw.average_gfx_activity = 80;
    raw.average_umc_activity = 40;
    raw.average_mm_activity  = 60;

    EXPECT_CALL(*testing::g_mock_backend, get_metrics_info(k_handle, NotNull()))
        .WillOnce(DoAll(SetArgPointee<1>(raw), Return(k_ok)));

    const DeviceSut sut{ m_session, k_handle };
    const auto      m = sut.get_metrics();
    EXPECT_EQ(m.gfx_activity, 80U);
    EXPECT_EQ(m.umc_activity, 40U);
    EXPECT_EQ(m.mm_activity, 60U);
}

// ── get_metrics — PCIe ────────────────────────────────────────────────────

TEST_F(DeviceBackendTest, get_metrics_pcie_fields_zeroed_when_sentinel)
{
    // mock_gpu_metrics_t default-initialises all pcie fields to sentinel values
    const testing::mock_gpu_metrics_t raw{};

    EXPECT_CALL(*testing::g_mock_backend, get_metrics_info(k_handle, NotNull()))
        .WillOnce(DoAll(SetArgPointee<1>(raw), Return(k_ok)));

    const DeviceSut sut{ m_session, k_handle };
    const auto      m = sut.get_metrics();
    EXPECT_EQ(m.pcie.link.width, 0U);
    EXPECT_EQ(m.pcie.link.speed, 0U);
    EXPECT_EQ(m.pcie.bandwidth.acc, 0U);
    EXPECT_EQ(m.pcie.bandwidth.inst, 0U);
}

TEST_F(DeviceBackendTest, get_metrics_pcie_fields_populated_when_supported)
{
    testing::mock_gpu_metrics_t raw{};
    raw.pcie_link_width     = 16;
    raw.pcie_link_speed     = 32;
    raw.pcie_bandwidth_acc  = 10000;
    raw.pcie_bandwidth_inst = 9000;

    EXPECT_CALL(*testing::g_mock_backend, get_metrics_info(k_handle, NotNull()))
        .WillOnce(DoAll(SetArgPointee<1>(raw), Return(k_ok)));

    const DeviceSut sut{ m_session, k_handle };
    const auto      m = sut.get_metrics();
    EXPECT_EQ(m.pcie.link.width, 16U);
    EXPECT_EQ(m.pcie.link.speed, 32U);
    EXPECT_EQ(m.pcie.bandwidth.acc, 10000U);
    EXPECT_EQ(m.pcie.bandwidth.inst, 9000U);
}

// ── get_metrics — XGMI ───────────────────────────────────────────────────

TEST_F(DeviceBackendTest, get_metrics_xgmi_link_zeroed_when_sentinel)
{
    // xgmi_link_width and xgmi_link_speed default to 0xFFFF in mock_gpu_metrics_t
    const testing::mock_gpu_metrics_t raw{};

    EXPECT_CALL(*testing::g_mock_backend, get_metrics_info(k_handle, NotNull()))
        .WillOnce(DoAll(SetArgPointee<1>(raw), Return(k_ok)));

    const DeviceSut sut{ m_session, k_handle };
    const auto      m = sut.get_metrics();
    EXPECT_EQ(m.xgmi.link.width, 0U);
    EXPECT_EQ(m.xgmi.link.speed, 0U);
}

TEST_F(DeviceBackendTest, get_metrics_xgmi_link_populated_when_supported)
{
    testing::mock_gpu_metrics_t raw{};
    raw.xgmi_link_width = 2;
    raw.xgmi_link_speed = 25;

    EXPECT_CALL(*testing::g_mock_backend, get_metrics_info(k_handle, NotNull()))
        .WillOnce(DoAll(SetArgPointee<1>(raw), Return(k_ok)));

    const DeviceSut sut{ m_session, k_handle };
    const auto      m = sut.get_metrics();
    EXPECT_EQ(m.xgmi.link.width, 2U);
    EXPECT_EQ(m.xgmi.link.speed, 25U);
}

TEST_F(DeviceBackendTest, get_metrics_xgmi_data_acc_populated_when_supported)
{
    testing::mock_gpu_metrics_t raw{};
    raw.xgmi_read_data_acc[0]  = 1000;
    raw.xgmi_write_data_acc[0] = 2000;

    EXPECT_CALL(*testing::g_mock_backend, get_metrics_info(k_handle, NotNull()))
        .WillOnce(DoAll(SetArgPointee<1>(raw), Return(k_ok)));

    const DeviceSut sut{ m_session, k_handle };
    const auto      m = sut.get_metrics();
    EXPECT_EQ(m.xgmi.data_acc.read[0], 1000U);
    EXPECT_EQ(m.xgmi.data_acc.write[0], 2000U);
}

// ── get_metrics — clocks ─────────────────────────────────────────────────

TEST_F(DeviceBackendTest, get_metrics_clocks_zeroed_when_sentinel)
{
    // current_gfxclk and current_uclk default to 0xFFFF in mock_gpu_metrics_t
    const testing::mock_gpu_metrics_t raw{};

    EXPECT_CALL(*testing::g_mock_backend, get_metrics_info(k_handle, NotNull()))
        .WillOnce(DoAll(SetArgPointee<1>(raw), Return(k_ok)));

    const DeviceSut sut{ m_session, k_handle };
    const auto      m = sut.get_metrics();
    EXPECT_EQ(m.gfx_clock_mhz, 0U);
    EXPECT_EQ(m.mem_clock_mhz, 0U);
}

TEST_F(DeviceBackendTest, get_metrics_clocks_populated_when_supported)
{
    testing::mock_gpu_metrics_t raw{};
    raw.current_gfxclk = 2100;
    raw.current_uclk   = 1200;

    EXPECT_CALL(*testing::g_mock_backend, get_metrics_info(k_handle, NotNull()))
        .WillOnce(DoAll(SetArgPointee<1>(raw), Return(k_ok)));

    const DeviceSut sut{ m_session, k_handle };
    const auto      m = sut.get_metrics();
    EXPECT_EQ(m.gfx_clock_mhz, 2100U);
    EXPECT_EQ(m.mem_clock_mhz, 1200U);
}

// ── get_metrics — VCN / JPEG activity ────────────────────────────────────

TEST_F(DeviceBackendTest, get_metrics_vcn_activity_is_copied)
{
    testing::mock_gpu_metrics_t raw{};
    raw.vcn_activity[0] = 55;
    raw.vcn_activity[1] = 77;

    EXPECT_CALL(*testing::g_mock_backend, get_metrics_info(k_handle, NotNull()))
        .WillOnce(DoAll(SetArgPointee<1>(raw), Return(k_ok)));

    const DeviceSut sut{ m_session, k_handle };
    const auto      m = sut.get_metrics();
    EXPECT_EQ(m.vcn_activity[0], 55U);
    EXPECT_EQ(m.vcn_activity[1], 77U);
}

TEST_F(DeviceBackendTest, get_metrics_jpeg_activity_is_copied)
{
    testing::mock_gpu_metrics_t raw{};
    raw.jpeg_activity[0]  = 11;
    raw.jpeg_activity[31] = 22;

    EXPECT_CALL(*testing::g_mock_backend, get_metrics_info(k_handle, NotNull()))
        .WillOnce(DoAll(SetArgPointee<1>(raw), Return(k_ok)));

    const DeviceSut sut{ m_session, k_handle };
    const auto      m = sut.get_metrics();
    EXPECT_EQ(m.jpeg_activity[0], 11U);
    EXPECT_EQ(m.jpeg_activity[31], 22U);
}

TEST_F(DeviceBackendTest, get_metrics_xcp_vcn_busy_is_copied)
{
    testing::mock_gpu_metrics_t raw{};
    raw.xcp_stats[0].vcn_busy[0] = 33;
    raw.xcp_stats[0].vcn_busy[3] = 44;

    EXPECT_CALL(*testing::g_mock_backend, get_metrics_info(k_handle, NotNull()))
        .WillOnce(DoAll(SetArgPointee<1>(raw), Return(k_ok)));

    const DeviceSut sut{ m_session, k_handle };
    const auto      m = sut.get_metrics();
    EXPECT_EQ(m.xcp_stats[0].vcn_busy[0], 33U);
    EXPECT_EQ(m.xcp_stats[0].vcn_busy[3], 44U);
}

TEST_F(DeviceBackendTest, get_metrics_xcp_jpeg_busy_is_copied)
{
    testing::mock_gpu_metrics_t raw{};
    raw.xcp_stats[0].jpeg_busy[0]  = 55;
    raw.xcp_stats[0].jpeg_busy[39] = 66;

    EXPECT_CALL(*testing::g_mock_backend, get_metrics_info(k_handle, NotNull()))
        .WillOnce(DoAll(SetArgPointee<1>(raw), Return(k_ok)));

    const DeviceSut sut{ m_session, k_handle };
    const auto      m = sut.get_metrics();
    EXPECT_EQ(m.xcp_stats[0].jpeg_busy[0], 55U);
    EXPECT_EQ(m.xcp_stats[0].jpeg_busy[39], 66U);
}

// ── get_metrics — error handling ─────────────────────────────────────────

TEST_F(DeviceBackendTest, get_metrics_throws_on_backend_error)
{
    EXPECT_CALL(*testing::g_mock_backend, get_metrics_info(k_handle, _))
        .WillOnce(Return(k_err));

    const DeviceSut sut{ m_session, k_handle };
    EXPECT_THROW(static_cast<void>(sut.get_metrics()), std::runtime_error);
}

TEST_F(DeviceBackendTest, get_metrics_error_message_contains_function_name)
{
    EXPECT_CALL(*testing::g_mock_backend, get_metrics_info(k_handle, _))
        .WillOnce(Return(k_err));

    const DeviceSut sut{ m_session, k_handle };
    EXPECT_THROW(
        {
            try
            {
                static_cast<void>(sut.get_metrics());
            } catch(const std::runtime_error& ex)
            {
                EXPECT_THAT(ex.what(), HasSubstr("amdsmi_get_gpu_metrics_info"));
                throw;
            }
        },
        std::runtime_error);
}

// ── get_memory_usage ──────────────────────────────────────────────────────────

TEST_F(DeviceBackendTest, get_memory_usage_returns_reported_bytes)
{
    constexpr std::uint64_t k_bytes = 8ULL * 1024 * 1024 * 1024;
    EXPECT_CALL(*testing::g_mock_backend, get_memory_usage(k_handle, _, NotNull()))
        .WillOnce(DoAll(SetArgPointee<2>(k_bytes), Return(k_ok)));

    const DeviceSut sut{ m_session, k_handle };
    EXPECT_EQ(sut.get_memory_usage(), k_bytes);
}

TEST_F(DeviceBackendTest, get_memory_usage_passes_vram_type)
{
    constexpr auto k_vram = testing::mock_backend::MEM_TYPE_VRAM;
    EXPECT_CALL(*testing::g_mock_backend, get_memory_usage(k_handle, k_vram, _))
        .WillOnce(DoAll(SetArgPointee<2>(0U), Return(k_ok)));

    const DeviceSut sut{ m_session, k_handle };
    EXPECT_EQ(sut.get_memory_usage(), 0U);
}

TEST_F(DeviceBackendTest, get_memory_usage_throws_on_backend_error)
{
    EXPECT_CALL(*testing::g_mock_backend, get_memory_usage(k_handle, _, _))
        .WillOnce(Return(k_err));

    const DeviceSut sut{ m_session, k_handle };
    EXPECT_THROW(static_cast<void>(sut.get_memory_usage()), std::runtime_error);
}

TEST_F(DeviceBackendTest, get_memory_usage_error_message_contains_function_name)
{
    EXPECT_CALL(*testing::g_mock_backend, get_memory_usage(k_handle, _, _))
        .WillOnce(Return(k_err));

    const DeviceSut sut{ m_session, k_handle };
    EXPECT_THROW(
        {
            try
            {
                static_cast<void>(sut.get_memory_usage());
            } catch(const std::runtime_error& ex)
            {
                EXPECT_THAT(ex.what(), HasSubstr("amdsmi_get_gpu_memory_usage"));
                throw;
            }
        },
        std::runtime_error);
}

// ── get_hotspot_temperature / get_edge_temperature ───────────────────────────

TEST_F(DeviceBackendTest, get_hotspot_temperature_returns_reported_value)
{
    constexpr std::int64_t k_temp = 85000;
    EXPECT_CALL(*testing::g_mock_backend,
                get_temp_metric(k_handle, testing::mock_backend::TEMPERATURE_TYPE_HOTSPOT,
                                testing::mock_backend::TEMP_CURRENT, NotNull()))
        .WillOnce(DoAll(SetArgPointee<3>(k_temp), Return(k_ok)));

    const DeviceSut sut{ m_session, k_handle };
    EXPECT_EQ(sut.get_hotspot_temperature(), k_temp);
}

TEST_F(DeviceBackendTest, get_hotspot_temperature_passes_hotspot_sensor_type)
{
    constexpr auto k_hotspot = testing::mock_backend::TEMPERATURE_TYPE_HOTSPOT;
    constexpr auto k_edge    = testing::mock_backend::TEMPERATURE_TYPE_EDGE;
    static_assert(k_hotspot != k_edge, "test requires distinct sensor type values");

    EXPECT_CALL(*testing::g_mock_backend,
                get_temp_metric(k_handle, k_hotspot, _, NotNull()))
        .WillOnce(DoAll(SetArgPointee<3>(std::int64_t{ 0 }), Return(k_ok)));

    const DeviceSut sut{ m_session, k_handle };
    static_cast<void>(sut.get_hotspot_temperature());
}

TEST_F(DeviceBackendTest, get_hotspot_temperature_throws_on_backend_error)
{
    EXPECT_CALL(
        *testing::g_mock_backend,
        get_temp_metric(k_handle, testing::mock_backend::TEMPERATURE_TYPE_HOTSPOT, _, _))
        .WillOnce(Return(k_err));

    const DeviceSut sut{ m_session, k_handle };
    EXPECT_THROW(static_cast<void>(sut.get_hotspot_temperature()), std::runtime_error);
}

TEST_F(DeviceBackendTest, get_edge_temperature_returns_reported_value)
{
    constexpr std::int64_t k_temp = 72000;
    EXPECT_CALL(*testing::g_mock_backend,
                get_temp_metric(k_handle, testing::mock_backend::TEMPERATURE_TYPE_EDGE,
                                testing::mock_backend::TEMP_CURRENT, NotNull()))
        .WillOnce(DoAll(SetArgPointee<3>(k_temp), Return(k_ok)));

    const DeviceSut sut{ m_session, k_handle };
    EXPECT_EQ(sut.get_edge_temperature(), k_temp);
}

TEST_F(DeviceBackendTest, get_edge_temperature_passes_edge_sensor_type)
{
    constexpr auto k_edge = testing::mock_backend::TEMPERATURE_TYPE_EDGE;

    EXPECT_CALL(*testing::g_mock_backend, get_temp_metric(k_handle, k_edge, _, NotNull()))
        .WillOnce(DoAll(SetArgPointee<3>(std::int64_t{ 0 }), Return(k_ok)));

    const DeviceSut sut{ m_session, k_handle };
    static_cast<void>(sut.get_edge_temperature());
}

TEST_F(DeviceBackendTest, get_edge_temperature_throws_on_backend_error)
{
    EXPECT_CALL(
        *testing::g_mock_backend,
        get_temp_metric(k_handle, testing::mock_backend::TEMPERATURE_TYPE_EDGE, _, _))
        .WillOnce(Return(k_err));

    const DeviceSut sut{ m_session, k_handle };
    EXPECT_THROW(static_cast<void>(sut.get_edge_temperature()), std::runtime_error);
}

// ── NIC methods ──────────────────────────────────────────────────────────────

// The product name is deliberately left behind: AMD SMI fills it from the PCI VPD
// node, which only root can read, so a profiled run would carry "N/A".
TEST_F(DeviceBackendTest, get_nic_asic_info_maps_the_vendor_name_and_device_id)
{
    const testing::mock_nic_asic_info_t raw{ .product_name = "N/A",
                                             .vendor_name  = "Broadcom",
                                             .device_id    = 0x1760 };
    EXPECT_CALL(*testing::g_mock_backend, get_nic_asic_info(k_handle, NotNull()))
        .WillOnce(DoAll(SetArgPointee<1>(raw), Return(k_ok)));

    const DeviceSut sut{ m_session, k_handle };
    const auto      info = sut.get_nic_asic_info();
    EXPECT_EQ(info.vendor_name, "Broadcom");
    EXPECT_EQ(info.device_id, 0x1760);
}

TEST_F(DeviceBackendTest, get_nic_asic_info_throws_on_backend_error)
{
    EXPECT_CALL(*testing::g_mock_backend, get_nic_asic_info(k_handle, _))
        .WillOnce(Return(k_err));

    const DeviceSut sut{ m_session, k_handle };
    EXPECT_THROW(static_cast<void>(sut.get_nic_asic_info()), std::runtime_error);
}

TEST_F(DeviceBackendTest, get_nic_pci_address_encodes_domain_and_location_id)
{
    // 0001:86:00.1, so location_id = (0x86 << 8) | (0x00 << 3) | 0x1.
    constexpr std::uint64_t k_nic_bus_number  = 0x86;
    constexpr std::uint32_t k_nic_location_id = 0x8601;

    testing::mock_nic_bus_info_t raw{};
    raw.bdf.domain_number   = 1;
    raw.bdf.bus_number      = k_nic_bus_number;
    raw.bdf.device_number   = 0;
    raw.bdf.function_number = 1;
    EXPECT_CALL(*testing::g_mock_backend, get_nic_bus_info(k_handle, NotNull()))
        .Times(1)
        .WillOnce(DoAll(SetArgPointee<1>(raw), Return(k_ok)));

    const DeviceSut sut{ m_session, k_handle };
    const auto      address = sut.get_nic_pci_address();
    EXPECT_EQ(address.domain, 1U);
    EXPECT_EQ(address.location_id, k_nic_location_id);
}

TEST_F(DeviceBackendTest, get_nic_pci_address_throws_on_backend_error)
{
    EXPECT_CALL(*testing::g_mock_backend, get_nic_bus_info(k_handle, NotNull()))
        .Times(1)
        .WillOnce(Return(k_err));

    const DeviceSut sut{ m_session, k_handle };
    EXPECT_THROW(static_cast<void>(sut.get_nic_pci_address()), std::runtime_error);
}

TEST_F(DeviceBackendTest, get_nic_port_info_returns_empty_when_no_ports)
{
    testing::mock_nic_port_info_t raw{};
    raw.num_ports = 0;
    EXPECT_CALL(*testing::g_mock_backend, get_nic_port_info(k_handle, NotNull()))
        .WillOnce(DoAll(SetArgPointee<1>(raw), Return(k_ok)));

    const DeviceSut sut{ m_session, k_handle };
    const auto      info = sut.get_nic_port_info();
    EXPECT_TRUE(info.device_name.empty());
}

TEST_F(DeviceBackendTest, get_nic_port_info_returns_netdev_for_first_port)
{
    testing::mock_nic_port_info_t raw{};
    raw.num_ports       = 1;
    raw.ports[0].netdev = "mlx5_0";
    EXPECT_CALL(*testing::g_mock_backend, get_nic_port_info(k_handle, NotNull()))
        .WillOnce(DoAll(SetArgPointee<1>(raw), Return(k_ok)));

    const DeviceSut sut{ m_session, k_handle };
    const auto      info = sut.get_nic_port_info();
    EXPECT_EQ(info.device_name, "mlx5_0");
}

TEST_F(DeviceBackendTest, get_nic_port_info_throws_on_backend_error)
{
    EXPECT_CALL(*testing::g_mock_backend, get_nic_port_info(k_handle, _))
        .WillOnce(Return(k_err));

    const DeviceSut sut{ m_session, k_handle };
    EXPECT_THROW(static_cast<void>(sut.get_nic_port_info()), std::runtime_error);
}

// Compares an (actual, expected) pair of nic::rdma_port field by field.
MATCHER(same_rdma_port, "")
{
    const auto& actual   = std::get<0>(arg);
    const auto& expected = std::get<1>(arg);
    return actual.index == expected.index && actual.rdma_device == expected.rdma_device &&
           actual.port_number == expected.port_number && actual.netdev == expected.netdev;
}

TEST_F(DeviceBackendTest, get_nic_rdma_info_returns_no_ports_when_no_rdma_devices)
{
    testing::mock_nic_rdma_devices_info_t raw{};
    raw.num_rdma_dev = 0;
    EXPECT_CALL(*testing::g_mock_backend, get_nic_rdma_dev_info(k_handle, NotNull()))
        .Times(1)
        .WillOnce(DoAll(SetArgPointee<1>(raw), Return(k_ok)));

    const DeviceSut sut{ m_session, k_handle };
    EXPECT_TRUE(sut.get_nic_rdma_info().ports.empty());
}

TEST_F(DeviceBackendTest, get_nic_rdma_info_lists_each_rdma_devices_ports_in_turn)
{
    testing::mock_nic_rdma_devices_info_t raw{};
    raw.num_rdma_dev     = 2;
    raw.rdma_dev_info[0] = testing::mock_rdma_dev_info_t{
        .rdma_dev       = "rdma_a",
        .num_rdma_ports = 2,
        .rdma_port_info = std::to_array<testing::mock_nic_rdma_port_info_t>(
            { { .netdev = "eth_a1", .rdma_port = 1 },
              { .netdev = "eth_a2", .rdma_port = 2 } })
    };
    raw.rdma_dev_info[1] = testing::mock_rdma_dev_info_t{
        .rdma_dev       = "rdma_b",
        .num_rdma_ports = 2,
        .rdma_port_info = std::to_array<testing::mock_nic_rdma_port_info_t>(
            { { .netdev = "eth_b1", .rdma_port = 1 },
              { .netdev = "eth_b2", .rdma_port = 2 } })
    };
    EXPECT_CALL(*testing::g_mock_backend, get_nic_rdma_dev_info(k_handle, NotNull()))
        .Times(1)
        .WillOnce(DoAll(SetArgPointee<1>(raw), Return(k_ok)));

    const std::vector<nic::rdma_port> expected{
        { .index = 0, .rdma_device = "rdma_a", .port_number = 1, .netdev = "eth_a1" },
        { .index = 1, .rdma_device = "rdma_a", .port_number = 2, .netdev = "eth_a2" },
        { .index = 2, .rdma_device = "rdma_b", .port_number = 1, .netdev = "eth_b1" },
        { .index = 3, .rdma_device = "rdma_b", .port_number = 2, .netdev = "eth_b2" },
    };

    const DeviceSut sut{ m_session, k_handle };
    EXPECT_THAT(sut.get_nic_rdma_info().ports, Pointwise(same_rdma_port(), expected));
}

TEST_F(DeviceBackendTest, get_nic_rdma_info_throws_when_count_exceeds_the_struct)
{
    testing::mock_nic_rdma_devices_info_t raw{};
    raw.num_rdma_dev                    = 1;
    raw.rdma_dev_info[0].num_rdma_ports = 3;  // the mock struct holds 2 ports
    EXPECT_CALL(*testing::g_mock_backend, get_nic_rdma_dev_info(k_handle, NotNull()))
        .Times(1)
        .WillOnce(DoAll(SetArgPointee<1>(raw), Return(k_ok)));

    const DeviceSut sut{ m_session, k_handle };
    EXPECT_THROW(static_cast<void>(sut.get_nic_rdma_info()), std::runtime_error);
}

TEST_F(DeviceBackendTest, get_nic_rdma_info_throws_on_backend_error)
{
    EXPECT_CALL(*testing::g_mock_backend, get_nic_rdma_dev_info(k_handle, _))
        .WillOnce(Return(k_err));

    const DeviceSut sut{ m_session, k_handle };
    EXPECT_THROW(static_cast<void>(sut.get_nic_rdma_info()), std::runtime_error);
}

// ── read_nic_rdma_port_statistics ────────────────────────────────────────────

constexpr auto k_port_stats = std::to_array<testing::mock_nic_stat_t>({
    { .name = "rx_bytes", .value = 100 },
    { .name = "tx_bytes", .value = 200 },
});

constexpr auto k_grown_port_stats = std::to_array<testing::mock_nic_stat_t>({
    { .name = "rx_bytes", .value = 101 },
    { .name = "tx_bytes", .value = 201 },
    { .name = "rx_cnp_pkts", .value = 7 },
});

class nic_stats_read_test_interface : public DeviceBackendTest
{
protected:
    // A port's first read: the count, then one data call into a buffer of that size.
    static void expect_first_read(std::span<const testing::mock_nic_stat_t> stats)
    {
        const auto count = static_cast<std::uint32_t>(stats.size());
        EXPECT_CALL(*testing::g_mock_backend,
                    get_nic_rdma_port_statistics(k_handle, std::uint32_t{ 0 }, NotNull(),
                                                 IsNull()))
            .Times(1)
            .WillOnce(DoAll(SetArgPointee<2>(count), Return(k_ok)));
        EXPECT_CALL(*testing::g_mock_backend,
                    get_nic_rdma_port_statistics(k_handle, std::uint32_t{ 0 },
                                                 Pointee(count), NotNull()))
            .Times(1)
            .WillOnce(
                DoAll(SetArrayArgument<3>(stats.begin(), stats.end()), Return(k_ok)));
    }

    // A read that reports more counters than the buffer sized by k_port_stats holds,
    // with @p status, then the repeated read into the grown buffer.
    static void expect_read_reporting_more_counters(testing::mock_status_t status)
    {
        const auto capacity  = static_cast<std::uint32_t>(k_port_stats.size());
        const auto available = static_cast<std::uint32_t>(k_grown_port_stats.size());
        EXPECT_CALL(*testing::g_mock_backend,
                    get_nic_rdma_port_statistics(k_handle, std::uint32_t{ 0 },
                                                 Pointee(capacity), NotNull()))
            .Times(1)
            .WillOnce(DoAll(SetArgPointee<2>(available),
                            SetArrayArgument<3>(k_grown_port_stats.begin(),
                                                k_grown_port_stats.begin() + capacity),
                            Return(status)));
        EXPECT_CALL(*testing::g_mock_backend,
                    get_nic_rdma_port_statistics(k_handle, std::uint32_t{ 0 },
                                                 Pointee(available), NotNull()))
            .Times(1)
            .WillOnce(DoAll(
                SetArrayArgument<3>(k_grown_port_stats.begin(), k_grown_port_stats.end()),
                Return(k_ok)));
    }

    static void expect_grown_stats(std::span<const nic::stat_view> stats)
    {
        ASSERT_EQ(stats.size(), k_grown_port_stats.size());
        EXPECT_EQ(stats[2].name, "rx_cnp_pkts");
        EXPECT_EQ(stats[2].value, k_grown_port_stats[2].value);
    }
};

TEST_F(nic_stats_read_test_interface, first_read_sizes_buffer_from_count)
{
    const InSequence seq;
    expect_first_read(k_port_stats);

    DeviceSut  sut{ m_session, k_handle };
    const auto stats = sut.read_nic_rdma_port_statistics(0);

    ASSERT_EQ(stats.size(), k_port_stats.size());
    EXPECT_EQ(stats[0].name, "rx_bytes");
    EXPECT_EQ(stats[0].value, k_port_stats[0].value);
    EXPECT_EQ(stats[1].name, "tx_bytes");
    EXPECT_EQ(stats[1].value, k_port_stats[1].value);
}

TEST_F(nic_stats_read_test_interface, later_read_makes_one_data_call)
{
    constexpr auto k_later_stats = std::to_array<testing::mock_nic_stat_t>({
        { .name = "rx_bytes", .value = 150 },
        { .name = "tx_bytes", .value = 250 },
    });

    const InSequence seq;
    expect_first_read(k_port_stats);
    EXPECT_CALL(*testing::g_mock_backend,
                get_nic_rdma_port_statistics(
                    k_handle, std::uint32_t{ 0 },
                    Pointee(static_cast<std::uint32_t>(k_port_stats.size())), NotNull()))
        .Times(1)
        .WillOnce(DoAll(SetArrayArgument<3>(k_later_stats.begin(), k_later_stats.end()),
                        Return(k_ok)));

    DeviceSut sut{ m_session, k_handle };
    static_cast<void>(sut.read_nic_rdma_port_statistics(0));
    const auto stats = sut.read_nic_rdma_port_statistics(0);

    ASSERT_EQ(stats.size(), k_later_stats.size());
    EXPECT_EQ(stats[0].value, k_later_stats[0].value);
    EXPECT_EQ(stats[1].value, k_later_stats[1].value);
}

TEST_F(nic_stats_read_test_interface, grows_buffer_when_status_is_insufficient_size)
{
    const InSequence seq;
    expect_first_read(k_port_stats);
    expect_read_reporting_more_counters(testing::mock_backend::STATUS_INSUFFICIENT_SIZE);

    DeviceSut sut{ m_session, k_handle };
    static_cast<void>(sut.read_nic_rdma_port_statistics(0));

    expect_grown_stats(sut.read_nic_rdma_port_statistics(0));
}

TEST_F(nic_stats_read_test_interface, grows_buffer_when_success_reports_more_counters)
{
    // Older AMD SMI versions return success with the larger count.
    const InSequence seq;
    expect_first_read(k_port_stats);
    expect_read_reporting_more_counters(k_ok);

    DeviceSut sut{ m_session, k_handle };
    static_cast<void>(sut.read_nic_rdma_port_statistics(0));

    expect_grown_stats(sut.read_nic_rdma_port_statistics(0));
}

TEST_F(nic_stats_read_test_interface, throws_when_count_grows_again_during_repeated_read)
{
    const auto capacity = static_cast<std::uint32_t>(k_port_stats.size());

    const InSequence seq;
    expect_first_read(k_port_stats);
    EXPECT_CALL(*testing::g_mock_backend,
                get_nic_rdma_port_statistics(k_handle, std::uint32_t{ 0 },
                                             Pointee(capacity), NotNull()))
        .Times(1)
        .WillOnce(DoAll(SetArgPointee<2>(capacity + 1),
                        Return(testing::mock_backend::STATUS_INSUFFICIENT_SIZE)));
    EXPECT_CALL(*testing::g_mock_backend,
                get_nic_rdma_port_statistics(k_handle, std::uint32_t{ 0 },
                                             Pointee(capacity + 1), NotNull()))
        .Times(1)
        .WillOnce(DoAll(SetArgPointee<2>(capacity + 2),
                        Return(testing::mock_backend::STATUS_INSUFFICIENT_SIZE)));

    DeviceSut sut{ m_session, k_handle };
    static_cast<void>(sut.read_nic_rdma_port_statistics(0));

    EXPECT_THROW(static_cast<void>(sut.read_nic_rdma_port_statistics(0)),
                 std::runtime_error);
}

TEST_F(nic_stats_read_test_interface, returns_empty_when_port_has_no_counters)
{
    EXPECT_CALL(
        *testing::g_mock_backend,
        get_nic_rdma_port_statistics(k_handle, std::uint32_t{ 0 }, NotNull(), IsNull()))
        .Times(1)
        .WillOnce(DoAll(SetArgPointee<2>(0U), Return(k_ok)));

    DeviceSut sut{ m_session, k_handle };
    EXPECT_TRUE(sut.read_nic_rdma_port_statistics(0).empty());
}

TEST_F(nic_stats_read_test_interface, throws_on_count_error)
{
    EXPECT_CALL(
        *testing::g_mock_backend,
        get_nic_rdma_port_statistics(k_handle, std::uint32_t{ 0 }, NotNull(), IsNull()))
        .Times(1)
        .WillOnce(Return(k_err));

    DeviceSut sut{ m_session, k_handle };
    EXPECT_THROW(static_cast<void>(sut.read_nic_rdma_port_statistics(0)),
                 std::runtime_error);
}

TEST_F(nic_stats_read_test_interface, throws_on_data_error)
{
    const InSequence seq;
    EXPECT_CALL(
        *testing::g_mock_backend,
        get_nic_rdma_port_statistics(k_handle, std::uint32_t{ 0 }, NotNull(), IsNull()))
        .Times(1)
        .WillOnce(DoAll(SetArgPointee<2>(1U), Return(k_ok)));
    EXPECT_CALL(*testing::g_mock_backend,
                get_nic_rdma_port_statistics(k_handle, std::uint32_t{ 0 }, Pointee(1U),
                                             NotNull()))
        .Times(1)
        .WillOnce(Return(k_err));

    DeviceSut sut{ m_session, k_handle };
    EXPECT_THROW(static_cast<void>(sut.read_nic_rdma_port_statistics(0)),
                 std::runtime_error);
}

// ── SDMA ─────────────────────────────────────────────────────────────────────

TEST_F(DeviceBackendTest, get_raw_sdma_usage_returns_zero_when_no_processes)
{
    EXPECT_CALL(*testing::g_mock_backend,
                get_gpu_process_list(k_handle, NotNull(), IsNull()))
        .WillOnce(DoAll(SetArgPointee<1>(0U), Return(k_ok)));

    const DeviceSut sut{ m_session, k_handle };
    EXPECT_EQ(sut.get_raw_sdma_usage(), 0U);
}

TEST_F(DeviceBackendTest, get_raw_sdma_usage_throws_when_count_fails)
{
    EXPECT_CALL(*testing::g_mock_backend,
                get_gpu_process_list(k_handle, NotNull(), IsNull()))
        .WillOnce(Return(k_err));

    const DeviceSut sut{ m_session, k_handle };
    EXPECT_THROW(static_cast<void>(sut.get_raw_sdma_usage()), std::runtime_error);
}

TEST_F(DeviceBackendTest, get_raw_sdma_usage_accumulates_sdma_usage)
{
    const testing::mock_proc_info_t procs[] = { { .sdma_usage = 100 },
                                                { .sdma_usage = 200 } };
    const InSequence                seq;
    EXPECT_CALL(*testing::g_mock_backend,
                get_gpu_process_list(k_handle, NotNull(), IsNull()))
        .WillOnce(DoAll(SetArgPointee<1>(2U), Return(k_ok)));
    EXPECT_CALL(*testing::g_mock_backend,
                get_gpu_process_list(k_handle, NotNull(), NotNull()))
        .WillOnce(DoAll(SetArgPointee<1>(2U), SetArrayArgument<2>(procs, procs + 2),
                        Return(k_ok)));

    const DeviceSut sut{ m_session, k_handle };
    EXPECT_EQ(sut.get_raw_sdma_usage(), 300U);
}

TEST_F(DeviceBackendTest, get_raw_sdma_usage_throws_when_data_fetch_fails)
{
    const InSequence seq;
    EXPECT_CALL(*testing::g_mock_backend,
                get_gpu_process_list(k_handle, NotNull(), IsNull()))
        .WillOnce(DoAll(SetArgPointee<1>(1U), Return(k_ok)));
    EXPECT_CALL(*testing::g_mock_backend,
                get_gpu_process_list(k_handle, NotNull(), NotNull()))
        .WillOnce(Return(k_err));

    const DeviceSut sut{ m_session, k_handle };
    EXPECT_THROW(static_cast<void>(sut.get_raw_sdma_usage()), std::runtime_error);
}

}  // namespace rocprofsys::backends::amd_smi
