// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "backends/amd_smi/nic_types.hpp"
#include "core/agent.hpp"
#include "core/agent_manager.hpp"
#include "core/collection/counter_schema.hpp"
#include "core/collection/source_options.hpp"
#include "core/collection/tests/fake_sink.hpp"
#include "library/pmc/common/types.hpp"
#include "library/pmc/pollers/nic_smi.hpp"
#include "library/pmc/readers/nic/counter_selection.hpp"
#include "library/pmc/readers/nic/device.hpp"
#include "library/pmc/readers/nic/tests/mock_nic_backend.hpp"
#include "library/pmc/readers/nic/types.hpp"
#include "rocprofiler-systems/categories.h"

#include <fmt/format.h>
#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace rocprofsys::pmc::pollers
{
namespace
{
namespace nic     = pmc::readers::nic;
namespace nic_api = backends::amd_smi::nic;

using mock_backend = ::testing::StrictMock<backends::amd_smi::testing::mock_nic_backend>;
using device_t     = nic::device<mock_backend>;
using backends::amd_smi::testing::unique_pci_address;
using collection::testing::fake_sink;
using ::testing::_;
using ::testing::AnyNumber;
using ::testing::IsNan;
using ::testing::Return;
using ::testing::Throw;

constexpr std::size_t   k_first_smi_index   = 5;
constexpr std::size_t   k_dropped_smi_index = 7;
constexpr std::size_t   k_second_smi_index  = 9;
constexpr std::uint16_t k_pci_device_id     = 0x1760;
constexpr std::uint64_t k_rx_bytes          = 4096;
constexpr std::uint64_t k_tx_cnp            = 12;
constexpr std::uint64_t k_timestamp         = 1000;
constexpr std::uint64_t k_next_timestamp    = 2000;

// AMD SMI 27.3.0 is the first version that reads every RDMA port of a NIC correctly.
constexpr std::uint32_t k_amd_smi_major = 27;
constexpr std::uint32_t k_amd_smi_minor = 3;

constexpr auto k_rdma_stats = std::to_array<nic_api::stat_view>({
    { .name = "rx_rdma_ucast_bytes", .value = k_rx_bytes },
    { .name = "tx_rdma_cnp_pkts", .value = k_tx_cnp },
});

struct stub_settings
{
    inline static nic::counter_selection selection{};

    static nic_device_filter             get_nic_device_filter() { return {}; }
    static const nic::counter_selection& get_nic_enabled_metrics() { return selection; }
};

pmc::version
amd_smi_version()
{
    pmc::version result;
    result.numeric_representation.major = k_amd_smi_major;
    result.numeric_representation.minor = k_amd_smi_minor;
    return result;
}

struct stub_provider
{
    std::vector<std::shared_ptr<device_t>> devices;

    template <typename Device>
    std::vector<std::shared_ptr<Device>> get_nic_devices()
    {
        static_assert(std::is_same_v<Device, device_t>);
        return devices;
    }

    [[nodiscard]] pmc::version get_version() const { return amd_smi_version(); }
};

using poller_t = nic_smi<stub_provider, device_t, stub_settings>;

std::span<const nic_api::stat_view>
rdma_stats()
{
    return k_rdma_stats;
}

/** A NIC with `port_count` RDMA ports; 0 makes it unsupported. */
std::shared_ptr<mock_backend>
make_backend(std::uint32_t port_count = 1)
{
    std::vector<nic_api::rdma_port> ports;
    for(std::uint32_t port = 0; port < port_count; ++port)
    {
        ports.push_back(nic_api::rdma_port{ .index = port, .netdev = "rdma" });
    }
    const auto backend = std::make_shared<mock_backend>();
    EXPECT_CALL(*backend, get_nic_asic_info())
        .WillOnce(Return(
            nic_api::asic_info{ .vendor_name = "AMD", .device_id = k_pci_device_id }));
    EXPECT_CALL(*backend, get_nic_port_info())
        .WillOnce(Return(nic_api::port_info{ .device_name = "rdma" }));
    EXPECT_CALL(*backend, get_nic_pci_address()).WillOnce(Return(unique_pci_address()));
    EXPECT_CALL(*backend, get_nic_rdma_info())
        .WillOnce(Return(nic_api::rdma_info{ .ports = std::move(ports) }));
    return backend;
}

std::shared_ptr<device_t>
make_device(std::size_t smi_index, std::uint32_t port_count = 1)
{
    const auto backend = make_backend(port_count);
    EXPECT_CALL(*backend, read_nic_rdma_port_statistics(_))
        .Times(AnyNumber())
        .WillRepeatedly(Return(rdma_stats()));
    return std::make_shared<device_t>(backend, smi_index);
}

std::uint32_t
nic_agent_count()
{
    return static_cast<std::uint32_t>(
        get_agent_manager_instance().get_agents_by_type(agent_type::nic).size());
}

class nic_smi_poller_test_interface : public ::testing::Test
{
protected:
    void SetUp() override
    {
        stub_settings::selection = nic::counter_selection::parse("all");
    }

    [[nodiscard]] bool describe(std::vector<std::shared_ptr<device_t>> devices)
    {
        const auto provider = std::make_shared<stub_provider>();
        provider->devices   = std::move(devices);
        m_poller = std::make_unique<poller_t>(provider, collection::source_options{});
        return m_poller->connect(m_sink);
    }

    fake_sink                 m_sink;
    std::unique_ptr<poller_t> m_poller;
};

TEST_F(nic_smi_poller_test_interface, columns_are_the_counters_the_ports_report)
{
    ASSERT_TRUE(describe({ make_device(k_first_smi_index) }));

    const auto schemas = m_sink.schemas();
    ASSERT_EQ(schemas.size(), 1U);
    const auto& description = schemas.front();
    EXPECT_EQ(description.agent, agent_type::nic);
    EXPECT_EQ(description.target_arch, "NIC");
    EXPECT_EQ(description.event_category, "amd_smi_nic");
    ASSERT_EQ(description.columns.size(), 2U);
    const auto& rx_bytes = description.columns[0];
    EXPECT_EQ(rx_bytes.pmc_name, "rx_rdma_ucast_bytes[port=0]");
    EXPECT_EQ(rx_bytes.symbol, "rdma rx_rdma_ucast_bytes");
    EXPECT_EQ(rx_bytes.unit, "bytes");
    EXPECT_EQ(rx_bytes.category_id, ROCPROFSYS_CATEGORY_AMD_SMI_AINIC);
    EXPECT_EQ(description.columns[1].pmc_name, "tx_rdma_cnp_pkts[port=0]");
    EXPECT_EQ(description.columns[1].unit, "count");
}

TEST_F(nic_smi_poller_test_interface, tracks_are_numbered_by_the_nic_agent)
{
    const auto dropped = make_backend(0);
    const auto before  = nic_agent_count();
    ASSERT_TRUE(describe({ make_device(k_first_smi_index),
                           std::make_shared<device_t>(dropped, k_dropped_smi_index),
                           make_device(k_second_smi_index) }));

    const auto schemas = m_sink.schemas();
    ASSERT_EQ(schemas.size(), 2U);
    // not 0 and 1: the index is the agent's, and other tests leave agents behind
    EXPECT_EQ(schemas[0].agent_index, before);
    EXPECT_EQ(schemas[1].agent_index, before + 1);
    EXPECT_EQ(schemas[0].columns.front().perfetto_track_name,
              fmt::format("NIC [{}] rdma rx_rdma_ucast_bytes[port=0] (S)",
                          schemas[0].agent_index));
}

TEST_F(nic_smi_poller_test_interface, every_rdma_port_gets_its_own_columns)
{
    ASSERT_TRUE(describe({ make_device(k_first_smi_index, 2) }));

    const auto schemas = m_sink.schemas();
    ASSERT_EQ(schemas.size(), 1U);
    ASSERT_EQ(schemas.front().columns.size(), 4U);
    EXPECT_EQ(schemas.front().columns[0].pmc_name, "rx_rdma_ucast_bytes[port=0]");
    EXPECT_EQ(schemas.front().columns[2].pmc_name, "rx_rdma_ucast_bytes[port=1]");
}

TEST_F(nic_smi_poller_test_interface, poll_writes_the_counters_of_each_nic)
{
    ASSERT_TRUE(describe({ make_device(k_first_smi_index) }));

    m_poller->poll(k_timestamp);

    const auto samples = m_sink.samples();
    ASSERT_EQ(samples.size(), 1U);
    EXPECT_EQ(samples.front().timestamp, k_timestamp);
    EXPECT_THAT(samples.front().values,
                ::testing::ElementsAre(static_cast<double>(k_rx_bytes),
                                       static_cast<double>(k_tx_cnp)));
}

TEST_F(nic_smi_poller_test_interface, describe_is_false_without_a_supported_nic)
{
    const auto unsupported = make_backend(0);

    EXPECT_FALSE(
        describe({ std::make_shared<device_t>(unsupported, k_first_smi_index) }));
    EXPECT_TRUE(m_sink.schemas().empty());
}

TEST_F(nic_smi_poller_test_interface, describe_is_false_when_no_counter_is_selected)
{
    stub_settings::selection = nic::counter_selection::parse("none");
    // A selection that selects nothing stops before any NIC is read.
    const auto backend = std::make_shared<mock_backend>();
    EXPECT_CALL(*backend, get_nic_asic_info())
        .WillOnce(Return(
            nic_api::asic_info{ .vendor_name = "AMD", .device_id = k_pci_device_id }));
    EXPECT_CALL(*backend, get_nic_port_info())
        .WillOnce(Return(nic_api::port_info{ .device_name = "rdma" }));
    EXPECT_CALL(*backend, get_nic_pci_address()).WillOnce(Return(unique_pci_address()));

    EXPECT_FALSE(describe({ std::make_shared<device_t>(backend, k_first_smi_index) }));
    EXPECT_TRUE(m_sink.schemas().empty());
}

// An error the reader does not handle leaves the NIC to the poll framework, which
// disables it for the rest of the run.
TEST_F(nic_smi_poller_test_interface, failed_nic_is_disabled_and_the_others_keep_writing)
{
    const auto failing = make_backend();
    EXPECT_CALL(*failing, read_nic_rdma_port_statistics(_))
        .WillOnce(Return(rdma_stats()))  // the read discovery makes
        .WillRepeatedly(Throw(std::logic_error("nic lost")));
    ASSERT_TRUE(describe({ std::make_shared<device_t>(failing, k_first_smi_index),
                           make_device(k_second_smi_index) }));

    m_poller->poll(k_timestamp);
    m_poller->poll(k_next_timestamp);

    EXPECT_TRUE(m_sink.samples_of(0).empty());
    EXPECT_EQ(m_sink.samples_of(1).size(), 2U);
}

// A read can fail while the driver is busy, which is the reader's own business: the
// poll has nothing to write, and the NIC is read again on the next one.
TEST_F(nic_smi_poller_test_interface, a_failed_read_writes_no_sample_and_keeps_the_nic)
{
    const auto flaky = make_backend();
    EXPECT_CALL(*flaky, read_nic_rdma_port_statistics(_))
        .WillOnce(Return(rdma_stats()))  // the read discovery makes
        .WillOnce(Throw(std::runtime_error("driver busy")))
        .WillRepeatedly(Return(rdma_stats()));
    ASSERT_TRUE(describe({ std::make_shared<device_t>(flaky, k_first_smi_index) }));

    m_poller->poll(k_timestamp);
    EXPECT_TRUE(m_sink.samples().empty());

    m_poller->poll(k_next_timestamp);
    const auto samples = m_sink.samples();
    ASSERT_EQ(samples.size(), 1U);
    EXPECT_EQ(samples.front().timestamp, k_next_timestamp);
}

TEST_F(nic_smi_poller_test_interface, a_port_that_failed_leaves_its_columns_unset)
{
    const auto partly_failing = make_backend(2);
    EXPECT_CALL(*partly_failing, read_nic_rdma_port_statistics(0))
        .WillOnce(Return(rdma_stats()))  // the read discovery makes
        .WillRepeatedly(Throw(std::runtime_error("port lost")));
    EXPECT_CALL(*partly_failing, read_nic_rdma_port_statistics(1))
        .Times(AnyNumber())
        .WillRepeatedly(Return(rdma_stats()));
    ASSERT_TRUE(
        describe({ std::make_shared<device_t>(partly_failing, k_first_smi_index) }));

    m_poller->poll(k_timestamp);

    // The port that answered is written; the one that failed has no value, rather than
    // the zero a counter that did read would mean.
    const auto samples = m_sink.samples();
    ASSERT_EQ(samples.size(), 1U);
    EXPECT_THAT(samples.front().values,
                ::testing::ElementsAre(IsNan(), IsNan(), static_cast<double>(k_rx_bytes),
                                       static_cast<double>(k_tx_cnp)));
}

TEST_F(nic_smi_poller_test_interface, stop_drops_the_nics)
{
    ASSERT_TRUE(describe({ make_device(k_first_smi_index) }));

    m_poller->stop();
    m_poller->poll(k_timestamp);

    EXPECT_TRUE(m_sink.samples().empty());
}
}  // namespace
}  // namespace rocprofsys::pmc::pollers
