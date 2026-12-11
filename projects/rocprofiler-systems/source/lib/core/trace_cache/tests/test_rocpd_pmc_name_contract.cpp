// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Contract between GPU collector registration and rocpd insertion: every PMC name and
// track rocpd_processor_t inserts for a GPU sample must have been registered first.
// fake_writer throws on an unregistered name, as profiler-hub does.
//
// register_gpu_metadata() mirrors gpu::cache_policy::initialize_tracks_metadata() and
// initialize_pmc_metadata(); cache_policy.hpp itself cannot be included here because it
// pulls in cache_manager.hpp and the runtime gotchas (libva). Both sides share the
// info::format_* name builders, so the processor side is the code under test.

#include "backends/amd_smi/gpu_types.hpp"
#include "core/agent.hpp"
#include "core/categories.hpp"
#include "core/trace_cache/metadata_registry.hpp"
#include "library/pmc/collectors/gpu/sample.hpp"
#include "library/pmc/collectors/gpu/types.hpp"

#include "fake_profiler_hub_writer.hpp"
#include "rocpd_processor_harness.hpp"

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <utility>

namespace
{
namespace category = ::tim::category;
namespace info     = ::rocprofsys::trace_cache::info;
namespace gpu      = ::rocprofsys::pmc::collectors::gpu;
namespace amd_smi  = ::rocprofsys::backends::amd_smi::gpu;

using rocprofsys::agent_type;
using rocprofsys::trace_cache::metadata_registry;
using rocprofsys::trace_cache::testing::rocpd_processor_harness;
using rocprofsys::trace_cache::testing::mock_profiler_hub::fake_writer;

constexpr std::uint32_t k_all_metrics = std::numeric_limits<std::uint32_t>::max();
constexpr std::uint64_t k_timestamp   = 1000;

void
register_pmc(metadata_registry& metadata, std::string_view name)
{
    info::pmc row{};
    row.type             = agent_type::gpu;
    row.agent_type_index = 0;
    row.target_arch      = "GPU";
    row.name             = name;
    row.symbol           = name;
    row.value_type       = "ABS";
    row.extdata          = "{}";
    metadata.add_pmc_info(row);
}

template <typename Category>
void
register_scalar(metadata_registry& metadata)
{
    register_pmc(metadata, tim::trait::name<Category>::value);
    metadata.ensure_track(info::format_track_name<Category>(), std::nullopt);
}

void
register_indexed(metadata_registry& metadata, const std::string& name)
{
    register_pmc(metadata, name);
    metadata.ensure_track(name, std::nullopt);
}

void
register_gpu_metadata(metadata_registry& metadata)
{
    register_scalar<category::amd_smi_gfx_busy>(metadata);
    register_scalar<category::amd_smi_umc_busy>(metadata);
    register_scalar<category::amd_smi_mm_busy>(metadata);
    register_scalar<category::amd_smi_temp>(metadata);
    register_scalar<category::amd_smi_power>(metadata);
    register_scalar<category::amd_smi_memory_usage>(metadata);
    register_scalar<category::amd_smi_sdma_usage>(metadata);
    register_scalar<category::amd_smi_gfx_clock>(metadata);
    register_scalar<category::amd_smi_mem_clock>(metadata);
    register_scalar<category::amd_smi_xgmi_link_width>(metadata);
    register_scalar<category::amd_smi_xgmi_link_speed>(metadata);
    register_scalar<category::amd_smi_pcie_link_width>(metadata);
    register_scalar<category::amd_smi_pcie_link_speed>(metadata);
    register_scalar<category::amd_smi_pcie_bandwidth_acc>(metadata);
    register_scalar<category::amd_smi_pcie_bandwidth_inst>(metadata);

    for(int vcn = 0; vcn < static_cast<int>(amd_smi::MAX_NUM_VCN); ++vcn)
    {
        register_indexed(metadata,
                         info::format_track_name<category::amd_smi_vcn_activity>(vcn));
    }
    for(int jpeg = 0; jpeg < static_cast<int>(amd_smi::MAX_NUM_JPEG); ++jpeg)
    {
        register_indexed(metadata,
                         info::format_track_name<category::amd_smi_jpeg_activity>(jpeg));
    }
    for(int xcp = 0; xcp < static_cast<int>(amd_smi::MAX_NUM_XCP); ++xcp)
    {
        for(int vcn = 0; vcn < static_cast<int>(amd_smi::MAX_NUM_VCN); ++vcn)
        {
            register_indexed(
                metadata,
                info::format_track_name<category::amd_smi_vcn_activity>(xcp, vcn));
        }
        for(int jpeg = 0; jpeg < static_cast<int>(amd_smi::MAX_NUM_JPEG_V1); ++jpeg)
        {
            register_indexed(
                metadata,
                info::format_track_name<category::amd_smi_jpeg_activity>(xcp, jpeg));
        }
    }
    for(size_t link = 0; link < amd_smi::MAX_NUM_XGMI_LINKS; ++link)
    {
        for(const std::string_view base :
            { tim::trait::name<category::amd_smi_xgmi_read_data>::value,
              tim::trait::name<category::amd_smi_xgmi_write_data>::value })
        {
            register_pmc(metadata, info::format_link_pmc_name(base, link));
            metadata.ensure_track(info::format_link_track_name(base, link), std::nullopt);
        }
    }
}

// Every name the array-valued GPU metrics can produce.
std::set<std::string>
array_pmc_names()
{
    std::set<std::string> names;
    for(size_t link = 0; link < amd_smi::MAX_NUM_XGMI_LINKS; ++link)
    {
        names.insert(info::format_link_pmc_name(
            tim::trait::name<category::amd_smi_xgmi_read_data>::value, link));
        names.insert(info::format_link_pmc_name(
            tim::trait::name<category::amd_smi_xgmi_write_data>::value, link));
    }
    for(int xcp = 0; xcp < static_cast<int>(amd_smi::MAX_NUM_XCP); ++xcp)
    {
        for(int vcn = 0; vcn < static_cast<int>(amd_smi::MAX_NUM_VCN); ++vcn)
        {
            names.insert(
                info::format_track_name<category::amd_smi_vcn_activity>(xcp, vcn));
        }
        for(int jpeg = 0; jpeg < static_cast<int>(amd_smi::MAX_NUM_JPEG_V1); ++jpeg)
        {
            names.insert(
                info::format_track_name<category::amd_smi_jpeg_activity>(xcp, jpeg));
        }
    }
    for(int vcn = 0; vcn < static_cast<int>(amd_smi::MAX_NUM_VCN); ++vcn)
    {
        names.insert(info::format_track_name<category::amd_smi_vcn_activity>(vcn));
    }
    for(int jpeg = 0; jpeg < static_cast<int>(amd_smi::MAX_NUM_JPEG); ++jpeg)
    {
        names.insert(info::format_track_name<category::amd_smi_jpeg_activity>(jpeg));
    }
    return names;
}

std::set<std::string>
inserted_pmc_names(const fake_writer& writer)
{
    std::set<std::string> names;
    for(const auto& event : writer.pmc_events())
    {
        names.insert(event.pmc.name);
    }
    return names;
}

gpu::metrics
unsupported_array_metrics()
{
    gpu::metrics values{};
    for(auto& xcp : values.xcp_stats)
    {
        xcp.vcn_busy.fill(amd_smi::METRIC_VALUE_NOT_SUPPORTED_16);
        xcp.jpeg_busy.fill(amd_smi::METRIC_VALUE_NOT_SUPPORTED_16);
    }
    values.vcn_activity.fill(amd_smi::METRIC_VALUE_NOT_SUPPORTED_16);
    values.jpeg_activity.fill(amd_smi::METRIC_VALUE_NOT_SUPPORTED_16);
    values.xgmi.data_acc.read.fill(amd_smi::METRIC_VALUE_NOT_SUPPORTED_64);
    values.xgmi.data_acc.write.fill(amd_smi::METRIC_VALUE_NOT_SUPPORTED_64);
    return values;
}

class rocpd_pmc_name_contract_interface : public ::testing::Test
{
protected:
    void SetUp() override
    {
        auto metadata = std::make_shared<metadata_registry>();
        rocpd_processor_harness::seed_process(*metadata);
        register_gpu_metadata(*metadata);
        m_harness.prepare(std::move(metadata), { rocpd_processor_harness::gpu_agent() });
    }

    void handle_gpu(std::uint32_t enabled_value, const gpu::metrics& values)
    {
        gpu::enabled_metrics enabled{};
        enabled.value = enabled_value;
        m_harness.processor().handle(gpu::sample{ enabled, 0, k_timestamp, values });
    }

    [[nodiscard]] const fake_writer& writer() const { return m_harness.writer(); }

private:
    rocpd_processor_harness m_harness;
};

TEST_F(rocpd_pmc_name_contract_interface, all_metrics_insert_only_registered_names)
{
    ASSERT_NO_THROW(handle_gpu(k_all_metrics, gpu::metrics{}));

    const auto inserted = inserted_pmc_names(writer());
    for(const auto& name : array_pmc_names())
    {
        EXPECT_TRUE(inserted.contains(name)) << name;
    }
}

TEST_F(rocpd_pmc_name_contract_interface, unsupported_array_entries_are_skipped)
{
    handle_gpu(k_all_metrics, unsupported_array_metrics());

    const auto inserted = inserted_pmc_names(writer());
    EXPECT_FALSE(inserted.empty());
    for(const auto& name : array_pmc_names())
    {
        EXPECT_FALSE(inserted.contains(name)) << name;
    }
}

TEST_F(rocpd_pmc_name_contract_interface, disabled_metrics_insert_nothing)
{
    handle_gpu(0, gpu::metrics{});

    EXPECT_TRUE(writer().pmc_events().empty());
}

}  // namespace
