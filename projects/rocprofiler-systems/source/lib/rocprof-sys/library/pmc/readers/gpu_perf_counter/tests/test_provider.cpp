// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "library/pmc/device_providers/rocprofiler_sdk/provider.hpp"
#include "library/pmc/readers/gpu_perf_counter/types.hpp"
#include "mock_backend.hpp"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace rocprofsys::pmc::device_providers::rocprofiler_sdk
{
namespace
{
using readers::gpu_perf_counter::counter_definition;
using readers::gpu_perf_counter::counter_metadata;
using readers::gpu_perf_counter::enabled_metrics;
using ::testing::_;
using ::testing::Return;
using ::testing::StrictMock;

// NOLINTBEGIN(readability-identifier-naming)
using MockBackend = rocprofsys::backends::rocprofiler_sdk::testing::mock_backend;
using MockBackendImpl =
    StrictMock<rocprofsys::backends::rocprofiler_sdk::testing::mock_backend_impl>;
// NOLINTEND(readability-identifier-naming)
using MockBackendFactory =
    rocprofsys::backends::rocprofiler_sdk::testing::mock_backend_factory;
using MockProvider = provider<MockBackendFactory>;

constexpr std::uint64_t k_agent_handle   = 7;
constexpr std::uint32_t k_context_handle = 300;

constexpr std::uint64_t k_busy_id        = 1;
constexpr std::uint64_t k_active_id      = 2;
constexpr std::uint64_t k_simd_count_id  = 3;
constexpr std::uint64_t k_simd_num_id    = 4;
constexpr std::uint64_t k_mfma_util_id   = 5;
constexpr std::uint64_t k_waves_id       = 6;
constexpr std::uint64_t k_waves_sum_id   = 7;
constexpr std::uint64_t k_lds_level_id   = 8;
constexpr std::uint64_t k_lds_insts_id   = 9;
constexpr std::uint64_t k_lds_latency_id = 10;

counter_metadata
catalog_counter(std::uint64_t counter_id, std::string name, std::string expression = {})
{
    auto meta       = counter_metadata{};
    meta.counter_id = counter_id;
    meta.name       = std::move(name);
    meta.is_derived = !expression.empty();
    meta.expression = std::move(expression);
    return meta;
}

// Counters and definitions as rocprofiler-sdk reports them for gfx942.
std::vector<counter_metadata>
sdk_catalog()
{
    auto simd_count        = catalog_counter(k_simd_count_id, "simd_count");
    simd_count.is_constant = true;
    return {
        catalog_counter(k_busy_id, "SQ_VALU_MFMA_BUSY_CYCLES"),
        catalog_counter(k_active_id, "GRBM_GUI_ACTIVE"),
        simd_count,
        catalog_counter(k_simd_num_id, "SIMD_NUM", "simd_count"),
        catalog_counter(k_mfma_util_id, "MfmaUtil",
                        "reduce(SQ_VALU_MFMA_BUSY_CYCLES,sum)/"
                        "(reduce(GRBM_GUI_ACTIVE,max)*SIMD_NUM)*100"),
        catalog_counter(k_waves_id, "SQ_WAVES"),
        catalog_counter(k_waves_sum_id, "SQ_WAVES_sum", "reduce(SQ_WAVES,sum)"),
        catalog_counter(k_lds_level_id, "SQ_INST_LEVEL_LDS"),
        catalog_counter(k_lds_insts_id, "SQ_INSTS_LDS"),
        catalog_counter(k_lds_latency_id, "LdsLatency",
                        "reduce(accumulate(SQ_INST_LEVEL_LDS, HIGH_RES),sum)/"
                        "reduce(SQ_INSTS_LDS,sum)"),
    };
}

enabled_metrics
enable_on_device_0(std::initializer_list<const char*> names)
{
    auto definitions = std::vector<counter_definition>{};
    for(const char* name : names)
    {
        definitions.push_back({ .name = name, .device_index = 0 });
    }
    return enabled_metrics{ std::move(definitions) };
}

class sdk_provider_derived_counters_test_interface : public ::testing::Test
{
protected:
    void SetUp() override
    {
        m_mock = std::make_shared<MockBackendImpl>();
        MockBackendFactory::set_mock(m_mock);
        expect_catalog_provider();
    }

    void TearDown() override { MockBackendFactory::reset(); }

    /** Builds the provider for one agent and returns the counter ids it passed to
     * create_counter_config, sorted. */
    [[nodiscard]] std::vector<std::uint64_t> build(
        std::initializer_list<const char*> enabled)
    {
        auto agent               = std::make_shared<rocprofsys::agent>();
        agent->type              = agent_type::gpu;
        agent->handle            = k_agent_handle;
        agent->device_id         = 0;
        agent->device_type_index = 0;
        agent->name              = "GPU 0";
        agent->product_name      = "GPU 0";
        agent->vendor_name       = "AMD";

        m_provider = std::make_unique<MockProvider>(
            std::vector<std::shared_ptr<rocprofsys::agent>>{ agent },
            enable_on_device_0(enabled));
        std::ranges::sort(m_config_ids);
        return m_config_ids;
    }

    [[nodiscard]] std::vector<std::string> reported_counter_names() const
    {
        auto names = std::vector<std::string>{};
        for(const auto& device :
            m_provider->get_devices<MockProvider::device_t>(device_type::gpu))
        {
            for(const auto& meta : device->get_counter_metadata())
            {
                names.push_back(meta.name);
            }
        }
        return names;
    }

    std::shared_ptr<MockBackendImpl> m_mock;
    std::unique_ptr<MockProvider>    m_provider;

private:
    void expect_catalog_provider()
    {
        const auto catalog =
            std::make_shared<std::vector<counter_metadata>>(sdk_catalog());

        EXPECT_CALL(*m_mock, iterate_agent_supported_counters(_, _, _))
            .WillOnce([catalog](MockBackend::agent_id_t,
                                MockBackend::available_counters_cb_t callback,
                                void*                                user_data) {
                auto ids = std::vector<MockBackend::counter_id_t>{};
                for(const auto& meta : *catalog)
                {
                    ids.push_back({ meta.counter_id });
                }
                callback({}, ids.data(), ids.size(), user_data);
                return MockBackend::status_success;
            });

        EXPECT_CALL(*m_mock, query_counter_details(_))
            .WillRepeatedly([catalog](MockBackend::counter_id_t counter_id) {
                const auto itr = std::ranges::find(*catalog, counter_id.handle,
                                                   &counter_metadata::counter_id);
                return std::vector<counter_metadata>{ *itr };
            });

        EXPECT_CALL(*m_mock, create_counter_config(_, _, _, _))
            .WillOnce([this](MockBackend::agent_id_t, MockBackend::counter_id_t* ids,
                             std::size_t                       count,
                             MockBackend::counter_config_id_t* config) {
                for(const auto& counter_id : std::span{ ids, count })
                {
                    m_config_ids.push_back(counter_id.handle);
                }
                config->handle = 1;
                return MockBackend::status_success;
            });

        EXPECT_CALL(*m_mock, create_context(_))
            .WillOnce(
                [](MockBackend::context_id_t* ctx) { ctx->handle = k_context_handle; });
        EXPECT_CALL(*m_mock, configure_device_counting_service(_, _, _, _, _))
            .WillOnce(Return(MockBackend::status_success));
    }

    std::vector<std::uint64_t> m_config_ids;
};
}  // namespace

TEST_F(sdk_provider_derived_counters_test_interface,
       ratio_counter_is_configured_through_its_inputs_and_reported_by_name)
{
    const auto config_ids = build({ "MfmaUtil" });

    EXPECT_EQ(config_ids,
              (std::vector<std::uint64_t>{ k_busy_id, k_active_id, k_simd_count_id }));
    EXPECT_THAT(reported_counter_names(), ::testing::ElementsAre("MfmaUtil"));
}

TEST_F(sdk_provider_derived_counters_test_interface,
       constant_and_linear_counters_are_configured_themselves)
{
    const auto config_ids = build({ "SIMD_NUM", "SQ_WAVES_sum" });

    EXPECT_EQ(config_ids, (std::vector<std::uint64_t>{ k_simd_num_id, k_waves_sum_id }));
    EXPECT_THAT(reported_counter_names(),
                ::testing::UnorderedElementsAre("SIMD_NUM", "SQ_WAVES_sum"));
}

TEST_F(sdk_provider_derived_counters_test_interface,
       accumulate_counter_is_rejected_and_the_others_are_still_collected)
{
    const auto config_ids = build({ "LdsLatency", "SQ_WAVES" });

    EXPECT_EQ(config_ids, (std::vector<std::uint64_t>{ k_waves_id }));
    EXPECT_THAT(reported_counter_names(), ::testing::ElementsAre("SQ_WAVES"));
}
}  // namespace rocprofsys::pmc::device_providers::rocprofiler_sdk
