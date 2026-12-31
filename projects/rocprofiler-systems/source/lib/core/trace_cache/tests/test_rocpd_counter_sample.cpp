// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "core/agent.hpp"
#include "core/collection/counter_schema.hpp"
#include "core/trace_cache/counter_records.hpp"
#include "core/trace_cache/metadata_registry.hpp"
#include "core/trace_cache/rocpd_processor.hpp"

#include "fake_profiler_hub_writer.hpp"
#include "rocpd_processor_harness.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace rocprofsys::trace_cache
{
namespace
{
using collection::column_spec;
using collection::counter_schema;
using collection::k_no_value;
using testing::rocpd_processor_harness;
using testing::mock_profiler_hub::policy;

constexpr std::uint64_t k_first_ts    = 1'000'000'000'002'000;
constexpr std::uint64_t k_second_ts   = 1'000'000'000'003'000;
constexpr std::uint64_t k_gap_begin   = 1'000'000'000'004'000;
constexpr double        k_busy        = 85.0;
constexpr double        k_temp        = 72.0;
constexpr std::uint32_t k_missing_gpu = 7;

[[nodiscard]] column_spec
make_column(const std::string& name, const std::string& unit)
{
    return { .symbol              = name,
             .description         = name + " description",
             .unit                = unit,
             .pmc_name            = name,
             .perfetto_track_name = "GPU " + name,
             .rocpd_track_name    = name + "_track",
             .category_id         = 0 };
}

[[nodiscard]] counter_schema
make_gpu_schema(std::uint32_t device = 0)
{
    return { .agent          = agent_type::gpu,
             .agent_index    = device,
             .target_arch    = "GPU",
             .event_category = "amd_smi",
             .columns        = { make_column("busy", "%"), make_column("temp", "C") } };
}

[[nodiscard]] info::pmc
make_registry_pmc(const std::string& name)
{
    return { .type             = agent_type::gpu,
             .agent_type_index = 0,
             .target_arch      = "GPU",
             .event_code       = 0,
             .instance_id      = 0,
             .name             = name,
             .symbol           = name,
             .description      = "registry description",
             .long_description = {},
             .component        = {},
             .units            = "%",
             .value_type       = "ABS",
             .block            = {},
             .expression       = {},
             .is_constant      = 0,
             .is_derived       = 0,
             .extdata          = "{}" };
}

class rocpd_counter_sample_test_interface : public ::testing::Test
{
protected:
    /** Prepares the processor over the metadata, runs `records` (parsed_counter_sample /
     * gap_marker) and finalizes it.
     */
    void process(const std::function<void(rocpd_processor_t<policy>&)>& records = {})
    {
        rocpd_processor_harness::seed_process(*m_metadata);
        m_harness.prepare(m_metadata, { rocpd_processor_harness::gpu_agent() });
        if(records)
        {
            records(m_harness.processor());
        }
        m_harness.processor().finalize_processing();
    }

    [[nodiscard]] const auto& writer() const { return m_harness.writer(); }

    [[nodiscard]] std::vector<std::string> pmc_names() const
    {
        std::vector<std::string> names;
        for(const auto& pmc_row : writer().pmc_infos())
        {
            names.push_back(pmc_row.unique_id.name);
        }
        std::ranges::sort(names);
        return names;
    }

    [[nodiscard]] std::size_t track_count(const std::string& name) const
    {
        return static_cast<std::size_t>(
            std::ranges::count_if(writer().tracks(), [&name](const auto& track) {
                return track.name == name;
            }));
    }

    std::shared_ptr<metadata_registry> m_metadata = std::make_shared<metadata_registry>();
    rocpd_processor_harness            m_harness;
};
}  // namespace

TEST_F(rocpd_counter_sample_test_interface, schema_columns_register_pmc_info)
{
    static_cast<void>(m_metadata->add_counter_schema(make_gpu_schema()));

    process();

    std::vector<std::vector<std::string>> rows;
    for(const auto& pmc_row : writer().pmc_infos())
    {
        rows.push_back({ pmc_row.unique_id.name, pmc_row.symbol,
                         pmc_row.description.value_or(""), pmc_row.units.value_or(""),
                         pmc_row.target_arch.value_or(""),
                         pmc_row.unique_id.agent->agent_type.value_or("") });
    }
    std::ranges::sort(rows);
    EXPECT_EQ(rows, (std::vector<std::vector<std::string>>{
                        { "busy", "busy", "busy description", "%", "GPU", "GPU" },
                        { "temp", "temp", "temp description", "C", "GPU", "GPU" } }));
}

TEST_F(rocpd_counter_sample_test_interface, schema_columns_register_their_tracks)
{
    static_cast<void>(m_metadata->add_counter_schema(make_gpu_schema()));

    process();

    EXPECT_EQ(track_count("busy_track"), 1U);
    EXPECT_EQ(track_count("temp_track"), 1U);
}

TEST_F(rocpd_counter_sample_test_interface,
       pmc_info_and_track_known_to_the_registry_are_registered_once)
{
    m_metadata->add_pmc_info(make_registry_pmc("busy"));
    m_metadata->ensure_track("busy_track", std::nullopt);
    static_cast<void>(m_metadata->add_counter_schema(make_gpu_schema()));

    process();

    EXPECT_EQ(pmc_names(), (std::vector<std::string>{ "busy", "temp" }));
    EXPECT_EQ(track_count("busy_track"), 1U);
    EXPECT_EQ(writer().track_registrations("busy_track"), 1U);
}

TEST_F(rocpd_counter_sample_test_interface, schema_with_thread_links_track_to_thread)
{
    constexpr std::size_t k_unseen_thread = 4242;  // not in the registry
    auto                  schema          = make_gpu_schema();
    schema.thread_id                      = k_unseen_thread;
    static_cast<void>(m_metadata->add_counter_schema(schema));

    process([](rocpd_processor_t<policy>& processor) {
        processor.handle(parsed_counter_sample{
            .schema_id = 0, .timestamp_ns = k_first_ts, .values = { k_busy, k_temp } });
    });

    for(const auto& track : writer().tracks())
    {
        if(track.name == "busy_track")
        {
            EXPECT_EQ(track.thread_id, k_unseen_thread);
        }
    }
    EXPECT_EQ(track_count("busy_track"), 1U);
    EXPECT_EQ(std::ranges::count(writer().threads(), k_unseen_thread,
                                 [](const auto& thread) { return thread.thread_id; }),
              1);
}

TEST_F(rocpd_counter_sample_test_interface, schema_without_agent_fails)
{
    static_cast<void>(m_metadata->add_counter_schema(make_gpu_schema(k_missing_gpu)));

    EXPECT_THROW(process(), std::out_of_range);
}

TEST_F(rocpd_counter_sample_test_interface,
       sample_values_become_pmc_events_with_the_schema_category)
{
    static_cast<void>(m_metadata->add_counter_schema(make_gpu_schema()));

    process([](rocpd_processor_t<policy>& processor) {
        processor.handle(parsed_counter_sample{
            .schema_id = 0, .timestamp_ns = k_first_ts, .values = { k_busy, k_temp } });
    });

    const auto events = writer().pmc_events();
    ASSERT_EQ(events.size(), 2U);
    for(const auto& event : events)
    {
        EXPECT_EQ(event.timestamp, k_first_ts);
        EXPECT_EQ(event.category, "amd_smi");
    }
    EXPECT_EQ(events[0].value, k_busy);
    EXPECT_EQ(events[1].value, k_temp);
}

TEST_F(rocpd_counter_sample_test_interface, nan_values_are_skipped)
{
    static_cast<void>(m_metadata->add_counter_schema(make_gpu_schema()));

    process([](rocpd_processor_t<policy>& processor) {
        processor.handle(parsed_counter_sample{ .schema_id    = 0,
                                                .timestamp_ns = k_first_ts,
                                                .values       = { k_no_value, k_temp } });
    });

    const auto events = writer().pmc_events();
    ASSERT_EQ(events.size(), 1U);
    EXPECT_EQ(events[0].value, k_temp);
}

TEST_F(rocpd_counter_sample_test_interface,
       gap_writes_zero_only_for_columns_that_had_a_value)
{
    static_cast<void>(m_metadata->add_counter_schema(make_gpu_schema()));

    process([](rocpd_processor_t<policy>& processor) {
        processor.handle(parsed_counter_sample{ .schema_id    = 0,
                                                .timestamp_ns = k_first_ts,
                                                .values       = { k_no_value, k_temp } });
        processor.handle(gap_marker{ .begin_ns = k_gap_begin });
    });

    const auto events = writer().pmc_events();
    ASSERT_EQ(events.size(), 2U);
    EXPECT_EQ(events[1].timestamp, k_gap_begin);
    EXPECT_EQ(events[1].value, 0.0);
    EXPECT_EQ(events[0].track.name, "temp_track");
    EXPECT_EQ(events[1].track.name, "temp_track");
}

TEST_F(rocpd_counter_sample_test_interface, value_count_mismatch_drops_the_sample)
{
    static_cast<void>(m_metadata->add_counter_schema(make_gpu_schema()));

    process([](rocpd_processor_t<policy>& processor) {
        processor.handle(parsed_counter_sample{
            .schema_id = 0, .timestamp_ns = k_first_ts, .values = { k_busy } });
        processor.handle(parsed_counter_sample{
            .schema_id = 0, .timestamp_ns = k_second_ts, .values = { k_busy } });
    });

    EXPECT_TRUE(writer().pmc_events().empty());
}

TEST_F(rocpd_counter_sample_test_interface, sample_of_unknown_schema_is_dropped)
{
    process([](rocpd_processor_t<policy>& processor) {
        processor.handle(parsed_counter_sample{
            .schema_id = 0, .timestamp_ns = k_first_ts, .values = { k_busy, k_temp } });
        processor.handle(parsed_counter_sample{
            .schema_id = 0, .timestamp_ns = k_first_ts, .values = { k_busy, k_temp } });
    });

    EXPECT_TRUE(writer().pmc_events().empty());
}
}  // namespace rocprofsys::trace_cache
