// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "cached_track_reader.hpp"
#include "common/thread_pool.hpp"
#include "connection_source.hpp"
#include "format_source.hpp"
#include "profiler-hub/c/profiler_hub_types.h"
#include "reader_catalog.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{

using profiler_hub::cached_track_reader;
using profiler_hub::catalog_cache_t;
using profiler_hub::connection_source;
using profiler_hub::format_source;
using profiler_hub::histogram_grid_t;
using profiler_hub::reader_catalog_t;
using profiler_hub::resolved_event_query;
using profiler_hub::track_read_options;
using profiler_hub::track_row_reader;
namespace reader_types = profiler_hub::reader_types;

constexpr const char* k_name = "defaults-probe";

class no_connections final : public connection_source
{
public:
    [[nodiscard]] std::unique_ptr<track_row_reader> acquire() override { return nullptr; }
    [[nodiscard]] std::unique_ptr<track_row_reader> try_acquire() override
    {
        return nullptr;
    }
};

// Overrides only the pure-virtual members, so every other hook is the base default.
class defaults_only_source final : public format_source
{
public:
    defaults_only_source()
    : format_source{ k_name }
    , m_catalog{ std::make_shared<reader_catalog_t>() }
    {}

    [[nodiscard]] const std::shared_ptr<reader_catalog_t>& catalog() const override
    {
        return m_catalog;
    }
    void load_catalog(profiler_hub::common::thread_pool&, const catalog_cache_t&) override
    {}
    [[nodiscard]] connection_source& track_reads() override { return m_connections; }
    [[nodiscard]] reader_types::track_info_ptr_t track_of(
        const reader_types::timeline_event_t&) override
    {
        return nullptr;
    }
    [[nodiscard]] reader_types::histogram_t histogram(const histogram_grid_t&) override
    {
        return {};
    }

private:
    std::shared_ptr<reader_catalog_t> m_catalog;
    no_connections                    m_connections;
};

reader_types::timeline_event_t
region_event()
{
    reader_types::timeline_event_t event{};
    event.unique_identifier = { 1, reader_types::event_type_t::region };
    return event;
}

// FS-01
TEST(FormatSourceDefaults, LifecycleHooksAreNoOps)
{
    defaults_only_source source;
    const auto           catalog_before = source.catalog();
    const auto           uses_before    = catalog_before.use_count();

    profiler_hub::common::thread_pool workers{ 1 };
    no_connections                    connections;
    cached_track_reader reader{ connections, workers, track_read_options{} };

    EXPECT_NO_THROW(source.finish_load());
    EXPECT_NO_THROW(source.attach_reader(reader));

    EXPECT_EQ(source.catalog(), catalog_before);
    EXPECT_EQ(source.catalog().use_count(), uses_before);
    EXPECT_EQ(&source.track_reads(), &source.track_reads());
}

// FS-02
TEST(FormatSourceDefaults, EmptyDetailLookups)
{
    defaults_only_source source;
    const auto           event = region_event();

    EXPECT_TRUE(source.correlated_events(event).empty());
    EXPECT_TRUE(source.call_stack(event).empty());
    EXPECT_EQ(source.region_details(event), std::nullopt);
    EXPECT_EQ(source.kernel_dispatch_details(event), std::nullopt);
    EXPECT_EQ(source.memory_copy_details(event), std::nullopt);
    EXPECT_EQ(source.memory_alloc_details(event), std::nullopt);
}

// FS-03
TEST(FormatSourceDefaults, SummaryAndTableCapabilityAreOff)
{
    defaults_only_source source;

    const resolved_event_query                         query{};
    std::vector<profiler_hub::name_duration_summary_t> rows(2);
    rows[0].name = "kept";
    EXPECT_FALSE(source.summarize_name_durations(
        query, static_cast<uint32_t>(PH_EVENT_TYPE_REGION), rows));
    ASSERT_EQ(rows.size(), 2u);
    EXPECT_EQ(rows[0].name, "kept");
    EXPECT_FALSE(source.supports_table_events());
}

// FS-04
TEST(FormatSourceDefaults, TableReadsThrow)
{
    defaults_only_source       source;
    const resolved_event_query query{};

    try
    {
        (void) source.read_table_events(
            query, static_cast<uint32_t>(PH_EVENT_TYPE_REGION), 0, 0, nullptr, 0);
        FAIL() << "read_table_events did not throw";
    } catch(const std::logic_error& error)
    {
        EXPECT_EQ(std::string{ error.what() },
                  std::string{ k_name } +
                      ": read_table_events is not available for this format");
    }

    uint64_t first = 7;
    uint64_t last  = 9;
    try
    {
        (void) source.table_event_id_span(
            static_cast<uint32_t>(PH_EVENT_TYPE_REGION), first, last);
        FAIL() << "table_event_id_span did not throw";
    } catch(const std::logic_error& error)
    {
        EXPECT_EQ(std::string{ error.what() },
                  std::string{ k_name } +
                      ": table_event_id_span is not available for this format");
    }
    EXPECT_EQ(first, 7u);
    EXPECT_EQ(last, 9u);
}

}  // namespace
