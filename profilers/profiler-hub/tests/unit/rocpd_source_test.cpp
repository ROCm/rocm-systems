// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "kineto_fixture.hpp"
#include "rocpd_v2_fixture.hpp"
#include "trace_fixtures.hpp"

#include "common/thread_pool.hpp"
#include "event_query.hpp"
#include "format_source.hpp"
#include "formats/rocpd/rocpd_probe.hpp"
#include "formats/rocpd/rocpd_source.hpp"
#include "profiler-hub/c/profiler_hub_types.h"
#include "profiler-hub/cpp/reader.hpp"
#include "profiler-hub/cpp/storage.hpp"
#include "reader_catalog.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace
{

namespace fs = std::filesystem;
using namespace profiler_hub;
using reader_types::event_type_t;
using reader_types::timeline_event_t;

// ---- Files ---------------------------------------------------------------------

// Like the shared GPU trace, but every event of the rich file carries stack id 1, and
// the thread holds an outer region around an inner one. The correlated events and the
// call stack of the inner region are then not empty.
void
write_rich_trace(const fs::path& path)
{
    fs::remove(path);
    auto writer = test::make_trace_writer(path.string());
    test::register_thread_track(*writer);

    writer_types::agent_info_t agent_info;
    agent_info.unique_id.agent_type = "GPU";
    agent_info.unique_id.type_index = 0;
    agent_info.node_id              = 1;
    agent_info.process_id           = 100;
    writer->register_agent_info(agent_info);

    writer_types::queue_info_t queue_info;
    queue_info.queue_id   = 30;
    queue_info.node_id    = 1;
    queue_info.process_id = 100;
    writer->register_queue_info(queue_info);

    writer_types::stream_info_t stream_info;
    stream_info.stream_id  = 40;
    stream_info.node_id    = 1;
    stream_info.process_id = 100;
    writer->register_stream_info(stream_info);

    writer_types::code_object_info_t code_object_info;
    code_object_info.id         = 10;
    code_object_info.node_id    = 1;
    code_object_info.process_id = 100;
    writer->register_code_object_info(code_object_info);

    writer_types::kernel_symbol_info_t kernel_symbol_info;
    kernel_symbol_info.id          = 20;
    kernel_symbol_info.node_id     = 1;
    kernel_symbol_info.process_id  = 100;
    kernel_symbol_info.code_obj_id = code_object_info.id;
    writer->register_kernel_symbol_info(kernel_symbol_info);

    writer_types::trace_environment_t environment;
    environment.node_id    = 1;
    environment.process_id = 100;
    environment.thread_id  = 200;
    environment.agent_id   = agent_info.unique_id;
    environment.queue_id   = queue_info.queue_id;
    environment.stream_id  = stream_info.stream_id;

    writer_types::event_data_t event;
    event.stack_id = 1;

    test::insert_region(*writer, "outer", 1000, 5000);
    test::insert_region(*writer, "inner", 2000, 3000);

    writer_types::kernel_dispatch_data_t kernel;
    kernel.kernel_symbol_id = kernel_symbol_info.id;
    kernel.start_timestamp  = 2100;
    kernel.end_timestamp    = 2600;
    kernel.name             = "kernel-k";
    kernel.event            = event;
    writer->insert_kernel_dispatch_data(kernel, environment);

    writer_types::memory_copy_data_t copy;
    copy.name            = "copy-c";
    copy.region_name     = "copy-c";
    copy.start_timestamp = 2200;
    copy.end_timestamp   = 2300;
    copy.size            = 64;
    copy.event           = event;
    writer->insert_memory_copy_data(copy, environment);

    writer_types::memory_alloc_data_t alloc;
    alloc.type            = "ALLOC";
    alloc.level           = "REAL";
    alloc.start_timestamp = 2400;
    alloc.end_timestamp   = 2500;
    alloc.size            = 64;
    alloc.event           = event;
    writer->insert_memory_alloc_data(alloc, environment);
    writer->flush_in_memory_data_to_disk();
}

// ---- The file under test and the reader that answers the same questions ----------

[[nodiscard]] source_request_t
request_for(const fs::path& path)
{
    const auto probe = rocpd_probe(path.string());
    if(probe.status != PH_RESULT_SUCCESS)
    {
        throw std::runtime_error{ "probe failed: " + probe.message };
    }
    return source_request_t{ path.string(),
                             probe.uuid,
                             { probe.trace_schema, probe.schema_version } };
}

/** A progress callback that records what it is told. It may be called from a worker
 *  thread, so the list is guarded. */
class progress_log_t
{
public:
    [[nodiscard]] catalog_progress_fn callback()
    {
        return [this](const std::string& text, std::optional<double> fraction) {
            const std::scoped_lock lock{ m_mutex };
            m_entries.emplace_back(text, fraction);
        };
    }

    [[nodiscard]] std::vector<std::pair<std::string, std::optional<double>>> entries()
    {
        const std::scoped_lock lock{ m_mutex };
        return m_entries;
    }

    [[nodiscard]] std::vector<std::string> texts()
    {
        std::vector<std::string> result;
        for(const auto& entry : entries())
        {
            result.push_back(entry.first);
        }
        return result;
    }

    [[nodiscard]] size_t count_of(const std::string& text)
    {
        const auto all = texts();
        return static_cast<size_t>(std::count(all.begin(), all.end(), text));
    }

private:
    std::mutex                                                 m_mutex;
    std::vector<std::pair<std::string, std::optional<double>>> m_entries;
};

/** One file opened both ways: through rocpd_source, and by a standalone reader_t that
 *  is the reference. */
struct opened_t
{
    explicit opened_t(const fs::path& file)
    : path{ file }
    , source{ request_for(file) }
    , reference{ std::make_unique<storage_t>(file.string(), "") }
    {}

    void load(const catalog_cache_t& cache = {})
    {
        common::thread_pool workers{ 4 };
        source.load_catalog(workers, cache);
    }

    /** Every event of every track of the reference reader. */
    [[nodiscard]] std::vector<timeline_event_t> all_events() const
    {
        std::vector<timeline_event_t> events;
        for(const auto& track : reference.get_all_tracks())
        {
            const auto of_track = reference.get_events_for_track(track, {});
            events.insert(events.end(), of_track.begin(), of_track.end());
        }
        return events;
    }

    /** The first event of @p type (and @p name, when given). */
    [[nodiscard]] timeline_event_t event_of(event_type_t     type,
                                            std::string_view name = {}) const
    {
        for(const auto& event : all_events())
        {
            if(event.unique_identifier.type != type) continue;
            if(!name.empty() && event.display_name != name) continue;
            return event;
        }
        throw std::runtime_error{ "the file has no such event" };
    }

    fs::path     path;
    rocpd_source source;
    reader_t     reference;
};

[[nodiscard]] catalog_cache_t
cache_for(const fs::path& dir, const fs::path& trace, progress_log_t& log)
{
    catalog_cache_t cache;
    cache.root     = (dir / "cache").string();
    cache.paths    = { trace.string() };
    cache.index    = 0;
    cache.progress = log.callback();
    return cache;
}

// ---- Comparisons ---------------------------------------------------------------

void
expect_same_event(const timeline_event_t& got, const timeline_event_t& want)
{
    EXPECT_EQ(got.unique_identifier.id, want.unique_identifier.id);
    EXPECT_EQ(got.unique_identifier.type, want.unique_identifier.type);
    EXPECT_EQ(got.start_timestamp, want.start_timestamp);
    EXPECT_EQ(got.end_timestamp, want.end_timestamp);
    EXPECT_EQ(got.display_name, want.display_name);
    EXPECT_EQ(got.category, want.category);
    ASSERT_EQ(got.track != nullptr, want.track != nullptr);
    if(got.track != nullptr)
    {
        EXPECT_EQ(got.track->id, want.track->id);
    }
}

template <typename T, typename IdOf>
void
expect_same_info(const char*               what,
                 const std::shared_ptr<T>& got,
                 const std::shared_ptr<T>& want,
                 IdOf                      id_of)
{
    EXPECT_EQ(got != nullptr, want != nullptr) << what;
    if(got != nullptr && want != nullptr)
    {
        EXPECT_EQ(id_of(*got), id_of(*want)) << what;
    }
}

void
expect_same_event_data(const reader_types::event_data_ptr_t& got,
                       const reader_types::event_data_ptr_t& want)
{
    ASSERT_EQ(got != nullptr, want != nullptr);
    if(got == nullptr) return;
    EXPECT_EQ(got->stack_id, want->stack_id);
    EXPECT_EQ(got->parent_stack_id, want->parent_stack_id);
    EXPECT_EQ(got->correlation_id, want->correlation_id);
    EXPECT_EQ(got->event_category, want->event_category);
    EXPECT_EQ(got->extdata, want->extdata);
}

void
expect_same_histogram(const reader_types::histogram_t& got,
                      const reader_types::histogram_t& want)
{
    EXPECT_EQ(got.origin_ts, want.origin_ts);
    EXPECT_EQ(got.bucket_size, want.bucket_size);
    EXPECT_EQ(got.bucket_count, want.bucket_count);
    ASSERT_EQ(got.tracks.size(), want.tracks.size());
    for(size_t i = 0; i < got.tracks.size(); ++i)
    {
        SCOPED_TRACE("track " + std::to_string(i));
        ASSERT_NE(got.tracks[i].track, nullptr);
        ASSERT_NE(want.tracks[i].track, nullptr);
        EXPECT_EQ(got.tracks[i].track->id, want.tracks[i].track->id);
        ASSERT_EQ(got.tracks[i].buckets.size(), want.tracks[i].buckets.size());
        for(size_t b = 0; b < got.tracks[i].buckets.size(); ++b)
        {
            EXPECT_EQ(got.tracks[i].buckets[b].bucket_index,
                      want.tracks[i].buckets[b].bucket_index);
            EXPECT_EQ(got.tracks[i].buckets[b].event_count,
                      want.tracks[i].buckets[b].event_count);
            EXPECT_EQ(got.tracks[i].buckets[b].value, want.tracks[i].buckets[b].value);
        }
    }
}

[[nodiscard]] size_t
bucket_events(const reader_types::histogram_t& histogram)
{
    size_t total = 0;
    for(const auto& track : histogram.tracks)
    {
        for(const auto& bucket : track.buckets)
        {
            total += bucket.event_count;
        }
    }
    return total;
}

// ---- Construction and the catalog ------------------------------------------------

// RS-01: the plan asks for name() to be "rocpd". format_source keeps the name private
// and uses it only in the message of a declined call, so the name cannot be read from
// outside. The row asserts what a caller can see: a source built from a probed
// request is a format_source, and its catalog and track reads are usable at once.
TEST(RocpdSource, NameAndRequest)
{
    static_assert(std::is_base_of_v<format_source, rocpd_source>);
    static_assert(std::is_final_v<rocpd_source>);

    const test::scoped_test_dir dir;
    const fs::path              path = dir.path() / "t.db";
    test::write_gpu_trace(path.string());

    rocpd_source   source{ request_for(path) };
    format_source& as_format = source;
    ASSERT_NE(as_format.catalog(), nullptr);
    EXPECT_TRUE(as_format.catalog()->tracks.empty()) << "nothing is loaded yet";
    EXPECT_NE(as_format.track_reads().try_acquire(), nullptr);
}

// RS-02
TEST(RocpdSource, CatalogIsStable)
{
    const test::scoped_test_dir dir;
    const fs::path              path = dir.path() / "t.db";
    test::write_gpu_trace(path.string());

    opened_t    opened{ path };
    const auto& before = opened.source.catalog();
    const auto  held   = before;
    ASSERT_NE(held, nullptr);
    EXPECT_EQ(&opened.source.catalog(), &before);

    opened.load();
    EXPECT_EQ(opened.source.catalog(), held) << "load_catalog fills the same catalog";
    EXPECT_FALSE(held->tracks.empty());
}

// RS-03
TEST(RocpdSource, LoadCatalogFillsTracks)
{
    const test::scoped_test_dir dir;
    const fs::path              path = dir.path() / "t.db";
    test::write_gpu_trace(path.string());

    opened_t opened{ path };
    opened.load();

    const auto& catalog = *opened.source.catalog();
    const auto  want    = opened.reference.get_all_tracks();
    ASSERT_FALSE(want.empty());
    ASSERT_EQ(catalog.tracks.size(), want.size());
    for(size_t i = 0; i < want.size(); ++i)
    {
        SCOPED_TRACE("track " + std::to_string(i));
        ASSERT_NE(catalog.tracks[i], nullptr);
        EXPECT_EQ(catalog.tracks[i]->name, want[i]->name);
        EXPECT_EQ(catalog.tracks[i]->event_count, want[i]->event_count);
        EXPECT_EQ(catalog.tracks[i]->category, want[i]->category);
        EXPECT_EQ(catalog.tracks[i]->start_ts, want[i]->start_ts);
        EXPECT_EQ(catalog.tracks[i]->end_ts, want[i]->end_ts);
    }
    EXPECT_EQ(catalog.nodes.size(), opened.reference.get_all_nodes().size());
    EXPECT_EQ(catalog.agents.size(), opened.reference.get_all_agents().size());
    EXPECT_EQ(catalog.processes.size(), opened.reference.get_all_processes().size());
    EXPECT_EQ(catalog.threads.size(), opened.reference.get_all_threads().size());
    EXPECT_EQ(catalog.streams.size(), opened.reference.get_all_streams().size());
    EXPECT_EQ(catalog.queues.size(), opened.reference.get_all_queues().size());
}

// RS-04
TEST(RocpdSource, CacheFieldsRecorded)
{
    const test::scoped_test_dir dir;
    const fs::path              path = dir.path() / "t.db";
    test::write_gpu_trace(path.string());

    opened_t        opened{ path };
    catalog_cache_t cache;
    cache.root  = (dir.path() / "c").string();
    cache.paths = { "a", "b" };
    cache.index = 1;
    opened.load(cache);

    const auto& catalog = *opened.source.catalog();
    EXPECT_EQ(catalog.aggregate_cache_root, (dir.path() / "c").string());
    EXPECT_EQ(catalog.aggregate_cache_paths, (std::vector<std::string>{ "a", "b" }));
    EXPECT_EQ(catalog.aggregate_cache_source, 1U);
}

// RS-05
TEST(RocpdSource, ProgressSavesDerivedTracks)
{
    const test::scoped_test_dir dir;
    const fs::path              path = dir.path() / "t.db";
    test::write_gpu_trace(path.string());

    opened_t       opened{ path };
    progress_log_t log;
    opened.load(cache_for(dir.path(), path, log));

    const auto entries = log.entries();
    ASSERT_GE(entries.size(), 2U) << "populate_reader_catalog reports before the save";
    EXPECT_EQ(log.count_of("Saving derived tracks"), 1U);
    EXPECT_EQ(entries.back().first, "Saving derived tracks")
        << "the save comes after every text of populate_reader_catalog";
    EXPECT_FALSE(entries.back().second.has_value());
}

// RS-06
TEST(RocpdSource, SecondLoadSkipsSaving)
{
    const test::scoped_test_dir dir;
    const fs::path              path = dir.path() / "t.db";
    test::write_gpu_trace(path.string());

    progress_log_t first_log;
    {
        opened_t first{ path };
        first.load(cache_for(dir.path(), path, first_log));
    }
    ASSERT_EQ(first_log.count_of("Saving derived tracks"), 1U)
        << "the first load has to save, or the second proves nothing";

    opened_t       second{ path };
    progress_log_t second_log;
    second.load(cache_for(dir.path(), path, second_log));

    EXPECT_EQ(second_log.count_of("Saving derived tracks"), 0U);
    EXPECT_TRUE(second.source.catalog()->derived_aggregates_ready);
    EXPECT_EQ(second.source.catalog()->tracks.size(),
              second.reference.get_all_tracks().size());
}

// RS-07
TEST(RocpdSource, NullProgressIsAllowed)
{
    const test::scoped_test_dir dir;
    const fs::path              path = dir.path() / "t.db";
    test::write_gpu_trace(path.string());

    opened_t        opened{ path };
    catalog_cache_t cache;
    cache.root  = (dir.path() / "cache").string();
    cache.paths = { path.string() };
    ASSERT_FALSE(static_cast<bool>(cache.progress));

    EXPECT_NO_THROW(opened.load(cache));
    EXPECT_FALSE(opened.source.catalog()->tracks.empty());
}

// ---- Reads -------------------------------------------------------------------------

// RS-08: the plan names events(track, 0, 0), which the interface no longer has; the
// whole-track read is events_for_track(track, {}).
TEST(RocpdSource, TrackReadsIsTheConnectionSource)
{
    const test::scoped_test_dir dir;
    const fs::path              path = dir.path() / "t.db";
    test::write_gpu_trace(path.string());

    opened_t opened{ path };
    opened.load();

    connection_source& first  = opened.source.track_reads();
    connection_source& second = opened.source.track_reads();
    EXPECT_EQ(&first, &second);

    const auto find_thread = [](const reader_types::track_info_list_t& tracks) {
        for(const auto& track : tracks)
        {
            if(track->category == reader_types::track_kind_t::thread) return track;
        }
        return reader_types::track_info_ptr_t{};
    };
    const auto catalog_track = find_thread(opened.source.catalog()->tracks);
    const auto want_track    = find_thread(opened.reference.get_all_tracks());
    ASSERT_NE(catalog_track, nullptr);
    ASSERT_NE(want_track, nullptr);

    const auto reader = first.acquire();
    ASSERT_NE(reader, nullptr);
    const auto got  = reader->events_for_track(catalog_track, {});
    const auto want = opened.reference.get_events_for_track(want_track, {});
    ASSERT_FALSE(want.empty());
    ASSERT_EQ(got.size(), want.size());
    for(size_t i = 0; i < got.size(); ++i)
    {
        SCOPED_TRACE("event " + std::to_string(i));
        expect_same_event(got[i], want[i]);
    }
}

// RS-09
TEST(RocpdSource, TrackOf)
{
    const test::scoped_test_dir dir;
    const fs::path              path = dir.path() / "t.db";
    test::write_gpu_trace(path.string());

    opened_t opened{ path };
    opened.load();

    for(const event_type_t type : { event_type_t::region,
                                    event_type_t::kernel_dispatch,
                                    event_type_t::memory_copy })
    {
        SCOPED_TRACE("type " + std::to_string(static_cast<int>(type)));
        const auto event = opened.event_of(type);
        const auto want  = opened.reference.track_of(event);
        const auto got   = opened.source.track_of(event);
        ASSERT_NE(want, nullptr);
        ASSERT_NE(got, nullptr);
        EXPECT_EQ(got->id, want->id);
    }
}

// RS-10
TEST(RocpdSource, TrackOfUnknownEventIsNull)
{
    const test::scoped_test_dir dir;
    const fs::path              path = dir.path() / "t.db";
    test::write_gpu_trace(path.string());

    opened_t opened{ path };
    opened.load();

    timeline_event_t event{};
    event.unique_identifier = { 999999999, event_type_t::region };
    EXPECT_EQ(opened.source.track_of(event), nullptr);
    EXPECT_EQ(opened.reference.track_of(event), nullptr);
}

// RS-11: the shared GPU trace has no stack ids, so both answers would be empty and
// the comparison would prove nothing. This file shares one stack id and nests two
// regions; the row first checks that the reference answer is not empty.
TEST(RocpdSource, CorrelatedAndCallStack)
{
    const test::scoped_test_dir dir;
    const fs::path              path = dir.path() / "t.db";
    write_rich_trace(path);

    opened_t opened{ path };
    opened.load();

    const auto inner = opened.event_of(event_type_t::region, "inner");

    const auto want_correlated = opened.reference.get_correlated_events(inner);
    ASSERT_FALSE(want_correlated.empty());
    auto got_correlated = opened.source.correlated_events(inner);
    ASSERT_EQ(got_correlated.size(), want_correlated.size());
    const auto key = [](const timeline_event_t& e) {
        return std::make_tuple(static_cast<int>(e.unique_identifier.type),
                               e.unique_identifier.id,
                               e.start_timestamp);
    };
    auto       sorted_want = want_correlated;
    const auto by_key = [&key](const timeline_event_t& a, const timeline_event_t& b) {
        return key(a) < key(b);
    };
    std::sort(sorted_want.begin(), sorted_want.end(), by_key);
    std::sort(got_correlated.begin(), got_correlated.end(), by_key);
    for(size_t i = 0; i < sorted_want.size(); ++i)
    {
        SCOPED_TRACE("correlated " + std::to_string(i));
        expect_same_event(got_correlated[i], sorted_want[i]);
    }

    const auto want_stack = opened.reference.get_call_stack(inner);
    ASSERT_FALSE(want_stack.empty());
    const auto got_stack = opened.source.call_stack(inner);
    ASSERT_EQ(got_stack.size(), want_stack.size());
    for(size_t i = 0; i < want_stack.size(); ++i)
    {
        SCOPED_TRACE("frame " + std::to_string(i));
        ASSERT_EQ(got_stack[i].program_counter.has_value(),
                  want_stack[i].program_counter.has_value());
        if(!want_stack[i].program_counter.has_value()) continue;
        EXPECT_EQ(got_stack[i].program_counter->function,
                  want_stack[i].program_counter->function);
        EXPECT_EQ(got_stack[i].program_counter->event_id,
                  want_stack[i].program_counter->event_id);
    }
}

// RS-12: each row first checks that the reference has an answer, so an empty pair of
// optionals cannot pass.
TEST(RocpdSource, Details)
{
    const test::scoped_test_dir dir;
    const fs::path              path = dir.path() / "t.db";
    test::write_gpu_trace(path.string());

    opened_t opened{ path };
    opened.load();

    {
        SCOPED_TRACE("region");
        const auto event = opened.event_of(event_type_t::region);
        const auto want  = opened.reference.get_region_details(event);
        const auto got   = opened.source.region_details(event);
        ASSERT_TRUE(want.has_value());
        ASSERT_TRUE(got.has_value());
        EXPECT_EQ(want->name, "region-a");
        EXPECT_EQ(got->name, want->name);
        EXPECT_EQ(got->start_timestamp, want->start_timestamp);
        EXPECT_EQ(got->end_timestamp, want->end_timestamp);
        EXPECT_EQ(got->extdata, want->extdata);
        EXPECT_EQ(got->args.size(), want->args.size());
        expect_same_event_data(got->event, want->event);
    }
    {
        SCOPED_TRACE("kernel dispatch");
        const auto event = opened.event_of(event_type_t::kernel_dispatch);
        const auto want  = opened.reference.get_kernel_dispatch_details(event);
        const auto got   = opened.source.kernel_dispatch_details(event);
        ASSERT_TRUE(want.has_value());
        ASSERT_TRUE(got.has_value());
        EXPECT_EQ(want->name, "kernel-k");
        EXPECT_EQ(got->name, want->name);
        EXPECT_EQ(got->dispatch_id, want->dispatch_id);
        EXPECT_EQ(got->start_timestamp, want->start_timestamp);
        EXPECT_EQ(got->end_timestamp, want->end_timestamp);
        EXPECT_EQ(got->private_segment_size, want->private_segment_size);
        EXPECT_EQ(got->group_segment_size, want->group_segment_size);
        EXPECT_EQ(got->workgroup_size_x, want->workgroup_size_x);
        EXPECT_EQ(got->workgroup_size_y, want->workgroup_size_y);
        EXPECT_EQ(got->workgroup_size_z, want->workgroup_size_z);
        EXPECT_EQ(got->grid_size_x, want->grid_size_x);
        EXPECT_EQ(got->grid_size_y, want->grid_size_y);
        EXPECT_EQ(got->grid_size_z, want->grid_size_z);
        EXPECT_EQ(got->extdata, want->extdata);
        expect_same_event_data(got->event, want->event);
        expect_same_info("node", got->node_info, want->node_info, [](const auto& i) {
            return i.node_id;
        });
        expect_same_info("process",
                         got->process_info,
                         want->process_info,
                         [](const auto& i) { return i.id; });
        expect_same_info("thread",
                         got->thread_info,
                         want->thread_info,
                         [](const auto& i) { return i.id; });
        expect_same_info("agent", got->agent_info, want->agent_info, [](const auto& i) {
            return i.id;
        });
        expect_same_info("kernel symbol",
                         got->kernel_symbol_info,
                         want->kernel_symbol_info,
                         [](const auto& i) { return i.id; });
        expect_same_info("code object",
                         got->code_object_info,
                         want->code_object_info,
                         [](const auto& i) { return i.id; });
        expect_same_info("stream",
                         got->stream_info,
                         want->stream_info,
                         [](const auto& i) { return i.stream_id; });
        expect_same_info("queue", got->queue_info, want->queue_info, [](const auto& i) {
            return i.queue_id;
        });
    }
    {
        SCOPED_TRACE("memory copy");
        const auto event = opened.event_of(event_type_t::memory_copy);
        const auto want  = opened.reference.get_memory_copy_details(event);
        const auto got   = opened.source.memory_copy_details(event);
        ASSERT_TRUE(want.has_value());
        ASSERT_TRUE(got.has_value());
        EXPECT_EQ(want->size, 64U);
        EXPECT_EQ(got->size, want->size);
        EXPECT_EQ(got->name, want->name);
        EXPECT_EQ(got->region_name, want->region_name);
        EXPECT_EQ(got->start_timestamp, want->start_timestamp);
        EXPECT_EQ(got->end_timestamp, want->end_timestamp);
        EXPECT_EQ(got->dst_address, want->dst_address);
        EXPECT_EQ(got->src_address, want->src_address);
        EXPECT_EQ(got->extdata, want->extdata);
        expect_same_event_data(got->event, want->event);
        expect_same_info("dst agent",
                         got->dst_agent_id,
                         want->dst_agent_id,
                         [](const auto& i) { return i.id; });
        expect_same_info("src agent",
                         got->src_agent_id,
                         want->src_agent_id,
                         [](const auto& i) { return i.id; });
        expect_same_info("node", got->node_info, want->node_info, [](const auto& i) {
            return i.node_id;
        });
        expect_same_info("process",
                         got->process_info,
                         want->process_info,
                         [](const auto& i) { return i.id; });
        expect_same_info("thread",
                         got->thread_info,
                         want->thread_info,
                         [](const auto& i) { return i.id; });
        expect_same_info("stream",
                         got->stream_info,
                         want->stream_info,
                         [](const auto& i) { return i.stream_id; });
        expect_same_info("queue", got->queue_info, want->queue_info, [](const auto& i) {
            return i.queue_id;
        });
    }
    {
        SCOPED_TRACE("memory allocation");
        const auto event = opened.event_of(event_type_t::memory_allocate);
        const auto want  = opened.reference.get_memory_alloc_details(event);
        const auto got   = opened.source.memory_alloc_details(event);
        ASSERT_TRUE(want.has_value());
        ASSERT_TRUE(got.has_value());
        EXPECT_EQ(want->size, 64U);
        EXPECT_EQ(got->size, want->size);
        EXPECT_EQ(got->type, want->type);
        EXPECT_EQ(got->level, want->level);
        EXPECT_EQ(got->start_timestamp, want->start_timestamp);
        EXPECT_EQ(got->end_timestamp, want->end_timestamp);
        EXPECT_EQ(got->address, want->address);
        EXPECT_EQ(got->extdata, want->extdata);
        expect_same_event_data(got->event, want->event);
        expect_same_info("node", got->node_info, want->node_info, [](const auto& i) {
            return i.node_id;
        });
        expect_same_info("process",
                         got->process_info,
                         want->process_info,
                         [](const auto& i) { return i.id; });
        expect_same_info("thread",
                         got->thread_info,
                         want->thread_info,
                         [](const auto& i) { return i.id; });
        expect_same_info("agent", got->agent_info, want->agent_info, [](const auto& i) {
            return i.id;
        });
        expect_same_info("stream",
                         got->stream_info,
                         want->stream_info,
                         [](const auto& i) { return i.stream_id; });
        expect_same_info("queue", got->queue_info, want->queue_info, [](const auto& i) {
            return i.queue_id;
        });
    }
}

// RS-13
TEST(RocpdSource, SummarizeNameDurations)
{
    const test::scoped_test_dir dir;
    const fs::path              path = dir.path() / "t.db";
    test::write_gpu_trace(path.string());

    opened_t opened{ path };
    opened.load();

    std::vector<name_duration_summary_t> want;
    std::vector<name_duration_summary_t> got;
    const bool want_result = opened.reference.summarize_name_durations(
        resolved_event_query{}, PH_EVENT_TYPE_REGION, want);
    const bool got_result = opened.source.summarize_name_durations(
        resolved_event_query{}, PH_EVENT_TYPE_REGION, got);

    ASSERT_TRUE(want_result);
    EXPECT_EQ(got_result, want_result);
    ASSERT_FALSE(want.empty());
    ASSERT_EQ(got.size(), want.size());
    for(size_t i = 0; i < want.size(); ++i)
    {
        SCOPED_TRACE("row " + std::to_string(i));
        EXPECT_EQ(got[i].name, want[i].name);
        EXPECT_EQ(got[i].count, want[i].count);
        EXPECT_EQ(got[i].min_duration, want[i].min_duration);
        EXPECT_EQ(got[i].max_duration, want[i].max_duration);
        EXPECT_EQ(got[i].total_duration, want[i].total_duration);
    }
}

// RS-14
TEST(RocpdSource, SupportsTableEvents)
{
    const test::scoped_test_dir dir;
    const fs::path              path = dir.path() / "t.db";
    test::write_gpu_trace(path.string());

    rocpd_source source{ request_for(path) };
    EXPECT_TRUE(source.supports_table_events());
}

// RS-15
TEST(RocpdSource, TableEventsAndSpan)
{
    const test::scoped_test_dir dir;
    const fs::path              path = dir.path() / "t.db";
    test::write_gpu_trace(path.string());

    opened_t opened{ path };
    opened.load();

    constexpr uint32_t capacity = 10;
    for(const uint32_t type : { static_cast<uint32_t>(PH_EVENT_TYPE_REGION),
                                static_cast<uint32_t>(PH_EVENT_TYPE_KERNEL_DISPATCH) })
    {
        SCOPED_TRACE("type " + std::to_string(type));
        uint64_t want_first = 0;
        uint64_t want_last  = 0;
        uint64_t got_first  = 0;
        uint64_t got_last   = 0;
        ASSERT_TRUE(opened.reference.table_event_id_span(type, want_first, want_last));
        ASSERT_TRUE(opened.source.table_event_id_span(type, got_first, got_last));
        EXPECT_EQ(got_first, want_first);
        EXPECT_EQ(got_last, want_last);

        std::vector<ph_table_event> want(capacity);
        std::vector<ph_table_event> got(capacity);
        const uint32_t              want_count = opened.reference.read_table_events(
            resolved_event_query{}, type, 0, want_last, want.data(), capacity);
        const uint32_t got_count = opened.source.read_table_events(
            resolved_event_query{}, type, 0, got_last, got.data(), capacity);
        ASSERT_GT(want_count, 0U);
        ASSERT_EQ(got_count, want_count);
        EXPECT_EQ(got.front().id, want.front().id);
        EXPECT_EQ(got.front().start, want.front().start);
        EXPECT_EQ(got.front().end, want.front().end);
        EXPECT_EQ(got.front().name_id, want.front().name_id);
    }
}

// ---- Histogram -------------------------------------------------------------------

namespace
{

struct own_span_t
{
    uint64_t origin{};
    uint64_t end{};
};

/** Origin and end over the tracks that have events, as rocpd_source::histogram reads
 *  them. */
[[nodiscard]] own_span_t
span_of(const reader_catalog_t& catalog)
{
    own_span_t span;
    bool       any = false;
    for(const auto& track : catalog.tracks)
    {
        if(track == nullptr || track->event_count == 0) continue;
        if(!any || track->start_ts < span.origin) span.origin = track->start_ts;
        if(!any || track->end_ts > span.end) span.end = track->end_ts;
        any = true;
    }
    return span;
}

constexpr size_t bucket_count = 8;

}  // namespace

// RS-16: the grid handed in starts at zero; the file's own first event is later, and
// the source counts from that.
TEST(RocpdSource, HistogramUsesOwnOrigin)
{
    const test::scoped_test_dir dir;
    const fs::path              path = dir.path() / "t.db";
    test::write_gpu_trace(path.string());

    opened_t opened{ path };
    opened.load();

    const own_span_t span        = span_of(*opened.source.catalog());
    const uint64_t   bucket_size = (span.end - span.origin) / bucket_count + 1;
    ASSERT_GT(span.origin, 0U) << "the fixture must start after the grid origin";

    const histogram_grid_t grid{ 0, bucket_size, bucket_count };
    const auto             got = opened.source.histogram(grid);
    const auto             want =
        opened.reference.get_histogram(span.origin, bucket_size, bucket_count);

    EXPECT_EQ(got.origin_ts, span.origin);
    EXPECT_NE(got.origin_ts, grid.origin);
    EXPECT_GT(bucket_events(want), 0U) << "an empty histogram would pass the comparison";
    expect_same_histogram(got, want);
}

// RS-17: a track with no events must not pull the origin back to its start of zero.
TEST(RocpdSource, HistogramIgnoresEmptyTracks)
{
    const test::scoped_test_dir dir;
    const fs::path              path = dir.path() / "t.db";
    test::write_gpu_trace(path.string());

    opened_t opened{ path };
    opened.load();

    const own_span_t span        = span_of(*opened.source.catalog());
    const uint64_t   bucket_size = (span.end - span.origin) / bucket_count + 1;
    ASSERT_GT(span.origin, 0U);

    const auto before = opened.source.histogram({ 0, bucket_size, bucket_count });

    auto empty         = std::make_shared<reader_types::track_info_t>();
    empty->id          = 987654;
    empty->event_count = 0;
    empty->start_ts    = 0;
    empty->end_ts      = 0;
    opened.source.catalog()->tracks.push_back(empty);

    const auto after = opened.source.histogram({ 0, bucket_size, bucket_count });
    EXPECT_EQ(after.origin_ts, span.origin);
    EXPECT_EQ(after.origin_ts, before.origin_ts);
    EXPECT_EQ(after.bucket_size, before.bucket_size);
    EXPECT_EQ(after.bucket_count, before.bucket_count);

    for(const auto& track : before.tracks)
    {
        ASSERT_NE(track.track, nullptr);
        const auto same = std::find_if(
            after.tracks.begin(), after.tracks.end(), [&track](const auto& other) {
                return other.track != nullptr && other.track->id == track.track->id;
            });
        ASSERT_NE(same, after.tracks.end()) << "track " << track.track->id;
        ASSERT_EQ(same->buckets.size(), track.buckets.size());
        for(size_t b = 0; b < track.buckets.size(); ++b)
        {
            EXPECT_EQ(same->buckets[b].bucket_index, track.buckets[b].bucket_index);
            EXPECT_EQ(same->buckets[b].event_count, track.buckets[b].event_count);
            EXPECT_EQ(same->buckets[b].value, track.buckets[b].value);
        }
    }
}

// ---- Schema 2 --------------------------------------------------------------------

#if PROFILER_HUB_ENABLE_ROCPD_V2

// RS-18: a version 2 file saves the aggregate cache, not the derived tracks.
TEST(RocpdSource, V2LoadSavesAggregateCache)
{
    const test::scoped_test_dir dir;
    const fs::path              path = dir.path() / "v2.db";
    test::write_schema2(path);

    const source_request_t request = request_for(path);
    ASSERT_EQ(request.format.version.major, 2U);

    rocpd_source        source{ request };
    progress_log_t      log;
    common::thread_pool workers{ 4 };
    source.load_catalog(workers, cache_for(dir.path(), path, log));

    EXPECT_EQ(log.count_of("Saving aggregate cache"), 1U);
    EXPECT_EQ(log.count_of("Saving derived tracks"), 0U);
    const auto entries = log.entries();
    ASSERT_FALSE(entries.empty());
    for(const auto& entry : entries)
    {
        if(entry.first == "Saving aggregate cache")
        {
            EXPECT_FALSE(entry.second.has_value());
        }
    }
    EXPECT_FALSE(source.catalog()->tracks.empty());
}

#endif  // PROFILER_HUB_ENABLE_ROCPD_V2

}  // namespace
