// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Rows CA-01 .. CA-23 of the test plan (S11): argument checks and result codes of the C
// API. Every row body runs twice. `CApiDetail` runs it on a rocpd context and is built
// on every build. `KinetoCApiDetail` runs the same body on a Kineto context (F-GPU) and
// exists only when Kineto support is built. CA-24 is the fixed database path in
// rocpd_v3_table_events_test.cpp.

#include "kineto_fixture.hpp"
#include "profiler-hub/c/profiler_hub.h"
#include "profiler-hub/c/profiler_hub_trim.h"
#include "trace_fixtures.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <limits>
#include <string>

#if PROFILER_HUB_ENABLE_PYTORCH_KINETO
#    include "fakes/trace_builder.hpp"
#endif

namespace profiler_hub::test
{
namespace
{

namespace fs = std::filesystem;

constexpr uint64_t no_upper_bound = std::numeric_limits<uint64_t>::max();

struct ca_env
{
    ph_ctx_t    ctx        = nullptr;
    std::string dir        = {};
    std::string trace_path = {};
    bool        kineto     = false;
};

class ctx_owner
{
public:
    ctx_owner()                            = default;
    ctx_owner(const ctx_owner&)            = delete;
    ctx_owner& operator=(const ctx_owner&) = delete;
    ~ctx_owner()
    {
        if(m_ctx != nullptr) ph_ctx_free(m_ctx);
    }

    ph_ctx_t* out() { return &m_ctx; }
    ph_ctx_t  get() const { return m_ctx; }

private:
    ph_ctx_t m_ctx = nullptr;
};

// Frees a query when the scope ends.
class query_owner
{
public:
    query_owner()                              = default;
    query_owner(const query_owner&)            = delete;
    query_owner& operator=(const query_owner&) = delete;
    ~query_owner()
    {
        if(m_query != nullptr) ph_event_query_free(m_query);
    }

    ph_event_query_t* out() { return &m_query; }
    ph_event_query_t  get() const { return m_query; }

private:
    ph_event_query_t m_query = nullptr;
};

ph_event_t
make_event(uint64_t id, ph_event_type_t type, uint32_t track)
{
    return ph_event_t{ id, 0, 0, nullptr, type, 0, track };
}

ph_event_filter_t
make_filter()
{
    ph_event_filter_t filter = {};
    filter.size              = sizeof(ph_event_filter_t);
    return filter;
}

void
count_rows(const ph_name_duration_summary_t*, void* user_data)
{
    ++*static_cast<uint32_t*>(user_data);
}

void
ignore_text(uint64_t, const char*, void*)
{}

// CA-01
void
ca_01(const ca_env& e)
{
    const char* const paths[]     = { e.trace_path.c_str() };
    const char* const null_path[] = { nullptr };
    ph_ctx_t          created     = nullptr;
    EXPECT_EQ(ph_ctx_create(nullptr, e.trace_path.c_str(), nullptr),
              PH_RESULT_INVALID_CONTEXT);
    EXPECT_EQ(ph_ctx_create(&created, nullptr, nullptr), PH_RESULT_INVALID_ARGUMENT);
    EXPECT_EQ(ph_ctx_create_files(nullptr, paths, 1, nullptr), PH_RESULT_INVALID_CONTEXT);
    EXPECT_EQ(ph_ctx_create_files(&created, nullptr, 1, nullptr),
              PH_RESULT_INVALID_ARGUMENT);
    EXPECT_EQ(ph_ctx_create_files(&created, paths, 0, nullptr),
              PH_RESULT_INVALID_ARGUMENT);
    EXPECT_EQ(ph_ctx_create_files(&created, null_path, 1, nullptr),
              PH_RESULT_INVALID_ARGUMENT);
    EXPECT_EQ(ph_ctx_create_files_cached(nullptr, paths, 1, nullptr, nullptr),
              PH_RESULT_INVALID_CONTEXT);
    if(created != nullptr) ph_ctx_free(created);
}

// CA-02: O-21, a null or empty cache directory is accepted.
void
ca_02(const ca_env& e)
{
    const char* const paths[] = { e.trace_path.c_str() };
    for(const char* directory : { static_cast<const char*>(nullptr), "" })
    {
        ctx_owner created;
        EXPECT_EQ(ph_ctx_create_files_cached(created.out(), paths, 1, directory, nullptr),
                  PH_RESULT_SUCCESS);
        EXPECT_NE(created.get(), nullptr);
    }
}

// CA-03: the cache root is built from the per-test directory. Nothing is created under
// it, and the source is an existing file, because a missing source is a different error.
void
ca_03(const ca_env& e)
{
    const std::string root_text = (fs::path{ e.dir } / "cache_root").string();
    const char* const paths[]   = { e.trace_path.c_str() };
    char              buffer[1024];
    uint32_t          capacity = sizeof(buffer);

    EXPECT_EQ(ph_trace_cache_directory(nullptr, paths, 1, buffer, &capacity),
              PH_RESULT_SUCCESS);
    capacity = sizeof(buffer);
    EXPECT_EQ(ph_trace_cache_directory(root_text.c_str(), paths, 1, buffer, nullptr),
              PH_RESULT_INVALID_ARGUMENT);
    EXPECT_EQ(ph_trace_cache_directory(root_text.c_str(), nullptr, 1, buffer, &capacity),
              PH_RESULT_INVALID_ARGUMENT);
    capacity = sizeof(buffer);
    EXPECT_EQ(ph_trace_cache_directory(root_text.c_str(), paths, 0, buffer, &capacity),
              PH_RESULT_SUCCESS);

    // The capacity the full result needs: the length of the folder path plus the NUL.
    capacity = sizeof(buffer);
    ASSERT_EQ(ph_trace_cache_directory(root_text.c_str(), paths, 1, buffer, &capacity),
              PH_RESULT_SUCCESS);
    const uint32_t needed = static_cast<uint32_t>(std::strlen(buffer)) + 1;
    EXPECT_EQ(capacity, needed);
    ASSERT_GT(needed, 4u);

    // Size query: no buffer.
    capacity = 0;
    EXPECT_EQ(ph_trace_cache_directory(root_text.c_str(), paths, 1, nullptr, &capacity),
              PH_RESULT_SUCCESS);
    EXPECT_EQ(capacity, needed);

    // A buffer of 4 bytes is too small and the call reports what it needs.
    char     small[4];
    uint32_t small_capacity = sizeof(small);
    EXPECT_EQ(
        ph_trace_cache_directory(root_text.c_str(), paths, 1, small, &small_capacity),
        PH_RESULT_INVALID_ARGUMENT);
    EXPECT_EQ(small_capacity, needed);

    EXPECT_FALSE(fs::exists(root_text));
}

// CA-04: O-19, the probe is not cleared when the path is null.
void
ca_04(const ca_env&)
{
    ph_file_probe_t probe = {};
    EXPECT_EQ(ph_probe_file("unused", nullptr), PH_RESULT_INVALID_ARGUMENT);

    std::memset(&probe, 0x7f, sizeof(probe));
    EXPECT_EQ(ph_probe_file(nullptr, &probe), PH_RESULT_INVALID_ARGUMENT);
    const auto* bytes = reinterpret_cast<const unsigned char*>(&probe);
    for(size_t i = 0; i < sizeof(probe); ++i)
    {
        EXPECT_EQ(bytes[i], 0x7f) << "byte " << i;
    }
}

// CA-05
void
ca_05(const ca_env& e)
{
    uint32_t          count  = 0;
    ph_trace_source_t source = {};
    ph_node_t         node   = {};
    EXPECT_EQ(ph_get_trace_source_count(nullptr, &count), PH_RESULT_INVALID_CONTEXT);
    EXPECT_EQ(ph_get_trace_source_count(e.ctx, nullptr), PH_RESULT_INVALID_ARGUMENT);
    EXPECT_EQ(ph_get_trace_source_count(e.ctx, &count), PH_RESULT_SUCCESS);
    EXPECT_EQ(count, 1u);
    EXPECT_EQ(ph_get_trace_source(nullptr, 0, &source), PH_RESULT_INVALID_CONTEXT);
    EXPECT_EQ(ph_get_trace_source(e.ctx, 0, nullptr), PH_RESULT_INVALID_ARGUMENT);
    EXPECT_EQ(ph_get_trace_source(e.ctx, 1, &source), PH_RESULT_INVALID_ARGUMENT);
    EXPECT_EQ(ph_get_source_node(nullptr, 0, &node, nullptr), PH_RESULT_INVALID_CONTEXT);
    EXPECT_EQ(ph_get_source_node(e.ctx, 0, nullptr, nullptr), PH_RESULT_INVALID_ARGUMENT);
    EXPECT_EQ(ph_get_source_node(e.ctx, 1, &node, nullptr), PH_RESULT_INVALID_ARGUMENT);
}

// CA-06
void
ca_06(const ca_env&)
{
    EXPECT_EQ(ph_ctx_free(nullptr), PH_RESULT_INVALID_CONTEXT);
}

// CA-07
void
ca_07(const ca_env& e)
{
    ph_library_version_t library = {};
    EXPECT_EQ(ph_get_library_version(nullptr, &library), PH_RESULT_INVALID_CONTEXT);
    EXPECT_EQ(ph_get_library_version(e.ctx, nullptr), PH_RESULT_INVALID_ARGUMENT);
    EXPECT_EQ(ph_get_library_version(e.ctx, &library), PH_RESULT_SUCCESS);

    ph_schema_version_t schema = {};
    EXPECT_EQ(ph_get_schema_version(nullptr, &schema), PH_RESULT_INVALID_CONTEXT);
    EXPECT_EQ(ph_get_schema_version(e.ctx, nullptr), PH_RESULT_INVALID_ARGUMENT);
}

// CA-08
void
ca_08(const ca_env& e)
{
    ph_track_list_t tracks = {};
    EXPECT_EQ(ph_get_track_list(nullptr, &tracks, nullptr), PH_RESULT_INVALID_CONTEXT);
    EXPECT_EQ(ph_get_track_list(e.ctx, nullptr, nullptr), PH_RESULT_INVALID_ARGUMENT);

    ph_node_t node = {};
    EXPECT_EQ(ph_get_node(nullptr, &node, nullptr), PH_RESULT_INVALID_CONTEXT);
    EXPECT_EQ(ph_get_node(e.ctx, nullptr, nullptr), PH_RESULT_INVALID_ARGUMENT);
}

// CA-09
void
ca_09(const ca_env& e)
{
    ph_event_list_t events = {};
    EXPECT_EQ(ph_get_track_events(nullptr, 0, 0, 1, &events, nullptr),
              PH_RESULT_INVALID_CONTEXT);
    EXPECT_EQ(ph_get_track_events(e.ctx, 0, 0, 1, nullptr, nullptr),
              PH_RESULT_INVALID_ARGUMENT);
    EXPECT_EQ(ph_release_track_events(nullptr, &events), PH_RESULT_INVALID_CONTEXT);
    EXPECT_EQ(ph_release_track_events(e.ctx, nullptr), PH_RESULT_INVALID_ARGUMENT);
}

// CA-10
void
ca_10(const ca_env& e)
{
    const ph_event_t event  = make_event(1, PH_EVENT_TYPE_REGION, 0);
    ph_event_list_t  events = {};
    EXPECT_EQ(ph_get_correlated_events(nullptr, &event, &events, nullptr),
              PH_RESULT_INVALID_CONTEXT);
    EXPECT_EQ(ph_get_correlated_events(e.ctx, nullptr, &events, nullptr),
              PH_RESULT_INVALID_ARGUMENT);
    EXPECT_EQ(ph_get_correlated_events(e.ctx, &event, nullptr, nullptr),
              PH_RESULT_INVALID_ARGUMENT);

    ph_call_stack_t stack = {};
    EXPECT_EQ(ph_get_call_stack(nullptr, &event, &stack, nullptr),
              PH_RESULT_INVALID_CONTEXT);
    EXPECT_EQ(ph_get_call_stack(e.ctx, nullptr, &stack, nullptr),
              PH_RESULT_INVALID_ARGUMENT);
    EXPECT_EQ(ph_get_call_stack(e.ctx, &event, nullptr, nullptr),
              PH_RESULT_INVALID_ARGUMENT);
}

// One detail getter: null ctx, null event, null out. When the output is given it is
// zeroed before the call fails (profiler_hub_c_api.cpp:111); is_valid is the field that
// tells, because the fill pattern makes it non-zero.
template <typename details_t, typename getter_t>
void
check_detail_getter(const char* label, getter_t getter, ph_ctx_t ctx)
{
    SCOPED_TRACE(label);
    ph_event_t event = make_event(1, PH_EVENT_TYPE_REGION, 0);
    details_t  details;

    std::memset(&details, 0xAB, sizeof(details));
    EXPECT_EQ(getter(nullptr, &event, &details), PH_RESULT_INVALID_CONTEXT);
    EXPECT_EQ(details.is_valid, 0u);

    std::memset(&details, 0xAB, sizeof(details));
    EXPECT_EQ(getter(ctx, nullptr, &details), PH_RESULT_INVALID_ARGUMENT);
    EXPECT_EQ(details.is_valid, 0u);

    EXPECT_EQ(getter(ctx, &event, nullptr), PH_RESULT_INVALID_ARGUMENT);
}

// CA-11
void
ca_11(const ca_env& e)
{
    check_detail_getter<ph_region_details_t>(
        "region",
        [](ph_ctx_t c, ph_event_t* ev, ph_region_details_t* d) {
            return ph_get_region_details(c, ev, d, nullptr);
        },
        e.ctx);
    check_detail_getter<ph_kernel_dispatch_details_t>(
        "kernel",
        [](ph_ctx_t c, ph_event_t* ev, ph_kernel_dispatch_details_t* d) {
            return ph_get_kernel_dispatch_details(c, ev, d, nullptr);
        },
        e.ctx);
    check_detail_getter<ph_memory_copy_details_t>(
        "copy",
        [](ph_ctx_t c, ph_event_t* ev, ph_memory_copy_details_t* d) {
            return ph_get_memory_copy_details(c, ev, d, nullptr);
        },
        e.ctx);
    check_detail_getter<ph_memory_alloc_details_t>(
        "alloc",
        [](ph_ctx_t c, ph_event_t* ev, ph_memory_alloc_details_t* d) {
            return ph_get_memory_alloc_details(c, ev, d, nullptr);
        },
        e.ctx);
}

// CA-12
void
ca_12(const ca_env& e)
{
    ph_event_t region = make_event(1, PH_EVENT_TYPE_REGION, 0);
    ph_event_t kernel = make_event(1, PH_EVENT_TYPE_KERNEL_DISPATCH, 0);

    ph_memory_copy_details_t copy = {};
    EXPECT_EQ(ph_get_memory_copy_details(e.ctx, &region, &copy, nullptr),
              PH_RESULT_INVALID_ARGUMENT);
    ph_memory_alloc_details_t alloc = {};
    EXPECT_EQ(ph_get_memory_alloc_details(e.ctx, &region, &alloc, nullptr),
              PH_RESULT_INVALID_ARGUMENT);
    ph_region_details_t region_details = {};
    EXPECT_EQ(ph_get_region_details(e.ctx, &kernel, &region_details, nullptr),
              PH_RESULT_INVALID_ARGUMENT);
}

// CA-13
void
ca_13(const ca_env& e)
{
    ph_sample_list_t samples = {};
    EXPECT_EQ(ph_get_track_samples(nullptr, 0, 0, 1, &samples, nullptr),
              PH_RESULT_INVALID_CONTEXT);
    EXPECT_EQ(ph_get_track_samples(e.ctx, 0, 0, 1, nullptr, nullptr),
              PH_RESULT_INVALID_ARGUMENT);
    EXPECT_EQ(ph_release_track_samples(nullptr, &samples), PH_RESULT_INVALID_CONTEXT);
    EXPECT_EQ(ph_release_track_samples(e.ctx, nullptr), PH_RESULT_INVALID_ARGUMENT);
}

// CA-14
void
ca_14(const ca_env& e)
{
    ph_histogram_t histogram = {};
    EXPECT_EQ(ph_get_histogram(nullptr, 10, &histogram, nullptr),
              PH_RESULT_INVALID_CONTEXT);
    EXPECT_EQ(ph_get_histogram(e.ctx, 10, nullptr, nullptr), PH_RESULT_INVALID_ARGUMENT);
    EXPECT_EQ(ph_get_histogram(e.ctx, 0, &histogram, nullptr),
              PH_RESULT_INVALID_ARGUMENT);
}

// CA-15
void
ca_15(const ca_env&)
{
    EXPECT_EQ(ph_future_create(nullptr, nullptr, nullptr), PH_RESULT_INVALID_ARGUMENT);

    ph_future_t future = nullptr;
    ASSERT_EQ(ph_future_create(nullptr, nullptr, &future), PH_RESULT_SUCCESS);
    ASSERT_NE(future, nullptr);

    ph_result_t result = PH_RESULT_SUCCESS;
    EXPECT_EQ(ph_future_wait(nullptr), PH_RESULT_INVALID_ARGUMENT);
    EXPECT_EQ(ph_future_cancel(nullptr), PH_RESULT_INVALID_ARGUMENT);
    EXPECT_EQ(ph_future_result(nullptr, &result), PH_RESULT_INVALID_ARGUMENT);
    EXPECT_EQ(ph_future_free(nullptr), PH_RESULT_INVALID_ARGUMENT);
    EXPECT_EQ(ph_future_result(future, nullptr), PH_RESULT_INVALID_ARGUMENT);

    // A future no call has used yet.
    EXPECT_EQ(ph_future_result(future, &result), PH_RESULT_INVALID_ARGUMENT);
    EXPECT_EQ(ph_future_wait(future), PH_RESULT_INVALID_ARGUMENT);
    EXPECT_EQ(ph_future_cancel(future), PH_RESULT_SUCCESS);
    EXPECT_EQ(ph_future_free(future), PH_RESULT_SUCCESS);
}

// CA-16
void
ca_16(const ca_env& e)
{
    ph_event_filter_t filter = make_filter();
    query_owner       query;
    EXPECT_EQ(ph_event_query_create(nullptr, &filter, query.out()),
              PH_RESULT_INVALID_CONTEXT);
    EXPECT_EQ(ph_event_query_create(e.ctx, nullptr, query.out()),
              PH_RESULT_INVALID_ARGUMENT);
    EXPECT_EQ(ph_event_query_create(e.ctx, &filter, nullptr), PH_RESULT_INVALID_ARGUMENT);

    ph_event_filter_t short_filter = make_filter();
    short_filter.size              = sizeof(ph_event_filter_t) - 1;
    EXPECT_EQ(ph_event_query_create(e.ctx, &short_filter, query.out()),
              PH_RESULT_INVALID_ARGUMENT);
    short_filter.size = 0;
    EXPECT_EQ(ph_event_query_create(e.ctx, &short_filter, query.out()),
              PH_RESULT_INVALID_ARGUMENT);

    EXPECT_EQ(ph_event_query_create(e.ctx, &filter, query.out()), PH_RESULT_SUCCESS);
    EXPECT_NE(query.get(), nullptr);
}

// CA-17
void
ca_17(const ca_env& e)
{
    ph_event_filter_t filter = make_filter();
    query_owner       query;
    ASSERT_EQ(ph_event_query_create(e.ctx, &filter, query.out()), PH_RESULT_SUCCESS);

    ph_table_event_t rows[4] = {};
    uint32_t         count   = 0;
    const uint32_t   region  = PH_EVENT_TYPE_REGION;
    EXPECT_EQ(
        ph_event_query_read(nullptr, region, 0, no_upper_bound, rows, 4, &count, nullptr),
        PH_RESULT_INVALID_CONTEXT);
    EXPECT_EQ(ph_event_query_read(
                  query.get(), region, 0, no_upper_bound, nullptr, 4, &count, nullptr),
              PH_RESULT_INVALID_ARGUMENT);
    EXPECT_EQ(ph_event_query_read(
                  query.get(), region, 0, no_upper_bound, rows, 4, nullptr, nullptr),
              PH_RESULT_INVALID_ARGUMENT);
    EXPECT_EQ(ph_event_query_read(
                  query.get(), region, 0, no_upper_bound, rows, 0, &count, nullptr),
              PH_RESULT_INVALID_ARGUMENT);
    EXPECT_EQ(
        ph_event_query_read(query.get(), 99, 0, no_upper_bound, rows, 4, &count, nullptr),
        PH_RESULT_INVALID_ARGUMENT);
    EXPECT_EQ(ph_event_query_read(
                  query.get(), region, 0, no_upper_bound, rows, 4, &count, nullptr),
              PH_RESULT_SUCCESS);
}

// CA-18: the span is only asserted on Kineto, where F-GPU has the regions 1 and 2.
void
ca_18(const ca_env& e)
{
    ph_event_filter_t filter = make_filter();
    query_owner       query;
    ASSERT_EQ(ph_event_query_create(e.ctx, &filter, query.out()), PH_RESULT_SUCCESS);

    uint64_t       first  = 0;
    uint64_t       last   = 0;
    const uint32_t region = PH_EVENT_TYPE_REGION;
    EXPECT_EQ(ph_event_query_id_span(nullptr, region, &first, &last, nullptr),
              PH_RESULT_INVALID_CONTEXT);
    EXPECT_EQ(ph_event_query_id_span(query.get(), region, nullptr, &last, nullptr),
              PH_RESULT_INVALID_ARGUMENT);
    EXPECT_EQ(ph_event_query_id_span(query.get(), region, &first, nullptr, nullptr),
              PH_RESULT_INVALID_ARGUMENT);
    EXPECT_EQ(ph_event_query_id_span(query.get(), 99, &first, &last, nullptr),
              PH_RESULT_INVALID_ARGUMENT);
    EXPECT_EQ(ph_event_query_id_span(query.get(), region, &first, &last, nullptr),
              PH_RESULT_SUCCESS);
    if(e.kineto)
    {
        EXPECT_EQ(first, 1u);
        EXPECT_EQ(last, 2u);
    }
}

// CA-19
void
ca_19(const ca_env& e)
{
    ph_event_filter_t filter = make_filter();
    query_owner       query;
    ASSERT_EQ(ph_event_query_create(e.ctx, &filter, query.out()), PH_RESULT_SUCCESS);

    uint32_t groups = 0;
    EXPECT_EQ(ph_event_query_summarize_durations(
                  nullptr, PH_EVENT_TYPE_REGION, count_rows, &groups, nullptr),
              PH_RESULT_INVALID_CONTEXT);
    EXPECT_EQ(ph_event_query_summarize_durations(
                  query.get(), PH_EVENT_TYPE_REGION, nullptr, &groups, nullptr),
              PH_RESULT_INVALID_ARGUMENT);
    EXPECT_EQ(
        ph_event_query_summarize_durations(query.get(), 99, count_rows, &groups, nullptr),
        PH_RESULT_INVALID_ARGUMENT);

    groups = 0;
    EXPECT_EQ(
        ph_event_query_summarize_durations(
            query.get(), PH_EVENT_TYPE_MEMORY_ACTIVITY, count_rows, &groups, nullptr),
        PH_RESULT_SUCCESS);
    EXPECT_EQ(groups, 0u);

    EXPECT_EQ(ph_event_query_summarize_durations(
                  query.get(), PH_EVENT_TYPE_REGION, count_rows, &groups, nullptr),
              PH_RESULT_SUCCESS);
}

// CA-20
void
ca_20(const ca_env& e)
{
    EXPECT_EQ(ph_event_query_free(nullptr), PH_RESULT_INVALID_ARGUMENT);

    ph_event_filter_t filter = make_filter();
    ph_event_query_t  query  = nullptr;
    ASSERT_EQ(ph_event_query_create(e.ctx, &filter, &query), PH_RESULT_SUCCESS);
    EXPECT_EQ(ph_event_query_free(query), PH_RESULT_SUCCESS);
}

// CA-21
void
ca_21(const ca_env& e)
{
    const char* text = nullptr;
    EXPECT_EQ(ph_lookup_text(nullptr, 1, PH_TEXT_KIND_STRING, &text),
              PH_RESULT_INVALID_CONTEXT);
    EXPECT_EQ(ph_lookup_text(e.ctx, 1, PH_TEXT_KIND_STRING, nullptr),
              PH_RESULT_INVALID_ARGUMENT);
    EXPECT_EQ(ph_lookup_text(e.ctx, 1, 7, &text), PH_RESULT_INVALID_ARGUMENT);
    // Id 0 is absent from a Kineto string table (KX-14) but present in a rocpd one.
    EXPECT_EQ(ph_lookup_text(e.ctx, 0, PH_TEXT_KIND_STRING, &text),
              e.kineto ? PH_RESULT_INVALID_ARGUMENT : PH_RESULT_SUCCESS);
    EXPECT_EQ(ph_lookup_text(e.ctx, 9999, PH_TEXT_KIND_STRING, &text),
              PH_RESULT_INVALID_ARGUMENT);

    EXPECT_EQ(ph_visit_text(nullptr, PH_TEXT_KIND_STRING, ignore_text, nullptr),
              PH_RESULT_INVALID_CONTEXT);
    EXPECT_EQ(ph_visit_text(e.ctx, PH_TEXT_KIND_STRING, nullptr, nullptr),
              PH_RESULT_INVALID_ARGUMENT);
    EXPECT_EQ(ph_visit_text(e.ctx, 7, ignore_text, nullptr), PH_RESULT_INVALID_ARGUMENT);

    EXPECT_EQ(ph_visit_source_text(nullptr, 0, PH_TEXT_KIND_STRING, ignore_text, nullptr),
              PH_RESULT_INVALID_CONTEXT);
    EXPECT_EQ(ph_visit_source_text(e.ctx, 0, PH_TEXT_KIND_STRING, nullptr, nullptr),
              PH_RESULT_INVALID_ARGUMENT);
    EXPECT_EQ(ph_visit_source_text(e.ctx, 0, 7, ignore_text, nullptr),
              PH_RESULT_INVALID_ARGUMENT);
    EXPECT_EQ(ph_visit_source_text(e.ctx, 5, PH_TEXT_KIND_STRING, ignore_text, nullptr),
              PH_RESULT_INVALID_ARGUMENT);
}

// CA-22
void
ca_22(const ca_env& e)
{
    const std::string output = (fs::path{ e.dir } / "out.db").string();
    EXPECT_EQ(ph_trim_trace(nullptr, 0, 1, output.c_str(), nullptr),
              PH_RESULT_INVALID_CONTEXT);
    EXPECT_FALSE(fs::exists(output));
}

// CA-23: the create call reports the probe's verdict.
void
ca_23(const ca_env& e)
{
    const fs::path dir{ e.dir };
    const auto     empty_file = write_text(dir, "empty.bin", "");
    const auto     text_file  = write_text(dir, "notes.txt", "not a trace\n");
    const auto     folder     = dir / "a_folder";
    fs::create_directories(folder);

    struct row_t
    {
        const char* label;
        std::string path;
        ph_result_t expected;
    };
    const row_t rows[] = {
        { "missing", (dir / "nothing_here.db").string(), PH_RESULT_INVALID_FILE },
        { "empty file", empty_file.string(), PH_RESULT_UNSUPPORTED_FILE },
        { "directory", folder.string(), PH_RESULT_UNSUPPORTED_FILE },
        { "text file", text_file.string(), PH_RESULT_UNSUPPORTED_FILE },
    };
    for(const auto& row : rows)
    {
        SCOPED_TRACE(row.label);
        ctx_owner created;
        EXPECT_EQ(ph_ctx_create(created.out(), row.path.c_str(), nullptr), row.expected);
        EXPECT_EQ(created.get(), nullptr);
    }
}

// The rocpd side: a database written by write_gpu_trace, opened by ph_ctx_create.
class CApiDetail : public ::testing::Test
{
protected:
    void SetUp() override
    {
        m_trace_path = (m_dir.path() / "gpu.db").string();
        write_gpu_trace(m_trace_path);
        ASSERT_EQ(ph_ctx_create(m_ctx.out(), m_trace_path.c_str(), nullptr),
                  PH_RESULT_SUCCESS);
    }

    ca_env env() const
    {
        return ca_env{ m_ctx.get(), m_dir.path().string(), m_trace_path, false };
    }

private:
    scoped_test_dir m_dir;
    std::string     m_trace_path;
    ctx_owner       m_ctx;
};

#if PROFILER_HUB_ENABLE_PYTORCH_KINETO

// The Kineto side: F-GPU opened by ph_ctx_create.
class KinetoCApiDetail : public KinetoFixture
{
protected:
    void SetUp() override
    {
        KinetoFixture::SetUp();
        if(HasFatalFailure()) return;
        m_trace_path = write_text(per_test_dir(), "f_gpu.json", f_gpu_json()).string();
        ASSERT_EQ(ph_ctx_create(m_ctx.out(), m_trace_path.c_str(), nullptr),
                  PH_RESULT_SUCCESS);
    }

    ca_env env() const
    {
        return ca_env{ m_ctx.get(), per_test_dir().string(), m_trace_path, true };
    }

private:
    std::string m_trace_path;
    ctx_owner   m_ctx;
};

#    define CA_KINETO_ROW(num, name)                                                     \
        TEST_F(KinetoCApiDetail, name) { ca_##num(env()); }

#else

#    define CA_KINETO_ROW(num, name)

#endif

#define CA_ROW(num, name)                                                                \
    TEST_F(CApiDetail, name) { ca_##num(env()); }                                        \
    CA_KINETO_ROW(num, name)

CA_ROW(01, CreateArguments)
CA_ROW(02, CachedCreateNullDirectory)
CA_ROW(03, CacheDirectoryArguments)
CA_ROW(04, ProbeFileArguments)
CA_ROW(05, SourceGetters)
CA_ROW(06, FreeNull)
CA_ROW(07, VersionGetters)
CA_ROW(08, TrackAndNodeGetters)
CA_ROW(09, TrackEventsNulls)
CA_ROW(10, CorrelationNulls)
CA_ROW(11, DetailGetterNulls)
CA_ROW(12, DetailGetterWrongType)
CA_ROW(13, SampleGetters)
CA_ROW(14, HistogramArguments)
CA_ROW(15, FutureLifecycle)
CA_ROW(16, QueryCreateArguments)
CA_ROW(17, QueryReadArguments)
CA_ROW(18, QuerySpanArguments)
CA_ROW(19, QuerySummarizeArguments)
CA_ROW(20, QueryFree)
CA_ROW(21, TextArguments)
CA_ROW(22, TrimArguments)
CA_ROW(23, ProbeThenCreateCodes)

}  // namespace
}  // namespace profiler_hub::test
