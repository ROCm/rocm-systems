// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// KA rows (S10): the Kineto C API read surface, as a user program calls it.

#include "kineto_fixture.hpp"

#if PROFILER_HUB_ENABLE_PYTORCH_KINETO

#    include "profiler-hub/c/profiler_hub.h"

#    include <gtest/gtest.h>

#    include <cstdint>
#    include <filesystem>
#    include <map>
#    include <optional>
#    include <ostream>
#    include <string>
#    include <tuple>
#    include <vector>

namespace
{

namespace fs = std::filesystem;
using namespace profiler_hub::test;

constexpr const char* f_table =
    R"JSON({"schemaVersion":1,"deviceProperties":[{"id":0,"name":"G0"},{"id":1,"name":"G1"}],"traceEvents":[{"ph":"M","name":"process_name","pid":10,"tid":0,"args":{"name":"python3"}},{"ph":"M","name":"thread_name","pid":10,"tid":11,"args":{"name":"main"}},{"ph":"X","cat":"cpu_op","name":"aten::mm","pid":10,"tid":11,"ts":100,"dur":100,"args":{"External id":1}},{"ph":"X","cat":"cuda_runtime","name":"cudaLaunchKernel","pid":10,"tid":11,"ts":110,"dur":10,"args":{"correlation":1,"External id":1}},{"ph":"X","cat":"cpu_op","name":"aten::relu","pid":10,"tid":11,"ts":300,"dur":10,"args":{"External id":2}},{"ph":"X","cat":"cuda_runtime","name":"cudaLaunchKernel","pid":10,"tid":11,"ts":310,"dur":2,"args":{"correlation":2,"External id":2}},{"ph":"X","cat":"cpu_op","name":"aten::add","pid":10,"tid":12,"ts":150,"dur":10},{"ph":"X","cat":"cpu_op","name":"other_proc_op","pid":20,"tid":21,"ts":100,"dur":10},{"ph":"X","cat":"kernel","name":"kA","pid":0,"tid":7,"ts":130,"dur":10,"args":{"device":0,"stream":7,"correlation":1,"grid":[2,1,1],"block":[32,1,1],"shared memory":16}},{"ph":"X","cat":"kernel","name":"kB","pid":0,"tid":7,"ts":330,"dur":10,"args":{"device":0,"stream":7,"correlation":2,"grid":[1,1,1],"block":[1,1,1]}},{"ph":"X","cat":"kernel","name":"kC","pid":0,"tid":3,"ts":150,"dur":10,"args":{"device":1,"stream":3,"grid":[8,1,1],"block":[8,1,1]}},{"ph":"X","cat":"gpu_memcpy","name":"Memcpy HtoD","pid":0,"tid":7,"ts":200,"dur":10,"args":{"device":0,"stream":7,"kind":"HtoD","bytes":4096,"src":"0x10","dst":"0x20"}},{"ph":"X","cat":"gpu_memcpy","name":"Memcpy DtoH","pid":0,"tid":3,"ts":220,"dur":10,"args":{"device":1,"stream":3,"kind":"DtoH","bytes":512,"src":48,"dst":64}},{"ph":"X","cat":"cuda_sync","name":"Stream Wait Event","pid":0,"tid":-1,"ts":240,"dur":5,"args":{"device":0,"stream":-1,"wait_on_cuda_event_id":9,"wait_on_stream":7}},{"ph":"X","cat":"kernel","name":"kA","pid":0,"tid":7,"ts":400,"dur":20,"args":{"device":0,"stream":7,"grid":[1,1,1],"block":[1,1,1]}},{"ph":"i","cat":"cpu_instant_event","name":"[memory]","pid":10,"tid":11,"ts":120.0,"s":"t","args":{"Total Reserved":8192,"Total Allocated":4096,"Bytes":4096,"Device Id":0,"Device Type":1,"Addr":1000}},{"ph":"i","cat":"cpu_instant_event","name":"[memory]","pid":10,"tid":11,"ts":320.0,"s":"t","args":{"Total Reserved":8192,"Total Allocated":0,"Bytes":-4096,"Device Id":0,"Device Type":1,"Addr":1000}},{"ph":"i","cat":"cpu_instant_event","name":"[memory]","pid":10,"tid":11,"ts":340.0,"s":"t","args":{"Total Reserved":4096,"Total Allocated":512,"Bytes":512,"Device Id":1,"Device Type":1,"Addr":2000}}]})JSON";

constexpr const char* f_copy =
    R"JSON({"schemaVersion":1,"deviceProperties":[{"id":0,"name":"G0"}],"traceEvents":[{"ph":"X","cat":"cpu_op","name":"op","pid":10,"tid":11,"ts":1,"dur":100},{"ph":"X","cat":"gpu_memcpy","name":"HtoD","pid":0,"tid":7,"ts":10,"dur":5,"args":{"device":0,"stream":7,"kind":"HtoD","bytes":4096,"src":"0x7f00","dst":65536}},{"ph":"X","cat":"gpu_memcpy","name":"DtoH","pid":0,"tid":7,"ts":20,"dur":5,"args":{"device":0,"stream":7,"kind":"DtoH","bytes":"512","src":65536,"dst":"0x7f10"}},{"ph":"X","cat":"gpu_memcpy","name":"DtoD","pid":0,"tid":7,"ts":30,"dur":5,"args":{"device":0,"stream":7,"kind":"DtoD","size":128}},{"ph":"X","cat":"gpu_memcpy","name":"nokind","pid":0,"tid":7,"ts":40,"dur":5,"args":{"device":0,"stream":7,"bytes":64}},{"ph":"X","cat":"gpu_memcpy","name":"bare","pid":0,"tid":7,"ts":50,"dur":5,"args":{"device":0,"stream":7}},{"ph":"X","cat":"gpu_memcpy","name":"badbytes","pid":0,"tid":7,"ts":60,"dur":5,"args":{"device":0,"stream":7,"kind":"HtoD","bytes":-1,"size":99,"src":"zz"}}]})JSON";

constexpr const char* f_gpu_plus =
    R"JSON({"schemaVersion":1,"deviceProperties":[{"id":0,"name":"Fake GPU","totalGlobalMem":1}],"traceEvents":[{"ph":"M","name":"process_name","pid":10,"tid":0,"args":{"name":"python3"}},{"ph":"M","name":"thread_name","pid":10,"tid":11,"args":{"name":"main"}},{"ph":"X","cat":"cpu_op","name":"aten::add","pid":10,"tid":11,"ts":100.0,"dur":50.0,"args":{"External id":1,"Input Dims":[[2,3]],"Input type":["float"],"Python id":5}},{"ph":"X","cat":"cuda_runtime","name":"cudaLaunchKernel","pid":10,"tid":11,"ts":110.0,"dur":10.0,"args":{"correlation":7,"External id":1,"bytes":4}},{"ph":"X","cat":"kernel","name":"vec_add","pid":0,"tid":7,"ts":130.0,"dur":20.0,"args":{"device":0,"stream":7,"correlation":7,"External id":1,"grid":[4,1,1],"block":[64,2,1],"shared memory":128}}]})JSON";

constexpr const char* f_mem_4 =
    R"JSON({"schemaVersion":1,"deviceProperties":[{"id":0,"name":"G0"}],"traceEvents":[{"ph":"X","cat":"cpu_op","name":"op","pid":10,"tid":11,"ts":1,"dur":200},{"ph":"i","cat":"cpu_instant_event","name":"[memory]","pid":10,"tid":11,"ts":120.0,"s":"t","args":{"Total Reserved":8192,"Total Allocated":4096,"Bytes":4096,"Device Id":0,"Device Type":1,"Addr":1000}},{"ph":"i","cat":"cpu_instant_event","name":"[memory]","pid":10,"tid":11,"ts":140.0,"s":"t","args":{"Total Reserved":8192,"Total Allocated":0,"Bytes":-4096,"Device Id":0,"Device Type":1,"Addr":1000}},{"ph":"i","cat":"cpu_instant_event","name":"[memory]","pid":10,"tid":11,"ts":150.0,"s":"t","args":{"Total Reserved":8192,"Total Allocated":0,"Bytes":0,"Device Id":0,"Device Type":1,"Addr":1}},{"ph":"i","cat":"cpu_instant_event","name":"[memory]","pid":10,"tid":11,"ts":160.0,"s":"t","args":{"Total Reserved":100,"Total Allocated":50,"Bytes":8,"Device Id":-1,"Device Type":1,"Addr":2}}]})JSON";

struct sample_t
{
    uint64_t timestamp;
    double   value;
    bool     operator==(const sample_t& o) const
    {
        return timestamp == o.timestamp && value == o.value;
    }
};

std::ostream&
operator<<(std::ostream& os, const sample_t& s)
{
    return os << "(" << s.timestamp << ", " << s.value << ")";
}

struct summary_t
{
    std::string name;
    uint64_t    count;
    uint64_t    min_duration;
    uint64_t    max_duration;
    uint64_t    total_duration;
    bool        operator==(const summary_t& o) const
    {
        return name == o.name && count == o.count && min_duration == o.min_duration &&
               max_duration == o.max_duration && total_duration == o.total_duration;
    }
};

std::ostream&
operator<<(std::ostream& os, const summary_t& s)
{
    return os << s.name << " n " << s.count << " min " << s.min_duration << " max "
              << s.max_duration << " total " << s.total_duration;
}

using tag_list = std::vector<std::string>;
using bucket_t = std::tuple<uint32_t, uint64_t, double>;
using hist_t   = std::map<uint32_t, std::vector<bucket_t>>;

std::string
str(const char* text)
{
    return text == nullptr ? std::string{ "<null>" } : std::string{ text };
}

char
type_letter(uint32_t type)
{
    switch(type)
    {
        case PH_EVENT_TYPE_REGION: return 'R';
        case PH_EVENT_TYPE_KERNEL_DISPATCH: return 'K';
        case PH_EVENT_TYPE_MEMORY_COPY: return 'C';
        case PH_EVENT_TYPE_MEMORY_ALLOCATE: return 'A';
        case PH_EVENT_TYPE_MEMORY_ACTIVITY: return 'M';
        case PH_EVENT_TYPE_HIP_EVENT: return 'H';
        default: return '?';
    }
}

std::string
tag(uint32_t type, uint64_t id)
{
    return std::string{ type_letter(type) } + std::to_string(id);
}

// A track's events, held until the end of the scope and then released.
class events_t
{
public:
    events_t(ph_ctx_t ctx, uint32_t track, uint64_t start, uint64_t end)
    : m_ctx{ ctx }
    {
        m_rc = ph_get_track_events(ctx, track, start, end, &m_list, nullptr);
    }
    ~events_t()
    {
        if(m_rc == PH_RESULT_SUCCESS)
        {
            EXPECT_EQ(ph_release_track_events(m_ctx, &m_list), PH_RESULT_SUCCESS);
        }
    }
    events_t(const events_t&)            = delete;
    events_t& operator=(const events_t&) = delete;

    ph_result_t       rc() const { return m_rc; }
    uint32_t          size() const { return m_list.list_size; }
    const ph_event_t& at(uint32_t i) const { return m_list.events[i]; }

    tag_list tags() const
    {
        tag_list out;
        for(uint32_t i = 0; i < m_list.list_size; ++i)
        {
            out.push_back(tag(m_list.events[i].type, m_list.events[i].id));
        }
        return out;
    }

private:
    ph_ctx_t        m_ctx;
    ph_result_t     m_rc{ PH_RESULT_INTERNAL_ERROR };
    ph_event_list_t m_list{};
};

tag_list
tags_of(const ph_event_list_t& list)
{
    tag_list out;
    for(uint32_t i = 0; i < list.list_size; ++i)
    {
        out.push_back(tag(list.events[i].type, list.events[i].id));
    }
    return out;
}

// What a client asks of a query; each member is one field of ph_event_filter_t.
struct spec_t
{
    bool                     time = false;
    uint64_t                 time_start{ 0 };
    uint64_t                 time_end{ 0 };
    std::vector<uint32_t>    tracks;
    bool                     node = false;
    uint64_t                 node_id{ 0 };
    bool                     agent = false;
    uint64_t                 agent_id{ 0 };
    std::vector<std::string> strings;
    bool                     substring = false;
    bool                     category  = false;
    bool                     partial   = false;
};

class query_t
{
public:
    query_t(ph_ctx_t ctx, const spec_t& spec)
    {
        std::vector<const char*> strings;
        for(const auto& s : spec.strings)
        {
            strings.push_back(s.c_str());
        }
        ph_event_filter_t filter{};
        filter.size = sizeof(filter);
        if(spec.time) filter.time = { spec.time_start, spec.time_end, 1 };
        filter.tracks      = spec.tracks.empty() ? nullptr : spec.tracks.data();
        filter.track_count = static_cast<uint32_t>(spec.tracks.size());
        if(spec.node) filter.node_id = { spec.node_id, 1 };
        if(spec.agent) filter.agent_id = { spec.agent_id, 1 };
        filter.string_filter.search_strings = strings.empty() ? nullptr : strings.data();
        filter.string_filter.search_strings_count = static_cast<uint32_t>(strings.size());
        filter.string_filter.include_substring    = spec.substring ? 1 : 0;
        filter.string_filter.include_category     = spec.category ? 1 : 0;
        filter.string_filter.partial_matching     = spec.partial ? 1 : 0;
        m_rc = ph_event_query_create(ctx, &filter, &m_query);
    }
    ~query_t()
    {
        if(m_query != nullptr)
        {
            EXPECT_EQ(ph_event_query_free(m_query), PH_RESULT_SUCCESS);
        }
    }
    query_t(const query_t&)            = delete;
    query_t& operator=(const query_t&) = delete;

    ph_result_t      rc() const { return m_rc; }
    ph_event_query_t get() const { return m_query; }

    std::vector<ph_table_event_t> read(uint32_t type,
                                       uint64_t after = 0,
                                       uint64_t last  = UINT64_MAX,
                                       uint32_t cap   = 100) const
    {
        std::vector<ph_table_event_t> rows(cap);
        uint32_t                      count = UINT32_MAX;
        EXPECT_EQ(ph_event_query_read(
                      m_query, type, after, last, rows.data(), cap, &count, nullptr),
                  PH_RESULT_SUCCESS)
            << "type " << type;
        rows.resize(count > cap ? 0 : count);
        return rows;
    }

private:
    ph_result_t      m_rc{ PH_RESULT_INTERNAL_ERROR };
    ph_event_query_t m_query{ nullptr };
};

tag_list
row_tags(const std::vector<ph_table_event_t>& rows, uint32_t type)
{
    tag_list out;
    for(const auto& row : rows)
    {
        out.push_back(tag(type, row.id));
    }
    return out;
}

void
collect_summary(const ph_name_duration_summary_t* row, void* user_data)
{
    static_cast<std::vector<summary_t>*>(user_data)->push_back({ str(row->name),
                                                                 row->count,
                                                                 row->min_duration,
                                                                 row->max_duration,
                                                                 row->total_duration });
}

hist_t
hist_of(const ph_histogram_t& histogram)
{
    hist_t out;
    for(uint32_t i = 0; i < histogram.track_count; ++i)
    {
        const auto& track = histogram.tracks[i];
        auto&       list  = out[track.track_id];
        for(uint32_t b = 0; b < track.list_size; ++b)
        {
            list.emplace_back(track.buckets[b].bucket_index,
                              track.buckets[b].event_count,
                              track.buckets[b].value);
        }
    }
    return out;
}

class KinetoCApi : public KinetoFixture
{
protected:
    void TearDown() override
    {
        if(m_ctx != nullptr) ph_ctx_free(m_ctx);
        m_ctx = nullptr;
        KinetoFixture::TearDown();
    }

    // ctx(X): write the fixture to a temp file and open it.
    void ctx(const char* text, const char* name = "fixture.json")
    {
        open_path(write_text(per_test_dir(), name, text));
    }

    // real(name): the committed copy of a real trace.
    void real(const char* name)
    {
        const std::string problem = kineto_data_guard(kineto_data_dir());
        ASSERT_TRUE(problem.empty()) << problem;
        open_path(data_path(name));
    }

    void open_path(const fs::path& path)
    {
        ASSERT_EQ(ph_ctx_create(&m_ctx, path.string().c_str(), nullptr),
                  PH_RESULT_SUCCESS)
            << path;
        ASSERT_NE(m_ctx, nullptr);
    }

    // The event of this type and id, wherever it sits.
    std::optional<ph_event_t> find_event(ph_event_type_t type, uint64_t id)
    {
        ph_track_list_t tracks{};
        EXPECT_EQ(ph_get_track_list(m_ctx, &tracks, nullptr), PH_RESULT_SUCCESS);
        for(uint32_t t = 0; t < tracks.list_size; ++t)
        {
            const events_t events{ m_ctx, tracks.tracks[t].id, 0, 0 };
            EXPECT_EQ(events.rc(), PH_RESULT_SUCCESS);
            for(uint32_t i = 0; i < events.size(); ++i)
            {
                if(events.at(i).type == type && events.at(i).id == id)
                {
                    return events.at(i);
                }
            }
        }
        return std::nullopt;
    }

    std::vector<sample_t> samples(uint32_t    track,
                                  uint64_t    start,
                                  uint64_t    end,
                                  ph_result_t expected = PH_RESULT_SUCCESS)
    {
        ph_sample_list_t  list{};
        const ph_result_t rc =
            ph_get_track_samples(m_ctx, track, start, end, &list, nullptr);
        EXPECT_EQ(rc, expected)
            << "track " << track << " [" << start << "," << end << "]";
        std::vector<sample_t> out;
        if(rc != PH_RESULT_SUCCESS) return out;
        for(uint32_t i = 0; i < list.list_size; ++i)
        {
            out.push_back({ list.samples[i].timestamp, list.samples[i].value });
        }
        EXPECT_EQ(ph_release_track_samples(m_ctx, &list), PH_RESULT_SUCCESS);
        return out;
    }

    // The text a row's name_id (or, for a kernel, kernel_id) stands for.
    std::string row_name(const ph_table_event_t& row)
    {
        const char* text = nullptr;
        if(row.kernel_id == 0 &&
           ph_lookup_text(m_ctx, row.name_id, PH_TEXT_KIND_STRING, &text) ==
               PH_RESULT_SUCCESS)
        {
            return str(text);
        }
        if(row.kernel_id != 0 &&
           ph_lookup_text(m_ctx, row.kernel_id, PH_TEXT_KIND_KERNEL_SYMBOL, &text) ==
               PH_RESULT_SUCCESS)
        {
            return str(text);
        }
        return {};
    }

    std::string row_category(const ph_table_event_t& row)
    {
        const char* text = nullptr;
        if(row.category_id != 0 &&
           ph_lookup_text(m_ctx, row.category_id, PH_TEXT_KIND_STRING, &text) ==
               PH_RESULT_SUCCESS)
        {
            return str(text);
        }
        return {};
    }

    std::vector<summary_t> summaries(const query_t& query, uint32_t type)
    {
        std::vector<summary_t> out;
        EXPECT_EQ(ph_event_query_summarize_durations(
                      query.get(), type, collect_summary, &out, nullptr),
                  PH_RESULT_SUCCESS)
            << "type " << type;
        return out;
    }

    // A client that takes one row per page: capacity 1 and `after` = the id of
    // the row before. A page that starts at 0 may not have capacity 1 (the C
    // API rejects it, see ph_event_query_read), so that first page is read with
    // capacity 2 and only its first row is kept.
    std::vector<ph_table_event_t> page_one_row_at_a_time(const query_t& query,
                                                         uint32_t       type)
    {
        std::vector<ph_table_event_t> out;
        uint64_t                      after = 0;
        for(int page = 0; page < 100000; ++page)
        {
            const auto rows = query.read(type, after, UINT64_MAX, after == 0 ? 2 : 1);
            if(rows.empty()) return out;
            out.push_back(rows.front());
            after = rows.front().id;
        }
        ADD_FAILURE() << "paging did not end";
        return out;
    }

    ph_ctx_t m_ctx{ nullptr };
};

// KA-01
TEST_F(KinetoCApi, TrackListFTable)
{
    ctx(f_table);
    ph_track_list_t list{};
    ASSERT_EQ(ph_get_track_list(m_ctx, &list, nullptr), PH_RESULT_SUCCESS);
    ASSERT_EQ(list.list_size, 10u);

    struct expect_t
    {
        const char*         name;
        uint64_t            pid;
        ph_track_category_t category;
        uint64_t            agent;
        uint64_t            stream;
    };
    // Tracks 0..2 are host threads; their category is not pinned here.
    const expect_t gpu[] = {
        { "GPU 0 / Device-wide", 0, PH_TRACK_CATEGORY_STREAM, 1, UINT64_MAX },
        { "GPU 0 / Stream 7", 0, PH_TRACK_CATEGORY_STREAM, 1, 7 },
        { "GPU 1 / Stream 3", 0, PH_TRACK_CATEGORY_STREAM, 2, 3 },
    };
    for(uint32_t i = 0; i < list.list_size; ++i)
    {
        EXPECT_EQ(list.tracks[i].id, i) << "track id equals its position";
    }

    EXPECT_EQ(str(list.tracks[0].track_name), "main");
    EXPECT_EQ(list.tracks[0].pid, 10u);
    EXPECT_EQ(list.tracks[0].tid, 11u);
    EXPECT_EQ(list.tracks[0].event_count, 7u);
    EXPECT_EQ(list.tracks[0].nesting_depth, 2u);
    EXPECT_EQ(str(list.tracks[1].track_name), "Thread 12");
    EXPECT_EQ(str(list.tracks[2].track_name), "Thread 21");
    EXPECT_EQ(list.tracks[2].pid, 20u);

    for(uint32_t i = 0; i < 3; ++i)
    {
        EXPECT_EQ(str(list.tracks[3 + i].track_name), gpu[i].name);
        EXPECT_EQ(list.tracks[3 + i].category, gpu[i].category) << gpu[i].name;
        EXPECT_EQ(list.tracks[3 + i].agent_id, gpu[i].agent) << gpu[i].name;
        EXPECT_EQ(list.tracks[3 + i].stream_id, gpu[i].stream) << gpu[i].name;
    }
    EXPECT_EQ(static_cast<int>(list.tracks[3].category), 8);

    const struct
    {
        uint32_t    index;
        const char* name;
        uint64_t    agent;
    } memory[] = {
        { 6, "ALLOCATED MEMORY", 1 },
        { 7, "RESERVED MEMORY", 1 },
        { 8, "ALLOCATED MEMORY", 2 },
        { 9, "RESERVED MEMORY", 2 },
    };
    for(const auto& m : memory)
    {
        EXPECT_EQ(str(list.tracks[m.index].track_name), m.name) << m.index;
        EXPECT_EQ(list.tracks[m.index].agent_id, m.agent) << m.index;
        EXPECT_EQ(static_cast<int>(list.tracks[m.index].category), 4) << m.index;
    }
}

// KA-02
TEST_F(KinetoCApi, TrackEventsWholeTrack)
{
    ctx(f_table);
    const events_t events{ m_ctx, 0, 0, 0 };
    ASSERT_EQ(events.rc(), PH_RESULT_SUCCESS);
    EXPECT_EQ(events.tags(), (tag_list{ "R1", "R2", "A1", "R3", "R4", "A2", "A3" }));
}

// KA-03
TEST_F(KinetoCApi, TrackEventsWindows)
{
    ctx(f_table);
    const struct
    {
        uint64_t start;
        uint64_t end;
        tag_list expected;
    } windows[] = {
        { 105000, 115000, { "R1", "R2" } },
        { 120000, 120000, { "R1", "R2", "A1" } },
        { 200000, 300000, { "R1", "R3" } },
        { 200001, 300000, { "R3" } },
        { 99999, 99999, {} },
        { 0, 100000, { "R1" } },
        { 150000, 0, { "R1", "R3", "R4", "A2", "A3" } },
    };
    for(const auto& w : windows)
    {
        const events_t events{ m_ctx, 0, w.start, w.end };
        ASSERT_EQ(events.rc(), PH_RESULT_SUCCESS) << w.start << "," << w.end;
        EXPECT_EQ(events.tags(), w.expected) << "[" << w.start << "," << w.end << "]";
    }
}

// KA-04
TEST_F(KinetoCApi, TrackEventsErrors)
{
    ctx(f_table);
    const events_t unknown{ m_ctx, 99, 0, 0 };
    EXPECT_EQ(unknown.rc(), PH_RESULT_INVALID_ARGUMENT);

    const events_t inverted{ m_ctx, 0, 200000, 100000 };
    EXPECT_EQ(inverted.rc(), PH_RESULT_SUCCESS);
    // Plan line 1199 says 0 events, which the library does not give: R1 is
    // [100000,200000] and touches both closed bounds of the inverted window.
    // Pinned as observed (Adam, task 002).
    EXPECT_EQ(inverted.tags(), (tag_list{ "R1" }));
}

// KA-05
TEST_F(KinetoCApi, TrackSamples)
{
    ctx(f_table);
    const sample_t first{ 120000, 4096 };
    const sample_t second{ 320000, 0 };
    const struct
    {
        uint64_t              start;
        uint64_t              end;
        std::vector<sample_t> expected;
    } windows[] = {
        { 0, 0, { first, second } },
        { 0, 100000, { first } },
        { 0, 119999, { first } },
        { 120000, 120000, { first, second } },
        { 121000, 319999, { first, second } },
        { 125000, 0, { first, second } },
        { 200000, 300000, { first, second } },
        { 320001, 400000, { second } },
        { 330000, 0, { second } },
    };
    for(const auto& w : windows)
    {
        EXPECT_EQ(samples(6, w.start, w.end), w.expected)
            << "track 6 [" << w.start << "," << w.end << "]";
    }

    EXPECT_EQ(samples(7, 0, 0),
              (std::vector<sample_t>{ { 120000, 8192 }, { 320000, 8192 } }));
    EXPECT_EQ(samples(8, 0, 0), (std::vector<sample_t>{ { 340000, 512 } }));
    EXPECT_EQ(samples(9, 0, 0), (std::vector<sample_t>{ { 340000, 4096 } }));
    EXPECT_EQ(samples(0, 0, 0), std::vector<sample_t>{});
    EXPECT_EQ(samples(99, 0, 0, PH_RESULT_INVALID_ARGUMENT), std::vector<sample_t>{});
}

// KA-06
TEST_F(KinetoCApi, RegionDetails)
{
    ctx(f_gpu_plus);
    auto add    = find_event(PH_EVENT_TYPE_REGION, 1);
    auto launch = find_event(PH_EVENT_TYPE_REGION, 2);
    ASSERT_TRUE(add.has_value());
    ASSERT_TRUE(launch.has_value());
    EXPECT_EQ(str(add->name), "aten::add");
    EXPECT_EQ(str(launch->name), "cudaLaunchKernel");

    ph_region_details_t details{};
    ASSERT_EQ(ph_get_region_details(m_ctx, &*add, &details, nullptr), PH_RESULT_SUCCESS);
    EXPECT_EQ(details.is_valid, 1u);
    EXPECT_EQ(str(details.name), "aten::add");
    EXPECT_EQ(
        str(details.extdata),
        R"({"External id":1,"Input Dims":[[2,3]],"Input type":["float"],"Python id":5})");
    ASSERT_EQ(details.arg_count, 3u);
    const struct
    {
        const char* name;
        const char* value;
    } add_args[] = { { "Input Dims", "[[2,3]]" },
                     { "Input type", "[\"float\"]" },
                     { "Python id", "5" } };
    for(uint32_t i = 0; i < 3; ++i)
    {
        EXPECT_EQ(details.args[i].position, i);
        EXPECT_EQ(str(details.args[i].name), add_args[i].name) << i;
        EXPECT_EQ(str(details.args[i].value), add_args[i].value) << i;
    }
    EXPECT_EQ(details.event.correlation_id, 1u);

    ph_region_details_t call{};
    ASSERT_EQ(ph_get_region_details(m_ctx, &*launch, &call, nullptr), PH_RESULT_SUCCESS);
    EXPECT_EQ(call.is_valid, 1u);
    EXPECT_EQ(str(call.name), "cudaLaunchKernel");
    EXPECT_EQ(str(call.extdata), R"({"correlation":7,"External id":1,"bytes":4})");
    ASSERT_EQ(call.arg_count, 1u);
    EXPECT_EQ(str(call.args[0].name), "bytes");
    EXPECT_EQ(str(call.args[0].value), "4");
    EXPECT_EQ(call.event.stack_id, 7u);
    EXPECT_EQ(call.event.parent_stack_id, 7u);
    EXPECT_EQ(call.event.correlation_id, 1u);
    EXPECT_EQ(str(call.event.event_category), "cuda_runtime");
}

// KA-07
TEST_F(KinetoCApi, BogusIds)
{
    ctx(f_table);
    ph_event_t region{};
    region.id       = 999;
    region.type     = PH_EVENT_TYPE_REGION;
    region.track_id = 0;
    ph_event_t kernel{};
    kernel.id       = 999;
    kernel.type     = PH_EVENT_TYPE_KERNEL_DISPATCH;
    kernel.track_id = 4;

    ph_region_details_t region_details{};
    ASSERT_EQ(ph_get_region_details(m_ctx, &region, &region_details, nullptr),
              PH_RESULT_SUCCESS);
    EXPECT_EQ(region_details.is_valid, 0u);

    ph_kernel_dispatch_details_t kernel_details{};
    ASSERT_EQ(ph_get_kernel_dispatch_details(m_ctx, &kernel, &kernel_details, nullptr),
              PH_RESULT_SUCCESS);
    EXPECT_EQ(kernel_details.is_valid, 0u);

    ph_event_list_t correlated{};
    ASSERT_EQ(ph_get_correlated_events(m_ctx, &region, &correlated, nullptr),
              PH_RESULT_SUCCESS);
    EXPECT_EQ(correlated.list_size, 0u);

    ph_call_stack_t stack{};
    ASSERT_EQ(ph_get_call_stack(m_ctx, &region, &stack, nullptr), PH_RESULT_SUCCESS);
    EXPECT_EQ(stack.list_size, 0u);
}

// KA-08
TEST_F(KinetoCApi, DetailsWrongType)
{
    ctx(f_table);
    auto region = find_event(PH_EVENT_TYPE_REGION, 1);
    ASSERT_TRUE(region.has_value());
    ph_kernel_dispatch_details_t details{};
    EXPECT_EQ(ph_get_kernel_dispatch_details(m_ctx, &*region, &details, nullptr),
              PH_RESULT_INVALID_ARGUMENT);

    ph_event_t counter = *region;
    counter.type       = PH_EVENT_TYPE_PMC_COUNTER;
    ph_event_list_t correlated{};
    EXPECT_EQ(ph_get_correlated_events(m_ctx, &counter, &correlated, nullptr),
              PH_RESULT_INVALID_ARGUMENT);
}

// KA-09
TEST_F(KinetoCApi, CorrelationAndCallStack)
{
    ctx(f_gpu_plus);
    auto launch = find_event(PH_EVENT_TYPE_REGION, 2);
    auto kernel = find_event(PH_EVENT_TYPE_KERNEL_DISPATCH, 1);
    ASSERT_TRUE(launch.has_value());
    ASSERT_TRUE(kernel.has_value());
    EXPECT_EQ(str(launch->name), "cudaLaunchKernel");
    EXPECT_EQ(str(kernel->name), "vec_add");

    ph_event_list_t of_launch{};
    ASSERT_EQ(ph_get_correlated_events(m_ctx, &*launch, &of_launch, nullptr),
              PH_RESULT_SUCCESS);
    ASSERT_EQ(of_launch.list_size, 1u);
    EXPECT_EQ(str(of_launch.events[0].name), "vec_add");
    EXPECT_EQ(of_launch.events[0].track_id, 1u);
    EXPECT_EQ(of_launch.events[0].id, 1u);
    EXPECT_EQ(of_launch.events[0].type, PH_EVENT_TYPE_KERNEL_DISPATCH);

    ph_call_stack_t stack{};
    ASSERT_EQ(ph_get_call_stack(m_ctx, &*launch, &stack, nullptr), PH_RESULT_SUCCESS);
    ASSERT_EQ(stack.list_size, 2u);
    EXPECT_EQ(str(stack.frames[0].program_counter.function), "cudaLaunchKernel");
    EXPECT_EQ(str(stack.frames[1].program_counter.function), "aten::add");

    ph_event_list_t of_kernel{};
    ASSERT_EQ(ph_get_correlated_events(m_ctx, &*kernel, &of_kernel, nullptr),
              PH_RESULT_SUCCESS);
    ASSERT_EQ(of_kernel.list_size, 1u);
    EXPECT_EQ(of_kernel.events[0].track_id, 0u);
    EXPECT_EQ(of_kernel.events[0].id, 2u);
    EXPECT_EQ(of_kernel.events[0].type, PH_EVENT_TYPE_REGION);
}

// KA-10
TEST_F(KinetoCApi, KernelDetails)
{
    ctx(f_gpu_plus);
    auto kernel = find_event(PH_EVENT_TYPE_KERNEL_DISPATCH, 1);
    ASSERT_TRUE(kernel.has_value());
    EXPECT_EQ(kernel->track_id, 1u);

    ph_kernel_dispatch_details_t details{};
    ASSERT_EQ(ph_get_kernel_dispatch_details(m_ctx, &*kernel, &details, nullptr),
              PH_RESULT_SUCCESS);
    EXPECT_EQ(details.is_valid, 1u);
    EXPECT_EQ(str(details.name), "vec_add");
    EXPECT_EQ(details.grid_size_x, 256u);
    EXPECT_EQ(details.grid_size_y, 2u);
    EXPECT_EQ(details.grid_size_z, 1u);
    EXPECT_EQ(details.workgroup_size_x, 64u);
    EXPECT_EQ(details.workgroup_size_y, 2u);
    EXPECT_EQ(details.workgroup_size_z, 1u);
    EXPECT_EQ(details.group_segment_size, 128u);
    EXPECT_EQ(details.agent_info.is_valid, 1u);
    EXPECT_EQ(details.agent_info.id, 1u);
    EXPECT_EQ(str(details.agent_info.name), "GPU 0");
    EXPECT_EQ(str(details.agent_info.product_name), "Fake GPU");
}

// KA-11
TEST_F(KinetoCApi, CopyAndAllocDetails)
{
    ctx(f_copy, "f_copy.json");
    auto host_to_device = find_event(PH_EVENT_TYPE_MEMORY_COPY, 1);
    auto device_to_host = find_event(PH_EVENT_TYPE_MEMORY_COPY, 2);
    ASSERT_TRUE(host_to_device.has_value());
    ASSERT_TRUE(device_to_host.has_value());

    ph_memory_copy_details_t one{};
    ASSERT_EQ(ph_get_memory_copy_details(m_ctx, &*host_to_device, &one, nullptr),
              PH_RESULT_SUCCESS);
    EXPECT_EQ(one.is_valid, 1u);
    EXPECT_EQ(one.size, 4096u);
    EXPECT_EQ(one.dst_agent_id.is_valid, 1u);
    EXPECT_EQ(one.src_agent_id.is_valid, 0u);
    EXPECT_EQ(one.dst_address.value, 65536u);
    EXPECT_EQ(one.src_address.value, 32512u);

    ph_memory_copy_details_t two{};
    ASSERT_EQ(ph_get_memory_copy_details(m_ctx, &*device_to_host, &two, nullptr),
              PH_RESULT_SUCCESS);
    EXPECT_EQ(two.is_valid, 1u);
    EXPECT_EQ(two.size, 512u);
    EXPECT_EQ(two.src_agent_id.is_valid, 1u);
    EXPECT_EQ(two.dst_agent_id.is_valid, 0u);
    EXPECT_EQ(two.dst_address.value, 32528u);
    EXPECT_EQ(two.src_address.value, 65536u);

    ph_ctx_free(m_ctx);
    m_ctx = nullptr;
    ctx(f_mem_4, "f_mem_4.json");
    auto alloc = find_event(PH_EVENT_TYPE_MEMORY_ALLOCATE, 1);
    auto free_ = find_event(PH_EVENT_TYPE_MEMORY_ALLOCATE, 2);
    ASSERT_TRUE(alloc.has_value());
    ASSERT_TRUE(free_.has_value());

    ph_memory_alloc_details_t a{};
    ASSERT_EQ(ph_get_memory_alloc_details(m_ctx, &*alloc, &a, nullptr),
              PH_RESULT_SUCCESS);
    EXPECT_EQ(a.is_valid, 1u);
    EXPECT_EQ(str(a.type), "ALLOC");
    EXPECT_EQ(a.size, 4096u);
    EXPECT_EQ(a.address.is_valid, 1u);
    EXPECT_EQ(a.address.value, 1000u);

    ph_memory_alloc_details_t f{};
    ASSERT_EQ(ph_get_memory_alloc_details(m_ctx, &*free_, &f, nullptr),
              PH_RESULT_SUCCESS);
    EXPECT_EQ(f.is_valid, 1u);
    EXPECT_EQ(str(f.type), "FREE");
    EXPECT_EQ(f.size, 4096u);
    EXPECT_EQ(f.address.is_valid, 1u);
    EXPECT_EQ(f.address.value, 1000u);
}

// KA-12
TEST_F(KinetoCApi, QueryReadAllTypes)
{
    ctx(f_table);
    const query_t query{ m_ctx, spec_t{} };
    ASSERT_EQ(query.rc(), PH_RESULT_SUCCESS);

    const auto regions = query.read(PH_EVENT_TYPE_REGION);
    const auto kernels = query.read(PH_EVENT_TYPE_KERNEL_DISPATCH);
    const auto copies  = query.read(PH_EVENT_TYPE_MEMORY_COPY);
    const auto allocs  = query.read(PH_EVENT_TYPE_MEMORY_ALLOCATE);
    const auto hips    = query.read(PH_EVENT_TYPE_HIP_EVENT);
    EXPECT_EQ(regions.size(), 6u);
    EXPECT_EQ(kernels.size(), 4u);
    EXPECT_EQ(copies.size(), 2u);
    EXPECT_EQ(allocs.size(), 3u);
    EXPECT_EQ(hips.size(), 1u);

    // KB-01
    const struct
    {
        uint64_t    id;
        const char* name;
        uint64_t    start;
        uint64_t    end;
        const char* category;
    } region_rows[] = {
        { 1, "aten::mm", 100000, 200000, "cpu_op" },
        { 2, "cudaLaunchKernel", 110000, 120000, "cuda_runtime" },
        { 3, "aten::relu", 300000, 310000, "cpu_op" },
        { 4, "cudaLaunchKernel", 310000, 312000, "cuda_runtime" },
        { 5, "aten::add", 150000, 160000, "cpu_op" },
        { 6, "other_proc_op", 100000, 110000, "cpu_op" },
    };
    for(size_t i = 0; i < regions.size() && i < 6; ++i)
    {
        const auto& r   = region_rows[i];
        const auto& row = regions[i];
        EXPECT_EQ(row.id, r.id) << i;
        EXPECT_EQ(row_name(row), r.name) << "region " << r.id;
        EXPECT_EQ(row.start, r.start) << "region " << r.id;
        EXPECT_EQ(row.end, r.end) << "region " << r.id;
        EXPECT_EQ(row_category(row), r.category) << "region " << r.id;
        if(r.id <= 4) EXPECT_EQ(row.thread_id, 1u) << "region " << r.id;
        if(r.id == 5) EXPECT_EQ(row.thread_id, 2u) << "region " << r.id;
        if(r.id == 6) EXPECT_EQ(row.process_id, 2u) << "region " << r.id;
    }

    // KB-02
    ASSERT_EQ(kernels.size(), 4u);
    const struct
    {
        uint64_t    id;
        const char* name;
        uint64_t    start;
        uint64_t    end;
        uint64_t    grid_x;
        uint64_t    workgroup_x;
    } kernel_rows[] = {
        { 1, "kA", 130000, 140000, 64, 32 },
        { 2, "kB", 330000, 340000, 1, 1 },
        { 3, "kA", 400000, 420000, 1, 1 },
        { 4, "kC", 150000, 160000, 64, 8 },
    };
    for(size_t i = 0; i < 4; ++i)
    {
        const auto& k   = kernel_rows[i];
        const auto& row = kernels[i];
        EXPECT_EQ(row.id, k.id) << i;
        EXPECT_EQ(row_name(row), k.name) << "kernel " << k.id;
        EXPECT_EQ(row.start, k.start) << "kernel " << k.id;
        EXPECT_EQ(row.end, k.end) << "kernel " << k.id;
        EXPECT_EQ(row.grid_size_x, k.grid_x) << "kernel " << k.id;
        EXPECT_EQ(row.grid_size_y, 1u) << "kernel " << k.id;
        EXPECT_EQ(row.grid_size_z, 1u) << "kernel " << k.id;
        EXPECT_EQ(row.workgroup_size_x, k.workgroup_x) << "kernel " << k.id;
        EXPECT_EQ(row.workgroup_size_y, 1u) << "kernel " << k.id;
        EXPECT_EQ(row.workgroup_size_z, 1u) << "kernel " << k.id;
        EXPECT_EQ(row.thread_id, 0u) << "kernel " << k.id;
        EXPECT_EQ(row.tid, 0u) << "kernel " << k.id;
        EXPECT_EQ(row.process_id, 1u) << "kernel " << k.id;
        EXPECT_EQ(row.pid, 10u) << "kernel " << k.id;
    }
    EXPECT_EQ(kernels[0].agent_id, 1u);
    EXPECT_EQ(kernels[0].stream_id, 7u);
    EXPECT_EQ(kernels[0].group_segment_size, 16u);
    EXPECT_EQ(kernels[3].agent_id, 2u);
    EXPECT_EQ(kernels[3].stream_id, 3u);

    // KB-03 (values observed today, kept by D-13)
    ASSERT_EQ(copies.size(), 2u);
    EXPECT_EQ(copies[0].id, 1u);
    EXPECT_EQ(copies[0].start, 200000u);
    EXPECT_EQ(copies[0].end, 210000u);
    EXPECT_EQ(copies[0].size, 4096u);
    EXPECT_EQ(copies[0].address, 32u);
    EXPECT_EQ(copies[0].src_address, 16u);
    EXPECT_EQ(copies[0].agent_id, 1u);
    EXPECT_EQ(copies[0].src_agent_id, 0u);
    EXPECT_EQ(copies[0].stream_id, 7u);
    EXPECT_EQ(copies[1].id, 2u);
    EXPECT_EQ(copies[1].start, 220000u);
    EXPECT_EQ(copies[1].end, 230000u);
    EXPECT_EQ(copies[1].size, 512u);
    EXPECT_EQ(copies[1].address, 64u);
    EXPECT_EQ(copies[1].src_address, 48u);
    EXPECT_EQ(copies[1].agent_id, 0u);
    EXPECT_EQ(copies[1].src_agent_id, 2u);
    EXPECT_EQ(copies[1].stream_id, 3u);

    // KB-04
    ASSERT_EQ(allocs.size(), 3u);
    const struct
    {
        uint64_t    id;
        uint64_t    time;
        uint64_t    size;
        uint64_t    address;
        uint64_t    agent;
        const char* mem_type;
    } alloc_rows[] = {
        { 1, 120000, 4096, 1000, 1, "ALLOC" },
        { 2, 320000, 4096, 1000, 1, "FREE" },
        { 3, 340000, 512, 2000, 2, "ALLOC" },
    };
    for(size_t i = 0; i < 3; ++i)
    {
        const auto& a   = alloc_rows[i];
        const auto& row = allocs[i];
        EXPECT_EQ(row.id, a.id) << i;
        EXPECT_EQ(row.start, a.time) << "alloc " << a.id;
        EXPECT_EQ(row.end, a.time) << "alloc " << a.id;
        EXPECT_EQ(row.size, a.size) << "alloc " << a.id;
        EXPECT_EQ(row.address, a.address) << "alloc " << a.id;
        EXPECT_EQ(row.agent_id, a.agent) << "alloc " << a.id;
        EXPECT_EQ(str(row.mem_type), a.mem_type) << "alloc " << a.id;
        // Plan line 1133 says name `-`; a memory-allocate row carries no name id
        // and no kernel id, so the C API has no text for it. Pinned as observed
        // (Adam, task 002).
        EXPECT_EQ(row.name_id, 0u) << "alloc " << a.id;
        EXPECT_EQ(row.kernel_id, 0u) << "alloc " << a.id;
        EXPECT_EQ(row_name(row), "") << "alloc " << a.id;
        EXPECT_EQ(row_category(row), "cpu_instant_event") << "alloc " << a.id;
        EXPECT_EQ(row.thread_id, 1u) << "alloc " << a.id;
        EXPECT_EQ(row.tid, 11u) << "alloc " << a.id;
        EXPECT_EQ(row.pid, 10u) << "alloc " << a.id;
    }

    // KB-05
    ASSERT_EQ(hips.size(), 1u);
    EXPECT_EQ(hips[0].id, 1u);
    EXPECT_EQ(hips[0].start, 240000u);
    EXPECT_EQ(hips[0].end, 245000u);
    EXPECT_EQ(row_name(hips[0]), "Stream Wait Event");
    EXPECT_EQ(row_category(hips[0]), "cuda_sync");
    EXPECT_EQ(hips[0].size, 9u);
    EXPECT_EQ(hips[0].address, 7u);
    EXPECT_EQ(hips[0].agent_id, 1u);
    EXPECT_EQ(hips[0].stream_id, UINT64_MAX);
}

constexpr uint32_t k_duration_types[] = { PH_EVENT_TYPE_REGION,
                                          PH_EVENT_TYPE_KERNEL_DISPATCH,
                                          PH_EVENT_TYPE_MEMORY_COPY,
                                          PH_EVENT_TYPE_MEMORY_ALLOCATE,
                                          PH_EVENT_TYPE_HIP_EVENT };

// KA-13
TEST_F(KinetoCApi, QueryTimeAndNodeFilters)
{
    ctx(f_table);
    spec_t time;
    time.time       = true;
    time.time_start = 125000;
    time.time_end   = 135000;
    const query_t in_window{ m_ctx, time };
    ASSERT_EQ(in_window.rc(), PH_RESULT_SUCCESS);
    for(uint32_t type : k_duration_types)
    {
        tag_list expected;
        if(type == PH_EVENT_TYPE_REGION) expected = { "R1" };
        if(type == PH_EVENT_TYPE_KERNEL_DISPATCH) expected = { "K1" };
        EXPECT_EQ(row_tags(in_window.read(type), type), expected) << "type " << type;
    }

    spec_t node;
    node.node    = true;
    node.node_id = 99;
    const query_t other_node{ m_ctx, node };
    ASSERT_EQ(other_node.rc(), PH_RESULT_SUCCESS);
    for(uint32_t type : k_duration_types)
    {
        EXPECT_EQ(other_node.read(type).size(), 0u) << "type " << type;
    }
}

// KA-14
TEST_F(KinetoCApi, QueryAgentAndTrackFilters)
{
    ctx(f_table);
    auto tags_for = [&](const spec_t& spec, uint32_t type) {
        const query_t query{ m_ctx, spec };
        EXPECT_EQ(query.rc(), PH_RESULT_SUCCESS);
        return row_tags(query.read(type), type);
    };

    // KB-11, KB-12 (O-3: a DtoH copy has destination agent 0, so agent 2 misses it)
    spec_t agent2;
    agent2.agent    = true;
    agent2.agent_id = 2;
    EXPECT_EQ(tags_for(agent2, PH_EVENT_TYPE_REGION), tag_list{});
    EXPECT_EQ(tags_for(agent2, PH_EVENT_TYPE_KERNEL_DISPATCH), (tag_list{ "K4" }));
    EXPECT_EQ(tags_for(agent2, PH_EVENT_TYPE_MEMORY_COPY), tag_list{});
    EXPECT_EQ(tags_for(agent2, PH_EVENT_TYPE_MEMORY_ALLOCATE), (tag_list{ "A3" }));
    EXPECT_EQ(tags_for(agent2, PH_EVENT_TYPE_HIP_EVENT), tag_list{});

    spec_t agent1;
    agent1.agent    = true;
    agent1.agent_id = 1;
    EXPECT_EQ(tags_for(agent1, PH_EVENT_TYPE_REGION), tag_list{});
    EXPECT_EQ(tags_for(agent1, PH_EVENT_TYPE_KERNEL_DISPATCH),
              (tag_list{ "K1", "K2", "K3" }));
    EXPECT_EQ(tags_for(agent1, PH_EVENT_TYPE_MEMORY_COPY), (tag_list{ "C1" }));
    EXPECT_EQ(tags_for(agent1, PH_EVENT_TYPE_MEMORY_ALLOCATE), (tag_list{ "A1", "A2" }));
    EXPECT_EQ(tags_for(agent1, PH_EVENT_TYPE_HIP_EVENT), (tag_list{ "H1" }));

    // KB-10
    spec_t stream7;
    stream7.tracks = { 4 };
    EXPECT_EQ(tags_for(stream7, PH_EVENT_TYPE_KERNEL_DISPATCH),
              (tag_list{ "K1", "K2", "K3" }));
    EXPECT_EQ(tags_for(stream7, PH_EVENT_TYPE_MEMORY_COPY), (tag_list{ "C1" }));

    spec_t mixed;
    mixed.tracks = { 0, 5 };
    EXPECT_EQ(tags_for(mixed, PH_EVENT_TYPE_REGION),
              (tag_list{ "R1", "R2", "R3", "R4" }));
    EXPECT_EQ(tags_for(mixed, PH_EVENT_TYPE_KERNEL_DISPATCH), (tag_list{ "K4" }));
    EXPECT_EQ(tags_for(mixed, PH_EVENT_TYPE_MEMORY_COPY), (tag_list{ "C2" }));
    EXPECT_EQ(tags_for(mixed, PH_EVENT_TYPE_MEMORY_ALLOCATE),
              (tag_list{ "A1", "A2", "A3" }));
}

// KA-15
TEST_F(KinetoCApi, QueryStringFilters)
{
    ctx(f_table);
    auto tags_for = [&](const spec_t& spec, uint32_t type) {
        const query_t query{ m_ctx, spec };
        EXPECT_EQ(query.rc(), PH_RESULT_SUCCESS);
        return row_tags(query.read(type), type);
    };

    // KB-13
    for(const char* name : { "kA", "ka" })
    {
        spec_t spec;
        spec.strings = { name };
        EXPECT_EQ(tags_for(spec, PH_EVENT_TYPE_KERNEL_DISPATCH), (tag_list{ "K1", "K3" }))
            << name;
    }

    // KB-14
    spec_t substring;
    substring.strings   = { "aten" };
    substring.substring = true;
    EXPECT_EQ(tags_for(substring, PH_EVENT_TYPE_REGION), (tag_list{ "R1", "R3", "R5" }));

    // KB-15
    spec_t category;
    category.strings = { "cpu_op" };
    EXPECT_EQ(tags_for(category, PH_EVENT_TYPE_REGION), tag_list{});
    category.category = true;
    EXPECT_EQ(tags_for(category, PH_EVENT_TYPE_REGION),
              (tag_list{ "R1", "R3", "R5", "R6" }));
    spec_t instant;
    instant.strings  = { "cpu_instant_event" };
    instant.category = true;
    EXPECT_EQ(tags_for(instant, PH_EVENT_TYPE_MEMORY_ALLOCATE),
              (tag_list{ "A1", "A2", "A3" }));

    // KB-16
    spec_t memory_name;
    memory_name.strings = { "[memory]" };
    EXPECT_EQ(tags_for(memory_name, PH_EVENT_TYPE_MEMORY_ALLOCATE), tag_list{});
    spec_t unknown;
    unknown.strings = { "zzz" };
    EXPECT_EQ(tags_for(unknown, PH_EVENT_TYPE_REGION), tag_list{});
    EXPECT_EQ(tags_for(unknown, PH_EVENT_TYPE_KERNEL_DISPATCH), tag_list{});

    // KB-17
    spec_t partial;
    partial.strings = { "aten::mm", "kC" };
    partial.partial = true;
    EXPECT_EQ(tags_for(partial, PH_EVENT_TYPE_REGION), (tag_list{ "R1" }));
    EXPECT_EQ(tags_for(partial, PH_EVENT_TYPE_KERNEL_DISPATCH), (tag_list{ "K4" }));
}

struct memory_row_t
{
    uint64_t id;
    double   value;
    bool     operator==(const memory_row_t& o) const
    {
        return id == o.id && value == o.value;
    }
};

std::ostream&
operator<<(std::ostream& os, const memory_row_t& r)
{
    return os << "(id " << r.id << ", " << r.value << ")";
}

std::vector<memory_row_t>
memory_rows(const std::vector<ph_table_event_t>& rows)
{
    std::vector<memory_row_t> out;
    for(const auto& row : rows)
    {
        out.push_back({ row.id, row.value });
    }
    return out;
}

// KA-16
TEST_F(KinetoCApi, QueryMemoryActivity)
{
    ctx(f_table);
    const uint32_t activity = PH_EVENT_TYPE_MEMORY_ACTIVITY;
    auto           read_for = [&](const spec_t& spec,
                        uint64_t      after = 0,
                        uint64_t      last  = UINT64_MAX,
                        uint32_t      cap   = 100) {
        const query_t query{ m_ctx, spec };
        EXPECT_EQ(query.rc(), PH_RESULT_SUCCESS);
        return memory_rows(query.read(activity, after, last, cap));
    };
    using rows_t = std::vector<memory_row_t>;

    spec_t all;
    all.tracks = { 6, 7, 8, 9 };
    // KB-23
    EXPECT_EQ(
        read_for(all),
        (rows_t{
            { 1, 4096 }, { 1, 8192 }, { 2, 0 }, { 2, 8192 }, { 3, 512 }, { 3, 4096 } }));

    // KB-25
    spec_t agent_one   = all;
    agent_one.agent    = true;
    agent_one.agent_id = 1;
    EXPECT_EQ(read_for(agent_one),
              (rows_t{ { 1, 4096 }, { 1, 8192 }, { 2, 0 }, { 2, 8192 } }));

    spec_t early     = all;
    early.time       = true;
    early.time_start = 110000;
    early.time_end   = 130000;
    EXPECT_EQ(read_for(early), (rows_t{ { 1, 4096 }, { 1, 8192 } }));

    spec_t track6;
    track6.tracks = { 6 };
    EXPECT_EQ(read_for(track6), (rows_t{ { 1, 4096 }, { 2, 0 } }));

    spec_t with_host;
    with_host.tracks = { 0, 6 };
    EXPECT_EQ(read_for(with_host), (rows_t{ { 1, 4096 }, { 2, 0 } }));

    // KB-26
    EXPECT_EQ(read_for(all, 0, UINT64_MAX, 3),
              (rows_t{ { 1, 4096 }, { 1, 8192 }, { 2, 0 } }));
    EXPECT_EQ(read_for(all, 1, 2), (rows_t{ { 2, 0 }, { 2, 8192 } }));
}

// KA-17
TEST_F(KinetoCApi, QueryPagingKnownGood)
{
    ctx(f_table);
    const query_t query{ m_ctx, spec_t{} };
    ASSERT_EQ(query.rc(), PH_RESULT_SUCCESS);
    const uint32_t region = PH_EVENT_TYPE_REGION;
    EXPECT_EQ(row_tags(query.read(region, 0, UINT64_MAX, 2), region),
              (tag_list{ "R1", "R2" }));
    EXPECT_EQ(row_tags(query.read(region, 2, UINT64_MAX, 2), region),
              (tag_list{ "R3", "R4" }));
    EXPECT_EQ(row_tags(query.read(region, 2, 4), region), (tag_list{ "R3", "R4" }));
    EXPECT_EQ(row_tags(query.read(region, 6), region), tag_list{});
    EXPECT_EQ(query.read(PH_EVENT_TYPE_KERNEL_DISPATCH, 0, 0).size(), 0u);
}

// KA-18
TEST_F(KinetoCApi, QueryIdSpan)
{
    ctx(f_table);
    const query_t query{ m_ctx, spec_t{} };
    ASSERT_EQ(query.rc(), PH_RESULT_SUCCESS);
    const struct
    {
        uint32_t type;
        uint64_t first;
        uint64_t last;
    } spans[] = {
        { PH_EVENT_TYPE_REGION, 1, 6 },
        { PH_EVENT_TYPE_KERNEL_DISPATCH, 1, 4 },
        { PH_EVENT_TYPE_MEMORY_COPY, 1, 2 },
        { PH_EVENT_TYPE_MEMORY_ALLOCATE, 1, 3 },
        { PH_EVENT_TYPE_HIP_EVENT, 1, 1 },
        { PH_EVENT_TYPE_REGION_SAMPLE,
          1,
          6 },  // O-17: reported although reads return nothing
        { PH_EVENT_TYPE_PMC_COUNTER, 0, 0 },
        { PH_EVENT_TYPE_MEMORY_ACTIVITY, 1, 3 },
    };
    for(const auto& s : spans)
    {
        uint64_t first = 99;
        uint64_t last  = 99;
        EXPECT_EQ(ph_event_query_id_span(query.get(), s.type, &first, &last, nullptr),
                  PH_RESULT_SUCCESS)
            << "type " << s.type;
        EXPECT_EQ(first, s.first) << "type " << s.type;
        EXPECT_EQ(last, s.last) << "type " << s.type;
    }
    uint64_t first = 0;
    uint64_t last  = 0;
    EXPECT_EQ(ph_event_query_id_span(query.get(), 99, &first, &last, nullptr),
              PH_RESULT_INVALID_ARGUMENT);
}

// KA-19
TEST_F(KinetoCApi, QuerySummarize)
{
    ctx(f_table);
    const query_t query{ m_ctx, spec_t{} };
    ASSERT_EQ(query.rc(), PH_RESULT_SUCCESS);

    // KB-31
    EXPECT_EQ(summaries(query, PH_EVENT_TYPE_REGION),
              (std::vector<summary_t>{ { "aten::add", 1, 10000, 10000, 10000 },
                                       { "aten::mm", 1, 100000, 100000, 100000 },
                                       { "aten::relu", 1, 10000, 10000, 10000 },
                                       { "cudaLaunchKernel", 2, 2000, 10000, 12000 },
                                       { "other_proc_op", 1, 10000, 10000, 10000 } }));
    // KB-32
    EXPECT_EQ(summaries(query, PH_EVENT_TYPE_KERNEL_DISPATCH),
              (std::vector<summary_t>{ { "kA", 2, 10000, 20000, 30000 },
                                       { "kB", 1, 10000, 10000, 10000 },
                                       { "kC", 1, 10000, 10000, 10000 } }));
    EXPECT_EQ(
        summaries(query, PH_EVENT_TYPE_MEMORY_ALLOCATE),
        (std::vector<summary_t>{ { "ALLOC", 2, 0, 0, 0 }, { "FREE", 1, 0, 0, 0 } }));
}

// KA-20
TEST_F(KinetoCApi, HistogramFTable)
{
    ctx(f_table);

    ph_histogram_t one{};
    ASSERT_EQ(ph_get_histogram(m_ctx, 1, &one, nullptr), PH_RESULT_SUCCESS);
    EXPECT_EQ(one.origin_ts, 0u);
    EXPECT_EQ(one.bucket_size, 320001u);
    EXPECT_EQ(one.bucket_count, 1u);

    ph_histogram_t four{};
    ASSERT_EQ(ph_get_histogram(m_ctx, 4, &four, nullptr), PH_RESULT_SUCCESS);
    EXPECT_EQ(four.origin_ts, 0u);
    EXPECT_EQ(four.bucket_size, 80001u);
    EXPECT_EQ(four.bucket_count, 4u);
    EXPECT_EQ(four.track_count, 10u);
    // KT-27: (bucket_index, event_count, value)
    const hist_t expected = {
        { 0, { { 0, 2, 90001 }, { 1, 1, 19999 }, { 2, 2, 12000 } } },
        { 1, { { 0, 1, 10000 } } },
        { 2, { { 0, 1, 10000 } } },
        { 3, { { 1, 1, 5000 } } },
        { 4, { { 0, 1, 10000 }, { 1, 1, 10000 }, { 2, 1, 10000 }, { 3, 1, 20000 } } },
        { 5, { { 0, 1, 10000 }, { 1, 1, 10000 } } },
        { 6, { { 0, 1, 4096 }, { 1, 0, 4096 }, { 2, 1, 0 } } },
        { 7, { { 0, 1, 8192 }, { 1, 0, 8192 }, { 2, 1, 8192 } } },
        { 8, { { 2, 1, 512 } } },
        { 9, { { 2, 1, 4096 } } },
    };
    EXPECT_EQ(hist_of(four), expected);

    ph_histogram_t many{};
    ASSERT_EQ(ph_get_histogram(m_ctx, 1000, &many, nullptr), PH_RESULT_SUCCESS);
    EXPECT_EQ(many.origin_ts, 0u);
    EXPECT_EQ(many.bucket_size, 321u);
    EXPECT_EQ(many.bucket_count, 997u);
    EXPECT_EQ(many.track_count, 10u);
}

// KA-21
TEST_F(KinetoCApi, MemoryActivityG1)
{
    real(kineto_guard_file);
    ph_track_list_t tracks{};
    ASSERT_EQ(ph_get_track_list(m_ctx, &tracks, nullptr), PH_RESULT_SUCCESS);
    ASSERT_GT(tracks.list_size, 5u);
    EXPECT_EQ(str(tracks.tracks[4].track_name), "ALLOCATED MEMORY");
    EXPECT_EQ(str(tracks.tracks[5].track_name), "RESERVED MEMORY");

    spec_t spec;
    spec.tracks = { 4, 5 };
    const query_t query{ m_ctx, spec };
    ASSERT_EQ(query.rc(), PH_RESULT_SUCCESS);
    EXPECT_EQ(query.read(PH_EVENT_TYPE_MEMORY_ACTIVITY, 0, UINT64_MAX, 1000).size(),
              256u);
}

// KA-22: D-2. Paging the memory activity of the real trace one row at a time
// loses the sibling point of every id, so 128 rows come back. Red until 045.
TEST_F(KinetoCApi, MemoryActivityG1PagingCap1)
{
    real(kineto_guard_file);
    spec_t spec;
    spec.tracks = { 4, 5 };
    const query_t query{ m_ctx, spec };
    ASSERT_EQ(query.rc(), PH_RESULT_SUCCESS);
    const auto rows = page_one_row_at_a_time(query, PH_EVENT_TYPE_MEMORY_ACTIVITY);
    EXPECT_EQ(rows.size(), 256u) << "D-2: every point must come back once";
}

// KA-23: D-2 on the small fixture: six points, today three. Red until 045.
TEST_F(KinetoCApi, MemoryActivityFTablePagingCap1)
{
    ctx(f_table);
    spec_t spec;
    spec.tracks = { 6, 7, 8, 9 };
    const query_t query{ m_ctx, spec };
    ASSERT_EQ(query.rc(), PH_RESULT_SUCCESS);
    const auto rows = page_one_row_at_a_time(query, PH_EVENT_TYPE_MEMORY_ACTIVITY);
    EXPECT_EQ(rows.size(), 6u) << "D-2: every point must come back once";
}

}  // namespace

#endif  // PROFILER_HUB_ENABLE_PYTORCH_KINETO
