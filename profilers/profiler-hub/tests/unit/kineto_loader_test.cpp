// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Layer I tests of load_kineto (S5, KL-01 .. KL-47 except KL-43, which KLI-08 and KLI-09
// replace). Every file is built in the test; the production file system and gzip codec
// read it. The fake-driven rows are in kineto_loader_io_test.cpp.

#include "kineto_fixture.hpp"

#if PROFILER_HUB_ENABLE_PYTORCH_KINETO

#    include "fakes/trace_builder.hpp"
#    include "formats/pytorch/category_class.hpp"
#    include "formats/pytorch/kineto_loader.hpp"
#    include "formats/pytorch/kineto_production.hpp"
#    include "sql_cancel.hpp"

#    if PROFILER_HUB_ENABLE_LOGGING
#        include "common/logger.hpp"

#        include <spdlog/sinks/base_sink.h>
#    endif

#    include <gtest/gtest.h>

#    include <algorithm>
#    include <cstddef>
#    include <cstdint>
#    include <functional>
#    include <initializer_list>
#    include <limits>
#    include <memory>
#    include <mutex>
#    include <stdexcept>
#    include <string>
#    include <string_view>
#    include <utility>
#    include <vector>

namespace profiler_hub::test
{
namespace
{
namespace pt = profiler_hub::pytorch;

constexpr std::int64_t k_lane_pid = 2147483647;  // INT32_MAX: the first text lane

std::function<bool()>
never_cancelled()
{
    return [] { return false; };
}

// One "ph":"X" event as file text. A member whose text is empty is left out; the
// numbers are written as the given tokens, so a test can use any JSON number form.
struct x_t
{
    std::string name  = "e";
    std::string cat   = "cpu_op";
    std::string pid   = "1";
    std::string tid   = "1";
    std::string ts    = "10";
    std::string dur   = "2";
    std::string extra = {};  // appended verbatim, e.g. ,"args":{"correlation":7}
};

std::string
x(const x_t& e)
{
    std::string s = R"({"ph":"X","cat":")" + e.cat + R"(","name":")" + e.name + "\"";
    if(!e.pid.empty()) s += ",\"pid\":" + e.pid;
    if(!e.tid.empty()) s += ",\"tid\":" + e.tid;
    if(!e.ts.empty()) s += ",\"ts\":" + e.ts;
    if(!e.dur.empty()) s += ",\"dur\":" + e.dur;
    return s + e.extra + "}";
}

std::string
trace(std::initializer_list<std::string> events, const std::string& head = {})
{
    std::string s     = "{" + head + R"("traceEvents":[)";
    bool        first = true;
    for(const auto& e : events)
    {
        if(!first) s += ",";
        s += e;
        first = false;
    }
    return s + "]}";
}

std::string
launch(const std::string& name, const std::string& args)
{
    return x({ .name = name, .cat = "cuda_runtime", .extra = ",\"args\":" + args });
}

// What the runtime_error thrown by @p f says; a failure when f throws anything else or
// nothing.
template <class F>
std::string
runtime_error_text(F&& f)
{
    try
    {
        f();
    } catch(const std::runtime_error& e)
    {
        return e.what();
    } catch(...)
    {
        ADD_FAILURE() << "threw something that is not a std::runtime_error";
        return "<wrong exception type>";
    }
    ADD_FAILURE() << "did not throw";
    return "<no exception>";
}

[[nodiscard]] bool
starts_with(const std::string& text, std::string_view prefix)
{
    return text.compare(0, prefix.size(), prefix) == 0;
}

[[nodiscard]] std::string
args_text(const pt::loaded_trace_t& t, std::uint64_t off, std::uint32_t len)
{
    return t.args.substr(static_cast<std::size_t>(off), len);
}

[[nodiscard]] bool
same_class(const pt::category_class_t& a, const pt::category_class_t& b)
{
    return a.gpu == b.gpu && a.launch_site == b.launch_site &&
           a.event_type == b.event_type && a.named_event == b.named_event &&
           a.named_type == b.named_type;
}

#    if PROFILER_HUB_ENABLE_LOGGING
// Counts the warnings that reach the library's logger while it is attached.
class counting_sink final : public spdlog::sinks::base_sink<std::mutex>
{
public:
    [[nodiscard]] std::size_t warnings() const { return m_warnings; }

protected:
    void sink_it_(const spdlog::details::log_msg& msg) override
    {
        if(msg.level == spdlog::level::warn) ++m_warnings;
    }
    void flush_() override {}

private:
    std::size_t m_warnings = 0;
};

class scoped_warning_counter
{
public:
    scoped_warning_counter()
    : m_sink{ std::make_shared<counting_sink>() }
    {
        logger_t::instance().sinks().push_back(m_sink);
    }
    scoped_warning_counter(const scoped_warning_counter&)            = delete;
    scoped_warning_counter& operator=(const scoped_warning_counter&) = delete;
    ~scoped_warning_counter()
    {
        auto& sinks = logger_t::instance().sinks();
        sinks.erase(std::remove(sinks.begin(), sinks.end(), m_sink), sinks.end());
    }

    [[nodiscard]] std::size_t warnings() const { return m_sink->warnings(); }

private:
    std::shared_ptr<counting_sink> m_sink;
};
#    endif

class KinetoLoader : public KinetoFixture
{
protected:
    [[nodiscard]] std::string write(std::string_view text,
                                    std::string_view name = "trace.json") const
    {
        return write_text(per_test_dir(), name, text).string();
    }

    [[nodiscard]] static pt::loaded_trace_t load(const std::string&           path,
                                                 const std::function<bool()>& cancelled)
    {
        return pt::load_kineto(
            path, cancelled, pt::production_file_system(), pt::production_gzip_codec());
    }

    [[nodiscard]] static pt::loaded_trace_t load(const std::string& path)
    {
        return load(path, never_cancelled());
    }

    [[nodiscard]] pt::loaded_trace_t load_text(std::string_view text) const
    {
        return load(write(text));
    }

    [[nodiscard]] pt::loaded_trace_t load_gz_text(std::string_view text) const
    {
        return load(write_gz(per_test_dir(), "trace.json.gz", text).string());
    }

    // The one event of a file that holds one X event.
    [[nodiscard]] pt::event_t only_event(const std::string& x_event) const
    {
        const auto t = load_text(trace({ x_event }));
        EXPECT_EQ(t.events.size(), 1U);
        return t.events.empty() ? pt::event_t{} : t.events.front();
    }
};

}  // namespace

// KL-01
TEST_F(KinetoLoader, MinimalFile)
{
    const auto t = load_text(f_min_json());
    ASSERT_EQ(t.events.size(), 1U);
    EXPECT_EQ(t.names, std::vector<std::string>{ "aten::add" });
    EXPECT_EQ(t.cats, std::vector<std::string>{ "cpu_op" });
    const auto& e = t.events.front();
    EXPECT_EQ(e.pid, 10);
    EXPECT_EQ(e.tid, 11);
    EXPECT_EQ(e.stream, -1);
    EXPECT_EQ(e.device, -1);
    EXPECT_EQ(e.corr, -1);
    EXPECT_EQ(e.ext, -1);
    EXPECT_EQ(e.ts_ns, 100000);
    EXPECT_EQ(e.dur_ns, 5000);
    EXPECT_EQ(e.phase, pt::phase_t::complete);
    EXPECT_EQ(e.args_len, 0U);
    EXPECT_EQ(t.schema_version, 1);
    EXPECT_FALSE(t.gzip);
    EXPECT_EQ(t.diag.total, 1U);
    EXPECT_EQ(t.diag.x_events, 1U);
    EXPECT_EQ(t.diag.flow_s, 0U);
    EXPECT_EQ(t.diag.flow_f, 0U);
    EXPECT_EQ(t.diag.flow_unbound, 0U);
    EXPECT_EQ(t.diag.meta_events, 0U);
    EXPECT_EQ(t.diag.memory_events, 0U);
    EXPECT_EQ(t.diag.other_events, 0U);
    EXPECT_EQ(t.diag.bad_events, 0U);
    EXPECT_EQ(t.diag.clamped_events, 0U);
}

// KL-02
TEST_F(KinetoLoader, GzipFile)
{
    const auto plain = load_text(f_min_json());
    const auto gz    = load_gz_text(f_min_json());
    EXPECT_TRUE(gz.gzip);
    ASSERT_EQ(gz.events.size(), 1U);
    EXPECT_EQ(gz.events.front().pid, 10);
    EXPECT_EQ(gz.events.front().ts_ns, 100000);
    EXPECT_EQ(gz.events.front().dur_ns, 5000);
    EXPECT_EQ(gz.diag.total, 1U);
    EXPECT_EQ(gz.diag.x_events, 1U);
    auto expected = plain;
    expected.gzip = true;
    EXPECT_TRUE(traces_equal(expected, gz));
}

// KL-03
TEST_F(KinetoLoader, MultiMemberGzip)
{
    const std::string text =
        trace({ x({ .name = "aten::first", .ts = "1" }),
                x({ .name = "aten::second", .pid = "2", .tid = "3", .ts = "2" }) });
    // Cut inside the name "aten::first" and inside the second event's "ts" token.
    const auto cut1 = text.find("aten::first") + 5;
    const auto cut2 = text.find("\"ts\":2") + 3;
    ASSERT_LT(cut1, cut2);
    const std::string_view all{ text };
    const auto             path = write_gz_members(
        per_test_dir(),
        "members.json.gz",
        { all.substr(0, cut1), all.substr(cut1, cut2 - cut1), all.substr(cut2) });
    EXPECT_EQ(read_gz(path), text) << "the members do not rebuild the text";

    const auto gz    = load(path.string());
    auto       plain = load_text(text);
    ASSERT_EQ(gz.events.size(), 2U);
    EXPECT_TRUE(gz.gzip);
    plain.gzip = true;
    EXPECT_TRUE(traces_equal(plain, gz));
}

// KL-04
TEST_F(KinetoLoader, Bom)
{
    const auto t = load_text("\xEF\xBB\xBF" + f_min_json());
    ASSERT_EQ(t.events.size(), 1U);
    EXPECT_EQ(t.events.front().ts_ns, 100000);
}

// KL-05
TEST_F(KinetoLoader, TimeForms)
{
    struct form_t
    {
        const char*  ts;
        const char*  dur;
        std::int64_t ts_ns;
        std::int64_t dur_ns;
    };
    const form_t forms[] = {
        { "1e3", "1", 1'000'000, 1000 },
        { "1.5E2", "1", 150'000, 1000 },
        { "1234567.891", "1", 1'234'567'891, 1000 },
        { "4.0000000000000001", "1", 4000, 1000 },
        { "1", "0.0004", 1000, 0 },
        { "1", "0.0005", 1000, 1 },
        { "1", "0.0015", 1000, 2 },
        { "1", "2", 1000, 2000 },
    };
    for(const auto& f : forms)
    {
        SCOPED_TRACE(std::string{ "ts " } + f.ts + ", dur " + f.dur);
        const auto e = only_event(x({ .ts = f.ts, .dur = f.dur }));
        EXPECT_EQ(e.ts_ns, f.ts_ns);
        EXPECT_EQ(e.dur_ns, f.dur_ns);
    }
}

// KL-06
TEST_F(KinetoLoader, IntegerTimes)
{
    const auto e = only_event(x({ .ts = "1000", .dur = "3" }));
    EXPECT_EQ(e.ts_ns, 1'000'000);
    EXPECT_EQ(e.dur_ns, 3000);
}

// KL-07
TEST_F(KinetoLoader, NegativeTimesKept)
{
    const auto t = load_text(trace({ x({ .name = "a", .ts = "-3", .dur = "5" }),
                                     x({ .name = "b", .ts = "5", .dur = "-2" }) }));
    ASSERT_EQ(t.events.size(), 2U);
    EXPECT_EQ(t.events[0].ts_ns, -3000);
    EXPECT_EQ(t.events[0].dur_ns, 5000);
    EXPECT_EQ(t.events[1].ts_ns, 5000);
    EXPECT_EQ(t.events[1].dur_ns, -2000);
    EXPECT_EQ(t.diag.clamped_events, 0U);
    EXPECT_EQ(t.diag.bad_events, 0U);
}

// KL-08
TEST_F(KinetoLoader, TimeRangeBounds)
{
    const auto largest = only_event(x({ .ts = "4611686018427387" }));
    EXPECT_EQ(largest.ts_ns, std::int64_t{ 4'611'686'018'427'387'000 });

    const x_t rejected[] = {
        { .ts = "4611686018427388" },
        { .ts = "1e300" },
        { .ts = "10", .dur = "9223372036854775807" },
        { .ts = "-9223372036854775808" },
    };
    for(const auto& e : rejected)
    {
        SCOPED_TRACE("ts " + e.ts + ", dur " + e.dur);
        const auto text = runtime_error_text([&] { (void) load_text(trace({ x(e) })); });
        EXPECT_EQ(text, "JSON: timestamp out of range");
    }
}

// KL-09
TEST_F(KinetoLoader, StringTimeDropsEvent)
{
    const auto t = load_text(
        trace({ x({ .name = "good" }), x({ .name = "string_ts", .ts = "\"7\"" }) }));
    ASSERT_EQ(t.events.size(), 1U);
    EXPECT_EQ(t.names[t.events.front().name_id], "good");
    EXPECT_EQ(t.diag.bad_events, 1U);
    EXPECT_EQ(t.diag.x_events, 2U);
}

// KL-10
TEST_F(KinetoLoader, MissingTimeOrDuration)
{
    const auto t = load_text(trace({ x({ .name = "no_ts", .ts = "" }),
                                     x({ .name = "no_dur", .dur = "" }),
                                     x({ .name = "neither", .ts = "", .dur = "" }) }));
    EXPECT_TRUE(t.events.empty());
    EXPECT_EQ(t.diag.bad_events, 3U);
}

namespace
{
constexpr const char* k_memory_instant =
    R"({"ph":"i","cat":"cpu_instant_event","name":"[memory]","pid":10,"tid":11,"ts":120.0,"s":"t","args":{"Total Reserved":8192,"Total Allocated":4096,"Bytes":4096,"Device Id":0,"Device Type":1,"Addr":1000}})";
}  // namespace

// KL-11
TEST_F(KinetoLoader, MemoryEvent)
{
    const auto t = load_text(trace({ k_memory_instant }));
    ASSERT_EQ(t.events.size(), 1U);
    EXPECT_EQ(t.events.front().phase, pt::phase_t::memory);
    ASSERT_EQ(t.memory.size(), 1U);
    const auto& m = t.memory.front();
    EXPECT_EQ(m.event, 0U);
    EXPECT_EQ(m.device_type, 1);
    EXPECT_EQ(m.device_id, 0);
    EXPECT_EQ(m.bytes, 4096);
    EXPECT_EQ(m.address, 1000U);
    EXPECT_EQ(m.allocated, 4096);
    EXPECT_EQ(m.reserved, 8192);
    EXPECT_EQ(t.diag.memory_events, 1U);
}

// KL-12
TEST_F(KinetoLoader, MemoryEventMissingFields)
{
    const auto t = load_text(trace(
        { R"({"ph":"i","cat":"cpu_instant_event","name":"[memory]","pid":10,"tid":11,"ts":120.0,"args":{"Bytes":64,"Addr":9}})" }));
    ASSERT_EQ(t.memory.size(), 1U);
    const auto& m = t.memory.front();
    EXPECT_EQ(m.bytes, 64);
    EXPECT_EQ(m.address, 9U);
    EXPECT_EQ(m.allocated, -1);
    EXPECT_EQ(m.reserved, -1);
    EXPECT_EQ(m.device_type, -1);
    EXPECT_EQ(m.device_id, -1);
}

// KL-13
TEST_F(KinetoLoader, MemoryEventWithoutTs)
{
    const auto t = load_text(trace({ R"({"ph":"i","name":"[memory]"})" }));
    EXPECT_TRUE(t.memory.empty());
    EXPECT_TRUE(t.events.empty());
    EXPECT_EQ(t.diag.other_events, 1U);
    EXPECT_EQ(t.diag.memory_events, 0U);
    EXPECT_TRUE(t.markers.empty());
}

// KL-14
TEST_F(KinetoLoader, Markers)
{
    const auto t = load_text(trace(
        { R"({"ph":"i","name":"ProfilerStep#1","pid":1,"tid":2,"ts":10,"args":{"a":1}})",
          R"({"ph":"i","name":"no_ts","pid":1,"tid":2})" }));
    ASSERT_EQ(t.markers.size(), 1U);
    const auto& m = t.markers.front();
    EXPECT_EQ(m.name, "ProfilerStep#1");
    EXPECT_EQ(m.ts_ns, 10000);
    EXPECT_EQ(m.pid, 1);
    EXPECT_EQ(m.tid, 2);
    EXPECT_EQ(args_text(t, m.args_off, m.args_len), R"({"a":1})");
    EXPECT_EQ(t.diag.other_events, 2U);
    EXPECT_TRUE(t.events.empty());
}

// KL-15
TEST_F(KinetoLoader, MetadataEvents)
{
    const auto t = load_text(trace(
        { R"({"ph":"M","name":"thread_name","pid":1,"tid":2,"args":{"name":"t"}})",
          R"({"ph":"M","name":"process_name","pid":1,"tid":0,"args":{"name":"p"}})",
          R"({"ph":"M","name":"process_sort_index","pid":1,"tid":0,"args":{"sort_index":5}})",
          R"({"ph":"M","name":"thread_sort_index","pid":1,"tid":2,"args":{"sort_index":6}})",
          R"({"ph":"M","name":"other","pid":1,"tid":2,"args":{"name":"ignored","sort_index":9}})" }));
    ASSERT_EQ(t.thread_names.size(), 1U);
    EXPECT_EQ((t.thread_names.at({ 1, 2 })), "t");
    ASSERT_EQ(t.process_names.size(), 1U);
    EXPECT_EQ(t.process_names.at(1), "p");
    ASSERT_EQ(t.process_sort.size(), 1U);
    EXPECT_EQ(t.process_sort.at(1), 5);
    ASSERT_EQ(t.thread_sort.size(), 1U);
    EXPECT_EQ((t.thread_sort.at({ 1, 2 })), 6);
    EXPECT_EQ(t.diag.meta_events, 5U);
}

// KL-16
TEST_F(KinetoLoader, SortIndexNeedsValue)
{
    const auto t = load_text(trace(
        { R"({"ph":"M","name":"process_sort_index","pid":1,"tid":0,"args":{"other":5}})" }));
    EXPECT_TRUE(t.process_sort.empty());
    EXPECT_TRUE(t.thread_sort.empty());
}

namespace
{
std::string
lane_file(const std::string& extra_event = {})
{
    std::string text =
        trace({ x({ .name = "a", .pid = "\"Spans\"", .tid = "\"PyTorch Profiler\"" }),
                x({ .name = "b", .pid = "\"Spans\"", .tid = "\"Other\"" }) });
    if(extra_event.empty()) return text;
    text.insert(text.rfind(']'), "," + extra_event);
    return text;
}
}  // namespace

// KL-17
TEST_F(KinetoLoader, TextPidAndTid)
{
    const auto t = load_text(lane_file());
    ASSERT_EQ(t.events.size(), 2U);
    EXPECT_EQ(t.events[0].pid, k_lane_pid);
    EXPECT_EQ(t.events[1].pid, k_lane_pid);
    EXPECT_EQ(t.events[0].tid, k_lane_pid - 1);
    EXPECT_EQ(t.events[1].tid, k_lane_pid - 2);
    ASSERT_EQ(t.lane_names.size(), 3U);
    EXPECT_EQ(t.lane_names.at(k_lane_pid), "Spans");
    EXPECT_EQ(t.lane_names.at(k_lane_pid - 1), "PyTorch Profiler");
    EXPECT_EQ(t.lane_names.at(k_lane_pid - 2), "Other");
    EXPECT_EQ(t.process_names.at(k_lane_pid), "Spans");
}

// KL-18
TEST_F(KinetoLoader, ProcessNameBeatsLaneName)
{
    const std::string name_event =
        R"({"ph":"M","name":"process_name","pid":2147483647,"tid":0,"args":{"name":"real"}})";
    const auto after = load_text(lane_file(name_event));
    EXPECT_EQ(after.process_names.at(k_lane_pid), "real");

    // Before the events too: the explicit name wins whatever the order.
    std::string before = lane_file();
    before.insert(before.find('[') + 1, name_event + ",");
    const auto t = load_text(before);
    EXPECT_EQ(t.process_names.at(k_lane_pid), "real");
    EXPECT_EQ(t.lane_names.at(k_lane_pid), "Spans");
}

// KL-19
TEST_F(KinetoLoader, LinkKeyByCorrelation)
{
    const auto t =
        load_text(trace({ launch("cudaLaunchKernel", R"({"correlation":7})") }));
    EXPECT_TRUE(t.link_by_correlation);
}

// KL-20
TEST_F(KinetoLoader, LinkKeyByExternalId)
{
    const auto t =
        load_text(trace({ launch("cudaLaunchKernel", R"({"External id":3})") }));
    EXPECT_FALSE(t.link_by_correlation);
}

// KL-21
TEST_F(KinetoLoader, LinkKeyDefault)
{
    EXPECT_TRUE(load_text(f_min_json()).link_by_correlation);
}

// KL-22
TEST_F(KinetoLoader, LinkKeyFirstWins)
{
    const auto t =
        load_text(trace({ launch("cudaLaunchKernel", R"({"External id":3})"),
                          launch("cudaLaunchKernel", R"({"correlation":7})") }));
    EXPECT_FALSE(t.link_by_correlation);
}

// KL-23
TEST_F(KinetoLoader, LinkKeyNeedsLaunchSiteCategory)
{
    const auto t =
        load_text(trace({ x({ .name = "launch_helper", .cat = "cpu_op" }),
                          launch("cudaLaunchKernel", R"({"correlation":7})") }));
    EXPECT_TRUE(t.link_by_correlation);
}

// KL-24
TEST_F(KinetoLoader, LinkKeyCaseInsensitive)
{
    const auto t =
        load_text(trace({ launch("HIPLAUNCHkernel", R"({"External id":3})") }));
    EXPECT_FALSE(t.link_by_correlation);
}

// KL-25
TEST_F(KinetoLoader, LinkKeyDecidedBeforeTheBadCheck)
{
    const auto t = load_text(
        trace({ x({ .name = "cudaLaunchKernel", .cat = "cuda_runtime", .dur = "" }),
                launch("cudaLaunchKernel", R"({"correlation":7})") }));
    EXPECT_FALSE(t.link_by_correlation);
    EXPECT_EQ(t.diag.bad_events, 1U);
    EXPECT_EQ(t.events.size(), 1U);
}

namespace
{
std::string
flow_event(char               phase,
           const std::string& cat,
           const std::string& pid,
           const std::string& more = R"(,"id":5,"ts":10)")
{
    return std::string{ R"({"ph":")" } + phase + R"(","cat":")" + cat +
           R"(","name":"flow","pid":)" + pid + R"(,"tid":2)" + more + "}";
}
}  // namespace

// KL-26
TEST_F(KinetoLoader, Flows)
{
    const std::vector<std::string> cats = {
        "fwdbwd", "forward_backward", "critical_path", "async_cpu_to_gpu"
    };
    std::vector<std::string> events;
    for(std::size_t i = 0; i < cats.size(); ++i)
    {
        events.push_back(flow_event('s', cats[i], std::to_string(i + 1)));
        events.push_back(flow_event('f', cats[i], std::to_string(i + 1)));
    }
    std::string text = R"({"traceEvents":[)";
    for(std::size_t i = 0; i < events.size(); ++i)
    {
        text += (i == 0 ? "" : ",") + events[i];
    }
    text += "]}";

    const auto t = load_text(text);
    ASSERT_EQ(t.flows.size(), 8U);
    for(std::size_t i = 0; i < t.flows.size(); ++i)
    {
        SCOPED_TRACE("flow " + std::to_string(i));
        const auto& f = t.flows[i];
        EXPECT_EQ(f.phase, i % 2 == 0 ? 's' : 'f');
        EXPECT_EQ(f.id, 5);
        EXPECT_EQ(f.ts_ns, 10000);
        EXPECT_EQ(f.pid, static_cast<std::int64_t>(i / 2 + 1));
        EXPECT_EQ(f.tid, 2);
        EXPECT_EQ(f.category, cats[i / 2]);
    }
    EXPECT_EQ(t.diag.flow_s, 4U);
    EXPECT_EQ(t.diag.flow_f, 4U);
}

// KL-27
TEST_F(KinetoLoader, FlowsDroppedByRule)
{
    const auto t =
        load_text(trace({ flow_event('s', "ac2g", "1"),
                          flow_event('s', "fwdbwd", "1", R"(,"ts":10)"),
                          flow_event('f', "fwdbwd", "1", R"(,"id":5)"),
                          flow_event('s', "fwdbwd", "1", R"(,"id":"abc","ts":10)") }));
    EXPECT_TRUE(t.flows.empty());
    EXPECT_EQ(t.diag.flow_s, 3U);
    EXPECT_EQ(t.diag.flow_f, 1U);
    EXPECT_EQ(t.diag.flow_s + t.diag.flow_f, 4U);
}

// KL-28
TEST_F(KinetoLoader, FlowArgsKept)
{
    const auto t = load_text(
        trace({ flow_event('s', "fwdbwd", "1", R"(,"id":5,"ts":10,"args":{"k":"v"})") }));
    ASSERT_EQ(t.flows.size(), 1U);
    const auto& f = t.flows.front();
    EXPECT_EQ(f.args_len, 9U);
    EXPECT_EQ(args_text(t, f.args_off, f.args_len), R"({"k":"v"})");
}

// KL-29
TEST_F(KinetoLoader, ArgsReserialised)
{
    const auto t = load_text(trace(
        { x({ .extra = R"(,"args":{ "a": 1.50, "b": [1, 2], "s": "x\"y\n" })" }) }));
    ASSERT_EQ(t.events.size(), 1U);
    const auto& e = t.events.front();
    EXPECT_EQ(args_text(t, e.args_off, e.args_len),
              R"({"a":1.50,"b":[1,2],"s":"x\"y\n"})");
}

// KL-30
TEST_F(KinetoLoader, EmptyArgsNotKept)
{
    EXPECT_EQ(only_event(x({ .extra = R"(,"args":{})" })).args_len, 0U);
    EXPECT_EQ(only_event(x({})).args_len, 0U);
}

// KL-31
TEST_F(KinetoLoader, ArgIdsRead)
{
    const auto e = only_event(
        x({ .extra =
                R"(,"args":{"correlation":3,"External id":4,"stream":5,"device":6})" }));
    EXPECT_EQ(e.corr, 3);
    EXPECT_EQ(e.ext, 4);
    EXPECT_EQ(e.stream, 5);
    EXPECT_EQ(e.device, 6);
}

// KL-32
TEST_F(KinetoLoader, FloatArgIds)
{
    EXPECT_EQ(only_event(x({ .extra = R"(,"args":{"stream":7.0})" })).stream, 7);
}

// KL-33
TEST_F(KinetoLoader, TraceInfoMembers)
{
    const std::string text =
        R"({"distributedInfo":{"rank":0},"x":1.0,"label":"a\"b","list":[1,true,null],"traceEvents":[)" +
        x({}) +
        R"(],"schemaVersion":1,"baseTimeNanoseconds":5,"deviceProperties":[],"host_name":"h"})";
    const auto t = load_text(text);
    EXPECT_EQ(
        t.trace_info,
        R"("distributedInfo":{"rank":0},"x":1.0,"label":"a\"b","list":[1,true,null])");
    EXPECT_EQ(t.host_name, "h");
    EXPECT_EQ(t.base_time_ns, 5U);
    EXPECT_EQ(t.schema_version, 1);
}

// KL-34
TEST_F(KinetoLoader, DeviceProperties)
{
    const auto t = load_text(trace(
        { x({}) },
        R"("deviceProperties":[{"id":0,"name":"A","x":1},{"id":3,"name":"B"},{"name":"noid"}],)"));
    ASSERT_EQ(t.device_names.size(), 2U);
    EXPECT_EQ(t.device_names.at(0), "A");
    EXPECT_EQ(t.device_names.at(3), "B");
    ASSERT_EQ(t.device_json.size(), 2U);
    EXPECT_EQ(t.device_json.at(0), R"({"id":0,"name":"A","x":1})");
}

// KL-35
TEST_F(KinetoLoader, CategoryClasses)
{
    const auto t = load_text(trace({ x({ .name = "k", .cat = "kernel" }),
                                     x({ .name = "w", .cat = "weird" }),
                                     x({ .name = "r", .cat = "cuda_runtime" }) }));
    ASSERT_EQ(t.cats.size(), 3U);
    ASSERT_EQ(t.cat_classes.size(), t.cats.size());
    for(std::size_t i = 0; i < t.cats.size(); ++i)
    {
        SCOPED_TRACE(t.cats[i]);
        EXPECT_TRUE(same_class(t.cat_classes[i], pt::classify_category(t.cats[i])));
    }
    EXPECT_TRUE(t.cat_classes[0].gpu);
    EXPECT_FALSE(t.cat_classes[1].gpu);
    EXPECT_TRUE(t.cat_classes[2].launch_site);
}

// KL-36
TEST_F(KinetoLoader, NamesInterned)
{
    const auto t = load_text(trace({ x({ .name = "a" }),
                                     x({ .name = "b", .ts = "20" }),
                                     x({ .name = "a", .ts = "30" }) }));
    EXPECT_EQ(t.names, (std::vector<std::string>{ "a", "b" }));
    ASSERT_EQ(t.events.size(), 3U);
    EXPECT_EQ(t.events[0].name_id, 0U);
    EXPECT_EQ(t.events[1].name_id, 1U);
    EXPECT_EQ(t.events[2].name_id, 0U);
}

// KL-37
TEST_F(KinetoLoader, OtherPhases)
{
    const auto t = load_text(trace({ R"({"ph":"B","name":"a","ts":1})",
                                     R"({"ph":"E","name":"a","ts":2})",
                                     R"({"name":"no_ph","ts":3})" }));
    EXPECT_EQ(t.diag.other_events, 3U);
    EXPECT_TRUE(t.events.empty());
    EXPECT_EQ(t.diag.total, 3U);
}

// KL-38
TEST_F(KinetoLoader, TopLevelNotObject)
{
    const auto t = load_text("[]");
    EXPECT_TRUE(t.events.empty());
}

// KL-39
TEST_F(KinetoLoader, JsonErrors)
{
    const std::string inputs[] = { R"({"traceEvents":[{"ph":"X")", "not json", "" };
    for(const auto& text : inputs)
    {
        SCOPED_TRACE("input '" + text + "'");
        const auto what = runtime_error_text([&] { (void) load_text(text); });
        EXPECT_TRUE(starts_with(what, "JSON: ")) << what;
        EXPECT_NE(what.find("(byte "), std::string::npos) << what;
    }
}

// KL-40
TEST_F(KinetoLoader, GzipErrors)
{
    // A valid gzip header (deflate, no flags, OS unknown) and a body whose first block
    // has the reserved type 3.
    std::string garbage = std::string{ "\x1f\x8b\x08\x00\x00\x00\x00\x00\x00\xff", 10 };
    garbage += std::string(24, '\xff');
    const auto garbage_path = write(garbage, "garbage.json.gz");
    EXPECT_TRUE(
        starts_with(runtime_error_text([&] { (void) load(garbage_path); }), "gzip: "));

    const auto whole =
        read_binary(write_gz(per_test_dir(), "whole.json.gz", f_min_json()));
    ASSERT_GT(whole.size(), 8U);
    const auto cut_path = write(whole.substr(0, whole.size() - 8), "cut.json.gz");
    EXPECT_EQ(runtime_error_text([&] { (void) load(cut_path); }),
              "gzip: unexpected end of gzip stream");
}

// KL-41
TEST_F(KinetoLoader, MissingFile)
{
    const auto missing = (per_test_dir() / "does_not_exist.json").string();
    EXPECT_EQ(runtime_error_text([&] { (void) load(missing); }),
              "cannot open " + missing);
}

// KL-42
TEST_F(KinetoLoader, Cancellation)
{
    const auto path = write(f_min_json());
    try
    {
        (void) load(path, [] { return true; });
        ADD_FAILURE() << "did not throw";
    } catch(const profiler_hub::operation_cancelled&)
    {
        SUCCEED();
    } catch(const std::exception& e)
    {
        ADD_FAILURE() << "threw " << e.what() << " and not operation_cancelled";
    }

    // 64 events with 64 KiB of padding in args each: above 4 MiB, so the default 1 MiB
    // chunk takes several reads.
    constexpr std::size_t k_events = 64;
    const std::string     pad(65'536, 'x');
    std::string           big = R"({"traceEvents":[)";
    for(std::size_t i = 0; i < k_events; ++i)
    {
        big += (i == 0 ? "" : ",");
        big += x({ .name  = "e" + std::to_string(i),
                   .ts    = std::to_string(i),
                   .extra = R"(,"args":{"pad":")" + pad + R"("})" });
    }
    big += "]}";
    ASSERT_GT(big.size(), std::size_t{ 4 } << 20);
    const auto big_path = write(big, "big.json");

    std::size_t polls = 0;
    const auto  t     = load(big_path, [&polls] {
        ++polls;
        return false;
    });
    EXPECT_GT(polls, 1U);
    EXPECT_EQ(t.events.size(), k_events);
    RecordProperty("big_file_bytes", static_cast<int>(big.size()));
    RecordProperty("cancel_polls", static_cast<int>(polls));
}

// KL-44
TEST_F(KinetoLoader, DiagCounters)
{
    const auto t = load_text(
        trace({ x({ .name = "a" }),
                x({ .name = "b", .ts = "20" }),
                k_memory_instant,
                R"({"ph":"i","name":"ProfilerStep#1","pid":1,"tid":2,"ts":10})",
                flow_event('s', "fwdbwd", "1"),
                flow_event('f', "fwdbwd", "1"),
                R"({"ph":"M","name":"thread_name","pid":1,"tid":2,"args":{"name":"t"}})",
                R"({"ph":"M","name":"process_name","pid":1,"tid":0,"args":{"name":"p"}})",
                x({ .name = "bad", .ts = "\"x\"" }) }));
    EXPECT_EQ(t.diag.total, 9U);
    EXPECT_EQ(t.diag.x_events, 3U);
    EXPECT_EQ(t.diag.memory_events, 1U);
    EXPECT_EQ(t.diag.other_events, 1U);
    EXPECT_EQ(t.diag.flow_s, 1U);
    EXPECT_EQ(t.diag.flow_f, 1U);
    EXPECT_EQ(t.diag.meta_events, 2U);
    EXPECT_EQ(t.diag.bad_events, 1U);
    EXPECT_EQ(t.diag.gunzip_ms, 0U);
}

// KL-45
TEST_F(KinetoLoader, AppendJsonString)
{
    std::string out;
    pt::append_json_string(out, "a\"b\\c\n\t\x01\xC3\xA9");
    EXPECT_EQ(out, "\"a\\\"b\\\\c\\n\\t\\u0001\xC3\xA9\"");

    std::string empty;
    pt::append_json_string(empty, "");
    EXPECT_EQ(empty, "\"\"");
}

// KL-46 (D-5): red until task 045; asserts the correct behaviour.
TEST_F(KinetoLoader, HostileNumbers)
{
    struct hostile_t
    {
        const char* label;
        std::string pid;
        std::string tid;
    };
    const hostile_t cases[] = {
        { "pid 1e30", "1e30", "1" },
        { "pid UINT64_MAX", "18446744073709551615", "1" },
        { "tid -1e30", "1", "-1e30" },
    };
    for(const auto& c : cases)
    {
        SCOPED_TRACE(c.label);
        const std::string text =
            trace({ x({ .name = "hostile", .pid = c.pid, .tid = c.tid }),
                    x({ .name = "good", .pid = "10", .tid = "11" }) });
        const auto path = write(text);
#    if PROFILER_HUB_ENABLE_LOGGING
        scoped_warning_counter warnings;
#    endif
        pt::loaded_trace_t t;
        ASSERT_NO_THROW(t = load(path));

        bool good_found = false;
        for(const auto& e : t.events)
        {
            // No event may carry the result of casting the hostile number to a signed
            // 64-bit integer: INT64_MIN (the x86 float cast), -1 (the wrapped
            // unsigned maximum) or INT64_MAX (saturation).
            for(const std::int64_t id : { e.pid, e.tid })
            {
                EXPECT_NE(id, std::numeric_limits<std::int64_t>::min());
                EXPECT_NE(id, std::numeric_limits<std::int64_t>::max());
                EXPECT_NE(id, -1);
            }
            if(t.names[e.name_id] == "good")
            {
                good_found = true;
                EXPECT_EQ(e.pid, 10);
                EXPECT_EQ(e.tid, 11);
            }
        }
        EXPECT_TRUE(good_found);
#    if PROFILER_HUB_ENABLE_LOGGING
        EXPECT_EQ(warnings.warnings(), 1U) << "one LOG_WARNING per file";
#    endif
    }
}

// KL-47
TEST_F(KinetoLoader, RealG1)
{
    const auto t = load(data_path(kineto_guard_file).string());
    EXPECT_EQ(t.diag.x_events, 1236U);
    EXPECT_EQ(t.diag.memory_events, 128U);
    EXPECT_EQ(t.events.size(), 1364U);
    EXPECT_EQ(t.diag.bad_events, 0U);
    EXPECT_EQ(t.schema_version, 1);
    EXPECT_EQ(t.base_time_ns, std::uint64_t{ 1'790'857'026'000'000'000 });
    EXPECT_TRUE(t.gzip);
}

}  // namespace profiler_hub::test

#endif  // PROFILER_HUB_ENABLE_PYTORCH_KINETO
