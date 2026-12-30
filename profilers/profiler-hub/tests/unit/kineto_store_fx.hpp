// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

// Fixtures of the S6 store and catalog tests. One fx_t call adds an entry to the JSON
// text of a trace and, from the same spec, to the hand-assembled loaded_trace_t that
// stands for it. The tests derive stores and catalogs from the assembled trace; the
// binding tests check that load_kineto reads the JSON text into that same trace, so a
// mistake in the assembled side is caught there and not hidden.
//
// Needs only headers of the library, like trace_builder.hpp.

#include "fakes/trace_builder.hpp"

#include <cstdint>
#include <cstdio>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace profiler_hub::test::sfx
{

constexpr std::int64_t
us(std::int64_t microseconds)
{
    return microseconds * 1000;
}

// A time in nanoseconds as the file writes it: microseconds, with a fraction when needed.
[[nodiscard]] inline std::string
fmt_us(std::int64_t ns)
{
    if(ns < 0) return "-" + fmt_us(-ns);
    const std::int64_t whole = ns / 1000;
    const std::int64_t frac  = ns % 1000;
    if(frac == 0) return std::to_string(whole);
    char digits[8];
    std::snprintf(digits, sizeof(digits), "%03d", static_cast<int>(frac));
    return std::to_string(whole) + "." + digits;
}

// One event of a fixture. device and stream are in the args only when they are set.
struct ev_t
{
    std::string                 name;
    std::string                 cat;
    std::int64_t                pid{};
    std::int64_t                tid{};
    std::int64_t                ts_ns{};
    std::int64_t                dur_ns{};
    std::optional<std::int64_t> device{};
    std::optional<std::int64_t> stream{};
    std::int64_t                corr{ -1 };
    std::int64_t                ext{ -1 };
};

[[nodiscard]] inline event_spec_t
to_spec(const ev_t& e)
{
    std::string args;
    auto        add = [&args](const std::string& key, std::int64_t value) {
        args += (args.empty() ? "{" : ",");
        args += "\"" + key + "\":" + std::to_string(value);
    };
    if(e.device) add("device", *e.device);
    if(e.stream) add("stream", *e.stream);
    if(e.corr >= 0) add("correlation", e.corr);
    if(e.ext >= 0) add("External id", e.ext);
    if(!args.empty()) args += "}";

    event_spec_t s;
    s.name       = e.name;
    s.cat        = e.cat;
    s.pid        = e.pid;
    s.tid        = e.tid;
    s.ts_ns      = e.ts_ns;
    s.dur_ns     = e.dur_ns;
    s.device     = e.device.value_or(-1);
    s.stream     = e.stream.value_or(-1);
    s.has_stream = e.stream.has_value();
    s.corr       = e.corr;
    s.ext        = e.ext;
    s.args       = args;
    return s;
}

// Shorthand for the events the rows use; times are in microseconds.
[[nodiscard]] inline ev_t
cpu(std::string  name,
    std::int64_t pid,
    std::int64_t tid,
    std::int64_t ts_us,
    std::int64_t dur_us)
{
    return { .name   = std::move(name),
             .cat    = "cpu_op",
             .pid    = pid,
             .tid    = tid,
             .ts_ns  = us(ts_us),
             .dur_ns = us(dur_us) };
}

[[nodiscard]] inline ev_t
launch(std::int64_t pid,
       std::int64_t tid,
       std::int64_t ts_us,
       std::int64_t dur_us,
       std::int64_t corr,
       std::int64_t ext = -1)
{
    return { .name   = "cudaLaunchKernel",
             .cat    = "cuda_runtime",
             .pid    = pid,
             .tid    = tid,
             .ts_ns  = us(ts_us),
             .dur_ns = us(dur_us),
             .corr   = corr,
             .ext    = ext };
}

// A device event as the writers emit it: pid is the device and tid the stream.
[[nodiscard]] inline ev_t
gpu(std::string  name,
    std::string  cat,
    std::int64_t device,
    std::int64_t stream,
    std::int64_t ts_us,
    std::int64_t dur_us,
    std::int64_t corr = -1,
    std::int64_t ext  = -1)
{
    return { .name   = std::move(name),
             .cat    = std::move(cat),
             .pid    = device,
             .tid    = stream,
             .ts_ns  = us(ts_us),
             .dur_ns = us(dur_us),
             .device = device,
             .stream = stream,
             .corr   = corr,
             .ext    = ext };
}

[[nodiscard]] inline ev_t
kernel(std::string  name,
       std::int64_t device,
       std::int64_t stream,
       std::int64_t ts_us,
       std::int64_t dur_us,
       std::int64_t corr = -1,
       std::int64_t ext  = -1)
{
    return gpu(std::move(name), "kernel", device, stream, ts_us, dur_us, corr, ext);
}

// A trace as JSON text, and the loaded_trace_t it must load as.
struct fixture_t
{
    std::string    json;
    loaded_trace_t trace;
};

class fx_t
{
public:
    // A top-level member other than the ones the loader reads for itself, as "key":value.
    void top(const std::string& member)
    {
        m_tops.push_back(member);
        if(!m_trace.trace_info.empty()) m_trace.trace_info.push_back(',');
        m_trace.trace_info += member;
    }

    void base(std::uint64_t ns)
    {
        m_base               = ns;
        m_trace.base_time_ns = ns;
    }

    void host_name(const std::string& name)
    {
        m_host            = name;
        m_trace.host_name = name;
    }

    void device(std::int64_t id, const std::string& name)
    {
        const std::string text =
            "{\"id\":" + std::to_string(id) + ",\"name\":\"" + name + "\"}";
        m_devices.push_back(text);
        m_trace.device_names[id] = name;
        m_trace.device_json[id]  = text;
    }

    // The pid and tid texts, when given, stand in for the numbers in the JSON (a text
    // lane); the caller sets lane_names on the trace.
    std::uint32_t ev(const ev_t&        e,
                     const std::string& pid_text = {},
                     const std::string& tid_text = {})
    {
        const event_spec_t spec = to_spec(e);
        std::string        entry =
            "{\"ph\":\"X\",\"cat\":\"" + spec.cat + "\",\"name\":\"" + spec.name + "\"";
        entry += ",\"pid\":" + lane_text(spec.pid, pid_text);
        entry += ",\"tid\":" + lane_text(spec.tid, tid_text);
        entry += ",\"ts\":" + fmt_us(spec.ts_ns) + ",\"dur\":" + fmt_us(spec.dur_ns);
        if(!spec.args.empty()) entry += ",\"args\":" + spec.args;
        entry += "}";
        m_entries.push_back(entry);
        ++m_trace.diag.x_events;
        return m_asm.add_event(spec);
    }

    void thread_name(std::int64_t       pid,
                     std::int64_t       tid,
                     const std::string& name,
                     const std::string& pid_text = {},
                     const std::string& tid_text = {})
    {
        meta("thread_name", pid, tid, "{\"name\":\"" + name + "\"}", pid_text, tid_text);
        m_trace.thread_names[{ pid, tid }] = name;
    }

    void process_name(std::int64_t pid, const std::string& name)
    {
        meta("process_name", pid, 0, "{\"name\":\"" + name + "\"}");
        m_trace.process_names[pid] = name;
    }

    void process_sort(std::int64_t pid, std::int64_t index)
    {
        meta("process_sort_index",
             pid,
             0,
             "{\"sort_index\":" + std::to_string(index) + "}");
        m_trace.process_sort[pid] = index;
    }

    void thread_sort(std::int64_t pid, std::int64_t tid, std::int64_t index)
    {
        meta("thread_sort_index",
             pid,
             tid,
             "{\"sort_index\":" + std::to_string(index) + "}");
        m_trace.thread_sort[{ pid, tid }] = index;
    }

    // A "[memory]" instant on pid 10, tid 11 (the builder's choice).
    void memory(std::int64_t ts_ns, const std::string& args, memory_sample_t sample)
    {
        m_entries.push_back("{\"ph\":\"i\",\"cat\":\"cpu_instant_event\",\"name\":\"["
                            "memory]\",\"pid\":10,"
                            "\"tid\":11,\"ts\":" +
                            fmt_us(ts_ns) + ",\"s\":\"t\",\"args\":" + args + "}");
        ++m_trace.diag.memory_events;
        m_asm.add_memory(ts_ns, args, sample);
    }

    // A flow end of a kind the loader keeps (category fwdbwd, say) with a numeric id.
    void flow(char               phase,
              std::int64_t       id,
              std::int64_t       ts_ns,
              std::int64_t       pid,
              std::int64_t       tid,
              const std::string& cat = "fwdbwd")
    {
        m_entries.push_back(flow_json(phase, std::to_string(id), cat, ts_ns, pid, tid));
        count_flow(phase);
        m_trace.flows.push_back({ phase, id, ts_ns, pid, tid, cat, 0, 0 });
    }

    // A flow end the loader counts and then drops: a text id, or a category it does not
    // keep.
    void dropped_flow(char               phase,
                      const std::string& id_json,
                      const std::string& cat,
                      std::int64_t       ts_ns,
                      std::int64_t       pid,
                      std::int64_t       tid)
    {
        m_entries.push_back(flow_json(phase, id_json, cat, ts_ns, pid, tid));
        count_flow(phase);
    }

    // An instant that is not a memory event; @p args is the args object's text or empty.
    void marker(const std::string& name,
                std::int64_t       ts_ns,
                std::int64_t       pid,
                std::int64_t       tid,
                const std::string& args = {})
    {
        std::string entry =
            "{\"ph\":\"i\",\"name\":\"" + name + "\",\"pid\":" + std::to_string(pid) +
            ",\"tid\":" + std::to_string(tid) + ",\"ts\":" + fmt_us(ts_ns);
        pytorch::marker_t mk;
        mk.ts_ns = ts_ns;
        mk.pid   = pid;
        mk.tid   = tid;
        mk.name  = name;
        if(args.size() > 2)
        {
            entry += ",\"args\":" + args;
            mk.args_off = m_asm.trace().args.size();
            mk.args_len = static_cast<std::uint32_t>(args.size());
            m_asm.trace().args.append(args);
        }
        entry += "}";
        m_entries.push_back(entry);
        ++m_trace.diag.other_events;
        m_trace.markers.push_back(std::move(mk));
    }

    // The trace under construction, for the fields a fixture sets by hand.
    [[nodiscard]] loaded_trace_t& trace() { return m_trace; }

    [[nodiscard]] fixture_t finish()
    {
        // The assembler holds events, categories, names, memory and args; the rest of the
        // trace was filled as the calls came.
        auto& t               = m_asm.trace();
        t.base_time_ns        = m_trace.base_time_ns;
        t.host_name           = m_trace.host_name;
        t.trace_info          = m_trace.trace_info;
        t.thread_names        = m_trace.thread_names;
        t.process_names       = m_trace.process_names;
        t.process_sort        = m_trace.process_sort;
        t.thread_sort         = m_trace.thread_sort;
        t.device_names        = m_trace.device_names;
        t.device_json         = m_trace.device_json;
        t.lane_names          = m_trace.lane_names;
        t.markers             = m_trace.markers;
        t.flows               = m_trace.flows;
        t.link_by_correlation = m_trace.link_by_correlation;
        t.schema_version      = 1;
        t.diag                = m_trace.diag;
        t.diag.total          = m_entries.size();

        std::string json = "{\"schemaVersion\":1";
        if(m_base) json += ",\"baseTimeNanoseconds\":" + std::to_string(*m_base);
        if(!m_host.empty()) json += ",\"host_name\":\"" + m_host + "\"";
        if(!m_devices.empty()) json += ",\"deviceProperties\":[" + join(m_devices) + "]";
        for(const auto& member : m_tops)
            json += "," + member;
        json += ",\"traceEvents\":[" + join(m_entries) + "]}";
        return { std::move(json), m_asm.take() };
    }

private:
    static std::string join(const std::vector<std::string>& parts)
    {
        std::string out;
        for(const auto& part : parts)
        {
            if(!out.empty()) out.push_back(',');
            out += part;
        }
        return out;
    }

    static std::string lane_text(std::int64_t number, const std::string& text)
    {
        return text.empty() ? std::to_string(number) : "\"" + text + "\"";
    }

    void meta(const std::string& what,
              std::int64_t       pid,
              std::int64_t       tid,
              const std::string& args,
              const std::string& pid_text = {},
              const std::string& tid_text = {})
    {
        m_entries.push_back("{\"ph\":\"M\",\"name\":\"" + what +
                            "\",\"pid\":" + lane_text(pid, pid_text) + ",\"tid\":" +
                            lane_text(tid, tid_text) + ",\"args\":" + args + "}");
        ++m_trace.diag.meta_events;
    }

    static std::string flow_json(char               phase,
                                 const std::string& id_json,
                                 const std::string& cat,
                                 std::int64_t       ts_ns,
                                 std::int64_t       pid,
                                 std::int64_t       tid)
    {
        return std::string{ "{\"ph\":\"" } + phase + "\",\"id\":" + id_json +
               ",\"cat\":\"" + cat + "\",\"name\":\"" + cat +
               "\",\"pid\":" + std::to_string(pid) + ",\"tid\":" + std::to_string(tid) +
               ",\"ts\":" + fmt_us(ts_ns) + "}";
    }

    void count_flow(char phase)
    {
        if(phase == 's')
            ++m_trace.diag.flow_s;
        else
            ++m_trace.diag.flow_f;
    }

    trace_assembler              m_asm;
    loaded_trace_t               m_trace;  // the parts the assembler does not hold
    std::vector<std::string>     m_entries;
    std::vector<std::string>     m_tops;
    std::vector<std::string>     m_devices;
    std::optional<std::uint64_t> m_base;
    std::string                  m_host;
};

}  // namespace profiler_hub::test::sfx
