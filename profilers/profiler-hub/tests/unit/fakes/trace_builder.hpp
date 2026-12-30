// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

// Hand-built loaded_trace_t fixtures, the JSON text each one stands for, mutation
// helpers, and field-by-field equality helpers for loaded_trace_t and pytorch_store_t.
//
// Every value in a fixture is derived by hand from the fixture's JSON text and the plan's
// section 3, never by running the loader. The fidelity rows (FK-01 .. FK-03) then check
// the loader against the builder. Category classes are written out by hand for the same
// reason, not taken from classify_category.
//
// Needs only headers of the library, so it compiles with Kineto on and off; the tests
// that call load_kineto or derive_store are Kineto-only.

#include "formats/pytorch/kineto_loader.hpp"
#include "formats/pytorch/pytorch_store.hpp"

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace profiler_hub::test
{
using pytorch::category_class_t;
using pytorch::event_t;
using pytorch::loaded_trace_t;
using pytorch::memory_sample_t;
using pytorch::phase_t;
using pytorch::pytorch_store_t;
namespace rt = reader_types;

// ---------------------------------------------------------------------------------------
// The JSON text of each fixture (plan 3.1 and 3.3), compact, to be written by the test.
// ---------------------------------------------------------------------------------------

[[nodiscard]] inline std::string
f_min_json()
{
    return R"json({"schemaVersion":1,"traceEvents":[{"ph":"X","cat":"cpu_op","name":"aten::add","pid":10,"tid":11,"ts":100.0,"dur":5.0}]})json";
}

[[nodiscard]] inline std::string
f_gpu_json()
{
    return R"json({"schemaVersion":1,"deviceProperties":[{"id":0,"name":"Fake GPU","totalGlobalMem":1}],"traceEvents":[{"ph":"M","name":"process_name","pid":10,"tid":0,"args":{"name":"python3"}},{"ph":"M","name":"thread_name","pid":10,"tid":11,"args":{"name":"main"}},{"ph":"X","cat":"cpu_op","name":"aten::add","pid":10,"tid":11,"ts":100.0,"dur":50.0,"args":{"External id":1}},{"ph":"X","cat":"cuda_runtime","name":"cudaLaunchKernel","pid":10,"tid":11,"ts":110.0,"dur":10.0,"args":{"correlation":7,"External id":1}},{"ph":"X","cat":"kernel","name":"vec_add","pid":0,"tid":7,"ts":130.0,"dur":20.0,"args":{"device":0,"stream":7,"correlation":7,"External id":1,"grid":[4,1,1],"block":[64,2,1],"shared memory":128}}]})json";
}

[[nodiscard]] inline std::string
f_table_json()
{
    return R"json({"schemaVersion":1,"deviceProperties":[{"id":0,"name":"G0"},{"id":1,"name":"G1"}],"traceEvents":[{"ph":"M","name":"process_name","pid":10,"tid":0,"args":{"name":"python3"}},{"ph":"M","name":"thread_name","pid":10,"tid":11,"args":{"name":"main"}},{"ph":"X","cat":"cpu_op","name":"aten::mm","pid":10,"tid":11,"ts":100,"dur":100,"args":{"External id":1}},{"ph":"X","cat":"cuda_runtime","name":"cudaLaunchKernel","pid":10,"tid":11,"ts":110,"dur":10,"args":{"correlation":1,"External id":1}},{"ph":"X","cat":"cpu_op","name":"aten::relu","pid":10,"tid":11,"ts":300,"dur":10,"args":{"External id":2}},{"ph":"X","cat":"cuda_runtime","name":"cudaLaunchKernel","pid":10,"tid":11,"ts":310,"dur":2,"args":{"correlation":2,"External id":2}},{"ph":"X","cat":"cpu_op","name":"aten::add","pid":10,"tid":12,"ts":150,"dur":10},{"ph":"X","cat":"cpu_op","name":"other_proc_op","pid":20,"tid":21,"ts":100,"dur":10},{"ph":"X","cat":"kernel","name":"kA","pid":0,"tid":7,"ts":130,"dur":10,"args":{"device":0,"stream":7,"correlation":1,"grid":[2,1,1],"block":[32,1,1],"shared memory":16}},{"ph":"X","cat":"kernel","name":"kB","pid":0,"tid":7,"ts":330,"dur":10,"args":{"device":0,"stream":7,"correlation":2,"grid":[1,1,1],"block":[1,1,1]}},{"ph":"X","cat":"kernel","name":"kC","pid":0,"tid":3,"ts":150,"dur":10,"args":{"device":1,"stream":3,"grid":[8,1,1],"block":[8,1,1]}},{"ph":"X","cat":"gpu_memcpy","name":"Memcpy HtoD","pid":0,"tid":7,"ts":200,"dur":10,"args":{"device":0,"stream":7,"kind":"HtoD","bytes":4096,"src":"0x10","dst":"0x20"}},{"ph":"X","cat":"gpu_memcpy","name":"Memcpy DtoH","pid":0,"tid":3,"ts":220,"dur":10,"args":{"device":1,"stream":3,"kind":"DtoH","bytes":512,"src":48,"dst":64}},{"ph":"X","cat":"cuda_sync","name":"Stream Wait Event","pid":0,"tid":-1,"ts":240,"dur":5,"args":{"device":0,"stream":-1,"wait_on_cuda_event_id":9,"wait_on_stream":7}},{"ph":"X","cat":"kernel","name":"kA","pid":0,"tid":7,"ts":400,"dur":20,"args":{"device":0,"stream":7,"grid":[1,1,1],"block":[1,1,1]}},{"ph":"i","cat":"cpu_instant_event","name":"[memory]","pid":10,"tid":11,"ts":120.0,"s":"t","args":{"Total Reserved":8192,"Total Allocated":4096,"Bytes":4096,"Device Id":0,"Device Type":1,"Addr":1000}},{"ph":"i","cat":"cpu_instant_event","name":"[memory]","pid":10,"tid":11,"ts":320.0,"s":"t","args":{"Total Reserved":8192,"Total Allocated":0,"Bytes":-4096,"Device Id":0,"Device Type":1,"Addr":1000}},{"ph":"i","cat":"cpu_instant_event","name":"[memory]","pid":10,"tid":11,"ts":340.0,"s":"t","args":{"Total Reserved":4096,"Total Allocated":512,"Bytes":512,"Device Id":1,"Device Type":1,"Addr":2000}}]})json";
}

// ---------------------------------------------------------------------------------------
// Assembling a loaded_trace_t
// ---------------------------------------------------------------------------------------

/** One event as a fixture lists it; times in nanoseconds (the file's microseconds x
 * 1000). */
struct event_spec_t
{
    std::string  name;
    std::string  cat;
    std::int64_t pid{};
    std::int64_t tid{};
    std::int64_t ts_ns{};
    std::int64_t dur_ns{};
    std::int64_t device{ -1 };
    std::int64_t stream{ -1 };
    bool         has_stream{};  // the event's args carry "stream"
    std::int64_t corr{ -1 };
    std::int64_t ext{ -1 };
    std::string
        args;  // the args object as compact JSON text; empty when the event has none
};

/** The class each category of the fixtures has, written out here and not looked up. */
[[nodiscard]] inline category_class_t
hand_class_of(std::string_view category)
{
    if(category == "cpu_op")
        return { false, false, rt::event_type_t::region, {}, std::nullopt };
    if(category == "cuda_runtime")
        return { false, true, rt::event_type_t::region, {}, std::nullopt };
    if(category == "kernel")
        return { true, false, rt::event_type_t::kernel_dispatch, {}, std::nullopt };
    if(category == "gpu_memcpy")
        return { true, false, rt::event_type_t::memory_copy, {}, std::nullopt };
    if(category == "cuda_sync")
        return { true,
                 false,
                 std::nullopt,
                 std::string_view{ "Stream Wait Event" },
                 rt::event_type_t::hip_event };
    // cpu_instant_event and anything else: not a device category, no type of its own
    return {};
}

/** Builds a loaded_trace_t the way the file's text reads: ids by first appearance. */
class trace_assembler
{
public:
    std::uint32_t add_event(const event_spec_t& spec)
    {
        event_t e{};
        e.name_id = intern(m_trace.names, spec.name);
        e.cat_id  = intern(m_trace.cats, spec.cat);
        if(m_trace.cat_classes.size() < m_trace.cats.size())
        {
            m_trace.cat_classes.push_back(hand_class_of(spec.cat));
        }
        e.pid        = spec.pid;
        e.tid        = spec.tid;
        e.stream     = spec.stream;
        e.has_stream = spec.has_stream;
        e.device     = spec.device;
        e.ts_ns      = spec.ts_ns;
        e.dur_ns     = spec.dur_ns;
        e.corr       = spec.corr;
        e.ext        = spec.ext;
        e.phase      = phase_t::complete;
        place_args(spec.args, e.args_off, e.args_len);
        m_trace.events.push_back(e);
        return static_cast<std::uint32_t>(m_trace.events.size() - 1);
    }

    /** A "[memory]" instant: an event of phase memory plus its sample. */
    void add_memory(std::int64_t ts_ns, const std::string& args, memory_sample_t sample)
    {
        event_spec_t spec;
        spec.name                   = "[memory]";
        spec.cat                    = "cpu_instant_event";
        spec.pid                    = 10;
        spec.tid                    = 11;
        spec.ts_ns                  = ts_ns;
        spec.args                   = args;
        const auto index            = add_event(spec);
        m_trace.events[index].phase = phase_t::memory;
        sample.event                = index;
        m_trace.memory.push_back(sample);
    }

    [[nodiscard]] loaded_trace_t& trace() { return m_trace; }
    [[nodiscard]] loaded_trace_t  take() { return std::move(m_trace); }

private:
    static std::uint32_t intern(std::vector<std::string>& list, const std::string& s)
    {
        for(std::size_t i = 0; i < list.size(); ++i)
        {
            if(list[i] == s) return static_cast<std::uint32_t>(i);
        }
        list.push_back(s);
        return static_cast<std::uint32_t>(list.size() - 1);
    }

    void place_args(const std::string& text, std::uint64_t& off, std::uint32_t& len)
    {
        if(text.size() <= 2)
        {
            off = 0;
            len = 0;
            return;
        }
        off = m_trace.args.size();
        len = static_cast<std::uint32_t>(text.size());
        m_trace.args.append(text);
    }

    loaded_trace_t m_trace;
};

// ---------------------------------------------------------------------------------------
// The fixtures
// ---------------------------------------------------------------------------------------

/** F-MIN: one cpu_op, aten::add on pid 10 tid 11, [100000, 105000] ns. */
[[nodiscard]] inline loaded_trace_t
f_min_trace()
{
    trace_assembler a;
    a.add_event({ .name   = "aten::add",
                  .cat    = "cpu_op",
                  .pid    = 10,
                  .tid    = 11,
                  .ts_ns  = 100'000,
                  .dur_ns = 5'000 });
    auto t           = a.take();
    t.schema_version = 1;
    t.diag.total     = 1;
    t.diag.x_events  = 1;
    return t;
}

/** F-GPU: one launch and one kernel, with a thread and a process name and one device. */
[[nodiscard]] inline loaded_trace_t
f_gpu_trace()
{
    trace_assembler a;
    a.add_event({ .name   = "aten::add",
                  .cat    = "cpu_op",
                  .pid    = 10,
                  .tid    = 11,
                  .ts_ns  = 100'000,
                  .dur_ns = 50'000,
                  .ext    = 1,
                  .args   = R"({"External id":1})" });
    a.add_event({ .name   = "cudaLaunchKernel",
                  .cat    = "cuda_runtime",
                  .pid    = 10,
                  .tid    = 11,
                  .ts_ns  = 110'000,
                  .dur_ns = 10'000,
                  .corr   = 7,
                  .ext    = 1,
                  .args   = R"({"correlation":7,"External id":1})" });
    a.add_event(
        { .name   = "vec_add",
          .cat    = "kernel",
          .pid    = 0,
          .tid    = 7,
          .ts_ns  = 130'000,
          .dur_ns = 20'000,
          .device = 0,
          .stream = 7,
          .corr   = 7,
          .ext    = 1,
          .args =
              R"({"device":0,"stream":7,"correlation":7,"External id":1,"grid":[4,1,1],"block":[64,2,1],"shared memory":128})" });
    auto t                     = a.take();
    t.schema_version           = 1;
    t.thread_names[{ 10, 11 }] = "main";
    t.process_names[10]        = "python3";
    t.device_names[0]          = "Fake GPU";
    t.device_json[0]           = R"({"id":0,"name":"Fake GPU","totalGlobalMem":1})";
    t.diag.total               = 5;
    t.diag.x_events            = 3;
    t.diag.meta_events         = 2;
    return t;
}

/** F-TABLE: two GPUs, two processes, kernels, copies, a stream wait and memory instants.
 */
[[nodiscard]] inline loaded_trace_t
f_table_trace()
{
    trace_assembler a;
    a.add_event({ .name   = "aten::mm",
                  .cat    = "cpu_op",
                  .pid    = 10,
                  .tid    = 11,
                  .ts_ns  = 100'000,
                  .dur_ns = 100'000,
                  .ext    = 1,
                  .args   = R"({"External id":1})" });
    a.add_event({ .name   = "cudaLaunchKernel",
                  .cat    = "cuda_runtime",
                  .pid    = 10,
                  .tid    = 11,
                  .ts_ns  = 110'000,
                  .dur_ns = 10'000,
                  .corr   = 1,
                  .ext    = 1,
                  .args   = R"({"correlation":1,"External id":1})" });
    a.add_event({ .name   = "aten::relu",
                  .cat    = "cpu_op",
                  .pid    = 10,
                  .tid    = 11,
                  .ts_ns  = 300'000,
                  .dur_ns = 10'000,
                  .ext    = 2,
                  .args   = R"({"External id":2})" });
    a.add_event({ .name   = "cudaLaunchKernel",
                  .cat    = "cuda_runtime",
                  .pid    = 10,
                  .tid    = 11,
                  .ts_ns  = 310'000,
                  .dur_ns = 2'000,
                  .corr   = 2,
                  .ext    = 2,
                  .args   = R"({"correlation":2,"External id":2})" });
    a.add_event({ .name   = "aten::add",
                  .cat    = "cpu_op",
                  .pid    = 10,
                  .tid    = 12,
                  .ts_ns  = 150'000,
                  .dur_ns = 10'000 });
    a.add_event({ .name   = "other_proc_op",
                  .cat    = "cpu_op",
                  .pid    = 20,
                  .tid    = 21,
                  .ts_ns  = 100'000,
                  .dur_ns = 10'000 });
    a.add_event(
        { .name   = "kA",
          .cat    = "kernel",
          .pid    = 0,
          .tid    = 7,
          .ts_ns  = 130'000,
          .dur_ns = 10'000,
          .device = 0,
          .stream = 7,
          .corr   = 1,
          .args =
              R"({"device":0,"stream":7,"correlation":1,"grid":[2,1,1],"block":[32,1,1],"shared memory":16})" });
    a.add_event(
        { .name   = "kB",
          .cat    = "kernel",
          .pid    = 0,
          .tid    = 7,
          .ts_ns  = 330'000,
          .dur_ns = 10'000,
          .device = 0,
          .stream = 7,
          .corr   = 2,
          .args =
              R"({"device":0,"stream":7,"correlation":2,"grid":[1,1,1],"block":[1,1,1]})" });
    a.add_event({ .name   = "kC",
                  .cat    = "kernel",
                  .pid    = 0,
                  .tid    = 3,
                  .ts_ns  = 150'000,
                  .dur_ns = 10'000,
                  .device = 1,
                  .stream = 3,
                  .args = R"({"device":1,"stream":3,"grid":[8,1,1],"block":[8,1,1]})" });
    a.add_event(
        { .name   = "Memcpy HtoD",
          .cat    = "gpu_memcpy",
          .pid    = 0,
          .tid    = 7,
          .ts_ns  = 200'000,
          .dur_ns = 10'000,
          .device = 0,
          .stream = 7,
          .args =
              R"({"device":0,"stream":7,"kind":"HtoD","bytes":4096,"src":"0x10","dst":"0x20"})" });
    a.add_event(
        { .name   = "Memcpy DtoH",
          .cat    = "gpu_memcpy",
          .pid    = 0,
          .tid    = 3,
          .ts_ns  = 220'000,
          .dur_ns = 10'000,
          .device = 1,
          .stream = 3,
          .args =
              R"({"device":1,"stream":3,"kind":"DtoH","bytes":512,"src":48,"dst":64})" });
    a.add_event(
        { .name   = "Stream Wait Event",
          .cat    = "cuda_sync",
          .pid    = 0,
          .tid    = -1,
          .ts_ns  = 240'000,
          .dur_ns = 5'000,
          .device = 0,
          .stream = -1,
          .args =
              R"({"device":0,"stream":-1,"wait_on_cuda_event_id":9,"wait_on_stream":7})" });
    a.add_event({ .name   = "kA",
                  .cat    = "kernel",
                  .pid    = 0,
                  .tid    = 7,
                  .ts_ns  = 400'000,
                  .dur_ns = 20'000,
                  .device = 0,
                  .stream = 7,
                  .args = R"({"device":0,"stream":7,"grid":[1,1,1],"block":[1,1,1]})" });
    a.add_memory(
        120'000,
        R"({"Total Reserved":8192,"Total Allocated":4096,"Bytes":4096,"Device Id":0,"Device Type":1,"Addr":1000})",
        { .device_type = 1,
          .device_id   = 0,
          .bytes       = 4096,
          .address     = 1000,
          .allocated   = 4096,
          .reserved    = 8192 });
    a.add_memory(
        320'000,
        R"({"Total Reserved":8192,"Total Allocated":0,"Bytes":-4096,"Device Id":0,"Device Type":1,"Addr":1000})",
        { .device_type = 1,
          .device_id   = 0,
          .bytes       = -4096,
          .address     = 1000,
          .allocated   = 0,
          .reserved    = 8192 });
    a.add_memory(
        340'000,
        R"({"Total Reserved":4096,"Total Allocated":512,"Bytes":512,"Device Id":1,"Device Type":1,"Addr":2000})",
        { .device_type = 1,
          .device_id   = 1,
          .bytes       = 512,
          .address     = 2000,
          .allocated   = 512,
          .reserved    = 4096 });
    auto t                     = a.take();
    t.schema_version           = 1;
    t.thread_names[{ 10, 11 }] = "main";
    t.process_names[10]        = "python3";
    t.device_names[0]          = "G0";
    t.device_names[1]          = "G1";
    t.device_json[0]           = R"({"id":0,"name":"G0"})";
    t.device_json[1]           = R"({"id":1,"name":"G1"})";
    t.diag.total               = 18;
    t.diag.x_events            = 13;
    t.diag.meta_events         = 2;
    t.diag.memory_events       = 3;
    return t;
}

// ---------------------------------------------------------------------------------------
// Variants and mutations (for the rows that need data a real file cannot hold)
// ---------------------------------------------------------------------------------------

/** A trace with no event at all (KTX-04). */
[[nodiscard]] inline loaded_trace_t
empty_trace()
{
    return {};
}

/** Event @p index names string id @p id (KSX-01: 9999). */
inline void
set_name_id(loaded_trace_t& t, std::size_t index, std::uint32_t id)
{
    t.events.at(index).name_id = id;
}

/** Event @p index has category index @p id (KSX-02: 9999). */
inline void
set_cat_id(loaded_trace_t& t, std::size_t index, std::uint32_t id)
{
    t.events.at(index).cat_id = id;
}

/** KSX-03: one class fewer than categories. */
inline void
drop_last_cat_class(loaded_trace_t& t)
{
    t.cat_classes.pop_back();
}

/** KSX-03: one class more than categories. */
inline void
add_extra_cat_class(loaded_trace_t& t)
{
    t.cat_classes.push_back({});
}

inline void
set_event_time(loaded_trace_t& t,
               std::size_t     index,
               std::int64_t    ts_ns,
               std::int64_t    dur_ns)
{
    t.events.at(index).ts_ns  = ts_ns;
    t.events.at(index).dur_ns = dur_ns;
}

/** KSX-04: a base time that does not fit in an int64 (UINT64_MAX - 5) and a duration of
 * 100. */
inline void
overflow_base_time(loaded_trace_t& t)
{
    t.base_time_ns        = std::numeric_limits<std::uint64_t>::max() - 5;
    t.events.at(0).dur_ns = 100;
}

/** KSX-04: a time at the top of the int64 range, so that ts + dur has no room. */
inline void
overflow_event_time(loaded_trace_t& t)
{
    set_event_time(t, 0, std::numeric_limits<std::int64_t>::max() - 5, 100);
}

/** KSX-05: every memory sample carries these totals (negative: below the sentinel). */
inline void
set_memory_totals(loaded_trace_t& t, std::int64_t allocated, std::int64_t reserved)
{
    for(auto& m : t.memory)
    {
        m.allocated = allocated;
        m.reserved  = reserved;
    }
}

/** KSX-06: device = INT32_MAX, pid = INT32_MIN, tid = -1 on event @p index. */
inline void
set_extreme_ids(loaded_trace_t& t, std::size_t index)
{
    auto& e  = t.events.at(index);
    e.device = std::numeric_limits<std::int32_t>::max();
    e.pid    = std::numeric_limits<std::int32_t>::min();
    e.tid    = -1;
}

/** KSX-07: @p count cpu_op events at the same @p ts_ns, in file order (the event index is
 *  the identity of an event). */
[[nodiscard]] inline loaded_trace_t
tied_cpu_ops(std::size_t count, std::int64_t ts_ns)
{
    trace_assembler a;
    for(std::size_t i = 0; i < count; ++i)
    {
        a.add_event({ .name   = "op",
                      .cat    = "cpu_op",
                      .pid    = 10,
                      .tid    = 11,
                      .ts_ns  = ts_ns,
                      .dur_ns = 1 });
    }
    auto t           = a.take();
    t.schema_version = 1;
    t.diag.total     = count;
    t.diag.x_events  = count;
    return t;
}

/** KSX-08: flow ends (an s and an f) on a lane that holds no event, ids that match no
 *  event. */
inline void
add_flows_without_events(loaded_trace_t& t)
{
    t.flows.push_back({ 's', 900, 1'000, 99, 99, "fwdbwd", 0, 0 });
    t.flows.push_back({ 'f', 900, 2'000, 99, 98, "fwdbwd", 0, 0 });
}

/** KEX-02: event @p index carries @p text as its args, as stored (not JSON on purpose).
 */
inline void
set_event_args(loaded_trace_t& t, std::size_t index, const std::string& text)
{
    auto& e    = t.events.at(index);
    e.args_off = t.args.size();
    e.args_len = static_cast<std::uint32_t>(text.size());
    t.args.append(text);
}

/** KBX-01: F-TABLE plus a cpu_op row [0, 20] ns on pid 10 tid 11. */
[[nodiscard]] inline loaded_trace_t
f_table_with_straddling_row()
{
    auto    t = f_table_trace();
    event_t e{};
    e.name_id = static_cast<std::uint32_t>(t.names.size());
    t.names.push_back("straddle");
    e.cat_id = 0;  // cpu_op
    e.pid    = 10;
    e.tid    = 11;
    e.ts_ns  = 0;
    e.dur_ns = 20;
    t.events.push_back(e);
    ++t.diag.x_events;
    ++t.diag.total;
    return t;
}

// ---------------------------------------------------------------------------------------
// Equality helpers
//
// diff_loaded_trace and diff_store return an empty string when every field is equal, and
// otherwise the path and the two values of the first field that differs, for example
// "events[3].dur_ns: 5000 != 5001". Every field is compared except these, which are
// wall-clock timings of the run that made the object:
//   load_diag_t::gunzip_ms, load_diag_t::parse_ms (in loaded_trace_t::diag and
//   pytorch_store_t::diag), pytorch_store_t::parse_ms, pytorch_store_t::derive_ms.
// ---------------------------------------------------------------------------------------

namespace detail
{
template <class T>
std::string
show(const T& v)
{
    std::ostringstream os;
    if constexpr(std::is_enum_v<T>)
    {
        os << static_cast<long long>(v);
    }
    else if constexpr(std::is_same_v<T, char>)
    {
        os << '\'' << v << "' (" << static_cast<int>(v) << ')';
    }
    else if constexpr(std::is_same_v<T, std::string> ||
                      std::is_same_v<T, std::string_view>)
    {
        os << '"' << std::string_view{ v }.substr(0, 80) << '"';
        if(std::string_view{ v }.size() > 80) os << "... (" << v.size() << " bytes)";
    }
    else if constexpr(std::is_same_v<T, bool>)
    {
        os << (v ? "true" : "false");
    }
    else
    {
        os << v;
    }
    return os.str();
}

template <class T>
std::string
show(const std::optional<T>& v)
{
    return v ? show(*v) : std::string{ "nullopt" };
}

class first_diff_t
{
public:
    [[nodiscard]] bool               found() const { return !m_text.empty(); }
    [[nodiscard]] const std::string& text() const { return m_text; }

    template <class T>
    void eq(const std::string& path, const T& a, const T& b)
    {
        if(found() || a == b) return;
        m_text = path + ": " + show(a) + " != " + show(b);
    }

    void size(const std::string& path, std::size_t a, std::size_t b)
    {
        eq(path + ".size()", a, b);
    }

private:
    std::string m_text;
};

inline std::string
at(const std::string& base, std::size_t i)
{
    return base + "[" + std::to_string(i) + "]";
}

inline std::string
at(const std::string& base, const std::string& member)
{
    return base + "." + member;
}

template <class T, class Fn>
void
each(first_diff_t&         d,
     const std::string&    path,
     const std::vector<T>& a,
     const std::vector<T>& b,
     Fn                    compare)
{
    d.size(path, a.size(), b.size());
    for(std::size_t i = 0; i < a.size() && !d.found(); ++i)
    {
        compare(d, at(path, i), a[i], b[i]);
    }
}

inline std::string
key_text(const std::pair<std::int64_t, std::int64_t>& k)
{
    return std::to_string(k.first) + "," + std::to_string(k.second);
}

inline std::string
key_text(const std::int64_t& k)
{
    return std::to_string(k);
}

template <class K, class V>
void
map_eq(first_diff_t&         d,
       const std::string&    path,
       const std::map<K, V>& a,
       const std::map<K, V>& b)
{
    d.size(path, a.size(), b.size());
    auto ia = a.begin();
    auto ib = b.begin();
    for(; ia != a.end() && ib != b.end() && !d.found(); ++ia, ++ib)
    {
        d.eq(path + " key", key_text(ia->first), key_text(ib->first));
        d.eq(path + "[" + key_text(ia->first) + "]", ia->second, ib->second);
    }
}

inline void
class_eq(first_diff_t&           d,
         const std::string&      p,
         const category_class_t& a,
         const category_class_t& b)
{
    d.eq(at(p, "gpu"), a.gpu, b.gpu);
    d.eq(at(p, "launch_site"), a.launch_site, b.launch_site);
    d.eq(at(p, "event_type"), a.event_type, b.event_type);
    d.eq(at(p, "named_event"), a.named_event, b.named_event);
    d.eq(at(p, "named_type"), a.named_type, b.named_type);
}

inline void
event_eq(first_diff_t& d, const std::string& p, const event_t& a, const event_t& b)
{
    d.eq(at(p, "name_id"), a.name_id, b.name_id);
    d.eq(at(p, "cat_id"), a.cat_id, b.cat_id);
    d.eq(at(p, "pid"), a.pid, b.pid);
    d.eq(at(p, "tid"), a.tid, b.tid);
    d.eq(at(p, "stream"), a.stream, b.stream);
    d.eq(at(p, "device"), a.device, b.device);
    d.eq(at(p, "ts_ns"), a.ts_ns, b.ts_ns);
    d.eq(at(p, "dur_ns"), a.dur_ns, b.dur_ns);
    d.eq(at(p, "corr"), a.corr, b.corr);
    d.eq(at(p, "ext"), a.ext, b.ext);
    d.eq(at(p, "args_off"), a.args_off, b.args_off);
    d.eq(at(p, "args_len"), a.args_len, b.args_len);
    d.eq(at(p, "phase"), a.phase, b.phase);
}

inline void
memory_eq(first_diff_t&          d,
          const std::string&     p,
          const memory_sample_t& a,
          const memory_sample_t& b)
{
    d.eq(at(p, "event"), a.event, b.event);
    d.eq(at(p, "device_type"), a.device_type, b.device_type);
    d.eq(at(p, "device_id"), a.device_id, b.device_id);
    d.eq(at(p, "bytes"), a.bytes, b.bytes);
    d.eq(at(p, "address"), a.address, b.address);
    d.eq(at(p, "allocated"), a.allocated, b.allocated);
    d.eq(at(p, "reserved"), a.reserved, b.reserved);
}

inline void
diag_eq(first_diff_t&               d,
        const std::string&          p,
        const pytorch::load_diag_t& a,
        const pytorch::load_diag_t& b)
{
    d.eq(at(p, "total"), a.total, b.total);
    d.eq(at(p, "x_events"), a.x_events, b.x_events);
    d.eq(at(p, "flow_s"), a.flow_s, b.flow_s);
    d.eq(at(p, "flow_f"), a.flow_f, b.flow_f);
    d.eq(at(p, "flow_unbound"), a.flow_unbound, b.flow_unbound);
    d.eq(at(p, "meta_events"), a.meta_events, b.meta_events);
    d.eq(at(p, "memory_events"), a.memory_events, b.memory_events);
    d.eq(at(p, "other_events"), a.other_events, b.other_events);
    d.eq(at(p, "bad_events"), a.bad_events, b.bad_events);
    d.eq(at(p, "clamped_events"), a.clamped_events, b.clamped_events);
    // gunzip_ms and parse_ms are timings and are not compared
}
}  // namespace detail

[[nodiscard]] inline std::string
diff_loaded_trace(const loaded_trace_t& a, const loaded_trace_t& b)
{
    using namespace detail;
    first_diff_t d;
    d.eq("base_time_ns", a.base_time_ns, b.base_time_ns);
    d.eq("schema_version", a.schema_version, b.schema_version);
    each(d,
         "names",
         a.names,
         b.names,
         [](first_diff_t&      f,
            const std::string& p,
            const std::string& x,
            const std::string& y) { f.eq(p, x, y); });
    each(d,
         "cats",
         a.cats,
         b.cats,
         [](first_diff_t&      f,
            const std::string& p,
            const std::string& x,
            const std::string& y) { f.eq(p, x, y); });
    each(d, "cat_classes", a.cat_classes, b.cat_classes, class_eq);
    each(d, "events", a.events, b.events, event_eq);
    each(d, "memory", a.memory, b.memory, memory_eq);
    each(d,
         "markers",
         a.markers,
         b.markers,
         [](first_diff_t&            f,
            const std::string&       p,
            const pytorch::marker_t& x,
            const pytorch::marker_t& y) {
             f.eq(at(p, "ts_ns"), x.ts_ns, y.ts_ns);
             f.eq(at(p, "pid"), x.pid, y.pid);
             f.eq(at(p, "tid"), x.tid, y.tid);
             f.eq(at(p, "name"), x.name, y.name);
             f.eq(at(p, "args_off"), x.args_off, y.args_off);
             f.eq(at(p, "args_len"), x.args_len, y.args_len);
         });
    each(d,
         "flows",
         a.flows,
         b.flows,
         [](first_diff_t&          f,
            const std::string&     p,
            const pytorch::flow_t& x,
            const pytorch::flow_t& y) {
             f.eq(at(p, "phase"), x.phase, y.phase);
             f.eq(at(p, "id"), x.id, y.id);
             f.eq(at(p, "ts_ns"), x.ts_ns, y.ts_ns);
             f.eq(at(p, "pid"), x.pid, y.pid);
             f.eq(at(p, "tid"), x.tid, y.tid);
             f.eq(at(p, "category"), x.category, y.category);
             f.eq(at(p, "args_off"), x.args_off, y.args_off);
             f.eq(at(p, "args_len"), x.args_len, y.args_len);
         });
    d.eq("trace_info", a.trace_info, b.trace_info);
    d.eq("args", a.args, b.args);
    d.eq("link_by_correlation", a.link_by_correlation, b.link_by_correlation);
    map_eq(d, "thread_names", a.thread_names, b.thread_names);
    map_eq(d, "process_names", a.process_names, b.process_names);
    map_eq(d, "process_sort", a.process_sort, b.process_sort);
    map_eq(d, "thread_sort", a.thread_sort, b.thread_sort);
    map_eq(d, "device_names", a.device_names, b.device_names);
    map_eq(d, "device_json", a.device_json, b.device_json);
    map_eq(d, "lane_names", a.lane_names, b.lane_names);
    d.eq("host_name", a.host_name, b.host_name);
    d.eq("gzip", a.gzip, b.gzip);
    diag_eq(d, "diag", a.diag, b.diag);
    return d.text();
}

[[nodiscard]] inline std::string
diff_store(const pytorch_store_t& a, const pytorch_store_t& b)
{
    using namespace detail;
    first_diff_t d;
    each(d,
         "tracks",
         a.tracks,
         b.tracks,
         [](first_diff_t&                 f,
            const std::string&            p,
            const pytorch::store_track_t& x,
            const pytorch::store_track_t& y) {
             f.eq(at(p, "id"), x.id, y.id);
             f.eq(at(p, "name"), x.name, y.name);
             f.eq(at(p, "category"), x.category, y.category);
             f.eq(at(p, "pid"), x.pid, y.pid);
             f.eq(at(p, "tid"), x.tid, y.tid);
             f.eq(at(p, "agent_id"), x.agent_id, y.agent_id);
             f.eq(at(p, "stream_id"), x.stream_id, y.stream_id);
             f.eq(at(p, "start_ts"), x.start_ts, y.start_ts);
             f.eq(at(p, "end_ts"), x.end_ts, y.end_ts);
             each(f,
                  at(p, "rows"),
                  x.rows,
                  y.rows,
                  [](first_diff_t&               g,
                     const std::string&          q,
                     const pytorch::store_row_t& r,
                     const pytorch::store_row_t& s) {
                      g.eq(at(q, "start"), r.start, s.start);
                      g.eq(at(q, "end"), r.end, s.end);
                      g.eq(at(q, "name_id"), r.name_id, s.name_id);
                      g.eq(at(q, "type"), r.type, s.type);
                      g.eq(at(q, "event"), r.event, s.event);
                  });
         });
    each(d, "events", a.events, b.events, event_eq);
    each(d, "memory", a.memory, b.memory, memory_eq);
    each(d,
         "flows",
         a.flows,
         b.flows,
         [](first_diff_t&                f,
            const std::string&           p,
            const pytorch::bound_flow_t& x,
            const pytorch::bound_flow_t& y) {
             f.eq(at(p, "event"), x.event, y.event);
             f.eq(at(p, "phase"), x.phase, y.phase);
             f.eq(at(p, "id"), x.id, y.id);
             f.eq(at(p, "category"), x.category, y.category);
             f.eq(at(p, "args_off"), x.args_off, y.args_off);
             f.eq(at(p, "args_len"), x.args_len, y.args_len);
         });
    each(d, "cat_classes", a.cat_classes, b.cat_classes, class_eq);
    d.eq("cpu_agent_id", a.cpu_agent_id, b.cpu_agent_id);
    d.eq("args", a.args, b.args);
    each(d,
         "names",
         a.names,
         b.names,
         [](first_diff_t&      f,
            const std::string& p,
            const std::string& x,
            const std::string& y) { f.eq(p, x, y); });
    each(d,
         "cats",
         a.cats,
         b.cats,
         [](first_diff_t&      f,
            const std::string& p,
            const std::string& x,
            const std::string& y) { f.eq(p, x, y); });
    map_eq(d, "thread_names", a.thread_names, b.thread_names);
    map_eq(d, "process_names", a.process_names, b.process_names);
    map_eq(d, "process_sort", a.process_sort, b.process_sort);
    map_eq(d, "thread_sort", a.thread_sort, b.thread_sort);
    d.eq("busiest_pid", a.busiest_pid, b.busiest_pid);
    d.eq("trace_info", a.trace_info, b.trace_info);
    map_eq(d, "device_names", a.device_names, b.device_names);
    map_eq(d, "device_json", a.device_json, b.device_json);
    d.eq("host_name", a.host_name, b.host_name);
    diag_eq(d, "diag", a.diag, b.diag);
    // parse_ms and derive_ms are timings and are not compared
    return d.text();
}

/** EXPECT_TRUE(traces_equal(a, b)) names the first differing field. */
[[nodiscard]] inline ::testing::AssertionResult
traces_equal(const loaded_trace_t& expected, const loaded_trace_t& actual)
{
    const auto diff = diff_loaded_trace(expected, actual);
    if(diff.empty()) return ::testing::AssertionSuccess();
    return ::testing::AssertionFailure()
           << "loaded_trace_t differs at " << diff << " (expected != actual)";
}

[[nodiscard]] inline ::testing::AssertionResult
stores_equal(const pytorch_store_t& expected, const pytorch_store_t& actual)
{
    const auto diff = diff_store(expected, actual);
    if(diff.empty()) return ::testing::AssertionSuccess();
    return ::testing::AssertionFailure()
           << "pytorch_store_t differs at " << diff << " (expected != actual)";
}

}  // namespace profiler_hub::test
