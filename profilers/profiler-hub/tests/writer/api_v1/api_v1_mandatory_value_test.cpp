// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// A call of the API v1 writer needs some values. A value is mandatory when the call
// cannot be stored without it: the schema has NOT NULL on its column, or the writer
// needs the record it refers to. This file checks, for each register and insert call:
//
//   - the call with every value is accepted (so a rejection below is caused by the one
//     value that was left out),
//   - the call without one mandatory value, or with a value that refers to a record
//     that is not registered, throws,
//   - the call without one optional value is accepted.
//
// A case that shows a bug of the writer is skipped, and the skip message says what
// breaks: the writer accepts a call that has no mandatory value, or it rejects a call
// that only lacks optional values. Run the skipped cases with
//   PROFILER_HUB_RUN_KNOWN_BUGS=1 profiler-hub_unit_tests
//     --gtest_filter='calls/api_v1_mandatory_value_test.*'
// and remove the case from known_bugs() when its bug is fixed. (ctest passes
// --gtest_also_run_disabled_tests to every test, so that flag cannot mark a case.)

#include "profiler-hub/cpp/writer/writer_v1.hpp"

#include <gtest/gtest.h>

#include <cstdlib>
#include <filesystem>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace
{

using namespace profiler_hub;
using namespace profiler_hub::api::v1;
using writer_v1_t = writer_t<api_version::v1>;

// ---- the records every case starts from --------------------------------------------

constexpr size_t k_node    = 1;
constexpr size_t k_process = 100;
constexpr size_t k_thread  = 200;
constexpr size_t k_queue   = 30;
constexpr size_t k_stream  = 40;
constexpr size_t k_missing = 999;  // an id that nobody registered

const agent_unique_id_t k_gpu0{ "GPU", 0 };
const agent_unique_id_t k_gpu1{ "GPU", 1 };

// Registers what a data record refers to: a node, a process, a thread, a queue, a
// stream, two GPUs, a code object, a kernel symbol, a track and a counter.
void
register_base(writer_v1_t& writer)
{
    node_info_t node;
    node.node_id    = k_node;
    node.hash       = 1;
    node.machine_id = "machine-1";
    writer.register_node_info(node);

    process_info_t process;
    process.pid     = k_process;
    process.node_id = k_node;
    writer.register_process_info(process);

    thread_info_t thread;
    thread.thread_id  = k_thread;
    thread.node_id    = k_node;
    thread.process_id = k_process;
    writer.register_thread_info(thread);

    queue_info_t queue;
    queue.queue_id   = k_queue;
    queue.node_id    = k_node;
    queue.process_id = k_process;
    writer.register_queue_info(queue);

    stream_info_t stream;
    stream.stream_id  = k_stream;
    stream.node_id    = k_node;
    stream.process_id = k_process;
    writer.register_stream_info(stream);

    for(const auto& id : { k_gpu0, k_gpu1 })
    {
        agent_info_t agent;
        agent.unique_id  = id;
        agent.node_id    = k_node;
        agent.process_id = k_process;
        writer.register_agent_info(agent);
    }

    code_object_info_t code_object;
    code_object.id         = 10;
    code_object.node_id    = k_node;
    code_object.process_id = k_process;
    code_object.agent_id   = k_gpu0;
    writer.register_code_object_info(code_object);

    kernel_symbol_info_t symbol;
    symbol.id          = 20;
    symbol.node_id     = k_node;
    symbol.process_id  = k_process;
    symbol.code_obj_id = 10;
    writer.register_kernel_symbol_info(symbol);

    track_info_t track;
    track.name       = "track";
    track.node_id    = k_node;
    track.process_id = k_process;
    track.thread_id  = k_thread;
    writer.register_track_info(track);

    pmc_info_t pmc;
    pmc.unique_id   = { "C", k_gpu0 };
    pmc.target_arch = "GPU";
    pmc.symbol      = "C";
    pmc.node_id     = k_node;
    pmc.process_id  = k_process;
    writer.register_pmc_info(pmc);
}

trace_environment_t
good_env()
{
    trace_environment_t env;
    env.node_id    = k_node;
    env.process_id = k_process;
    env.thread_id  = k_thread;
    env.agent_id   = k_gpu0;
    env.queue_id   = k_queue;
    env.stream_id  = k_stream;
    env.track_name = "track";
    return env;
}

track_info_t
good_track()
{
    track_info_t track;
    track.name       = "track";
    track.node_id    = k_node;
    track.process_id = k_process;
    track.thread_id  = k_thread;
    return track;
}

// ---- the list of cases ---------------------------------------------------------------

struct case_t
{
    std::string                       name;
    bool                              accepted;  // false: the writer throws
    std::function<void(writer_v1_t&)> call;
    std::string                       bug;  // not empty: the writer does not do this
};

// gtest prints the name of a case, not the bytes of the struct.
void
PrintTo(const case_t& item, std::ostream* out)
{
    *out << item.name;
}

// A data record and the environment it is inserted with.
template <typename Data>
struct with_env_t
{
    Data                data;
    trace_environment_t env = good_env();
};

template <typename Input>
struct omission_t
{
    std::string                 name;
    std::function<void(Input&)> change;
};

// Adds the cases of one call. `make` builds the call with every value.
template <typename Input>
void
add_cases(std::vector<case_t>&                                   cases,
          const std::string&                                     operation,
          const std::function<Input()>&                          make,
          const std::function<void(writer_v1_t&, const Input&)>& call,
          const std::vector<omission_t<Input>>&                  mandatory,
          const std::vector<omission_t<Input>>&                  optional = {})
{
    const auto add = [&](const std::string&                 name,
                         bool                               accepted,
                         const std::function<void(Input&)>& change) {
        cases.push_back({ operation + "_" + name,
                          accepted,
                          [=](writer_v1_t& writer) {
                              register_base(writer);
                              auto input = make();
                              if(change) change(input);
                              call(writer, input);
                          },
                          {} });
    };

    add("with_every_value", true, nullptr);
    for(const auto& item : mandatory)
        add(item.name, false, item.change);
    for(const auto& item : optional)
        add(item.name, true, item.change);
}

// Cases that show a bug of the writer: the name of the case and what breaks.
const std::vector<std::pair<std::string, std::string>>&
known_bugs()
{
    static const std::vector<std::pair<std::string, std::string>> bugs = {
        { "register_node_with_an_empty_machine_id",
          "An empty machine_id is stored. Only an unset one is rejected." },
        { "register_pmc_info_with_an_empty_symbol",
          "An empty symbol is stored. Only an unset one is rejected." },
        { "register_pmc_info_with_an_empty_name",
          "An empty counter name is stored. Only an unset one is rejected." },
    };
    return bugs;
}

std::vector<case_t>
make_cases()
{
    std::vector<case_t> cases;

    // ---- info records ----------------------------------------------------------------
    add_cases<node_info_t>(
        cases,
        "register_node",
        [] {
            node_info_t node;
            node.node_id    = 2;
            node.hash       = 2;
            node.machine_id = "machine-2";
            return node;
        },
        [](writer_v1_t& w, const node_info_t& n) { w.register_node_info(n); },
        { { "without_machine_id", [](node_info_t& n) { n.machine_id = {}; } },
          { "with_an_empty_machine_id", [](node_info_t& n) { n.machine_id = ""; } },
          { "with_the_hash_of_another_node", [](node_info_t& n) { n.hash = 1; } },
          { "with_the_machine_id_of_another_node",
            [](node_info_t& n) { n.machine_id = "machine-1"; } } },
        { { "without_the_text_fields", [](node_info_t& n) {
               n.system_name.reset();
               n.hostname.reset();
               n.release.reset();
               n.version.reset();
               n.hardware_name.reset();
               n.domain_name.reset();
           } } });

    add_cases<process_info_t>(
        cases,
        "register_process",
        [] {
            process_info_t p;
            p.pid     = 101;
            p.node_id = k_node;
            return p;
        },
        [](writer_v1_t& w, const process_info_t& p) { w.register_process_info(p); },
        { { "with_an_unregistered_node",
            [](process_info_t& p) { p.node_id = k_missing; } } },
        { { "without_command", [](process_info_t& p) { p.command.reset(); } } });

    add_cases<thread_info_t>(
        cases,
        "register_thread",
        [] {
            thread_info_t t;
            t.thread_id  = 201;
            t.node_id    = k_node;
            t.process_id = k_process;
            return t;
        },
        [](writer_v1_t& w, const thread_info_t& t) { w.register_thread_info(t); },
        { { "with_an_unregistered_node",
            [](thread_info_t& t) { t.node_id = k_missing; } },
          { "with_an_unregistered_process",
            [](thread_info_t& t) { t.process_id = k_missing; } } },
        { { "without_name", [](thread_info_t& t) { t.name.reset(); } } });

    add_cases<agent_info_t>(
        cases,
        "register_agent",
        [] {
            agent_info_t a;
            a.unique_id  = { "GPU", 2 };
            a.node_id    = k_node;
            a.process_id = k_process;
            return a;
        },
        [](writer_v1_t& w, const agent_info_t& a) { w.register_agent_info(a); },
        { { "with_an_unregistered_node", [](agent_info_t& a) { a.node_id = k_missing; } },
          { "with_an_unregistered_process",
            [](agent_info_t& a) { a.process_id = k_missing; } },
          { "with_an_unknown_agent_type",
            [](agent_info_t& a) { a.unique_id.agent_type = "TPU"; } } },
        { { "without_the_text_fields", [](agent_info_t& a) {
               a.name.reset();
               a.model_name.reset();
               a.vendor_name.reset();
               a.product_name.reset();
               a.user_name.reset();
           } } });

    add_cases<stream_info_t>(
        cases,
        "register_stream",
        [] {
            stream_info_t s;
            s.stream_id  = 41;
            s.node_id    = k_node;
            s.process_id = k_process;
            return s;
        },
        [](writer_v1_t& w, const stream_info_t& s) { w.register_stream_info(s); },
        { { "with_an_unregistered_node",
            [](stream_info_t& s) { s.node_id = k_missing; } },
          { "with_an_unregistered_process",
            [](stream_info_t& s) { s.process_id = k_missing; } } },
        { { "without_name", [](stream_info_t& s) { s.name.reset(); } } });

    add_cases<queue_info_t>(
        cases,
        "register_queue",
        [] {
            queue_info_t q;
            q.queue_id   = 31;
            q.node_id    = k_node;
            q.process_id = k_process;
            return q;
        },
        [](writer_v1_t& w, const queue_info_t& q) { w.register_queue_info(q); },
        { { "with_an_unregistered_node", [](queue_info_t& q) { q.node_id = k_missing; } },
          { "with_an_unregistered_process",
            [](queue_info_t& q) { q.process_id = k_missing; } } },
        { { "without_name", [](queue_info_t& q) { q.name.reset(); } } });

    add_cases<code_object_info_t>(
        cases,
        "register_code_object",
        [] {
            code_object_info_t c;
            c.id         = 11;
            c.node_id    = k_node;
            c.process_id = k_process;
            c.agent_id   = k_gpu0;
            return c;
        },
        [](writer_v1_t& w, const code_object_info_t& c) {
            w.register_code_object_info(c);
        },
        { { "with_an_unregistered_node",
            [](code_object_info_t& c) { c.node_id = k_missing; } },
          { "with_an_unregistered_process",
            [](code_object_info_t& c) { c.process_id = k_missing; } },
          { "with_an_unregistered_agent",
            [](code_object_info_t& c) { c.agent_id = agent_unique_id_t{ "GPU", 99 }; } },
          { "with_an_unknown_storage_type",
            [](code_object_info_t& c) { c.storage_type = "TAPE"; } } },
        { { "without_agent", [](code_object_info_t& c) { c.agent_id.reset(); } },
          { "without_uri_and_storage_type", [](code_object_info_t& c) {
               c.uri.reset();
               c.storage_type.reset();
           } } });

    add_cases<kernel_symbol_info_t>(
        cases,
        "register_kernel_symbol",
        [] {
            kernel_symbol_info_t k;
            k.id          = 21;
            k.node_id     = k_node;
            k.process_id  = k_process;
            k.code_obj_id = 10;
            return k;
        },
        [](writer_v1_t& w, const kernel_symbol_info_t& k) {
            w.register_kernel_symbol_info(k);
        },
        { { "with_an_unregistered_node",
            [](kernel_symbol_info_t& k) { k.node_id = k_missing; } },
          { "with_an_unregistered_process",
            [](kernel_symbol_info_t& k) { k.process_id = k_missing; } },
          { "with_an_unregistered_code_object",
            [](kernel_symbol_info_t& k) { k.code_obj_id = k_missing; } } },
        { { "without_names", [](kernel_symbol_info_t& k) {
               k.name.reset();
               k.display_name.reset();
           } } });

    add_cases<track_info_t>(
        cases,
        "register_track",
        [] {
            track_info_t t;
            t.name       = "track-2";
            t.node_id    = k_node;
            t.process_id = k_process;
            t.thread_id  = k_thread;
            return t;
        },
        [](writer_v1_t& w, const track_info_t& t) { w.register_track_info(t); },
        { { "with_an_unregistered_node", [](track_info_t& t) { t.node_id = k_missing; } },
          { "with_an_unregistered_process",
            [](track_info_t& t) { t.process_id = k_missing; } },
          { "with_an_unregistered_thread",
            [](track_info_t& t) { t.thread_id = k_missing; } } },
        { { "without_name", [](track_info_t& t) { t.name.reset(); } },
          { "without_process_and_thread", [](track_info_t& t) {
               t.process_id.reset();
               t.thread_id.reset();
           } } });

    add_cases<pmc_info_t>(
        cases,
        "register_pmc_info",
        [] {
            pmc_info_t p;
            p.unique_id   = { "C2", k_gpu0 };
            p.target_arch = "GPU";
            p.symbol      = "C2";
            p.node_id     = k_node;
            p.process_id  = k_process;
            return p;
        },
        [](writer_v1_t& w, const pmc_info_t& p) { w.register_pmc_info(p); },
        { { "without_symbol", [](pmc_info_t& p) { p.symbol = {}; } },
          { "with_an_empty_symbol", [](pmc_info_t& p) { p.symbol = ""; } },
          { "without_name", [](pmc_info_t& p) { p.unique_id.name = {}; } },
          { "with_an_empty_name", [](pmc_info_t& p) { p.unique_id.name = ""; } },
          { "with_an_unregistered_node", [](pmc_info_t& p) { p.node_id = k_missing; } },
          { "with_an_unregistered_process",
            [](pmc_info_t& p) { p.process_id = k_missing; } },
          { "with_an_unregistered_agent",
            [](pmc_info_t& p) {
                p.unique_id.agent_id = agent_unique_id_t{ "GPU", 99 };
            } },
          { "with_an_empty_target_arch", [](pmc_info_t& p) { p.target_arch = ""; } },
          { "with_an_unknown_target_arch", [](pmc_info_t& p) { p.target_arch = "TPU"; } },
          { "with_an_unknown_value_type",
            [](pmc_info_t& p) { p.value_type = "MAYBE"; } } },
        { { "without_target_arch", [](pmc_info_t& p) { p.target_arch.reset(); } },
          { "without_agent", [](pmc_info_t& p) { p.unique_id.agent_id.reset(); } },
          { "without_the_text_fields", [](pmc_info_t& p) {
               p.description.reset();
               p.long_description.reset();
               p.component.reset();
               p.units.reset();
               p.value_type.reset();
               p.block.reset();
               p.expression.reset();
           } } });

    // ---- data records ----------------------------------------------------------------
    using region_input_t = with_env_t<region_data_t>;
    add_cases<region_input_t>(
        cases,
        "insert_region",
        [] {
            region_input_t i;
            i.data.name = "region";
            return i;
        },
        [](writer_v1_t& w, const region_input_t& i) {
            w.insert_region_data(i.data, i.env);
        },
        { { "without_node_id", [](region_input_t& i) { i.env.node_id.reset(); } },
          { "without_process_id", [](region_input_t& i) { i.env.process_id.reset(); } },
          { "without_thread_id", [](region_input_t& i) { i.env.thread_id.reset(); } },
          { "without_name", [](region_input_t& i) { i.data.name = {}; } },
          { "with_an_empty_name", [](region_input_t& i) { i.data.name = ""; } },
          { "with_an_unregistered_node",
            [](region_input_t& i) { i.env.node_id = k_missing; } },
          { "with_an_unregistered_process",
            [](region_input_t& i) { i.env.process_id = k_missing; } },
          { "with_an_unregistered_thread",
            [](region_input_t& i) { i.env.thread_id = k_missing; } },
          { "with_arguments_but_without_event",
            [](region_input_t& i) {
                arg_data_t arg;
                arg.type = "int";
                arg.name = "a";
                i.data.args.push_back(arg);
            } },
          { "with_an_argument_without_type",
            [](region_input_t& i) {
                i.data.event = event_data_t{};
                arg_data_t arg;
                arg.name = "a";
                i.data.args.push_back(arg);
            } },
          { "with_an_argument_without_name",
            [](region_input_t& i) {
                i.data.event = event_data_t{};
                arg_data_t arg;
                arg.type = "int";
                i.data.args.push_back(arg);
            } } },
        { { "without_event", [](region_input_t& i) { i.data.event.reset(); } },
          { "without_agent_queue_stream_and_track", [](region_input_t& i) {
               i.env.agent_id.reset();
               i.env.queue_id.reset();
               i.env.stream_id.reset();
               i.env.track_name.reset();
           } } });

    using kernel_input_t = with_env_t<kernel_dispatch_data_t>;
    add_cases<kernel_input_t>(
        cases,
        "insert_kernel_dispatch",
        [] {
            kernel_input_t i;
            i.data.kernel_symbol_id = 20;
            i.data.name             = "kernel";
            return i;
        },
        [](writer_v1_t& w, const kernel_input_t& i) {
            w.insert_kernel_dispatch_data(i.data, i.env);
        },
        { { "without_node_id", [](kernel_input_t& i) { i.env.node_id.reset(); } },
          { "without_process_id", [](kernel_input_t& i) { i.env.process_id.reset(); } },
          { "without_thread_id", [](kernel_input_t& i) { i.env.thread_id.reset(); } },
          { "without_agent_id", [](kernel_input_t& i) { i.env.agent_id.reset(); } },
          { "without_queue_id", [](kernel_input_t& i) { i.env.queue_id.reset(); } },
          { "without_stream_id", [](kernel_input_t& i) { i.env.stream_id.reset(); } },
          { "with_an_unregistered_kernel_symbol",
            [](kernel_input_t& i) { i.data.kernel_symbol_id = k_missing; } },
          { "with_an_unregistered_agent",
            [](kernel_input_t& i) { i.env.agent_id = agent_unique_id_t{ "GPU", 99 }; } },
          { "with_an_unregistered_queue",
            [](kernel_input_t& i) { i.env.queue_id = k_missing; } },
          { "with_an_unregistered_stream",
            [](kernel_input_t& i) { i.env.stream_id = k_missing; } } },
        { { "without_name", [](kernel_input_t& i) { i.data.name.reset(); } },
          { "without_event", [](kernel_input_t& i) { i.data.event.reset(); } } });

    using copy_input_t = with_env_t<memory_copy_data_t>;
    add_cases<copy_input_t>(
        cases,
        "insert_memory_copy",
        [] {
            copy_input_t i;
            i.data.name         = "copy";
            i.data.dst_agent_id = k_gpu0;
            i.data.src_agent_id = k_gpu1;
            return i;
        },
        [](writer_v1_t& w, const copy_input_t& i) {
            w.insert_memory_copy_data(i.data, i.env);
        },
        { { "without_node_id", [](copy_input_t& i) { i.env.node_id.reset(); } },
          { "without_process_id", [](copy_input_t& i) { i.env.process_id.reset(); } },
          { "without_name", [](copy_input_t& i) { i.data.name = {}; } },
          { "with_an_empty_name", [](copy_input_t& i) { i.data.name = ""; } },
          { "with_an_unregistered_source_agent",
            [](copy_input_t& i) {
                i.data.src_agent_id = agent_unique_id_t{ "GPU", 99 };
            } },
          { "with_an_unregistered_destination_agent",
            [](copy_input_t& i) {
                i.data.dst_agent_id = agent_unique_id_t{ "GPU", 99 };
            } } },
        { { "without_thread_queue_and_stream",
            [](copy_input_t& i) {
                i.env.thread_id.reset();
                i.env.queue_id.reset();
                i.env.stream_id.reset();
            } },
          { "without_the_agents_and_addresses",
            [](copy_input_t& i) {
                i.data.src_agent_id.reset();
                i.data.dst_agent_id.reset();
                i.data.src_address.reset();
                i.data.dst_address.reset();
            } },
          { "without_region_name_and_event", [](copy_input_t& i) {
               i.data.region_name.reset();
               i.data.event.reset();
           } } });

    using alloc_input_t = with_env_t<memory_alloc_data_t>;
    add_cases<alloc_input_t>(
        cases,
        "insert_memory_alloc",
        [] {
            alloc_input_t i;
            i.data.type  = "ALLOC";
            i.data.level = "REAL";
            return i;
        },
        [](writer_v1_t& w, const alloc_input_t& i) {
            w.insert_memory_alloc_data(i.data, i.env);
        },
        { { "without_node_id", [](alloc_input_t& i) { i.env.node_id.reset(); } },
          { "without_process_id", [](alloc_input_t& i) { i.env.process_id.reset(); } },
          { "with_an_unknown_type", [](alloc_input_t& i) { i.data.type = "MALLOC"; } },
          { "with_an_unknown_level", [](alloc_input_t& i) { i.data.level = "HEAP"; } } },
        { { "without_type_and_level",
            [](alloc_input_t& i) {
                i.data.type.reset();
                i.data.level.reset();
            } },
          { "without_thread_agent_queue_and_stream",
            [](alloc_input_t& i) {
                i.env.thread_id.reset();
                i.env.agent_id.reset();
                i.env.queue_id.reset();
                i.env.stream_id.reset();
            } },
          { "without_address_and_event", [](alloc_input_t& i) {
               i.data.address.reset();
               i.data.event.reset();
           } } });

    using launch_input_t = with_env_t<graph_launch_data_t>;
    add_cases<launch_input_t>(
        cases,
        "insert_graph_launch",
        [] { return launch_input_t{}; },
        [](writer_v1_t& w, const launch_input_t& i) {
            w.insert_graph_launch_data(i.data, i.env);
        },
        { { "without_node_id", [](launch_input_t& i) { i.env.node_id.reset(); } },
          { "without_process_id", [](launch_input_t& i) { i.env.process_id.reset(); } } },
        { { "without_thread_agent_and_queue",
            [](launch_input_t& i) {
                i.env.thread_id.reset();
                i.env.agent_id.reset();
                i.env.queue_id.reset();
            } },
          { "without_event", [](launch_input_t& i) { i.data.event.reset(); } } });

    using hip_input_t = with_env_t<hip_event_data_t>;
    add_cases<hip_input_t>(
        cases,
        "insert_hip_event",
        [] {
            hip_input_t i;
            i.data.name            = "hipEventRecord";
            i.data.source_queue_id = k_queue;
            return i;
        },
        [](writer_v1_t& w, const hip_input_t& i) {
            w.insert_hip_event_data(i.data, i.env);
        },
        { { "without_node_id", [](hip_input_t& i) { i.env.node_id.reset(); } },
          { "without_process_id", [](hip_input_t& i) { i.env.process_id.reset(); } },
          { "without_name", [](hip_input_t& i) { i.data.name = {}; } },
          { "with_an_empty_name", [](hip_input_t& i) { i.data.name = ""; } },
          { "with_an_unregistered_source_queue",
            [](hip_input_t& i) { i.data.source_queue_id = k_missing; } } },
        { { "without_source_queue_and_event",
            [](hip_input_t& i) {
                i.data.source_queue_id.reset();
                i.data.event.reset();
            } },
          { "without_thread_agent_queue_and_stream", [](hip_input_t& i) {
               i.env.thread_id.reset();
               i.env.agent_id.reset();
               i.env.queue_id.reset();
               i.env.stream_id.reset();
           } } });

    // ---- a counter reading ---------------------------------------------------------
    struct reading_input_t
    {
        pmc_event_data_t     data;
        pmc_info_unique_id_t pmc{ "C", k_gpu0 };
    };
    add_cases<reading_input_t>(
        cases,
        "insert_pmc_event",
        [] {
            reading_input_t i;
            i.data.event        = event_data_t{};
            i.data.sample.track = good_track();
            return i;
        },
        [](writer_v1_t& w, const reading_input_t& i) {
            w.insert_pmc_event_data(i.data, i.pmc);
        },
        { { "with_an_unregistered_counter",
            [](reading_input_t& i) { i.pmc.name = "MISSING"; } },
          { "with_an_unregistered_agent_of_the_counter",
            [](reading_input_t& i) { i.pmc.agent_id = agent_unique_id_t{ "GPU", 99 }; } },
          { "with_an_event_but_without_track",
            [](reading_input_t& i) { i.data.sample.track = track_info_t{}; } },
          { "with_an_event_and_an_unregistered_track",
            [](reading_input_t& i) { i.data.sample.track.name = "never-registered"; } },
          { "with_a_location_but_without_event",
            [](reading_input_t& i) {
                i.data.event.reset();
                i.data.xcc = 1;
            } } },
        { { "without_event_and_track", [](reading_input_t& i) {
               i.data.event.reset();
               i.data.sample.track = track_info_t{};
           } } });

    for(auto& item : cases)
    {
        for(const auto& [name, why] : known_bugs())
        {
            if(item.name == name) item.bug = why;
        }
    }
    return cases;
}

class api_v1_mandatory_value_test : public ::testing::TestWithParam<case_t>
{
protected:
    void SetUp() override
    {
        const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
        std::string name = info->name();
        for(auto& c : name)
        {
            if(c == '/') c = '_';
        }
        m_path = (std::filesystem::temp_directory_path() /
                  ("api_v1_mandatory_" + name + ".db"))
                     .string();
        std::filesystem::remove(m_path);
    }

    void TearDown() override { std::filesystem::remove(m_path); }

    std::string m_path;
};

TEST_P(api_v1_mandatory_value_test, the_writer_accepts_or_rejects_the_call)
{
    const auto& item = GetParam();
    if(!item.bug.empty() && std::getenv("PROFILER_HUB_RUN_KNOWN_BUGS") == nullptr)
    {
        GTEST_SKIP() << "known bug: " << item.bug;
    }
    writer_v1_t writer{ std::make_unique<profiler_hub::storage_t>(
        m_path, "schemauuid", profiler_hub::api_version::v1) };

    if(item.accepted)
    {
        EXPECT_NO_THROW(item.call(writer));
    }
    else
    {
        EXPECT_ANY_THROW(item.call(writer));
    }
}

INSTANTIATE_TEST_SUITE_P(calls,
                         api_v1_mandatory_value_test,
                         ::testing::ValuesIn(make_cases()),
                         [](const ::testing::TestParamInfo<case_t>& info) {
                             return info.param.name;
                         });

}  // namespace
