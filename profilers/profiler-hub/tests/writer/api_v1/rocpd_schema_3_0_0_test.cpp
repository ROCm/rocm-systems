// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// RocPD schema 3.0.0: the first schema.
// The tests call API v1 with the structs that a client of schema 3.0.0 fills: no NIC,
// no graph ids, no counter location and no HIP event. API v1 creates schema 3.0.4, so
// the fields of the newer schemas keep their default. The file is read back with plain
// SQLite.
//
// This file has its own input and its own expected values for schema 3.0.0, and it
// does not share them with the files of the other schemas.

#include "../schema_v3_check.hpp"

#include "profiler-hub/cpp/writer/writer_v1.hpp"

#include <memory>
#include <stdexcept>
#include <string>

namespace
{

using namespace schema_v3_test;
using namespace profiler_hub::api::v1;

// ---- input: the structs of schema 3.0.0 ------------------------------------------

using writer_v1_t = profiler_hub::writer_t<profiler_hub::api_version::v1>;

// Ids that the info records and the data records share.
constexpr size_t k_node_id    = 1;
constexpr size_t k_process_id = 100;
constexpr size_t k_thread_id  = 200;
constexpr size_t k_queue_id   = 30;
constexpr size_t k_stream_id  = 40;

// What a data record refers to. Every record needs a node, a process, a thread, a track,
// an agent, a queue, a stream, a kernel symbol and a counter before it is inserted.
struct scene_t
{
    profiler_hub::api::v1::trace_environment_t  env;
    profiler_hub::api::v1::agent_info_t         gpu;
    profiler_hub::api::v1::agent_info_t         gpu1;
    profiler_hub::api::v1::track_info_t         track;
    profiler_hub::api::v1::code_object_info_t   code_object;
    profiler_hub::api::v1::kernel_symbol_info_t symbol;
    profiler_hub::api::v1::pmc_info_t           pmc;
};

// Registers the info records of schema 3.0.0.
scene_t
register_scene(writer_v1_t& writer)
{
    using namespace profiler_hub::api::v1;

    scene_t scene;

    node_info_t node;
    node.node_id       = k_node_id;
    node.hash          = 111;
    node.machine_id    = "machine-id-1";
    node.system_name   = "Linux";
    node.hostname      = "host-1";
    node.release       = "6.8.0";
    node.version       = "#1 SMP";
    node.hardware_name = "x86_64";
    node.domain_name   = "example.org";
    writer.register_node_info(node);

    process_info_t process;
    process.ppid        = 10;
    process.pid         = k_process_id;
    process.init        = 1;
    process.fini        = 2;
    process.start       = 3;
    process.end         = 4;
    process.command     = "/bin/app --flag";
    process.environment = R"({"HOME":"/root"})";
    process.extdata     = R"({"process":1})";
    process.node_id     = k_node_id;
    writer.register_process_info(process);

    thread_info_t thread;
    thread.parent_process_id = 101;
    thread.thread_id         = k_thread_id;
    thread.name              = "worker";
    thread.start             = 5;
    thread.end               = 6;
    thread.extdata           = R"({"thread":1})";
    thread.node_id           = k_node_id;
    thread.process_id        = k_process_id;
    writer.register_thread_info(thread);

    // GPU 0 has every field. GPU 1 is the source of the copy.
    scene.gpu.unique_id      = { "GPU", 0 };
    scene.gpu.absolute_index = 3;
    scene.gpu.logical_index  = 2;
    scene.gpu.uuid           = 2748;
    scene.gpu.name           = "gfx90a";
    scene.gpu.model_name     = "MI210";
    scene.gpu.vendor_name    = "AMD";
    scene.gpu.product_name   = "Instinct";
    scene.gpu.user_name      = "gpu0";
    scene.gpu.extdata        = R"({"agent":1})";
    scene.gpu.node_id        = k_node_id;
    scene.gpu.process_id     = k_process_id;
    writer.register_agent_info(scene.gpu);

    scene.gpu1                = scene.gpu;
    scene.gpu1.unique_id      = { "GPU", 1 };
    scene.gpu1.absolute_index = 4;
    scene.gpu1.logical_index  = 3;
    scene.gpu1.uuid           = 2749;
    scene.gpu1.name           = "gfx90a-1";
    writer.register_agent_info(scene.gpu1);

    stream_info_t stream;
    stream.stream_id  = k_stream_id;
    stream.name       = "stream-40";
    stream.extdata    = R"({"stream":1})";
    stream.node_id    = k_node_id;
    stream.process_id = k_process_id;
    writer.register_stream_info(stream);

    queue_info_t queue;
    queue.queue_id   = k_queue_id;
    queue.name       = "queue-30";
    queue.extdata    = R"({"queue":1})";
    queue.node_id    = k_node_id;
    queue.process_id = k_process_id;
    writer.register_queue_info(queue);

    scene.code_object.id           = 10;
    scene.code_object.uri          = "file:///kernel.co";
    scene.code_object.load_base    = 4096;
    scene.code_object.load_size    = 8192;
    scene.code_object.load_delta   = 16;
    scene.code_object.storage_type = "FILE";
    scene.code_object.extdata      = R"({"code_object":1})";
    scene.code_object.node_id      = k_node_id;
    scene.code_object.process_id   = k_process_id;
    scene.code_object.agent_id     = scene.gpu.unique_id;
    writer.register_code_object_info(scene.code_object);

    scene.symbol.id                        = 20;
    scene.symbol.name                      = "_Z6kernelv";
    scene.symbol.display_name              = "kernel()";
    scene.symbol.kernel_object             = 777;
    scene.symbol.kernarg_segment_size      = 64;
    scene.symbol.kernarg_segment_alignment = 8;
    scene.symbol.group_segment_size        = 128;
    scene.symbol.private_segment_size      = 256;
    scene.symbol.sgpr_count                = 16;
    scene.symbol.arch_vgpr_count           = 32;
    scene.symbol.accum_vgpr_count          = 4;
    scene.symbol.extdata                   = R"({"symbol":1})";
    scene.symbol.node_id                   = k_node_id;
    scene.symbol.process_id                = k_process_id;
    scene.symbol.code_obj_id               = scene.code_object.id;
    writer.register_kernel_symbol_info(scene.symbol);

    scene.track.name       = "track-1";
    scene.track.extdata    = R"({"track":1})";
    scene.track.node_id    = k_node_id;
    scene.track.process_id = k_process_id;
    scene.track.thread_id  = k_thread_id;
    writer.register_track_info(scene.track);

    writer.register_string("explicit-string");

    scene.env.node_id    = k_node_id;
    scene.env.process_id = k_process_id;
    scene.env.thread_id  = k_thread_id;
    scene.env.agent_id   = scene.gpu.unique_id;
    scene.env.stream_id  = k_stream_id;
    scene.env.queue_id   = k_queue_id;
    scene.env.track_name = "track-1";

    scene.pmc.unique_id        = { "GRBM_COUNT", scene.gpu.unique_id };
    scene.pmc.target_arch      = "GPU";
    scene.pmc.event_code       = 12;
    scene.pmc.instance_id      = 3;
    scene.pmc.symbol           = "GRBM_COUNT";
    scene.pmc.description      = "busy cycles";
    scene.pmc.long_description = "GPU busy cycles of the block";
    scene.pmc.component        = "gfx";
    scene.pmc.units            = "cycles";
    scene.pmc.value_type       = "ABS";
    scene.pmc.block            = "GRBM";
    scene.pmc.expression       = "a+b";
    scene.pmc.is_constant      = 1;
    scene.pmc.is_derived       = 1;
    scene.pmc.extdata          = R"({"pmc":1})";
    scene.pmc.node_id          = k_node_id;
    scene.pmc.process_id       = k_process_id;
    writer.register_pmc_info(scene.pmc);

    return scene;
}

// Inserts the data records of schema 3.0.0.
void
write_records(writer_v1_t& writer, const scene_t& scene)
{
    using namespace profiler_hub::api::v1;
    // The call stack and source line types are shared by every API version.
    using namespace profiler_hub::api::common;

    // The event of the region has every field. The other records have a plain event.
    event_data_t full_event;
    full_event.stack_id        = 11;
    full_event.parent_stack_id = 10;
    full_event.correlation_id  = 99;
    full_event.event_category  = "HIP_API";
    full_event.extdata         = R"({"event":1})";

    program_counter_info_t counter;
    counter.function    = "main";
    counter.filename    = "main.cpp";
    counter.line_number = 42;
    address_range_info_t address_range;
    address_range.address_base = 4096;
    address_range.address_low  = 4100;
    address_range.address_high = 4200;
    stack_frame_t frame;
    frame.program_counter = counter;
    frame.address_range   = address_range;
    full_event.call_stack.push_back(frame);
    full_event.call_stack.push_back(stack_frame_t{});

    source_code_info_t source;
    source.filename                   = "main.cpp";
    source.starting_line_number       = 40;
    source.source_code_lines          = { "int main()", "{", "}" };
    source.assembly_instruction_lines = { "s_nop 0" };
    line_info_entry_t line;
    line.source_code     = source;
    line.program_counter = counter;
    line.address_range   = address_range;
    full_event.line_info_list.push_back(line);

    const event_data_t plain_event{};
    const auto&        env = scene.env;

    region_data_t region;
    region.event           = full_event;
    region.start_timestamp = 1000;
    region.end_timestamp   = 2000;
    region.name            = "region-a";
    region.extdata         = R"({"region":1})";
    arg_data_t arg0;
    arg0.position = 0;
    arg0.type     = "int";
    arg0.name     = "count";
    arg0.value    = "42";
    arg0.extdata  = R"({"arg":0})";
    arg_data_t arg1;
    arg1.position = 1;
    arg1.type     = "void*";
    arg1.name     = "ptr";
    arg1.value    = "0xdead";
    arg1.extdata  = R"({"arg":1})";
    region.args   = { arg0, arg1 };
    writer.insert_region_data(region, env);

    kernel_dispatch_data_t kernel;
    kernel.event                = plain_event;
    kernel.dispatch_id          = 5;
    kernel.start_timestamp      = 3000;
    kernel.end_timestamp        = 3500;
    kernel.kernel_symbol_id     = scene.symbol.id;
    kernel.code_object_id       = scene.code_object.id;
    kernel.private_segment_size = 256;
    kernel.group_segment_size   = 128;
    kernel.workgroup_size_x     = 256;
    kernel.workgroup_size_y     = 2;
    kernel.workgroup_size_z     = 1;
    kernel.grid_size_x          = 1024;
    kernel.grid_size_y          = 4;
    kernel.grid_size_z          = 1;
    kernel.name                 = "kernel-k";
    kernel.extdata              = R"({"kernel":1})";
    writer.insert_kernel_dispatch_data(kernel, env);

    memory_copy_data_t copy;
    copy.event           = plain_event;
    copy.start_timestamp = 7000;
    copy.end_timestamp   = 7500;
    copy.dst_agent_id    = scene.gpu.unique_id;
    copy.dst_address     = 8192;
    copy.src_agent_id    = scene.gpu1.unique_id;
    copy.src_address     = 4096;
    copy.size            = 64;
    copy.name            = "copy-c";
    copy.region_name     = "copy-region";
    copy.extdata         = R"({"copy":1})";
    writer.insert_memory_copy_data(copy, env);

    memory_alloc_data_t alloc;
    alloc.event           = plain_event;
    alloc.type            = "ALLOC";
    alloc.level           = "REAL";
    alloc.start_timestamp = 8000;
    alloc.end_timestamp   = 8100;
    alloc.address         = 4096;
    alloc.size            = 128;
    alloc.extdata         = R"({"alloc":1})";
    writer.insert_memory_alloc_data(alloc, env);

    // reading and has a sample. A reading without one has no sample.
    pmc_event_data_t reading_a;
    reading_a.event            = plain_event;
    reading_a.value            = 3.5;
    reading_a.extdata          = R"({"pmc_event":1})";
    reading_a.sample.timestamp = 9000;
    reading_a.sample.track     = scene.track;
    reading_a.sample.extdata   = R"({"sample":1})";
    writer.insert_pmc_event_data(reading_a, scene.pmc.unique_id);

    pmc_event_data_t reading_b;
    reading_b.event            = plain_event;
    reading_b.value            = 1.5;
    reading_b.extdata          = R"({"pmc_event":2})";
    reading_b.sample.timestamp = 9100;
    reading_b.sample.track     = scene.track;
    writer.insert_pmc_event_data(reading_b, scene.pmc.unique_id);
}

// Writes the whole trace of schema 3.0.0 into `path`.
void
write_scene(const std::string& path)
{
    writer_v1_t writer{ std::make_unique<profiler_hub::storage_t>(
        path, k_uuid, profiler_hub::api_version::v1) };
    const auto  scene = register_scene(writer);
    write_records(writer, scene);
    writer.flush_in_memory_data_to_disk();
}

// ---- expected: what SQLite reads back for schema 3.0.0 --------------------------

const std::vector<row_t>&
expected_rows()
{
    const auto guid = text(k_uuid);

    // Event 0 is the event of the region. Its call stack and source lines are stored as
    // JSON.
    static const std::string call_stack =
        R"j({"frames":[{"address_range":{"address_base":4096,"address_high":4200,)j"
        R"j("address_low":4100,"extdata":"{}"},"extdata":"{}","program_counter":)j"
        R"j({"extdata":"{}","filename":"main.cpp","function":"main","line_number":42}},)j"
        R"j({"extdata":"{}"}]})j";
    static const std::string line_info =
        R"j({"entries":[{"address_range":{"address_base":4096,"address_high":4200,)j"
        R"j("address_low":4100,"extdata":"{}"},"program_counter":{"extdata":"{}",)j"
        R"j("filename":"main.cpp","function":"main","line_number":42},"source_code":)j"
        R"j({"assembly_instruction_lines":["s_nop 0"],"extdata":"{}","filename":)j"
        R"j("main.cpp","source_code_lines":["int main()","{","}"],)j"
        R"j("starting_line_number":40}}]})j";

    static const std::vector<row_t> rows = {
        // ---- info tables -----------------------------------------------------------
        { "info_node",
          "id = 1",
          { { "id", num(1) },
            { "guid", guid },
            { "hash", num(111) },
            { "machine_id", text("machine-id-1") },
            { "system_name", text("Linux") },
            { "hostname", text("host-1") },
            { "release", text("6.8.0") },
            { "version", text("#1 SMP") },
            { "hardware_name", text("x86_64") },
            { "domain_name", text("example.org") } } },
        { "info_process",
          "id = 0",
          { { "id", num(0) },
            { "guid", guid },
            { "nid", num(1) },
            { "ppid", num(10) },
            { "pid", num(100) },
            { "init", num(1) },
            { "fini", num(2) },
            { "start", num(3) },
            { "end", num(4) },
            { "command", text("/bin/app --flag") },
            { "environment", text(R"({"HOME":"/root"})") },
            { "extdata", text(R"({"process":1})") } } },
        { "info_thread",
          "id = 0",
          { { "id", num(0) },
            { "guid", guid },
            { "nid", num(1) },
            { "ppid", num(101) },
            { "pid", num(0) },
            { "tid", num(200) },
            { "name", text("worker") },
            { "start", num(5) },
            { "end", num(6) },
            { "extdata", text(R"({"thread":1})") } } },
        { "info_agent",
          "type = 'GPU' AND type_index = 0",
          { { "id", num(0) },
            { "guid", guid },
            { "nid", num(1) },
            { "pid", num(0) },
            { "type", text("GPU") },
            { "absolute_index", num(3) },
            { "logical_index", num(2) },
            { "type_index", num(0) },
            { "uuid", num(2748) },
            { "name", text("gfx90a") },
            { "model_name", text("MI210") },
            { "vendor_name", text("AMD") },
            { "product_name", text("Instinct") },
            { "user_name", text("gpu0") },
            { "extdata", text(R"({"agent":1})") } } },
        { "info_stream",
          "id = 0",
          { { "id", num(0) },
            { "guid", guid },
            { "nid", num(1) },
            { "pid", num(0) },
            { "name", text("stream-40") },
            { "extdata", text(R"({"stream":1})") } } },
        { "info_queue",
          "id = 0",
          { { "id", num(0) },
            { "guid", guid },
            { "nid", num(1) },
            { "pid", num(0) },
            { "name", text("queue-30") },
            { "extdata", text(R"({"queue":1})") } } },
        { "info_code_object",
          "id = 10",
          { { "id", num(10) },
            { "guid", guid },
            { "nid", num(1) },
            { "pid", num(0) },
            { "agent_id", num(0) },
            { "uri", text("file:///kernel.co") },
            { "load_base", num(4096) },
            { "load_size", num(8192) },
            { "load_delta", num(16) },
            { "storage_type", text("FILE") },
            { "extdata", text(R"({"code_object":1})") } } },
        { "info_kernel_symbol",
          "id = 20",
          { { "id", num(20) },
            { "guid", guid },
            { "nid", num(1) },
            { "pid", num(0) },
            { "code_object_id", num(10) },
            { "kernel_name", text("_Z6kernelv") },
            { "display_name", text("kernel()") },
            { "kernel_object", num(777) },
            { "kernarg_segment_size", num(64) },
            { "kernarg_segment_alignment", num(8) },
            { "group_segment_size", num(128) },
            { "private_segment_size", num(256) },
            { "sgpr_count", num(16) },
            { "arch_vgpr_count", num(32) },
            { "accum_vgpr_count", num(4) },
            { "extdata", text(R"({"symbol":1})") } } },
        { "info_pmc",
          "name = 'GRBM_COUNT'",
          { { "id", num(0) },
            { "guid", guid },
            { "nid", num(1) },
            { "pid", num(0) },
            { "agent_id", num(0) },
            { "target_arch", text("GPU") },
            { "event_code", num(12) },
            { "instance_id", num(3) },
            { "name", text("GRBM_COUNT") },
            { "symbol", text("GRBM_COUNT") },
            { "description", text("busy cycles") },
            { "long_description", text("GPU busy cycles of the block") },
            { "component", text("gfx") },
            { "units", text("cycles") },
            { "value_type", text("ABS") },
            { "block", text("GRBM") },
            { "expression", text("a+b") },
            { "is_constant", num(1) },
            { "is_derived", num(1) },
            { "extdata", text(R"({"pmc":1})") } } },
        { "track",
          "id = 0",
          { { "id", num(0) },
            { "guid", guid },
            { "nid", num(1) },
            { "pid", num(0) },
            { "tid", num(0) },
            { "name_id", str("track-1") },
            { "extdata", text(R"({"track":1})") } } },
        // ---- strings ---------------------------------------------------------------
        { "string",
          "id = 0",
          { { "id", num(0) }, { "guid", guid }, { "string", text("track-1") } } },
        { "string",
          "id = 1",
          { { "id", num(1) }, { "guid", guid }, { "string", text("explicit-string") } } },
        { "string",
          "id = 2",
          { { "id", num(2) }, { "guid", guid }, { "string", text("region-a") } } },
        { "string",
          "id = 3",
          { { "id", num(3) }, { "guid", guid }, { "string", text("HIP_API") } } },
        { "string",
          "id = 4",
          { { "id", num(4) }, { "guid", guid }, { "string", text("kernel-k") } } },
        { "string",
          "id = 5",
          { { "id", num(5) }, { "guid", guid }, { "string", text("copy-c") } } },
        { "string",
          "id = 6",
          { { "id", num(6) }, { "guid", guid }, { "string", text("copy-region") } } },
        // ---- events ----------------------------------------------------------------
        { "event",
          "id = 0",
          { { "id", num(0) },
            { "guid", guid },
            { "category_id", str("HIP_API") },
            { "stack_id", num(11) },
            { "parent_stack_id", num(10) },
            { "correlation_id", num(99) },
            { "call_stack", text(call_stack) },
            { "line_info", text(line_info) },
            { "extdata", text(R"({"event":1})") } } },
        // The other records have a plain event.
        { "event",
          "id = 1",
          { { "id", num(1) },
            { "guid", guid },
            { "category_id", null() },
            { "stack_id", null() },
            { "parent_stack_id", null() },
            { "correlation_id", null() },
            { "call_stack", text("{}") },
            { "line_info", text("{}") },
            { "extdata", text("{}") } } },
        { "arg",
          "position = 0",
          { { "id", num(0) },
            { "guid", guid },
            { "event_id", num(0) },
            { "position", num(0) },
            { "type", text("int") },
            { "name", text("count") },
            { "value", text("42") },
            { "extdata", text(R"({"arg":0})") } } },
        { "arg",
          "position = 1",
          { { "id", num(1) },
            { "guid", guid },
            { "event_id", num(0) },
            { "position", num(1) },
            { "type", text("void*") },
            { "name", text("ptr") },
            { "value", text("0xdead") },
            { "extdata", text(R"({"arg":1})") } } },
        // ---- samples ---------------------------------------------------------------
        // The sample of the region.
        { "sample",
          "id = 0",
          { { "id", num(0) },
            { "guid", guid },
            { "track_id", num(0) },
            { "timestamp", num(1000) },
            { "event_id", num(0) },
            { "extdata", text("{}") } } },
        // The sample of the SPM reading.
        { "sample",
          "id = 4",
          { { "id", num(4) },
            { "guid", guid },
            { "track_id", num(0) },
            { "timestamp", num(9000) },
            { "event_id", num(4) },
            { "extdata", text(R"({"sample":1})") } } },
        // ---- data tables -----------------------------------------------------------
        { "region",
          "id = 0",
          { { "id", num(0) },
            { "guid", guid },
            { "nid", num(1) },
            { "pid", num(0) },
            { "tid", num(0) },
            { "start", num(1000) },
            { "end", num(2000) },
            { "name_id", str("region-a") },
            { "event_id", num(0) },
            { "extdata", text(R"({"region":1})") } } },
        { "kernel_dispatch",
          "id = 0",
          { { "id", num(0) },
            { "guid", guid },
            { "nid", num(1) },
            { "pid", num(0) },
            { "tid", num(0) },
            { "agent_id", num(0) },
            { "kernel_id", num(20) },
            { "dispatch_id", num(5) },
            { "queue_id", num(0) },
            { "stream_id", num(0) },
            { "start", num(3000) },
            { "end", num(3500) },
            { "private_segment_size", num(256) },
            { "group_segment_size", num(128) },
            { "workgroup_size_x", num(256) },
            { "workgroup_size_y", num(2) },
            { "workgroup_size_z", num(1) },
            { "grid_size_x", num(1024) },
            { "grid_size_y", num(4) },
            { "grid_size_z", num(1) },
            { "region_name_id", str("kernel-k") },
            { "event_id", num(1) },
            { "extdata", text(R"({"kernel":1})") } } },
        { "memory_copy",
          "id = 0",
          { { "id", num(0) },
            { "guid", guid },
            { "nid", num(1) },
            { "pid", num(0) },
            { "tid", num(0) },
            { "start", num(7000) },
            { "end", num(7500) },
            { "name_id", str("copy-c") },
            { "dst_agent_id", num(0) },
            { "dst_address", num(8192) },
            { "src_agent_id", num(1) },
            { "src_address", num(4096) },
            { "size", num(64) },
            { "queue_id", num(0) },
            { "stream_id", num(0) },
            { "region_name_id", str("copy-region") },
            { "event_id", num(2) },
            { "extdata", text(R"({"copy":1})") } } },
        { "memory_allocate",
          "id = 0",
          { { "id", num(0) },
            { "guid", guid },
            { "nid", num(1) },
            { "pid", num(0) },
            { "tid", num(0) },
            { "agent_id", num(0) },
            { "type", text("ALLOC") },
            { "level", text("REAL") },
            { "start", num(8000) },
            { "end", num(8100) },
            { "address", num(4096) },
            { "size", num(128) },
            { "queue_id", num(0) },
            { "stream_id", num(0) },
            { "event_id", num(3) },
            { "extdata", text(R"({"alloc":1})") } } },
        // ---- counter readings ------------------------------------------------------
        // The first reading has an event and a sample.
        { "pmc_event",
          "value = 3.5",
          { { "id", num(0) },
            { "guid", guid },
            { "event_id", num(4) },
            { "pmc_id", num(0) },
            { "value", real("3.5") },
            { "extdata", text(R"({"pmc_event":1})") } } },
        // The second reading has an event and a sample too.
        { "pmc_event",
          "value = 1.5",
          { { "id", num(1) },
            { "guid", guid },
            { "event_id", num(5) },
            { "pmc_id", num(0) },
            { "value", real("1.5") },
            { "extdata", text(R"({"pmc_event":2})") } } },
        // ---- metadata --------------------------------------------------------------
        // API v1 always creates schema 3.0.4, so the file says 3.0.4.
        { "metadata",
          "tag = 'schema_version'",
          { { "id", num(1) },
            { "tag", text("schema_version") },
            { "value", text("3.0.4") } } },
        { "metadata",
          "tag = 'schema_version_major'",
          { { "id", num(2) },
            { "tag", text("schema_version_major") },
            { "value", text("3") } } },
        { "metadata",
          "tag = 'schema_version_minor'",
          { { "id", num(3) },
            { "tag", text("schema_version_minor") },
            { "value", text("0") } } },
        { "metadata",
          "tag = 'schema_version_patch'",
          { { "id", num(4) },
            { "tag", text("schema_version_patch") },
            { "value", text("4") } } },
        { "metadata",
          "tag = 'schema_creation_time'",
          { { "id", num(5) },
            { "tag", text("schema_creation_time") },
            { "value", set() } } },
        { "metadata",
          "tag = 'uuid'",
          { { "id", num(6) },
            { "tag", text("uuid") },
            { "value", text(std::string{ "_" } + k_uuid) } } },
        { "metadata",
          "tag = 'guid'",
          { { "id", num(7) }, { "tag", text("guid") }, { "value", text(k_uuid) } } },
    };
    return rows;
}

// ---- the tests ------------------------------------------------------------------

class rocpd_schema_3_0_0_test : public rocpd_schema_test
{
protected:
    // The file holds the whole trace of the schema.
    void write_trace()
    {
        write_scene(m_path);
        open_file();
    }

    // A writer that has the info records of the schema registered.
    void start_writer()
    {
        m_writer =
            std::make_unique<writer_v1_t>(std::make_unique<profiler_hub::storage_t>(
                m_path, std::string{ k_uuid }, profiler_hub::api_version::v1));
        m_scene = register_scene(*m_writer);
    }

    // Writes what the writer has to the file and opens the file.
    void flush_and_open()
    {
        m_writer->flush_in_memory_data_to_disk();
        open_file();
    }

    void TearDown() override
    {
        m_writer.reset();
        rocpd_schema_test::TearDown();
    }

    [[nodiscard]] writer_v1_t&   writer() { return *m_writer; }
    [[nodiscard]] const scene_t& scene() const { return m_scene; }

private:
    std::unique_ptr<writer_v1_t> m_writer;
    scene_t                      m_scene;
};

// ---- input of schema 3.0.0 is stored ------------------------------------------------

TEST_F(rocpd_schema_3_0_0_test, every_table_of_the_schema_is_in_the_file)
{
    write_trace();
    expect_tables_in_file(db(), "3.0.0");
}

TEST_F(rocpd_schema_3_0_0_test, every_column_of_the_schema_holds_its_written_value)
{
    write_trace();
    expect_every_value_stored(db(), "3.0.0", expected_rows());
}

TEST_F(rocpd_schema_3_0_0_test, the_arguments_of_a_region_are_stored_in_position_order)
{
    write_trace();
    EXPECT_EQ(db().scalar("SELECT group_concat(name) FROM (SELECT name FROM " +
                          table_name("arg") + " ORDER BY position)"),
              "count,ptr");
    EXPECT_EQ(db().scalar("SELECT COUNT(*) FROM " + table_name("arg") + " a JOIN " +
                          table_name("region") + " r ON r.event_id = a.event_id"),
              "2");
}

TEST_F(rocpd_schema_3_0_0_test, the_cpu_agent_type_is_stored)
{
    start_writer();
    auto cpu      = scene().gpu;
    cpu.unique_id = { "CPU", 0 };
    cpu.uuid      = 1;
    writer().register_agent_info(cpu);
    flush_and_open();
    EXPECT_EQ(db().scalar("SELECT type FROM " + table_name("info_agent") +
                          " WHERE absolute_index = 3 AND uuid = 1"),
              "CPU");
}

// ---- fields of newer schemas keep their default ------------------------------------

TEST_F(rocpd_schema_3_0_0_test, a_client_of_schema_3_0_0_leaves_the_newer_fields_default)
{
    write_trace();
    // 3.0.2: a dispatch and a copy that are not from a graph have graph id 0.
    EXPECT_EQ(db().scalar("SELECT graph_exec_id || ',' || graph_node_id FROM " +
                          table_name("kernel_dispatch")),
              "0,0");
    EXPECT_EQ(db().scalar("SELECT graph_exec_id || ',' || graph_node_id FROM " +
                          table_name("memory_copy")),
              "0,0");
    // 3.0.3: no counter has spm_support, and no reading has a location or a sample.
    EXPECT_EQ(db().scalar("SELECT spm_support FROM " + table_name("info_pmc")), "NULL");
    EXPECT_EQ(db().scalar("SELECT COUNT(*) FROM " + table_name("pmc_event") +
                          " WHERE sample_id IS NOT NULL OR xcc IS NOT NULL OR "
                          "shader_engine IS NOT NULL OR instance IS NOT NULL"),
              "0");
    // 3.0.2 and 3.0.4: the tables of newer records stay empty.
    EXPECT_EQ(count_rows("graph_launch"), "0");
    EXPECT_EQ(count_rows("hip_event"), "0");
}

// ---- validations --------------------------------------------------------------------

TEST_F(rocpd_schema_3_0_0_test, an_agent_type_that_is_not_cpu_gpu_or_nic_is_rejected)
{
    start_writer();
    auto agent      = scene().gpu;
    agent.unique_id = { "TPU", 7 };
    EXPECT_THROW(writer().register_agent_info(agent), std::invalid_argument);
}

TEST_F(rocpd_schema_3_0_0_test, an_empty_string_is_rejected)
{
    start_writer();
    EXPECT_THROW(writer().register_string(""), std::runtime_error);
}

TEST_F(rocpd_schema_3_0_0_test, a_pmc_target_arch_that_is_not_cpu_gpu_or_nic_is_rejected)
{
    start_writer();
    auto pmc        = scene().pmc;
    pmc.unique_id   = { "OTHER", scene().gpu.unique_id };
    pmc.target_arch = "TPU";
    EXPECT_THROW(writer().register_pmc_info(pmc), std::invalid_argument);
}

TEST_F(rocpd_schema_3_0_0_test, a_region_of_an_unregistered_thread_is_rejected)
{
    start_writer();
    auto env      = scene().env;
    env.thread_id = 999;
    EXPECT_THROW(writer().insert_region_data(region_data_t{}, env), std::runtime_error);
}

TEST_F(rocpd_schema_3_0_0_test, a_region_of_an_unregistered_process_is_rejected)
{
    start_writer();
    auto env       = scene().env;
    env.process_id = 999;
    EXPECT_THROW(writer().insert_region_data(region_data_t{}, env), std::runtime_error);
}

TEST_F(rocpd_schema_3_0_0_test, a_region_of_an_unregistered_node_is_rejected)
{
    start_writer();
    auto env    = scene().env;
    env.node_id = 999;
    EXPECT_THROW(writer().insert_region_data(region_data_t{}, env), std::runtime_error);
}

TEST_F(rocpd_schema_3_0_0_test, arguments_without_an_event_are_rejected)
{
    start_writer();
    region_data_t region;
    region.name = "region-a";
    arg_data_t arg;
    arg.type = "int";
    arg.name = "count";
    region.args.push_back(arg);
    EXPECT_THROW(writer().insert_region_data(region, scene().env), std::runtime_error);
}

TEST_F(rocpd_schema_3_0_0_test, an_argument_without_a_name_or_a_type_is_rejected)
{
    start_writer();
    region_data_t region;
    region.name  = "region-a";
    region.event = event_data_t{};
    arg_data_t no_name;
    no_name.type = "int";
    region.args  = { no_name };
    EXPECT_THROW(writer().insert_region_data(region, scene().env), std::runtime_error);

    arg_data_t no_type;
    no_type.name = "count";
    region.args  = { no_type };
    EXPECT_THROW(writer().insert_region_data(region, scene().env), std::runtime_error);
}

TEST_F(rocpd_schema_3_0_0_test, a_kernel_dispatch_of_an_unregistered_kernel_is_rejected)
{
    start_writer();
    kernel_dispatch_data_t kernel;
    kernel.kernel_symbol_id = 999;
    kernel.name             = "kernel-k";
    EXPECT_THROW(writer().insert_kernel_dispatch_data(kernel, scene().env),
                 std::runtime_error);
}

TEST_F(rocpd_schema_3_0_0_test, a_kernel_dispatch_without_a_queue_is_rejected)
{
    start_writer();
    auto env = scene().env;
    env.queue_id.reset();
    kernel_dispatch_data_t kernel;
    kernel.kernel_symbol_id = scene().symbol.id;
    kernel.name             = "kernel-k";
    EXPECT_THROW(writer().insert_kernel_dispatch_data(kernel, env), std::runtime_error);
}

TEST_F(rocpd_schema_3_0_0_test, a_memory_copy_of_an_unregistered_agent_is_rejected)
{
    start_writer();
    memory_copy_data_t copy;
    copy.dst_agent_id = agent_unique_id_t{ "GPU", 99 };
    copy.src_agent_id = scene().gpu.unique_id;
    copy.name         = "copy-c";
    EXPECT_THROW(writer().insert_memory_copy_data(copy, scene().env), std::runtime_error);
}

TEST_F(rocpd_schema_3_0_0_test, a_memory_allocation_of_an_unknown_type_is_rejected)
{
    start_writer();
    memory_alloc_data_t alloc;
    alloc.type  = "MALLOC";
    alloc.level = "REAL";
    EXPECT_THROW(writer().insert_memory_alloc_data(alloc, scene().env),
                 std::runtime_error);
}

TEST_F(rocpd_schema_3_0_0_test, a_memory_allocation_of_an_unknown_level_is_rejected)
{
    start_writer();
    memory_alloc_data_t alloc;
    alloc.type  = "ALLOC";
    alloc.level = "HEAP";
    EXPECT_THROW(writer().insert_memory_alloc_data(alloc, scene().env),
                 std::runtime_error);
}

TEST_F(rocpd_schema_3_0_0_test, a_reading_of_an_unregistered_counter_is_rejected)
{
    start_writer();
    pmc_event_data_t reading;
    reading.sample.track = scene().track;
    EXPECT_THROW(writer().insert_pmc_event_data(
                     reading, pmc_info_unique_id_t{ "MISSING", scene().gpu.unique_id }),
                 std::runtime_error);
}

TEST_F(rocpd_schema_3_0_0_test, a_reading_with_an_unregistered_track_is_rejected)
{
    start_writer();
    pmc_event_data_t reading;
    reading.event            = event_data_t{};
    track_info_t other_track = scene().track;
    other_track.name         = "unregistered-track";
    reading.sample.track     = other_track;
    EXPECT_THROW(writer().insert_pmc_event_data(reading, scene().pmc.unique_id),
                 std::runtime_error);
}

TEST_F(rocpd_schema_3_0_0_test, a_rejected_record_leaves_no_row_in_the_file)
{
    start_writer();
    memory_alloc_data_t alloc;
    alloc.type = "MALLOC";
    EXPECT_THROW(writer().insert_memory_alloc_data(alloc, scene().env),
                 std::runtime_error);
    flush_and_open();
    EXPECT_EQ(count_rows("memory_allocate"), "0");
    EXPECT_EQ(count_rows("event"), "0");
}

TEST_F(rocpd_schema_3_0_0_test, flushing_twice_is_rejected)
{
    start_writer();
    writer().flush_in_memory_data_to_disk();
    EXPECT_THROW(writer().flush_in_memory_data_to_disk(), std::runtime_error);
}

}  // namespace
