// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// RocPD schema 3.1.1: the pipe id of a kernel dispatch.
// The tests call API v2 with the structs that a client of schema 3.1.1 fills. API v2
// always creates schema 3.1.1, so the file is 3.1.1 and the columns of schema 3.1.1 are
// checked in it. The file is read back with plain SQLite.
//
// The writer of API v2 fills every table of the schema: the info tables, the region, the
// kernel dispatch (with its pipe id), the memory copy and allocation, the graph launch,
// the HIP event, the counter reading, and the tables added in 3.1.0 (blob schema, blob
// field, blob event, GPU PC sample and disassembly).
//
// This file has its own input and its own expected values for schema 3.1.1, and it does
// not share them with the files of the other schemas.

#include "../schema_v3_check.hpp"

#include "profiler-hub/cpp/writer/writer_v2.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{

using namespace schema_v3_test;
using namespace profiler_hub::api::v2;

// ---- input: the structs of schema 3.1.1 ---------------------------------------------

using writer_v2_t = profiler_hub::writer_t<profiler_hub::api_version::v2>;

// Ids that the info records and the data records share.
constexpr size_t k_node_id    = 1;
constexpr size_t k_process_id = 100;
constexpr size_t k_thread_id  = 200;
constexpr size_t k_queue_id   = 30;
constexpr size_t k_stream_id  = 40;

// What a data record refers to. Every record needs a node, a process, a thread, a track,
// an agent and a counter before it is inserted.
struct scene_t
{
    profiler_hub::api::v2::trace_environment_t  env;
    profiler_hub::api::v2::agent_info_t         gpu;
    profiler_hub::api::v2::agent_info_t         nic;
    profiler_hub::api::v2::track_info_t         track;
    profiler_hub::api::v2::code_object_info_t   code_object;
    profiler_hub::api::v2::kernel_symbol_info_t symbol;
    profiler_hub::api::v2::pmc_info_t           pmc;  // no location
    profiler_hub::api::v2::pmc_info_t spm_pmc;        // the same counter at a location
    profiler_hub::api::v2::pmc_info_t nic_pmc;
};

// Registers the info records of schema 3.1.1.
scene_t
register_scene(writer_v2_t& writer)
{
    using namespace profiler_hub::api::v2;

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

    scene.nic                = scene.gpu;
    scene.nic.unique_id      = { "NIC", 0 };
    scene.nic.absolute_index = 5;
    scene.nic.logical_index  = 4;
    scene.nic.uuid           = 2750;
    scene.nic.name           = "nic0";
    writer.register_agent_info(scene.nic);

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

    // A counter that has no location.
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
    scene.pmc.spm_support      = 0;
    writer.register_pmc_info(scene.pmc);

    // Schema 3.0.5 moved the location of a reading to the counter. The same counter at a
    // location is another counter.
    pmc_location_t location;
    location.xcc                     = 1;
    location.shader_engine           = 2;
    location.shader_array            = 3;
    location.wgp                     = 4;
    location.instance                = 5;
    scene.spm_pmc                    = scene.pmc;
    scene.spm_pmc.unique_id.location = location;
    scene.spm_pmc.spm_support        = 1;
    writer.register_pmc_info(scene.spm_pmc);

    scene.nic_pmc             = scene.pmc;
    scene.nic_pmc.unique_id   = { "NIC_RX_BYTES", scene.nic.unique_id };
    scene.nic_pmc.target_arch = "NIC";
    scene.nic_pmc.symbol      = "NIC_RX_BYTES";
    writer.register_pmc_info(scene.nic_pmc);

    return scene;
}

// The blob layout of the tests. The client chooses its id.
constexpr size_t k_blob_schema_id = 7;

blob_schema_info_t
blob_schema()
{
    blob_schema_info_t schema;
    schema.id           = k_blob_schema_id;
    schema.node_id      = k_node_id;
    schema.process_id   = k_process_id;
    schema.name         = "counter-sample";
    schema.source_table = "rocpd_pmc_event";
    schema.description  = "layout of a counter sample";
    schema.byte_order   = "little";
    schema.alignment    = 8;
    schema.struct_size  = 16;
    schema.version      = 2;
    schema.extdata      = R"({"blob_schema":1})";
    return schema;
}

// Field 0 has every value. Field 1 has the default of the optional ones.
blob_field_info_t
blob_field(size_t index)
{
    blob_field_info_t field;
    field.schema_id = k_blob_schema_id;
    if(index == 0)
    {
        field.name        = "value";
        field.offset      = 0;
        field.size        = 8;
        field.data_type   = "double";
        field.is_signed   = true;
        field.description = "the reading";
        field.extdata     = R"({"field":0})";
    }
    else
    {
        field.name      = "flags";
        field.offset    = 8;
        field.size      = 4;
        field.data_type = "uint32";
    }
    return field;
}

const std::array<std::byte, 4>&
blob_bytes()
{
    static const std::array<std::byte, 4> bytes = {
        std::byte{ 0x01 }, std::byte{ 0x02 }, std::byte{ 0x03 }, std::byte{ 0xff }
    };
    return bytes;
}

// Inserts the data records of schema 3.1.1.
void
write_records(writer_v2_t& writer, const scene_t& scene)
{
    using namespace profiler_hub::api::v2;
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

    const auto& env = scene.env;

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
    // Schema 3.1.0 added the parent of an event. Event 0 is the event of region-a.
    event_data_t child_event;
    child_event.parent_event_id = 0;

    region_data_t child;
    child.event           = child_event;
    child.start_timestamp = 1100;
    child.end_timestamp   = 1900;
    child.name            = "region-b";
    child.extdata         = R"({"region":2})";
    writer.insert_region_data(child, env);

    // The event of a reading can have a parent too.
    event_data_t spm_event;
    spm_event.parent_event_id = 0;
    const event_data_t plain_event{};

    // A reading of a counter with a location is an SPM reading and has a sample. A
    // reading of a counter without one has no sample.
    pmc_event_data_t spm_reading;
    spm_reading.event            = spm_event;
    spm_reading.value            = 3.5;
    spm_reading.extdata          = R"({"pmc_event":1})";
    spm_reading.sample.timestamp = 9000;
    spm_reading.sample.track     = scene.track;
    spm_reading.sample.extdata   = R"({"sample":1})";
    writer.insert_pmc_event_data(spm_reading, scene.spm_pmc.unique_id);

    pmc_event_data_t plain_reading;
    plain_reading.event            = plain_event;
    plain_reading.value            = 1.5;
    plain_reading.extdata          = R"({"pmc_event":2})";
    plain_reading.sample.timestamp = 9100;
    plain_reading.sample.track     = scene.track;
    writer.insert_pmc_event_data(plain_reading, scene.pmc.unique_id);

    // Schema 3.1.1 added the pipe of a kernel dispatch.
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
    kernel.graph_exec_id        = 7;
    kernel.graph_node_id        = 8;
    kernel.pipe_id              = 3;
    writer.insert_kernel_dispatch_data(kernel, env);

    memory_copy_data_t copy;
    copy.event           = plain_event;
    copy.start_timestamp = 7000;
    copy.end_timestamp   = 7500;
    copy.dst_agent_id    = scene.gpu.unique_id;
    copy.dst_address     = 8192;
    copy.src_agent_id    = scene.nic.unique_id;
    copy.src_address     = 4096;
    copy.size            = 64;
    copy.name            = "copy-c";
    copy.region_name     = "copy-region";
    copy.extdata         = R"({"copy":1})";
    copy.graph_exec_id   = 9;
    copy.graph_node_id   = 10;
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

    graph_launch_data_t launch;
    launch.event                 = plain_event;
    launch.start_timestamp       = 4000;
    launch.end_timestamp         = 4500;
    launch.graph_exec_id         = 7;
    launch.kernel_dispatch_count = 3;
    launch.extdata               = R"({"launch":1})";
    writer.insert_graph_launch_data(launch, env);

    hip_event_data_t hip_event;
    hip_event.event            = plain_event;
    hip_event.start_timestamp  = 6000;
    hip_event.end_timestamp    = 6100;
    hip_event.name             = "hipEventRecord";
    hip_event.hip_event_handle = 224;
    hip_event.source_queue_id  = k_queue_id;
    hip_event.extdata          = R"({"hip_event":1})";
    writer.insert_hip_event_data(hip_event, env);

    // Schema 3.1.0 added the blob records. The client chooses the id of the layout.
    writer.register_blob_schema_info(blob_schema());
    writer.register_blob_field_info(blob_field(0));
    writer.register_blob_field_info(blob_field(1));

    const auto        bytes = blob_bytes();
    blob_event_data_t blob;
    blob.event     = plain_event;
    blob.schema_id = k_blob_schema_id;
    blob.blob      = bytes;
    writer.insert_blob_event_data(blob, env);

    gpu_pc_sample_data_t pc_sample;
    pc_sample.event              = plain_event;
    pc_sample.timestamp          = 9500;
    pc_sample.dispatch_id        = 5;
    pc_sample.correlation_id     = 77;
    pc_sample.exec_mask          = "0xffff";
    pc_sample.code_object_id     = scene.code_object.id;
    pc_sample.code_object_offset = 64;
    pc_sample.wave_issued        = 1;
    pc_sample.inst_type          = 2;
    pc_sample.stall_reason       = 3;
    pc_sample.wave_count         = 4;
    writer.insert_gpu_pc_sample_data(pc_sample, env);

    disassembly_data_t disassembly;
    disassembly.code_object_id     = scene.code_object.id;
    disassembly.code_object_offset = 64;
    disassembly.instruction        = "s_nop 0";
    disassembly.comment            = "padding";
    writer.insert_disassembly_data(disassembly, env);
}

// Writes the whole trace of schema 3.1.1 into `path`.
void
write_scene(const std::string& path)
{
    writer_v2_t writer{ std::make_unique<profiler_hub::storage_t>(
        path, k_uuid, profiler_hub::api_version::v2) };
    const auto  scene = register_scene(writer);
    write_records(writer, scene);
    writer.flush_in_memory_data_to_disk();
}

// ---- expected: what SQLite reads back for schema 3.1.1 --------------------------

const std::vector<row_t>&
expected_rows()
{
    const auto guid = text(k_uuid);

    // Event 0 is the event of region-a. Its call stack and source lines are stored as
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
        { "info_agent",
          "type = 'NIC'",
          { { "id", num(1) },
            { "guid", guid },
            { "nid", num(1) },
            { "pid", num(0) },
            { "type", text("NIC") },
            { "absolute_index", num(5) },
            { "logical_index", num(4) },
            { "type_index", num(0) },
            { "uuid", num(2750) },
            { "name", text("nic0") },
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
        // The counter without a location has no location columns.
        { "info_pmc",
          "name = 'GRBM_COUNT' AND instance IS NULL",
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
            { "spm_support", num(0) },
            { "xcc", null() },
            { "shader_engine", null() },
            { "shader_array", null() },
            { "wgp", null() },
            { "instance", null() },
            { "extdata", text(R"({"pmc":1})") } } },
        // The same counter at a location is another row (3.0.5).
        { "info_pmc",
          "name = 'GRBM_COUNT' AND instance = 5",
          { { "id", num(1) },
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
            { "spm_support", num(1) },
            { "xcc", num(1) },
            { "shader_engine", num(2) },
            { "shader_array", num(3) },
            { "wgp", num(4) },
            { "instance", num(5) },
            { "extdata", text(R"({"pmc":1})") } } },
        { "info_pmc",
          "name = 'NIC_RX_BYTES'",
          { { "id", num(2) },
            { "guid", guid },
            { "nid", num(1) },
            { "pid", num(0) },
            { "agent_id", num(1) },
            { "target_arch", text("NIC") },
            { "event_code", num(12) },
            { "instance_id", num(3) },
            { "name", text("NIC_RX_BYTES") },
            { "symbol", text("NIC_RX_BYTES") },
            { "description", text("busy cycles") },
            { "long_description", text("GPU busy cycles of the block") },
            { "component", text("gfx") },
            { "units", text("cycles") },
            { "value_type", text("ABS") },
            { "block", text("GRBM") },
            { "expression", text("a+b") },
            { "is_constant", num(1) },
            { "is_derived", num(1) },
            { "spm_support", num(0) },
            { "xcc", null() },
            { "shader_engine", null() },
            { "shader_array", null() },
            { "wgp", null() },
            { "instance", null() },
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
          { { "id", num(4) }, { "guid", guid }, { "string", text("region-b") } } },
        // ---- events ----------------------------------------------------------------
        { "event",
          "id = 0",
          { { "id", num(0) },
            { "guid", guid },
            { "category_id", str("HIP_API") },
            { "stack_id", num(11) },
            { "parent_stack_id", num(10) },
            { "correlation_id", num(99) },
            { "parent_id", null() },
            { "call_stack", text(call_stack) },
            { "line_info", text(line_info) },
            { "extdata", text(R"({"event":1})") } } },
        // The event of region-b has event 0 as its parent (3.1.0).
        { "event",
          "id = 1",
          { { "id", num(1) },
            { "guid", guid },
            { "category_id", null() },
            { "stack_id", null() },
            { "parent_stack_id", null() },
            { "correlation_id", null() },
            { "parent_id", num(0) },
            { "call_stack", text("{}") },
            { "line_info", text("{}") },
            { "extdata", text("{}") } } },
        // The event of the SPM reading.
        { "event",
          "id = 2",
          { { "id", num(2) },
            { "guid", guid },
            { "category_id", null() },
            { "stack_id", null() },
            { "parent_stack_id", null() },
            { "correlation_id", null() },
            { "parent_id", num(0) },
            { "call_stack", text("{}") },
            { "line_info", text("{}") },
            { "extdata", text("{}") } } },
        // The event of the reading without a location.
        { "event",
          "id = 3",
          { { "id", num(3) },
            { "guid", guid },
            { "category_id", null() },
            { "stack_id", null() },
            { "parent_stack_id", null() },
            { "correlation_id", null() },
            { "parent_id", null() },
            { "call_stack", text("{}") },
            { "line_info", text("{}") },
            { "extdata", text("{}") } } },
        { "event",
          "id = 4",
          { { "id", num(4) },
            { "guid", guid },
            { "category_id", null() },
            { "stack_id", null() },
            { "parent_stack_id", null() },
            { "correlation_id", null() },
            { "parent_id", null() },
            { "call_stack", text("{}") },
            { "line_info", text("{}") },
            { "extdata", text("{}") } } },
        { "event",
          "id = 5",
          { { "id", num(5) },
            { "guid", guid },
            { "category_id", null() },
            { "stack_id", null() },
            { "parent_stack_id", null() },
            { "correlation_id", null() },
            { "parent_id", null() },
            { "call_stack", text("{}") },
            { "line_info", text("{}") },
            { "extdata", text("{}") } } },
        { "event",
          "id = 6",
          { { "id", num(6) },
            { "guid", guid },
            { "category_id", null() },
            { "stack_id", null() },
            { "parent_stack_id", null() },
            { "correlation_id", null() },
            { "parent_id", null() },
            { "call_stack", text("{}") },
            { "line_info", text("{}") },
            { "extdata", text("{}") } } },
        { "event",
          "id = 7",
          { { "id", num(7) },
            { "guid", guid },
            { "category_id", null() },
            { "stack_id", null() },
            { "parent_stack_id", null() },
            { "correlation_id", null() },
            { "parent_id", null() },
            { "call_stack", text("{}") },
            { "line_info", text("{}") },
            { "extdata", text("{}") } } },
        { "event",
          "id = 8",
          { { "id", num(8) },
            { "guid", guid },
            { "category_id", null() },
            { "stack_id", null() },
            { "parent_stack_id", null() },
            { "correlation_id", null() },
            { "parent_id", null() },
            { "call_stack", text("{}") },
            { "line_info", text("{}") },
            { "extdata", text("{}") } } },
        { "event",
          "id = 9",
          { { "id", num(9) },
            { "guid", guid },
            { "category_id", null() },
            { "stack_id", null() },
            { "parent_stack_id", null() },
            { "correlation_id", null() },
            { "parent_id", null() },
            { "call_stack", text("{}") },
            { "line_info", text("{}") },
            { "extdata", text("{}") } } },
        { "event",
          "id = 10",
          { { "id", num(10) },
            { "guid", guid },
            { "category_id", null() },
            { "stack_id", null() },
            { "parent_stack_id", null() },
            { "correlation_id", null() },
            { "parent_id", null() },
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
        // The sample of region-a.
        { "sample",
          "id = 0",
          { { "id", num(0) },
            { "guid", guid },
            { "track_id", num(0) },
            { "timestamp", num(1000) },
            { "event_id", num(0) },
            { "extdata", text("{}") } } },
        // The sample of region-b.
        { "sample",
          "id = 1",
          { { "id", num(1) },
            { "guid", guid },
            { "track_id", num(0) },
            { "timestamp", num(1100) },
            { "event_id", num(1) },
            { "extdata", text("{}") } } },
        // The sample of the SPM reading.
        { "sample",
          "id = 2",
          { { "id", num(2) },
            { "guid", guid },
            { "track_id", num(0) },
            { "timestamp", num(9000) },
            { "event_id", num(2) },
            { "extdata", text(R"({"sample":1})") } } },
        // The reading without a location gets a sample too. It does not refer to it.
        { "sample",
          "id = 3",
          { { "id", num(3) },
            { "guid", guid },
            { "track_id", num(0) },
            { "timestamp", num(9100) },
            { "event_id", num(3) },
            { "extdata", text("{}") } } },
        { "sample",
          "id = 4",
          { { "id", num(4) },
            { "guid", guid },
            { "track_id", num(0) },
            { "timestamp", num(3000) },
            { "event_id", num(4) },
            { "extdata", text("{}") } } },
        { "sample",
          "id = 5",
          { { "id", num(5) },
            { "guid", guid },
            { "track_id", num(0) },
            { "timestamp", num(7000) },
            { "event_id", num(5) },
            { "extdata", text("{}") } } },
        { "sample",
          "id = 6",
          { { "id", num(6) },
            { "guid", guid },
            { "track_id", num(0) },
            { "timestamp", num(8000) },
            { "event_id", num(6) },
            { "extdata", text("{}") } } },
        { "sample",
          "id = 7",
          { { "id", num(7) },
            { "guid", guid },
            { "track_id", num(0) },
            { "timestamp", num(4000) },
            { "event_id", num(7) },
            { "extdata", text("{}") } } },
        { "sample",
          "id = 8",
          { { "id", num(8) },
            { "guid", guid },
            { "track_id", num(0) },
            { "timestamp", num(6000) },
            { "event_id", num(8) },
            { "extdata", text("{}") } } },
        { "sample",
          "id = 9",
          { { "id", num(9) },
            { "guid", guid },
            { "track_id", num(0) },
            { "timestamp", num(9500) },
            { "event_id", num(10) },
            { "extdata", text("{}") } } },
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
        { "region",
          "id = 1",
          { { "id", num(1) },
            { "guid", guid },
            { "nid", num(1) },
            { "pid", num(0) },
            { "tid", num(0) },
            { "start", num(1100) },
            { "end", num(1900) },
            { "name_id", str("region-b") },
            { "event_id", num(1) },
            { "extdata", text(R"({"region":2})") } } },
        // ---- counter readings ------------------------------------------------------
        // The reading of the counter with a location is an SPM reading and has a sample.
        // The reading has no location of its own (3.0.5).
        { "pmc_event",
          "value = 3.5",
          { { "id", num(0) },
            { "guid", guid },
            { "event_id", num(2) },
            { "sample_id", num(2) },
            { "pmc_id", num(1) },
            { "value", real("3.5") },
            { "extdata", text(R"({"pmc_event":1})") } } },
        // The reading of the counter without a location has no sample.
        { "pmc_event",
          "value = 1.5",
          { { "id", num(1) },
            { "guid", guid },
            { "event_id", num(3) },
            { "sample_id", null() },
            { "pmc_id", num(0) },
            { "value", real("1.5") },
            { "extdata", text(R"({"pmc_event":2})") } } },
        // ---- the records that API v1 has too ---------------------------------------
        // Schema 3.1.1 added pipe_id to the kernel dispatch.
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
            { "graph_exec_id", num(7) },
            { "graph_node_id", num(8) },
            { "pipe_id", num(3) },
            { "region_name_id", str("kernel-k") },
            { "event_id", num(4) },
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
            { "graph_exec_id", num(9) },
            { "graph_node_id", num(10) },
            { "region_name_id", str("copy-region") },
            { "event_id", num(5) },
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
            { "event_id", num(6) },
            { "extdata", text(R"({"alloc":1})") } } },
        { "graph_launch",
          "id = 0",
          { { "id", num(0) },
            { "guid", guid },
            { "nid", num(1) },
            { "pid", num(0) },
            { "tid", num(0) },
            { "agent_id", num(0) },
            { "queue_id", num(0) },
            { "start", num(4000) },
            { "end", num(4500) },
            { "graph_exec_id", num(7) },
            { "kernel_dispatch_count", num(3) },
            { "event_id", num(7) },
            { "extdata", text(R"({"launch":1})") } } },
        { "hip_event",
          "id = 0",
          { { "id", num(0) },
            { "guid", guid },
            { "nid", num(1) },
            { "pid", num(0) },
            { "tid", num(0) },
            { "start", num(6000) },
            { "end", num(6100) },
            { "name_id", str("hipEventRecord") },
            { "agent_id", num(0) },
            { "queue_id", num(0) },
            { "stream_id", num(0) },
            { "hip_event_handle", num(224) },
            { "source_queue_id", num(0) },
            { "event_id", num(8) },
            { "extdata", text(R"({"hip_event":1})") } } },
        // ---- the records that only API v2 has (3.1.0) ------------------------------
        // The id of the layout is the id the client chose.
        { "info_blob_schema",
          "id = 7",
          { { "id", num(7) },
            { "guid", guid },
            { "nid", num(1) },
            { "pid", num(0) },
            { "name", text("counter-sample") },
            { "source_table", text("rocpd_pmc_event") },
            { "description", text("layout of a counter sample") },
            { "byte_order", text("little") },
            { "alignment", num(8) },
            { "struct_size", num(16) },
            { "version", num(2) },
            { "extdata", text(R"({"blob_schema":1})") } } },
        { "info_blob_field",
          "name = 'value'",
          { { "id", num(0) },
            { "guid", guid },
            { "schema_id", num(7) },
            { "name", text("value") },
            { "offset", num(0) },
            { "size", num(8) },
            { "data_type", text("double") },
            { "is_signed", num(1) },
            { "description", text("the reading") },
            { "extdata", text(R"({"field":0})") } } },
        // The field without the optional values.
        { "info_blob_field",
          "name = 'flags'",
          { { "id", num(1) },
            { "guid", guid },
            { "schema_id", num(7) },
            { "name", text("flags") },
            { "offset", num(8) },
            { "size", num(4) },
            { "data_type", text("uint32") },
            { "is_signed", num(0) },
            { "description", null() },
            { "extdata", text("{}") } } },
        { "blob_event",
          "id = 0",
          { { "id", num(0) },
            { "guid", guid },
            { "nid", num(1) },
            { "pid", num(0) },
            { "event_id", num(9) },
            { "schema_id", num(7) },
            { "blob", { value_t::kind_t::literal, "X'010203FF'" } } } },
        { "gpu_pc_sample",
          "id = 0",
          { { "id", num(0) },
            { "guid", guid },
            { "timestamp", num(9500) },
            { "nid", num(1) },
            { "pid", num(0) },
            { "tid", num(0) },
            { "agent_id", num(0) },
            { "event_id", num(10) },
            { "dispatch_id", num(5) },
            { "correlation_id", num(77) },
            { "exec_mask", text("0xffff") },
            { "code_object_id", num(10) },
            { "code_object_offset", num(64) },
            { "wave_issued", num(1) },
            { "inst_type", num(2) },
            { "stall_reason", num(3) },
            { "wave_count", num(4) } } },
        { "disassembly_data",
          "id = 0",
          { { "id", num(0) },
            { "guid", guid },
            { "nid", num(1) },
            { "pid", num(0) },
            { "code_object_id", num(10) },
            { "code_object_offset", num(64) },
            { "instruction", text("s_nop 0") },
            { "comment", text("padding") } } },
        // ---- metadata --------------------------------------------------------------
        // API v2 always creates schema 3.1.1, so the file says 3.1.1.
        { "metadata",
          "tag = 'schema_version'",
          { { "id", num(1) },
            { "tag", text("schema_version") },
            { "value", text("3.1.1") } } },
        { "metadata",
          "tag = 'schema_version_major'",
          { { "id", num(2) },
            { "tag", text("schema_version_major") },
            { "value", text("3") } } },
        { "metadata",
          "tag = 'schema_version_minor'",
          { { "id", num(3) },
            { "tag", text("schema_version_minor") },
            { "value", text("1") } } },
        { "metadata",
          "tag = 'schema_version_patch'",
          { { "id", num(4) },
            { "tag", text("schema_version_patch") },
            { "value", text("1") } } },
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

class rocpd_schema_3_1_1_test : public rocpd_schema_test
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
            std::make_unique<writer_v2_t>(std::make_unique<profiler_hub::storage_t>(
                m_path, std::string{ k_uuid }, profiler_hub::api_version::v2));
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

    [[nodiscard]] writer_v2_t&   writer() { return *m_writer; }
    [[nodiscard]] const scene_t& scene() const { return m_scene; }

    // A region with an event, so it has a sample and can have arguments.
    static region_data_t region(const std::string_view name = "region-x")
    {
        region_data_t data;
        data.name            = name;
        data.start_timestamp = 10;
        data.end_timestamp   = 20;
        data.event           = event_data_t{};
        return data;
    }

    // A kernel dispatch of the kernel symbol of the scene, with an event.
    kernel_dispatch_data_t dispatch() const
    {
        kernel_dispatch_data_t data;
        data.event            = event_data_t{};
        data.kernel_symbol_id = scene().symbol.id;
        data.code_object_id   = scene().code_object.id;
        data.name             = "kernel-x";
        return data;
    }

    // A reading of `counter`, with an event and a sample on the track of the scene.
    pmc_event_data_t reading() const
    {
        pmc_event_data_t data;
        data.value            = 2.5;
        data.event            = event_data_t{};
        data.sample.timestamp = 50;
        data.sample.track     = scene().track;
        return data;
    }

    // The counter of the scene at another location.
    pmc_info_t counter_at(size_t instance) const
    {
        auto counter                         = scene().pmc;
        counter.unique_id.location           = pmc_location_t{};
        counter.unique_id.location->instance = instance;
        return counter;
    }

private:
    std::unique_ptr<writer_v2_t> m_writer;
    scene_t                      m_scene;
};

// ---- input of schema 3.1.1 is stored ------------------------------------------------

TEST_F(rocpd_schema_3_1_1_test, every_table_of_the_schema_is_in_the_file)
{
    write_trace();
    expect_tables_in_file(db(), "3.1.1");
}

TEST_F(rocpd_schema_3_1_1_test, every_column_of_the_schema_holds_its_written_value)
{
    write_trace();
    expect_every_value_stored(db(), "3.1.1", expected_rows());
}

TEST_F(rocpd_schema_3_1_1_test, the_file_is_schema_3_1_1_for_input_of_this_schema)
{
    write_trace();
    EXPECT_EQ(db().scalar("SELECT value FROM " + table_name("metadata") +
                          " WHERE tag = 'schema_version'"),
              "3.1.1");
}

TEST_F(rocpd_schema_3_1_1_test, the_location_is_on_the_counter_and_not_on_the_reading)
{
    write_trace();
    for(const char* column : { "xcc", "shader_engine", "instance" })
    {
        EXPECT_EQ(db().scalar("SELECT COUNT(*) FROM pragma_table_info('" +
                              table_name("pmc_event") + "') WHERE name = '" + column +
                              "'"),
                  "0")
            << column;
    }
    for(const char* column :
        { "xcc", "shader_engine", "shader_array", "wgp", "instance" })
    {
        EXPECT_EQ(db().scalar("SELECT COUNT(*) FROM pragma_table_info('" +
                              table_name("info_pmc") + "') WHERE name = '" + column +
                              "'"),
                  "1")
            << column;
    }
}

TEST_F(rocpd_schema_3_1_1_test, a_counter_at_another_location_is_another_counter)
{
    start_writer();
    writer().register_pmc_info(counter_at(6));
    writer().register_pmc_info(counter_at(7));
    flush_and_open();
    // The three of the scene and the two new ones.
    EXPECT_EQ(count_rows("info_pmc"), "5");
    EXPECT_EQ(db().scalar("SELECT COUNT(*) FROM " + table_name("info_pmc") +
                          " WHERE name = 'GRBM_COUNT'"),
              "4");
}

TEST_F(rocpd_schema_3_1_1_test,
       a_counter_registered_twice_at_the_same_location_is_one_row)
{
    start_writer();
    writer().register_pmc_info(counter_at(6));
    writer().register_pmc_info(counter_at(6));
    flush_and_open();
    EXPECT_EQ(count_rows("info_pmc"), "4");
}

TEST_F(rocpd_schema_3_1_1_test, a_location_of_only_the_instance_leaves_the_rest_empty)
{
    start_writer();
    writer().register_pmc_info(counter_at(6));
    flush_and_open();
    EXPECT_EQ(db().scalar("SELECT xcc IS NULL AND shader_engine IS NULL AND "
                          "shader_array IS NULL AND wgp IS NULL FROM " +
                          table_name("info_pmc") + " WHERE instance = 6"),
              "1");
}

TEST_F(rocpd_schema_3_1_1_test, a_counter_without_location_has_no_location_values)
{
    start_writer();
    flush_and_open();
    EXPECT_EQ(db().scalar("SELECT COUNT(*) FROM " + table_name("info_pmc") +
                          " WHERE name = 'NIC_RX_BYTES' AND xcc IS NULL AND "
                          "shader_engine IS NULL AND shader_array IS NULL AND wgp IS "
                          "NULL AND instance IS NULL"),
              "1");
}

TEST_F(rocpd_schema_3_1_1_test, a_reading_of_a_counter_with_a_location_has_a_sample)
{
    start_writer();
    writer().insert_pmc_event_data(reading(), scene().spm_pmc.unique_id);
    flush_and_open();
    EXPECT_EQ(db().scalar("SELECT COUNT(*) FROM " + table_name("pmc_event") + " e JOIN " +
                          table_name("sample") +
                          " s ON s.id = e.sample_id AND s.event_id = e.event_id"),
              "1");
}

TEST_F(rocpd_schema_3_1_1_test, a_reading_of_a_counter_without_location_has_no_sample)
{
    start_writer();
    writer().insert_pmc_event_data(reading(), scene().pmc.unique_id);
    flush_and_open();
    EXPECT_EQ(db().scalar("SELECT sample_id FROM " + table_name("pmc_event")), "NULL");
    EXPECT_NE(db().scalar("SELECT event_id FROM " + table_name("pmc_event")), "NULL");
}

TEST_F(rocpd_schema_3_1_1_test, a_reading_without_event_has_no_event_and_no_sample)
{
    start_writer();
    auto data = reading();
    data.event.reset();
    writer().insert_pmc_event_data(data, scene().pmc.unique_id);
    flush_and_open();
    EXPECT_EQ(db().scalar("SELECT event_id FROM " + table_name("pmc_event")), "NULL");
    EXPECT_EQ(db().scalar("SELECT sample_id FROM " + table_name("pmc_event")), "NULL");
    EXPECT_EQ(count_rows("event"), "0");
    EXPECT_EQ(count_rows("sample"), "0");
}

TEST_F(rocpd_schema_3_1_1_test, the_reading_belongs_to_the_counter_at_its_location)
{
    start_writer();
    writer().register_pmc_info(counter_at(6));
    writer().insert_pmc_event_data(reading(), counter_at(6).unique_id);
    flush_and_open();
    EXPECT_EQ(db().scalar("SELECT p.instance FROM " + table_name("pmc_event") +
                          " e JOIN " + table_name("info_pmc") + " p ON p.id = e.pmc_id"),
              "6");
}

TEST_F(rocpd_schema_3_1_1_test, two_readings_are_two_rows)
{
    start_writer();
    writer().insert_pmc_event_data(reading(), scene().pmc.unique_id);
    writer().insert_pmc_event_data(reading(), scene().pmc.unique_id);
    flush_and_open();
    EXPECT_EQ(count_rows("pmc_event"), "2");
}

TEST_F(rocpd_schema_3_1_1_test, a_region_without_event_has_no_event_sample_or_argument)
{
    start_writer();
    auto data = region();
    data.event.reset();
    writer().insert_region_data(data, scene().env);
    flush_and_open();
    EXPECT_EQ(count_rows("region"), "1");
    EXPECT_EQ(db().scalar("SELECT event_id FROM " + table_name("region")), "NULL");
    EXPECT_EQ(count_rows("event"), "0");
    EXPECT_EQ(count_rows("sample"), "0");
}

TEST_F(rocpd_schema_3_1_1_test, the_arguments_of_a_region_are_stored_in_order)
{
    start_writer();
    auto data = region();
    for(size_t i = 0; i < 3; ++i)
    {
        arg_data_t arg;
        arg.position = i;
        arg.type     = "int";
        arg.name     = i == 0 ? "a" : (i == 1 ? "b" : "c");
        data.args.push_back(arg);
    }
    writer().insert_region_data(data, scene().env);
    flush_and_open();
    EXPECT_EQ(db().scalar("SELECT group_concat(name, '') FROM (SELECT name FROM " +
                          table_name("arg") + " ORDER BY position)"),
              "abc");
}

TEST_F(rocpd_schema_3_1_1_test, two_regions_of_one_name_share_the_string)
{
    start_writer();
    writer().insert_region_data(region("same"), scene().env);
    writer().insert_region_data(region("same"), scene().env);
    flush_and_open();
    EXPECT_EQ(count_rows("region"), "2");
    EXPECT_EQ(db().scalar("SELECT COUNT(*) FROM " + table_name("string") +
                          " WHERE string = 'same'"),
              "1");
}

// ---- the parent of an event (3.1.0) ----------------------------------------------

TEST_F(rocpd_schema_3_1_1_test, a_region_event_stores_its_parent_event)
{
    start_writer();
    writer().insert_region_data(region("parent"), scene().env);  // event 0
    auto child                   = region("child");
    child.event->parent_event_id = 0;
    writer().insert_region_data(child, scene().env);  // event 1
    flush_and_open();
    EXPECT_EQ(
        db().scalar("SELECT parent_id FROM " + table_name("event") + " WHERE id = 1"),
        "0");
    EXPECT_EQ(
        db().scalar("SELECT parent_id FROM " + table_name("event") + " WHERE id = 0"),
        "NULL");
}

TEST_F(rocpd_schema_3_1_1_test, a_pmc_event_stores_its_parent_event)
{
    start_writer();
    writer().insert_region_data(region("parent"), scene().env);  // event 0
    auto data                   = reading();
    data.event->parent_event_id = 0;
    writer().insert_pmc_event_data(data, scene().pmc.unique_id);  // event 1
    flush_and_open();
    EXPECT_EQ(
        db().scalar("SELECT parent_id FROM " + table_name("event") + " WHERE id = 1"),
        "0");
}

TEST_F(rocpd_schema_3_1_1_test, a_child_event_points_at_the_event_of_its_parent_region)
{
    start_writer();
    writer().insert_region_data(region("parent"), scene().env);
    auto child                   = region("child");
    child.event->parent_event_id = 0;
    writer().insert_region_data(child, scene().env);
    flush_and_open();
    EXPECT_EQ(db().scalar("SELECT s.string FROM " + table_name("event") + " c JOIN " +
                          table_name("region") + " r ON r.event_id = c.parent_id JOIN " +
                          table_name("string") + " s ON s.id = r.name_id WHERE c.id = 1"),
              "parent");
}

TEST_F(rocpd_schema_3_1_1_test, a_chain_of_one_thousand_parents_is_stored)
{
    start_writer();
    writer().insert_region_data(region("root"), scene().env);
    for(size_t i = 1; i < 1000; ++i)
    {
        auto data                   = region("link");
        data.event->parent_event_id = i - 1;
        writer().insert_region_data(data, scene().env);
    }
    flush_and_open();
    EXPECT_EQ(count_rows("event"), "1000");
    EXPECT_EQ(db().scalar("SELECT COUNT(*) FROM " + table_name("event") +
                          " WHERE parent_id = id - 1"),
              "999");
}

TEST_F(rocpd_schema_3_1_1_test, two_children_can_have_the_same_parent)
{
    start_writer();
    writer().insert_region_data(region("parent"), scene().env);
    for(int i = 0; i < 2; ++i)
    {
        auto child                   = region("child");
        child.event->parent_event_id = 0;
        writer().insert_region_data(child, scene().env);
    }
    flush_and_open();
    EXPECT_EQ(db().scalar("SELECT COUNT(*) FROM " + table_name("event") +
                          " WHERE parent_id = 0"),
              "2");
}

TEST_F(rocpd_schema_3_1_1_test, a_region_without_event_has_no_parent_to_store)
{
    start_writer();
    auto data = region();
    data.event.reset();
    writer().insert_region_data(data, scene().env);
    flush_and_open();
    EXPECT_EQ(count_rows("event"), "0");
}

TEST_F(rocpd_schema_3_1_1_test, the_tables_added_in_3_1_0_have_the_rows_that_were_written)
{
    write_trace();
    EXPECT_EQ(count_rows("info_blob_schema"), "1");
    EXPECT_EQ(count_rows("info_blob_field"), "2");
    EXPECT_EQ(count_rows("blob_event"), "1");
    EXPECT_EQ(count_rows("gpu_pc_sample"), "1");
    EXPECT_EQ(count_rows("disassembly_data"), "1");
}

// ---- the pipe of a kernel dispatch (3.1.1) -----------------------------------------

TEST_F(rocpd_schema_3_1_1_test,
       the_kernel_dispatch_table_has_a_pipe_id_that_defaults_to_unknown)
{
    start_writer();
    flush_and_open();
    EXPECT_EQ(db().scalar("SELECT dflt_value FROM pragma_table_info('" +
                          table_name("kernel_dispatch") + "') WHERE name = 'pipe_id'"),
              "-1");
    EXPECT_EQ(db().scalar("SELECT \"notnull\" FROM pragma_table_info('" +
                          table_name("kernel_dispatch") + "') WHERE name = 'pipe_id'"),
              "1");
}

TEST_F(rocpd_schema_3_1_1_test, a_kernel_dispatch_with_a_pipe_id_stores_it)
{
    start_writer();
    auto data    = dispatch();
    data.pipe_id = 3;
    writer().insert_kernel_dispatch_data(data, scene().env);
    flush_and_open();
    EXPECT_EQ(db().scalar("SELECT pipe_id FROM " + table_name("kernel_dispatch")), "3");
}

TEST_F(rocpd_schema_3_1_1_test, a_kernel_dispatch_without_a_pipe_id_stores_unknown)
{
    start_writer();
    writer().insert_kernel_dispatch_data(dispatch(), scene().env);
    flush_and_open();
    EXPECT_EQ(db().scalar("SELECT pipe_id FROM " + table_name("kernel_dispatch")), "-1");
}

TEST_F(rocpd_schema_3_1_1_test, a_pipe_id_of_zero_is_a_pipe_and_not_unknown)
{
    start_writer();
    auto data    = dispatch();
    data.pipe_id = 0;
    writer().insert_kernel_dispatch_data(data, scene().env);
    flush_and_open();
    EXPECT_EQ(db().scalar("SELECT pipe_id FROM " + table_name("kernel_dispatch")), "0");
}

TEST_F(rocpd_schema_3_1_1_test, the_pipe_id_of_a_dispatch_is_unknown_when_it_is_not_set)
{
    EXPECT_EQ(kernel_dispatch_data_t{}.pipe_id, -1);
}

// ---- validations --------------------------------------------------------------------

TEST_F(rocpd_schema_3_1_1_test, a_region_without_a_name_is_rejected)
{
    start_writer();
    auto data = region();
    data.name = {};
    EXPECT_THROW(writer().insert_region_data(data, scene().env), std::runtime_error);
}

TEST_F(rocpd_schema_3_1_1_test, a_region_of_an_unregistered_thread_is_rejected)
{
    start_writer();
    auto env      = scene().env;
    env.thread_id = 999;
    EXPECT_THROW(writer().insert_region_data(region(), env), std::runtime_error);
}

TEST_F(rocpd_schema_3_1_1_test, a_region_of_an_unregistered_process_is_rejected)
{
    start_writer();
    auto env       = scene().env;
    env.process_id = 999;
    EXPECT_THROW(writer().insert_region_data(region(), env), std::runtime_error);
}

TEST_F(rocpd_schema_3_1_1_test, a_region_of_an_unregistered_node_is_rejected)
{
    start_writer();
    auto env    = scene().env;
    env.node_id = 999;
    EXPECT_THROW(writer().insert_region_data(region(), env), std::runtime_error);
}

TEST_F(rocpd_schema_3_1_1_test, a_region_without_a_node_is_rejected)
{
    start_writer();
    auto env = scene().env;
    env.node_id.reset();
    EXPECT_THROW(writer().insert_region_data(region(), env), std::runtime_error);
}

TEST_F(rocpd_schema_3_1_1_test, arguments_without_an_event_are_rejected)
{
    start_writer();
    auto data = region();
    data.event.reset();
    arg_data_t arg;
    arg.type = "int";
    arg.name = "a";
    data.args.push_back(arg);
    EXPECT_THROW(writer().insert_region_data(data, scene().env), std::runtime_error);
}

TEST_F(rocpd_schema_3_1_1_test, an_argument_without_a_type_or_a_name_is_rejected)
{
    start_writer();
    auto       data = region();
    arg_data_t no_type;
    no_type.name = "a";
    data.args.push_back(no_type);
    EXPECT_ANY_THROW(writer().insert_region_data(data, scene().env));

    auto       other = region();
    arg_data_t no_name;
    no_name.type = "int";
    other.args.push_back(no_name);
    EXPECT_ANY_THROW(writer().insert_region_data(other, scene().env));
}

TEST_F(rocpd_schema_3_1_1_test, a_reading_of_an_unregistered_counter_is_rejected)
{
    start_writer();
    EXPECT_ANY_THROW(writer().insert_pmc_event_data(
        reading(), pmc_info_unique_id_t{ "MISSING", scene().gpu.unique_id }));
}

TEST_F(rocpd_schema_3_1_1_test,
       a_reading_of_a_counter_at_an_unregistered_location_is_rejected)
{
    start_writer();
    // The scene has the counter without a location and at instance 5 only.
    EXPECT_ANY_THROW(writer().insert_pmc_event_data(reading(), counter_at(99).unique_id));
}

TEST_F(rocpd_schema_3_1_1_test, a_reading_with_a_location_but_without_event_is_rejected)
{
    start_writer();
    auto data = reading();
    data.event.reset();
    EXPECT_THROW(writer().insert_pmc_event_data(data, scene().spm_pmc.unique_id),
                 std::runtime_error);
}

TEST_F(rocpd_schema_3_1_1_test,
       a_reading_with_an_event_on_an_unregistered_track_is_rejected)
{
    start_writer();
    auto data              = reading();
    data.sample.track.name = "never-registered";
    EXPECT_ANY_THROW(writer().insert_pmc_event_data(data, scene().pmc.unique_id));
}

TEST_F(rocpd_schema_3_1_1_test, a_counter_of_an_unknown_target_arch_is_rejected)
{
    start_writer();
    auto counter        = counter_at(6);
    counter.target_arch = "TPU";
    EXPECT_THROW(writer().register_pmc_info(counter), std::invalid_argument);
}

TEST_F(rocpd_schema_3_1_1_test, a_counter_of_an_unregistered_agent_is_rejected)
{
    start_writer();
    auto counter               = counter_at(6);
    counter.unique_id.agent_id = agent_unique_id_t{ "GPU", 99 };
    EXPECT_ANY_THROW(writer().register_pmc_info(counter));
}

TEST_F(rocpd_schema_3_1_1_test, a_counter_of_an_unregistered_process_is_rejected)
{
    start_writer();
    auto counter       = counter_at(6);
    counter.process_id = 999;
    EXPECT_ANY_THROW(writer().register_pmc_info(counter));
}

TEST_F(rocpd_schema_3_1_1_test, a_counter_of_an_unregistered_node_is_rejected)
{
    start_writer();
    auto counter    = counter_at(6);
    counter.node_id = 999;
    EXPECT_ANY_THROW(writer().register_pmc_info(counter));
}

TEST_F(rocpd_schema_3_1_1_test, a_counter_without_a_symbol_is_rejected)
{
    start_writer();
    auto counter   = counter_at(6);
    counter.symbol = {};
    EXPECT_ANY_THROW(writer().register_pmc_info(counter));
}

TEST_F(rocpd_schema_3_1_1_test, a_kernel_dispatch_of_an_unregistered_symbol_is_rejected)
{
    start_writer();
    auto data             = dispatch();
    data.kernel_symbol_id = 999;
    EXPECT_THROW(writer().insert_kernel_dispatch_data(data, scene().env),
                 std::runtime_error);
    flush_and_open();
    EXPECT_EQ(count_rows("kernel_dispatch"), "0");
    EXPECT_EQ(count_rows("event"), "0");
}

TEST_F(rocpd_schema_3_1_1_test, a_kernel_dispatch_without_a_queue_is_rejected)
{
    start_writer();
    auto env = scene().env;
    env.queue_id.reset();
    EXPECT_THROW(writer().insert_kernel_dispatch_data(dispatch(), env),
                 std::runtime_error);
}

TEST_F(rocpd_schema_3_1_1_test, a_kernel_dispatch_without_an_event_has_no_event_row)
{
    start_writer();
    auto data = dispatch();
    data.event.reset();
    writer().insert_kernel_dispatch_data(data, scene().env);
    flush_and_open();
    EXPECT_EQ(count_rows("kernel_dispatch"), "1");
    EXPECT_EQ(db().scalar("SELECT event_id FROM " + table_name("kernel_dispatch")),
              "NULL");
    EXPECT_EQ(count_rows("event"), "0");
    EXPECT_EQ(count_rows("sample"), "0");
}

TEST_F(rocpd_schema_3_1_1_test, the_event_of_a_kernel_dispatch_can_have_a_parent)
{
    start_writer();
    writer().insert_region_data(region("parent"), scene().env);
    auto data                   = dispatch();
    data.event->parent_event_id = 0;
    writer().insert_kernel_dispatch_data(data, scene().env);
    flush_and_open();
    EXPECT_EQ(
        db().scalar("SELECT parent_id FROM " + table_name("event") + " WHERE id = 1"),
        "0");
}

TEST_F(rocpd_schema_3_1_1_test, a_memory_copy_is_stored_with_its_agents)
{
    start_writer();
    memory_copy_data_t data;
    data.name         = "copy";
    data.dst_agent_id = scene().gpu.unique_id;
    data.src_agent_id = scene().nic.unique_id;
    data.size         = 16;
    writer().insert_memory_copy_data(data, scene().env);
    flush_and_open();
    EXPECT_EQ(
        db().scalar("SELECT dst_agent_id || ',' || src_agent_id || ',' || size FROM " +
                    table_name("memory_copy")),
        "0,1,16");
}

TEST_F(rocpd_schema_3_1_1_test, a_memory_copy_without_a_name_is_rejected)
{
    start_writer();
    memory_copy_data_t data;
    EXPECT_ANY_THROW(writer().insert_memory_copy_data(data, scene().env));
    flush_and_open();
    EXPECT_EQ(count_rows("memory_copy"), "0");
}

TEST_F(rocpd_schema_3_1_1_test, a_memory_allocation_of_an_unknown_type_is_rejected)
{
    start_writer();
    memory_alloc_data_t data;
    data.type  = "LEAK";
    data.level = "REAL";
    EXPECT_THROW(writer().insert_memory_alloc_data(data, scene().env),
                 std::runtime_error);
    data.type  = "FREE";
    data.level = "NOWHERE";
    EXPECT_THROW(writer().insert_memory_alloc_data(data, scene().env),
                 std::runtime_error);
    flush_and_open();
    EXPECT_EQ(count_rows("memory_allocate"), "0");
}

TEST_F(rocpd_schema_3_1_1_test, every_type_and_level_of_a_memory_allocation_is_stored)
{
    start_writer();
    for(const char* type : { "ALLOC", "FREE", "REALLOC", "RECLAIM" })
    {
        for(const char* level : { "REAL", "VIRTUAL", "SCRATCH" })
        {
            memory_alloc_data_t data;
            data.type  = type;
            data.level = level;
            writer().insert_memory_alloc_data(data, scene().env);
        }
    }
    flush_and_open();
    EXPECT_EQ(count_rows("memory_allocate"), "12");
}

TEST_F(rocpd_schema_3_1_1_test, a_graph_launch_without_a_thread_leaves_it_empty)
{
    start_writer();
    auto env = scene().env;
    env.thread_id.reset();
    graph_launch_data_t data;
    data.graph_exec_id         = 4;
    data.kernel_dispatch_count = 2;
    writer().insert_graph_launch_data(data, env);
    flush_and_open();
    EXPECT_EQ(db().scalar("SELECT tid FROM " + table_name("graph_launch")), "NULL");
}

TEST_F(rocpd_schema_3_1_1_test, a_hip_event_without_a_name_is_rejected)
{
    start_writer();
    hip_event_data_t data;
    EXPECT_THROW(writer().insert_hip_event_data(data, scene().env), std::runtime_error);
    flush_and_open();
    EXPECT_EQ(count_rows("hip_event"), "0");
}

TEST_F(rocpd_schema_3_1_1_test, a_hip_event_of_an_unregistered_source_queue_is_rejected)
{
    start_writer();
    hip_event_data_t data;
    data.name            = "hipEventRecord";
    data.source_queue_id = 999;
    EXPECT_THROW(writer().insert_hip_event_data(data, scene().env), std::runtime_error);
    flush_and_open();
    EXPECT_EQ(count_rows("hip_event"), "0");
}

// ---- blobs (3.1.0) ------------------------------------------------------------------

TEST_F(rocpd_schema_3_1_1_test, a_blob_layout_is_stored_under_the_id_of_the_client)
{
    start_writer();
    auto layout = blob_schema();
    layout.id   = 123456;
    writer().register_blob_schema_info(layout);
    flush_and_open();
    EXPECT_EQ(db().scalar("SELECT id FROM " + table_name("info_blob_schema")), "123456");
}

TEST_F(rocpd_schema_3_1_1_test, a_blob_layout_without_optional_values_is_stored)
{
    start_writer();
    auto layout = blob_schema();
    layout.description.reset();
    layout.byte_order.reset();
    writer().register_blob_schema_info(layout);
    flush_and_open();
    EXPECT_EQ(db().scalar("SELECT description FROM " + table_name("info_blob_schema")),
              "NULL");
    EXPECT_EQ(db().scalar("SELECT byte_order FROM " + table_name("info_blob_schema")),
              "NULL");
}

TEST_F(rocpd_schema_3_1_1_test, a_blob_layout_can_be_big_endian)
{
    start_writer();
    auto layout       = blob_schema();
    layout.byte_order = "big";
    writer().register_blob_schema_info(layout);
    flush_and_open();
    EXPECT_EQ(db().scalar("SELECT byte_order FROM " + table_name("info_blob_schema")),
              "big");
}

TEST_F(rocpd_schema_3_1_1_test, a_blob_layout_of_another_byte_order_is_rejected)
{
    start_writer();
    auto layout       = blob_schema();
    layout.byte_order = "middle";
    EXPECT_THROW(writer().register_blob_schema_info(layout), std::invalid_argument);
    flush_and_open();
    EXPECT_EQ(count_rows("info_blob_schema"), "0");
}

TEST_F(rocpd_schema_3_1_1_test,
       a_blob_layout_without_a_name_or_a_source_table_is_rejected)
{
    start_writer();
    auto layout = blob_schema();
    layout.name = {};
    EXPECT_THROW(writer().register_blob_schema_info(layout), std::runtime_error);
    layout              = blob_schema();
    layout.source_table = {};
    EXPECT_THROW(writer().register_blob_schema_info(layout), std::runtime_error);
}

TEST_F(rocpd_schema_3_1_1_test, a_blob_layout_of_an_unregistered_process_is_rejected)
{
    start_writer();
    auto layout       = blob_schema();
    layout.process_id = 999;
    EXPECT_THROW(writer().register_blob_schema_info(layout), std::runtime_error);
    layout         = blob_schema();
    layout.node_id = 999;
    EXPECT_THROW(writer().register_blob_schema_info(layout), std::runtime_error);
}

TEST_F(rocpd_schema_3_1_1_test, a_blob_layout_with_an_id_above_the_row_range_is_rejected)
{
    start_writer();
    auto layout = blob_schema();
    layout.id   = static_cast<size_t>(INT64_MAX) + 1;
    EXPECT_THROW(writer().register_blob_schema_info(layout), std::runtime_error);
}

TEST_F(rocpd_schema_3_1_1_test, a_blob_layout_registered_again_is_stored_once)
{
    start_writer();
    writer().register_blob_schema_info(blob_schema());
    auto again = blob_schema();
    again.name = "another-name";
    EXPECT_NO_THROW(writer().register_blob_schema_info(again));
    flush_and_open();
    EXPECT_EQ(count_rows("info_blob_schema"), "1");
    EXPECT_EQ(db().scalar("SELECT name FROM " + table_name("info_blob_schema")),
              "counter-sample");
}

TEST_F(rocpd_schema_3_1_1_test, two_blob_layouts_have_two_rows)
{
    start_writer();
    writer().register_blob_schema_info(blob_schema());
    auto other = blob_schema();
    other.id   = 8;
    writer().register_blob_schema_info(other);
    flush_and_open();
    EXPECT_EQ(count_rows("info_blob_schema"), "2");
}

TEST_F(rocpd_schema_3_1_1_test, a_blob_field_of_an_unregistered_layout_is_rejected)
{
    start_writer();
    EXPECT_THROW(writer().register_blob_field_info(blob_field(0)), std::runtime_error);
    flush_and_open();
    EXPECT_EQ(count_rows("info_blob_field"), "0");
}

TEST_F(rocpd_schema_3_1_1_test, a_blob_field_without_a_name_or_a_data_type_is_rejected)
{
    start_writer();
    writer().register_blob_schema_info(blob_schema());
    auto field = blob_field(0);
    field.name = {};
    EXPECT_THROW(writer().register_blob_field_info(field), std::runtime_error);
    field           = blob_field(0);
    field.data_type = {};
    EXPECT_THROW(writer().register_blob_field_info(field), std::runtime_error);
}

TEST_F(rocpd_schema_3_1_1_test, the_fields_of_a_layout_are_numbered_in_order)
{
    start_writer();
    writer().register_blob_schema_info(blob_schema());
    for(size_t i = 0; i < 5; ++i)
    {
        auto field   = blob_field(1);
        field.offset = i * 4;
        writer().register_blob_field_info(field);
    }
    flush_and_open();
    EXPECT_EQ(db().scalar("SELECT group_concat(offset, ',') FROM (SELECT offset FROM " +
                          table_name("info_blob_field") + " ORDER BY id)"),
              "0,4,8,12,16");
}

TEST_F(rocpd_schema_3_1_1_test, a_blob_of_an_unregistered_layout_is_rejected)
{
    start_writer();
    blob_event_data_t data;
    data.event     = event_data_t{};
    data.schema_id = 99;
    EXPECT_THROW(writer().insert_blob_event_data(data, scene().env), std::runtime_error);
    flush_and_open();
    EXPECT_EQ(count_rows("blob_event"), "0");
    EXPECT_EQ(count_rows("event"), "0");
}

TEST_F(rocpd_schema_3_1_1_test, a_blob_of_an_unregistered_process_is_rejected)
{
    start_writer();
    writer().register_blob_schema_info(blob_schema());
    const auto        bytes = blob_bytes();
    blob_event_data_t data;
    data.schema_id = k_blob_schema_id;
    data.blob      = bytes;
    auto env       = scene().env;
    env.process_id = 999;
    EXPECT_THROW(writer().insert_blob_event_data(data, env), std::runtime_error);
    flush_and_open();
    EXPECT_EQ(count_rows("blob_event"), "0");
}

TEST_F(rocpd_schema_3_1_1_test, the_bytes_of_a_blob_are_stored_as_they_are)
{
    start_writer();
    writer().register_blob_schema_info(blob_schema());
    // Zero bytes and a byte above 0x7f are not text.
    const std::array<std::byte, 6> bytes = { std::byte{ 0x00 }, std::byte{ 0x80 },
                                             std::byte{ 0x00 }, std::byte{ 0xff },
                                             std::byte{ 0x0a }, std::byte{ 0x00 } };
    blob_event_data_t              data;
    data.schema_id = k_blob_schema_id;
    data.blob      = bytes;
    writer().insert_blob_event_data(data, scene().env);
    flush_and_open();
    EXPECT_EQ(db().scalar("SELECT hex(blob) FROM " + table_name("blob_event")),
              "008000FF0A00");
    EXPECT_EQ(db().scalar("SELECT typeof(blob) FROM " + table_name("blob_event")),
              "blob");
}

TEST_F(rocpd_schema_3_1_1_test, an_empty_blob_is_an_empty_blob_and_not_null)
{
    start_writer();
    writer().register_blob_schema_info(blob_schema());
    blob_event_data_t data;
    data.schema_id = k_blob_schema_id;
    writer().insert_blob_event_data(data, scene().env);
    flush_and_open();
    EXPECT_EQ(db().scalar("SELECT typeof(blob) || length(blob) FROM " +
                          table_name("blob_event")),
              "blob0");
}

TEST_F(rocpd_schema_3_1_1_test, a_large_blob_is_stored_whole)
{
    start_writer();
    writer().register_blob_schema_info(blob_schema());
    const std::vector<std::byte> bytes(1 << 20, std::byte{ 0xab });
    blob_event_data_t            data;
    data.schema_id = k_blob_schema_id;
    data.blob      = bytes;
    writer().insert_blob_event_data(data, scene().env);
    flush_and_open();
    EXPECT_EQ(db().scalar("SELECT length(blob) FROM " + table_name("blob_event")),
              std::to_string(bytes.size()));
}

TEST_F(rocpd_schema_3_1_1_test, a_blob_event_can_have_a_parent_event)
{
    start_writer();
    writer().register_blob_schema_info(blob_schema());
    writer().insert_region_data(region("parent"), scene().env);
    blob_event_data_t data;
    data.schema_id             = k_blob_schema_id;
    data.event.parent_event_id = 0;
    writer().insert_blob_event_data(data, scene().env);
    flush_and_open();
    EXPECT_EQ(db().scalar("SELECT e.parent_id FROM " + table_name("blob_event") +
                          " b JOIN " + table_name("event") + " e ON e.id = b.event_id"),
              "0");
}

TEST_F(rocpd_schema_3_1_1_test, a_blob_event_with_an_unknown_parent_event_is_rejected)
{
    start_writer();
    writer().register_blob_schema_info(blob_schema());
    blob_event_data_t data;
    data.schema_id             = k_blob_schema_id;
    data.event.parent_event_id = 5;
    EXPECT_THROW(writer().insert_blob_event_data(data, scene().env), std::runtime_error);
    flush_and_open();
    EXPECT_EQ(count_rows("blob_event"), "0");
}

// ---- GPU PC samples and disassembly (3.1.0) -----------------------------------------

TEST_F(rocpd_schema_3_1_1_test, a_pc_sample_without_optional_values_leaves_them_empty)
{
    start_writer();
    auto env = scene().env;
    env.thread_id.reset();
    env.agent_id.reset();
    env.track_name.reset();  // a track belongs to a thread
    gpu_pc_sample_data_t data;
    data.timestamp = 42;
    writer().insert_gpu_pc_sample_data(data, env);
    flush_and_open();
    for(const char* column : { "tid",
                               "agent_id",
                               "dispatch_id",
                               "correlation_id",
                               "exec_mask",
                               "code_object_id",
                               "code_object_offset",
                               "wave_issued",
                               "inst_type",
                               "stall_reason",
                               "wave_count" })
    {
        EXPECT_EQ(db().scalar(std::string{ "SELECT " } + column + " FROM " +
                              table_name("gpu_pc_sample")),
                  "NULL")
            << column;
    }
    EXPECT_EQ(db().scalar("SELECT timestamp FROM " + table_name("gpu_pc_sample")), "42");
}

TEST_F(rocpd_schema_3_1_1_test, a_pc_sample_of_an_unknown_code_object_is_stored)
{
    start_writer();
    gpu_pc_sample_data_t data;
    data.code_object_id = 0;  // 0 is an unknown code object, and it has no foreign key
    data.code_object_offset = 8;
    writer().insert_gpu_pc_sample_data(data, scene().env);
    data.code_object_id = 99999;
    writer().insert_gpu_pc_sample_data(data, scene().env);
    flush_and_open();
    EXPECT_EQ(count_rows("gpu_pc_sample"), "2");
    EXPECT_TRUE(db().column("PRAGMA foreign_key_check").empty());
}

TEST_F(rocpd_schema_3_1_1_test, a_pc_sample_has_an_event_and_a_sample_on_the_track)
{
    start_writer();
    gpu_pc_sample_data_t data;
    data.timestamp = 777;
    writer().insert_gpu_pc_sample_data(data, scene().env);
    flush_and_open();
    EXPECT_EQ(db().scalar("SELECT COUNT(*) FROM " + table_name("gpu_pc_sample") +
                          " p JOIN " + table_name("event") + " e ON e.id = p.event_id"),
              "1");
    EXPECT_EQ(db().scalar("SELECT timestamp FROM " + table_name("sample")), "777");
}

TEST_F(rocpd_schema_3_1_1_test,
       a_pc_sample_of_an_unregistered_thread_or_agent_is_rejected)
{
    start_writer();
    auto env      = scene().env;
    env.thread_id = 999;
    EXPECT_THROW(writer().insert_gpu_pc_sample_data({}, env), std::runtime_error);
    env          = scene().env;
    env.agent_id = agent_unique_id_t{ "GPU", 99 };
    EXPECT_THROW(writer().insert_gpu_pc_sample_data({}, env), std::runtime_error);
    flush_and_open();
    EXPECT_EQ(count_rows("gpu_pc_sample"), "0");
    EXPECT_EQ(count_rows("event"), "0");
}

TEST_F(rocpd_schema_3_1_1_test, a_pc_sample_of_an_unregistered_process_is_rejected)
{
    start_writer();
    auto env       = scene().env;
    env.process_id = 999;
    EXPECT_THROW(writer().insert_gpu_pc_sample_data({}, env), std::runtime_error);
}

TEST_F(rocpd_schema_3_1_1_test, a_disassembly_without_values_is_stored_with_nulls)
{
    start_writer();
    writer().insert_disassembly_data({}, scene().env);
    writer().insert_disassembly_data({}, scene().env);
    flush_and_open();
    EXPECT_EQ(count_rows("disassembly_data"), "2");
    EXPECT_EQ(db().scalar("SELECT COUNT(*) FROM " + table_name("disassembly_data") +
                          " WHERE code_object_id IS NULL AND instruction IS NULL"),
              "2");
}

TEST_F(rocpd_schema_3_1_1_test, a_disassembly_of_one_program_counter_is_stored_once)
{
    start_writer();
    disassembly_data_t data;
    data.code_object_id     = 10;
    data.code_object_offset = 64;
    data.instruction        = "s_nop 0";
    writer().insert_disassembly_data(data, scene().env);
    data.instruction = "s_endpgm";
    EXPECT_NO_THROW(writer().insert_disassembly_data(data, scene().env));
    flush_and_open();
    EXPECT_EQ(count_rows("disassembly_data"), "1");
    EXPECT_EQ(db().scalar("SELECT instruction FROM " + table_name("disassembly_data")),
              "s_nop 0");
}

TEST_F(rocpd_schema_3_1_1_test, a_disassembly_of_another_offset_or_code_object_is_stored)
{
    start_writer();
    disassembly_data_t data;
    data.code_object_id     = 10;
    data.code_object_offset = 64;
    writer().insert_disassembly_data(data, scene().env);
    data.code_object_offset = 68;
    writer().insert_disassembly_data(data, scene().env);
    data.code_object_id = 11;
    writer().insert_disassembly_data(data, scene().env);
    flush_and_open();
    EXPECT_EQ(count_rows("disassembly_data"), "3");
}

TEST_F(rocpd_schema_3_1_1_test, a_disassembly_of_an_unregistered_process_is_rejected)
{
    start_writer();
    auto env       = scene().env;
    env.process_id = 999;
    EXPECT_THROW(writer().insert_disassembly_data({}, env), std::runtime_error);
    flush_and_open();
    EXPECT_EQ(count_rows("disassembly_data"), "0");
}

TEST_F(rocpd_schema_3_1_1_test, a_rejected_region_leaves_no_row_in_the_file)
{
    start_writer();
    auto data = region();
    data.name = {};
    EXPECT_THROW(writer().insert_region_data(data, scene().env), std::runtime_error);
    flush_and_open();
    EXPECT_EQ(count_rows("region"), "0");
    EXPECT_EQ(count_rows("event"), "0");
    EXPECT_EQ(count_rows("sample"), "0");
}

TEST_F(rocpd_schema_3_1_1_test, a_rejected_reading_leaves_no_row_in_the_file)
{
    start_writer();
    auto data              = reading();
    data.sample.track.name = "never-registered";
    EXPECT_ANY_THROW(writer().insert_pmc_event_data(data, scene().pmc.unique_id));
    flush_and_open();
    EXPECT_EQ(count_rows("pmc_event"), "0");
    EXPECT_EQ(count_rows("event"), "0");
}

}  // namespace
