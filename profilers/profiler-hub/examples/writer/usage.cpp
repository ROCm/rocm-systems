// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// How a program uses the writer when it selects API v1, and when it selects API v2.
// Every struct of each version is filled and written once. There is no check of the
// result here, only the calls.
//
// The version is selected with the header and the storage:
//
//   API v1:  #include <profiler-hub/cpp/writer/writer_v1.hpp>
//            writer_t{ std::move(storage) }
//   API v2:  #include <profiler-hub/cpp/writer/writer_v2.hpp>
//            writer_t<api_version::v2>{ std::move(storage) }
//
// A program that selects one version includes that header only. This file selects both,
// to show both in one place.
//
// show_ways_to_create has one example of each way to create a storage, a writer and a
// struct.
//
// A writer of one version does not take a struct of the other version. The method
// use_api_v1_writer_with_an_api_v2_struct shows that call. It is not compiled.
//
// The writer is made from a storage on the heap. A storage pointer gives the writer of
// API v1. The type names another version:
//   auto storage = std::make_unique<storage_t>(path, uuid, api_version::v1);
//   writer_t writer{ std::move(storage) };                    writer_t<api_version::v1>
//   auto storage = std::make_unique<storage_t>(path, uuid, api_version::v2);
//   writer_t<api_version::v2> writer{ std::move(storage) };
//
// The order of the calls is the order of the references between the records:
//   1. the context: node, process, thread, stream, queue, agent
//   2. code object and kernel symbol (they refer to the agent)
//   3. track (the samples of the events are on a track)
//   4. counters (they refer to the agent)
//   5. the data records, with a trace_environment_t that names the context

#include <profiler-hub/cpp/writer/writer_v1.hpp>
#include <profiler-hub/cpp/writer/writer_v2.hpp>

#include <sqlite3.h>

#include <array>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <utility>
#include <vector>

using namespace profiler_hub;

// ==== API v1 (schema 3.0.4) ===========================================================

void
use_api_v1(const std::string& path)
{
    // The storage makes a new file. The uuid is part of the names of the tables. A
    // storage pointer gives the writer of API v1.
    auto     storage = std::make_unique<storage_t>(path, "run", api_version::v1);
    writer_t writer{ std::move(storage) };

    // ---- 1. the context ------------------------------------------------------------
    api::v1::node_info_t node;
    node.node_id       = 1;
    node.hash          = 1111;  // unique for each node
    node.machine_id    = "machine-1";
    node.system_name   = "Linux";
    node.hostname      = "host";
    node.release       = "6.8";
    node.version       = "#1 SMP";
    node.hardware_name = "x86_64";
    node.domain_name   = "example.com";
    writer.register_node_info(node);

    api::v1::process_info_t process;
    process.pid         = 100;
    process.ppid        = 1;
    process.init        = 10;
    process.start       = 20;
    process.end         = 9000;
    process.fini        = 9100;
    process.command     = "./app";
    process.environment = R"({"HOME":"/root"})";
    process.node_id     = 1;
    process.extdata     = R"({"record":"process"})";
    writer.register_process_info(process);

    api::v1::thread_info_t thread;
    thread.thread_id         = 200;
    thread.parent_process_id = 100;
    thread.name              = "main";
    thread.start             = 20;
    thread.end               = 9000;
    thread.node_id           = 1;
    thread.process_id        = 100;
    thread.extdata           = R"({"record":"thread"})";
    writer.register_thread_info(thread);

    api::v1::stream_info_t stream;
    stream.stream_id  = 40;
    stream.name       = "stream 0";
    stream.node_id    = 1;
    stream.process_id = 100;
    stream.extdata    = R"({"record":"stream"})";
    writer.register_stream_info(stream);

    api::v1::queue_info_t queue;
    queue.queue_id   = 30;
    queue.name       = "queue 0";
    queue.node_id    = 1;
    queue.process_id = 100;
    queue.extdata    = R"({"record":"queue"})";
    writer.register_queue_info(queue);

    api::v1::agent_info_t gpu;
    gpu.unique_id      = { "GPU", 1 };  // type CPU, GPU or NIC, and an index
    gpu.absolute_index = 2;
    gpu.logical_index  = 3;
    gpu.uuid           = 0xabc1;
    gpu.name           = "gfx942";
    gpu.model_name     = "MI300";
    gpu.vendor_name    = "AMD";
    gpu.product_name   = "Instinct";
    gpu.user_name      = "gpu 0";
    gpu.node_id        = 1;
    gpu.process_id     = 100;
    gpu.extdata        = R"({"record":"gpu"})";
    writer.register_agent_info(gpu);

    // The CPU is an agent too: the source of a copy to the GPU.
    api::v1::agent_info_t cpu;
    cpu.unique_id      = { "CPU", 1 };
    cpu.absolute_index = 4;
    cpu.logical_index  = 5;
    cpu.uuid           = 0xabc2;
    cpu.name           = "host cpu";
    cpu.model_name     = "EPYC";
    cpu.vendor_name    = "AMD";
    cpu.product_name   = "EPYC 9004";
    cpu.user_name      = "cpu 0";
    cpu.node_id        = 1;
    cpu.process_id     = 100;
    cpu.extdata        = R"({"record":"cpu"})";
    writer.register_agent_info(cpu);

    // ---- 2. code object and kernel symbol ------------------------------------------
    api::v1::code_object_info_t code_object;
    code_object.id           = 10;
    code_object.uri          = "file:///app.hsaco";
    code_object.load_base    = 0x1000;
    code_object.load_size    = 0x2000;
    code_object.load_delta   = 16;
    code_object.storage_type = "FILE";
    code_object.node_id      = 1;
    code_object.process_id   = 100;
    code_object.agent_id     = gpu.unique_id;
    code_object.extdata      = R"({"record":"code_object"})";
    writer.register_code_object_info(code_object);

    api::v1::kernel_symbol_info_t symbol;
    symbol.id                        = 20;
    symbol.name                      = "gemm";
    symbol.display_name              = "gemm(float*)";
    symbol.kernel_object             = 0x3000;
    symbol.kernarg_segment_size      = 24;
    symbol.group_segment_size        = 64;
    symbol.private_segment_size      = 128;
    symbol.kernarg_segment_alignment = 16;
    symbol.accum_vgpr_count          = 8;
    symbol.sgpr_count                = 16;
    symbol.arch_vgpr_count           = 32;
    symbol.node_id                   = 1;
    symbol.process_id                = 100;
    symbol.code_obj_id               = 10;
    symbol.extdata                   = R"({"record":"symbol"})";
    writer.register_kernel_symbol_info(symbol);

    // ---- 3. the track --------------------------------------------------------------
    api::v1::track_info_t track;
    track.name       = "track";
    track.node_id    = 1;
    track.process_id = 100;
    track.thread_id  = 200;
    track.extdata    = R"({"record":"track"})";
    writer.register_track_info(track);

    // ---- 4. the counter ------------------------------------------------------------
    // In API v1 a counter has no location. The location is on each reading.
    api::v1::pmc_info_t counter;
    counter.unique_id        = { "GRBM_COUNT", gpu.unique_id };
    counter.target_arch      = "GPU";
    counter.event_code       = 1;
    counter.instance_id      = 2;
    counter.symbol           = "GRBM_COUNT";
    counter.description      = "GPU busy cycles";
    counter.long_description = "Number of GPU busy cycles";
    counter.component        = "GRBM";
    counter.units            = "cycles";
    counter.value_type       = "ABS";  // ABS, ACCUM or RELATIVE
    counter.block            = "GRBM";
    counter.expression       = "GRBM_COUNT";
    counter.is_constant      = 1;
    counter.is_derived       = 1;
    counter.spm_support      = 1;
    counter.node_id          = 1;
    counter.process_id       = 100;
    counter.extdata          = R"({"record":"counter"})";
    writer.register_pmc_info(counter);

    // ---- 5. the data records -------------------------------------------------------
    // The trace environment names the context of a record. Leave out what is not known.
    api::v1::trace_environment_t env;
    env.node_id    = 1;
    env.process_id = 100;
    env.thread_id  = 200;
    env.agent_id   = gpu.unique_id;
    env.stream_id  = 40;
    env.queue_id   = 30;
    env.track_name = "track";

    // The event: the call stack, the source lines and the ids that link records. Every
    // data record has an optional event.
    api::v1::program_counter_info_t program_counter;
    program_counter.function    = "main";
    program_counter.filename    = "app.cpp";
    program_counter.line_number = 42;

    api::v1::address_range_info_t address_range;
    address_range.address_base = 0x1000;
    address_range.address_low  = 0x1000;
    address_range.address_high = 0x2000;

    api::v1::stack_frame_t frame;  // the top of the stack is the first frame
    frame.program_counter = program_counter;
    frame.address_range   = address_range;

    api::v1::source_code_info_t source_code;
    source_code.filename                   = "app.cpp";
    source_code.starting_line_number       = 41;
    source_code.source_code_lines          = { "int a = 1;", "hipMalloc(&p, n);" };
    source_code.assembly_instruction_lines = { "s_nop 0" };

    api::v1::line_info_entry_t line_info;
    line_info.source_code     = source_code;
    line_info.program_counter = program_counter;
    line_info.address_range   = address_range;

    api::v1::event_data_t event;
    event.stack_id        = 2;
    event.parent_stack_id = 1;
    event.correlation_id  = 7;
    event.event_category  = "HIP_API";
    event.extdata         = R"({"record":"event"})";
    event.call_stack.push_back(frame);
    event.line_info_list.push_back(line_info);

    // A region, with arguments. The arguments need an event.
    api::v1::arg_data_t arg;
    arg.position = 0;
    arg.type     = "size_t";
    arg.name     = "size";
    arg.value    = "1024";
    arg.extdata  = R"({"record":"arg"})";

    api::v1::arg_data_t flags;  // the second argument: position 1
    flags.position = 1;
    flags.type     = "unsigned int";
    flags.name     = "flags";
    flags.value    = "0x2";
    flags.extdata  = R"({"record":"flags"})";

    api::v1::arg_data_t stream_arg;  // names a stream by its row in the stream table
    stream_arg.position = 2;
    stream_arg.type     = "hipStream_t";
    stream_arg.name     = "stream";
    stream_arg.value    = "0x0";
    stream_arg.extdata  = R"({"stream_id":0})";

    api::v1::region_data_t region;
    region.name            = "hipMalloc";
    region.start_timestamp = 1000;
    region.end_timestamp   = 2000;
    region.event           = event;
    region.args.push_back(arg);
    region.args.push_back(flags);
    region.args.push_back(stream_arg);
    region.extdata = R"({"record":"region"})";
    writer.insert_region_data(region, env);

    // A kernel dispatch. The queue, the code object and the kernel symbol are the ones
    // that were registered.
    api::v1::kernel_dispatch_data_t dispatch;
    dispatch.event                = event;
    dispatch.dispatch_id          = 1;
    dispatch.start_timestamp      = 2100;
    dispatch.end_timestamp        = 2900;
    dispatch.kernel_symbol_id     = 20;
    dispatch.code_object_id       = 10;
    dispatch.private_segment_size = 128;
    dispatch.group_segment_size   = 64;
    dispatch.workgroup_size_x     = 256;
    dispatch.workgroup_size_y     = 1;
    dispatch.workgroup_size_z     = 1;
    dispatch.grid_size_x          = 1024;
    dispatch.grid_size_y          = 1;
    dispatch.grid_size_z          = 1;
    dispatch.name                 = "gemm";
    dispatch.graph_exec_id        = 5;  // the graph of the launch below
    dispatch.graph_node_id        = 1;
    dispatch.extdata              = R"({"record":"dispatch"})";
    writer.insert_kernel_dispatch_data(dispatch, env);

    // A memory copy.
    api::v1::memory_copy_data_t copy;
    copy.event           = event;
    copy.start_timestamp = 3000;
    copy.end_timestamp   = 3100;
    copy.dst_agent_id    = gpu.unique_id;
    copy.dst_address     = 0x7000;
    copy.src_agent_id    = api::v1::agent_unique_id_t{ "CPU", 1 };
    copy.src_address     = 0x5000;
    copy.size            = 4096;
    copy.name            = "MEMORY_COPY_HOST_TO_DEVICE";
    copy.region_name     = "hipMemcpy";
    copy.graph_exec_id   = 5;
    copy.graph_node_id   = 2;
    copy.extdata         = R"({"record":"copy"})";
    writer.insert_memory_copy_data(copy, env);

    // A memory allocation. The type is ALLOC, FREE, REALLOC or RECLAIM.
    api::v1::memory_alloc_data_t allocation;
    allocation.event           = event;
    allocation.type            = "ALLOC";
    allocation.level           = "REAL";
    allocation.start_timestamp = 3200;
    allocation.end_timestamp   = 3300;
    allocation.address         = 0x7000;
    allocation.size            = 4096;
    allocation.extdata         = R"({"record":"allocation"})";
    writer.insert_memory_alloc_data(allocation, env);

    // Scratch memory: an allocation with level SCRATCH. The flags are in the extdata.
    api::v1::memory_alloc_data_t scratch;
    scratch.event           = event;
    scratch.type            = "ALLOC";
    scratch.level           = "SCRATCH";
    scratch.start_timestamp = 3250;
    scratch.end_timestamp   = 3280;
    scratch.address         = 0x9000;
    scratch.size            = 1024;
    scratch.extdata         = R"({"flags":4})";
    writer.insert_memory_alloc_data(scratch, env);

    // A graph launch.
    api::v1::graph_launch_data_t graph;
    graph.event                 = event;
    graph.start_timestamp       = 3400;
    graph.end_timestamp         = 3500;
    graph.graph_exec_id         = 5;
    graph.kernel_dispatch_count = 1;
    graph.extdata               = R"({"record":"graph"})";
    writer.insert_graph_launch_data(graph, env);

    // A HIP event.
    api::v1::hip_event_data_t hip_event;
    hip_event.event            = event;
    hip_event.start_timestamp  = 3600;
    hip_event.end_timestamp    = 3700;
    hip_event.name             = "hipEventRecord";
    hip_event.hip_event_handle = 0xabc;
    hip_event.source_queue_id  = 30;
    hip_event.extdata          = R"({"record":"hip_event"})";
    writer.insert_hip_event_data(hip_event, env);

    // Counter readings of the kernel dispatch above. The reading gives the dispatch_id,
    // so it is stored on the event of the dispatch (it has no event of its own). The
    // dispatch is inserted first, with an event.
    //
    // A plain reading: the views counters_collection and pmc_events have it.
    api::v1::pmc_event_data_t reading;
    reading.dispatch_id = 1;
    reading.value       = 3.5;
    reading.extdata     = R"({"record":"reading"})";
    writer.insert_pmc_event_data(reading, counter.unique_id);

    // A streaming (SPM) reading: it has a location (xcc, shader_engine, instance) and a
    // sample, the point in time on a track. The view spm_counters has it.
    api::v1::pmc_event_data_t streaming_reading;
    streaming_reading.dispatch_id             = 1;
    streaming_reading.value                   = 7.25;
    streaming_reading.xcc                     = 1;
    streaming_reading.shader_engine           = 2;
    streaming_reading.instance                = 3;
    streaming_reading.sample.timestamp        = 2500;
    streaming_reading.sample.track.name       = "track";
    streaming_reading.sample.track.node_id    = 1;
    streaming_reading.sample.track.process_id = 100;
    streaming_reading.sample.track.thread_id  = 200;
    streaming_reading.extdata                 = R"({"record":"streaming_reading"})";
    streaming_reading.sample.extdata          = R"({"record":"sample"})";
    writer.insert_pmc_event_data(streaming_reading, counter.unique_id);

    // Write what is in memory to the file.
    writer.flush_in_memory_data_to_disk();
}

// ==== API v2 (schema 3.1.1) ===========================================================

void
use_api_v2(const std::string& path)
{
    auto storage = std::make_unique<storage_t>(path, "run", api_version::v2);
    writer_t<api_version::v2> writer{ std::move(storage) };

    // ---- 1. the context: the same structs as in API v1 -----------------------------
    api::v2::node_info_t node;
    node.node_id       = 1;
    node.hash          = 1111;
    node.machine_id    = "machine-1";
    node.system_name   = "Linux";
    node.hostname      = "host";
    node.release       = "6.8";
    node.version       = "#1 SMP";
    node.hardware_name = "x86_64";
    node.domain_name   = "example.com";
    writer.register_node_info(node);

    api::v2::process_info_t process;
    process.pid         = 100;
    process.ppid        = 1;
    process.init        = 10;
    process.start       = 20;
    process.end         = 9000;
    process.fini        = 9100;
    process.command     = "./app";
    process.environment = R"({"HOME":"/root"})";
    process.node_id     = 1;
    writer.register_process_info(process);

    api::v2::thread_info_t thread;
    thread.thread_id         = 200;
    thread.parent_process_id = 100;
    thread.name              = "main";
    thread.start             = 20;
    thread.end               = 9000;
    thread.node_id           = 1;
    thread.process_id        = 100;
    writer.register_thread_info(thread);

    api::v2::stream_info_t stream;
    stream.stream_id  = 40;
    stream.name       = "stream 0";
    stream.node_id    = 1;
    stream.process_id = 100;
    writer.register_stream_info(stream);

    api::v2::queue_info_t queue;
    queue.queue_id   = 30;
    queue.name       = "queue 0";
    queue.node_id    = 1;
    queue.process_id = 100;
    writer.register_queue_info(queue);

    api::v2::agent_info_t gpu;
    gpu.unique_id      = { "GPU", 0 };
    gpu.absolute_index = 0;
    gpu.logical_index  = 0;
    gpu.name           = "gfx942";
    gpu.model_name     = "MI300";
    gpu.vendor_name    = "AMD";
    gpu.product_name   = "Instinct";
    gpu.node_id        = 1;
    gpu.process_id     = 100;
    writer.register_agent_info(gpu);

    // The CPU is an agent too: the source of a copy to the GPU.
    api::v2::agent_info_t cpu;
    cpu.unique_id  = { "CPU", 0 };
    cpu.name       = "host cpu";
    cpu.node_id    = 1;
    cpu.process_id = 100;
    writer.register_agent_info(cpu);

    // ---- 2. code object and kernel symbol ------------------------------------------
    api::v2::code_object_info_t code_object;
    code_object.id           = 10;
    code_object.uri          = "file:///app.hsaco";
    code_object.load_base    = 0x1000;
    code_object.load_size    = 0x2000;
    code_object.storage_type = "FILE";
    code_object.node_id      = 1;
    code_object.process_id   = 100;
    code_object.agent_id     = gpu.unique_id;
    writer.register_code_object_info(code_object);

    api::v2::kernel_symbol_info_t symbol;
    symbol.id                   = 20;
    symbol.name                 = "gemm";
    symbol.display_name         = "gemm(float*)";
    symbol.kernel_object        = 0x3000;
    symbol.kernarg_segment_size = 24;
    symbol.group_segment_size   = 64;
    symbol.private_segment_size = 0;
    symbol.sgpr_count           = 16;
    symbol.arch_vgpr_count      = 32;
    symbol.node_id              = 1;
    symbol.process_id           = 100;
    symbol.code_obj_id          = 10;
    writer.register_kernel_symbol_info(symbol);

    // ---- 3. the track --------------------------------------------------------------
    api::v2::track_info_t track;
    track.name       = "track";
    track.node_id    = 1;
    track.process_id = 100;
    track.thread_id  = 200;
    writer.register_track_info(track);

    // ---- 4. the counters -----------------------------------------------------------
    // A counter without a location.
    api::v2::pmc_info_t counter;
    counter.unique_id   = { "GRBM_COUNT", gpu.unique_id };
    counter.target_arch = "GPU";
    counter.event_code  = 1;
    counter.symbol      = "GRBM_COUNT";
    counter.description = "GPU busy cycles";
    counter.value_type  = "ABS";
    counter.node_id     = 1;
    counter.process_id  = 100;
    writer.register_pmc_info(counter);

    // A counter with a location. In API v2 the location is part of the counter. The same
    // counter at another location is another counter.
    api::v2::pmc_location_t location;
    location.xcc           = 1;
    location.shader_engine = 2;
    location.shader_array  = 0;
    location.wgp           = 3;
    location.instance      = 3;

    api::v2::pmc_info_t located_counter;
    located_counter.unique_id          = { "SQ_WAVES", gpu.unique_id };
    located_counter.unique_id.location = location;
    located_counter.target_arch        = "GPU";
    located_counter.event_code         = 2;
    located_counter.symbol             = "SQ_WAVES";
    located_counter.value_type         = "ABS";
    located_counter.spm_support        = 1;
    located_counter.node_id            = 1;
    located_counter.process_id         = 100;
    writer.register_pmc_info(located_counter);

    // ---- 5. the data records -------------------------------------------------------
    api::v2::trace_environment_t env;
    env.node_id    = 1;
    env.process_id = 100;
    env.thread_id  = 200;
    env.agent_id   = gpu.unique_id;
    env.stream_id  = 40;
    env.queue_id   = 30;
    env.track_name = "track";

    // The event is the same as in API v1, and API v2 adds the parent: the row of an
    // event that was inserted before. The first event is row 0.
    api::v2::program_counter_info_t program_counter;
    program_counter.function    = "main";
    program_counter.filename    = "app.cpp";
    program_counter.line_number = 42;

    api::v2::address_range_info_t address_range;
    address_range.address_base = 0x1000;
    address_range.address_low  = 0x1000;
    address_range.address_high = 0x2000;

    api::v2::stack_frame_t frame;
    frame.program_counter = program_counter;
    frame.address_range   = address_range;

    api::v2::source_code_info_t source_code;
    source_code.filename                   = "app.cpp";
    source_code.starting_line_number       = 41;
    source_code.source_code_lines          = { "int a = 1;", "hipMalloc(&p, n);" };
    source_code.assembly_instruction_lines = { "s_nop 0" };

    api::v2::line_info_entry_t line_info;
    line_info.source_code     = source_code;
    line_info.program_counter = program_counter;
    line_info.address_range   = address_range;

    api::v2::event_data_t event;
    event.stack_id        = 1;
    event.parent_stack_id = 0;
    event.correlation_id  = 7;
    event.event_category  = "HIP_API";
    event.call_stack.push_back(frame);
    event.line_info_list.push_back(line_info);

    api::v2::arg_data_t arg;
    arg.position = 0;
    arg.type     = "size_t";
    arg.name     = "size";
    arg.value    = "1024";

    // The first event of the file: row 0.
    api::v2::region_data_t region;
    region.name            = "hipMalloc";
    region.start_timestamp = 1000;
    region.end_timestamp   = 2000;
    region.event           = event;
    region.args.push_back(arg);
    writer.insert_region_data(region, env);

    // A region inside the first region: its parent is row 0.
    api::v2::region_data_t child = region;
    child.name                   = "hipMemcpy";
    child.start_timestamp        = 1100;
    child.end_timestamp          = 1900;
    child.args.clear();
    child.event->parent_event_id = 0;
    writer.insert_region_data(child, env);

    // A reading of the counter without a location.
    api::v2::pmc_event_data_t reading;
    reading.value                   = 3.5;
    reading.sample.timestamp        = 1500;
    reading.sample.track.name       = "track";
    reading.sample.track.node_id    = 1;
    reading.sample.track.process_id = 100;
    reading.sample.track.thread_id  = 200;
    writer.insert_pmc_event_data(reading, counter.unique_id);

    // A reading of the counter with a location. The reading has no location, and it
    // needs an event. The counter is found by its unique_id, with the location.
    api::v2::pmc_event_data_t located_reading = reading;
    located_reading.event                     = event;
    located_reading.value                     = 12;
    writer.insert_pmc_event_data(located_reading, located_counter.unique_id);

    // A kernel dispatch has `pipe_id` (schema 3.1.1) and is otherwise the same as in API
    // v1. A memory copy, a memory allocation, a graph launch and a HIP event are the same
    // as in API v1, with the structs of API v2.
    api::v2::kernel_dispatch_data_t dispatch;
    dispatch.event              = event;
    dispatch.dispatch_id        = 1;
    dispatch.start_timestamp    = 2100;
    dispatch.end_timestamp      = 2900;
    dispatch.kernel_symbol_id   = 20;
    dispatch.code_object_id     = 10;
    dispatch.group_segment_size = 64;
    dispatch.workgroup_size_x   = 256;
    dispatch.workgroup_size_y   = 1;
    dispatch.workgroup_size_z   = 1;
    dispatch.grid_size_x        = 1024;
    dispatch.grid_size_y        = 1;
    dispatch.grid_size_z        = 1;
    dispatch.name               = "gemm";
    dispatch.pipe_id            = 0;  // -1: unknown
    writer.insert_kernel_dispatch_data(dispatch, env);

    api::v2::memory_copy_data_t copy;
    copy.event           = event;
    copy.start_timestamp = 3000;
    copy.end_timestamp   = 3100;
    copy.dst_agent_id    = gpu.unique_id;
    copy.dst_address     = 0x7000;
    copy.src_agent_id    = api::v2::agent_unique_id_t{ "CPU", 0 };
    copy.src_address     = 0x5000;
    copy.size            = 4096;
    copy.name            = "MEMORY_COPY_HOST_TO_DEVICE";
    copy.region_name     = "hipMemcpy";
    writer.insert_memory_copy_data(copy, env);

    api::v2::memory_alloc_data_t allocation;
    allocation.event           = event;
    allocation.type            = "ALLOC";
    allocation.level           = "REAL";
    allocation.start_timestamp = 3200;
    allocation.end_timestamp   = 3300;
    allocation.address         = 0x7000;
    allocation.size            = 4096;
    writer.insert_memory_alloc_data(allocation, env);

    api::v2::graph_launch_data_t graph;
    graph.event                 = event;
    graph.start_timestamp       = 3400;
    graph.end_timestamp         = 3500;
    graph.graph_exec_id         = 5;
    graph.kernel_dispatch_count = 1;
    writer.insert_graph_launch_data(graph, env);

    api::v2::hip_event_data_t hip_event;
    hip_event.event            = event;
    hip_event.start_timestamp  = 3600;
    hip_event.end_timestamp    = 3700;
    hip_event.name             = "hipEventRecord";
    hip_event.hip_event_handle = 0xabc;
    hip_event.source_queue_id  = 30;
    writer.insert_hip_event_data(hip_event, env);

    // Binary blobs (schema 3.1.0): the layout of a blob, its fields, and the blob.
    api::v2::blob_schema_info_t blob_schema;
    blob_schema.id           = 1;  // chosen by the client
    blob_schema.node_id      = 1;
    blob_schema.process_id   = 100;
    blob_schema.name         = "wave_state";
    blob_schema.source_table = "rocpd_blob_event";
    blob_schema.description  = "State of a wave";
    blob_schema.byte_order   = "little";
    blob_schema.alignment    = 4;
    blob_schema.struct_size  = 8;
    blob_schema.version      = 1;
    writer.register_blob_schema_info(blob_schema);

    api::v2::blob_field_info_t blob_field;
    blob_field.schema_id   = 1;
    blob_field.name        = "pc";
    blob_field.offset      = 0;
    blob_field.size        = 8;
    blob_field.data_type   = "uint64";
    blob_field.is_signed   = false;
    blob_field.description = "Program counter";
    writer.register_blob_field_info(blob_field);

    const std::array<std::byte, 8> bytes{};
    api::v2::blob_event_data_t     blob_event;
    blob_event.event     = event;
    blob_event.schema_id = 1;
    blob_event.blob      = bytes;
    writer.insert_blob_event_data(blob_event, env);

    // A GPU PC sample (schema 3.1.0) and the instruction at its program counter.
    api::v2::gpu_pc_sample_data_t pc_sample;
    pc_sample.event              = event;
    pc_sample.timestamp          = 2500;
    pc_sample.dispatch_id        = 1;
    pc_sample.correlation_id     = 7;
    pc_sample.exec_mask          = "0xffffffff";
    pc_sample.code_object_id     = 10;
    pc_sample.code_object_offset = 0x40;
    pc_sample.wave_issued        = 1;
    pc_sample.inst_type          = 2;
    pc_sample.stall_reason       = 0;
    pc_sample.wave_count         = 4;
    writer.insert_gpu_pc_sample_data(pc_sample, env);

    api::v2::disassembly_data_t disassembly;
    disassembly.code_object_id     = 10;
    disassembly.code_object_offset = 0x40;
    disassembly.instruction        = "s_nop 0";
    disassembly.comment            = "padding";
    writer.insert_disassembly_data(disassembly, env);

    writer.flush_in_memory_data_to_disk();
}

// ==== The minimum values of each writer call ==========================================
//
// Only what a call needs. Every other field keeps its default: 0, empty, "{}" or no
// value. Start a struct with `{}` so that the fields without a default are 0.
//
// The context is the same in both versions: its structs and calls are on writer_base.

// Registers the smallest context that every data record can refer to, and returns the
// trace environment that names it.
api::common::trace_environment_t
register_minimal_context(writer_base& writer)
{
    api::common::node_info_t node{};
    node.node_id    = 1;  // a node needs an id, a hash and a machine_id
    node.hash       = 1;
    node.machine_id = "machine";
    writer.register_node_info(node);

    api::common::process_info_t process{};
    process.pid     = 100;
    process.node_id = 1;
    writer.register_process_info(process);

    api::common::thread_info_t thread{};
    thread.thread_id  = 200;
    thread.node_id    = 1;
    thread.process_id = 100;
    writer.register_thread_info(thread);

    api::common::stream_info_t stream{};
    stream.stream_id  = 40;
    stream.node_id    = 1;
    stream.process_id = 100;
    writer.register_stream_info(stream);

    api::common::queue_info_t queue{};
    queue.queue_id   = 30;
    queue.node_id    = 1;
    queue.process_id = 100;
    writer.register_queue_info(queue);

    api::common::agent_info_t agent{};
    agent.unique_id  = { "GPU", 0 };  // the type (CPU, GPU or NIC) and an index
    agent.node_id    = 1;
    agent.process_id = 100;
    writer.register_agent_info(agent);

    api::common::code_object_info_t code_object{};
    code_object.id         = 10;
    code_object.node_id    = 1;
    code_object.process_id = 100;
    code_object.agent_id   = agent.unique_id;
    writer.register_code_object_info(code_object);

    api::common::kernel_symbol_info_t symbol{};
    symbol.id          = 20;
    symbol.code_obj_id = 10;
    symbol.node_id     = 1;
    symbol.process_id  = 100;
    writer.register_kernel_symbol_info(symbol);

    // The sample of an event is on a track.
    api::common::track_info_t track{};
    track.name       = "track";
    track.node_id    = 1;
    track.process_id = 100;
    track.thread_id  = 200;
    writer.register_track_info(track);

    // The data records name this context. A call needs the node and the process. The
    // thread is needed by a region and a kernel dispatch. The agent, the queue and the
    // stream are needed by a kernel dispatch.
    api::common::trace_environment_t env;
    env.node_id    = 1;
    env.process_id = 100;
    env.thread_id  = 200;
    env.agent_id   = agent.unique_id;
    env.queue_id   = 30;
    env.stream_id  = 40;
    return env;
}

void
use_api_v1_minimal(const std::string& path)
{
    writer_t writer{ std::make_unique<storage_t>(path, "run", api_version::v1) };

    const auto env   = register_minimal_context(writer);
    const auto agent = *env.agent_id;

    // A counter: its identity (the name and the agent), the symbol, and the node and
    // process.
    api::v1::pmc_info_t counter{};
    counter.unique_id  = { "COUNTER", agent };
    counter.symbol     = "COUNTER";
    counter.node_id    = 1;
    counter.process_id = 100;
    writer.register_pmc_info(counter);

    // A region: a name and the times. The event is optional.
    api::v1::region_data_t region{};
    region.name            = "region";
    region.start_timestamp = 1;
    region.end_timestamp   = 2;
    writer.insert_region_data(region, env);

    // A kernel dispatch: its id, the times, and the code object and the kernel symbol
    // that were registered.
    api::v1::kernel_dispatch_data_t dispatch{};
    dispatch.dispatch_id      = 1;
    dispatch.start_timestamp  = 1;
    dispatch.end_timestamp    = 2;
    dispatch.kernel_symbol_id = 20;
    dispatch.code_object_id   = 10;
    writer.insert_kernel_dispatch_data(dispatch, env);

    // A memory copy: the times, the size and a name. The agents are optional.
    api::v1::memory_copy_data_t copy{};
    copy.start_timestamp = 1;
    copy.end_timestamp   = 2;
    copy.size            = 8;
    copy.name            = "copy";
    writer.insert_memory_copy_data(copy, env);

    // A memory allocation: the times and the size.
    api::v1::memory_alloc_data_t allocation{};
    allocation.start_timestamp = 1;
    allocation.end_timestamp   = 2;
    allocation.size            = 8;
    writer.insert_memory_alloc_data(allocation, env);

    // A graph launch: the times and the graph.
    api::v1::graph_launch_data_t graph{};
    graph.start_timestamp = 1;
    graph.end_timestamp   = 2;
    graph.graph_exec_id   = 5;
    writer.insert_graph_launch_data(graph, env);

    // A HIP event: a name and the times.
    api::v1::hip_event_data_t hip_event{};
    hip_event.name            = "hipEventRecord";
    hip_event.start_timestamp = 1;
    hip_event.end_timestamp   = 2;
    writer.insert_hip_event_data(hip_event, env);

    // A counter reading: the value, and the counter it belongs to.
    api::v1::pmc_event_data_t reading{};
    reading.value = 1.0;
    writer.insert_pmc_event_data(reading, counter.unique_id);

    writer.flush_in_memory_data_to_disk();
}

void
use_api_v2_minimal(const std::string& path)
{
    // The writer on the heap.
    auto writer_on_heap = std::make_unique<writer_t<api_version::v2>>(
        std::make_unique<storage_t>(path, "run", api_version::v2));
    auto& writer = *writer_on_heap;

    const auto env   = register_minimal_context(writer);
    const auto agent = *env.agent_id;

    api::v2::pmc_info_t counter{};
    counter.unique_id  = { "COUNTER", agent };
    counter.symbol     = "COUNTER";
    counter.node_id    = 1;
    counter.process_id = 100;
    writer.register_pmc_info(counter);

    api::v2::region_data_t region{};
    region.name            = "region";
    region.start_timestamp = 1;
    region.end_timestamp   = 2;
    writer.insert_region_data(region, env);

    api::v2::pmc_event_data_t reading{};
    reading.value = 1.0;
    writer.insert_pmc_event_data(reading, counter.unique_id);

    // The records of API v1 have the same minimum as in API v1.
    api::v2::kernel_dispatch_data_t dispatch{};
    dispatch.dispatch_id      = 1;
    dispatch.start_timestamp  = 1;
    dispatch.end_timestamp    = 2;
    dispatch.kernel_symbol_id = 20;
    dispatch.code_object_id   = 10;
    writer.insert_kernel_dispatch_data(dispatch, env);

    api::v2::memory_copy_data_t copy{};
    copy.start_timestamp = 1;
    copy.end_timestamp   = 2;
    copy.size            = 8;
    copy.name            = "copy";
    writer.insert_memory_copy_data(copy, env);

    api::v2::memory_alloc_data_t allocation{};
    allocation.start_timestamp = 1;
    allocation.end_timestamp   = 2;
    allocation.size            = 8;
    writer.insert_memory_alloc_data(allocation, env);

    api::v2::graph_launch_data_t graph{};
    graph.start_timestamp = 1;
    graph.end_timestamp   = 2;
    graph.graph_exec_id   = 5;
    writer.insert_graph_launch_data(graph, env);

    api::v2::hip_event_data_t hip_event{};
    hip_event.name            = "hipEventRecord";
    hip_event.start_timestamp = 1;
    hip_event.end_timestamp   = 2;
    writer.insert_hip_event_data(hip_event, env);

    // A blob layout: an id of your choice, the node and the process, a name and the table
    // the blob describes. A field: the layout, a name and a type. A blob: the layout and
    // the bytes.
    api::v2::blob_schema_info_t blob_schema{};
    blob_schema.id           = 1;
    blob_schema.node_id      = 1;
    blob_schema.process_id   = 100;
    blob_schema.name         = "layout";
    blob_schema.source_table = "rocpd_blob_event";
    writer.register_blob_schema_info(blob_schema);

    api::v2::blob_field_info_t blob_field{};
    blob_field.schema_id = 1;
    blob_field.name      = "value";
    blob_field.data_type = "uint64";
    writer.register_blob_field_info(blob_field);

    const std::array<std::byte, 8> bytes{};
    api::v2::blob_event_data_t     blob_event{};
    blob_event.schema_id = 1;
    blob_event.blob      = bytes;
    writer.insert_blob_event_data(blob_event, env);

    // A GPU PC sample: a time. A disassembly needs nothing but the environment.
    api::v2::gpu_pc_sample_data_t pc_sample{};
    pc_sample.timestamp = 1;
    writer.insert_gpu_pc_sample_data(pc_sample, env);

    writer.insert_disassembly_data(api::v2::disassembly_data_t{}, env);

    writer.flush_in_memory_data_to_disk();
}

// ==== One example of each way to create a storage, a writer and a struct ==============

// Each object is written to its own file under `dir`. API v2 uses the same forms with
// api_version::v2, writer_t<api_version::v2> and api::v2.
void
show_ways_to_create(const std::filesystem::path& dir)
{
    const auto file = [&](const char* name) { return (dir / name).string(); };

    // ---- storage: two ways ---------------------------------------------------------
    // Two arguments. The schema is the schema of API v1.
    storage_t two_arguments{ file("storage_two_arguments.db"), "run" };

    // Three arguments. The enum names the version.
    storage_t with_enum{ file("storage_with_enum.db"), "run", api_version::v1 };

    std::cout << "storage, two arguments: schema "
              << two_arguments.get_writer_schema_version().to_string() << "\n"
              << "storage, with the enum: schema "
              << with_enum.get_writer_schema_version().to_string() << "\n";

    // ---- writer: three ways --------------------------------------------------------
    // A storage pointer gives the writer of API v1.
    auto storage_pointer = std::make_unique<storage_t>(
        file("writer_from_pointer.db"), "run", api_version::v1);
    writer_t writer_from_pointer{ std::move(storage_pointer) };

    // The type names the version. The storage must be created for the same version.
    auto storage_of_v2 =
        std::make_unique<storage_t>(file("writer_of_v2.db"), "run", api_version::v2);
    writer_t<api_version::v2> writer_of_v2{ std::move(storage_of_v2) };

    // The same, on the heap.
    auto writer_on_heap = std::make_unique<writer_t<api_version::v1>>(
        std::make_unique<storage_t>(file("writer_on_heap.db"), "run", api_version::v1));

    // ---- struct: four ways, all api::v1::region_data_t ----------------------------
    // Declare it, then set the fields.
    api::v1::region_data_t by_fields;
    by_fields.name            = "by fields";
    by_fields.start_timestamp = 1;
    by_fields.end_timestamp   = 2;

    // Value-initialize it, then set the fields that the call needs.
    api::v1::region_data_t by_value{};
    by_value.name            = "by value";
    by_value.start_timestamp = 3;
    by_value.end_timestamp   = 4;

    // Designated initializers, in the order of the fields of the struct.
    api::v1::region_data_t by_designated{ .start_timestamp = 5,
                                          .end_timestamp   = 6,
                                          .name            = "by designated" };

    // A copy of another struct.
    api::v1::region_data_t by_copy = by_fields;
    by_copy.name                   = "by copy";

    const auto env = register_minimal_context(writer_from_pointer);
    writer_from_pointer.insert_region_data(by_fields, env);
    writer_from_pointer.insert_region_data(by_value, env);
    writer_from_pointer.insert_region_data(by_designated, env);
    writer_from_pointer.insert_region_data(by_copy, env);

    writer_from_pointer.flush_in_memory_data_to_disk();
    writer_of_v2.flush_in_memory_data_to_disk();
    writer_on_heap->flush_in_memory_data_to_disk();
}

// ==== A writer of API v1 and a struct of API v2 =======================================

// This method is not compiled. The last call does not compile: the writer of API v1
// takes api::v1::region_data_t, and the region here is api::v2::region_data_t.
//
//   error: cannot convert 'profiler_hub::api::v2::region_data_t' to
//     'const profiler_hub::writer_t<profiler_hub::api_version::v1>::region_data_t&'
//     {aka 'const profiler_hub::api::v1::region_data_t&'}
//
// Two changes make it compile. Open the storage with api_version::v2 and make a
// writer_t<api_version::v2> (include writer_v2.hpp), or build the region with
// api::v1::region_data_t and drop parent_event_id.
#if 0
void
use_api_v1_writer_with_an_api_v2_struct(const std::string& path)
{
    auto     storage = std::make_unique<storage_t>(path, "run", api_version::v1);
    writer_t writer{ std::move(storage) };

    api::v1::node_info_t node;
    node.node_id    = 1;
    node.hash       = 1111;
    node.machine_id = "machine-1";
    writer.register_node_info(node);

    api::v1::process_info_t process;
    process.pid     = 100;
    process.node_id = 1;
    writer.register_process_info(process);

    api::v1::thread_info_t thread;
    thread.thread_id         = 200;
    thread.parent_process_id = 100;
    thread.node_id           = 1;
    writer.register_thread_info(thread);

    api::v1::trace_environment_t env;
    env.node_id    = 1;
    env.process_id = 100;
    env.thread_id  = 200;
    env.track_name = "track";

    // The event and the region are the structs of API v2. parent_event_id is a field
    // of API v2 only.
    api::v2::event_data_t event;
    event.stack_id        = 1;
    event.parent_stack_id = 0;
    event.correlation_id  = 7;
    event.event_category  = "HIP_API";
    event.parent_event_id = 0;

    api::v2::arg_data_t arg;
    arg.position = 0;
    arg.type     = "size_t";
    arg.name     = "size";
    arg.value    = "1024";

    api::v2::region_data_t region;
    region.name            = "hipMalloc";
    region.start_timestamp = 1000;
    region.end_timestamp   = 2000;
    region.event           = event;
    region.args.push_back(arg);

    writer.insert_region_data(region, env);

    writer.flush_in_memory_data_to_disk();
}
#endif

// ==== The content of a file ===========================================================

// Writes every table of the file at `path` to a text file next to this program: the
// table name, the columns, and the rows. A column is separated by " | ". The text file
// is named after the file: v1.db gives v1_content.txt. The file is opened read-only.
void
print_db_content(const std::string& path)
{
    const auto binary_dir = std::filesystem::read_symlink("/proc/self/exe").parent_path();
    const auto text_path =
        binary_dir / (std::filesystem::path{ path }.stem().string() + "_content.txt");
    std::ofstream out{ text_path };

    sqlite3* db = nullptr;
    sqlite3_open_v2(path.c_str(), &db, SQLITE_OPEN_READONLY, nullptr);

    // The names of the tables.
    std::vector<std::string> tables;
    sqlite3_stmt*            statement = nullptr;
    sqlite3_prepare_v2(db,
                       "SELECT name FROM sqlite_master WHERE type = 'table' "
                       "AND name NOT LIKE 'sqlite_%' ORDER BY name",
                       -1,
                       &statement,
                       nullptr);
    while(sqlite3_step(statement) == SQLITE_ROW)
        tables.emplace_back(
            reinterpret_cast<const char*>(sqlite3_column_text(statement, 0)));
    sqlite3_finalize(statement);

    for(const auto& table : tables)
    {
        sqlite3_prepare_v2(
            db, ("SELECT * FROM \"" + table + "\"").c_str(), -1, &statement, nullptr);
        const int columns = sqlite3_column_count(statement);

        out << "\n---- " << table << " ----\n";
        for(int column = 0; column < columns; ++column)
            out << (column ? " | " : "") << sqlite3_column_name(statement, column);
        out << "\n";

        int rows = 0;
        while(sqlite3_step(statement) == SQLITE_ROW)
        {
            for(int column = 0; column < columns; ++column)
            {
                out << (column ? " | " : "");
                if(sqlite3_column_type(statement, column) == SQLITE_NULL)
                    out << "NULL";
                else if(sqlite3_column_type(statement, column) == SQLITE_BLOB)
                    out << "<blob " << sqlite3_column_bytes(statement, column)
                        << " bytes>";
                else
                    out << sqlite3_column_text(statement, column);
            }
            out << "\n";
            ++rows;
        }
        out << "(" << rows << " rows)\n";
        sqlite3_finalize(statement);
    }
    sqlite3_close(db);

    std::cout << "content of " << path << ": " << text_path << "\n";
}

// To see the files after the run (each run replaces them):
//   sqlite3 /tmp/profiler_hub_usage/v1.db ".tables"
//   sqlite3 -header -column /tmp/profiler_hub_usage/v1.db \
//       "SELECT * FROM rocpd_region_run;"
// The tables end with "_run", the uuid of the writer. v2.db has the same layout.
int
main()
{
    const auto dir = std::filesystem::temp_directory_path() / "profiler_hub_usage";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);

    use_api_v1((dir / "v1.db").string());
    use_api_v2((dir / "v2.db").string());

    // The same calls with the minimum values: v1_minimal.db and v2_minimal.db.
    use_api_v1_minimal((dir / "v1_minimal.db").string());
    use_api_v2_minimal((dir / "v2_minimal.db").string());

    // One example of each way to create a storage, a writer and a struct.
    show_ways_to_create(dir);

    // The content of the file of each API version, in a text file next to this program.
    print_db_content((dir / "v1.db").string());
    print_db_content((dir / "v2.db").string());
    print_db_content((dir / "v1_minimal.db").string());
    print_db_content((dir / "v2_minimal.db").string());
    /*
    cd /home/rocm/AnujWork/profiler-hub_aug/rocm-systems/profilers/profiler-hub/build2411
./bin/ph-writer-usage

sqlite3 /tmp/profiler_hub_usage/v1.db ".tables"
sqlite3 -header -column /tmp/profiler_hub_usage/v1.db "SELECT * FROM rocpd_region_run;"
*/
}
