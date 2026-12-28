// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "sqlite_file.hpp"
#include "temp_path.hpp"

#include <profiler-hub/cpp/writer/writer.hpp>

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>

// The mock tests see the values the writer binds, but not whether they arrive in the
// right column, nor whether SQLite accepts the SQL. These tests write a real file and
// read it back by column name with plain SQLite.

namespace
{

namespace types = profiler_hub::writer_types;

using profiler_hub::writer_t;
using profiler_hub::writer::test::sql_row_t;
using profiler_hub::writer::test::sqlite_file_t;

constexpr std::size_t node_id   = 1001;
constexpr std::size_t pid       = 1002;
constexpr std::size_t tid       = 1003;
constexpr std::size_t stream_id = 1004;
constexpr std::size_t queue_id  = 1005;
constexpr std::size_t object_id = 1006;
constexpr std::size_t symbol_id = 1007;
constexpr auto        gpu       = types::agent_unique_id_t{ "GPU", 60 };
constexpr auto        cpu       = types::agent_unique_id_t{ "CPU", 61 };

// Row ids. All different, so a value in the column of another id is noticed.
constexpr int process_row = 1;
constexpr int thread_row  = 2;
constexpr int gpu_row     = 3;
constexpr int cpu_row     = 4;
constexpr int stream_row  = 5;
constexpr int queue_row   = 6;
constexpr int pmc_row     = 7;
constexpr int track_row   = 8;
constexpr int event_row   = 9;

class writer_v1_sqlite_test : public ::testing::Test
{
protected:
    void SetUp() override
    {
        m_path = profiler_hub::writer::test::temp_trace_path();
        std::filesystem::remove(m_path);
        m_writer = std::make_unique<writer_t>(m_path);
    }

    void TearDown() override { std::filesystem::remove(m_path); }

    /** Writes the file and opens it. */
    [[nodiscard]] sqlite_file_t flush()
    {
        m_writer->flush_in_memory_data_to_disk();
        return sqlite_file_t{ m_path };
    }

    void register_node_and_process()
    {
        m_writer->register_node_info(
            { .node_id = node_id, .hash = 1, .machine_id = "machine" });
        for(int filler = 0; filler < process_row; ++filler)
        {
            m_writer->register_process_info(
                { .pid = static_cast<std::size_t>(filler), .node_id = node_id });
        }
        m_writer->register_process_info({ .pid = pid, .node_id = node_id });
    }

    /** Registers every entity after enough others to reach the row ids above. */
    void register_everything()
    {
        register_node_and_process();
        const auto fill = [](int count, const auto& add) {
            for(int filler = 0; filler < count; ++filler)
            {
                add(static_cast<std::size_t>(filler));
            }
        };
        const auto add_thread = [&](std::size_t id) {
            m_writer->register_thread_info(
                { .thread_id = id, .node_id = node_id, .process_id = pid });
        };
        const auto add_agent = [&](const types::agent_unique_id_t& id) {
            m_writer->register_agent_info(
                { .unique_id = id, .node_id = node_id, .process_id = pid });
        };
        const auto add_stream = [&](std::size_t id) {
            m_writer->register_stream_info(
                { .stream_id = id, .node_id = node_id, .process_id = pid });
        };
        const auto add_queue = [&](std::size_t id) {
            m_writer->register_queue_info(
                { .queue_id = id, .node_id = node_id, .process_id = pid });
        };
        const auto add_pmc = [&](std::string_view name) {
            m_writer->register_pmc_info({ .unique_id  = { name, gpu },
                                          .symbol     = name,
                                          .node_id    = node_id,
                                          .process_id = pid });
        };
        const auto add_track = [&](std::string_view name) {
            m_writer->register_track_info({ .name       = name,
                                            .node_id    = node_id,
                                            .process_id = pid,
                                            .thread_id  = tid });
        };

        fill(thread_row, add_thread);
        add_thread(tid);
        fill(gpu_row, [&](std::size_t index) { add_agent({ "NIC", index }); });
        add_agent(gpu);
        add_agent(cpu);
        fill(stream_row, add_stream);
        add_stream(stream_id);
        fill(queue_row, add_queue);
        add_queue(queue_id);
        fill(pmc_row, [&](std::size_t index) { add_pmc("p" + std::to_string(index)); });
        add_pmc("pmc");
        fill(track_row,
             [&](std::size_t index) { add_track("t" + std::to_string(index)); });
        add_track("track");
        m_writer->register_code_object_info(
            { .id = object_id, .node_id = node_id, .process_id = pid });
        m_writer->register_kernel_symbol_info({ .id           = symbol_id,
                                                .display_name = "kernel",
                                                .node_id      = node_id,
                                                .process_id   = pid,
                                                .code_obj_id  = object_id });

        // Regions with an event, so the next event gets event_row.
        fill(event_row, [&](std::size_t) {
            types::region_data_t filler{};
            filler.name = "filler";
            filler.event.emplace();
            m_writer->insert_region_data(filler, make_environment());
        });
    }

    [[nodiscard]] static types::trace_environment_t make_environment()
    {
        types::trace_environment_t environment;
        environment.node_id    = node_id;
        environment.process_id = pid;
        environment.thread_id  = tid;
        environment.agent_id   = gpu;
        environment.stream_id  = stream_id;
        environment.queue_id   = queue_id;
        return environment;
    }

    /** Checks a row with every column, except for the guid all tables have. */
    static void expect_row(const sqlite_file_t& file,
                           const std::string&   table,
                           int                  id,
                           sql_row_t            expected)
    {
        auto actual =
            file.row("SELECT * FROM " + table + " WHERE id = " + std::to_string(id));
        EXPECT_EQ(actual.erase("guid"), 1U) << table;
        expected.emplace("id", std::to_string(id));
        EXPECT_EQ(actual, expected) << table;
    }

    [[nodiscard]] static std::string string_id(const sqlite_file_t& file,
                                               const std::string&   text)
    {
        return file.value("SELECT id FROM rocpd_string WHERE string = '" + text + "'");
    }

    std::string               m_path;
    std::unique_ptr<writer_t> m_writer;
};

// --------------------------- Every value in its column ---------------------------

TEST_F(writer_v1_sqlite_test, node_process_and_thread_columns)
{
    m_writer->register_node_info({ .node_id       = node_id,
                                   .hash          = 10,
                                   .machine_id    = "machine",
                                   .system_name   = "system",
                                   .hostname      = "host",
                                   .release       = "release",
                                   .version       = "version",
                                   .hardware_name = "hardware",
                                   .domain_name   = "domain" });
    m_writer->register_process_info({ .ppid        = 11,
                                      .pid         = pid,
                                      .init        = 12,
                                      .fini        = 13,
                                      .start       = 14,
                                      .end         = 15,
                                      .command     = "command",
                                      .environment = "{\"e\":1}",
                                      .extdata     = "{\"p\":1}",
                                      .node_id     = node_id });
    m_writer->register_thread_info({ .parent_process_id = 16,
                                     .thread_id         = tid,
                                     .name              = "thread",
                                     .start             = 17,
                                     .end               = 18,
                                     .extdata           = "{\"t\":1}",
                                     .node_id           = node_id,
                                     .process_id        = pid });

    const auto file = flush();
    expect_row(file,
               "rocpd_info_node",
               node_id,
               { { "hash", "10" },
                 { "machine_id", "machine" },
                 { "system_name", "system" },
                 { "hostname", "host" },
                 { "release", "release" },
                 { "version", "version" },
                 { "hardware_name", "hardware" },
                 { "domain_name", "domain" } });
    expect_row(file,
               "rocpd_info_process",
               0,
               { { "nid", "1001" },
                 { "ppid", "11" },
                 { "pid", "1002" },
                 { "init", "12" },
                 { "fini", "13" },
                 { "start", "14" },
                 { "end", "15" },
                 { "command", "command" },
                 { "environment", "{\"e\":1}" },
                 { "extdata", "{\"p\":1}" } });
    expect_row(file,
               "rocpd_info_thread",
               0,
               { { "nid", "1001" },
                 { "ppid", "16" },
                 { "pid", "0" },
                 { "tid", "1003" },
                 { "name", "thread" },
                 { "start", "17" },
                 { "end", "18" },
                 { "extdata", "{\"t\":1}" } });
}

TEST_F(writer_v1_sqlite_test, agent_stream_and_queue_columns)
{
    register_node_and_process();
    m_writer->register_agent_info({ .unique_id      = gpu,
                                    .absolute_index = 20,
                                    .logical_index  = 21,
                                    .uuid           = 22,
                                    .name           = "name",
                                    .model_name     = "model",
                                    .vendor_name    = "vendor",
                                    .product_name   = "product",
                                    .user_name      = "user",
                                    .extdata        = "{\"a\":1}",
                                    .node_id        = node_id,
                                    .process_id     = pid });
    m_writer->register_stream_info({ .stream_id  = stream_id,
                                     .name       = "stream",
                                     .extdata    = "{\"s\":1}",
                                     .node_id    = node_id,
                                     .process_id = pid });
    m_writer->register_queue_info({ .queue_id   = queue_id,
                                    .name       = "queue",
                                    .extdata    = "{\"q\":1}",
                                    .node_id    = node_id,
                                    .process_id = pid });

    const auto file = flush();
    expect_row(file,
               "rocpd_info_agent",
               0,
               { { "nid", "1001" },
                 { "pid", "1" },
                 { "type", "GPU" },
                 { "absolute_index", "20" },
                 { "logical_index", "21" },
                 { "type_index", "60" },
                 { "uuid", "22" },
                 { "name", "name" },
                 { "model_name", "model" },
                 { "vendor_name", "vendor" },
                 { "product_name", "product" },
                 { "user_name", "user" },
                 { "extdata", "{\"a\":1}" } });
    expect_row(file,
               "rocpd_info_stream",
               0,
               { { "nid", "1001" },
                 { "pid", "1" },
                 { "name", "stream" },
                 { "extdata", "{\"s\":1}" } });
    expect_row(file,
               "rocpd_info_queue",
               0,
               { { "nid", "1001" },
                 { "pid", "1" },
                 { "name", "queue" },
                 { "extdata", "{\"q\":1}" } });
}

TEST_F(writer_v1_sqlite_test, pmc_columns)
{
    register_everything();
    m_writer->register_pmc_info({ .unique_id        = { "full", cpu },
                                  .target_arch      = "GPU",
                                  .event_code       = 30,
                                  .instance_id      = 31,
                                  .symbol           = "symbol",
                                  .description      = "description",
                                  .long_description = "long",
                                  .component        = "component",
                                  .units            = "units",
                                  .value_type       = "ACCUM",
                                  .block            = "block",
                                  .expression       = "expression",
                                  .is_constant      = 32,
                                  .is_derived       = 33,
                                  .extdata          = "{\"c\":1}",
                                  .node_id          = node_id,
                                  .process_id       = pid });

    expect_row(flush(),
               "rocpd_info_pmc",
               pmc_row + 1,
               { { "nid", "1001" },
                 { "pid", std::to_string(process_row) },
                 { "agent_id", std::to_string(cpu_row) },
                 { "target_arch", "GPU" },
                 { "event_code", "30" },
                 { "instance_id", "31" },
                 { "name", "full" },
                 { "symbol", "symbol" },
                 { "description", "description" },
                 { "long_description", "long" },
                 { "component", "component" },
                 { "units", "units" },
                 { "value_type", "ACCUM" },
                 { "block", "block" },
                 { "expression", "expression" },
                 { "is_constant", "32" },
                 { "is_derived", "33" },
                 { "extdata", "{\"c\":1}" } });
}

TEST_F(writer_v1_sqlite_test, code_object_kernel_symbol_and_track_columns)
{
    register_everything();
    m_writer->register_code_object_info({ .id           = 70,
                                          .uri          = "uri",
                                          .load_base    = 40,
                                          .load_size    = 41,
                                          .load_delta   = 42,
                                          .storage_type = "MEMORY",
                                          .extdata      = "{\"o\":1}",
                                          .node_id      = node_id,
                                          .process_id   = pid,
                                          .agent_id     = gpu });
    m_writer->register_kernel_symbol_info({ .id                        = 71,
                                            .name                      = "kernel.kd",
                                            .display_name              = "kernel()",
                                            .kernel_object             = 43,
                                            .kernarg_segment_size      = 44,
                                            .kernarg_segment_alignment = 45,
                                            .group_segment_size        = 46,
                                            .private_segment_size      = 47,
                                            .sgpr_count                = 48,
                                            .arch_vgpr_count           = 49,
                                            .accum_vgpr_count          = 50,
                                            .extdata                   = "{\"k\":1}",
                                            .node_id                   = node_id,
                                            .process_id                = pid,
                                            .code_obj_id               = 70 });
    m_writer->register_track_info({ .name       = "full",
                                    .extdata    = "{\"r\":1}",
                                    .node_id    = node_id,
                                    .process_id = pid,
                                    .thread_id  = tid });

    const auto file = flush();
    expect_row(file,
               "rocpd_info_code_object",
               70,
               { { "nid", "1001" },
                 { "pid", std::to_string(process_row) },
                 { "agent_id", std::to_string(gpu_row) },
                 { "uri", "uri" },
                 { "load_base", "40" },
                 { "load_size", "41" },
                 { "load_delta", "42" },
                 { "storage_type", "MEMORY" },
                 { "extdata", "{\"o\":1}" } });
    expect_row(file,
               "rocpd_info_kernel_symbol",
               71,
               { { "nid", "1001" },
                 { "pid", std::to_string(process_row) },
                 { "code_object_id", "70" },
                 { "kernel_name", "kernel.kd" },
                 { "display_name", "kernel()" },
                 { "kernel_object", "43" },
                 { "kernarg_segment_size", "44" },
                 { "kernarg_segment_alignment", "45" },
                 { "group_segment_size", "46" },
                 { "private_segment_size", "47" },
                 { "sgpr_count", "48" },
                 { "arch_vgpr_count", "49" },
                 { "accum_vgpr_count", "50" },
                 { "extdata", "{\"k\":1}" } });
    expect_row(file,
               "rocpd_track",
               track_row + 1,
               { { "nid", "1001" },
                 { "pid", std::to_string(process_row) },
                 { "tid", std::to_string(thread_row) },
                 { "name_id", string_id(file, "full") },
                 { "extdata", "{\"r\":1}" } });
}

TEST_F(writer_v1_sqlite_test, region_event_arg_and_sample_columns)
{
    register_everything();
    types::region_data_t region{};
    region.start_timestamp = 80;
    region.end_timestamp   = 81;
    region.name            = "region";
    region.extdata         = "{\"g\":1}";
    region.args            = {
        { .position = 82, .type = "int", .name = "n", .value = "5" },
        { .position = 83, .type = "void*", .name = "p", .extdata = "{\"x\":1}" }
    };

    auto& event           = region.event.emplace();
    event.stack_id        = 84;
    event.parent_stack_id = 85;
    event.correlation_id  = 86;
    event.event_category  = "category";
    event.extdata         = "{\"v\":1}";
    event.call_stack.push_back(
        { .address_range = types::address_range_info_t{ 1, 2, 3 }, .extdata = "" });
    event.line_info_list.push_back(
        { .address_range = types::address_range_info_t{ 4, 5, 6, "" } });

    auto environment       = make_environment();
    environment.track_name = "track";
    m_writer->insert_region_data(region, environment);

    const auto file = flush();
    expect_row(file,
               "rocpd_event",
               event_row,
               { { "category_id", string_id(file, "category") },
                 { "stack_id", "84" },
                 { "parent_stack_id", "85" },
                 { "correlation_id", "86" },
                 { "call_stack",
                   R"({"frames":[{"address_range":{"address_base":1,"address_high":3,)"
                   R"("address_low":2,"extdata":"{}"}}]})" },
                 { "line_info",
                   R"({"entries":[{"address_range":{"address_base":4,)"
                   R"("address_high":6,"address_low":5}}]})" },
                 { "extdata", "{\"v\":1}" } });
    expect_row(file,
               "rocpd_region",
               event_row,  // the fillers are regions too
               { { "nid", "1001" },
                 { "pid", std::to_string(process_row) },
                 { "tid", std::to_string(thread_row) },
                 { "start", "80" },
                 { "end", "81" },
                 { "name_id", string_id(file, "region") },
                 { "event_id", std::to_string(event_row) },
                 { "extdata", "{\"g\":1}" } });
    expect_row(file,
               "rocpd_arg",
               0,
               { { "event_id", std::to_string(event_row) },
                 { "position", "82" },
                 { "type", "int" },
                 { "name", "n" },
                 { "value", "5" },
                 { "extdata", "{}" } });
    expect_row(file,
               "rocpd_arg",
               1,
               { { "event_id", std::to_string(event_row) },
                 { "position", "83" },
                 { "type", "void*" },
                 { "name", "p" },
                 { "value", "NULL" },
                 { "extdata", "{\"x\":1}" } });
    expect_row(file,
               "rocpd_sample",
               0,
               { { "track_id", std::to_string(track_row) },
                 { "timestamp", "80" },
                 { "event_id", std::to_string(event_row) },
                 { "extdata", "{}" } });
}

TEST_F(writer_v1_sqlite_test, pmc_event_columns)
{
    register_everything();
    types::pmc_event_data_t pmc_event;
    pmc_event.value   = 2.5;
    pmc_event.extdata = "{\"m\":1}";
    pmc_event.event.emplace();
    pmc_event.sample = {
        .timestamp = 90,
        .track     = { .name       = "track",
                       .node_id    = node_id,
                       .process_id = pid,
                       .thread_id  = tid },
        .extdata   = "{\"l\":1}",
    };
    m_writer->insert_pmc_event_data(pmc_event, { "pmc", gpu });

    const auto file = flush();
    expect_row(file,
               "rocpd_pmc_event",
               0,
               { { "event_id", std::to_string(event_row) },
                 { "pmc_id", std::to_string(pmc_row) },
                 { "value", "2.5" },
                 { "extdata", "{\"m\":1}" } });
    expect_row(file,
               "rocpd_sample",
               0,
               { { "track_id", std::to_string(track_row) },
                 { "timestamp", "90" },
                 { "event_id", std::to_string(event_row) },
                 { "extdata", "{\"l\":1}" } });
}

TEST_F(writer_v1_sqlite_test, kernel_dispatch_columns)
{
    register_everything();
    types::kernel_dispatch_data_t dispatch;
    dispatch.event.emplace();
    dispatch.dispatch_id          = 100;
    dispatch.start_timestamp      = 101;
    dispatch.end_timestamp        = 102;
    dispatch.kernel_symbol_id     = symbol_id;
    dispatch.code_object_id       = object_id;
    dispatch.private_segment_size = 103;
    dispatch.group_segment_size   = 104;
    dispatch.workgroup_size_x     = 105;
    dispatch.workgroup_size_y     = 106;
    dispatch.workgroup_size_z     = 107;
    dispatch.grid_size_x          = 108;
    dispatch.grid_size_y          = 109;
    dispatch.grid_size_z          = 110;
    dispatch.name                 = "dispatch";
    dispatch.extdata              = "{\"d\":1}";
    m_writer->insert_kernel_dispatch_data(dispatch, make_environment());

    const auto file = flush();
    expect_row(file,
               "rocpd_kernel_dispatch",
               0,
               { { "nid", "1001" },
                 { "pid", std::to_string(process_row) },
                 { "tid", std::to_string(thread_row) },
                 { "agent_id", std::to_string(gpu_row) },
                 { "kernel_id", "1007" },
                 { "dispatch_id", "100" },
                 { "queue_id", std::to_string(queue_row) },
                 { "stream_id", std::to_string(stream_row) },
                 { "start", "101" },
                 { "end", "102" },
                 { "private_segment_size", "103" },
                 { "group_segment_size", "104" },
                 { "workgroup_size_x", "105" },
                 { "workgroup_size_y", "106" },
                 { "workgroup_size_z", "107" },
                 { "grid_size_x", "108" },
                 { "grid_size_y", "109" },
                 { "grid_size_z", "110" },
                 { "region_name_id", string_id(file, "dispatch") },
                 { "event_id", std::to_string(event_row) },
                 { "extdata", "{\"d\":1}" } });
}

TEST_F(writer_v1_sqlite_test, memory_copy_columns)
{
    register_everything();
    types::memory_copy_data_t copy;
    copy.event.emplace();
    copy.start_timestamp = 120;
    copy.end_timestamp   = 121;
    copy.dst_agent_id    = gpu;
    copy.dst_address     = 122;
    copy.src_agent_id    = cpu;
    copy.src_address     = 123;
    copy.size            = 124;
    copy.name            = "copy";
    copy.region_name     = "copy region";
    copy.extdata         = "{\"y\":1}";
    m_writer->insert_memory_copy_data(copy, make_environment());

    const auto file = flush();
    expect_row(file,
               "rocpd_memory_copy",
               0,
               { { "nid", "1001" },
                 { "pid", std::to_string(process_row) },
                 { "tid", std::to_string(thread_row) },
                 { "start", "120" },
                 { "end", "121" },
                 { "name_id", string_id(file, "copy") },
                 { "dst_agent_id", std::to_string(gpu_row) },
                 { "dst_address", "122" },
                 { "src_agent_id", std::to_string(cpu_row) },
                 { "src_address", "123" },
                 { "size", "124" },
                 { "queue_id", std::to_string(queue_row) },
                 { "stream_id", std::to_string(stream_row) },
                 { "region_name_id", string_id(file, "copy region") },
                 { "event_id", std::to_string(event_row) },
                 { "extdata", "{\"y\":1}" } });
}

TEST_F(writer_v1_sqlite_test, memory_alloc_columns)
{
    register_everything();
    types::memory_alloc_data_t alloc;
    alloc.event.emplace();
    alloc.type            = "FREE";
    alloc.level           = "SCRATCH";
    alloc.start_timestamp = 130;
    alloc.end_timestamp   = 131;
    alloc.address         = 132;
    alloc.size            = 133;
    alloc.extdata         = "{\"z\":1}";
    m_writer->insert_memory_alloc_data(alloc, make_environment());

    expect_row(flush(),
               "rocpd_memory_allocate",
               0,
               { { "nid", "1001" },
                 { "pid", std::to_string(process_row) },
                 { "tid", std::to_string(thread_row) },
                 { "agent_id", std::to_string(gpu_row) },
                 { "type", "FREE" },
                 { "level", "SCRATCH" },
                 { "start", "130" },
                 { "end", "131" },
                 { "address", "132" },
                 { "size", "133" },
                 { "queue_id", std::to_string(queue_row) },
                 { "stream_id", std::to_string(stream_row) },
                 { "event_id", std::to_string(event_row) },
                 { "extdata", "{\"z\":1}" } });
}

TEST_F(writer_v1_sqlite_test, fields_that_are_not_set_are_null)
{
    register_node_and_process();
    m_writer->register_agent_info(
        { .unique_id = {}, .node_id = node_id, .process_id = pid });
    m_writer->register_code_object_info(
        { .id = 1, .node_id = node_id, .process_id = pid });
    m_writer->register_pmc_info({ .unique_id  = { .name = "pmc" },
                                  .symbol     = "pmc",
                                  .node_id    = node_id,
                                  .process_id = pid });
    m_writer->register_track_info({ .node_id = node_id });
    m_writer->insert_pmc_event_data({}, { .name = "pmc" });

    types::trace_environment_t environment;
    environment.node_id    = node_id;
    environment.process_id = pid;
    types::memory_copy_data_t copy;
    copy.name = "copy";
    m_writer->insert_memory_copy_data(copy, environment);
    m_writer->insert_memory_alloc_data({}, environment);

    const auto file         = flush();
    const auto null_columns = [&](const std::string& table) {
        std::string result;
        for(const auto& [column, value] : file.row("SELECT * FROM " + table))
        {
            if(value == "NULL") result += column + " ";
        }
        return result;
    };
    EXPECT_EQ(null_columns("rocpd_info_node"),
              "domain_name hardware_name hostname release system_name version ");
    EXPECT_EQ(null_columns("rocpd_info_agent"),
              "model_name name product_name type user_name vendor_name ");
    EXPECT_EQ(null_columns("rocpd_info_code_object"), "agent_id storage_type uri ");
    EXPECT_EQ(null_columns("rocpd_info_pmc"),
              "agent_id block component description expression long_description "
              "target_arch units value_type ");
    EXPECT_EQ(null_columns("rocpd_track"), "name_id pid tid ");
    EXPECT_EQ(null_columns("rocpd_pmc_event"), "event_id ");
    EXPECT_EQ(null_columns("rocpd_memory_copy"),
              "dst_address dst_agent_id event_id queue_id region_name_id src_address "
              "src_agent_id stream_id tid ");
    EXPECT_EQ(null_columns("rocpd_memory_allocate"),
              "address agent_id event_id level queue_id stream_id tid type ");
}

// ------------------------------------- Values -------------------------------------

TEST_F(writer_v1_sqlite_test, schema_accepts_every_value_the_writer_allows)
{
    register_everything();
    std::size_t id  = 1;
    const auto  pmc = [&](std::optional<std::string_view> arch,
                         std::optional<std::string_view> value_type) {
        const auto name = "allowed " + std::to_string(id++);
        m_writer->register_pmc_info({ .unique_id   = { .name = name },
                                       .target_arch = arch,
                                       .symbol      = "s",
                                       .value_type  = value_type,
                                       .node_id     = node_id,
                                       .process_id  = pid });
    };
    for(const auto* arch : { "CPU", "GPU", "NIC" })
        pmc(arch, std::nullopt);
    for(const auto* type : { "ABS", "ACCUM", "RELATIVE" })
        pmc(std::nullopt, type);
    for(const auto* storage : { "FILE", "MEMORY" })
    {
        m_writer->register_code_object_info({ .id           = id++,
                                              .storage_type = storage,
                                              .node_id      = node_id,
                                              .process_id   = pid });
    }
    for(const auto* type : { "ALLOC", "FREE", "REALLOC", "RECLAIM" })
    {
        for(const auto* level : { "REAL", "VIRTUAL", "SCRATCH" })
        {
            types::memory_alloc_data_t alloc;
            alloc.type  = type;
            alloc.level = level;
            m_writer->insert_memory_alloc_data(alloc, make_environment());
        }
    }

    const auto file = flush();
    EXPECT_EQ(
        file.value("SELECT count(*) FROM rocpd_info_pmc WHERE name LIKE 'allowed%'"),
        "6");
    EXPECT_EQ(file.value("SELECT count(DISTINCT storage_type) FROM "
                         "rocpd_info_code_object"),
              "2");
    EXPECT_EQ(file.value("SELECT count(DISTINCT type || level) FROM "
                         "rocpd_memory_allocate"),
              "12");
}

TEST_F(writer_v1_sqlite_test, texts_are_stored_byte_by_byte)
{
    const std::string big(1024 * 1024, 'x');
    const std::string quotes = "it's \"quoted\"); DROP TABLE rocpd_string; --";
    const std::string utf_8  = "gr\xC3\xBC\xC3\x9F \xF0\x9F\x9A\x80";
    for(const auto& text : { quotes, utf_8, big })
        m_writer->register_string(text);

    const auto rows = flush().rows("SELECT string FROM rocpd_string ORDER BY id");
    ASSERT_EQ(rows.size(), 3U);
    EXPECT_EQ(rows[0].at("string"), quotes);
    EXPECT_EQ(rows[1].at("string"), utf_8);
    EXPECT_TRUE(rows[2].at("string") == big);
}

TEST_F(writer_v1_sqlite_test, texts_may_be_freed_after_each_call)
{
    for(int index = 0; index < 100; ++index)
    {
        auto text =
            std::make_unique<std::string>(200, static_cast<char>('A' + index % 26));
        *text += std::to_string(index);
        m_writer->register_string(*text);
        text->assign(text->size(), '#');
    }
    const auto file = flush();
    EXPECT_EQ(file.value("SELECT count(*) FROM rocpd_string"), "100");
    EXPECT_EQ(file.value("SELECT count(*) FROM rocpd_string WHERE string LIKE '%#%'"),
              "0");
}

TEST_F(writer_v1_sqlite_test, numbers_keep_their_value_up_to_the_sqlite_limit)
{
    register_everything();
    constexpr auto max_signed = std::numeric_limits<std::int64_t>::max();

    types::memory_alloc_data_t alloc;
    alloc.address = static_cast<std::size_t>(max_signed);
    alloc.size    = std::numeric_limits<std::size_t>::max();
    m_writer->insert_memory_alloc_data(alloc, make_environment());

    types::pmc_event_data_t pmc_event;
    pmc_event.value = 0.1;
    m_writer->insert_pmc_event_data(pmc_event, { "pmc", gpu });

    const auto file = flush();
    EXPECT_EQ(file.value("SELECT address FROM rocpd_memory_allocate"),
              std::to_string(max_signed));
    // SQLite has only signed integers: the bits are kept, not the unsigned reading.
    EXPECT_EQ(file.value("SELECT size FROM rocpd_memory_allocate"), "-1");
    EXPECT_EQ(file.value("SELECT value = 0.1 FROM rocpd_pmc_event"), "1");
}

// The schema only asks for NOT NULL here, which an empty text satisfies.
TEST_F(writer_v1_sqlite_test, empty_machine_id_pmc_name_and_symbol_are_stored)
{
    m_writer->register_node_info({ .node_id = node_id, .hash = 1, .machine_id = "" });
    m_writer->register_process_info({ .pid = pid, .node_id = node_id });
    m_writer->register_pmc_info({ .unique_id  = { .name = "" },
                                  .symbol     = "",
                                  .node_id    = node_id,
                                  .process_id = pid });

    const auto file = flush();
    EXPECT_EQ(file.value("SELECT machine_id = '' FROM rocpd_info_node"), "1");
    EXPECT_EQ(file.value("SELECT name = '' AND symbol = '' FROM rocpd_info_pmc"), "1");
}

TEST_F(writer_v1_sqlite_test, required_texts_that_are_not_set_are_refused)
{
    EXPECT_THROW(m_writer->register_node_info({ .node_id = node_id, .hash = 1 }),
                 std::runtime_error);
    register_everything();
    EXPECT_THROW(m_writer->register_pmc_info({ .unique_id  = { .name = "no symbol" },
                                               .node_id    = node_id,
                                               .process_id = pid }),
                 std::runtime_error);
}

TEST_F(writer_v1_sqlite_test, nan_pmc_value_is_stored_as_null)
{
    register_everything();
    types::pmc_event_data_t pmc_event;
    pmc_event.value = std::numeric_limits<double>::quiet_NaN();
    m_writer->insert_pmc_event_data(pmc_event, { "pmc", gpu });

    const auto file = flush();
    EXPECT_EQ(file.value("SELECT value IS NULL FROM rocpd_pmc_event"), "1");
}

// ------------------------------------ The file ------------------------------------

TEST_F(writer_v1_sqlite_test, file_is_intact_and_every_reference_resolves)
{
    register_everything();
    auto environment       = make_environment();
    environment.track_name = "track";
    types::kernel_dispatch_data_t dispatch;
    dispatch.event.emplace();
    dispatch.kernel_symbol_id = symbol_id;
    dispatch.code_object_id   = object_id;
    dispatch.name             = "dispatch";  // the kernels view skips one without name
    m_writer->insert_kernel_dispatch_data(dispatch, environment);
    types::memory_copy_data_t copy;
    copy.event.emplace();
    copy.name         = "copy";
    copy.src_agent_id = cpu;
    copy.dst_agent_id = gpu;
    m_writer->insert_memory_copy_data(copy, environment);
    types::memory_alloc_data_t alloc;
    alloc.event.emplace();
    m_writer->insert_memory_alloc_data(alloc, environment);

    const auto file = flush();
    EXPECT_EQ(file.value("PRAGMA integrity_check"), "ok");
    EXPECT_TRUE(file.rows("PRAGMA foreign_key_check").empty());
    EXPECT_EQ(file.value("SELECT value FROM rocpd_metadata WHERE tag = 'schema_version'"),
              "3.0.1");
    EXPECT_EQ(file.value("SELECT count(*) FROM rocpd_region WHERE guid != "
                         "(SELECT value FROM rocpd_metadata WHERE tag = 'guid')"),
              "0");

    // The views join the tables, so they fail when a column they use is missing.
    const auto views = file.rows("SELECT name FROM sqlite_master WHERE type = 'view'");
    EXPECT_FALSE(views.empty());
    for(const auto& view : views)
    {
        const auto& name = view.at("name");
        EXPECT_NO_THROW(static_cast<void>(file.rows("SELECT * FROM " + name))) << name;
    }
    EXPECT_EQ(file.value("SELECT count(*) FROM kernels"), "1");
    EXPECT_EQ(file.value("SELECT count(*) FROM memory_copies"), "1");
    EXPECT_EQ(file.value("SELECT count(*) FROM memory_allocations"), "1");
    EXPECT_EQ(file.value("SELECT count(*) FROM regions"), std::to_string(event_row));
}

TEST_F(writer_v1_sqlite_test, failed_insert_leaves_no_row_behind)
{
    register_everything();
    types::memory_alloc_data_t alloc;
    alloc.event.emplace().event_category = "only in the failed insert";
    alloc.level                          = "IMAGINARY";  // refused after the event row
    EXPECT_THROW(m_writer->insert_memory_alloc_data(alloc, make_environment()),
                 std::invalid_argument);

    alloc.level                 = "REAL";
    alloc.event->event_category = "good";
    m_writer->insert_memory_alloc_data(alloc, make_environment());

    const auto file = flush();
    EXPECT_EQ(file.value("SELECT count(*) FROM rocpd_memory_allocate"), "1");
    EXPECT_EQ(file.value("SELECT count(*) FROM rocpd_event"),
              std::to_string(event_row + 1));
    EXPECT_EQ(file.value("SELECT count(*) FROM rocpd_string WHERE string LIKE 'only%'"),
              "0");
}

TEST_F(writer_v1_sqlite_test, two_writers_do_not_share_anything)
{
    const auto other_path = m_path + ".other";
    std::filesystem::remove(other_path);
    writer_t other{ other_path };
    m_writer->register_string("first");
    other.register_string("second");
    m_writer->register_string("both");
    other.register_string("both");
    other.flush_in_memory_data_to_disk();

    {  // Windows does not delete an open file.
        const auto first  = flush();
        const auto second = sqlite_file_t{ other_path };
        const auto texts  = "SELECT group_concat(string) FROM (SELECT string FROM "
                            "rocpd_string ORDER BY id)";
        const auto guid   = "SELECT value FROM rocpd_metadata WHERE tag = 'guid'";
        EXPECT_EQ(first.value(texts), "first,both");
        EXPECT_EQ(second.value(texts), "second,both");
        EXPECT_NE(first.value(guid), second.value(guid));
    }
    std::filesystem::remove(other_path);
}

TEST_F(writer_v1_sqlite_test, empty_json_text_is_stored_as_an_empty_object)
{
    m_writer->register_node_info({ .node_id = node_id, .hash = 1, .machine_id = "m" });

    // A view without data would reach SQLite as NULL, one with data as an empty text.
    std::size_t id = 0;
    for(const auto empty : { std::string_view{}, std::string_view{ "" } })
    {
        ++id;
        const auto name  = "name" + std::to_string(id);
        const auto agent = types::agent_unique_id_t{ "GPU", id };
        m_writer->register_process_info(
            { .pid = id, .environment = empty, .extdata = empty, .node_id = node_id });
        m_writer->register_agent_info({ .unique_id  = agent,
                                        .extdata    = empty,
                                        .node_id    = node_id,
                                        .process_id = id });
        m_writer->register_pmc_info({ .unique_id  = { name, agent },
                                      .symbol     = name,
                                      .extdata    = empty,
                                      .node_id    = node_id,
                                      .process_id = id });
        m_writer->register_thread_info(
            { .thread_id = id, .extdata = empty, .node_id = node_id, .process_id = id });
        m_writer->register_stream_info(
            { .stream_id = id, .extdata = empty, .node_id = node_id, .process_id = id });
        m_writer->register_queue_info(
            { .queue_id = id, .extdata = empty, .node_id = node_id, .process_id = id });
        m_writer->register_code_object_info(
            { .id = id, .extdata = empty, .node_id = node_id, .process_id = id });
        m_writer->register_kernel_symbol_info({ .id          = id,
                                                .extdata     = empty,
                                                .node_id     = node_id,
                                                .process_id  = id,
                                                .code_obj_id = id });
        const types::track_info_t track{ .name       = name,
                                         .extdata    = empty,
                                         .node_id    = node_id,
                                         .process_id = id,
                                         .thread_id  = id };
        m_writer->register_track_info(track);

        types::trace_environment_t environment;
        environment.node_id    = node_id;
        environment.process_id = id;
        environment.thread_id  = id;
        environment.agent_id   = agent;
        environment.stream_id  = id;
        environment.queue_id   = id;

        types::region_data_t region{};
        region.name                    = "region";
        region.extdata                 = empty;
        region.event.emplace().extdata = empty;
        region.args = { { .type = "int", .name = "n", .extdata = empty } };
        m_writer->insert_region_data(region, environment);

        types::pmc_event_data_t pmc_event;
        pmc_event.extdata                 = empty;
        pmc_event.event.emplace().extdata = empty;
        pmc_event.sample.track            = track;
        pmc_event.sample.extdata          = empty;
        m_writer->insert_pmc_event_data(pmc_event, { name, agent });

        types::kernel_dispatch_data_t dispatch;
        dispatch.kernel_symbol_id = id;
        dispatch.extdata          = empty;
        m_writer->insert_kernel_dispatch_data(dispatch, environment);

        types::memory_copy_data_t copy;
        copy.name    = "copy";
        copy.extdata = empty;
        m_writer->insert_memory_copy_data(copy, environment);

        types::memory_alloc_data_t alloc;
        alloc.extdata = empty;
        m_writer->insert_memory_alloc_data(alloc, environment);
    }

    const auto file = flush();
    for(const std::string table : { "rocpd_info_process",
                                    "rocpd_info_agent",
                                    "rocpd_info_pmc",
                                    "rocpd_info_thread",
                                    "rocpd_info_stream",
                                    "rocpd_info_queue",
                                    "rocpd_info_code_object",
                                    "rocpd_info_kernel_symbol",
                                    "rocpd_track",
                                    "rocpd_event",
                                    "rocpd_region",
                                    "rocpd_arg",
                                    "rocpd_pmc_event",
                                    "rocpd_sample",
                                    "rocpd_kernel_dispatch",
                                    "rocpd_memory_copy",
                                    "rocpd_memory_allocate" })
    {
        const auto rows = file.rows("SELECT extdata FROM " + table);
        EXPECT_GE(rows.size(), 2U) << table;
        for(const auto& row : rows)
        {
            EXPECT_EQ(row.at("extdata"), "{}") << table;
        }
    }
    for(const auto& row : file.rows("SELECT environment FROM rocpd_info_process"))
    {
        EXPECT_EQ(row.at("environment"), "{}");
    }
}

TEST_F(writer_v1_sqlite_test, trace_without_records_is_a_valid_file)
{
    const auto file = flush();
    EXPECT_EQ(file.value("PRAGMA integrity_check"), "ok");
    EXPECT_EQ(file.value("SELECT count(*) FROM rocpd_string"), "0");
}

TEST_F(writer_v1_sqlite_test, writer_without_flush_leaves_no_file)
{
    m_writer->register_string("lost");
    m_writer.reset();
    EXPECT_FALSE(std::filesystem::exists(m_path));
}

TEST_F(writer_v1_sqlite_test, flush_does_not_replace_a_file_created_meanwhile)
{
    std::ofstream{ m_path } << "keep me";
    EXPECT_THROW(m_writer->flush_in_memory_data_to_disk(), std::runtime_error);
    EXPECT_EQ(std::filesystem::file_size(m_path), 7U);

    std::filesystem::remove(m_path);
    m_writer->flush_in_memory_data_to_disk();
    EXPECT_GT(std::filesystem::file_size(m_path), 7U);
}

TEST_F(writer_v1_sqlite_test, flush_can_be_repeated_when_the_directory_is_back)
{
    const auto directory = std::filesystem::path{ m_path + ".d" };
    std::filesystem::remove_all(directory);
    writer_t writer{ (directory / "trace.db").string() };
    writer.register_string("kept");

    std::filesystem::remove_all(directory);
    EXPECT_THROW(writer.flush_in_memory_data_to_disk(), std::runtime_error);
    std::filesystem::create_directory(directory);
    writer.flush_in_memory_data_to_disk();

    EXPECT_EQ(sqlite_file_t{ (directory / "trace.db").string() }.value(
                  "SELECT string FROM rocpd_string"),
              "kept");
    std::filesystem::remove_all(directory);
}

}  // namespace
