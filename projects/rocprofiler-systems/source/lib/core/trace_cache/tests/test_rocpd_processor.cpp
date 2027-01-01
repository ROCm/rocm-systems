// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// rocpd_processor_t driven against fake_writer, which enforces profiler-hub's
// register-before-insert rules. A writer exception in these tests means the processor
// inserts something it did not register first.

#include "core/agent.hpp"
#include "core/agent_info.hpp"
#include "core/agent_manager.hpp"
#include "core/common_types.hpp"
#include "core/node_info.hpp"
#include "core/trace_cache/metadata_registry.hpp"
#include "core/trace_cache/rocpd_processor.hpp"
#include "core/trace_cache/sample_type.hpp"
#include "library/thread_info.hpp"

#include "fake_profiler_hub_writer.hpp"
#include "rocpd_processor_harness.hpp"
#include "stream_writer.hpp"

#include <rocprofiler-sdk/agent.h>
#include <rocprofiler-sdk/callback_tracing.h>
#include <rocprofiler-sdk/fwd.h>
#include <rocprofiler-sdk/version.h>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <nlohmann/json.hpp>
#include <nlohmann/json_fwd.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <sys/types.h>
#include <utility>
#include <vector>

// rocprof-sys-unit-tests does not link library/thread_info.cpp (see
// source/tests/CMakeLists.txt). post_process_metadata() calls thread_info::get when
// metadata has thread rows; return empty so thread start/end come from metadata_registry
// only.
namespace rocprofsys
{
const std::optional<thread_info>&
thread_info::get(std::int64_t, ThreadIdType)
{
    static const std::optional<thread_info> k_none{};
    return k_none;
}

std::uint64_t
thread_info::get_start() const
{
    return 0;
}

std::uint64_t
thread_info::get_stop() const
{
    return 0;
}
}  // namespace rocprofsys

namespace
{
using rocprofsys::agent;
using rocprofsys::agent_type;
using rocprofsys::function_args_t;
using rocprofsys::get_args_string;
using rocprofsys::trace_cache::backtrace_region_sample;
using rocprofsys::trace_cache::in_time_sample;
using rocprofsys::trace_cache::kernel_dispatch_sample;
using rocprofsys::trace_cache::kfd_sample;
using rocprofsys::trace_cache::memory_allocate_sample;
using rocprofsys::trace_cache::memory_copy_sample;
using rocprofsys::trace_cache::metadata_registry;
using rocprofsys::trace_cache::pmc_event_with_sample;
using rocprofsys::trace_cache::region_sample;
using rocprofsys::trace_cache::rocpd_processor_t;
using rocprofsys::trace_cache::scratch_memory_sample;
using rocprofsys::trace_cache::info::pmc;
using rocprofsys::trace_cache::testing::rocpd_processor_harness;
using rocprofsys::trace_cache::testing::mock_profiler_hub::agent_key;
using rocprofsys::trace_cache::testing::mock_profiler_hub::agent_record;
using rocprofsys::trace_cache::testing::mock_profiler_hub::arg_record;
using rocprofsys::trace_cache::testing::mock_profiler_hub::fake_writer;
using rocprofsys::trace_cache::testing::mock_profiler_hub::kernel_dispatch_record;
using rocprofsys::trace_cache::testing::mock_profiler_hub::memory_alloc_record;
using rocprofsys::trace_cache::testing::mock_profiler_hub::memory_copy_record;
using rocprofsys::trace_cache::testing::mock_profiler_hub::pmc_event_record;
using rocprofsys::trace_cache::testing::mock_profiler_hub::pmc_info_record;
using rocprofsys::trace_cache::testing::mock_profiler_hub::pmc_key;
using rocprofsys::trace_cache::testing::mock_profiler_hub::policy;
using rocprofsys::trace_cache::testing::mock_profiler_hub::region_record;
using rocprofsys::trace_cache::testing::mock_profiler_hub::track_key;
using ::testing::AllOf;
using ::testing::DoubleEq;
using ::testing::ElementsAre;
using ::testing::Field;

constexpr size_t        k_pid             = rocpd_processor_harness::k_pid;
constexpr size_t        k_ppid            = rocpd_processor_harness::k_ppid;
constexpr size_t        k_thread_id       = rocpd_processor_harness::k_thread_id;
constexpr std::uint64_t k_gpu_handle      = rocpd_processor_harness::k_gpu_handle;
constexpr std::uint64_t k_cpu_handle      = rocpd_processor_harness::k_cpu_handle;
constexpr size_t        k_queue_id        = 10;
constexpr size_t        k_stream_id       = 20;
constexpr std::uint64_t k_kernel_id       = 7;
constexpr std::uint64_t k_code_object     = 1;
constexpr const char*   k_kernel_name     = "my_test_kernel";
constexpr const char*   k_db_path         = "/tmp/rocpd_processor_test/rocpd_test.db";
constexpr size_t        k_region_start    = 1000;
constexpr size_t        k_region_end      = 1200;
constexpr size_t        k_backtrace_start = 4000;
constexpr size_t        k_backtrace_end   = 4100;

// Functions, not namespace-scope constants: agent_key owns a std::string, whose
// static initialization may throw.
agent_key
gpu_key()
{
    return { .agent_type = "GPU", .type_index = 0 };
}

agent_key
cpu_key()
{
    return { .agent_type = "CPU", .type_index = 0 };
}

agent_key
nic_key()
{
    return { .agent_type = "NIC", .type_index = 0 };
}

pmc
make_pmc_row(agent_type type, const char* name, const char* target_arch)
{
    pmc row{};
    row.type             = type;
    row.agent_type_index = 0;
    row.target_arch      = target_arch;
    row.name             = name;
    row.symbol           = name;
    row.description      = name;
    row.value_type       = "ABS";
    row.extdata          = "{}";
    return row;
}

void
seed_queue_stream(metadata_registry& metadata)
{
    metadata.add_queue(k_queue_id);
    metadata.add_stream(k_stream_id);
}

void
seed_kernel_symbol(metadata_registry& metadata)
{
    rocprofiler_callback_tracing_code_object_load_data_t code_object{};
    code_object.code_object_id = k_code_object;
    code_object.uri            = "file:///test_code_object.co";
#if(ROCPROFILER_VERSION >= 600)
    code_object.agent_id.handle = k_gpu_handle;
#else
    code_object.rocp_agent.handle = k_gpu_handle;
#endif
    code_object.storage_type = ROCPROFILER_CODE_OBJECT_STORAGE_TYPE_MEMORY;
    metadata.add_code_object(code_object);

    rocprofiler_callback_tracing_code_object_kernel_symbol_register_data_t symbol{};
    symbol.kernel_id      = k_kernel_id;
    symbol.code_object_id = k_code_object;
    symbol.kernel_name    = k_kernel_name;
    metadata.add_kernel_symbol(symbol);
}

void
seed_process_track(metadata_registry& metadata, const std::string& name)
{
    metadata.ensure_track(name, std::nullopt, std::string{});
}

void
seed_process_pmc(metadata_registry& metadata, agent_type type, const char* name,
                 const char* target_arch)
{
    metadata.add_pmc_info(make_pmc_row(type, name, target_arch));
    seed_process_track(metadata, name);
}

void
seed_dispatch_metadata(metadata_registry& metadata)
{
    seed_queue_stream(metadata);
    seed_kernel_symbol(metadata);
}

void
seed_stream(metadata_registry& metadata)
{
    metadata.add_stream(k_stream_id);
}

void
seed_sq_waves_pmc(metadata_registry& metadata)
{
    metadata.add_pmc_info(make_pmc_row(agent_type::gpu, "SQ_WAVES", "GPU"));
}

void
seed_sq_waves_track(metadata_registry& metadata)
{
    metadata.ensure_track("SQ_WAVES [GPU 0]", k_thread_id, std::string{});
}

// Matches one pmc event by PMC id and value.
auto
pmc_event_is(const pmc_key& pmc, double value)
{
    return AllOf(Field(&pmc_event_record::pmc, pmc),
                 Field(&pmc_event_record::value, DoubleEq(value)));
}

struct kernel_dispatch_spec
{
    std::uint64_t queue_id         = k_queue_id;
    std::uint64_t kernel_id        = k_kernel_id;
    std::uint64_t start_timestamp  = 5000;
    std::uint64_t end_timestamp    = 6000;
    std::uint64_t dispatch_id      = 42;
    std::uint64_t correlation_id   = 5;
    std::uint64_t ancestor_id      = 512;
    std::uint32_t workgroup_size_x = 64;
    std::uint32_t workgroup_size_y = 4;
    std::uint32_t workgroup_size_z = 2;
    std::uint32_t grid_size_x      = 256;
    std::uint32_t grid_size_y      = 16;
    std::uint32_t grid_size_z      = 8;
};

kernel_dispatch_sample
make_kernel_dispatch(const kernel_dispatch_spec& spec)
{
    return kernel_dispatch_sample{ spec.start_timestamp,
                                   spec.end_timestamp,
                                   k_thread_id,
                                   k_gpu_handle,
                                   spec.kernel_id,
                                   spec.dispatch_id,
                                   spec.queue_id,
                                   spec.correlation_id,
                                   spec.ancestor_id,
                                   0,
                                   0,
                                   spec.workgroup_size_x,
                                   spec.workgroup_size_y,
                                   spec.workgroup_size_z,
                                   spec.grid_size_x,
                                   spec.grid_size_y,
                                   spec.grid_size_z,
                                   k_stream_id };
}

memory_copy_sample
make_memory_copy()
{
    static constexpr std::uint64_t k_start_ts    = 6500;
    static constexpr std::uint64_t k_end_ts      = 7000;
    static constexpr std::uint64_t k_copy_size   = 4096;
    static constexpr std::uint64_t k_dst_address = 0x100000;
    static constexpr std::uint64_t k_src_address = 0x7F0000000000;
    return memory_copy_sample{ k_start_ts,
                               k_end_ts,
                               k_thread_id,
                               k_gpu_handle,
                               k_cpu_handle,
                               "MEMORY_COPY_HOST_TO_DEVICE",
                               k_copy_size,
                               1,
                               0,
                               k_dst_address,
                               k_src_address,
                               k_stream_id };
}

scratch_memory_sample
make_scratch_memory(const char* operation_name)
{
    static constexpr std::uint64_t k_start_ts   = 3000;
    static constexpr std::uint64_t k_end_ts     = 3100;
    static constexpr std::uint64_t k_alloc_size = 131072;
    static constexpr std::int32_t  k_flags      = 100;
    return scratch_memory_sample{ k_start_ts,
                                  k_end_ts,
                                  k_thread_id,
                                  k_gpu_handle,
                                  k_queue_id,
                                  operation_name,
                                  static_cast<std::int32_t>(
                                      ROCPROFILER_SCRATCH_MEMORY_ALLOC),
                                  k_flags,
                                  k_alloc_size,
                                  0,
                                  0,
                                  k_stream_id };
}

pmc_event_with_sample
make_sq_waves_event(double value)
{
    static constexpr std::uint64_t k_timestamp = 10000;
    static constexpr std::uint64_t k_event_id  = 10;
    static constexpr std::uint64_t k_stack_id  = 5;
    static constexpr std::uint64_t k_parent_id = 42;
    return pmc_event_with_sample{ 0,
                                  "SQ_WAVES [GPU 0]",
                                  k_timestamp,
                                  "{}",
                                  k_event_id,
                                  k_stack_id,
                                  k_parent_id,
                                  "",
                                  "",
                                  0,
                                  static_cast<std::uint8_t>(agent_type::gpu),
                                  "SQ_WAVES",
                                  value,
                                  static_cast<std::int64_t>(k_thread_id) };
}

class rocpd_processor_test_interface : public ::testing::Test
{
protected:
    // Seeds the process, then lets the test add metadata, then registers everything.
    void prepare(const std::vector<agent>&                      agents,
                 const std::function<void(metadata_registry&)>& metadata_setup = {},
                 std::vector<std::string> callstack_skipped_module_prefixes    = {})
    {
        auto metadata = std::make_shared<metadata_registry>();
        rocpd_processor_harness::seed_process(*metadata);
        if(metadata_setup)
        {
            metadata_setup(*metadata);
        }
        m_harness.prepare(std::move(metadata), agents, k_db_path,
                          std::move(callstack_skipped_module_prefixes));
    }

    /// Gives the processor what @p stream holds since the last call.
    void process(rocprofsys::trace_cache::testing::stream_writer& stream) const
    {
        for(const auto& chunk : stream.take_chunks())
        {
            processor().handle(chunk);
        }
    }

    [[nodiscard]] const fake_writer&         writer() const { return m_harness.writer(); }
    [[nodiscard]] rocpd_processor_t<policy>& processor() const
    {
        return m_harness.processor();
    }

    [[nodiscard]] nlohmann::json process_extdata() const
    {
        if(writer().processes().size() != 1U)
        {
            throw std::runtime_error("expected exactly one registered process");
        }
        return nlohmann::json::parse(writer().processes().front().extdata);
    }

private:
    rocpd_processor_harness m_harness;
};

// ---- construction and metadata registration -------------------------------------

TEST_F(rocpd_processor_test_interface, constructor_rejects_null_writer)
{
    EXPECT_THROW((rocpd_processor_t<policy>{
                     std::make_shared<metadata_registry>(),
                     std::make_shared<rocprofsys::agent_manager>(),
                     rocprofsys::trace_cache::rocpd_output{
                         .path = k_db_path, .pid = static_cast<pid_t>(k_pid) },
                     std::unique_ptr<fake_writer>{}, std::vector<std::string>{} }),
                 std::invalid_argument);
}

TEST_F(rocpd_processor_test_interface, prepare_registers_node_process_and_thread)
{
    prepare({});

    const auto& host = rocprofsys::node_info::get_instance();
    EXPECT_EQ(writer().nodes(), (std::set<size_t>{ host.id }));

    ASSERT_EQ(writer().processes().size(), 1U);
    const auto& process = writer().processes().front();
    EXPECT_EQ(process.pid, k_pid);
    EXPECT_EQ(process.ppid, k_ppid);
    EXPECT_EQ(process.command, "test_binary");
    EXPECT_EQ(process.start, rocpd_processor_harness::k_process_start);
    EXPECT_EQ(process.end, rocpd_processor_harness::k_process_end);

    ASSERT_EQ(writer().threads().size(), 1U);
    const auto& thread = writer().threads().front();
    EXPECT_EQ(thread.thread_id, k_thread_id);
    EXPECT_EQ(thread.name, "Thread 300");
    EXPECT_EQ(thread.start, rocpd_processor_harness::k_process_start);
    EXPECT_EQ(thread.end, rocpd_processor_harness::k_process_end);
}

TEST_F(rocpd_processor_test_interface, prepare_registers_all_agent_types)
{
    prepare({ rocpd_processor_harness::gpu_agent(), rocpd_processor_harness::cpu_agent(),
              rocpd_processor_harness::nic_agent() });

    EXPECT_THAT(writer().agents(),
                ElementsAre(AllOf(Field(&agent_record::unique_id, gpu_key()),
                                  Field(&agent_record::absolute_index, 0U),
                                  Field(&agent_record::name, "gfx90a"),
                                  Field(&agent_record::model_name, "MI210"),
                                  Field(&agent_record::vendor_name, "AMD"),
                                  Field(&agent_record::product_name, "Instinct MI210")),
                            AllOf(Field(&agent_record::unique_id, cpu_key()),
                                  Field(&agent_record::absolute_index, 1U),
                                  Field(&agent_record::product_name, "EPYC 7763")),
                            AllOf(Field(&agent_record::unique_id, nic_key()),
                                  Field(&agent_record::absolute_index, 2U),
                                  Field(&agent_record::vendor_name, "AI NIC"))));
}

TEST_F(rocpd_processor_test_interface, prepare_registers_queues_streams_and_kernels)
{
    prepare({ rocpd_processor_harness::gpu_agent() }, [](metadata_registry& metadata) {
        seed_queue_stream(metadata);
        seed_kernel_symbol(metadata);
    });

    EXPECT_EQ(writer().queues(), (std::set<size_t>{ 0, k_queue_id }));
    EXPECT_EQ(writer().streams(), (std::set<size_t>{ k_stream_id }));
    EXPECT_EQ(writer().code_objects(), (std::set<size_t>{ k_code_object }));
    EXPECT_EQ(writer().kernel_symbols(), (std::set<size_t>{ k_kernel_id }));
    EXPECT_TRUE(writer().strings().contains(k_kernel_name));
}

TEST_F(rocpd_processor_test_interface, prepare_passes_environment_and_agent_info_through)
{
    const auto environment = nlohmann::json{ { "MPI_COMM_WORLD_SIZE", 2 } }.dump();
    rocprofiler_agent_v0_t agent_data{};
    agent_data.type         = ROCPROFILER_AGENT_TYPE_GPU;
    agent_data.name         = "gfx90a";
    agent_data.vendor_name  = "AMD";
    agent_data.product_name = "Instinct MI210";
    agent_data.model_name   = "MI210";
    auto gpu                = rocpd_processor_harness::gpu_agent();
    gpu.agent_info          = rocprofsys::agent_info::to_json_string(agent_data);

    prepare({ gpu }, [&](metadata_registry& metadata) {
        auto proc        = metadata.get_process_info();
        proc.environment = environment;
        metadata.set_process(proc);
    });

    EXPECT_EQ(writer().processes().front().environment, environment);
    ASSERT_EQ(writer().agents().size(), 1U);
    EXPECT_EQ(writer().agents().front().extdata, gpu.agent_info);
}

TEST_F(rocpd_processor_test_interface, process_extdata_names_database_and_keeps_keys)
{
    prepare({}, [](metadata_registry& metadata) {
        auto proc    = metadata.get_process_info();
        proc.extdata = nlohmann::json{
            { "output_path", "/stale/dir" },
            { "output_file", "stale.db" },
            { "keep", "me" }
        }.dump();
        metadata.set_process(proc);
    });

    const auto                  extdata = process_extdata();
    const std::filesystem::path db_path{ k_db_path };
    EXPECT_EQ(extdata.at("output_path"), db_path.parent_path().string());
    EXPECT_EQ(extdata.at("output_file"), db_path.filename().string());
    EXPECT_EQ(extdata.at("keep"), "me");
}

TEST_F(rocpd_processor_test_interface, process_extdata_malformed_json_is_replaced)
{
    prepare({}, [](metadata_registry& metadata) {
        auto proc    = metadata.get_process_info();
        proc.extdata = "{not json";
        metadata.set_process(proc);
    });

    const auto extdata = process_extdata();
    EXPECT_EQ(extdata.size(), 2U) << extdata.dump();
    EXPECT_EQ(extdata.at("output_file"), "rocpd_test.db");
}

TEST_F(rocpd_processor_test_interface, process_extdata_non_object_json_is_replaced)
{
    prepare({}, [](metadata_registry& metadata) {
        auto proc    = metadata.get_process_info();
        proc.extdata = "[1, 2, 3]";
        metadata.set_process(proc);
    });

    const auto extdata = process_extdata();
    EXPECT_EQ(extdata.size(), 2U) << extdata.dump();
    EXPECT_EQ(extdata.at("output_file"), "rocpd_test.db");
}

TEST_F(rocpd_processor_test_interface, pmc_info_keeps_target_arch_per_agent)
{
    prepare(
        { rocpd_processor_harness::gpu_agent(), rocpd_processor_harness::nic_agent() },
        [](metadata_registry& metadata) {
            metadata.add_pmc_info(make_pmc_row(agent_type::gpu, "gfx_busy", "GPU"));
            metadata.add_pmc_info(
                make_pmc_row(agent_type::nic, "nic_rx_ucast_bytes", "NIC"));
        });

    ASSERT_EQ(writer().pmc_infos().size(), 2U);
    const auto arch_of = [this](const pmc_key& key) -> std::optional<std::string> {
        const auto& infos = writer().pmc_infos();
        const auto  found = std::ranges::find(infos, key, &pmc_info_record::unique_id);
        if(found == infos.end())
        {
            throw std::runtime_error("pmc_info not registered: " + key.name);
        }
        return found->target_arch;
    };
    EXPECT_EQ(arch_of({ "gfx_busy", gpu_key() }), "GPU");
    EXPECT_EQ(arch_of({ "nic_rx_ucast_bytes", nic_key() }), "NIC");
}

TEST_F(rocpd_processor_test_interface, pmc_info_with_invalid_target_arch_is_rejected)
{
    auto metadata = std::make_shared<metadata_registry>();
    rocpd_processor_harness::seed_process(*metadata);
    metadata->add_pmc_info(make_pmc_row(agent_type::nic, "nic_rx_ucast_bytes", "AINIC"));
    rocpd_processor_harness harness;
    harness.build(metadata, { rocpd_processor_harness::nic_agent() });

    EXPECT_THROW(harness.processor().prepare_for_processing(), std::invalid_argument);
    EXPECT_TRUE(harness.writer().pmc_infos().empty());
}

// ---- trace events -----------------------------------------------------------------

TEST_F(rocpd_processor_test_interface, kernel_dispatch_maps_sample_fields)
{
    prepare({ rocpd_processor_harness::gpu_agent() }, seed_dispatch_metadata);

    const kernel_dispatch_spec spec{};
    processor().handle(make_kernel_dispatch(spec));

    const std::array<size_t, 3> workgroup{ spec.workgroup_size_x, spec.workgroup_size_y,
                                           spec.workgroup_size_z };
    const std::array<size_t, 3> grid{ spec.grid_size_x, spec.grid_size_y,
                                      spec.grid_size_z };
    EXPECT_THAT(writer().kernel_dispatches(),
                ElementsAre(AllOf(
                    Field(&kernel_dispatch_record::name, k_kernel_name),
                    Field(&kernel_dispatch_record::category, "rocm_kernel_dispatch"),
                    Field(&kernel_dispatch_record::stack_id, spec.correlation_id),
                    Field(&kernel_dispatch_record::parent_stack_id, spec.ancestor_id),
                    Field(&kernel_dispatch_record::dispatch_id, spec.dispatch_id),
                    Field(&kernel_dispatch_record::kernel_symbol_id, k_kernel_id),
                    Field(&kernel_dispatch_record::start_timestamp, spec.start_timestamp),
                    Field(&kernel_dispatch_record::end_timestamp, spec.end_timestamp),
                    Field(&kernel_dispatch_record::workgroup_size, workgroup),
                    Field(&kernel_dispatch_record::grid_size, grid),
                    Field(&kernel_dispatch_record::agent, gpu_key()),
                    Field(&kernel_dispatch_record::queue_id, k_queue_id),
                    Field(&kernel_dispatch_record::stream_id, k_stream_id))));
}

TEST_F(rocpd_processor_test_interface, kernel_dispatch_on_unregistered_queue_throws)
{
    static constexpr std::uint64_t k_unknown_queue = 99;
    prepare({ rocpd_processor_harness::gpu_agent() }, seed_dispatch_metadata);

    EXPECT_THROW(
        processor().handle(make_kernel_dispatch({ .queue_id = k_unknown_queue })),
        std::runtime_error);
    EXPECT_TRUE(writer().kernel_dispatches().empty());
}

TEST_F(rocpd_processor_test_interface, kernel_dispatch_without_kernel_symbol_throws)
{
    static constexpr std::uint64_t k_unknown_kernel = 1234;
    prepare({ rocpd_processor_harness::gpu_agent() }, seed_dispatch_metadata);

    EXPECT_THROW(
        processor().handle(make_kernel_dispatch({ .kernel_id = k_unknown_kernel })),
        std::runtime_error);
    EXPECT_TRUE(writer().kernel_dispatches().empty());
}

TEST_F(rocpd_processor_test_interface, region_maps_name_category_and_args)
{
    static constexpr std::uint64_t k_start_ts = 5000;
    static constexpr std::uint64_t k_end_ts   = 5200;
    prepare({});

    const auto args = get_args_string(function_args_t{ { .arg_number = 0U,
                                                         .arg_type   = "void*",
                                                         .arg_name   = "dst",
                                                         .arg_value  = "0x7f0000000000" },
                                                       { .arg_number = 1U,
                                                         .arg_type   = "size_t",
                                                         .arg_name   = "sizeBytes",
                                                         .arg_value  = "4096" } });
    processor().handle(region_sample{ k_thread_id, "hipMemcpy", 1, 0, k_start_ts,
                                      k_end_ts, "", args, "HIP_API" });

    ASSERT_EQ(writer().regions().size(), 1U);
    const auto& region = writer().regions().front();
    EXPECT_EQ(region.name, "hipMemcpy");
    EXPECT_EQ(region.category, "HIP_API");
    EXPECT_EQ(region.start_timestamp, k_start_ts);
    EXPECT_EQ(region.end_timestamp, k_end_ts);
    EXPECT_EQ(region.thread_id, k_thread_id);
    ASSERT_EQ(region.args.size(), 2U);
    EXPECT_EQ(region.args[0].position, 0U);
    EXPECT_EQ(region.args[0].type, "void*");
    EXPECT_EQ(region.args[0].name, "dst");
    EXPECT_EQ(region.args[0].value, "0x7f0000000000");
    EXPECT_EQ(region.args[1].position, 1U);
    EXPECT_EQ(region.args[1].type, "size_t");
    EXPECT_EQ(region.args[1].name, "sizeBytes");
    EXPECT_EQ(region.args[1].value, "4096");
}

TEST_F(rocpd_processor_test_interface, region_call_stack_goes_to_event_extdata)
{
    static constexpr std::uint64_t k_start_ts   = 15000;
    static constexpr std::uint64_t k_end_ts     = 15500;
    static constexpr const char*   k_call_stack = R"([{"function": "main"}])";
    prepare({});

    processor().handle(region_sample{ k_thread_id, "hsa_signal_wait", 1, 0, k_start_ts,
                                      k_end_ts, k_call_stack, "", "HSA_API" });

    ASSERT_EQ(writer().regions().size(), 1U);
    EXPECT_EQ(writer().regions().front().event_extdata, k_call_stack);
    EXPECT_TRUE(writer().regions().front().args.empty());
}

TEST_F(rocpd_processor_test_interface, region_on_unregistered_thread_throws)
{
    static constexpr std::uint64_t k_unknown_thread = 999;
    prepare({});

    EXPECT_THROW(processor().handle(region_sample{ k_unknown_thread, "orphan", 1, 0, 1, 2,
                                                   "", "", "HIP_API" }),
                 std::runtime_error);
}

TEST_F(rocpd_processor_test_interface, backtrace_region_uses_its_track)
{
    static constexpr std::uint64_t k_start_ts = 8000;
    static constexpr std::uint64_t k_end_ts   = 8500;
    prepare({}, [](metadata_registry& metadata) {
        metadata.ensure_track("Sampling [CPU 0]", k_thread_id, std::string{});
    });

    processor().handle(backtrace_region_sample{
        0, k_thread_id, "Sampling [CPU 0]", "backtrace_sample_func", k_start_ts, k_end_ts,
        "sampling", R"({"backtrace": true})", "", "" });

    ASSERT_EQ(writer().regions().size(), 1U);
    const auto& region = writer().regions().front();
    EXPECT_EQ(region.name, "backtrace_sample_func");
    EXPECT_EQ(region.category, "sampling");
    EXPECT_EQ(region.track_name, "Sampling [CPU 0]");
    EXPECT_EQ(region.start_timestamp, k_start_ts);
    EXPECT_EQ(region.end_timestamp, k_end_ts);
}

TEST_F(rocpd_processor_test_interface, backtrace_region_without_track_throws)
{
    prepare({});

    EXPECT_THROW(
        processor().handle(backtrace_region_sample{ 0, k_thread_id, "Sampling", "bt_func",
                                                    1, 2, "sampling", "", "", "" }),
        std::runtime_error);
}

TEST_F(rocpd_processor_test_interface, memory_copy_maps_agents_and_addresses)
{
    prepare(
        { rocpd_processor_harness::gpu_agent(), rocpd_processor_harness::cpu_agent() },
        seed_stream);

    const auto sample = make_memory_copy();
    processor().handle(sample);

    EXPECT_THAT(writer().memory_copies(),
                ElementsAre(AllOf(
                    Field(&memory_copy_record::name, "MEMORY_COPY_HOST_TO_DEVICE"),
                    Field(&memory_copy_record::category, "rocm_memory_copy"),
                    Field(&memory_copy_record::start_timestamp, sample.start_timestamp),
                    Field(&memory_copy_record::end_timestamp, sample.end_timestamp),
                    Field(&memory_copy_record::size, sample.bytes),
                    Field(&memory_copy_record::dst_agent, gpu_key()),
                    Field(&memory_copy_record::src_agent, cpu_key()),
                    Field(&memory_copy_record::dst_address, sample.dst_address_value),
                    Field(&memory_copy_record::src_address, sample.src_address_value),
                    Field(&memory_copy_record::queue_id, 0U),
                    Field(&memory_copy_record::stream_id, k_stream_id))));
}

TEST_F(rocpd_processor_test_interface, memory_copy_on_unregistered_stream_throws)
{
    prepare(
        { rocpd_processor_harness::gpu_agent(), rocpd_processor_harness::cpu_agent() });

    EXPECT_THROW(processor().handle(make_memory_copy()), std::runtime_error);
    EXPECT_TRUE(writer().memory_copies().empty());
}

TEST_F(rocpd_processor_test_interface, scratch_memory_maps_to_scratch_alloc)
{
    prepare({ rocpd_processor_harness::gpu_agent() }, seed_queue_stream);

    const auto sample = make_scratch_memory("SCRATCH_MEMORY_ALLOC");
    processor().handle(sample);

    ASSERT_EQ(writer().memory_allocs().size(), 1U);
    const auto& alloc = writer().memory_allocs().front();
    EXPECT_EQ(alloc.type, "ALLOC");
    EXPECT_EQ(alloc.level, "SCRATCH");
    EXPECT_EQ(alloc.category, "rocm_scratch_memory");
    EXPECT_EQ(alloc.size, sample.allocation_size);
    EXPECT_EQ(alloc.start_timestamp, sample.start_timestamp);
    EXPECT_EQ(alloc.end_timestamp, sample.end_timestamp);
    EXPECT_EQ(alloc.agent, gpu_key());
    EXPECT_EQ(nlohmann::json::parse(alloc.extdata).at("flags"), "100");
}

// The rocpd schema has no ASYNC_RECLAIM type.
TEST_F(rocpd_processor_test_interface, scratch_async_reclaim_maps_to_scratch_reclaim)
{
    prepare({ rocpd_processor_harness::gpu_agent() }, seed_queue_stream);

    processor().handle(make_scratch_memory("SCRATCH_MEMORY_ASYNC_RECLAIM"));

    ASSERT_EQ(writer().memory_allocs().size(), 1U);
    EXPECT_EQ(writer().memory_allocs().front().type, "RECLAIM");
    EXPECT_EQ(writer().memory_allocs().front().level, "SCRATCH");
}

#if(ROCPROFILER_VERSION >= 600)
TEST_F(rocpd_processor_test_interface, memory_allocate_maps_to_real_alloc)
{
    static constexpr std::uint64_t k_start_ts    = 7000;
    static constexpr std::uint64_t k_end_ts      = 7200;
    static constexpr std::uint64_t k_alloc_size  = 8192;
    static constexpr std::uint64_t k_address     = 0x7F0000100000;
    static constexpr std::uint64_t k_correlation = 200;
    static constexpr std::uint64_t k_ancestor    = 100;
    prepare({ rocpd_processor_harness::gpu_agent() }, seed_stream);

    processor().handle(memory_allocate_sample{
        k_start_ts, k_end_ts, k_thread_id, k_gpu_handle, "MEMORY_ALLOCATION_ALLOCATE",
        static_cast<std::int32_t>(ROCPROFILER_MEMORY_ALLOCATION_ALLOCATE), k_alloc_size,
        k_correlation, k_ancestor, k_address, k_stream_id });

    EXPECT_THAT(
        writer().memory_allocs(),
        ElementsAre(AllOf(Field(&memory_alloc_record::type, "ALLOC"),
                          Field(&memory_alloc_record::level, "REAL"),
                          Field(&memory_alloc_record::category, "rocm_memory_allocate"),
                          Field(&memory_alloc_record::size, k_alloc_size),
                          Field(&memory_alloc_record::address, k_address),
                          Field(&memory_alloc_record::agent, gpu_key()))));
}
#endif

// ---- PMC samples ------------------------------------------------------------------

TEST_F(rocpd_processor_test_interface, pmc_event_maps_value_track_and_pmc_id)
{
    static constexpr double k_value = 1024.0;
    prepare({ rocpd_processor_harness::gpu_agent() }, [](metadata_registry& metadata) {
        metadata.add_pmc_info(make_pmc_row(agent_type::gpu, "SQ_WAVES", "GPU"));
        metadata.ensure_track("SQ_WAVES [GPU 0]", k_thread_id, std::string{});
    });

    processor().handle(make_sq_waves_event(k_value));

    ASSERT_EQ(writer().pmc_events().size(), 1U);
    const auto& event = writer().pmc_events().front();
    EXPECT_EQ(event.pmc, (pmc_key{ "SQ_WAVES", gpu_key() }));
    EXPECT_DOUBLE_EQ(event.value, k_value);
    EXPECT_EQ(event.track.name, "SQ_WAVES [GPU 0]");
    EXPECT_EQ(event.track.process_id, k_pid);
    EXPECT_EQ(event.track.thread_id, k_thread_id);
}

TEST_F(rocpd_processor_test_interface, pmc_event_without_pmc_info_throws)
{
    prepare({ rocpd_processor_harness::gpu_agent() }, seed_sq_waves_track);

    EXPECT_THROW(processor().handle(make_sq_waves_event(1.0)), std::runtime_error);
    EXPECT_TRUE(writer().pmc_events().empty());
}

TEST_F(rocpd_processor_test_interface, pmc_event_without_track_throws)
{
    prepare({ rocpd_processor_harness::gpu_agent() }, seed_sq_waves_pmc);

    EXPECT_THROW(processor().handle(make_sq_waves_event(1.0)), std::runtime_error);
    EXPECT_TRUE(writer().pmc_events().empty());
}

TEST_F(rocpd_processor_test_interface, in_time_sample_inserts_zero_valued_cpu_pmc)
{
    static constexpr std::uint64_t k_timestamp = 9500;
    static constexpr size_t        k_stack_id  = 5;
    prepare({ rocpd_processor_harness::cpu_agent() }, [](metadata_registry& metadata) {
        seed_process_pmc(metadata, agent_type::cpu, "my_track", "CPU");
    });

    processor().handle(in_time_sample{ 0, "my_track", k_timestamp,
                                       R"({"metadata": "test"})", k_stack_id, 3, 0, "",
                                       "", 0 });

    ASSERT_EQ(writer().pmc_events().size(), 1U);
    const auto& event = writer().pmc_events().front();
    EXPECT_EQ(event.pmc, (pmc_key{ "my_track", cpu_key() }));
    EXPECT_DOUBLE_EQ(event.value, 0.0);
    EXPECT_EQ(event.timestamp, k_timestamp);
    EXPECT_EQ(event.event_extdata, R"({"metadata": "test"})");
}

TEST_F(rocpd_processor_test_interface, kfd_sample_inserts_region_and_pmc)
{
    static constexpr std::uint64_t k_start_ts = 14000;
    static constexpr std::uint64_t k_end_ts   = 14500;
    prepare({ rocpd_processor_harness::gpu_agent() }, [](metadata_registry& metadata) {
        metadata.add_pmc_info(make_pmc_row(agent_type::gpu, "kfd_page_fault", "GPU"));
        metadata.ensure_track("KFD Events [GPU 0]", k_thread_id, std::string{});
    });

    const auto args =
        get_args_string(function_args_t{ { .arg_number = 0U,
                                           .arg_type   = "std::uint64_t",
                                           .arg_name   = "address",
                                           .arg_value  = "0x7f4a00001000" } });
    processor().handle(
        kfd_sample{ k_thread_id, "KFD_PAGE_FAULT", k_start_ts, k_end_ts, args, "kfd",
                    "KFD Events [GPU 0]", R"({"source": "kfd"})", 0,
                    static_cast<std::uint8_t>(agent_type::gpu), "kfd_page_fault", 1.0,
                    static_cast<std::int64_t>(k_thread_id) });

    EXPECT_THAT(
        writer().regions(),
        ElementsAre(AllOf(Field(&region_record::name, "KFD_PAGE_FAULT"),
                          Field(&region_record::category, "kfd"),
                          Field(&region_record::args,
                                ElementsAre(Field(&arg_record::name, "address"))))));
    EXPECT_THAT(
        writer().pmc_events(),
        ElementsAre(AllOf(pmc_event_is({ "kfd_page_fault", gpu_key() }, 1.0),
                          Field(&pmc_event_record::timestamp, k_start_ts),
                          Field(&pmc_event_record::track,
                                AllOf(Field(&track_key::name, "KFD Events [GPU 0]"),
                                      Field(&track_key::thread_id, k_thread_id))))));
}

// ---- whole run ----------------------------------------------------------------------

TEST_F(rocpd_processor_test_interface, mixed_event_types_in_one_run)
{
    prepare(
        { rocpd_processor_harness::gpu_agent(), rocpd_processor_harness::cpu_agent() },
        [](metadata_registry& metadata) {
            seed_queue_stream(metadata);
            seed_kernel_symbol(metadata);
            metadata.ensure_track("Sampling", k_thread_id, std::string{});
        });

    processor().handle(region_sample{ k_thread_id, "hipLaunchKernel", 1, 0,
                                      k_region_start, k_region_end, "", "", "HIP_API" });
    processor().handle(make_kernel_dispatch({}));
    processor().handle(make_memory_copy());
    processor().handle(make_scratch_memory("SCRATCH_MEMORY_ALLOC"));
    processor().handle(backtrace_region_sample{ 0, k_thread_id, "Sampling", "bt_func",
                                                k_backtrace_start, k_backtrace_end,
                                                "sampling", "", "", "" });
    processor().finalize_processing();

    EXPECT_EQ(writer().regions().size(), 2U);
    EXPECT_EQ(writer().kernel_dispatches().size(), 1U);
    EXPECT_EQ(writer().memory_copies().size(), 1U);
    EXPECT_EQ(writer().memory_allocs().size(), 1U);
    EXPECT_EQ(writer().flush_count(), 1U);
}

// ---- call-stack sampler ---------------------------------------------------------

constexpr std::uint64_t k_sampled_address  = 0x1234'abcd;
constexpr std::uint32_t k_unknown_thread   = 999;
constexpr std::uint64_t k_sample_period_ns = 1000;

constexpr std::uint64_t
sample_time(std::uint64_t number)
{
    return number * k_sample_period_ns;
}

/// Thread and time of each region.
std::vector<std::array<std::uint64_t, 3>>
region_times(const fake_writer& writer)
{
    std::vector<std::array<std::uint64_t, 3>> times;
    times.reserve(writer.regions().size());
    for(const auto& region : writer.regions())
    {
        times.push_back(
            { region.thread_id, region.start_timestamp, region.end_timestamp });
    }
    return times;
}

/// What every region of a sample at k_sampled_address on the known thread holds.
void
expect_sampled_region(const region_record& region)
{
    EXPECT_EQ(region.name, "0x1234abcd");
    EXPECT_EQ(region.category, "timer_sampling");
    EXPECT_EQ(region.track_name, "Thread 300");
    EXPECT_EQ(nlohmann::json::parse(region.event_extdata).at("pc"), "1234ABCD");
}

TEST_F(rocpd_processor_test_interface,
       sampled_thread_gets_its_track_once_and_every_region)
{
    prepare({});
    rocprofsys::trace_cache::testing::stream_writer stream;

    stream.snapshot(k_thread_id, sample_time(1), k_sampled_address);
    process(stream);
    EXPECT_EQ(writer().track_registrations("Thread 300"), 1U);

    stream.snapshot(k_thread_id, sample_time(2), k_sampled_address);
    stream.snapshot(k_thread_id, sample_time(3), k_sampled_address);
    process(stream);
    stream.snapshot(k_thread_id, sample_time(4), k_sampled_address);
    process(stream);

    EXPECT_EQ(writer().track_registrations("Thread 300"), 1U);
    EXPECT_THAT(region_times(writer()),
                ElementsAre(std::array{ k_thread_id, sample_time(0), sample_time(1) },
                            std::array{ k_thread_id, sample_time(1), sample_time(2) },
                            std::array{ k_thread_id, sample_time(2), sample_time(3) },
                            std::array{ k_thread_id, sample_time(3), sample_time(4) }));
    for(const auto& region : writer().regions())
    {
        expect_sampled_region(region);
    }
}

TEST_F(rocpd_processor_test_interface, each_sampled_thread_gets_its_own_track)
{
    constexpr std::uint64_t k_second_thread = k_thread_id + 1;
    prepare({}, [](metadata_registry& metadata) {
        rocprofsys::trace_cache::info::thread thread{};
        thread.parent_process_id = static_cast<std::int32_t>(k_ppid);
        thread.process_id        = static_cast<std::int32_t>(k_pid);
        thread.thread_id         = k_second_thread;
        metadata.ensure_thread(thread.thread_id, [&] { return thread; });
    });
    rocprofsys::trace_cache::testing::stream_writer stream;

    for(const std::uint64_t number : { 1, 2, 3 })
    {
        stream.snapshot(k_thread_id, sample_time(number), k_sampled_address);
        stream.snapshot(k_second_thread, sample_time(number), k_sampled_address);
    }
    process(stream);

    EXPECT_EQ(writer().track_registrations("Thread 300"), 1U);
    EXPECT_EQ(writer().track_registrations("Thread 301"), 1U);
    EXPECT_THAT(
        region_times(writer()),
        ElementsAre(std::array{ k_thread_id, sample_time(0), sample_time(1) },
                    std::array{ k_second_thread, sample_time(0), sample_time(1) },
                    std::array{ k_thread_id, sample_time(1), sample_time(2) },
                    std::array{ k_second_thread, sample_time(1), sample_time(2) },
                    std::array{ k_thread_id, sample_time(2), sample_time(3) },
                    std::array{ k_second_thread, sample_time(2), sample_time(3) }));
}

TEST_F(rocpd_processor_test_interface, region_after_a_wait_covers_only_the_cpu_time)
{
    // Shorter than a tick of any kernel (at least 1 ms): it shows too.
    constexpr std::uint64_t k_wait = 500'000;
    prepare({});
    rocprofsys::trace_cache::testing::stream_writer stream;

    stream.snapshot(k_thread_id, sample_time(1), k_sampled_address, k_sample_period_ns);
    stream.snapshot(k_thread_id, sample_time(2), k_sampled_address, k_sample_period_ns);
    stream.snapshot(k_thread_id, sample_time(3) + k_wait, k_sampled_address,
                    k_sample_period_ns);
    process(stream);

    EXPECT_THAT(region_times(writer()),
                ElementsAre(std::array{ k_thread_id, sample_time(0), sample_time(1) },
                            std::array{ k_thread_id, sample_time(1), sample_time(2) },
                            std::array{ k_thread_id, sample_time(2) + k_wait,
                                        sample_time(3) + k_wait }));
}

TEST_F(rocpd_processor_test_interface, frames_of_a_skipped_module_give_no_region)
{
    constexpr std::uint64_t k_module_base = 0x7f00'0040'0000;
    constexpr std::uint64_t k_module_size = 0x1000;
    constexpr std::uint64_t k_inside      = k_module_base + 0x100;
    prepare({}, {}, { "libskipped" });
    rocprofsys::trace_cache::testing::stream_writer stream;
    stream.modules({ .timestamp_ns = 1,
                     .modules      = { { .base_va     = k_module_base,
                                         .size        = k_module_size,
                                         .file_offset = 0,
                                         .path        = "/no/such/libskipped.so" } } });

    stream.snapshot(k_thread_id, sample_time(1), k_inside);
    stream.snapshot(k_thread_id, sample_time(2), k_inside);
    stream.snapshot(k_thread_id, sample_time(3), k_sampled_address);
    process(stream);

    EXPECT_THAT(region_times(writer()),
                ElementsAre(std::array{ k_thread_id, sample_time(2), sample_time(3) }));
}

TEST_F(rocpd_processor_test_interface, slice_of_a_thread_missing_from_the_metadata_throws)
{
    prepare({});
    rocprofsys::trace_cache::testing::stream_writer stream;

    // The first sample of the thread already gives a slice.
    stream.snapshot(k_unknown_thread, sample_time(1), k_sampled_address);
    stream.snapshot(k_unknown_thread, sample_time(2), k_sampled_address);

    EXPECT_THROW(process(stream), std::logic_error);
    EXPECT_EQ(writer().track_registrations("Thread 999"), 0U);
}

TEST_F(rocpd_processor_test_interface, finalize_flushes_writer_once)
{
    prepare({});

    processor().finalize_processing();

    EXPECT_EQ(writer().flush_count(), 1U);
}

}  // namespace
