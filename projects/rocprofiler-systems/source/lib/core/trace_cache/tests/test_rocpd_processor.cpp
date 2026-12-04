// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// rocpd_processor_t driven against fake_writer, which enforces profiler-hub's
// register-before-insert rules. A writer exception in these tests means the processor
// inserts something it did not register first.

#include "core/agent.hpp"
#include "core/agent_manager.hpp"
#include "core/common_types.hpp"
#include "core/node_info.hpp"
#include "core/trace_cache/metadata_registry.hpp"
#include "core/trace_cache/rocpd_processor_impl.hpp"
#include "core/trace_cache/sample_type.hpp"
#include "library/thread_info.hpp"

#include "fake_profiler_hub_writer.hpp"
#include "mock_profiler_hub_types.hpp"

#include <rocprofiler-sdk/callback_tracing.h>
#include <rocprofiler-sdk/version.h>

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <sys/types.h>
#include <unistd.h>
#include <unordered_map>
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
using rocprofsys::agent_manager;
using rocprofsys::agent_type;
using rocprofsys::function_args_t;
using rocprofsys::get_args_string;
using rocprofsys::trace_cache::kernel_dispatch_sample;
using rocprofsys::trace_cache::metadata_registry;
using rocprofsys::trace_cache::pmc_event_with_sample;
using rocprofsys::trace_cache::region_sample;
using rocprofsys::trace_cache::rocpd_processor_t;
using rocprofsys::trace_cache::info::pmc;
using rocprofsys::trace_cache::testing::mock_profiler_hub::agent_key;
using rocprofsys::trace_cache::testing::mock_profiler_hub::fake_writer;
using rocprofsys::trace_cache::testing::mock_profiler_hub::pmc_key;
using rocprofsys::trace_cache::testing::mock_profiler_hub::types;

using metadata_setup_fn = std::function<void(metadata_registry&)>;

class rocpd_processor_test_interface : public ::testing::Test
{
protected:
    static constexpr size_t        k_pid                = 200;
    static constexpr size_t        k_ppid               = 100;
    static constexpr size_t        k_thread_id          = 300;
    static constexpr size_t        k_queue_id           = 10;
    static constexpr size_t        k_stream_id          = 20;
    static constexpr std::uint64_t k_gpu_handle         = 1;
    static constexpr std::uint64_t k_kernel_id          = 7;
    static constexpr std::uint64_t k_code_object_id     = 1;
    static constexpr size_t        k_process_start      = 1'000'000'000'001'000;
    static constexpr size_t        k_process_end        = 1'000'000'000'009'000;
    static constexpr const char*   k_db_file_name       = "rocpd_test.db";
    static constexpr const char*   k_code_object_uri    = "file:///test_code_object.co";
    static constexpr const char*   k_kernel_symbol_name = "my_test_kernel";

    void SetUp() override
    {
        m_db_path =
            (std::filesystem::temp_directory_path() /
             ("rocpd_processor_test_" + std::to_string(::getpid())) / k_db_file_name)
                .string();
    }

    static agent gpu_agent()
    {
        agent result{};
        result.type              = agent_type::gpu;
        result.handle            = k_gpu_handle;
        result.device_type_index = 0;
        result.name              = "gfx90a";
        result.model_name        = "MI210";
        result.vendor_name       = "AMD";
        result.product_name      = "Instinct MI210";
        return result;
    }

    static pmc gpu_pmc_row(const char* name)
    {
        pmc row{};
        row.type             = agent_type::gpu;
        row.agent_type_index = 0;
        row.target_arch      = "GPU";
        row.name             = name;
        row.symbol           = name;
        row.description      = name;
        row.value_type       = "ABS";
        row.extdata          = "{}";
        return row;
    }

    static void seed_queue_stream(metadata_registry& metadata)
    {
        metadata.add_queue(k_queue_id);
        metadata.add_stream(k_stream_id);
    }

    static void seed_kernel_symbol(metadata_registry& metadata)
    {
        rocprofiler_callback_tracing_code_object_load_data_t code_object{};
        code_object.code_object_id = k_code_object_id;
        code_object.uri            = k_code_object_uri;
#if(ROCPROFILER_VERSION >= 600)
        code_object.agent_id.handle = k_gpu_handle;
#else
        code_object.rocp_agent.handle = k_gpu_handle;
#endif
        code_object.storage_type = ROCPROFILER_CODE_OBJECT_STORAGE_TYPE_MEMORY;
        metadata.add_code_object(code_object);

        rocprofiler_callback_tracing_code_object_kernel_symbol_register_data_t symbol{};
        symbol.kernel_id      = k_kernel_id;
        symbol.code_object_id = k_code_object_id;
        symbol.kernel_name    = k_kernel_symbol_name;
        metadata.add_kernel_symbol(symbol);
    }

    static kernel_dispatch_sample make_kernel_dispatch(std::uint64_t queue_id)
    {
        static constexpr std::uint64_t k_start_ts    = 5000;
        static constexpr std::uint64_t k_end_ts      = 6000;
        static constexpr std::uint64_t k_dispatch_id = 42;
        static constexpr std::uint32_t k_workgroup_x = 256;
        static constexpr std::uint32_t k_grid_x      = 1024;
        return kernel_dispatch_sample{ k_start_ts,  k_end_ts,
                                       k_thread_id, k_gpu_handle,
                                       k_kernel_id, k_dispatch_id,
                                       queue_id,    1,
                                       0,           0,
                                       0,           k_workgroup_x,
                                       1,           1,
                                       k_grid_x,    1,
                                       1,           k_stream_id };
    }

    static pmc_event_with_sample make_sq_waves_event(double value)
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

    // Builds the processor with the given agents and metadata, then registers metadata
    // (prepare_for_processing) as post-processing does before replaying samples.
    void prepare(const std::vector<agent>& agents,
                 const metadata_setup_fn&  metadata_setup = {})
    {
        auto metadata = std::make_shared<metadata_registry>();
        rocprofsys::trace_cache::info::process proc{};
        proc.pid     = static_cast<pid_t>(k_pid);
        proc.ppid    = static_cast<pid_t>(k_ppid);
        proc.command = "test_binary";
        proc.start   = k_process_start;
        proc.end     = k_process_end;
        metadata->set_process(proc);

        rocprofsys::trace_cache::info::thread thread{};
        thread.parent_process_id = static_cast<std::int32_t>(k_ppid);
        thread.process_id        = static_cast<std::int32_t>(k_pid);
        thread.thread_id         = k_thread_id;
        thread.start             = k_process_start;
        thread.end               = k_process_end;
        metadata->ensure_thread(thread.thread_id, [&] { return thread; });

        if(metadata_setup)
        {
            metadata_setup(*metadata);
        }

        auto manager = std::make_shared<agent_manager>();
        for(auto agent_entry : agents)
        {
            manager->insert_agent(agent_entry);
        }

        auto writer = std::make_unique<fake_writer>();
        m_writer    = writer.get();
        m_processor = std::make_unique<rocpd_processor_t<fake_writer, types>>(
            metadata, manager, static_cast<pid_t>(k_pid), m_db_path, std::move(writer));

        m_processor->prepare_for_processing();
    }

    [[nodiscard]] const fake_writer& writer() const { return *m_writer; }
    [[nodiscard]] rocpd_processor_t<fake_writer, types>& processor() const
    {
        return *m_processor;
    }

private:
    std::string                                            m_db_path;
    std::unique_ptr<rocpd_processor_t<fake_writer, types>> m_processor;
    const fake_writer*                                     m_writer = nullptr;
};

TEST_F(rocpd_processor_test_interface, constructor_rejects_null_writer)
{
    EXPECT_THROW(
        (rocpd_processor_t<fake_writer, types>{
            std::make_shared<metadata_registry>(), std::make_shared<agent_manager>(),
            static_cast<pid_t>(k_pid), "unused.db", std::unique_ptr<fake_writer>{} }),
        std::invalid_argument);
}

TEST_F(rocpd_processor_test_interface, prepare_registers_node_process_thread_and_agent)
{
    prepare({ gpu_agent() });

    const auto& host = rocprofsys::node_info::get_instance();
    EXPECT_EQ(writer().nodes(), (std::set<size_t>{ host.id }));

    ASSERT_EQ(writer().processes().size(), 1U);
    const auto& process = writer().processes().front();
    EXPECT_EQ(process.pid, k_pid);
    EXPECT_EQ(process.ppid, k_ppid);
    EXPECT_EQ(process.command, "test_binary");
    const auto extdata = nlohmann::json::parse(process.extdata);
    EXPECT_EQ(extdata.at("output_file"), k_db_file_name);

    EXPECT_EQ(writer().threads(), (std::set<size_t>{ k_thread_id }));

    ASSERT_EQ(writer().agents().size(), 1U);
    const auto& gpu = writer().agents().front();
    EXPECT_EQ(gpu.unique_id, (agent_key{ "GPU", 0 }));
    EXPECT_EQ(gpu.name, "gfx90a");
    EXPECT_EQ(gpu.product_name, "Instinct MI210");
}

TEST_F(rocpd_processor_test_interface, kernel_dispatch_maps_sample_fields)
{
    prepare({ gpu_agent() }, [](metadata_registry& metadata) {
        seed_queue_stream(metadata);
        seed_kernel_symbol(metadata);
    });

    const auto sample = make_kernel_dispatch(k_queue_id);
    processor().handle(sample);

    ASSERT_EQ(writer().kernel_dispatches().size(), 1U);
    const auto& dispatch = writer().kernel_dispatches().front();
    EXPECT_EQ(dispatch.name, k_kernel_symbol_name);
    EXPECT_EQ(dispatch.category, "rocm_kernel_dispatch");
    EXPECT_EQ(dispatch.dispatch_id, sample.dispatch_id);
    EXPECT_EQ(dispatch.kernel_symbol_id, k_kernel_id);
    EXPECT_EQ(dispatch.start_timestamp, sample.start_timestamp);
    EXPECT_EQ(dispatch.end_timestamp, sample.end_timestamp);
    EXPECT_EQ(dispatch.workgroup_size_x, sample.workgroup_size_x);
    EXPECT_EQ(dispatch.grid_size_x, sample.grid_size_x);
    EXPECT_EQ(dispatch.agent, (agent_key{ "GPU", 0 }));
    EXPECT_EQ(dispatch.queue_id, k_queue_id);
    EXPECT_EQ(dispatch.stream_id, k_stream_id);
}

TEST_F(rocpd_processor_test_interface, kernel_dispatch_on_unregistered_queue_throws)
{
    static constexpr std::uint64_t k_unknown_queue = 99;
    prepare({ gpu_agent() }, [](metadata_registry& metadata) {
        seed_queue_stream(metadata);
        seed_kernel_symbol(metadata);
    });

    EXPECT_THROW(processor().handle(make_kernel_dispatch(k_unknown_queue)),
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

TEST_F(rocpd_processor_test_interface, pmc_event_maps_value_track_and_pmc_id)
{
    static constexpr double k_value = 1024.0;
    prepare({ gpu_agent() }, [](metadata_registry& metadata) {
        metadata.add_pmc_info(gpu_pmc_row("SQ_WAVES"));
        metadata.ensure_track("SQ_WAVES [GPU 0]", k_thread_id, std::string{});
    });

    processor().handle(make_sq_waves_event(k_value));

    ASSERT_EQ(writer().pmc_events().size(), 1U);
    const auto& event = writer().pmc_events().front();
    EXPECT_EQ(event.pmc, (pmc_key{ "SQ_WAVES", agent_key{ "GPU", 0 } }));
    EXPECT_DOUBLE_EQ(event.value, k_value);
    EXPECT_EQ(event.track.name, "SQ_WAVES [GPU 0]");
    EXPECT_EQ(event.track.process_id, k_pid);
    EXPECT_EQ(event.track.thread_id, k_thread_id);
}

TEST_F(rocpd_processor_test_interface, pmc_event_without_pmc_info_throws)
{
    prepare({ gpu_agent() }, [](metadata_registry& metadata) {
        metadata.ensure_track("SQ_WAVES [GPU 0]", k_thread_id, std::string{});
    });

    EXPECT_THROW(processor().handle(make_sq_waves_event(1.0)), std::runtime_error);
    EXPECT_TRUE(writer().pmc_events().empty());
}

TEST_F(rocpd_processor_test_interface, finalize_flushes_writer_once)
{
    prepare({});

    processor().finalize_processing();

    EXPECT_EQ(writer().flush_count(), 1U);
}

}  // namespace
