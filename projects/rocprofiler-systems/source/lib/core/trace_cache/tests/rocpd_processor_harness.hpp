// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

// Builds rocpd_processor_t<policy> the way post-processing does: metadata
// and agents first, then prepare_for_processing() registers them with the writer.

#include "core/agent.hpp"
#include "core/agent_manager.hpp"
#include "core/trace_cache/metadata_registry.hpp"
#include "core/trace_cache/rocpd_processor.hpp"

#include "fake_profiler_hub_writer.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <sys/types.h>
#include <utility>
#include <vector>

namespace rocprofsys::trace_cache::testing
{

class rocpd_processor_harness
{
public:
    static constexpr size_t        k_pid           = 200;
    static constexpr size_t        k_ppid          = 100;
    static constexpr size_t        k_thread_id     = 300;
    static constexpr std::uint64_t k_gpu_handle    = 1;
    static constexpr std::uint64_t k_cpu_handle    = 2;
    static constexpr std::uint64_t k_nic_handle    = 3;
    static constexpr size_t        k_process_start = 1'000'000'000'001'000;
    static constexpr size_t        k_process_end   = 1'000'000'000'009'000;

    /// Process, one thread and queue 0 (rocprofiler-sdk.cpp registers queue 0 for
    /// memory copies, which carry no queue).
    static void seed_process(metadata_registry& metadata)
    {
        info::process proc{};
        proc.pid     = static_cast<pid_t>(k_pid);
        proc.ppid    = static_cast<pid_t>(k_ppid);
        proc.command = "test_binary";
        proc.start   = k_process_start;
        proc.end     = k_process_end;
        metadata.set_process(proc);

        info::thread thread{};
        thread.parent_process_id = static_cast<std::int32_t>(k_ppid);
        thread.process_id        = static_cast<std::int32_t>(k_pid);
        thread.thread_id         = k_thread_id;
        thread.start             = k_process_start;
        thread.end               = k_process_end;
        metadata.ensure_thread(thread.thread_id, [&] { return thread; });

        metadata.add_queue(0);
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

    static agent cpu_agent()
    {
        agent result{};
        result.type              = agent_type::cpu;
        result.handle            = k_cpu_handle;
        result.device_type_index = 0;
        result.name              = "CPU0";
        result.model_name        = "EPYC";
        result.vendor_name       = "AMD";
        result.product_name      = "EPYC 7763";
        return result;
    }

    static agent nic_agent()
    {
        agent result{};
        result.type              = agent_type::nic;
        result.handle            = k_nic_handle;
        result.device_id         = 0;
        result.device_type_index = 0;
        result.name              = "NIC0";
        result.model_name        = "CX7";
        result.vendor_name       = "AI NIC";
        result.product_name      = "AI NIC";
        return result;
    }

    /// Constructs the processor over @p metadata without registering anything yet.
    void build(std::shared_ptr<metadata_registry> metadata,
               const std::vector<agent>& agents, std::string db_path = "rocpd_test.db",
               std::vector<std::string> callstack_skipped_module_prefixes = {})
    {
        auto manager = std::make_shared<agent_manager>();
        for(auto agent_entry : agents)
        {
            manager->insert_agent(agent_entry);
        }

        auto writer = std::make_unique<mock_profiler_hub::fake_writer>();
        m_writer    = writer.get();
        m_processor = std::make_unique<rocpd_processor_t<mock_profiler_hub::policy>>(
            std::move(metadata), std::move(manager),
            rocpd_output{ .path = std::move(db_path), .pid = static_cast<pid_t>(k_pid) },
            std::move(writer), std::move(callstack_skipped_module_prefixes));
    }

    /// build() followed by prepare_for_processing().
    void prepare(std::shared_ptr<metadata_registry> metadata,
                 const std::vector<agent>& agents, std::string db_path = "rocpd_test.db",
                 std::vector<std::string> callstack_skipped_module_prefixes = {})
    {
        build(std::move(metadata), agents, std::move(db_path),
              std::move(callstack_skipped_module_prefixes));
        m_processor->prepare_for_processing();
    }

    [[nodiscard]] const mock_profiler_hub::fake_writer& writer() const
    {
        return *m_writer;
    }

    [[nodiscard]] rocpd_processor_t<mock_profiler_hub::policy>& processor() const
    {
        return *m_processor;
    }

private:
    std::unique_ptr<rocpd_processor_t<mock_profiler_hub::policy>> m_processor;
    const mock_profiler_hub::fake_writer*                         m_writer = nullptr;
};

}  // namespace rocprofsys::trace_cache::testing
