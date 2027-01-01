// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "agent_manager.hpp"
#include "config.hpp"
#include "core/collection/counter_schema.hpp"
#include "core/perfetto/emitter.hpp"
#include "core/perfetto/fwd.hpp"
#include "core/trace_cache/callstack_decoder.hpp"
#include "core/trace_cache/counter_records.hpp"
#include "core/trace_cache/counter_schema_table.hpp"
#include "core/trace_cache/metadata_registry.hpp"
#include "core/trace_cache/sample_processor_interface.hpp"
#include "core/trace_cache/sample_type.hpp"
#include <cstdint>

#include "core/perfetto/category_registry.hpp"
#include <sys/types.h>

#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace rocprofsys
{
namespace trace_cache
{
class perfetto_processor_t : public sample_processor_interface
{
public:
    /**
     * @param metadata                         Registry the cached samples refer to.
     * @param agent_mngr                       Agents the cached samples refer to.
     * @param pid                              The process whose cache file this reads.
     * @param callstack_skipped_module_prefixes Passed to the call-stack decoder.
     */
    perfetto_processor_t(const std::shared_ptr<metadata_registry>& metadata,
                         const std::shared_ptr<agent_manager>& agent_mngr, pid_t pid,
                         std::vector<std::string> callstack_skipped_module_prefixes);

    void prepare_for_processing() override;
    // Cached-mode drain runs at cache_manager scope (engine.stop()); per-pid
    // finalize only reports the call-stack data losses.
    void finalize_processing() override {}

    void handle(const kernel_dispatch_sample& sample) override;
    void handle(const scratch_memory_sample& sample) override;
    void handle(const memory_copy_sample& sample) override;
    void handle(const memory_allocate_sample& sample) override;
    void handle(const region_sample& sample) override;
    void handle(const in_time_sample& sample) override;
    void handle(const pmc_event_with_sample& sample) override;
    void handle(const backtrace_region_sample& sample) override;
    void handle(const kfd_sample& sample) override;
    void handle(const parsed_counter_sample& sample) override;
    void handle(const gap_marker& gap) override;
    void handle(const callstack_chunk& sample) override;

private:
    using counter_emitter_t = void (*)(const ::perfetto::CounterTrack&, std::uint64_t,
                                       double);

    /** One counter track of a schema column, resolved once before processing. */
    struct counter_slot
    {
        /** Empty (and emit null): unknown category, warned at build. */
        std::optional<::perfetto::CounterTrack> track;
        counter_emitter_t                       emit      = nullptr;
        bool                                    had_value = false;
    };

    template <typename CategoryT>
    static counter_slot make_counter_slot(const collection::column_spec& column);
    static counter_slot resolve_counter_slot(const collection::column_spec& column);

    // Returns the ::perfetto::Track for the given (category, args...) key; the
    // descriptor is announced only on the first encounter.
    template <typename CategoryT, typename FuncT, typename... Args>
    ::perfetto::Track get_or_create_track(CategoryT, FuncT&& desc_gen, Args&&... args);

    // Returns a cached per-thread ::perfetto::ThreadTrack for a system thread id,
    // created via ThreadTrack::ForThread on first use. Replayed region events are
    // emitted on the originating thread's track instead of the single replay thread.
    // Worker threads (sequent_value > 0) get a "Thread N" descriptor name.
    // The main thread keeps its default descriptor.
    ::perfetto::ThreadTrack get_thread_track(std::uint64_t thread_id);

    template <typename CategoryT>
    void emit_kfd_event(const kfd_sample& sample);
    void handle_kfd_page_fault(const kfd_sample& sample);
    void handle_kfd_page_migrate(const kfd_sample& sample);

    metadata_registry& m_metadata;
    std::uint64_t      m_process_id;
    agent_manager&     m_agent_manager;
    bool               m_use_annotations{ false };
    bool               m_default_group_by_queue{ true };

    // Each perfetto_processor_t instance is owned by a single consumer thread
    // for its entire lifetime (see process_buffered_storage in cache_manager.cpp).
    // No synchronization is required for instance-local state below.
    core::perfetto::track_names_t                              m_track_names;
    std::unordered_map<std::uint64_t, ::perfetto::ThreadTrack> m_thread_track_cache;
    std::unordered_map<std::uint32_t, agent_type>              m_kfd_node_type_cache;
    // KFD node_id -> per-type GPU index matching kfd_sample.device_id.
    std::unordered_map<std::uint32_t, std::uint32_t> m_kfd_node_to_gpu_index_cache;
    std::map<std::uint32_t, std::uint64_t>           m_unified_memory_fault_counts;
    counter_schema_table<counter_slot>               m_counters;
    callstack_decoder                                m_callstack_decoder;
};
}  // namespace trace_cache
}  // namespace rocprofsys
