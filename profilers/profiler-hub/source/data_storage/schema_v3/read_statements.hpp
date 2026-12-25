// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "data_storage/backends/sqlite_backend.hpp"

#include "debug.hpp"

#include <array>
#include <cstddef>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

#include "queries/select/table_select_query.hpp"

namespace profiler_hub::data_storage::schema_v3
{

struct node_info_result
{
    size_t      node_id;
    size_t      hash;
    std::string machine_id;
    std::string system_name;
    std::string hostname;
    std::string release;
    std::string version;
    std::string hardware_name;
    std::string domain_name;
};

struct process_info_result
{
    size_t                     id{};
    size_t                     nid{};
    size_t                     pid{};
    std::optional<size_t>      ppid;
    std::optional<size_t>      init;
    std::optional<size_t>      fini;
    std::optional<size_t>      start;
    std::optional<size_t>      end;
    std::optional<std::string> command;
    std::string                environment;
    std::string                extdata;
};

struct string_result
{
    size_t      id{};
    std::string value;
};

struct stream_info_result
{
    size_t                     id{};
    size_t                     nid{};
    size_t                     pid{};
    std::optional<std::string> name;
    std::string                extdata;
};

struct queue_info_result
{
    size_t                     id{};
    size_t                     nid{};
    size_t                     pid{};
    std::optional<std::string> name;
    std::string                extdata;
};

struct thread_info_result
{
    size_t                     id{};
    size_t                     nid{};
    std::optional<size_t>      ppid;
    size_t                     pid{};
    size_t                     tid{};
    std::optional<std::string> name;
    std::optional<size_t>      start;
    std::optional<size_t>      end;
    std::string                extdata;
};

struct agent_info_result
{
    size_t                     id{};
    size_t                     nid{};
    size_t                     pid{};
    std::optional<std::string> type;
    std::optional<size_t>      absolute_index;
    std::optional<size_t>      logical_index;
    std::optional<size_t>      type_index;
    std::optional<size_t>      uuid;
    std::optional<std::string> name;
    std::optional<std::string> model_name;
    std::optional<std::string> vendor_name;
    std::optional<std::string> product_name;
    std::optional<std::string> user_name;
    std::string                extdata;
};

struct kernel_symbol_info_result
{
    size_t                     id{};
    size_t                     nid{};
    size_t                     pid{};
    size_t                     code_object_id{};
    std::optional<std::string> kernel_name;
    std::optional<std::string> display_name;
    std::optional<size_t>      kernel_object;
    std::optional<size_t>      kernarg_segment_size;
    std::optional<size_t>      kernarg_segment_alignment;
    std::optional<size_t>      group_segment_size;
    std::optional<size_t>      private_segment_size;
    std::optional<size_t>      sgpr_count;
    std::optional<size_t>      arch_vgpr_count;
    std::optional<size_t>      accum_vgpr_count;
    std::string                extdata;
};

struct code_object_info_result
{
    size_t                     id{};
    size_t                     nid{};
    size_t                     pid{};
    std::optional<size_t>      agent_id;
    std::optional<std::string> uri;
    std::optional<size_t>      load_base;
    std::optional<size_t>      load_size;
    std::optional<size_t>      load_delta;
    std::optional<std::string> storage_type;
    std::string                extdata;
};

struct pmc_info_result
{
    size_t                     id{};
    size_t                     nid{};
    size_t                     pid{};
    std::optional<size_t>      agent_id;
    std::optional<std::string> target_arch;
    std::optional<size_t>      event_code;
    std::optional<size_t>      instance_id;
    std::string                name{};
    std::string                symbol{};
    std::optional<std::string> description;
    std::optional<std::string> long_description;
    std::optional<std::string> component;
    std::optional<std::string> units;
    std::optional<std::string> value_type;
    std::optional<std::string> block;
    std::optional<std::string> expression;
    std::optional<size_t>      is_constant;
    std::optional<size_t>      is_derived;
    std::string                extdata;
};

struct id_span_result
{
    std::optional<size_t> min_id;
    std::optional<size_t> max_id;
};

struct event_range_result
{
    size_t                id{};
    size_t                start_timestamp{};
    size_t                end_timestamp{};
    std::optional<size_t> display_name_id;
    std::optional<size_t> agent_id;
    std::optional<size_t> queue_id;
    std::optional<size_t> stream_id;
    /** Set for a kernel dispatch. The region-name string is empty in some
     *  multi-node traces, and the symbol carries the name those events show. */
    std::optional<size_t> kernel_id;
};

struct timeline_event_result
{
    size_t id{};

    size_t start_timestamp{};
    size_t end_timestamp{};

    std::optional<size_t> display_name_id;
    std::optional<size_t> category_id;

    size_t                nid{};
    std::optional<size_t> pid;
    std::optional<size_t> tid;
    std::optional<size_t> track_id;
    std::optional<size_t> agent_id;
    std::optional<size_t> queue_id;
    std::optional<size_t> stream_id;
    std::optional<size_t> kernel_id;
};

// One row of a source-specific correlation query. kind matches
// reader_types::event_type_t.
struct correlated_event_row
{
    size_t kind{};
    size_t id{};

    size_t start_timestamp{};
    size_t end_timestamp{};

    std::optional<size_t> display_name_id;
    std::optional<size_t> category_id;

    size_t                nid{};
    std::optional<size_t> pid;
    std::optional<size_t> tid;
    std::optional<size_t> track_id;
    std::optional<size_t> agent_id;
    std::optional<size_t> queue_id;
    std::optional<size_t> stream_id;
    std::optional<size_t> kernel_id;
};

inline constexpr auto timeline_event_columns =
    std::make_tuple(&timeline_event_result::id,
                    &timeline_event_result::start_timestamp,
                    &timeline_event_result::end_timestamp,
                    &timeline_event_result::display_name_id,
                    &timeline_event_result::category_id,
                    &timeline_event_result::nid,
                    &timeline_event_result::pid,
                    &timeline_event_result::tid,
                    &timeline_event_result::track_id,
                    &timeline_event_result::agent_id,
                    &timeline_event_result::queue_id,
                    &timeline_event_result::stream_id,
                    &timeline_event_result::kernel_id);

// ----- Event detail result structs -----

struct region_detail_result
{
    size_t                id{};
    size_t                start{};
    size_t                end{};
    std::optional<size_t> name_id;
    std::optional<size_t> event_id;
    size_t                nid{};
    std::optional<size_t> pid;
    std::optional<size_t> tid;
    std::string           extdata;
};

struct kernel_dispatch_detail_result
{
    size_t                id{};
    size_t                dispatch_id{};
    size_t                start{};
    size_t                end{};
    std::optional<size_t> kernel_id;
    std::optional<size_t> private_segment_size;
    std::optional<size_t> group_segment_size;
    size_t                workgroup_size_x{};
    size_t                workgroup_size_y{};
    size_t                workgroup_size_z{};
    size_t                grid_size_x{};
    size_t                grid_size_y{};
    size_t                grid_size_z{};
    std::optional<size_t> region_name_id;
    std::optional<size_t> event_id;
    size_t                nid{};
    std::optional<size_t> pid;
    std::optional<size_t> tid;
    std::string           extdata;
};

struct memory_copy_detail_result
{
    size_t                id{};
    size_t                start{};
    size_t                end{};
    std::optional<size_t> name_id;
    std::optional<size_t> dst_agent_id;
    std::optional<size_t> dst_address;
    std::optional<size_t> src_agent_id;
    std::optional<size_t> src_address;
    size_t                size{};
    std::optional<size_t> region_name_id;
    std::optional<size_t> event_id;
    size_t                nid{};
    std::optional<size_t> pid;
    std::optional<size_t> tid;
    std::string           extdata;
};

struct memory_alloc_detail_result
{
    size_t                     id{};
    std::optional<std::string> type;
    std::optional<std::string> level;
    size_t                     start{};
    size_t                     end{};
    std::optional<size_t>      address;
    size_t                     size{};
    std::optional<size_t>      event_id;
    size_t                     nid{};
    std::optional<size_t>      pid;
    std::optional<size_t>      tid;
    std::string                extdata;
};

struct arg_detail_result
{
    size_t      position{};
    std::string type;
    std::string name;
    std::string value;
    std::string extdata;
};

struct event_id_result
{
    std::optional<size_t> event_id;
    std::optional<size_t> category_id;
    std::optional<size_t> stack_id;
    std::optional<size_t> parent_stack_id;
    std::optional<size_t> correlation_id;
    std::string           call_stack;
    std::string           line_info;
    std::string           event_extdata;
};

struct count_result
{
    size_t count{};
};

struct time_range_result
{
    std::optional<size_t> min_start;
    std::optional<size_t> max_end;
};

struct track_key_count_result
{
    size_t                nid{};
    std::optional<size_t> pid;
    std::optional<size_t> tid;
    size_t                count{};
    std::optional<size_t> min_start;
    std::optional<size_t> max_end;
};

struct track_thread_sample_result
{
    size_t                nid{};
    std::optional<size_t> pid;
    std::optional<size_t> tid;
    size_t                sample_track_id{};
    size_t                count{};
    std::optional<size_t> min_start;
    std::optional<size_t> max_end;
};

struct track_agent_queue_count_result
{
    size_t                nid{};
    std::optional<size_t> pid;
    size_t                agent_id{};
    size_t                queue_id{};
    size_t                count{};
    std::optional<size_t> min_start;
    std::optional<size_t> max_end;
};

struct track_stream_count_result
{
    size_t                nid{};
    size_t                pid{};
    size_t                stream_id{};
    size_t                count{};
    std::optional<size_t> min_start;
    std::optional<size_t> max_end;
};

/** @brief One distinct (stream, agent, queue) tuple from an event table.
 *         agent_id and queue_id are absent when the row did not record them. */
struct stream_hardware_link_result
{
    size_t                nid{};
    size_t                pid{};
    size_t                stream_id{};
    std::optional<size_t> agent_id;
    std::optional<size_t> queue_id;
};

struct pmc_sample_result
{
    size_t timestamp{};
    double value{};
};

struct memory_allocation_row
{
    size_t                     id{};
    size_t                     nid{};
    std::optional<size_t>      pid;
    std::optional<size_t>      agent_id;
    std::optional<size_t>      queue_id;
    std::optional<size_t>      stream_id;
    std::optional<std::string> type;
    std::optional<std::string> level;
    size_t                     start{};
    size_t                     end{};
    std::optional<size_t>      address;
    std::optional<size_t>      byte_size;
};

struct interval_result
{
    size_t event_id{};
    size_t start_ts{};
    size_t end_ts{};
};

struct pmc_track_result
{
    size_t                nid{};
    size_t                pid{};
    size_t                agent_id{};
    size_t                pmc_id{};
    std::string           name;
    size_t                count{};
    std::optional<size_t> min_start;
    std::optional<size_t> max_end;
    std::optional<double> min_value;
    std::optional<double> max_value;
};

struct read_statements
{
    explicit read_statements(std::shared_ptr<sqlite_backend> backend, std::string uuid)
    : m_backend{ std::move(backend) }
    , m_uuid{ std::move(uuid) }
    {
        m_hip_event_table = table_present("rocpd_hip_event_" + m_uuid);
        // Chosen before any statement is built. A per-GUID table must win
        // over the unsuffixed UNION view, which repeats every source.
        m_sample_table   = choose_sample_table();
        m_pmc_info_table = choose_physical_table("rocpd_info_pmc");
        m_event_table    = choose_physical_table("rocpd_event");
        initialize_string_statement();
        initialize_node_info_statement();
        initialize_process_info_statement();
        initialize_stream_info_statement();
        initialize_queue_info_statement();
        initialize_thread_info_statement();
        initialize_agent_info_statement();
        initialize_kernel_symbol_info_statement();
        initialize_code_object_info_statement();
        initialize_pmc_info_statement();

        initialize_region_timeline_event_statements();
        initialize_kernel_dispatch_timeline_event_statements();
        initialize_memory_allocate_timeline_event_statements();
        initialize_memory_copy_timeline_event_statements();
        initialize_hip_event_timeline_event_statements();
        initialize_id_span_statements();

        initialize_detail_statements();
        initialize_event_id_statements();
        initialize_correlated_event_statements();
        initialize_count_statements();
        initialize_time_range_statements();
        initialize_track_event_count_statements();
        initialize_track_thread_sample_statements();
        initialize_track_category_statements();
        initialize_pmc_track_statement();
        initialize_pmc_kernel_track_statement();
        initialize_memory_allocation_statement();
        initialize_pmc_sample_statements();
    }
    read_statements()                                  = delete;
    read_statements(const read_statements&)            = delete;
    read_statements(read_statements&&)                 = delete;
    read_statements& operator=(const read_statements&) = delete;
    read_statements& operator=(read_statements&&)      = delete;
    virtual ~read_statements()                         = default;

    // Best-effort: creates the indexes the track, histogram, and event-detail
    // queries rely on. They match the set the legacy RocprofDatabase builds in
    // CreateIndexes(), so SQLite seeks by (nid, pid, tid), (nid, agent, queue),
    // (nid, pid, stream), and event_id instead of scanning a whole table once
    // per event. Without the sample table's event_id index every thread track
    // scans rocpd_sample for each region row. Databases written before this
    // existed won't have the indexes yet; create them lazily on open. A failure
    // (e.g. read-only file) is only logged -- queries still work without them,
    // just slower. @p progress, when set, receives (index position / index
    // count, text) before each index that is missing and has to be built.
    void create_track_topology_indexes(
        const std::function<void(const std::string&, std::optional<double>)>&
            progress = {})
    {
        struct index_t
        {
            const char* table;
            const char* name;
            const char* columns;
        };

        // Tables that carry a track topology and an owning event row.
        constexpr std::array<index_t, 14> k_event_indexes{ {
            { "rocpd_region", "niptid", "nid, pid, tid" },
            { "rocpd_kernel_dispatch", "niptid", "nid, pid, tid" },
            { "rocpd_memory_allocate", "niptid", "nid, pid, tid" },
            { "rocpd_memory_copy", "niptid", "nid, pid, tid" },
            { "rocpd_kernel_dispatch", "agent_queue", "nid, agent_id, queue_id" },
            { "rocpd_memory_allocate", "agent_queue", "nid, agent_id, queue_id" },
            { "rocpd_memory_copy", "agent_queue", "nid, dst_agent_id, queue_id" },
            { "rocpd_kernel_dispatch", "stream", "nid, pid, stream_id" },
            { "rocpd_memory_allocate", "stream", "nid, pid, stream_id" },
            { "rocpd_memory_copy", "stream", "nid, pid, stream_id" },
            { "rocpd_region", "event_id", "event_id" },
            { "rocpd_kernel_dispatch", "event_id", "event_id" },
            { "rocpd_memory_allocate", "event_id", "event_id" },
            { "rocpd_memory_copy", "event_id", "event_id" },
        } };
        // Present only in newer files. Same shape as the kernel table.
        constexpr std::array<index_t, 3> k_hip_event_indexes{ {
            { "rocpd_hip_event", "agent_queue", "nid, agent_id, queue_id" },
            { "rocpd_hip_event", "stream", "nid, pid, stream_id" },
            { "rocpd_hip_event", "event_id", "event_id" },
        } };
        // Joined by event_id. Only a physical per-GUID table can be indexed. The
        // unsuffixed name is a view of every GUID in the file.
        constexpr std::array<index_t, 3> k_child_indexes{ {
            { "rocpd_sample", "event_id", "event_id" },
            { "rocpd_arg", "event_id", "event_id" },
            { "rocpd_event", "stack_id", "stack_id" },
        } };

        // Only indexes that are missing on a present table need work. A trace
        // that already carries them reports nothing and costs two lookups each.
        std::vector<index_t> pending;
        const auto           collect = [&](const index_t& index) {
            if(!table_present(fmt::format("{}_{}", index.table, m_uuid))) return;
            if(index_present(
                   fmt::format("idx_{}_{}_{}", index.table, m_uuid, index.name)))
                return;
            pending.push_back(index);
        };
        for(const index_t& index : k_event_indexes)
        {
            collect(index);
        }
        if(m_hip_event_table)
        {
            for(const index_t& index : k_hip_event_indexes)
            {
                collect(index);
            }
        }
        for(const index_t& index : k_child_indexes)
        {
            collect(index);
        }

        for(size_t position = 0; position < pending.size(); ++position)
        {
            const index_t& index = pending[position];
            if(progress)
            {
                progress(fmt::format("Creating index {} on {} ({} of {})",
                                     index.name,
                                     index.table,
                                     position + 1,
                                     pending.size()),
                         static_cast<double>(position) /
                             static_cast<double>(pending.size()));
            }
            try
            {
                m_backend->execute(
                    fmt::format("CREATE INDEX IF NOT EXISTS idx_{0}_{1}_{2} ON "
                                "{0}_{1}({3})",
                                index.table,
                                m_uuid,
                                index.name,
                                index.columns));
            } catch(const std::runtime_error& err)
            {
                LOG_ERROR("Failed to create the {} index on {}_{}: {}",
                          index.name,
                          index.table,
                          m_uuid,
                          err.what());
            }
        }
    }

    [[nodiscard]] const std::string& trace_uuid() const { return m_uuid; }

    [[nodiscard]] bool hip_event_table_present() const { return m_hip_event_table; }

    [[nodiscard]] std::vector<interval_result> query_intervals(
        const std::string& sql) const
    {
        return m_backend
            ->create_read_statement_executor<interval_result>(sql,
                                                              &interval_result::event_id,
                                                              &interval_result::start_ts,
                                                              &interval_result::end_ts)()
            .to_vector();
    }

    template <typename Row, typename... Args>
    using statement_func_t = std::function<sqlite_backend::result_set<Row>(Args...)>;

    using string_statement_func_t = statement_func_t<string_result>;

    using node_info_statement_func_t = statement_func_t<node_info_result>;

    using process_info_statement_func_t = statement_func_t<process_info_result>;

    using stream_info_statement_func_t = statement_func_t<stream_info_result>;

    using queue_info_statement_func_t = statement_func_t<queue_info_result>;

    using thread_info_statement_func_t = statement_func_t<thread_info_result>;

    using agent_info_statement_func_t = statement_func_t<agent_info_result>;

    using pmc_track_statement_func_t = statement_func_t<pmc_track_result>;

    using memory_allocation_statement_func_t = statement_func_t<memory_allocation_row>;

    using kernel_symbol_info_statement_func_t =
        statement_func_t<kernel_symbol_info_result>;

    using code_object_info_statement_func_t = statement_func_t<code_object_info_result>;

    using pmc_info_statement_func_t = statement_func_t<pmc_info_result>;

    using timeline_event_statement_func_t = statement_func_t<timeline_event_result>;

    using timeline_event_by_id_func_t = statement_func_t<timeline_event_result, size_t>;

    using timeline_event_time_filtered_func_t =
        statement_func_t<timeline_event_result, size_t, size_t>;

    using timeline_event_track_filtered_func_t =
        statement_func_t<timeline_event_result, size_t, size_t, size_t, size_t>;

    using timeline_event_track_range_filtered_func_t =
        statement_func_t<event_range_result, size_t, size_t, size_t, size_t, size_t>;

    using id_span_func_t = statement_func_t<id_span_result>;

    using timeline_event_track_and_time_filtered_func_t =
        statement_func_t<timeline_event_result,
                         size_t,
                         size_t,
                         size_t,
                         size_t,
                         size_t,
                         size_t,
                         size_t,
                         size_t>;

    using timeline_event_agent_queue_filtered_func_t =
        statement_func_t<timeline_event_result, size_t, size_t, size_t>;

    using timeline_event_stream_filtered_func_t =
        statement_func_t<timeline_event_result, size_t, size_t, size_t>;

    using timeline_event_agent_queue_time_filtered_func_t =
        statement_func_t<timeline_event_result, size_t, size_t, size_t, size_t, size_t>;

    using timeline_event_stream_time_filtered_func_t =
        statement_func_t<timeline_event_result, size_t, size_t, size_t, size_t, size_t>;

    using region_detail_func_t = statement_func_t<region_detail_result, size_t>;
    using kernel_dispatch_detail_func_t =
        statement_func_t<kernel_dispatch_detail_result, size_t>;
    using memory_copy_detail_func_t = statement_func_t<memory_copy_detail_result, size_t>;
    using memory_alloc_detail_func_t =
        statement_func_t<memory_alloc_detail_result, size_t>;
    using arg_detail_func_t = statement_func_t<arg_detail_result, size_t>;
    using event_id_func_t   = statement_func_t<event_id_result, size_t>;
    using count_func_t      = statement_func_t<count_result>;

    using track_key_count_statement_func_t = statement_func_t<track_key_count_result>;

    struct track_event_count_statement_set
    {
        track_key_count_statement_func_t region;
        track_key_count_statement_func_t kernel_dispatch;
        track_key_count_statement_func_t memory_allocate;
        track_key_count_statement_func_t memory_copy;
    };

    using track_thread_sample_statement_func_t =
        statement_func_t<track_thread_sample_result>;

    struct track_thread_sample_statement_set
    {
        track_thread_sample_statement_func_t region;
        track_thread_sample_statement_func_t kernel_dispatch;
        track_thread_sample_statement_func_t memory_allocate;
        track_thread_sample_statement_func_t memory_copy;
    };

    using track_agent_queue_count_statement_func_t =
        statement_func_t<track_agent_queue_count_result>;
    using track_stream_count_statement_func_t =
        statement_func_t<track_stream_count_result>;
    using stream_hardware_link_statement_func_t =
        statement_func_t<stream_hardware_link_result>;

    struct track_category_statement_set
    {
        track_agent_queue_count_statement_func_t kernel_dispatch_agent_queue;
        track_agent_queue_count_statement_func_t memory_allocate_agent_queue;
        track_agent_queue_count_statement_func_t memory_copy_agent_queue;
        track_agent_queue_count_statement_func_t hip_event_agent_queue;
        track_stream_count_statement_func_t      kernel_dispatch_stream;
        track_stream_count_statement_func_t      memory_allocate_stream;
        track_stream_count_statement_func_t      memory_copy_stream;
        track_stream_count_statement_func_t      hip_event_stream;
        stream_hardware_link_statement_func_t    kernel_dispatch_stream_hardware;
        stream_hardware_link_statement_func_t    memory_allocate_stream_hardware;
        stream_hardware_link_statement_func_t    memory_copy_stream_hardware;
        stream_hardware_link_statement_func_t    hip_event_stream_hardware;
    };

    // Bind (nid, agent_id, pmc_id).
    using pmc_sample_statement_func_t =
        statement_func_t<pmc_sample_result, size_t, size_t, size_t>;
    // Bind (nid, agent_id, pmc_id, window_start, window_end).
    using pmc_sample_time_filtered_statement_func_t =
        statement_func_t<pmc_sample_result, size_t, size_t, size_t, size_t, size_t>;
    using count_time_filtered_func_t = statement_func_t<count_result, size_t, size_t>;
    using time_range_func_t          = statement_func_t<time_range_result>;

    // Correlated events: bind the source row id. kind matches event_type_t.
    using correlated_event_func_t = statement_func_t<correlated_event_row, size_t>;

    [[nodiscard]] string_statement_func_t string_statement() const
    {
        return m_string_statement;
    }

    [[nodiscard]] node_info_statement_func_t node_info_statement() const
    {
        return m_node_info_statement;
    }

    [[nodiscard]] process_info_statement_func_t process_info_statement() const
    {
        return m_process_info_statement;
    }

    [[nodiscard]] stream_info_statement_func_t stream_info_statement() const
    {
        return m_stream_info_statement;
    }

    [[nodiscard]] queue_info_statement_func_t queue_info_statement() const
    {
        return m_queue_info_statement;
    }

    [[nodiscard]] thread_info_statement_func_t thread_info_statement() const
    {
        return m_thread_info_statement;
    }

    [[nodiscard]] agent_info_statement_func_t agent_info_statement() const
    {
        return m_agent_info_statement;
    }

    [[nodiscard]] kernel_symbol_info_statement_func_t kernel_symbol_info_statement() const
    {
        return m_kernel_symbol_info_statement;
    }

    [[nodiscard]] code_object_info_statement_func_t code_object_info_statement() const
    {
        return m_code_object_info_statement;
    }

    [[nodiscard]] pmc_info_statement_func_t pmc_info_statement() const
    {
        return m_pmc_info_statement;
    }

    struct timeline_event_statement_set
    {
        timeline_event_statement_func_t               base;
        timeline_event_by_id_func_t                   by_id;
        timeline_event_time_filtered_func_t           time_filtered;
        timeline_event_track_filtered_func_t          track_filtered;
        timeline_event_track_and_time_filtered_func_t track_and_time_filtered;
        timeline_event_track_range_filtered_func_t    track_range_filtered;
        id_span_func_t                                id_span;

        // Only set for kernel_dispatch/memory_allocate/memory_copy (region
        // has no agent_id/queue_id/stream_id columns).
        timeline_event_agent_queue_filtered_func_t      agent_queue_filtered;
        timeline_event_agent_queue_filtered_func_t      agent_queue_unrecorded_filtered;
        timeline_event_stream_filtered_func_t           stream_filtered;
        timeline_event_agent_queue_time_filtered_func_t agent_queue_time_filtered;
        timeline_event_agent_queue_time_filtered_func_t
                                                   agent_queue_unrecorded_time_filtered;
        timeline_event_stream_time_filtered_func_t stream_time_filtered;
    };

    [[nodiscard]] const timeline_event_statement_set& region_statements() const
    {
        return m_region_statements;
    }

    [[nodiscard]] const timeline_event_statement_set& kernel_dispatch_statements() const
    {
        return m_kernel_dispatch_statements;
    }

    [[nodiscard]] const timeline_event_statement_set& memory_allocate_statements() const
    {
        return m_memory_allocate_statements;
    }

    [[nodiscard]] const timeline_event_statement_set& memory_copy_statements() const
    {
        return m_memory_copy_statements;
    }

    [[nodiscard]] const timeline_event_statement_set& hip_event_statements() const
    {
        return m_hip_event_statements;
    }

    // Detail query accessors
    [[nodiscard]] const region_detail_func_t& region_detail() const
    {
        return m_region_detail;
    }
    [[nodiscard]] const kernel_dispatch_detail_func_t& kernel_dispatch_detail() const
    {
        return m_kernel_dispatch_detail;
    }
    [[nodiscard]] const memory_copy_detail_func_t& memory_copy_detail() const
    {
        return m_memory_copy_detail;
    }
    [[nodiscard]] const memory_alloc_detail_func_t& memory_alloc_detail() const
    {
        return m_memory_alloc_detail;
    }
    [[nodiscard]] const arg_detail_func_t& arg_detail() const { return m_arg_detail; }

    // Event ID resolution accessors (one per event type)
    [[nodiscard]] const event_id_func_t& region_event_id() const
    {
        return m_region_event_id;
    }
    [[nodiscard]] const event_id_func_t& kernel_dispatch_event_id() const
    {
        return m_kernel_dispatch_event_id;
    }
    [[nodiscard]] const event_id_func_t& memory_copy_event_id() const
    {
        return m_memory_copy_event_id;
    }
    [[nodiscard]] const event_id_func_t& memory_alloc_event_id() const
    {
        return m_memory_alloc_event_id;
    }
    [[nodiscard]] const event_id_func_t& hip_event_event_id() const
    {
        return m_hip_event_event_id;
    }

    // Correlated event accessors
    struct correlated_event_statement_set
    {
        correlated_event_func_t region;
        correlated_event_func_t kernel_dispatch;
        correlated_event_func_t memory_copy;
        correlated_event_func_t memory_allocate;
        correlated_event_func_t hip_event;
    };

    [[nodiscard]] const correlated_event_statement_set& correlated_event_statements()
        const
    {
        return m_correlated_event_statements;
    }

    [[nodiscard]] const track_event_count_statement_set& track_event_count_statements()
        const
    {
        return m_track_event_count_statements;
    }

    [[nodiscard]] const track_thread_sample_statement_set&
    track_thread_sample_statements() const
    {
        return m_track_thread_sample_statements;
    }

    [[nodiscard]] const track_category_statement_set& track_category_statements() const
    {
        return m_track_category_statements;
    }

    [[nodiscard]] const pmc_track_statement_func_t& pmc_track_statement() const
    {
        return m_pmc_track_statement;
    }

    [[nodiscard]] const pmc_track_statement_func_t& pmc_kernel_track_statement() const
    {
        return m_pmc_kernel_track_statement;
    }

    [[nodiscard]] const std::string& sample_table_name() const { return m_sample_table; }

    [[nodiscard]] const memory_allocation_statement_func_t& memory_allocation_statement()
        const
    {
        return m_memory_allocation_statement;
    }

    [[nodiscard]] const pmc_sample_statement_func_t& pmc_sample_statement() const
    {
        return m_pmc_sample_statement;
    }

    [[nodiscard]] const pmc_sample_time_filtered_statement_func_t&
    pmc_sample_time_filtered_statement() const
    {
        return m_pmc_sample_time_filtered_statement;
    }

    // Count and time range accessors
    [[nodiscard]] const count_func_t& region_count() const { return m_region_count; }
    [[nodiscard]] const count_func_t& kernel_dispatch_count() const
    {
        return m_kernel_dispatch_count;
    }
    [[nodiscard]] const count_func_t& memory_copy_count() const
    {
        return m_memory_copy_count;
    }
    [[nodiscard]] const count_func_t& memory_alloc_count() const
    {
        return m_memory_alloc_count;
    }
    [[nodiscard]] const count_func_t& hip_event_count() const
    {
        return m_hip_event_count;
    }
    [[nodiscard]] const count_time_filtered_func_t& region_count_time_filtered() const
    {
        return m_region_count_time_filtered;
    }
    [[nodiscard]] const count_time_filtered_func_t& kernel_dispatch_count_time_filtered()
        const
    {
        return m_kernel_dispatch_count_time_filtered;
    }
    [[nodiscard]] const count_time_filtered_func_t& memory_copy_count_time_filtered()
        const
    {
        return m_memory_copy_count_time_filtered;
    }
    [[nodiscard]] const count_time_filtered_func_t& memory_alloc_count_time_filtered()
        const
    {
        return m_memory_alloc_count_time_filtered;
    }
    [[nodiscard]] const count_time_filtered_func_t& hip_event_count_time_filtered() const
    {
        return m_hip_event_count_time_filtered;
    }
    [[nodiscard]] const time_range_func_t& region_time_range() const
    {
        return m_region_time_range;
    }
    [[nodiscard]] const time_range_func_t& kernel_dispatch_time_range() const
    {
        return m_kernel_dispatch_time_range;
    }
    [[nodiscard]] const time_range_func_t& memory_copy_time_range() const
    {
        return m_memory_copy_time_range;
    }
    [[nodiscard]] const time_range_func_t& memory_alloc_time_range() const
    {
        return m_memory_alloc_time_range;
    }
    [[nodiscard]] const time_range_func_t& hip_event_time_range() const
    {
        return m_hip_event_time_range;
    }

    // Physical sample table for this source. The unsuffixed name is a UNION
    // view when one file holds several GUIDs, and event ids collide there.
    [[nodiscard]] std::string joined_sample_table() const { return sample_join_table(); }

private:
    void initialize_string_statement()
    {
        const auto uuid = m_backend->get_uuid();

        queries::select::table_select_query query_builder = {};
        const auto                          query = query_builder.select("id", "string")
                               .from(fmt::format("rocpd_string_{}", uuid))
                               .get_query_string();

        m_string_statement = m_backend->create_read_statement_executor<string_result>(
            query, &string_result::id, &string_result::value);
    }

    void initialize_node_info_statement()
    {
        auto query = queries::select::table_select_query{}
                         .select("id",
                                 "hash",
                                 "machine_id",
                                 "system_name",
                                 "hostname",
                                 "release",
                                 "version",
                                 "hardware_name",
                                 "domain_name")
                         .from(fmt::format("rocpd_info_node_{}", m_uuid))
                         .get_query_string();

        m_node_info_statement =
            m_backend->create_read_statement_executor<node_info_result>(
                query,
                &node_info_result::node_id,
                &node_info_result::hash,
                &node_info_result::machine_id,
                &node_info_result::system_name,
                &node_info_result::hostname,
                &node_info_result::release,
                &node_info_result::version,
                &node_info_result::hardware_name,
                &node_info_result::domain_name);
    }

    void initialize_process_info_statement()
    {
        auto query = queries::select::table_select_query{}
                         .select("id",
                                 "nid",
                                 "pid",
                                 "ppid",
                                 "init",
                                 "fini",
                                 "start",
                                 "end",
                                 "command",
                                 "environment",
                                 "extdata")
                         .from(fmt::format("rocpd_info_process_{}", m_uuid))
                         .get_query_string();

        m_process_info_statement =
            m_backend->create_read_statement_executor<process_info_result>(
                query,
                &process_info_result::id,
                &process_info_result::nid,
                &process_info_result::pid,
                &process_info_result::ppid,
                &process_info_result::init,
                &process_info_result::fini,
                &process_info_result::start,
                &process_info_result::end,
                &process_info_result::command,
                &process_info_result::environment,
                &process_info_result::extdata);
    }

    void initialize_stream_info_statement()
    {
        auto query = queries::select::table_select_query{}
                         .select("id", "nid", "pid", "name", "extdata")
                         .from(fmt::format("rocpd_info_stream_{}", m_uuid))
                         .get_query_string();

        m_stream_info_statement =
            m_backend->create_read_statement_executor<stream_info_result>(
                query,
                &stream_info_result::id,
                &stream_info_result::nid,
                &stream_info_result::pid,
                &stream_info_result::name,
                &stream_info_result::extdata);
    }

    void initialize_queue_info_statement()
    {
        auto query = queries::select::table_select_query{}
                         .select("id", "nid", "pid", "name", "extdata")
                         .from(fmt::format("rocpd_info_queue_{}", m_uuid))
                         .get_query_string();

        m_queue_info_statement =
            m_backend->create_read_statement_executor<queue_info_result>(
                query,
                &queue_info_result::id,
                &queue_info_result::nid,
                &queue_info_result::pid,
                &queue_info_result::name,
                &queue_info_result::extdata);
    }

    void initialize_thread_info_statement()
    {
        auto query =
            queries::select::table_select_query{}
                .select(
                    "id", "nid", "ppid", "pid", "tid", "name", "start", "end", "extdata")
                .from(fmt::format("rocpd_info_thread_{}", m_uuid))
                .get_query_string();

        m_thread_info_statement =
            m_backend->create_read_statement_executor<thread_info_result>(
                query,
                &thread_info_result::id,
                &thread_info_result::nid,
                &thread_info_result::ppid,
                &thread_info_result::pid,
                &thread_info_result::tid,
                &thread_info_result::name,
                &thread_info_result::start,
                &thread_info_result::end,
                &thread_info_result::extdata);
    }

    void initialize_agent_info_statement()
    {
        auto query = queries::select::table_select_query{}
                         .select("id",
                                 "nid",
                                 "pid",
                                 "type",
                                 "absolute_index",
                                 "logical_index",
                                 "type_index",
                                 "uuid",
                                 "name",
                                 "model_name",
                                 "vendor_name",
                                 "product_name",
                                 "user_name",
                                 "extdata")
                         .from(fmt::format("rocpd_info_agent_{}", m_uuid))
                         .get_query_string();

        m_agent_info_statement =
            m_backend->create_read_statement_executor<agent_info_result>(
                query,
                &agent_info_result::id,
                &agent_info_result::nid,
                &agent_info_result::pid,
                &agent_info_result::type,
                &agent_info_result::absolute_index,
                &agent_info_result::logical_index,
                &agent_info_result::type_index,
                &agent_info_result::uuid,
                &agent_info_result::name,
                &agent_info_result::model_name,
                &agent_info_result::vendor_name,
                &agent_info_result::product_name,
                &agent_info_result::user_name,
                &agent_info_result::extdata);
    }

    void initialize_track_event_count_statements()
    {
        // LEFT JOIN + "S.track_id IS NULL": these are the "main" (untagged)
        // thread-track numbers -- sample-tagged rows are counted separately
        // by initialize_track_thread_sample_statements(), surfaced as their
        // own thread_sample track (see reader_catalog.cpp).
        auto make_key_count_stmt = [&](const std::string_view table) {
            auto q = queries::select::table_select_query{}
                         .select("T.nid",
                                 "T.pid",
                                 "T.tid",
                                 "COUNT(*) AS count",
                                 "MIN(T.start) AS min_start",
                                 "MAX(T.end) AS max_end")
                         .from(fmt::format("{}_{}", table, m_uuid), "T")
                         .left_join(sample_join_table(), "S", "S.event_id = T.event_id")
                         .where("S.track_id IS NULL")
                         .group_by("T.nid", "T.pid", "T.tid")
                         .get_query_string();
            return m_backend->create_read_statement_executor<track_key_count_result>(
                q,
                &track_key_count_result::nid,
                &track_key_count_result::pid,
                &track_key_count_result::tid,
                &track_key_count_result::count,
                &track_key_count_result::min_start,
                &track_key_count_result::max_end);
        };

        m_track_event_count_statements.region = make_key_count_stmt("rocpd_region");
        m_track_event_count_statements.kernel_dispatch =
            make_key_count_stmt("rocpd_kernel_dispatch");
        m_track_event_count_statements.memory_allocate =
            make_key_count_stmt("rocpd_memory_allocate");
        m_track_event_count_statements.memory_copy =
            make_key_count_stmt("rocpd_memory_copy");
    }

    void initialize_track_thread_sample_statements()
    {
        // Sample-tagged counterpart to initialize_track_event_count_statements():
        // one row per (nid,pid,tid,S.track_id) group that has at least one
        // sample-tagged duration event -- becomes a thread_sample track.
        auto make_sample_stmt = [&](const std::string_view table) {
            auto q = queries::select::table_select_query{}
                         .select("T.nid",
                                 "T.pid",
                                 "T.tid",
                                 "S.track_id AS sample_track_id",
                                 "COUNT(*) AS count",
                                 "MIN(T.start) AS min_start",
                                 "MAX(T.end) AS max_end")
                         .from(sample_join_table(), "S")
                         .join_in_order(fmt::format("{}_{}", table, m_uuid),
                                        "T",
                                        "T.event_id = S.event_id")
                         .group_by("T.nid", "T.pid", "T.tid", "S.track_id")
                         .get_query_string();
            return m_backend->create_read_statement_executor<track_thread_sample_result>(
                q,
                &track_thread_sample_result::nid,
                &track_thread_sample_result::pid,
                &track_thread_sample_result::tid,
                &track_thread_sample_result::sample_track_id,
                &track_thread_sample_result::count,
                &track_thread_sample_result::min_start,
                &track_thread_sample_result::max_end);
        };

        m_track_thread_sample_statements.region = make_sample_stmt("rocpd_region");
        m_track_thread_sample_statements.kernel_dispatch =
            make_sample_stmt("rocpd_kernel_dispatch");
        m_track_thread_sample_statements.memory_allocate =
            make_sample_stmt("rocpd_memory_allocate");
        m_track_thread_sample_statements.memory_copy =
            make_sample_stmt("rocpd_memory_copy");
    }

    // A prepared statement whose executor binds N values. WHERE 0 returns no
    // rows, and each AND ? keeps sqlite3_bind from returning SQLITE_RANGE.
    [[nodiscard]] static std::string no_row_sql(size_t binds)
    {
        std::string sql = "SELECT NULL WHERE 0";
        for(size_t index = 0; index < binds; ++index)
            sql += " AND ?";
        return sql;
    }

    // no_rows deduces its return type, so GCC and Clang need it defined above
    // the first member function that calls it.
    template <typename Row, typename... Members>
    auto no_rows(Members Row::*... members)
    {
        return m_backend->create_read_statement_executor<Row>(no_row_sql(0), members...);
    }

    template <typename Row, typename... BindTypes, typename... Members>
    auto no_rows(bind_types<BindTypes...>, Members Row::*... members)
    {
        return m_backend->create_read_statement_executor<Row, bind_types<BindTypes...>>(
            no_row_sql(sizeof...(BindTypes)), members...);
    }

    void initialize_track_category_statements()
    {
        // NULL agent_id/queue_id stays its own GROUP BY row. The reader stores
        // that NULL as 0, and add_category_tracks folds it into the 0 track.
        auto make_agent_queue_stmt = [&](const std::string_view table) {
            auto q = queries::select::table_select_query{}
                         .select("nid",
                                 "MIN(pid) AS pid",
                                 "agent_id",
                                 "queue_id",
                                 "COUNT(*) AS count",
                                 "MIN(start) AS min_start",
                                 "MAX(end) AS max_end")
                         .from(fmt::format("{}_{}", table, m_uuid))
                         .group_by("nid", "agent_id", "queue_id")
                         .get_query_string();
            return m_backend
                ->create_read_statement_executor<track_agent_queue_count_result>(
                    q,
                    &track_agent_queue_count_result::nid,
                    &track_agent_queue_count_result::pid,
                    &track_agent_queue_count_result::agent_id,
                    &track_agent_queue_count_result::queue_id,
                    &track_agent_queue_count_result::count,
                    &track_agent_queue_count_result::min_start,
                    &track_agent_queue_count_result::max_end);
        };

        auto make_stream_stmt = [&](const std::string_view table) {
            auto q = queries::select::table_select_query{}
                         .select("nid",
                                 "pid",
                                 "stream_id",
                                 "COUNT(*) AS count",
                                 "MIN(start) AS min_start",
                                 "MAX(end) AS max_end")
                         .from(fmt::format("{}_{}", table, m_uuid))
                         .group_by("nid", "pid", "stream_id")
                         .get_query_string();
            return m_backend->create_read_statement_executor<track_stream_count_result>(
                q,
                &track_stream_count_result::nid,
                &track_stream_count_result::pid,
                &track_stream_count_result::stream_id,
                &track_stream_count_result::count,
                &track_stream_count_result::min_start,
                &track_stream_count_result::max_end);
        };

        m_track_category_statements.kernel_dispatch_agent_queue =
            make_agent_queue_stmt("rocpd_kernel_dispatch");
        m_track_category_statements.memory_allocate_agent_queue =
            make_agent_queue_stmt("rocpd_memory_allocate");

        // rocpd_memory_copy has both src_agent_id/dst_agent_id; group by
        // dst_agent_id (matches optiq: "which device received the copy").
        auto memory_copy_query = queries::select::table_select_query{}
                                     .select("nid",
                                             "MIN(pid) AS pid",
                                             "dst_agent_id AS agent_id",
                                             "queue_id",
                                             "COUNT(*) AS count",
                                             "MIN(start) AS min_start",
                                             "MAX(end) AS max_end")
                                     .from(fmt::format("rocpd_memory_copy_{}", m_uuid))
                                     .group_by("nid", "dst_agent_id", "queue_id")
                                     .get_query_string();
        m_track_category_statements.memory_copy_agent_queue =
            m_backend->create_read_statement_executor<track_agent_queue_count_result>(
                memory_copy_query,
                &track_agent_queue_count_result::nid,
                &track_agent_queue_count_result::pid,
                &track_agent_queue_count_result::agent_id,
                &track_agent_queue_count_result::queue_id,
                &track_agent_queue_count_result::count,
                &track_agent_queue_count_result::min_start,
                &track_agent_queue_count_result::max_end);
        m_track_category_statements.hip_event_agent_queue =
            m_hip_event_table ? make_agent_queue_stmt("rocpd_hip_event")
                              : no_rows(&track_agent_queue_count_result::nid,
                                        &track_agent_queue_count_result::pid,
                                        &track_agent_queue_count_result::agent_id,
                                        &track_agent_queue_count_result::queue_id,
                                        &track_agent_queue_count_result::count,
                                        &track_agent_queue_count_result::min_start,
                                        &track_agent_queue_count_result::max_end);

        m_track_category_statements.kernel_dispatch_stream =
            make_stream_stmt("rocpd_kernel_dispatch");
        m_track_category_statements.memory_allocate_stream =
            make_stream_stmt("rocpd_memory_allocate");
        m_track_category_statements.memory_copy_stream =
            make_stream_stmt("rocpd_memory_copy");
        m_track_category_statements.hip_event_stream =
            m_hip_event_table ? make_stream_stmt("rocpd_hip_event")
                              : no_rows(&track_stream_count_result::nid,
                                        &track_stream_count_result::pid,
                                        &track_stream_count_result::stream_id,
                                        &track_stream_count_result::count,
                                        &track_stream_count_result::min_start,
                                        &track_stream_count_result::max_end);

        auto make_stream_hardware_stmt = [&](auto build_query) {
            return m_backend->create_read_statement_executor<stream_hardware_link_result>(
                build_query(),
                &stream_hardware_link_result::nid,
                &stream_hardware_link_result::pid,
                &stream_hardware_link_result::stream_id,
                &stream_hardware_link_result::agent_id,
                &stream_hardware_link_result::queue_id);
        };

        m_track_category_statements.kernel_dispatch_stream_hardware =
            make_stream_hardware_stmt([&] {
                return queries::select::table_select_query{}
                    .select("nid", "pid", "stream_id", "agent_id", "queue_id")
                    .from(fmt::format("rocpd_kernel_dispatch_{}", m_uuid))
                    .group_by("nid", "pid", "stream_id", "agent_id", "queue_id")
                    .get_query_string();
            });
        m_track_category_statements.memory_allocate_stream_hardware =
            make_stream_hardware_stmt([&] {
                return queries::select::table_select_query{}
                    .select("nid", "pid", "stream_id", "agent_id", "queue_id")
                    .from(fmt::format("rocpd_memory_allocate_{}", m_uuid))
                    .group_by("nid", "pid", "stream_id", "agent_id", "queue_id")
                    .get_query_string();
            });
        // dst_agent_id matches the agent-queue memory-copy tracks: the device
        // that received the copy.
        m_track_category_statements.memory_copy_stream_hardware =
            make_stream_hardware_stmt([&] {
                return queries::select::table_select_query{}
                    .select(
                        "nid", "pid", "stream_id", "dst_agent_id AS agent_id", "queue_id")
                    .from(fmt::format("rocpd_memory_copy_{}", m_uuid))
                    .group_by("nid", "pid", "stream_id", "dst_agent_id", "queue_id")
                    .get_query_string();
            });
        m_track_category_statements.hip_event_stream_hardware =
            m_hip_event_table ? make_stream_hardware_stmt([&] {
                return queries::select::table_select_query{}
                    .select("nid", "pid", "stream_id", "agent_id", "queue_id")
                    .from(fmt::format("rocpd_hip_event_{}", m_uuid))
                    .group_by("nid", "pid", "stream_id", "agent_id", "queue_id")
                    .get_query_string();
            })
                              : no_rows(&stream_hardware_link_result::nid,
                                        &stream_hardware_link_result::pid,
                                        &stream_hardware_link_result::stream_id,
                                        &stream_hardware_link_result::agent_id,
                                        &stream_hardware_link_result::queue_id);
    }

    bool table_present(const std::string& name)
    {
        struct present_row
        {
            size_t one{};
        };
        const auto rows =
            m_backend
                ->create_read_statement_executor<present_row>(
                    "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = '" +
                        name + "'",
                    &present_row::one)()
                .to_vector();
        return !rows.empty();
    }

    bool index_present(const std::string& name)
    {
        struct present_row
        {
            size_t one{};
        };
        const auto rows =
            m_backend
                ->create_read_statement_executor<present_row>(
                    "SELECT 1 FROM sqlite_master WHERE type = 'index' AND name = '" +
                        name + "'",
                    &present_row::one)()
                .to_vector();
        return !rows.empty();
    }

    bool table_has_row(const std::string& name)
    {
        if(!table_present(name)) return false;
        struct present_row
        {
            size_t one{};
        };
        const auto rows =
            m_backend
                ->create_read_statement_executor<present_row>(
                    "SELECT 1 FROM " + name + " LIMIT 1", &present_row::one)()
                .to_vector();
        return !rows.empty();
    }

    // Per-GUID tables are physical tables. The unsuffixed name is a UNION
    // view of every GUID in the file, so an empty per-GUID table must still
    // win over that view.
    std::string choose_physical_table(const std::string& base)
    {
        const std::string suffixed = base + "_" + m_uuid;
        if(table_present(suffixed)) return suffixed;
        if(table_present(base)) return base;
        return {};
    }

    std::string choose_sample_table() { return choose_physical_table("rocpd_sample"); }

    std::string sample_join_table() const
    {
        return m_sample_table.empty() ? std::string("rocpd_sample") : m_sample_table;
    }

    std::string event_join_table() const
    {
        return m_event_table.empty() ? std::string("rocpd_event") : m_event_table;
    }

    std::string pmc_info_join_table() const
    {
        return m_pmc_info_table.empty() ? std::string("rocpd_info_pmc")
                                        : m_pmc_info_table;
    }

    void initialize_pmc_track_statement()
    {
        m_sample_table = choose_sample_table();
        if(m_sample_table.empty())
        {
            m_pmc_track_statement =
                m_backend->create_read_statement_executor<pmc_track_result>(
                    "SELECT 0, 0, 0, 0, '', 0, NULL, NULL, NULL, NULL WHERE 0",
                    &pmc_track_result::nid,
                    &pmc_track_result::pid,
                    &pmc_track_result::agent_id,
                    &pmc_track_result::pmc_id,
                    &pmc_track_result::name,
                    &pmc_track_result::count,
                    &pmc_track_result::min_start,
                    &pmc_track_result::max_end,
                    &pmc_track_result::min_value,
                    &pmc_track_result::max_value);
            return;
        }
        auto query =
            queries::select::table_select_query{}
                .select("PI.nid",
                        "PI.pid",
                        "PI.agent_id",
                        "PE.pmc_id AS counter_id",
                        "PI.name",
                        "COUNT(*) AS count",
                        "MIN(S.timestamp) AS min_start",
                        "MAX(S.timestamp) AS max_end",
                        "MIN(PE.value) AS min_value",
                        "MAX(PE.value) AS max_value")
                .from(fmt::format("rocpd_pmc_event_{}", m_uuid), "PE")
                .inner_join(pmc_info_join_table(), "PI", "PI.id = PE.pmc_id")
                .inner_join(m_sample_table, "S", "S.event_id = PE.event_id")
                .group_by("PI.nid", "PI.pid", "PI.agent_id", "PE.pmc_id", "PI.name")
                .get_query_string();

        m_pmc_track_statement =
            m_backend->create_read_statement_executor<pmc_track_result>(
                query,
                &pmc_track_result::nid,
                &pmc_track_result::pid,
                &pmc_track_result::agent_id,
                &pmc_track_result::pmc_id,
                &pmc_track_result::name,
                &pmc_track_result::count,
                &pmc_track_result::min_start,
                &pmc_track_result::max_end,
                &pmc_track_result::min_value,
                &pmc_track_result::max_value);
    }

    void initialize_pmc_kernel_track_statement()
    {
        // Kernel-dispatch counters: one row per device and counter, timed by
        // the kernel the sample was attached to.
        auto query =
            queries::select::table_select_query{}
                .select("K.nid",
                        "PI.pid",
                        "K.agent_id",
                        "PE.pmc_id AS counter_id",
                        "PI.name",
                        "COUNT(*) AS count",
                        "MIN(K.start) AS min_start",
                        "MAX(K.end) AS max_end",
                        "MIN(PE.value) AS min_value",
                        "MAX(PE.value) AS max_value")
                .from(fmt::format("rocpd_pmc_event_{}", m_uuid), "PE")
                .inner_join(pmc_info_join_table(), "PI", "PI.id = PE.pmc_id")
                .inner_join(fmt::format("rocpd_kernel_dispatch_{}", m_uuid),
                            "K",
                            "K.event_id = PE.event_id")
                .group_by("K.nid", "PI.pid", "K.agent_id", "PE.pmc_id", "PI.name")
                .get_query_string();

        m_pmc_kernel_track_statement =
            m_backend->create_read_statement_executor<pmc_track_result>(
                query,
                &pmc_track_result::nid,
                &pmc_track_result::pid,
                &pmc_track_result::agent_id,
                &pmc_track_result::pmc_id,
                &pmc_track_result::name,
                &pmc_track_result::count,
                &pmc_track_result::min_start,
                &pmc_track_result::max_end,
                &pmc_track_result::min_value,
                &pmc_track_result::max_value);
    }

    void initialize_memory_allocation_statement()
    {
        const std::string query =
            "SELECT MA.id, MA.nid, MA.pid, MA.agent_id, MA.queue_id, MA.stream_id, "
            "MA.type, MA.level, MA.start, MA.end, MA.address, MA.size FROM "
            "rocpd_memory_allocate_" +
            m_uuid + " MA ORDER BY MA.start, MA.id";
        m_memory_allocation_statement =
            m_backend->create_read_statement_executor<memory_allocation_row>(
                query,
                &memory_allocation_row::id,
                &memory_allocation_row::nid,
                &memory_allocation_row::pid,
                &memory_allocation_row::agent_id,
                &memory_allocation_row::queue_id,
                &memory_allocation_row::stream_id,
                &memory_allocation_row::type,
                &memory_allocation_row::level,
                &memory_allocation_row::start,
                &memory_allocation_row::end,
                &memory_allocation_row::address,
                &memory_allocation_row::byte_size);
    }

    void initialize_pmc_sample_statements()
    {
        if(m_sample_table.empty())
        {
            m_pmc_sample_statement =
                m_backend
                    ->create_read_statement_executor<pmc_sample_result,
                                                     bind_types<size_t, size_t, size_t>>(
                        "SELECT 0, 0.0 WHERE ? = ? AND ? = ? AND ? = ? AND 0",
                        &pmc_sample_result::timestamp,
                        &pmc_sample_result::value);
            m_pmc_sample_time_filtered_statement =
                m_backend->create_read_statement_executor<
                    pmc_sample_result,
                    bind_types<size_t, size_t, size_t, size_t, size_t>>(
                    "SELECT 0, 0.0 WHERE ? = ? AND ? = ? AND ? = ? AND ? = ? AND ? = ? "
                    "AND 0",
                    &pmc_sample_result::timestamp,
                    &pmc_sample_result::value);
            return;
        }
        queries::select::table_select_query query;
        auto&                               base = query.select("S.timestamp", "PE.value")
                         .from(fmt::format("rocpd_pmc_event_{}", m_uuid), "PE")
                         .inner_join(pmc_info_join_table(), "PI", "PI.id = PE.pmc_id")
                         .inner_join(m_sample_table, "S", "S.event_id = PE.event_id");

        m_pmc_sample_statement =
            m_backend->create_read_statement_executor<pmc_sample_result,
                                                      bind_types<size_t, size_t, size_t>>(
                base.where("PI.nid = ?")
                    .and_where("PI.agent_id = ?")
                    .and_where("PE.pmc_id = ?")
                    .get_query_string(),
                &pmc_sample_result::timestamp,
                &pmc_sample_result::value);

        m_pmc_sample_time_filtered_statement = m_backend->create_read_statement_executor<
            pmc_sample_result,
            bind_types<size_t, size_t, size_t, size_t, size_t>>(
            base.where("PI.nid = ?")
                .and_where("PI.agent_id = ?")
                .and_where("PE.pmc_id = ?")
                .and_where("S.timestamp >= ?")
                .and_where("S.timestamp <= ?")
                .get_query_string(),
            &pmc_sample_result::timestamp,
            &pmc_sample_result::value);
    }

    void initialize_kernel_symbol_info_statement()
    {
        auto query = queries::select::table_select_query{}
                         .select("id",
                                 "nid",
                                 "pid",
                                 "code_object_id",
                                 "kernel_name",
                                 "display_name",
                                 "kernel_object",
                                 "kernarg_segment_size",
                                 "kernarg_segment_alignment",
                                 "group_segment_size",
                                 "private_segment_size",
                                 "sgpr_count",
                                 "arch_vgpr_count",
                                 "accum_vgpr_count",
                                 "extdata")
                         .from(fmt::format("rocpd_info_kernel_symbol_{}", m_uuid))
                         .get_query_string();

        m_kernel_symbol_info_statement =
            m_backend->create_read_statement_executor<kernel_symbol_info_result>(
                query,
                &kernel_symbol_info_result::id,
                &kernel_symbol_info_result::nid,
                &kernel_symbol_info_result::pid,
                &kernel_symbol_info_result::code_object_id,
                &kernel_symbol_info_result::kernel_name,
                &kernel_symbol_info_result::display_name,
                &kernel_symbol_info_result::kernel_object,
                &kernel_symbol_info_result::kernarg_segment_size,
                &kernel_symbol_info_result::kernarg_segment_alignment,
                &kernel_symbol_info_result::group_segment_size,
                &kernel_symbol_info_result::private_segment_size,
                &kernel_symbol_info_result::sgpr_count,
                &kernel_symbol_info_result::arch_vgpr_count,
                &kernel_symbol_info_result::accum_vgpr_count,
                &kernel_symbol_info_result::extdata);
    }

    void initialize_code_object_info_statement()
    {
        auto query = queries::select::table_select_query{}
                         .select("id",
                                 "nid",
                                 "pid",
                                 "agent_id",
                                 "uri",
                                 "load_base",
                                 "load_size",
                                 "load_delta",
                                 "storage_type",
                                 "extdata")
                         .from(fmt::format("rocpd_info_code_object_{}", m_uuid))
                         .get_query_string();

        m_code_object_info_statement =
            m_backend->create_read_statement_executor<code_object_info_result>(
                query,
                &code_object_info_result::id,
                &code_object_info_result::nid,
                &code_object_info_result::pid,
                &code_object_info_result::agent_id,
                &code_object_info_result::uri,
                &code_object_info_result::load_base,
                &code_object_info_result::load_size,
                &code_object_info_result::load_delta,
                &code_object_info_result::storage_type,
                &code_object_info_result::extdata);
    }

    void initialize_pmc_info_statement()
    {
        auto query = queries::select::table_select_query{}
                         .select("id",
                                 "nid",
                                 "pid",
                                 "agent_id",
                                 "target_arch",
                                 "event_code",
                                 "instance_id",
                                 "name",
                                 "symbol",
                                 "description",
                                 "long_description",
                                 "component",
                                 "units",
                                 "value_type",
                                 "block",
                                 "expression",
                                 "is_constant",
                                 "is_derived",
                                 "extdata")
                         .from(fmt::format("rocpd_info_pmc_{}", m_uuid))
                         .get_query_string();

        m_pmc_info_statement = m_backend->create_read_statement_executor<pmc_info_result>(
            query,
            &pmc_info_result::id,
            &pmc_info_result::nid,
            &pmc_info_result::pid,
            &pmc_info_result::agent_id,
            &pmc_info_result::target_arch,
            &pmc_info_result::event_code,
            &pmc_info_result::instance_id,
            &pmc_info_result::name,
            &pmc_info_result::symbol,
            &pmc_info_result::description,
            &pmc_info_result::long_description,
            &pmc_info_result::component,
            &pmc_info_result::units,
            &pmc_info_result::value_type,
            &pmc_info_result::block,
            &pmc_info_result::expression,
            &pmc_info_result::is_constant,
            &pmc_info_result::is_derived,
            &pmc_info_result::extdata);
    }

    [[nodiscard]] timeline_event_track_range_filtered_func_t make_track_range_statement(
        std::string_view table,
        std::string_view alias,
        std::string_view name_expression,
        std::string_view event_join           = {},
        std::string_view location_columns     = "NULL, NULL, NULL",
        std::string_view kernel_id_expression = "NULL")
    {
        const auto sql = fmt::format(
            "SELECT {0}.id, {0}.start, {0}.end, {1}, {5}, {7} FROM {2}_{3} {0} {4} "
            "LEFT JOIN {6} S ON S.event_id = {0}.event_id "
            "WHERE {0}.nid = ? AND {0}.pid = ? AND {0}.tid = ? AND S.track_id IS NULL "
            "AND {0}.id >= ? AND {0}.id < ?",
            alias,
            name_expression,
            table,
            m_uuid,
            event_join,
            location_columns,
            sample_join_table(),
            kernel_id_expression);

        return m_backend->create_read_statement_executor<
            event_range_result,
            bind_types<size_t, size_t, size_t, size_t, size_t>>(
            sql,
            &event_range_result::id,
            &event_range_result::start_timestamp,
            &event_range_result::end_timestamp,
            &event_range_result::display_name_id,
            &event_range_result::agent_id,
            &event_range_result::queue_id,
            &event_range_result::stream_id,
            &event_range_result::kernel_id);
    }

    template <typename BindTypes>
    [[nodiscard]] auto make_timeline_statement(const std::string& sql)
    {
        return std::apply(
            [&](auto... column) {
                return m_backend
                    ->create_read_statement_executor<timeline_event_result, BindTypes>(
                        sql, column...);
            },
            timeline_event_columns);
    }

    template <typename JoinBuilder>
    void initialize_timeline_event_variants(
        JoinBuilder&                  base,
        std::string_view              alias,
        timeline_event_statement_set& out,
        std::optional<std::string>    agent_id_column = std::nullopt)
    {
        const auto a = std::string(alias);

        const auto unfiltered_sql = base.get_query_string();

        out.base = make_timeline_statement<bind_types<>>(unfiltered_sql);

        out.time_filtered = make_timeline_statement<bind_types<size_t, size_t>>(
            base.where(a + ".start <= ?").and_where(a + ".end >= ?").get_query_string());

        const auto own_track_where = a + ".nid = ? AND " + a + ".pid = ? AND " + a +
                                     ".tid = ? AND S.track_id IS NULL";

        out.track_filtered =
            make_timeline_statement<bind_types<size_t, size_t, size_t, size_t>>(
                unfiltered_sql + " WHERE " + own_track_where + " UNION ALL " +
                unfiltered_sql + " WHERE S.track_id = ?4 AND EXISTS (SELECT 1 FROM " +
                sample_join_table() +
                " WHERE "
                "track_id = ?4)");

        const auto time_where = " AND " + a + ".start <= ? AND " + a + ".end >= ?";

        out.track_and_time_filtered = make_timeline_statement<
            bind_types<size_t, size_t, size_t, size_t, size_t, size_t, size_t, size_t>>(
            unfiltered_sql + " WHERE " + own_track_where + time_where + " UNION ALL " +
            unfiltered_sql + " WHERE S.track_id = ?6 AND EXISTS (SELECT 1 FROM " +
            sample_join_table() +
            " WHERE "
            "track_id = ?6)" +
            time_where);

        if(!agent_id_column.has_value()) return;

        const auto agent_col = a + "." + agent_id_column.value();

        out.agent_queue_filtered =
            make_timeline_statement<bind_types<size_t, size_t, size_t>>(
                unfiltered_sql + " WHERE " + a + ".nid = ? AND " + agent_col +
                " = ? AND " + a + ".queue_id = ?");

        // Used only for a track whose agent or queue id is 0. A real id stays
        // on the equality statement above so that comparison can use an index.
        // ?2 and ?3 are repeated: 0 also matches a NULL column.
        const auto unrecorded_agent =
            "(" + agent_col + " = ?2 OR (?2 = 0 AND " + agent_col + " IS NULL))";
        const auto unrecorded_queue =
            "(" + a + ".queue_id = ?3 OR (?3 = 0 AND " + a + ".queue_id IS NULL))";
        const auto unrecorded_where =
            a + ".nid = ?1 AND " + unrecorded_agent + " AND " + unrecorded_queue;

        out.agent_queue_unrecorded_filtered =
            make_timeline_statement<bind_types<size_t, size_t, size_t>>(
                unfiltered_sql + " WHERE " + unrecorded_where);

        out.stream_filtered = make_timeline_statement<bind_types<size_t, size_t, size_t>>(
            unfiltered_sql + " WHERE " + a + ".nid = ? AND +" + a + ".pid = ? AND " + a +
            ".stream_id = ?");

        out.agent_queue_time_filtered =
            make_timeline_statement<bind_types<size_t, size_t, size_t, size_t, size_t>>(
                unfiltered_sql + " WHERE " + a + ".nid = ? AND " + agent_col +
                " = ? AND " + a + ".queue_id = ?" + time_where);

        out.agent_queue_unrecorded_time_filtered =
            make_timeline_statement<bind_types<size_t, size_t, size_t, size_t, size_t>>(
                unfiltered_sql + " WHERE " + unrecorded_where + " AND " + a +
                ".start <= ?4 AND " + a + ".end >= ?5");

        out.stream_time_filtered =
            make_timeline_statement<bind_types<size_t, size_t, size_t, size_t, size_t>>(
                unfiltered_sql + " WHERE " + a + ".nid = ? AND +" + a + ".pid = ? AND " +
                a + ".stream_id = ?" + time_where);
    }

    void initialize_id_span_statements()
    {
        auto make_span = [&](const std::string_view table) {
            return m_backend->create_read_statement_executor<id_span_result>(
                fmt::format("SELECT MIN(id), MAX(id) FROM {}_{}", table, m_uuid),
                &id_span_result::min_id,
                &id_span_result::max_id);
        };
        m_region_statements.id_span          = make_span("rocpd_region");
        m_kernel_dispatch_statements.id_span = make_span("rocpd_kernel_dispatch");
        m_memory_allocate_statements.id_span = make_span("rocpd_memory_allocate");
        m_memory_copy_statements.id_span     = make_span("rocpd_memory_copy");
        if(m_hip_event_table)
        {
            m_hip_event_statements.id_span = make_span("rocpd_hip_event");
        }
    }

    void initialize_region_timeline_event_statements()
    {
        queries::select::table_select_query query;
        auto&                               base = query
                         .select("R.id",
                                 "R.start",
                                 "R.end",
                                 "R.name_id",
                                 "E.category_id",
                                 "R.nid",
                                 "R.pid",
                                 "R.tid",
                                 "S.track_id",
                                 "NULL",
                                 "NULL",
                                 "NULL",
                                 "NULL")
                         .from(fmt::format("rocpd_region_{}", m_uuid), "R")
                         .inner_join(event_join_table(), "E", "R.event_id = E.id")
                         .left_join(sample_join_table(), "S", "S.event_id = R.event_id");

        initialize_timeline_event_variants(base, "R", m_region_statements);
        m_region_statements.by_id = make_timeline_statement<bind_types<size_t>>(
            std::string("SELECT R.id, R.start, R.end, R.name_id, E.category_id, R.nid, "
                        "R.pid, R.tid, S.track_id, NULL, NULL, NULL, NULL "
                        "FROM rocpd_region_") +
            m_uuid + " R INNER JOIN " + event_join_table() +
            " E ON R.event_id = E.id "
            "LEFT JOIN " +
            sample_join_table() + " S ON S.event_id = R.event_id WHERE R.id = ?");
        m_region_statements.track_range_filtered =
            make_track_range_statement("rocpd_region", "R", "R.name_id");
    }

    void initialize_kernel_dispatch_timeline_event_statements()
    {
        queries::select::table_select_query query;
        auto&                               base = query
                         .select("K.id",
                                 "K.start",
                                 "K.end",
                                 "K.region_name_id",
                                 "E.category_id",
                                 "K.nid",
                                 "K.pid",
                                 "K.tid",
                                 "S.track_id",
                                 "K.agent_id",
                                 "K.queue_id",
                                 "K.stream_id",
                                 "K.kernel_id")
                         .from(fmt::format("rocpd_kernel_dispatch_{}", m_uuid), "K")
                         .inner_join(event_join_table(), "E", "E.id = K.event_id")
                         .left_join(sample_join_table(), "S", "S.event_id = K.event_id");

        initialize_timeline_event_variants(
            base, "K", m_kernel_dispatch_statements, std::string("agent_id"));
        m_kernel_dispatch_statements.by_id = make_timeline_statement<bind_types<size_t>>(
            std::string("SELECT K.id, K.start, K.end, K.region_name_id, E.category_id, "
                        "K.nid, K.pid, K.tid, S.track_id, K.agent_id, K.queue_id, "
                        "K.stream_id, K.kernel_id FROM rocpd_kernel_dispatch_") +
            m_uuid + " K INNER JOIN " + event_join_table() +
            " E ON E.id = K.event_id "
            "LEFT JOIN " +
            sample_join_table() + " S ON S.event_id = K.event_id WHERE K.id = ?");
        m_kernel_dispatch_statements.track_range_filtered =
            make_track_range_statement("rocpd_kernel_dispatch",
                                       "K",
                                       "K.region_name_id",
                                       "",
                                       "K.agent_id, K.queue_id, K.stream_id",
                                       "K.kernel_id");
    }

    void initialize_memory_allocate_timeline_event_statements()
    {
        queries::select::table_select_query query;
        auto&                               base = query
                         .select("MA.id",
                                 "MA.start",
                                 "MA.end",
                                 "E.category_id",
                                 "E.category_id",
                                 "MA.nid",
                                 "MA.pid",
                                 "MA.tid",
                                 "S.track_id",
                                 "MA.agent_id",
                                 "MA.queue_id",
                                 "MA.stream_id",
                                 "NULL")
                         .from(fmt::format("rocpd_memory_allocate_{}", m_uuid), "MA")
                         .inner_join(event_join_table(), "E", "E.id = MA.event_id")
                         .left_join(sample_join_table(), "S", "S.event_id = MA.event_id");

        initialize_timeline_event_variants(
            base, "MA", m_memory_allocate_statements, std::string("agent_id"));
        m_memory_allocate_statements.by_id = make_timeline_statement<bind_types<size_t>>(
            std::string("SELECT MA.id, MA.start, MA.end, E.category_id, E.category_id, "
                        "MA.nid, MA.pid, MA.tid, S.track_id, MA.agent_id, MA.queue_id, "
                        "MA.stream_id, NULL FROM rocpd_memory_allocate_") +
            m_uuid + " MA INNER JOIN " + event_join_table() +
            " E ON E.id = MA.event_id "
            "LEFT JOIN " +
            sample_join_table() + " S ON S.event_id = MA.event_id WHERE MA.id = ?");
        m_memory_allocate_statements.track_range_filtered = make_track_range_statement(
            "rocpd_memory_allocate",
            "MA",
            "E.category_id",
            "INNER JOIN " + event_join_table() + " E ON E.id = MA.event_id",
            "MA.agent_id, MA.queue_id, MA.stream_id");
    }

    void initialize_memory_copy_timeline_event_statements()
    {
        queries::select::table_select_query query;
        auto&                               base = query
                         .select("MC.id",
                                 "MC.start",
                                 "MC.end",
                                 "MC.region_name_id",
                                 "E.category_id",
                                 "MC.nid",
                                 "MC.pid",
                                 "MC.tid",
                                 "S.track_id",
                                 "MC.dst_agent_id",
                                 "MC.queue_id",
                                 "MC.stream_id",
                                 "NULL")
                         .from(fmt::format("rocpd_memory_copy_{}", m_uuid), "MC")
                         .inner_join(event_join_table(), "E", "MC.event_id = E.id")
                         .left_join(sample_join_table(), "S", "S.event_id = MC.event_id");

        initialize_timeline_event_variants(
            base, "MC", m_memory_copy_statements, std::string("dst_agent_id"));
        m_memory_copy_statements.by_id = make_timeline_statement<bind_types<size_t>>(
            std::string(
                "SELECT MC.id, MC.start, MC.end, MC.region_name_id, E.category_id, "
                "MC.nid, MC.pid, MC.tid, S.track_id, MC.dst_agent_id, MC.queue_id, "
                "MC.stream_id, NULL FROM rocpd_memory_copy_") +
            m_uuid + " MC INNER JOIN " + event_join_table() +
            " E ON MC.event_id = E.id "
            "LEFT JOIN " +
            sample_join_table() + " S ON S.event_id = MC.event_id WHERE MC.id = ?");
        m_memory_copy_statements.track_range_filtered =
            make_track_range_statement("rocpd_memory_copy",
                                       "MC",
                                       "MC.region_name_id",
                                       "",
                                       "MC.dst_agent_id, MC.queue_id, MC.stream_id");
    }

    void install_empty_hip_timeline()
    {
        auto& out = m_hip_event_statements;
        out.base  = make_timeline_statement<bind_types<>>(no_row_sql(0));
        out.time_filtered =
            make_timeline_statement<bind_types<size_t, size_t>>(no_row_sql(2));
        out.track_filtered =
            make_timeline_statement<bind_types<size_t, size_t, size_t, size_t>>(
                no_row_sql(4));
        out.track_and_time_filtered = make_timeline_statement<
            bind_types<size_t, size_t, size_t, size_t, size_t, size_t, size_t, size_t>>(
            no_row_sql(8));
        out.by_id   = make_timeline_statement<bind_types<size_t>>(no_row_sql(1));
        out.id_span = no_rows(&id_span_result::min_id, &id_span_result::max_id);
        out.agent_queue_filtered =
            make_timeline_statement<bind_types<size_t, size_t, size_t>>(no_row_sql(3));
        out.agent_queue_unrecorded_filtered =
            make_timeline_statement<bind_types<size_t, size_t, size_t>>(no_row_sql(3));
        out.stream_filtered =
            make_timeline_statement<bind_types<size_t, size_t, size_t>>(no_row_sql(3));
        out.agent_queue_time_filtered =
            make_timeline_statement<bind_types<size_t, size_t, size_t, size_t, size_t>>(
                no_row_sql(5));
        out.agent_queue_unrecorded_time_filtered =
            make_timeline_statement<bind_types<size_t, size_t, size_t, size_t, size_t>>(
                no_row_sql(5));
        out.stream_time_filtered =
            make_timeline_statement<bind_types<size_t, size_t, size_t, size_t, size_t>>(
                no_row_sql(5));
        out.track_range_filtered =
            no_rows(bind_types<size_t, size_t, size_t, size_t, size_t>{},
                    &event_range_result::id,
                    &event_range_result::start_timestamp,
                    &event_range_result::end_timestamp,
                    &event_range_result::display_name_id,
                    &event_range_result::agent_id,
                    &event_range_result::queue_id,
                    &event_range_result::stream_id,
                    &event_range_result::kernel_id);
    }

    void initialize_hip_event_timeline_event_statements()
    {
        if(!m_hip_event_table)
        {
            install_empty_hip_timeline();
            return;
        }
        queries::select::table_select_query query;
        auto&                               base = query
                         .select("HE.id",
                                 "HE.start",
                                 "HE.end",
                                 "HE.name_id",
                                 "E.category_id",
                                 "HE.nid",
                                 "HE.pid",
                                 "HE.tid",
                                 "S.track_id",
                                 "HE.agent_id",
                                 "HE.queue_id",
                                 "HE.stream_id",
                                 "NULL")
                         .from(fmt::format("rocpd_hip_event_{}", m_uuid), "HE")
                         .inner_join(event_join_table(), "E", "HE.event_id = E.id")
                         .left_join(sample_join_table(), "S", "S.event_id = HE.event_id");

        initialize_timeline_event_variants(
            base, "HE", m_hip_event_statements, std::string("agent_id"));
        m_hip_event_statements.by_id = make_timeline_statement<bind_types<size_t>>(
            std::string("SELECT HE.id, HE.start, HE.end, HE.name_id, E.category_id, "
                        "HE.nid, HE.pid, HE.tid, S.track_id, HE.agent_id, HE.queue_id, "
                        "HE.stream_id, NULL FROM rocpd_hip_event_") +
            m_uuid + " HE INNER JOIN " + event_join_table() +
            " E ON HE.event_id = E.id "
            "LEFT JOIN " +
            sample_join_table() + " S ON S.event_id = HE.event_id WHERE HE.id = ?");
        m_hip_event_statements.track_range_filtered =
            make_track_range_statement("rocpd_hip_event",
                                       "HE",
                                       "HE.name_id",
                                       "",
                                       "HE.agent_id, HE.queue_id, HE.stream_id");
    }

    void initialize_detail_statements()
    {
        // Region detail by id
        auto region_q = queries::select::table_select_query{}
                            .select("id",
                                    "start",
                                    "end",
                                    "name_id",
                                    "event_id",
                                    "nid",
                                    "pid",
                                    "tid",
                                    "extdata")
                            .from(fmt::format("rocpd_region_{}", m_uuid))
                            .where("id = ?")
                            .get_query_string();

        m_region_detail = m_backend->create_read_statement_executor<region_detail_result,
                                                                    bind_types<size_t>>(
            region_q,
            &region_detail_result::id,
            &region_detail_result::start,
            &region_detail_result::end,
            &region_detail_result::name_id,
            &region_detail_result::event_id,
            &region_detail_result::nid,
            &region_detail_result::pid,
            &region_detail_result::tid,
            &region_detail_result::extdata);

        // Kernel dispatch detail by id
        auto kd_q = queries::select::table_select_query{}
                        .select("id",
                                "dispatch_id",
                                "start",
                                "end",
                                "kernel_id",
                                "private_segment_size",
                                "group_segment_size",
                                "workgroup_size_x",
                                "workgroup_size_y",
                                "workgroup_size_z",
                                "grid_size_x",
                                "grid_size_y",
                                "grid_size_z",
                                "region_name_id",
                                "event_id",
                                "nid",
                                "pid",
                                "tid",
                                "extdata")
                        .from(fmt::format("rocpd_kernel_dispatch_{}", m_uuid))
                        .where("id = ?")
                        .get_query_string();

        m_kernel_dispatch_detail =
            m_backend->create_read_statement_executor<kernel_dispatch_detail_result,
                                                      bind_types<size_t>>(
                kd_q,
                &kernel_dispatch_detail_result::id,
                &kernel_dispatch_detail_result::dispatch_id,
                &kernel_dispatch_detail_result::start,
                &kernel_dispatch_detail_result::end,
                &kernel_dispatch_detail_result::kernel_id,
                &kernel_dispatch_detail_result::private_segment_size,
                &kernel_dispatch_detail_result::group_segment_size,
                &kernel_dispatch_detail_result::workgroup_size_x,
                &kernel_dispatch_detail_result::workgroup_size_y,
                &kernel_dispatch_detail_result::workgroup_size_z,
                &kernel_dispatch_detail_result::grid_size_x,
                &kernel_dispatch_detail_result::grid_size_y,
                &kernel_dispatch_detail_result::grid_size_z,
                &kernel_dispatch_detail_result::region_name_id,
                &kernel_dispatch_detail_result::event_id,
                &kernel_dispatch_detail_result::nid,
                &kernel_dispatch_detail_result::pid,
                &kernel_dispatch_detail_result::tid,
                &kernel_dispatch_detail_result::extdata);

        // Memory copy detail by id
        auto mc_q = queries::select::table_select_query{}
                        .select("id",
                                "start",
                                "end",
                                "name_id",
                                "dst_agent_id",
                                "dst_address",
                                "src_agent_id",
                                "src_address",
                                "size",
                                "region_name_id",
                                "event_id",
                                "nid",
                                "pid",
                                "tid",
                                "extdata")
                        .from(fmt::format("rocpd_memory_copy_{}", m_uuid))
                        .where("id = ?")
                        .get_query_string();

        m_memory_copy_detail =
            m_backend->create_read_statement_executor<memory_copy_detail_result,
                                                      bind_types<size_t>>(
                mc_q,
                &memory_copy_detail_result::id,
                &memory_copy_detail_result::start,
                &memory_copy_detail_result::end,
                &memory_copy_detail_result::name_id,
                &memory_copy_detail_result::dst_agent_id,
                &memory_copy_detail_result::dst_address,
                &memory_copy_detail_result::src_agent_id,
                &memory_copy_detail_result::src_address,
                &memory_copy_detail_result::size,
                &memory_copy_detail_result::region_name_id,
                &memory_copy_detail_result::event_id,
                &memory_copy_detail_result::nid,
                &memory_copy_detail_result::pid,
                &memory_copy_detail_result::tid,
                &memory_copy_detail_result::extdata);

        // Memory alloc detail by id
        auto ma_q = queries::select::table_select_query{}
                        .select("id",
                                "type",
                                "level",
                                "start",
                                "end",
                                "address",
                                "size",
                                "event_id",
                                "nid",
                                "pid",
                                "tid",
                                "extdata")
                        .from(fmt::format("rocpd_memory_allocate_{}", m_uuid))
                        .where("id = ?")
                        .get_query_string();

        m_memory_alloc_detail =
            m_backend->create_read_statement_executor<memory_alloc_detail_result,
                                                      bind_types<size_t>>(
                ma_q,
                &memory_alloc_detail_result::id,
                &memory_alloc_detail_result::type,
                &memory_alloc_detail_result::level,
                &memory_alloc_detail_result::start,
                &memory_alloc_detail_result::end,
                &memory_alloc_detail_result::address,
                &memory_alloc_detail_result::size,
                &memory_alloc_detail_result::event_id,
                &memory_alloc_detail_result::nid,
                &memory_alloc_detail_result::pid,
                &memory_alloc_detail_result::tid,
                &memory_alloc_detail_result::extdata);

        // Arg detail by event_id
        auto arg_q = queries::select::table_select_query{}
                         .select("position", "type", "name", "value", "extdata")
                         .from(fmt::format("rocpd_arg_{}", m_uuid))
                         .where("event_id = ?")
                         .order_by("position")
                         .get_query_string();

        m_arg_detail =
            m_backend
                ->create_read_statement_executor<arg_detail_result, bind_types<size_t>>(
                    arg_q,
                    &arg_detail_result::position,
                    &arg_detail_result::type,
                    &arg_detail_result::name,
                    &arg_detail_result::value,
                    &arg_detail_result::extdata);
    }

    void initialize_event_id_statements()
    {
        auto make_event_id_stmt = [&](const std::string_view table) {
            auto q =
                fmt::format("SELECT E.id, E.category_id, E.stack_id, E.parent_stack_id, "
                            "E.correlation_id, E.call_stack, E.line_info, E.extdata "
                            "FROM {} T INNER JOIN rocpd_event_{} E ON T.event_id = E.id "
                            "WHERE T.id = ?",
                            fmt::format("{}_{}", table, m_uuid),
                            m_uuid);

            return m_backend
                ->create_read_statement_executor<event_id_result, bind_types<size_t>>(
                    q,
                    &event_id_result::event_id,
                    &event_id_result::category_id,
                    &event_id_result::stack_id,
                    &event_id_result::parent_stack_id,
                    &event_id_result::correlation_id,
                    &event_id_result::call_stack,
                    &event_id_result::line_info,
                    &event_id_result::event_extdata);
        };

        m_region_event_id          = make_event_id_stmt("rocpd_region");
        m_kernel_dispatch_event_id = make_event_id_stmt("rocpd_kernel_dispatch");
        m_memory_copy_event_id     = make_event_id_stmt("rocpd_memory_copy");
        m_memory_alloc_event_id    = make_event_id_stmt("rocpd_memory_allocate");
        m_hip_event_event_id       = m_hip_event_table
                                         ? make_event_id_stmt("rocpd_hip_event")
                                         : no_rows(bind_types<size_t>{},
                                             &event_id_result::event_id,
                                             &event_id_result::category_id,
                                             &event_id_result::stack_id,
                                             &event_id_result::parent_stack_id,
                                             &event_id_result::correlation_id,
                                             &event_id_result::call_stack,
                                             &event_id_result::line_info,
                                             &event_id_result::event_extdata);
    }

    void initialize_correlated_event_statements()
    {
        // Schema v3 data-flow graph. The source row joins its event, the
        // stack id must be non-zero, and other events on that stack join the
        // target table. A region reaches regions, kernel dispatches, memory
        // copies, and memory allocations. A kernel dispatch reaches regions
        // and kernel dispatches. A memory copy reaches regions and memory
        // copies. A memory allocation reaches regions. A dispatch name is
        // region_name_id when that string is set, and kernel_id otherwise.
        // kernel_id is a kernel-symbol row. kind matches reader_types::event_type_t.
        constexpr int region_kind = 0;
        constexpr int kernel_kind = 1;
        constexpr int copy_kind   = 2;
        constexpr int alloc_kind  = 3;

        auto target_arm = [&](int              kind,
                              std::string_view source_table,
                              std::string_view source_alias,
                              std::string_view target_table,
                              std::string_view target_alias,
                              std::string_view display_name,
                              std::string_view location_cols,
                              std::string_view kernel_id = "NULL") {
            return fmt::format(
                "SELECT {kind}, {ta}.id, {ta}.start, {ta}.end, {dn}, E2.category_id, "
                "{ta}.nid, {ta}.pid, {ta}.tid, S.track_id, {loc}, {kid} "
                "FROM {st}_{uuid} {sa} "
                "INNER JOIN rocpd_event_{uuid} E1 "
                "ON {sa}.event_id = E1.id AND E1.stack_id != 0 "
                "INNER JOIN rocpd_event_{uuid} E2 "
                "ON E1.stack_id = E2.stack_id AND E1.id != E2.id "
                "INNER JOIN {tt}_{uuid} {ta} ON {ta}.event_id = E2.id "
                "LEFT JOIN rocpd_sample_{uuid} S ON S.event_id = {ta}.event_id "
                "WHERE {sa}.id = ?1",
                fmt::arg("kind", kind),
                fmt::arg("ta", target_alias),
                fmt::arg("dn", display_name),
                fmt::arg("loc", location_cols),
                fmt::arg("kid", kernel_id),
                fmt::arg("st", source_table),
                fmt::arg("uuid", m_uuid),
                fmt::arg("sa", source_alias),
                fmt::arg("tt", target_table));
        };

        auto prepare = [&](const std::string& sql) {
            return m_backend->create_read_statement_executor<correlated_event_row,
                                                             bind_types<size_t>>(
                sql,
                &correlated_event_row::kind,
                &correlated_event_row::id,
                &correlated_event_row::start_timestamp,
                &correlated_event_row::end_timestamp,
                &correlated_event_row::display_name_id,
                &correlated_event_row::category_id,
                &correlated_event_row::nid,
                &correlated_event_row::pid,
                &correlated_event_row::tid,
                &correlated_event_row::track_id,
                &correlated_event_row::agent_id,
                &correlated_event_row::queue_id,
                &correlated_event_row::stream_id,
                &correlated_event_row::kernel_id);
        };

        const auto no_location = std::string_view{ "NULL, NULL, NULL" };

        m_correlated_event_statements.region =
            prepare(target_arm(region_kind,
                               "rocpd_region",
                               "R1",
                               "rocpd_region",
                               "R2",
                               "R2.name_id",
                               no_location) +
                    " UNION ALL " +
                    target_arm(kernel_kind,
                               "rocpd_region",
                               "R",
                               "rocpd_kernel_dispatch",
                               "K",
                               "K.region_name_id",
                               "K.agent_id, K.queue_id, K.stream_id",
                               "K.kernel_id") +
                    " UNION ALL " +
                    target_arm(copy_kind,
                               "rocpd_region",
                               "R",
                               "rocpd_memory_copy",
                               "MC",
                               "MC.name_id",
                               "MC.dst_agent_id, MC.queue_id, MC.stream_id") +
                    " UNION ALL " +
                    target_arm(alloc_kind,
                               "rocpd_region",
                               "R",
                               "rocpd_memory_allocate",
                               "MA",
                               "E2.category_id",
                               "MA.agent_id, MA.queue_id, MA.stream_id"));

        m_correlated_event_statements.kernel_dispatch =
            prepare(target_arm(region_kind,
                               "rocpd_kernel_dispatch",
                               "K",
                               "rocpd_region",
                               "R",
                               "R.name_id",
                               no_location) +
                    " UNION ALL " +
                    target_arm(kernel_kind,
                               "rocpd_kernel_dispatch",
                               "K1",
                               "rocpd_kernel_dispatch",
                               "K2",
                               "K2.region_name_id",
                               "K2.agent_id, K2.queue_id, K2.stream_id",
                               "K2.kernel_id"));

        m_correlated_event_statements.memory_copy =
            prepare(target_arm(region_kind,
                               "rocpd_memory_copy",
                               "M",
                               "rocpd_region",
                               "R",
                               "R.name_id",
                               no_location) +
                    " UNION ALL " +
                    target_arm(copy_kind,
                               "rocpd_memory_copy",
                               "M1",
                               "rocpd_memory_copy",
                               "M2",
                               "M2.name_id",
                               "M2.dst_agent_id, M2.queue_id, M2.stream_id"));

        m_correlated_event_statements.memory_allocate =
            prepare(target_arm(region_kind,
                               "rocpd_memory_allocate",
                               "M",
                               "rocpd_region",
                               "R",
                               "R.name_id",
                               no_location));

        // A HIP event reaches the host regions on its stack, matching the
        // data-model flow query.
        m_correlated_event_statements.hip_event =
            m_hip_event_table ? prepare(target_arm(region_kind,
                                                   "rocpd_hip_event",
                                                   "H",
                                                   "rocpd_region",
                                                   "R",
                                                   "R.name_id",
                                                   no_location))
                              : no_rows(bind_types<size_t>{},
                                        &correlated_event_row::kind,
                                        &correlated_event_row::id,
                                        &correlated_event_row::start_timestamp,
                                        &correlated_event_row::end_timestamp,
                                        &correlated_event_row::display_name_id,
                                        &correlated_event_row::category_id,
                                        &correlated_event_row::nid,
                                        &correlated_event_row::pid,
                                        &correlated_event_row::tid,
                                        &correlated_event_row::track_id,
                                        &correlated_event_row::agent_id,
                                        &correlated_event_row::queue_id,
                                        &correlated_event_row::stream_id,
                                        &correlated_event_row::kernel_id);
    }

    void initialize_count_statements()
    {
        auto make_count_stmt = [&](const std::string_view table) {
            auto q = fmt::format("SELECT COUNT(*) FROM {}_{}", table, m_uuid);
            return m_backend->create_read_statement_executor<count_result>(
                q, &count_result::count);
        };
        auto make_count_time_filtered_stmt = [&](const std::string_view table) {
            auto q = fmt::format(
                "SELECT COUNT(*) FROM {}_{} WHERE start <= ? AND \"end\" >= ?",
                table,
                m_uuid);
            return m_backend->create_read_statement_executor<count_result,
                                                             bind_types<size_t, size_t>>(
                q, &count_result::count);
        };

        m_region_count          = make_count_stmt("rocpd_region");
        m_kernel_dispatch_count = make_count_stmt("rocpd_kernel_dispatch");
        m_memory_copy_count     = make_count_stmt("rocpd_memory_copy");
        m_memory_alloc_count    = make_count_stmt("rocpd_memory_allocate");
        m_hip_event_count       = m_hip_event_table ? make_count_stmt("rocpd_hip_event")
                                                    : no_rows(&count_result::count);

        m_region_count_time_filtered = make_count_time_filtered_stmt("rocpd_region");
        m_kernel_dispatch_count_time_filtered =
            make_count_time_filtered_stmt("rocpd_kernel_dispatch");
        m_memory_copy_count_time_filtered =
            make_count_time_filtered_stmt("rocpd_memory_copy");
        m_memory_alloc_count_time_filtered =
            make_count_time_filtered_stmt("rocpd_memory_allocate");
        m_hip_event_count_time_filtered =
            m_hip_event_table
                ? make_count_time_filtered_stmt("rocpd_hip_event")
                : no_rows(bind_types<size_t, size_t>{}, &count_result::count);
    }

    void initialize_time_range_statements()
    {
        auto make_time_range_stmt = [&](const std::string_view table) {
            auto q = fmt::format("SELECT MIN(start), MAX(end) FROM {}_{}", table, m_uuid);
            return m_backend->create_read_statement_executor<time_range_result>(
                q, &time_range_result::min_start, &time_range_result::max_end);
        };

        m_region_time_range          = make_time_range_stmt("rocpd_region");
        m_kernel_dispatch_time_range = make_time_range_stmt("rocpd_kernel_dispatch");
        m_memory_copy_time_range     = make_time_range_stmt("rocpd_memory_copy");
        m_memory_alloc_time_range    = make_time_range_stmt("rocpd_memory_allocate");
        m_hip_event_time_range =
            m_hip_event_table
                ? make_time_range_stmt("rocpd_hip_event")
                : no_rows(&time_range_result::min_start, &time_range_result::max_end);
    }

    std::shared_ptr<sqlite_backend> m_backend;
    std::string                     m_uuid;
    bool                            m_hip_event_table{ false };

    string_statement_func_t             m_string_statement;
    node_info_statement_func_t          m_node_info_statement;
    process_info_statement_func_t       m_process_info_statement;
    stream_info_statement_func_t        m_stream_info_statement;
    queue_info_statement_func_t         m_queue_info_statement;
    thread_info_statement_func_t        m_thread_info_statement;
    agent_info_statement_func_t         m_agent_info_statement;
    kernel_symbol_info_statement_func_t m_kernel_symbol_info_statement;
    code_object_info_statement_func_t   m_code_object_info_statement;
    pmc_info_statement_func_t           m_pmc_info_statement;

    timeline_event_statement_set m_region_statements;
    timeline_event_statement_set m_kernel_dispatch_statements;
    timeline_event_statement_set m_memory_allocate_statements;
    timeline_event_statement_set m_memory_copy_statements;
    timeline_event_statement_set m_hip_event_statements;

    // Detail query members
    region_detail_func_t          m_region_detail;
    kernel_dispatch_detail_func_t m_kernel_dispatch_detail;
    memory_copy_detail_func_t     m_memory_copy_detail;
    memory_alloc_detail_func_t    m_memory_alloc_detail;
    arg_detail_func_t             m_arg_detail;

    // Event ID resolution (per event type)
    event_id_func_t m_region_event_id;
    event_id_func_t m_kernel_dispatch_event_id;
    event_id_func_t m_memory_copy_event_id;
    event_id_func_t m_memory_alloc_event_id;
    event_id_func_t m_hip_event_event_id;

    // Correlated events
    correlated_event_statement_set m_correlated_event_statements;

    track_event_count_statement_set   m_track_event_count_statements;
    track_thread_sample_statement_set m_track_thread_sample_statements;
    track_category_statement_set      m_track_category_statements;

    pmc_track_statement_func_t                m_pmc_track_statement;
    pmc_track_statement_func_t                m_pmc_kernel_track_statement;
    memory_allocation_statement_func_t        m_memory_allocation_statement;
    std::string                               m_sample_table;
    std::string                               m_pmc_info_table;
    std::string                               m_event_table;
    pmc_sample_statement_func_t               m_pmc_sample_statement;
    pmc_sample_time_filtered_statement_func_t m_pmc_sample_time_filtered_statement;

    // Count statements
    count_func_t m_region_count;
    count_func_t m_kernel_dispatch_count;
    count_func_t m_memory_copy_count;
    count_func_t m_memory_alloc_count;
    count_func_t m_hip_event_count;

    count_time_filtered_func_t m_region_count_time_filtered;
    count_time_filtered_func_t m_kernel_dispatch_count_time_filtered;
    count_time_filtered_func_t m_memory_copy_count_time_filtered;
    count_time_filtered_func_t m_memory_alloc_count_time_filtered;
    count_time_filtered_func_t m_hip_event_count_time_filtered;

    // Time range statements
    time_range_func_t m_region_time_range;
    time_range_func_t m_kernel_dispatch_time_range;
    time_range_func_t m_memory_copy_time_range;
    time_range_func_t m_memory_alloc_time_range;
    time_range_func_t m_hip_event_time_range;
};
}  // namespace profiler_hub::data_storage::schema_v3
