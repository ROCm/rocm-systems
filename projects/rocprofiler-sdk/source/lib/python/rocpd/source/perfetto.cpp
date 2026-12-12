// MIT License
//
// Copyright (c) 2025-2026 Advanced Micro Devices, Inc. All Rights Reserved.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#include "lib/python/rocpd/source/perfetto.hpp"
#include "lib/python/rocpd/source/serialization/perfetto.hpp"
#include "lib/python/rocpd/source/sql_generator.hpp"

#include "lib/common/defines.hpp"
#include "lib/common/hasher.hpp"
#include "lib/common/mpl.hpp"
#include "lib/common/utility.hpp"
#include "lib/output/generator.hpp"
#include "lib/output/metadata.hpp"
#include "lib/output/node_info.hpp"
#include "lib/output/output_config.hpp"
#include "lib/output/output_stream.hpp"
#include "lib/output/sql/common.hpp"
#include "lib/output/stream_info.hpp"
#include "lib/rocprofiler-sdk-tool/config.hpp"
#include "lib/rocprofiler-sdk/agent.hpp"

#include <fmt/format.h>

#include <array>
#include <atomic>
#include <cstring>
#include <future>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <variant>
#include <vector>

namespace rocpd
{
namespace output
{
namespace
{
auto
to_string(rocprofiler_dim3_t v)
{
    return fmt::format("{} (x={}, y={}, z={})", (v.x * v.y * v.z), v.x, v.y, v.z);
}

template <typename Tp>
size_t
get_hash_id(Tp&& _val)
{
    using value_type = rocprofiler::common::mpl::unqualified_type_t<Tp>;

    if constexpr(!std::is_pointer<Tp>::value)
        return std::hash<value_type>{}(std::forward<Tp>(_val));
    else if constexpr(std::is_same<Tp, const char*>::value)
        return get_hash_id(std::string_view{_val});
    else
        return get_hash_id(*_val);
}

// Iterate the optional SQTT views on the converter's connection. This also respects
// the union views for multi-process inputs and time-window filtering.
template <typename F>
void
sqtt_rows(sqlite3* conn, const char* query, const std::string& key, F&& consume)
{
    sqlite3_stmt* raw = nullptr;
    SQLITE3_CHECK(sqlite3_prepare_v2(conn, query, -1, &raw, nullptr));
    std::unique_ptr<sqlite3_stmt, decltype(&sqlite3_finalize)> stmt{raw, sqlite3_finalize};
    SQLITE3_CHECK(sqlite3_bind_text(raw, 1, key.c_str(), -1, SQLITE_STATIC));
    int rc;
    while((rc = sqlite3_step(raw)) == SQLITE_ROW)
        consume(raw);
    SQLITE3_CHECK2(rc, SQLITE_DONE);
}

template <typename AgentLabel>
void
write_sqtt_tracks(const PerfettoSession& session,
                  const std::string&     guid,
                  ::perfetto::Track      parent,
                  AgentLabel             agent_label)
{
    namespace sdk           = ::rocprofiler::sdk;
    constexpr auto category = sdk::perfetto_category<sdk::category::sqtt_marker>::name;
    auto*          conn     = session.connection;
    bool           present  = false;
    sqtt_rows(conn,
              "SELECT name FROM sqlite_temp_master WHERE name=?1 UNION ALL "
              "SELECT name FROM sqlite_master WHERE name=?1 LIMIT 1",
              "rocpd_sqtt_counter",
              [&](auto*) { present = true; });
    if(!present) return;

    std::optional<::perfetto::CounterTrack> counter;
    // Group by track so its name and descriptor are constructed only once.
    sqtt_rows(conn,
              "SELECT agent_id,name,timestamp,waves FROM rocpd_sqtt_counter WHERE guid=? "
              "ORDER BY agent_id,name,timestamp,id",
              guid,
              [&, agent = int64_t{-1}, scope = std::string{}](sqlite3_stmt* row) mutable {
                  const auto gpu  = sqlite3_column_int64(row, 0);
                  const auto name = reinterpret_cast<const char*>(sqlite3_column_text(row, 1));
                  if(!counter || agent != gpu || scope != name)
                  {
                      agent      = gpu;
                      scope      = name;
                      auto label = session.get_static_event_name(
                          fmt::format("{} waves in {}", agent_label(gpu), name));
                      counter.emplace(label.value, parent);
                  }
                  TRACE_COUNTER(category,
                                *counter,
                                static_cast<uint64_t>(sqlite3_column_int64(row, 2)),
                                sqlite3_column_int64(row, 3));
              });

    if(!session.config.sqtt_wave_tracks) return;

    // Perfetto sorts named process tracks alphabetically. Keep the overview tracks above
    // the expandable wave group, even when a capture has thousands of wave slots.
    constexpr auto wave_group_name = "Wave slots (SQTT)";
    const auto     wave_group      = ::perfetto::Track{get_hash_id(wave_group_name), parent};
    auto           group_desc      = wave_group.Serialize();
    group_desc.set_name(wave_group_name);
    ::perfetto::TrackEvent::SetTrackDescriptor(wave_group, group_desc);

    // These flags are persisted from rocprofiler_thread_trace_decoder_marker_flags_t.
    constexpr int                         exit_previous = 1, enter = 2, new_wave = 4, invalid = 8;
    std::optional<std::array<int64_t, 5>> previous_slot;
    std::optional<::perfetto::Track>      track;
    int64_t                               segment      = -1;
    uint64_t                              last         = 0;
    size_t                                depth        = 0;
    auto                                  close_scopes = [&](uint64_t ns) {
        while(depth)
        {
            TRACE_EVENT_END(category, *track, ns);
            --depth;
        }
    };

    sqtt_rows(conn,
              "SELECT agent_id,se,cu,simd,wave,segment,timestamp,flags,name,marker_id,payload,"
              "payload_dropped FROM rocpd_sqtt_marker WHERE guid=? AND timestamp IS NOT NULL "
              "ORDER BY agent_id,se,cu,simd,wave,segment,id",
              guid,
              [&](sqlite3_stmt* row) {
                  std::array<int64_t, 5> slot{};
                  for(size_t i = 0; i < slot.size(); ++i)
                      slot[i] = sqlite3_column_int64(row, i);
                  auto current_segment = sqlite3_column_int64(row, 5);
                  auto flags           = sqlite3_column_int(row, 7);
                  if(slot != previous_slot || current_segment != segment || (flags & new_wave))
                      close_scopes(last);
                  if(slot != previous_slot)
                  {
                      auto label = fmt::format("{} SE {} CU {} SIMD {} wave {}",
                                               agent_label(slot[0]),
                                               slot[1],
                                               slot[2],
                                               slot[3],
                                               slot[4]);
                      track.emplace(get_hash_id(label), wave_group);
                      auto desc = track->Serialize();
                      desc.set_name(label);
                      ::perfetto::TrackEvent::SetTrackDescriptor(*track, desc);
                      previous_slot = slot;
                      last          = 0;
                  }
                  segment = current_segment;
                  last    = std::max(last, static_cast<uint64_t>(sqlite3_column_int64(row, 6)));
                  if(flags & invalid) close_scopes(last);
                  if(flags & exit_previous)
                  {
                      if(depth)
                      {
                          TRACE_EVENT_END(category, *track, last);
                          --depth;
                      }
                      if(!(flags & enter)) return;
                  }

                  const auto* name  = reinterpret_cast<const char*>(sqlite3_column_text(row, 8));
                  auto        id    = sqlite3_column_int64(row, 9);
                  auto        label = session.get_static_event_name(
                      (flags & invalid)
                                 ? "invalid marker data"
                                 : (name && *name ? std::string{name} : fmt::format("marker#{}", id)));
                  auto annotate = [&](::perfetto::EventContext ctx) {
                      sdk::add_perfetto_annotation(ctx, "marker_id", id);
                      const auto  bytes   = sqlite3_column_bytes(row, 10);
                      const auto* payload = static_cast<const char*>(sqlite3_column_blob(row, 10));
                      std::string words;
                      for(int offset = 0; offset + 4 <= bytes; offset += 4)
                      {
                          uint32_t word;
                          std::memcpy(&word, payload + offset, sizeof(word));
                          if(bytes == 4)
                              sdk::add_perfetto_annotation(ctx, "payload", word);
                          else
                              fmt::format_to(
                                  std::back_inserter(words), "{}{:08x}", offset ? " " : "", word);
                      }
                      if(!words.empty()) sdk::add_perfetto_annotation(ctx, "payload", words);
                      if(auto dropped = sqlite3_column_int64(row, 11); dropped)
                          sdk::add_perfetto_annotation(ctx, "payload_dropped", dropped);
                  };
                  if(flags & enter)
                  {
                      TRACE_EVENT_BEGIN(category, label, *track, last, annotate);
                      ++depth;
                  }
                  else
                      TRACE_EVENT_INSTANT(category, label, *track, last, annotate);
              });
    close_scopes(last);
}

}  // namespace

PerfettoSession::PerfettoSession(const tool::output_config& output_cfg, sqlite3* conn)
: config{output_cfg}
, connection{conn}
{
    auto args            = ::perfetto::TracingInitArgs{};
    auto track_event_cfg = ::perfetto::protos::gen::TrackEventConfig{};
    auto cfg             = ::perfetto::TraceConfig{};

    // environment settings
    auto shmem_size_hint = config.perfetto_shmem_size_hint;
    auto buffer_size_kb  = config.perfetto_buffer_size;

    // The rocpd path sets perfetto_buffer_size directly through the pybind binding
    // and never runs output_config::parse_env(), so validate here before narrowing
    // to Perfetto's uint32_t size_kb.
    tool::defaults::validate_perfetto_buffer_size(buffer_size_kb);

    auto* buffer_config = cfg.add_buffers();
    buffer_config->set_size_kb(static_cast<uint32_t>(buffer_size_kb));

    args.supports_multiple_data_source_instances = true;
    // track_event_cfg.clear_disabled_categories();
    // track_event_cfg.clear_disabled_tags();

    if(config.perfetto_buffer_fill_policy == "discard" ||
       config.perfetto_buffer_fill_policy.empty())
        buffer_config->set_fill_policy(
            ::perfetto::protos::gen::TraceConfig_BufferConfig_FillPolicy_DISCARD);
    else if(config.perfetto_buffer_fill_policy == "ring_buffer")
        buffer_config->set_fill_policy(
            ::perfetto::protos::gen::TraceConfig_BufferConfig_FillPolicy_RING_BUFFER);
    else
        ROCP_FATAL << "Unsupported perfetto buffer fill policy: '"
                   << config.perfetto_buffer_fill_policy << "'. Supported: discard, ring_buffer";

    auto* ds_cfg = cfg.add_data_sources()->mutable_config();
    ds_cfg->set_name("track_event");  // this MUST be track_event
    ds_cfg->set_track_event_config_raw(track_event_cfg.SerializeAsString());

    args.shmem_size_hint_kb = shmem_size_hint;

    if(config.perfetto_backend == "inprocess" || config.perfetto_backend.empty())
        args.backends |= ::perfetto::kInProcessBackend;
    else if(config.perfetto_backend == "system")
        args.backends |= ::perfetto::kSystemBackend;
    else
        ROCP_FATAL << "Unsupported perfetto backend: '" << config.perfetto_backend
                   << "'. Supported: inprocess, system";

    ::perfetto::Tracing::Initialize(args);
    ::perfetto::TrackEvent::Register();

    tracing_session = ::perfetto::Tracing::NewTrace();

    tracing_session->Setup(cfg);
    tracing_session->StartBlocking();
}

::perfetto::StaticString
PerfettoSession::get_static_event_name(const std::string& value) const
{
    // emplace() is a no-op when the name is already cached; the returned iterator
    // points to storage that stays valid for the whole PerfettoSession lifetime,
    // which is what perfetto::StaticString interning requires.
    return ::perfetto::StaticString{static_event_names.emplace(value).first->c_str()};
}

PerfettoSession::~PerfettoSession()
{
    tracing_session->StopBlocking();
    auto filename = std::string{"results"};
    auto ofs      = tool::get_output_stream(config, filename, ".pftrace", std::ios::binary);

    // NOTE: These variables must be inside the loop to avoid a TSAN race condition.
    // If is_done is declared outside and reassigned each iteration, the promise's internal
    // mutex can be destroyed while the callback thread is still unlocking it after set_value().
    for(size_t i = 0; i < 2; ++i)
    {
        ROCP_TRACE << "Reading trace...";
        auto amount_read = std::atomic<size_t>{0};
        auto is_done     = std::promise<void>{};
        auto _mtx        = std::mutex{};
        auto _reader     = [&ofs, &_mtx, &is_done, &amount_read](
                           ::perfetto::TracingSession::ReadTraceCallbackArgs _args) {
            auto _lk = std::unique_lock<std::mutex>{_mtx};
            if(_args.data && _args.size > 0)
            {
                ROCP_TRACE << "Writing " << _args.size << " B to trace...";
                // Write the trace data into file
                ofs.stream->write(_args.data, _args.size);
                amount_read += _args.size;
            }
            ROCP_INFO_IF(!_args.has_more && amount_read > 0)
                << "Wrote " << amount_read << " B to perfetto trace file";
            if(!_args.has_more) is_done.set_value();
        };
        tracing_session->ReadTrace(_reader);
        is_done.get_future().wait();
    }

    ROCP_TRACE << "Destroying tracing session...";
    tracing_session.reset();

    ROCP_TRACE << "Flushing trace output stream...";
    (*ofs.stream) << std::flush;

    ROCP_TRACE << "Destroying trace output stream...";
    ofs.close();
}

void
write_perfetto(
    const PerfettoSession& perfetto_session,
    const types::process&  process,
    const std::unordered_map<uint64_t, std::pair<rocpd::types::agent, tool::agent_index>>&
                                                     agent_data,
    rocpd_version_triplet_t                          schema_version,
    const tool::generator<types::thread>&            thread_gen,
    const tool::generator<types::region>&            region_gen,
    const tool::generator<types::sample>&            sample_gen,
    const tool::generator<types::kernel_dispatch>&   kernel_dispatch_gen,
    const tool::generator<types::memory_copies>&     memory_copy_gen,
    const tool::generator<types::graph_launch>&      graph_launch_gen,
    const tool::generator<types::scratch_memory>&    scratch_memory_gen,
    const tool::generator<types::memory_allocation>& memory_allocation_gen,
    const tool::generator<types::counter>&           counter_collection_gen,
    const tool::generator<types::hip_events>&        hip_events_gen)
{
    namespace sdk    = ::rocprofiler::sdk;
    namespace common = ::rocprofiler::common;

    static auto orig_process_track = ::perfetto::ProcessTrack::Current();
    static auto orig_process_desc  = orig_process_track.Serialize();

    auto*          conn             = perfetto_session.connection;
    const auto&    tracing_session  = perfetto_session.tracing_session;
    const auto&    ocfg             = perfetto_session.config;
    const uint64_t this_pid         = process.pid;
    const uint64_t this_pid_init_ns = process.init;
    const uint64_t this_nid         = process.nid;
    auto           command_line     = ::rocprofiler::sdk::parse::tokenize(process.command, " ");

    auto uuid_pid       = common::fnv1a_hasher::combine(this_nid, this_pid_init_ns, this_pid);
    auto this_pid_track = ::perfetto::Track{uuid_pid, ::perfetto::Track{}};

    common::consume_args(schema_version);

    {
        auto desc = orig_process_desc;
        desc.set_uuid(uuid_pid);
        desc.set_parent_uuid(0);
        desc.mutable_process()->set_pid(this_pid);
        desc.mutable_process()->set_start_timestamp_ns(this_pid_init_ns);

        desc.mutable_process()->set_process_name(command_line.front());
        desc.mutable_process()->clear_cmdline();
        for(const auto& itr : command_line)
            desc.mutable_process()->add_cmdline(itr);

        ::perfetto::TrackEvent::SetTrackDescriptor(this_pid_track, desc);
    }

    auto agent_thread_ids       = std::unordered_map<uint64_t, std::set<uint64_t>>{};
    auto agent_thread_ids_alloc = std::unordered_map<uint64_t, std::set<uint64_t>>{};
    auto agent_queue_ids =
        std::unordered_map<uint64_t, std::unordered_set<rocprofiler_queue_id_t>>{};
    auto agent_stream_ids = std::unordered_set<rocprofiler_stream_id_t>{};
    auto thread_indexes   = std::unordered_map<uint64_t, uint64_t>{};

    auto thread_tracks = std::unordered_map<uint64_t, ::perfetto::Track>{};
    auto agent_thread_tracks =
        std::unordered_map<uint64_t, std::unordered_map<uint64_t, ::perfetto::Track>>{};
    auto agent_queue_tracks =
        std::unordered_map<uint64_t,
                           std::unordered_map<rocprofiler_queue_id_t, ::perfetto::Track>>{};
    auto stream_tracks = std::unordered_map<rocprofiler_stream_id_t, ::perfetto::Track>{};

    auto read_event = [&conn, &process](uint64_t event_id) {
        return rocpd::read_sql_query<types::event>(
            conn,
            fmt::format(
                "SELECT * FROM rocpd_event WHERE guid='{}' AND id={}", process.guid, event_id))[0];
    };

    auto read_pmc_events = [&conn, &process, &ocfg](uint64_t event_id) {
        if(!ocfg.annotate_pmc) return std::vector<types::pmc_event>{};
        // Filter out SPM pmc_events (sample_id IS NOT NULL) - they carry hardware
        // timestamps in a different clock domain and should not be associated with
        // regions or kernel dispatches in the Perfetto timeline.
        return rocpd::read_sql_query<types::pmc_event>(
            conn,
            fmt::format("SELECT * FROM rocpd_pmc_event WHERE guid='{}' AND event_id={} AND "
                        "sample_id IS NULL",
                        process.guid,
                        event_id));
    };

    auto pmc_info      = std::unordered_map<uint64_t, types::pmc_info>{};
    auto read_pmc_info = [&conn, &process, &pmc_info](uint64_t pmc_id) -> const types::pmc_info* {
        if(pmc_info.count(pmc_id) > 0) return &pmc_info.at(pmc_id);

        auto _pmc_info_query = fmt::format(
            "SELECT * FROM rocpd_info_pmc WHERE id={} AND guid='{}'", pmc_id, process.guid);
        auto _data = rocpd::read_sql_query<types::pmc_info>(conn, _pmc_info_query);

        if(_data.empty())
        {
            ROCP_WARNING << fmt::format("SQL Query \"{}\" returned no results", _pmc_info_query);
            return nullptr;
        }

        ROCP_WARNING_IF(_data.size() > 1)
            << fmt::format("SQL Query \"{}\" returned {} results (expected one result)",
                           _pmc_info_query,
                           _data.size());

        pmc_info[pmc_id] = _data.at(0);

        return &pmc_info.at(pmc_id);
    };

    auto read_region_args = [&conn, &process, &ocfg](uint64_t region_id) {
        if(!ocfg.annotate_args) return std::vector<types::region_arg>{};

        return rocpd::read_sql_query<types::region_arg>(
            conn,
            fmt::format(
                "SELECT * FROM region_args WHERE guid='{}' AND id={}", process.guid, region_id));
    };

    {
        for(auto ditr : memory_copy_gen)
            for(const auto& itr : memory_copy_gen.get(ditr))
            {
                auto stream_id = rocprofiler_stream_id_t{.handle = itr.stream_id};
                agent_stream_ids.emplace(stream_id);
                if(ocfg.group_by_queue)
                {
                    agent_thread_ids[itr.dst_agent_abs_index].emplace(itr.tid);
                }
            }
    }

    for(auto ditr : hip_events_gen)
        for(const auto& itr : hip_events_gen.get(ditr))
        {
            agent_stream_ids.emplace(rocprofiler_stream_id_t{.handle = itr.stream_id});
        }

    for(auto ditr : memory_allocation_gen)
        for(const auto& itr : memory_allocation_gen.get(ditr))
        {
            agent_thread_ids_alloc[itr.agent_abs_index].emplace(itr.tid);
        }

    {
        for(auto ditr : kernel_dispatch_gen)
            for(const auto& itr : kernel_dispatch_gen.get(ditr))
            {
                auto stream_id = rocprofiler_stream_id_t{.handle = itr.stream_id};
                auto queue_id  = rocprofiler_queue_id_t{.handle = itr.queue_id};
                agent_stream_ids.emplace(stream_id);
                if(ocfg.group_by_queue)
                {
                    agent_queue_ids[itr.agent_abs_index].emplace(queue_id);
                }
            }
    }

    uint64_t nthrn = 0;
    for(auto ditr : thread_gen)
        for(const auto& itr : thread_gen.get(ditr))
        {
            auto is_main_thread = (static_cast<uint64_t>(itr.tid) == this_pid);
            auto _idx           = (is_main_thread) ? 0 : ++nthrn;
            thread_indexes.emplace(itr.tid, _idx);
            auto _track = ::perfetto::Track{static_cast<uint64_t>(itr.tid), this_pid_track};
            auto _desc  = _track.Serialize();
            if(is_main_thread)
                _desc.set_name(fmt::format("{}", ::basename(command_line.front().c_str())));
            else
                _desc.set_name(fmt::format("THREAD {}", _idx));
            _desc.mutable_thread()->set_pid(this_pid);
            _desc.mutable_thread()->set_tid(itr.tid);
            if(is_main_thread)
                _desc.mutable_thread()->set_thread_name(
                    fmt::format("{}", ::basename(command_line.front().c_str())));
            else
                _desc.mutable_thread()->set_thread_name(fmt::format("THREAD {}", _idx));
            ::perfetto::TrackEvent::SetTrackDescriptor(_track, _desc);

            thread_tracks.emplace(itr.tid, _track);
        }

    for(const auto& [abs_index, thread_ids] : agent_thread_ids)
    {
        const auto _agent = agent_data.at(abs_index).first;

        for(auto titr : thread_ids)
        {
            auto _namess = std::stringstream{};
            _namess << "COPY to AGENT [" << _agent.logical_node_id << "] THREAD ["
                    << thread_indexes.at(titr) << "] ";

            if(_agent.type == "CPU")
                _namess << "(CPU)";
            else if(_agent.type == "GPU")
                _namess << "(GPU)";
            else if(_agent.type == "NIC")
                _namess << "(NIC)";
            else
                _namess << "(UNK)";

            auto _track = ::perfetto::Track{get_hash_id(_namess.str()), this_pid_track};
            auto _desc  = _track.Serialize();
            _desc.set_name(_namess.str());

            perfetto::TrackEvent::SetTrackDescriptor(_track, _desc);

            agent_thread_tracks[abs_index].emplace(titr, _track);
        }
    }

    for(const auto& [abs_index, queue_ids] : agent_queue_ids)
    {
        uint32_t   nqueue           = 0;
        const auto _agent           = agent_data.at(abs_index).first;
        auto       agent_index_info = agent_data.at(abs_index).second;

        for(auto qitr : queue_ids)
        {
            auto _namess = std::stringstream{};

            _namess << "COMPUTE " << agent_index_info.label << " [" << agent_index_info.index
                    << "] QUEUE [" << nqueue++ << "] ";
            _namess << agent_index_info.type;

            auto _track = ::perfetto::Track{get_hash_id(_namess.str()), this_pid_track};
            auto _desc  = _track.Serialize();
            _desc.set_name(_namess.str());

            ::perfetto::TrackEvent::SetTrackDescriptor(_track, _desc);

            agent_queue_tracks[abs_index].emplace(qitr, _track);
        }
    }

    for(const auto& sitr : agent_stream_ids)
    {
        const auto stream_id = sitr.handle;

        auto _name = fmt::format("STREAM [{}]", stream_id);

        auto _track = ::perfetto::Track{get_hash_id(_name), this_pid_track};
        auto _desc  = _track.Serialize();
        _desc.set_name(_name);

        ::perfetto::TrackEvent::SetTrackDescriptor(_track, _desc);

        stream_tracks.emplace(sitr, _track);
    }

    // Fetch counter values
    auto counter_id_value = std::map<uint32_t, double>{};
    auto counter_id_name  = std::map<uint32_t, std::string>{};
    for(auto ditr : counter_collection_gen)
        for(const auto& record : counter_collection_gen.get(ditr))
        {
            // Accumulate counters based on ID
            counter_id_value[record.counter_id] += record.value;
            counter_id_name[record.counter_id] = std::string{record.counter_name};
        }

    // trace events
    {
        auto get_category_string = [](std::string_view _category) {
            static auto buffer_names  = sdk::get_buffer_tracing_names();
            auto        _category_idx = ROCPROFILER_BUFFER_TRACING_NONE;
            for(const auto& citr : buffer_names)
            {
                if(_category == citr.name) _category_idx = citr.value;
            }
            return sdk::get_perfetto_category(_category_idx);
        };

        for(auto ditr : region_gen)
        {
            for(auto itr : region_gen.get(ditr))
            {
                auto& track      = thread_tracks.at(itr.tid);
                auto  _name      = itr.name;
                auto  _operation = itr.name;

                if(itr.has_extdata())
                {
                    auto _extdata = itr.get_extdata();
                    if(_extdata.message && !_extdata.message->empty())
                        _name = _extdata.message.value();
                    if(_extdata.operation && !_extdata.operation->empty())
                        _operation = _extdata.operation.value();
                }

                auto _pmc_events = read_pmc_events(itr.event_id);
                auto _event      = (ocfg.annotate_kfd) ? read_event(itr.event_id) : types::event{};
                auto _args       = read_region_args(itr.id);

                auto _category = ::perfetto::DynamicCategory{get_category_string(itr.category)};
                TRACE_EVENT_BEGIN(
                    _category,
                    perfetto_session.get_static_event_name(_name),
                    track,
                    itr.start,
                    ::perfetto::Flow::Global(itr.stack_id ^ uuid_pid),
                    "begin_ns",
                    itr.start,
                    "end_ns",
                    itr.end,
                    "delta_ns",
                    (itr.end - itr.start),
                    "tid",
                    itr.tid,
                    "kind",
                    itr.category,
                    "operation",
                    _operation,
                    "corr_id",
                    itr.stack_id,
                    "ancestor_id",
                    itr.parent_stack_id,
                    [&](::perfetto::EventContext ctx) {
                        for(const auto& pevt : _pmc_events)
                        {
                            if(const auto* pinfo = read_pmc_info(pevt.pmc_id); pinfo)
                            {
                                rocprofiler::sdk::add_perfetto_annotation(
                                    ctx, pinfo->name, pevt.value);
                            }
                        }

                        if(_event.has_extdata())
                        {
                            auto _extdata = _event.get_extdata();
                            if(_extdata.kfd)
                            {
                                auto ar = ::cereal::PerfettoAnnotationOutputArchive{ctx};

                                std::visit(
                                    [&ar](const auto& record) {
                                        namespace common = ::rocprofiler::common;
                                        using record_type =
                                            common::mpl::unqualified_type_t<decltype(record)>;

                                        if constexpr(!std::is_same<record_type,
                                                                   std::monostate>::value)
                                        {
                                            cereal::save(ar, record);
                                        }

                                        // some older compilers will complain 'record' is unused
                                        // if the record_type is std::monostate
                                        common::consume_args(record);
                                    },
                                    _extdata.kfd.value().record);
                            }
                        }

                        for(const auto& a : _args)
                        {
                            rocprofiler::sdk::add_perfetto_annotation(ctx, a.name, a.value);
                        }
                    });

                TRACE_EVENT_END(_category, track, itr.end);

                tracing_session->FlushBlocking();
            }
        }

        for(auto ditr : sample_gen)
        {
            for(auto itr : sample_gen.get(ditr))
            {
                auto& track      = thread_tracks.at(itr.tid);
                auto  _name      = itr.name;
                auto  _operation = itr.name;

                if(itr.has_extdata())
                {
                    auto _extdata = itr.get_extdata();
                    if(_extdata.message && !_extdata.message->empty())
                        _name = _extdata.message.value();
                    if(_extdata.operation && !_extdata.operation->empty())
                        _operation = _extdata.operation.value();
                }

                auto _category = ::perfetto::DynamicCategory{get_category_string(itr.category)};
                TRACE_EVENT_INSTANT(_category,
                                    perfetto_session.get_static_event_name(_name),
                                    track,
                                    itr.timestamp,
                                    ::perfetto::Flow::Global(itr.stack_id ^ uuid_pid),
                                    "begin_ns",
                                    itr.timestamp,
                                    "end_ns",
                                    itr.timestamp,
                                    "delta_ns",
                                    0,
                                    "tid",
                                    itr.tid,
                                    "kind",
                                    itr.category,
                                    "operation",
                                    _operation,
                                    "corr_id",
                                    itr.stack_id,
                                    "ancestor_id",
                                    itr.parent_stack_id,
                                    [&](::perfetto::EventContext ctx) { (void) ctx; });

                tracing_session->FlushBlocking();
            }
        }

        for(auto ditr : memory_copy_gen)
        {
            for(auto itr : memory_copy_gen.get(ditr))
            {
                ::perfetto::Track* _track = nullptr;
                if(ocfg.group_by_queue)
                {
                    _track = &agent_thread_tracks.at(itr.dst_agent_abs_index).at(itr.tid);
                }
                else
                {
                    auto stream_id = rocprofiler_stream_id_t{.handle = itr.stream_id};
                    _track         = &stream_tracks.at(stream_id);
                }

                auto src_agent_index = agent_data.at(itr.src_agent_abs_index).second;
                auto dst_agent_index = agent_data.at(itr.dst_agent_abs_index).second;
                TRACE_EVENT_BEGIN(sdk::perfetto_category<sdk::category::memory_copy>::name,
                                  perfetto_session.get_static_event_name(itr.name),
                                  *_track,
                                  itr.start,
                                  ::perfetto::Flow::Global(itr.stack_id ^ uuid_pid),
                                  "begin_ns",
                                  itr.start,
                                  "end_ns",
                                  itr.end,
                                  "delta_ns",
                                  (itr.end - itr.start),
                                  "kind",
                                  itr.category,
                                  "operation",
                                  itr.name,
                                  "src_agent",
                                  src_agent_index.as_string("-"),
                                  "dst_agent",
                                  dst_agent_index.as_string("-"),
                                  "copy_bytes",
                                  itr.size,
                                  "corr_id",
                                  itr.stack_id,
                                  "tid",
                                  itr.tid,
                                  "stream_id",
                                  itr.stream_id,
                                  [&](::perfetto::EventContext ctx) {
                                      rocprofiler::sdk::add_perfetto_annotation(
                                          ctx, "graph_exec_id", itr.graph_exec_id);
                                      rocprofiler::sdk::add_perfetto_annotation(
                                          ctx, "graph_node_id", itr.graph_node_id);
                                  });
                TRACE_EVENT_END(
                    sdk::perfetto_category<sdk::category::memory_copy>::name, *_track, itr.end);
            }
            tracing_session->FlushBlocking();
        }

        for(auto ditr : hip_events_gen)
        {
            for(auto itr : hip_events_gen.get(ditr))
            {
                auto  stream_id = rocprofiler_stream_id_t{.handle = itr.stream_id};
                auto& _track    = stream_tracks.at(stream_id);

                TRACE_EVENT_BEGIN(sdk::perfetto_category<sdk::category::hip_event>::name,
                                  perfetto_session.get_static_event_name(itr.name),
                                  _track,
                                  itr.start,
                                  ::perfetto::Flow::Global(itr.stack_id ^ uuid_pid),
                                  "begin_ns",
                                  itr.start,
                                  "end_ns",
                                  itr.end,
                                  "delta_ns",
                                  (itr.end - itr.start),
                                  "hip_event_handle",
                                  itr.hip_event_handle,
                                  "source_queue_id",
                                  itr.source_queue_id);
                TRACE_EVENT_END(
                    sdk::perfetto_category<sdk::category::hip_event>::name, _track, itr.end);
            }
            tracing_session->FlushBlocking();
        }

        for(auto ditr : graph_launch_gen)
        {
            for(auto itr : graph_launch_gen.get(ditr))
            {
                auto& track = thread_tracks.at(itr.tid);
                // use "[...]" syntax for name to convey this is a metadata region
                TRACE_EVENT_BEGIN(sdk::perfetto_category<sdk::category::hip_api>::name,
                                  ::perfetto::StaticString{"[Graph Execution]"},
                                  track,
                                  itr.start,
                                  ::perfetto::Flow::Global(itr.stack_id ^ uuid_pid),
                                  "begin_ns",
                                  itr.start,
                                  "end_ns",
                                  itr.end,
                                  "delta_ns",
                                  (itr.end - itr.start),
                                  "tid",
                                  itr.tid,
                                  "kind",
                                  "HIP_GRAPH",
                                  "operation",
                                  "hipGraphLaunch",
                                  "corr_id",
                                  itr.stack_id,
                                  "ancestor_id",
                                  itr.parent_stack_id,
                                  "graph_exec_id",
                                  itr.graph_exec_id,
                                  "kernel_dispatch_count",
                                  itr.kernel_dispatch_count);
                TRACE_EVENT_END(
                    sdk::perfetto_category<sdk::category::hip_api>::name, track, itr.end);
            }
            tracing_session->FlushBlocking();
        }

        for(auto ditr : kernel_dispatch_gen)
        {
            auto gen = kernel_dispatch_gen.get(ditr);

            // Temporary fix until timestamp issues are resolved:
            // Kernel dispatches executing on the same agent/queue/stream may have overlapping
            // timestamps due to firmware reporting inaccuracies. Perfetto requires non-overlapping
            // time slices on the same track for proper visualization.
            // In the initial fix, the timestamps were set halfway between the ending timestamp and
            // starting timestamp of overlapping kernel dispatches. In cases when one slice was
            // completely overlapped by another one, this halfway point could fall before the
            // beginning of the first slice or after the ending of the second one, making the
            // duration of the slice negative. In the new fix, the halfway point is placed between
            // the midpoints of the two overlapping slices.
            {
                struct kernel_dispatch_group_index
                {
                    uint64_t agent_absolute_index = 0;
                    uint64_t stream_id            = 0;
                    uint64_t queue_id             = 0;

                    bool operator<(const kernel_dispatch_group_index& other) const
                    {
                        if(agent_absolute_index != other.agent_absolute_index)
                            return agent_absolute_index < other.agent_absolute_index;

                        if(queue_id != other.queue_id) return queue_id < other.queue_id;

                        return stream_id < other.stream_id;
                    }
                };

                struct kernel_dispatch_data
                {
                    std::vector<types::kernel_dispatch>::iterator sample;
                    rocprofiler_timestamp_t                       timestamp;
                };

                std::map<kernel_dispatch_group_index, std::vector<kernel_dispatch_data>>
                    kernel_groups;

                // The visualization problem only happens for overlapping dispatches on the same
                // agent/queue/stream. Separate all dispatches into groups based on their execution
                // context.
                for(auto it = begin(gen); it != end(gen); ++it)
                {
                    kernel_dispatch_group_index group_index;
                    group_index.agent_absolute_index = it->agent_abs_index;
                    if(ocfg.group_by_queue)
                        group_index.queue_id = it->queue_id;
                    else
                        group_index.stream_id = it->stream_id;

                    // Define each dispatch by the middle timestamp to keep their relative order
                    // correct.
                    kernel_groups[group_index].push_back({it, (it->start + it->end) / 2});
                }

                for(auto& kernel_group : kernel_groups)
                {
                    // Sort dispatches within the group by timestamp to ensure proper temporal
                    // ordering.
                    auto& group_data = kernel_group.second;
                    std::sort(begin(group_data),
                              end(group_data),
                              [&](const kernel_dispatch_data& a, const kernel_dispatch_data& b) {
                                  return a.timestamp < b.timestamp;
                              });

                    // Adjust end and start timestamps of consecutive dispatches to remove overlaps.
                    for(auto sample_it = group_data.begin(); sample_it != group_data.end() - 1;
                        ++sample_it)
                    {
                        auto next_sample_it = std::next(sample_it);

                        auto current_it = sample_it->sample;
                        auto next_it    = next_sample_it->sample;

                        // Skip overlap handling if there is no overlap
                        if(next_it->start >= current_it->end) continue;

                        auto current_midpoint = sample_it->timestamp;
                        auto next_midpoint    = next_sample_it->timestamp;

                        auto current_mid_to_end_duration = current_it->end - current_midpoint;
                        auto next_start_to_mid_duration  = next_midpoint - next_it->start;
                        auto total_span =
                            current_mid_to_end_duration +
                            next_start_to_mid_duration;  // Total duration to redistribute
                        auto max_span =
                            next_midpoint - current_midpoint;  // Available space between midpoints

                        // Preserve the proportions of each dispatch within the overlapped region to
                        // minimize the timing error.
                        double scale_factor =
                            (total_span > 0) ? static_cast<double>(max_span) / total_span : 0.0;

                        auto new_current_end =
                            current_midpoint + static_cast<rocprofiler_timestamp_t>(
                                                   current_mid_to_end_duration * scale_factor);

                        auto new_next_start =
                            next_midpoint - static_cast<rocprofiler_timestamp_t>(
                                                next_start_to_mid_duration * scale_factor);

                        // Report changed timestamps to ROCP INFO
                        ROCP_INFO << fmt::format(
                            "Kernel ending timestamp changed from {} ns to {} ns "
                            "following kernel starting timestamp changed from {} ns to {} ns "
                            "due to firmware timestamp error.",
                            current_it->end,
                            new_current_end,
                            next_it->start,
                            new_next_start);

                        current_it->end = new_current_end;
                        next_it->start  = new_next_start;

                        // The modified start may have pushed next_sample_it's effective
                        // midpoint rightward. Update the stored sort key and stably
                        // reinsert the element so subsequent iterations see the correct
                        // temporal order, including cases where it must move behind
                        // multiple later slices.
                        next_sample_it->timestamp = (new_next_start + next_it->end) / 2;
                        auto insert_it            = std::upper_bound(
                            std::next(next_sample_it),
                            group_data.end(),
                            next_sample_it->timestamp,
                            [](rocprofiler_timestamp_t lhs, const kernel_dispatch_data& rhs) {
                                return lhs < rhs.timestamp;
                            });
                        if(insert_it != std::next(next_sample_it))
                        {
                            std::rotate(next_sample_it, std::next(next_sample_it), insert_it);
                        }
                    }
                }
            }

            for(auto& current : gen)
            {
                ::perfetto::Track* _track    = nullptr;
                auto               agent_id  = current.agent_abs_index;
                auto               queue_id  = rocprofiler_queue_id_t{.handle = current.queue_id};
                auto               stream_id = rocprofiler_stream_id_t{.handle = current.stream_id};
                if(ocfg.group_by_queue)
                {
                    _track = &agent_queue_tracks.at(agent_id).at(queue_id);
                }
                else
                {
                    _track = &stream_tracks.at(stream_id);
                }

                auto agent_index = agent_data.at(current.agent_abs_index).second;
                auto _name =
                    (ocfg.kernel_rename && !current.region.empty()) ? current.region : current.name;
                auto _pipe_id = (current.pipe_id == ROCPROFILER_KERNEL_DISPATCH_PIPE_ID_NONE)
                                    ? std::nullopt
                                    : current.pipe_id;
                TRACE_EVENT_BEGIN(sdk::perfetto_category<sdk::category::kernel_dispatch>::name,
                                  perfetto_session.get_static_event_name(_name),
                                  *_track,
                                  current.start,
                                  ::perfetto::Flow::Global(current.stack_id ^ uuid_pid),
                                  "begin_ns",
                                  current.start,
                                  "end_ns",
                                  current.end,
                                  "delta_ns",
                                  (current.end - current.start),
                                  "kind",
                                  current.category,
                                  "agent",
                                  agent_index.as_string("-"),
                                  "corr_id",
                                  current.stack_id,
                                  "queue",
                                  current.queue_id,
                                  "tid",
                                  current.tid,
                                  "kernel_id",
                                  current.kernel_id,
                                  "Scratch_Size",
                                  current.scratch_size,
                                  "LDS_Block_Size",
                                  current.lds_size,
                                  "workgroup_size",
                                  to_string(current.workgroup_size),
                                  "grid_size",
                                  to_string(current.grid_size),
                                  "stream_id",
                                  current.stream_id,
                                  [&](::perfetto::EventContext ctx) {
                                      rocprofiler::sdk::add_perfetto_annotation(
                                          ctx, "graph_exec_id", current.graph_exec_id);
                                      rocprofiler::sdk::add_perfetto_annotation(
                                          ctx, "graph_node_id", current.graph_node_id);
                                      rocprofiler::sdk::add_perfetto_annotation(
                                          ctx, "pipe_id", _pipe_id);

                                      for(auto& [counter_id, counter_value] : counter_id_value)
                                      {
                                          rocprofiler::sdk::add_perfetto_annotation(
                                              ctx, counter_id_name.at(counter_id), counter_value);
                                      }
                                  });
                TRACE_EVENT_END(sdk::perfetto_category<sdk::category::kernel_dispatch>::name,
                                *_track,
                                current.end);
            }
            tracing_session->FlushBlocking();
        }
    }

    // counter tracks
    {
        // memory copy counter track
        auto mem_cpy_endpoints = std::map<uint64_t, std::map<rocprofiler_timestamp_t, uint64_t>>{};
        auto mem_cpy_extremes  = std::pair<uint64_t, uint64_t>{std::numeric_limits<uint64_t>::max(),
                                                              std::numeric_limits<uint64_t>::min()};
        auto constexpr timestamp_buffer = 1000;
        for(auto ditr : memory_copy_gen)
        {
            for(const auto& itr : memory_copy_gen.get(ditr))
            {
                uint64_t _mean_timestamp = itr.start + (0.5 * (itr.end - itr.start));

                mem_cpy_endpoints[itr.dst_agent_abs_index].emplace(itr.start - timestamp_buffer, 0);
                mem_cpy_endpoints[itr.dst_agent_abs_index].emplace(itr.start, 0);
                mem_cpy_endpoints[itr.dst_agent_abs_index].emplace(_mean_timestamp, 0);
                mem_cpy_endpoints[itr.dst_agent_abs_index].emplace(itr.end, 0);
                mem_cpy_endpoints[itr.dst_agent_abs_index].emplace(itr.end + timestamp_buffer, 0);

                mem_cpy_extremes = std::make_pair(std::min(mem_cpy_extremes.first, itr.start),
                                                  std::max(mem_cpy_extremes.second, itr.end));
            }
        }

        for(auto ditr : memory_copy_gen)
        {
            for(const auto& itr : memory_copy_gen.get(ditr))
            {
                auto mbeg = mem_cpy_endpoints.at(itr.dst_agent_abs_index).lower_bound(itr.start);
                auto mend = mem_cpy_endpoints.at(itr.dst_agent_abs_index).upper_bound(itr.end);

                LOG_IF(FATAL, mbeg == mend)
                    << "Missing range for timestamp [" << itr.start << ", " << itr.end << "]";

                for(auto mitr = mbeg; mitr != mend; ++mitr)
                    mitr->second += itr.size;
            }
        }

        constexpr auto bytes_multiplier         = 1024;
        constexpr auto extremes_endpoint_buffer = 5000;

        auto mem_cpy_tracks    = std::unordered_map<uint64_t, ::perfetto::CounterTrack>{};
        auto mem_cpy_cnt_names = std::vector<std::string>{};
        mem_cpy_cnt_names.reserve(mem_cpy_endpoints.size());

        for(auto& [abs_index, ts_map] : mem_cpy_endpoints)
        {
            mem_cpy_endpoints[abs_index].emplace(mem_cpy_extremes.first - extremes_endpoint_buffer,
                                                 0);
            mem_cpy_endpoints[abs_index].emplace(mem_cpy_extremes.second + extremes_endpoint_buffer,
                                                 0);

            auto       _track_name      = std::stringstream{};
            const auto _agent           = agent_data.at(abs_index).first;
            auto       agent_index_info = agent_data.at(abs_index).second;
            _track_name << "COPY BYTES to " << agent_index_info.label << " ["
                        << agent_index_info.index << "] (" << agent_index_info.type << ")";

            constexpr auto _unit = ::perfetto::CounterTrack::Unit::UNIT_SIZE_BYTES;
            auto&          _name = mem_cpy_cnt_names.emplace_back(_track_name.str());
            mem_cpy_tracks.emplace(abs_index,
                                   ::perfetto::CounterTrack{_name.c_str(), this_pid_track}
                                       .set_unit(_unit)
                                       .set_unit_multiplier(bytes_multiplier)
                                       .set_is_incremental(false));
        }

        for(auto& mitr : mem_cpy_endpoints)
        {
            for(auto itr : mitr.second)
            {
                TRACE_COUNTER(sdk::perfetto_category<sdk::category::memory_copy>::name,
                              mem_cpy_tracks.at(mitr.first),
                              itr.first,
                              itr.second / bytes_multiplier);
            }
            tracing_session->FlushBlocking();
        }

        // memory allocation counter track
        struct free_memory_information
        {
            rocprofiler_timestamp_t start_timestamp = 0;
            rocprofiler_timestamp_t end_timestamp   = 0;
            rocprofiler_address_t   address         = {.handle = 0};
            rocprofiler_queue_id_t  queue           = {.handle = 0};
        };

        struct memory_information
        {
            uint64_t               alloc_size  = {0};
            rocprofiler_address_t  address     = {.handle = 0};
            rocprofiler_queue_id_t queue       = {.handle = 0};
            bool                   is_alloc_op = {false};
        };

        auto mem_alloc_endpoints =
            std::unordered_map<uint64_t, std::map<rocprofiler_timestamp_t, memory_information>>{};
        auto mem_alloc_extremes = std::pair<uint64_t, uint64_t>{
            std::numeric_limits<uint64_t>::max(), std::numeric_limits<uint64_t>::min()};
        auto address_to_agent_and_size =
            std::unordered_map<rocprofiler_address_t, rocprofiler::agent::index_and_size>{};
        auto queue_to_agent_and_size =
            std::unordered_map<rocprofiler_queue_id_t, rocprofiler::agent::index_and_size>{};
        auto free_mem_info = std::vector<free_memory_information>{};

        // Load memory allocation endpoints
        for(auto ditr : memory_allocation_gen)
        {
            for(const auto& itr : memory_allocation_gen.get(ditr))
            {
                if(itr.type == "ALLOC")
                {
                    LOG_IF(FATAL, itr.agent_name.empty())
                        << "Missing agent id for memory allocation trace";

                    if(itr.level == "REAL")
                    {
                        mem_alloc_endpoints[itr.agent_abs_index].emplace(
                            itr.start,
                            memory_information{itr.size,
                                               rocprofiler_address_t{.handle = itr.address},
                                               rocprofiler_queue_id_t{.handle = itr.queue_id},
                                               true});
                        mem_alloc_endpoints[itr.agent_abs_index].emplace(
                            itr.end,
                            memory_information{itr.size,
                                               rocprofiler_address_t{.handle = itr.address},
                                               rocprofiler_queue_id_t{.handle = itr.queue_id},
                                               true});

                        address_to_agent_and_size.emplace(
                            rocprofiler_address_t{.handle = itr.address},
                            rocprofiler::agent::index_and_size{itr.agent_abs_index, itr.size});
                    }
                    // Scratch memory operations are indexed by queue id as agent
                    // id is not available
                    else if(itr.level == "SCRATCH")
                    {
                        queue_to_agent_and_size.emplace(
                            rocprofiler_queue_id_t{.handle = itr.queue_id},
                            rocprofiler::agent::index_and_size{itr.agent_abs_index, itr.size});
                    }
                }
                else if(itr.type == "FREE")
                {
                    // Store free memory operations in separate vector to pair with agent
                    // and allocation size in following loop
                    if(itr.level == "REAL")
                    {
                        free_mem_info.push_back(free_memory_information{
                            itr.start,
                            itr.end,
                            rocprofiler_address_t{.handle = itr.address},
                            rocprofiler_queue_id_t{.handle = itr.queue_id}});
                    }
                }
                else
                {
                    ROCP_CI_LOG(WARNING) << "unhandled memory allocation type " << itr.type;
                }
            }
        }

        // Add free memory operations to the endpoint map
        for(const auto& itr : free_mem_info)
        {
            if(address_to_agent_and_size.count(itr.address) == 0)
            {
                if(itr.address.handle == 0)
                {
                    // Freeing null pointers is expected behavior and is occurs in HSA functions
                    // like hipStreamDestroy
                    ROCP_INFO << "null pointer freed due to HSA operation";
                }
                else
                {
                    // Following should not occur
                    ROCP_INFO << "Unpaired free operation occurred";
                }
                continue;
            }
            auto [agent_abs_index, size] = address_to_agent_and_size[itr.address];
            mem_alloc_endpoints[agent_abs_index].emplace(
                itr.start_timestamp, memory_information{size, itr.address, itr.queue, false});
            mem_alloc_endpoints[agent_abs_index].emplace(
                itr.end_timestamp, memory_information{size, itr.address, itr.queue, false});
        }
        // Create running sum of allocated memory
        for(auto& [_, endpoint_map] : mem_alloc_endpoints)
        {
            if(!endpoint_map.empty())
            {
                auto earliest_agent_timestamp = endpoint_map.begin()->first;
                auto latest_agent_timestamp   = (--endpoint_map.end())->first;
                mem_alloc_extremes =
                    std::make_pair(std::min(mem_alloc_extremes.first, earliest_agent_timestamp),
                                   std::max(mem_alloc_extremes.second, latest_agent_timestamp));
            }
            if(endpoint_map.size() <= 1)
            {
                continue;
            }

            auto prev = endpoint_map.begin();
            auto itr  = std::next(prev);
            for(; itr != endpoint_map.end(); ++itr, ++prev)
            {
                // If address or allocation type are different, add or subtract from running sum
                if(prev->second.address != itr->second.address ||
                   prev->second.is_alloc_op != itr->second.is_alloc_op)
                {
                    if(itr->second.is_alloc_op)
                    {
                        itr->second.alloc_size += prev->second.alloc_size;
                    }
                    else if(prev->second.alloc_size >= itr->second.alloc_size)
                    {
                        itr->second.alloc_size = prev->second.alloc_size - itr->second.alloc_size;
                    }
                }
                else
                {
                    itr->second.alloc_size = prev->second.alloc_size;
                }
            }
        }

        auto mem_alloc_tracks    = std::unordered_map<uint64_t, ::perfetto::CounterTrack>{};
        auto mem_alloc_cnt_names = std::vector<std::string>{};
        mem_alloc_cnt_names.reserve(mem_alloc_endpoints.size());

        for(auto& [abs_index, ts_map] : mem_alloc_endpoints)
        {
            mem_alloc_endpoints[abs_index].emplace(
                mem_alloc_extremes.first - extremes_endpoint_buffer,
                memory_information{0, {0}, {0}, false});
            mem_alloc_endpoints[abs_index].emplace(
                mem_alloc_extremes.second + extremes_endpoint_buffer,
                memory_information{0, {0}, {0}, false});

            auto _track_name = std::stringstream{};

            if(agent_data.find(abs_index) != agent_data.end())
            {
                const auto _agent           = agent_data.at(abs_index).first;
                auto       agent_index_info = agent_data.at(abs_index).second;
                _track_name << "ALLOCATE BYTES on " << agent_index_info.label << " ["
                            << agent_index_info.index << "] (" << agent_index_info.type << ")";
            }
            else
            {
                _track_name << "FREE BYTES";
            }

            constexpr auto _unit = ::perfetto::CounterTrack::Unit::UNIT_SIZE_BYTES;
            auto&          _name = mem_alloc_cnt_names.emplace_back(_track_name.str());
            mem_alloc_tracks.emplace(abs_index,
                                     ::perfetto::CounterTrack{_name.c_str(), this_pid_track}
                                         .set_unit(_unit)
                                         .set_unit_multiplier(bytes_multiplier)
                                         .set_is_incremental(false));
        }

        for(auto& alloc_itr : mem_alloc_endpoints)
        {
            for(auto itr : alloc_itr.second)
            {
                TRACE_COUNTER(sdk::perfetto_category<sdk::category::memory_allocation>::name,
                              mem_alloc_tracks.at(alloc_itr.first),
                              itr.first,
                              itr.second.alloc_size / bytes_multiplier);
                tracing_session->FlushBlocking();
            }
        }

        // scratch memory counter track
        auto scratch_mem_endpoints =
            std::unordered_map<uint64_t, std::map<rocprofiler_timestamp_t, uint64_t>>{};

        // Load scratch memory usage endpoints
        for(const auto& ditr : scratch_memory_gen)
            for(const auto& itr : scratch_memory_gen.get(ditr))
            {
                auto agent_abs_index = itr.agent_abs_index;
                if(itr.operation == "FREE")
                {
                    auto [agent_index, size] =
                        queue_to_agent_and_size[rocprofiler_queue_id_t{.handle = itr.queue_id}];
                    agent_abs_index = agent_index;
                }

                // Track start and end timestamps for this scratch memory record
                scratch_mem_endpoints[agent_abs_index].emplace(itr.start, 0);
                scratch_mem_endpoints[agent_abs_index].emplace(itr.end, 0);
            }

        // Load values at each endpoint
        for(const auto& ditr : scratch_memory_gen)
            for(const auto& itr : scratch_memory_gen.get(ditr))
            {
                if(itr.operation == "ALLOC")
                {
                    auto agent_abs_index = itr.agent_abs_index;

                    // For each timestamp in the range of this record including intervening
                    // deallocations write in allocation size
                    auto begin = scratch_mem_endpoints.at(agent_abs_index).lower_bound(itr.start);
                    auto end   = scratch_mem_endpoints.at(agent_abs_index).upper_bound(itr.end);

                    for(auto mitr = begin; mitr != end; ++mitr)
                    {
                        mitr->second = itr.size;
                    }
                }
            }

        // Create counter tracks for visualization
        auto scratch_mem_tracks = std::unordered_map<uint64_t, ::perfetto::CounterTrack>{};
        auto scratch_mem_names  = std::vector<std::string>{};
        scratch_mem_names.reserve(scratch_mem_endpoints.size());

        for(auto& [abs_index, ts_map] : scratch_mem_endpoints)
        {
            // Add buffer timestamps for better visualization
            if(!ts_map.empty())
            {
                auto       _track_name      = std::stringstream{};
                const auto _agent           = agent_data.at(abs_index).first;
                auto       agent_index_info = agent_data.at(abs_index).second;

                _track_name << "SCRATCH MEMORY on " << agent_index_info.label << " ["
                            << agent_index_info.index << "] (" << agent_index_info.type << ")";

                constexpr auto _unit = ::perfetto::CounterTrack::Unit::UNIT_SIZE_BYTES;
                auto&          _name = scratch_mem_names.emplace_back(_track_name.str());
                scratch_mem_tracks.emplace(abs_index,
                                           ::perfetto::CounterTrack{_name.c_str(), this_pid_track}
                                               .set_unit(_unit)
                                               .set_unit_multiplier(bytes_multiplier)
                                               .set_is_incremental(false));
            }
        }

        // Write counter values to perfetto trace
        for(const auto& mitr : scratch_mem_endpoints)
        {
            if(scratch_mem_tracks.count(mitr.first) > 0)
            {
                for(const auto& itr : mitr.second)
                {
                    TRACE_COUNTER(sdk::perfetto_category<sdk::category::scratch_memory>::name,
                                  scratch_mem_tracks.at(mitr.first),
                                  itr.first,
                                  itr.second / bytes_multiplier);
                    tracing_session->FlushBlocking();
                }
            }
        }
    }

    // Create counter tracks per agent
    {
        auto counters_endpoints =
            std::unordered_map<uint64_t,
                               std::unordered_map<uint32_t, std::map<uint64_t, uint64_t>>>{};

        auto counters_extremes = std::pair<uint64_t, uint64_t>{
            std::numeric_limits<uint64_t>::max(), std::numeric_limits<uint64_t>::min()};

        auto constexpr timestamp_buffer = 1000;

        for(auto ditr : counter_collection_gen)
            for(const auto& record : counter_collection_gen.get(ditr))
            {
                // const auto& info = record.;

                const auto& start_timestamp = record.start;
                const auto& end_timestamp   = record.end;

                uint64_t _mean_timestamp =
                    start_timestamp + (0.5 * (end_timestamp - start_timestamp));

                for(auto& [counter_id, counter_value] : counter_id_value)
                {
                    counters_endpoints[record.agent_abs_index][counter_id].emplace(
                        start_timestamp - timestamp_buffer, 0);
                    counters_endpoints[record.agent_abs_index][counter_id].emplace(start_timestamp,
                                                                                   counter_value);
                    counters_endpoints[record.agent_abs_index][counter_id].emplace(_mean_timestamp,
                                                                                   counter_value);
                    counters_endpoints[record.agent_abs_index][counter_id].emplace(end_timestamp,
                                                                                   0);
                    counters_endpoints[record.agent_abs_index][counter_id].emplace(
                        end_timestamp + timestamp_buffer, 0);
                }

                counters_extremes = std::make_pair(std::min(counters_extremes.first, record.start),
                                                   std::max(counters_extremes.second, record.end));
            }

        auto counter_tracks =
            std::unordered_map<uint64_t, std::map<std::string, ::perfetto::CounterTrack>>{};

        constexpr auto extremes_endpoint_buffer = 5000;

        for(auto ditr : counter_collection_gen)
        {
            for(const auto& record : counter_collection_gen.get(ditr))
            {
                // const auto& info = record.dispatch_data.dispatch_info;
                // const auto& sym  = tool_metadata.get_kernel_symbol(info.kernel_id);

                // CHECK(sym != nullptr);

                auto name = record.kernel_name;

                for(auto& [counter_id, counter_value] : counter_id_value)
                {
                    counters_endpoints[record.agent_id][counter_id].emplace(
                        counters_extremes.first - extremes_endpoint_buffer, 0);
                    counters_endpoints[record.agent_id][counter_id].emplace(
                        counters_extremes.second + extremes_endpoint_buffer, 0);

                    const auto _agent           = agent_data.at(record.agent_abs_index).first;
                    auto       agent_index_info = agent_data.at(record.agent_abs_index).second;
                    auto       track_name_ss    = std::stringstream{};
                    track_name_ss << agent_index_info.label << " [" << agent_index_info.index
                                  << "] "
                                  << "PMC " << record.counter_name;

                    auto track_name = track_name_ss.str();

                    counter_tracks[record.agent_abs_index].emplace(
                        track_name, ::perfetto::CounterTrack{track_name.c_str(), this_pid_track});
                    auto& endpoints = counters_endpoints[record.agent_id][counter_id];
                    for(auto& counter_itr : endpoints)
                    {
                        TRACE_COUNTER(
                            sdk::perfetto_category<sdk::category::counter_collection>::name,
                            counter_tracks[record.agent_abs_index].at(track_name),
                            counter_itr.first,
                            counter_itr.second);
                    }
                }
            }
            tracing_session->FlushBlocking();
        }
    }

    write_sqtt_tracks(perfetto_session, process.guid, this_pid_track, [&](uint64_t node) {
        return agent_data.at(node).second.as_string();
    });

    ::perfetto::TrackEvent::Flush();
    tracing_session->FlushBlocking();
}
}  // namespace output
}  // namespace rocpd
