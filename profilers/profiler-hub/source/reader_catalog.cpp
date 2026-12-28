// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "reader_catalog.hpp"
#include "common/debug.hpp"

#include <algorithm>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace profiler_hub
{

void
reader_catalog_t::build_all(data_storage::schema_v3::read_statements& stmts)
{
    build_string_list(stmts);
    build_nodes(stmts);
    build_processes(stmts);
    build_threads(stmts);

    build_agents(stmts);
    build_tracks(stmts);
    build_stream_hardware_links(stmts);
    build_code_objects(stmts);
    build_kernel_symbols(stmts);
    build_streams(stmts);
    build_queues(stmts);
    build_pmc_infos(stmts);
}

void
reader_catalog_t::build_string_list(data_storage::schema_v3::read_statements& stmts)
{
    const auto& statement   = stmts.string_statement();
    auto        string_list = statement().to_vector();

    strings_by_id.reserve(string_list.size());
    for(auto& string : string_list)
    {
        strings_by_id.emplace(string.id, std::move(string.value));
    }
}

void
reader_catalog_t::build_nodes(data_storage::schema_v3::read_statements& stmts)
{
    const auto& statement      = stmts.node_info_statement();
    const auto  node_info_list = statement().to_vector();

    nodes.reserve(node_info_list.size());
    for(const auto& node_info : node_info_list)
    {
        auto node_info_ptr           = std::make_shared<reader_types::node_info_t>();
        node_info_ptr->node_id       = node_info.node_id;
        node_info_ptr->hash          = node_info.hash;
        node_info_ptr->machine_id    = node_info.machine_id;
        node_info_ptr->system_name   = node_info.system_name;
        node_info_ptr->hostname      = node_info.hostname;
        node_info_ptr->release       = node_info.release;
        node_info_ptr->version       = node_info.version;
        node_info_ptr->hardware_name = node_info.hardware_name;
        node_info_ptr->domain_name   = node_info.domain_name;

        nodes.push_back(node_info_ptr);
        nodes_by_id.emplace(node_info.node_id, node_info_ptr);
    }
}

void
reader_catalog_t::build_processes(data_storage::schema_v3::read_statements& stmts)
{
    const auto& statement         = stmts.process_info_statement();
    const auto  process_info_list = statement().to_vector();

    processes.reserve(process_info_list.size());
    for(const auto& process_info : process_info_list)
    {
        auto process_info_ptr         = std::make_shared<reader_types::process_info_t>();
        process_info_ptr->id          = process_info.id;
        process_info_ptr->ppid        = process_info.ppid;
        process_info_ptr->pid         = process_info.pid;
        process_info_ptr->init        = process_info.init;
        process_info_ptr->fini        = process_info.fini;
        process_info_ptr->start       = process_info.start;
        process_info_ptr->end         = process_info.end;
        process_info_ptr->command     = process_info.command.value_or("");
        process_info_ptr->environment = process_info.environment;
        process_info_ptr->extdata     = process_info.extdata;

        const auto node_it = nodes_by_id.find(process_info.nid);
        if(node_it != nodes_by_id.end() && node_it->second)
        {
            process_info_ptr->node_info = node_it->second;
        }

        processes.push_back(process_info_ptr);
        processes_by_id.emplace(process_info.id, process_info_ptr);
    }
}

void
reader_catalog_t::build_threads(data_storage::schema_v3::read_statements& stmts)
{
    const auto& statement        = stmts.thread_info_statement();
    const auto  thread_info_list = statement().to_vector();

    threads.reserve(thread_info_list.size());
    for(const auto& thread_info : thread_info_list)
    {
        auto thread_info_ptr = std::make_shared<reader_types::thread_info_t>();
        thread_info_ptr->id  = thread_info.id;
        thread_info_ptr->parent_process_id = thread_info.ppid;
        thread_info_ptr->thread_id         = thread_info.tid;
        thread_info_ptr->name              = thread_info.name.value_or("");
        thread_info_ptr->start             = thread_info.start;
        thread_info_ptr->end               = thread_info.end;
        thread_info_ptr->extdata           = thread_info.extdata;

        const auto node_it = nodes_by_id.find(thread_info.nid);
        if(node_it != nodes_by_id.end() && node_it->second)
        {
            thread_info_ptr->node_info = node_it->second;
        }

        const auto process_it = processes_by_id.find(thread_info.pid);
        if(process_it != processes_by_id.end() && process_it->second)
        {
            thread_info_ptr->process_info = process_it->second;
        }

        threads.push_back(thread_info_ptr);
        threads_by_id.emplace(thread_info.id, thread_info_ptr);
    }
}

void
reader_catalog_t::build_agents(data_storage::schema_v3::read_statements& stmts)
{
    const auto& statement       = stmts.agent_info_statement();
    const auto  agent_info_list = statement().to_vector();

    agents.reserve(agent_info_list.size());
    for(const auto& agent_info : agent_info_list)
    {
        if(!agent_info.type.has_value() || !agent_info.type_index.has_value())
        {
            LOG_ERROR("Corrupted database detected. Agent type or type index is not "
                      "available for agent info with id: {}",
                      agent_info.id);
            continue;
        }

        auto agent_info_ptr            = std::make_shared<reader_types::agent_info_t>();
        agent_info_ptr->id             = agent_info.id;
        agent_info_ptr->agent_type     = agent_info.type.value();
        agent_info_ptr->type_index     = agent_info.type_index.value();
        agent_info_ptr->absolute_index = agent_info.absolute_index;
        agent_info_ptr->logical_index  = agent_info.logical_index;
        agent_info_ptr->uuid           = agent_info.uuid;
        agent_info_ptr->name           = agent_info.name.value_or("");
        agent_info_ptr->model_name     = agent_info.model_name.value_or("");
        agent_info_ptr->vendor_name    = agent_info.vendor_name.value_or("");
        agent_info_ptr->product_name   = agent_info.product_name.value_or("");
        agent_info_ptr->user_name      = agent_info.user_name.value_or("");
        agent_info_ptr->extdata        = agent_info.extdata;

        auto node_it = nodes_by_id.find(agent_info.nid);
        if(node_it != nodes_by_id.end() && node_it->second)
        {
            agent_info_ptr->node_info = node_it->second;
        }

        auto process_it = processes_by_id.find(agent_info.pid);
        if(process_it != processes_by_id.end() && process_it->second)
        {
            agent_info_ptr->process_info = process_it->second;
        }

        agents.push_back(agent_info_ptr);
        agents_by_id.emplace(agent_info.id, agent_info_ptr);
    }
}

void
reader_catalog_t::link_owner(reader_types::track_info_t& track,
                             size_t                      nid,
                             std::optional<size_t>       pid,
                             std::optional<size_t>       tid) const
{
    if(const auto node_it = nodes_by_id.find(nid); node_it != nodes_by_id.end())
    {
        track.node_info = node_it->second;
    }
    if(pid.has_value())
    {
        if(const auto process_it = processes_by_id.find(pid.value());
           process_it != processes_by_id.end())
        {
            track.process_info = process_it->second;
        }
    }
    if(tid.has_value())
    {
        if(const auto thread_it = threads_by_id.find(tid.value());
           thread_it != threads_by_id.end())
        {
            track.thread_info = thread_it->second;
        }
    }
}

void
reader_catalog_t::build_tracks(data_storage::schema_v3::read_statements& stmts)
{
    // No rocpd_track dependency: "thread" and "pmc_agent" tracks are derived
    // directly from grouped queries over the raw event tables, same as the
    // 4 optiq-parity category tracks below -- a track only exists if a
    // GROUP BY over real event data produces it, so no zero-event "ghost"
    // tracks are ever created (matches optiq's own discovery philosophy;
    // see rocprofvis_db_profile.cpp's CallBackAddTrack/CallBackLoadTrack,
    // fed by GROUP BY ... COUNT(*) queries).
    const auto thread_track_counts = discover_thread_tracks(stmts);

    // No real db id backs these thread tracks any more; get_events_for_track()
    // still binds a 4th "db_id" parameter for its (now-moot) sample-linked
    // UNION branch, so bind a value that can never collide with a real one.
    constexpr size_t no_db_id = std::numeric_limits<size_t>::max();

    size_t next_id = 0;

    tracks.reserve(thread_track_counts.size());
    for(const auto& [topo, stats] : thread_track_counts)
    {
        auto track_info_ptr         = std::make_shared<reader_types::track_info_t>();
        track_info_ptr->id          = next_id++;
        track_info_ptr->name        = fmt::format("Thread {}", topo.tid);
        track_info_ptr->event_count = stats.count;
        if(stats.has_range)
        {
            track_info_ptr->start_ts = stats.min_start;
            track_info_ptr->end_ts   = stats.max_end;
        }

        link_owner(*track_info_ptr, topo.nid, topo.pid, topo.tid);

        tracks.push_back(track_info_ptr);
        db_id_by_track.emplace(track_info_ptr, no_db_id);
        topology_by_track.emplace(track_info_ptr, topo);
        track_by_topology.emplace(topo, track_info_ptr);
    }

    // "Sample" sub-tracks: duration events explicitly tagged with a real
    // rocpd_sample.track_id, one track per tagged db track id. Registered
    // into topology_by_track with a topology that can never match a real
    // row (own_track_where's UNION branch requires S.track_id IS NULL), and
    // into db_id_by_track with the REAL sample track id, so
    // get_events_for_track()'s existing S.track_id = ? branch serves it --
    // no read-path code changes needed beyond that.
    constexpr topology_key_t no_topology{ no_db_id, no_db_id, no_db_id };

    for(const auto& [sample_track_id, stats] : discover_thread_sample_tracks(stmts))
    {
        auto track_info_ptr         = std::make_shared<reader_types::track_info_t>();
        track_info_ptr->id          = next_id++;
        track_info_ptr->name        = fmt::format("Thread {}", stats.tid);
        track_info_ptr->category    = reader_types::track_kind_t::thread_sample;
        track_info_ptr->event_count = stats.count;
        if(stats.has_range)
        {
            track_info_ptr->start_ts = stats.min_start;
            track_info_ptr->end_ts   = stats.max_end;
        }

        link_owner(*track_info_ptr, stats.nid, stats.pid, stats.thread_row_id);

        tracks.push_back(track_info_ptr);
        db_id_by_track.emplace(track_info_ptr, sample_track_id);
        topology_by_track.emplace(track_info_ptr, no_topology);
        sample_track_by_db_id.emplace(sample_track_id, track_info_ptr);
    }

    // Counter tracks, one row per (nid, agent, counter). Sample, kernel, and
    // memory activity are separate tracks because their tables do not share
    // rows.
    auto add_counter_tracks = [&](const auto&                statement,
                                  reader_types::track_kind_t kind) {
        for(const auto& row : statement().to_vector())
        {
            auto track_ptr         = std::make_shared<reader_types::track_info_t>();
            track_ptr->id          = next_id++;
            track_ptr->name        = row.name;
            track_ptr->category    = kind;
            track_ptr->agent_id    = row.agent_id;
            track_ptr->pmc_id      = row.pmc_id;
            track_ptr->event_count = row.count;
            if(row.min_start.has_value())
            {
                track_ptr->start_ts = row.min_start.value();
            }
            if(row.max_end.has_value())
            {
                track_ptr->end_ts = row.max_end.value();
            }
            if(row.min_value.has_value() && row.max_value.has_value())
            {
                track_ptr->value_range =
                    reader_types::value_range_t{ row.min_value.value(),
                                                 row.max_value.value() };
            }

            link_owner(*track_ptr, row.nid, row.pid);
            tracks.push_back(track_ptr);
        }
    };
    add_counter_tracks(stmts.pmc_track_statement(),
                       reader_types::track_kind_t::pmc_agent);
    add_counter_tracks(stmts.pmc_kernel_track_statement(),
                       reader_types::track_kind_t::pmc_kernel);
    add_memory_activity_tracks(stmts, next_id);

    add_category_tracks(stmts, next_id);
}

void
reader_catalog_t::add_memory_activity_tracks(
    data_storage::schema_v3::read_statements& stmts,
    size_t&                                   next_synthetic_id)
{
    // Cumulative allocated bytes, one track per node and agent. A free takes
    // its agent, size, and missing level from the newest still-open allocation
    // at the same node and address. Nothing is written back to the database.
    struct open_alloc_t
    {
        size_t      agent_id{};
        uint64_t    byte_size{};
        std::string level;
    };
    struct open_address_key_t
    {
        size_t   nid{};
        uint64_t address{};

        bool operator==(const open_address_key_t& other) const
        {
            return nid == other.nid && address == other.address;
        }
    };
    struct open_address_key_hash_t
    {
        size_t operator()(const open_address_key_t& key) const
        {
            size_t hash = std::hash<size_t>{}(key.nid);
            hash ^= std::hash<uint64_t>{}(key.address) + 0x9e3779b9 + (hash << 6) +
                    (hash >> 2);
            return hash;
        }
    };
    struct activity_group
    {
        size_t                nid{};
        size_t                agent_id{};
        std::optional<size_t> pid;
        std::string           name;
        uint64_t              pmc_id{};
        uint64_t              total{ 0 };
        uint64_t              min_ts{ std::numeric_limits<uint64_t>::max() };
        uint64_t              max_ts{ 0 };
        double                min_value{ 0 };
        double                max_value{ 0 };
        bool                  has_value{ false };
        std::vector<memory_activity_point_t> points;
    };

    uint64_t next_pmc_id = 1;
    for(const auto& track : tracks)
    {
        if(track && track->pmc_id >= next_pmc_id)
        {
            next_pmc_id = static_cast<uint64_t>(track->pmc_id) + 1;
        }
    }

    std::unordered_map<open_address_key_t,
                       std::vector<open_alloc_t>,
                       open_address_key_hash_t>
                                                        open_by_address;
    std::map<std::pair<size_t, size_t>, activity_group> groups;

    for(const auto& row : stmts.memory_allocation_statement()().to_vector())
    {
        const bool  is_free   = row.type.has_value() && row.type.value() == "FREE";
        const bool  is_alloc  = row.type.has_value() && row.type.value() == "ALLOC";
        bool        has_agent = row.agent_id.has_value();
        size_t      agent     = row.agent_id.value_or(0);
        uint64_t    bytes     = row.byte_size.value_or(0);
        std::string level     = row.level.value_or("");
        if(is_free && row.address.has_value())
        {
            const open_address_key_t address_key{ row.nid, row.address.value() };
            const auto               found = open_by_address.find(address_key);
            if(found != open_by_address.end() && !found->second.empty())
            {
                const open_alloc_t& matched = found->second.back();
                agent                       = matched.agent_id;
                bytes                       = matched.byte_size;
                has_agent                   = true;
                if(level.empty()) level = matched.level;
                found->second.pop_back();
                if(found->second.empty()) open_by_address.erase(found);
            }
        }
        if(!has_agent) continue;

        const auto      key      = std::make_pair(row.nid, agent);
        auto            inserted = groups.emplace(key, activity_group{});
        activity_group& group    = inserted.first->second;
        if(inserted.second)
        {
            group.nid      = row.nid;
            group.agent_id = agent;
            group.pid      = row.pid;
            group.pmc_id   = next_pmc_id++;
            group.name     = level.empty() ? "MEMORY" : level + " MEMORY";
        }
        if(is_alloc)
        {
            group.total += bytes;
        }
        else if(is_free)
        {
            group.total = bytes > group.total ? 0 : group.total - bytes;
        }

        memory_activity_point_t point;
        point.id     = row.id;
        point.start  = row.start;
        point.end    = row.end;
        point.value  = static_cast<double>(group.total);
        group.min_ts = std::min(group.min_ts, point.start);
        group.max_ts = std::max(group.max_ts, point.end);
        if(!group.has_value)
        {
            group.min_value = point.value;
            group.max_value = point.value;
            group.has_value = true;
        }
        else
        {
            group.min_value = std::min(group.min_value, point.value);
            group.max_value = std::max(group.max_value, point.value);
        }
        group.points.push_back(point);

        if(is_alloc && row.address.has_value())
        {
            open_by_address[open_address_key_t{ row.nid, row.address.value() }].push_back(
                open_alloc_t{ agent, bytes, level });
        }
    }

    for(auto& entry : groups)
    {
        activity_group& group = entry.second;
        if(group.points.empty()) continue;
        std::sort(
            group.points.begin(),
            group.points.end(),
            [](const memory_activity_point_t& left,
               const memory_activity_point_t& right) { return left.id < right.id; });

        auto track_ptr         = std::make_shared<reader_types::track_info_t>();
        track_ptr->id          = next_synthetic_id++;
        track_ptr->name        = group.name;
        track_ptr->category    = reader_types::track_kind_t::pmc_memory;
        track_ptr->agent_id    = group.agent_id;
        track_ptr->pmc_id      = static_cast<size_t>(group.pmc_id);
        track_ptr->event_count = group.points.size();
        track_ptr->start_ts    = static_cast<size_t>(group.min_ts);
        track_ptr->end_ts      = static_cast<size_t>(group.max_ts);
        track_ptr->value_range =
            reader_types::value_range_t{ group.min_value, group.max_value };
        link_owner(*track_ptr, group.nid, group.pid);
        tracks.push_back(track_ptr);

        if(!m_memory_activity_has_ids)
        {
            m_memory_activity_first_id = group.points.front().id;
            m_memory_activity_last_id  = group.points.front().id;
            m_memory_activity_has_ids  = true;
        }
        for(const memory_activity_point_t& point : group.points)
        {
            m_memory_activity_first_id = std::min(m_memory_activity_first_id, point.id);
            m_memory_activity_last_id  = std::max(m_memory_activity_last_id, point.id);
        }
        m_memory_activity.emplace(track_ptr->id, std::move(group.points));
    }
}

const std::vector<memory_activity_point_t>*
reader_catalog_t::memory_activity_points(size_t track_id) const
{
    const auto found = m_memory_activity.find(track_id);
    if(found == m_memory_activity.end()) return nullptr;
    return &found->second;
}

bool
reader_catalog_t::memory_activity_id_span(uint64_t& first_id, uint64_t& last_id) const
{
    if(!m_memory_activity_has_ids) return false;
    first_id = m_memory_activity_first_id;
    last_id  = m_memory_activity_last_id;
    return true;
}

void
reader_catalog_t::add_memory_activity_track(reader_types::track_info_ptr_t       track,
                                            std::vector<memory_activity_point_t> points)
{
    if(!track || points.empty()) return;
    if(!m_memory_activity_has_ids)
    {
        m_memory_activity_first_id = points.front().id;
        m_memory_activity_last_id  = points.front().id;
        m_memory_activity_has_ids  = true;
    }
    for(const memory_activity_point_t& point : points)
    {
        m_memory_activity_first_id = std::min(m_memory_activity_first_id, point.id);
        m_memory_activity_last_id  = std::max(m_memory_activity_last_id, point.id);
    }
    m_memory_activity.emplace(track->id, std::move(points));
    tracks.push_back(std::move(track));
}

void
reader_catalog_t::publish_memory_activity_pmc_infos()
{
    uint64_t                   next_id = 1;
    std::unordered_set<size_t> used_ids;
    used_ids.reserve(pmc_infos.size());
    for(const reader_types::pmc_info_ptr_t& info : pmc_infos)
    {
        if(!info) continue;
        used_ids.insert(info->id);
        if(info->id >= next_id) next_id = static_cast<uint64_t>(info->id) + 1;
    }
    for(const reader_types::track_info_ptr_t& track : tracks)
    {
        if(!track || track->category == reader_types::track_kind_t::pmc_memory) continue;
        if(track->pmc_id >= next_id) next_id = static_cast<uint64_t>(track->pmc_id) + 1;
    }

    for(const reader_types::track_info_ptr_t& track : tracks)
    {
        if(!track || track->category != reader_types::track_kind_t::pmc_memory) continue;
        if(track->pmc_id == 0 || used_ids.count(track->pmc_id) != 0)
        {
            track->pmc_id = static_cast<size_t>(next_id++);
        }
        used_ids.insert(track->pmc_id);

        auto info              = std::make_shared<reader_types::pmc_info_t>();
        info->id               = track->pmc_id;
        info->name             = track->name;
        info->symbol           = track->name;
        info->description      = track->name;
        info->long_description = track->name;
        info->target_arch      = "GPU";
        info->units            = "bytes";
        info->event_code       = 0;
        info->instance_id      = 0;
        info->is_constant      = 0;
        info->is_derived       = 0;
        info->extdata          = "{}";
        info->node_info        = track->node_info;
        info->process_info     = track->process_info;
        const auto agent       = agents_by_id.find(track->agent_id);
        if(agent != agents_by_id.end()) info->agent_info = agent->second;
        pmc_infos.push_back(std::move(info));
    }
}

void
reader_catalog_t::add_category_tracks(data_storage::schema_v3::read_statements& stmts,
                                      size_t& next_synthetic_id)
{
    auto add_agent_queue_track = [&](reader_types::track_kind_t kind,
                                     std::string                name,
                                     size_t                     nid,
                                     std::optional<size_t>      pid,
                                     size_t                     agent_id,
                                     size_t                     queue_id,
                                     size_t                     count,
                                     size_t                     start_ts,
                                     size_t                     end_ts) {
        auto track_ptr         = std::make_shared<reader_types::track_info_t>();
        track_ptr->id          = next_synthetic_id++;
        track_ptr->category    = kind;
        track_ptr->name        = std::move(name);
        track_ptr->agent_id    = agent_id;
        track_ptr->queue_id    = queue_id;
        track_ptr->event_count = count;
        track_ptr->start_ts    = start_ts;
        track_ptr->end_ts      = end_ts;

        link_owner(*track_ptr, nid, pid);

        tracks.push_back(track_ptr);
        agent_queue_track_by_key.emplace(
            agent_queue_track_key_t{ kind, nid, agent_id, queue_id }, track_ptr);
    };

    auto add_stream_track = [&](reader_types::track_kind_t kind,
                                std::string                name,
                                size_t                     nid,
                                size_t                     pid,
                                size_t                     stream_id,
                                size_t                     count,
                                size_t                     start_ts,
                                size_t                     end_ts) {
        auto track_ptr         = std::make_shared<reader_types::track_info_t>();
        track_ptr->id          = next_synthetic_id++;
        track_ptr->category    = kind;
        track_ptr->name        = std::move(name);
        track_ptr->stream_id   = stream_id;
        track_ptr->db_pid      = pid;
        track_ptr->event_count = count;
        track_ptr->start_ts    = start_ts;
        track_ptr->end_ts      = end_ts;

        link_owner(*track_ptr, nid, pid);

        tracks.push_back(track_ptr);
        stream_track_by_key.emplace(stream_track_key_t{ nid, pid, stream_id }, track_ptr);
    };

    const auto& category_statements = stmts.track_category_statements();

    auto add_agent_queue_tracks =
        [&](reader_types::track_kind_t kind, std::string_view label, const auto& rows) {
            for(const auto& row : rows)
            {
                // A NULL id is read as 0, so the NULL group and the 0 group
                // share this key. Fold the later group into the track already
                // created for it.
                const agent_queue_track_key_t key{
                    kind, row.nid, row.agent_id, row.queue_id
                };
                if(const auto existing = agent_queue_track_by_key.find(key);
                   existing != agent_queue_track_by_key.end() && existing->second)
                {
                    auto& track = *existing->second;
                    track.event_count += row.count;
                    if(row.min_start.has_value() &&
                       (track.start_ts == 0 || row.min_start.value() < track.start_ts))
                    {
                        track.start_ts = row.min_start.value();
                    }
                    if(row.max_end.has_value() && row.max_end.value() > track.end_ts)
                    {
                        track.end_ts = row.max_end.value();
                    }
                    continue;
                }

                add_agent_queue_track(
                    kind,
                    fmt::format("{} [{}] Queue {}", label, row.agent_id, row.queue_id),
                    row.nid,
                    row.pid,
                    row.agent_id,
                    row.queue_id,
                    row.count,
                    row.min_start.value_or(0),
                    row.max_end.value_or(0));
            }
        };

    add_agent_queue_tracks(reader_types::track_kind_t::kernel_dispatch_agent_queue,
                           "Kernel Dispatch",
                           category_statements.kernel_dispatch_agent_queue().to_vector());
    add_agent_queue_tracks(reader_types::track_kind_t::memory_allocate_agent_queue,
                           "Memory Allocate",
                           category_statements.memory_allocate_agent_queue().to_vector());
    add_agent_queue_tracks(reader_types::track_kind_t::memory_copy_agent_queue,
                           "Memory Copy",
                           category_statements.memory_copy_agent_queue().to_vector());
    add_agent_queue_tracks(reader_types::track_kind_t::hip_event_agent_queue,
                           "Hip Event",
                           category_statements.hip_event_agent_queue().to_vector());

    std::map<std::tuple<size_t, size_t, size_t>, track_range_stats_t> stream_stats;
    auto accumulate_stream = [&](const auto& rows) {
        for(const auto& row : rows)
        {
            auto& stats = stream_stats[{ row.nid, row.pid, row.stream_id }];
            stats.count += row.count;
            stats.merge(row.min_start, row.max_end);
        }
    };
    accumulate_stream(category_statements.kernel_dispatch_stream().to_vector());
    accumulate_stream(category_statements.memory_allocate_stream().to_vector());
    accumulate_stream(category_statements.memory_copy_stream().to_vector());
    accumulate_stream(category_statements.hip_event_stream().to_vector());

    for(const auto& [key, stats] : stream_stats)
    {
        const auto& [nid, pid, stream_id] = key;
        add_stream_track(reader_types::track_kind_t::stream,
                         fmt::format("Stream {}", stream_id),
                         nid,
                         pid,
                         stream_id,
                         stats.count,
                         stats.has_range ? stats.min_start : 0,
                         stats.has_range ? stats.max_end : 0);
    }
}

namespace
{

bool
is_agent_queue_track(reader_types::track_kind_t category)
{
    using reader_types::track_kind_t;
    switch(category)
    {
        case track_kind_t::kernel_dispatch_agent_queue:
        case track_kind_t::memory_allocate_agent_queue:
        case track_kind_t::memory_copy_agent_queue:
        case track_kind_t::hip_event_agent_queue: return true;
        case track_kind_t::thread:
        case track_kind_t::thread_sample:
        case track_kind_t::pmc_agent:
        case track_kind_t::pmc_kernel:
        case track_kind_t::pmc_memory:
        case track_kind_t::stream: break;
    }
    return false;
}

}  // namespace

void
reader_catalog_t::build_stream_hardware_links(
    data_storage::schema_v3::read_statements& stmts)
{
    std::unordered_map<stream_track_key_t,
                       reader_types::track_info_ptr_t,
                       stream_track_key_hash_t>
        stream_tracks;
    std::unordered_map<agent_queue_track_key_t,
                       reader_types::track_info_ptr_t,
                       agent_queue_track_key_hash_t>
        hardware_tracks;

    for(const auto& track : tracks)
    {
        if(!track || !track->node_info) continue;

        if(track->category == reader_types::track_kind_t::stream)
        {
            stream_tracks.emplace(stream_track_key_t{ track->node_info->node_id,
                                                      track->db_pid,
                                                      track->stream_id },
                                  track);
            continue;
        }

        if(is_agent_queue_track(track->category))
        {
            hardware_tracks.emplace(agent_queue_track_key_t{ track->category,
                                                             track->node_info->node_id,
                                                             track->agent_id,
                                                             track->queue_id },
                                    track);
        }
    }

    const auto& category_statements = stmts.track_category_statements();
    auto        add_links = [&](reader_types::track_kind_t kind, const auto& rows) {
        for(const auto& row : rows)
        {
            reader_types::stream_hardware_link_t link;
            link.category  = kind;
            link.nid       = row.nid;
            link.pid       = row.pid;
            link.stream_id = row.stream_id;
            link.agent_id  = row.agent_id;
            link.queue_id  = row.queue_id;

            if(const auto stream_it = stream_tracks.find(
                   stream_track_key_t{ row.nid, row.pid, row.stream_id });
               stream_it != stream_tracks.end())
            {
                link.stream_track = stream_it->second;
            }

            if(const auto hardware_it = hardware_tracks.find(agent_queue_track_key_t{
                   kind, row.nid, row.agent_id.value_or(0), row.queue_id.value_or(0) });
               hardware_it != hardware_tracks.end())
            {
                link.hardware_track = hardware_it->second;
            }

            stream_hardware_links.push_back(std::move(link));
        }
    };

    add_links(reader_types::track_kind_t::kernel_dispatch_agent_queue,
              category_statements.kernel_dispatch_stream_hardware().to_vector());
    add_links(reader_types::track_kind_t::memory_allocate_agent_queue,
              category_statements.memory_allocate_stream_hardware().to_vector());
    add_links(reader_types::track_kind_t::memory_copy_agent_queue,
              category_statements.memory_copy_stream_hardware().to_vector());
    add_links(reader_types::track_kind_t::hip_event_agent_queue,
              category_statements.hip_event_stream_hardware().to_vector());
}

std::unordered_map<topology_key_t, track_range_stats_t, topology_key_hash_t>
reader_catalog_t::discover_thread_tracks(data_storage::schema_v3::read_statements& stmts)
{
    std::unordered_map<topology_key_t, track_range_stats_t, topology_key_hash_t>
        key_stats;

    auto accumulate = [&](const auto& statement) {
        for(const auto& row : statement().to_vector())
        {
            if(!row.tid.has_value()) continue;

            topology_key_t key{ .nid = row.nid,
                                .pid = row.pid.value_or(0),
                                .tid = row.tid.value() };
            auto&          stats = key_stats[key];
            stats.count += row.count;
            stats.merge(row.min_start, row.max_end);
        }
    };

    const auto& track_stmts = stmts.track_event_count_statements();
    accumulate(track_stmts.region);
    accumulate(track_stmts.kernel_dispatch);
    accumulate(track_stmts.memory_allocate);
    accumulate(track_stmts.memory_copy);

    return key_stats;
}

std::unordered_map<size_t, thread_sample_stats_t>
reader_catalog_t::discover_thread_sample_tracks(
    data_storage::schema_v3::read_statements& stmts)
{
    std::unordered_map<size_t, thread_sample_stats_t> track_stats;

    auto accumulate = [&](const auto& statement) {
        for(const auto& row : statement().to_vector())
        {
            // Event-table tid is rocpd_info_thread.id. The track name wants
            // the OS tid, which lives on the catalogued thread.
            const size_t thread_row_id = row.tid.value_or(0);
            auto&        stats         = track_stats[row.sample_track_id];
            stats.nid                  = row.nid;
            stats.pid                  = row.pid.value_or(0);
            stats.thread_row_id        = thread_row_id;
            stats.tid                  = thread_row_id;
            if(const auto thread_it = threads_by_id.find(thread_row_id);
               thread_it != threads_by_id.end() && thread_it->second)
            {
                stats.tid = thread_it->second->thread_id;
            }
            stats.count += row.count;
            stats.merge(row.min_start, row.max_end);
        }
    };

    const auto& sample_stmts = stmts.track_thread_sample_statements();
    accumulate(sample_stmts.region);
    accumulate(sample_stmts.kernel_dispatch);
    accumulate(sample_stmts.memory_allocate);
    accumulate(sample_stmts.memory_copy);

    return track_stats;
}

void
reader_catalog_t::build_kernel_symbols(data_storage::schema_v3::read_statements& stmts)
{
    const auto& statement               = stmts.kernel_symbol_info_statement();
    const auto  kernel_symbol_info_list = statement().to_vector();

    kernel_symbols.reserve(kernel_symbol_info_list.size());
    for(const auto& kernel_symbol_info : kernel_symbol_info_list)
    {
        auto kernel_symbol_info_ptr =
            std::make_shared<reader_types::kernel_symbol_info_t>();
        kernel_symbol_info_ptr->id   = kernel_symbol_info.id;
        kernel_symbol_info_ptr->name = kernel_symbol_info.kernel_name.value_or("");
        kernel_symbol_info_ptr->display_name =
            kernel_symbol_info.display_name.value_or("");
        kernel_symbol_info_ptr->kernel_object = kernel_symbol_info.kernel_object;
        kernel_symbol_info_ptr->kernarg_segment_size =
            kernel_symbol_info.kernarg_segment_size;
        kernel_symbol_info_ptr->kernarg_segment_alignment =
            kernel_symbol_info.kernarg_segment_alignment;
        kernel_symbol_info_ptr->group_segment_size =
            kernel_symbol_info.group_segment_size;
        kernel_symbol_info_ptr->private_segment_size =
            kernel_symbol_info.private_segment_size;
        kernel_symbol_info_ptr->sgpr_count       = kernel_symbol_info.sgpr_count;
        kernel_symbol_info_ptr->arch_vgpr_count  = kernel_symbol_info.arch_vgpr_count;
        kernel_symbol_info_ptr->accum_vgpr_count = kernel_symbol_info.accum_vgpr_count;
        kernel_symbol_info_ptr->extdata          = kernel_symbol_info.extdata;

        auto node_it = nodes_by_id.find(kernel_symbol_info.nid);
        if(node_it != nodes_by_id.end() && node_it->second)
        {
            kernel_symbol_info_ptr->node_info = node_it->second;
        }

        auto process_it = processes_by_id.find(kernel_symbol_info.pid);
        if(process_it != processes_by_id.end() && process_it->second)
        {
            kernel_symbol_info_ptr->process_info = process_it->second;
        }

        auto code_object_it = code_objects_by_id.find(kernel_symbol_info.code_object_id);
        if(code_object_it != code_objects_by_id.end() && code_object_it->second)
        {
            kernel_symbol_info_ptr->code_object_info = code_object_it->second;
        }

        kernel_symbols.push_back(kernel_symbol_info_ptr);
        kernel_symbols_by_id.emplace(kernel_symbol_info.id, kernel_symbol_info_ptr);
    }
}

void
reader_catalog_t::build_code_objects(data_storage::schema_v3::read_statements& stmts)
{
    const auto& statement             = stmts.code_object_info_statement();
    const auto  code_object_info_list = statement().to_vector();

    code_objects.reserve(code_object_info_list.size());
    for(const auto& code_object_info : code_object_info_list)
    {
        auto code_object_info_ptr = std::make_shared<reader_types::code_object_info_t>();
        code_object_info_ptr->id  = code_object_info.id;
        code_object_info_ptr->uri = code_object_info.uri.value_or("");
        code_object_info_ptr->load_base    = code_object_info.load_base;
        code_object_info_ptr->load_size    = code_object_info.load_size;
        code_object_info_ptr->load_delta   = code_object_info.load_delta;
        code_object_info_ptr->storage_type = code_object_info.storage_type.value_or("");
        code_object_info_ptr->extdata      = code_object_info.extdata;

        auto node_it = nodes_by_id.find(code_object_info.nid);
        if(node_it != nodes_by_id.end() && node_it->second)
        {
            code_object_info_ptr->node_info = node_it->second;
        }

        auto process_it = processes_by_id.find(code_object_info.pid);
        if(process_it != processes_by_id.end() && process_it->second)
        {
            code_object_info_ptr->process_info = process_it->second;
        }

        if(code_object_info.agent_id.has_value())
        {
            auto agent_it = agents_by_id.find(code_object_info.agent_id.value());
            if(agent_it != agents_by_id.end() && agent_it->second)
            {
                code_object_info_ptr->agent_info = agent_it->second;
            }
        }

        code_objects.push_back(code_object_info_ptr);
        code_objects_by_id.emplace(code_object_info.id, code_object_info_ptr);
    }
}

void
reader_catalog_t::build_streams(data_storage::schema_v3::read_statements& stmts)
{
    const auto& statement        = stmts.stream_info_statement();
    const auto  stream_info_list = statement().to_vector();

    streams.reserve(stream_info_list.size());
    for(const auto& stream_info : stream_info_list)
    {
        auto stream_info_ptr       = std::make_shared<reader_types::stream_info_t>();
        stream_info_ptr->stream_id = stream_info.id;
        stream_info_ptr->nid       = stream_info.nid;
        stream_info_ptr->pid       = stream_info.pid;
        stream_info_ptr->name      = stream_info.name.value_or("");
        stream_info_ptr->extdata   = stream_info.extdata;

        auto node_it = nodes_by_id.find(stream_info.nid);
        if(node_it != nodes_by_id.end() && node_it->second)
        {
            stream_info_ptr->node_info = node_it->second;
        }

        auto process_it = processes_by_id.find(stream_info.pid);
        if(process_it != processes_by_id.end() && process_it->second)
        {
            stream_info_ptr->process_info = process_it->second;
        }

        streams.push_back(stream_info_ptr);
    }
}

void
reader_catalog_t::build_queues(data_storage::schema_v3::read_statements& stmts)
{
    const auto& statement       = stmts.queue_info_statement();
    const auto  queue_info_list = statement().to_vector();

    queues.reserve(queue_info_list.size());
    for(const auto& queue_info : queue_info_list)
    {
        auto queue_info_ptr      = std::make_shared<reader_types::queue_info_t>();
        queue_info_ptr->queue_id = queue_info.id;
        queue_info_ptr->nid      = queue_info.nid;
        queue_info_ptr->pid      = queue_info.pid;
        queue_info_ptr->name     = queue_info.name.value_or("");
        queue_info_ptr->extdata  = queue_info.extdata;

        auto node_it = nodes_by_id.find(queue_info.nid);
        if(node_it != nodes_by_id.end() && node_it->second)
        {
            queue_info_ptr->node_info = node_it->second;
        }

        auto process_it = processes_by_id.find(queue_info.pid);
        if(process_it != processes_by_id.end() && process_it->second)
        {
            queue_info_ptr->process_info = process_it->second;
        }

        queues.push_back(queue_info_ptr);
    }
}

void
reader_catalog_t::build_pmc_infos(data_storage::schema_v3::read_statements& stmts)
{
    const auto& statement     = stmts.pmc_info_statement();
    const auto  pmc_info_list = statement().to_vector();

    pmc_infos.reserve(pmc_info_list.size());
    for(const auto& pmc_info : pmc_info_list)
    {
        auto pmc_info_ptr  = std::make_shared<reader_types::pmc_info_t>();
        pmc_info_ptr->id   = pmc_info.id;
        pmc_info_ptr->name = pmc_info.name;

        pmc_info_ptr->target_arch      = pmc_info.target_arch.value_or("");
        pmc_info_ptr->event_code       = pmc_info.event_code;
        pmc_info_ptr->instance_id      = pmc_info.instance_id;
        pmc_info_ptr->symbol           = pmc_info.symbol;
        pmc_info_ptr->description      = pmc_info.description.value_or("");
        pmc_info_ptr->long_description = pmc_info.long_description.value_or("");
        pmc_info_ptr->component        = pmc_info.component.value_or("");
        pmc_info_ptr->units            = pmc_info.units.value_or("");
        pmc_info_ptr->value_type       = pmc_info.value_type.value_or("");
        pmc_info_ptr->block            = pmc_info.block.value_or("");
        pmc_info_ptr->expression       = pmc_info.expression.value_or("");
        pmc_info_ptr->is_constant      = pmc_info.is_constant;
        pmc_info_ptr->is_derived       = pmc_info.is_derived;
        pmc_info_ptr->extdata          = pmc_info.extdata;

        auto node_it = nodes_by_id.find(pmc_info.nid);
        if(node_it != nodes_by_id.end() && node_it->second)
        {
            pmc_info_ptr->node_info = node_it->second;
        }

        auto process_it = processes_by_id.find(pmc_info.pid);
        if(process_it != processes_by_id.end() && process_it->second)
        {
            pmc_info_ptr->process_info = process_it->second;
        }

        if(pmc_info.agent_id.has_value())
        {
            auto agent_it = agents_by_id.find(pmc_info.agent_id.value());
            if(agent_it != agents_by_id.end() && agent_it->second)
            {
                pmc_info_ptr->agent_info = agent_it->second;
            }
        }

        pmc_infos.push_back(pmc_info_ptr);
    }
}

}  // namespace profiler_hub
