// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "core/trace_cache/perfetto_processor.hpp"
#include "common/units/data_size.hpp"
#include "core/agent_manager.hpp"
#include "core/categories.hpp"
#include "core/collection/counter_schema.hpp"
#include "core/common.hpp"
#include "core/common_types.hpp"
#include "core/config.hpp"
#include "core/demangler.hpp"
#include "core/node_info.hpp"
#include "core/perfetto/category_registry.hpp"
#include "core/perfetto/emitter.hpp"
#include "core/perfetto/engine.hpp"
#include "core/utility.hpp"
#include "library/pmc/readers/hipfile/sample.hpp"
#include "library/pmc/readers/hipfile/types.hpp"
#include "library/thread_info.hpp"
#include "rocprofiler-systems/categories.h"
#include "trace_cache/counter_records.hpp"
#include "trace_cache/metadata_registry.hpp"
#include "trace_cache/sample_type.hpp"

#include "logger/debug.hpp"
#include <charconv>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <functional>
#include <map>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <rocprofiler-sdk/buffer_tracing.h>
#include <rocprofiler-sdk/context.h>

using rocprofsys::common::units::bytes;
using rocprofsys::common::units::data_size_cast;
using rocprofsys::common::units::gigabytes;
using rocprofsys::common::units::kilobytes;
using rocprofsys::common::units::megabytes;

namespace rocprofsys::trace_cache
{

namespace
{
// Per-counter-category track table. Each <Tp> instantiation owns its own
// map of CounterTrack handles keyed by (numeric index, sub-index) so a
// caller writing TRACE_COUNTER for tag <Tp> can look up or lazily create
// the track without colliding with other tag types. Mutex-protected
// because emplace() mutates the underlying maps; at() is only safe while
// no concurrent emplace fires on the same _idx, and production call sites
// guard emplace under std::call_once before the first at().
template <typename Tp>
struct counter_track
{
    using category_type = Tp;
    using track_map_t   = std::map<std::uint32_t, std::vector<::perfetto::CounterTrack>>;
    using name_map_t = std::map<std::uint32_t, std::vector<std::unique_ptr<std::string>>>;
    using data_t     = std::pair<name_map_t, track_map_t>;

    static auto   init() { (void) get_data(); }
    static auto   exists(size_t _idx, std::int64_t _n = -1);
    static size_t size(size_t _idx);
    static auto emplace(size_t _idx, const std::string& _v, const char* _units = nullptr,
                        const char* _category = nullptr, std::int64_t _mult = 1,
                        bool _incr = false);

    static ::perfetto::CounterTrack at(size_t _idx, size_t _n)
    {
        std::lock_guard<std::mutex> const _lk{ get_mutex() };
        return get_data().second.at(_idx).at(_n);
    }

private:
    static data_t& get_data()
    {
        static auto _v = data_t{};
        return _v;
    }
    static std::mutex& get_mutex()
    {
        static std::mutex _m{};
        return _m;
    }
};

template <typename Tp>
auto
counter_track<Tp>::exists(size_t _idx, std::int64_t _n)
{
    std::lock_guard<std::mutex> const _lk{ get_mutex() };
    bool const                        _v = get_data().second.contains(_idx);
    if(_n < 0 || !_v)
    {
        return _v;
    }
    return static_cast<size_t>(_n) < get_data().second.at(_idx).size();
}

template <typename Tp>
size_t
counter_track<Tp>::size(size_t _idx)
{
    std::lock_guard<std::mutex> _lk{ get_mutex() };
    bool                        _v = get_data().second.contains(_idx);
    if(!_v)
    {
        return 0;
    }
    return get_data().second.at(_idx).size();
}

template <typename Tp>
auto
counter_track<Tp>::emplace(size_t _idx, const std::string& _v, const char* _units,
                           const char* _category, std::int64_t _mult, bool _incr)
{
    std::lock_guard<std::mutex> const _lk{ get_mutex() };
    auto&                             _name_data  = get_data().first[_idx];
    auto&                             _track_data = get_data().second[_idx];

    auto const  _index     = _track_data.size();
    auto&       _name      = _name_data.emplace_back(std::make_unique<std::string>(_v));
    const char* _name_cstr = _name->c_str();
    const char* _unit_name = nullptr;
    if(_units && strlen(_units) > 0)
    {
        auto& _unit_str = _name_data.emplace_back(std::make_unique<std::string>(_units));
        _unit_name      = _unit_str->c_str();
    }
    _track_data.emplace_back(
        ::perfetto::CounterTrack{ ::perfetto::DynamicString{ _name_cstr } }
            .set_unit_name(_unit_name)
            .set_category(_category)
            .set_unit_multiplier(_mult)
            .set_is_incremental(_incr));
    return _index;
}

constexpr const char* ROCM_COUNTER_UNIT = "Unit Count";

struct pmc_track_info
{
    const char*                        default_units;
    std::function<bool(std::uint64_t)> exists_fn;
    std::function<void(std::uint64_t, const std::string&, const std::string&)> emplace_fn;
    std::function<void(std::uint64_t, std::uint64_t, std::uint64_t, double)>   trace_fn;
};

struct annotation_entry
{
    std::string key;
    std::variant<std::string, std::uint64_t, std::int64_t, double, std::int32_t,
                 std::uint32_t>
        value;
};

void
annotate_perfetto(::perfetto::EventContext&            ctx,
                  const std::vector<annotation_entry>& annotations)
{
    for(const auto& ann : annotations)
    {
        std::visit(
            [&](auto&& val) {
                core::perfetto::add_perfetto_annotation(ctx, ann.key, val);
            },
            ann.value);
    }
}  // close annotate_perfetto

[[nodiscard]] std::optional<std::pair<std::uint32_t, std::uint32_t>>
parse_kfd_migration_node_pair(std::string_view args_str)
{
    std::string src_agent;
    std::string dst_agent;

    try
    {
        const auto args = process_arguments_string(args_str);
        for(const auto& arg : args)
        {
            if(arg.arg_name == "src_agent")
            {
                src_agent = arg.arg_value;
            }
            else if(arg.arg_name == "dst_agent")
            {
                dst_agent = arg.arg_value;
            }
        }
    } catch(const std::exception& e)
    {
        LOG_WARNING("Failed to parse KFD migration args: {}", e.what());
        return std::nullopt;
    }

    if(src_agent.empty() || dst_agent.empty())
    {
        return std::nullopt;
    }

    auto const parse_node_id = [](const std::string& value, std::uint32_t& out) {
        const auto* first = value.data();
        const auto* last  = value.data() + value.size();
        auto const  res   = std::from_chars(first, last, out);
        return res.ec == std::errc{} && res.ptr == last;
    };

    std::uint32_t src_node_id = 0;
    std::uint32_t dst_node_id = 0;
    if(!parse_node_id(src_agent, src_node_id) || !parse_node_id(dst_agent, dst_node_id))
    {
        return std::nullopt;
    }

    return std::pair{ src_node_id, dst_node_id };
}

[[nodiscard]] std::optional<std::uint32_t>
resolve_kfd_migration_gpu_bucket(
    std::string_view                                     args_str,
    const std::unordered_map<std::uint32_t, agent_type>& node_type_cache)
{
    auto ids = parse_kfd_migration_node_pair(args_str);
    if(!ids.has_value())
    {
        return std::nullopt;
    }

    const auto [src_node_id, dst_node_id] = *ids;
    const auto find_type = [&](std::uint32_t node_id) -> std::optional<agent_type> {
        auto const it = node_type_cache.find(node_id);
        if(it == node_type_cache.end())
        {
            return std::nullopt;
        }
        return it->second;
    };

    const auto src_type = find_type(src_node_id);
    const auto dst_type = find_type(dst_node_id);
    if(!src_type.has_value() || !dst_type.has_value())
    {
        return std::nullopt;
    }

    if(*src_type == agent_type::cpu && *dst_type == agent_type::gpu)
    {
        return dst_node_id;
    }
    if(*src_type == agent_type::gpu)
    {
        return src_node_id;
    }

    return std::nullopt;
}

template <typename CategoryT>
::perfetto::Track
get_track(core::perfetto::track_names_t& _track_uuids, CategoryT, const std::string& name,
          std::uint64_t hash_arg)
{
    auto _uuid = core::perfetto::get_perfetto_category_uuid<CategoryT>(hash_arg);

    const auto _parent = core::perfetto::get_active_process_track();
    if(_track_uuids.find(_uuid) == _track_uuids.end())
    {
        const auto _track = ::perfetto::Track(_uuid, _parent);
        auto       _desc  = _track.Serialize();

        _desc.set_name(name);
        ::perfetto::TrackEvent::SetTrackDescriptor(_track, _desc);

        _track_uuids.emplace(_uuid, name);
    }
    return ::perfetto::Track(_uuid, _parent);
}

using amd_smi_gfx_track             = counter_track<category::amd_smi_gfx_busy>;
using amd_smi_umc_track             = counter_track<category::amd_smi_umc_busy>;
using amd_smi_mm_track              = counter_track<category::amd_smi_mm_busy>;
using amd_smi_temp_track            = counter_track<category::amd_smi_temp>;
using amd_smi_power_track           = counter_track<category::amd_smi_power>;
using amd_smi_mem_track             = counter_track<category::amd_smi_memory_usage>;
using amd_smi_vcn_track             = counter_track<category::amd_smi_vcn_activity>;
using amd_smi_jpeg_track            = counter_track<category::amd_smi_jpeg_activity>;
using amd_smi_xgmi_link_width_track = counter_track<category::amd_smi_xgmi_link_width>;
using amd_smi_xgmi_link_speed_track = counter_track<category::amd_smi_xgmi_link_speed>;
using amd_smi_xgmi_read_track       = counter_track<category::amd_smi_xgmi_read_data>;
using amd_smi_xgmi_write_track      = counter_track<category::amd_smi_xgmi_write_data>;
using amd_smi_pcie_link_width_track = counter_track<category::amd_smi_pcie_link_width>;
using amd_smi_pcie_link_speed_track = counter_track<category::amd_smi_pcie_link_speed>;
using amd_smi_pcie_bandwidth_acc_track =
    counter_track<category::amd_smi_pcie_bandwidth_acc>;
using amd_smi_pcie_bandwidth_inst_track =
    counter_track<category::amd_smi_pcie_bandwidth_inst>;
using amd_smi_sdma_track            = counter_track<category::amd_smi_sdma_usage>;
using amd_smi_gfx_clock_track       = counter_track<category::amd_smi_gfx_clock>;
using amd_smi_mem_clock_track       = counter_track<category::amd_smi_mem_clock>;
using amd_smi_nic_rx_cnp_pkts_track = counter_track<category::amd_smi_nic_rx_cnp_pkts>;
using amd_smi_nic_tx_cnp_pkts_track = counter_track<category::amd_smi_nic_tx_cnp_pkts>;
using amd_smi_nic_rx_ucast_bytes_track =
    counter_track<category::amd_smi_nic_rx_ucast_bytes>;
using amd_smi_nic_tx_ucast_bytes_track =
    counter_track<category::amd_smi_nic_tx_ucast_bytes>;
using amd_smi_nic_rx_ucast_pkts_track =
    counter_track<category::amd_smi_nic_rx_ucast_pkts>;
using amd_smi_nic_tx_ucast_pkts_track =
    counter_track<category::amd_smi_nic_tx_ucast_pkts>;
using amd_smi_nic_tx_rdma_ack_timeout_track =
    counter_track<category::amd_smi_nic_tx_rdma_ack_timeout>;
using amd_smi_nic_resp_tx_pkt_seq_err_track =
    counter_track<category::amd_smi_nic_resp_tx_pkt_seq_err>;
using amd_smi_nic_req_rx_pkt_seq_err_track =
    counter_track<category::amd_smi_nic_req_rx_pkt_seq_err>;
using amd_smi_nic_req_rx_impl_nak_seq_err_track =
    counter_track<category::amd_smi_nic_req_rx_impl_nak_seq_err>;

// Unified Memory counter tracks
using unified_memory_migration_throughput_track =
    counter_track<category::unified_memory_migration_throughput>;
using unified_memory_fault_rate_track =
    counter_track<category::unified_memory_fault_rate>;

template <typename Track>
bool
ensure_gpu_track(std::uint32_t device_id, bool enabled, const char* track_suffix,
                 const char* units)
{
    if(!enabled)
    {
        return false;
    }
    if(!Track::exists(device_id))
    {
        Track::emplace(device_id, fmt::format("GPU [{}] {} (S)", device_id, track_suffix),
                       units);
    }
    return true;
}

template <typename Track, typename ValueT>
void
emit_gpu_scalar(std::uint32_t device_id, size_t ts, bool enabled,
                const char* track_suffix, const char* units, ValueT value)
{
    if(ensure_gpu_track<Track>(device_id, enabled, track_suffix, units))
    {
        TRACE_COUNTER(trait::name<typename Track::category_type>::value,
                      Track::at(device_id, 0), ts, static_cast<double>(value));
    }
}

template <typename Track, typename Array, typename Fn>
void
emit_xcp_array_metrics(std::uint32_t device_id, size_t ts, const char* metric_name,
                       const Array& data, std::optional<size_t> xcp_idx, const Fn& emit)
{
    for(size_t i = 0; i < data.size(); ++i)
    {
        const auto value = data[i];
        if(value == pmc::readers::gpu::METRIC_VALUE_NOT_SUPPORTED_16)
        {
            continue;
        }

        std::string track_name;
        if(xcp_idx.has_value())
        {
            track_name = fmt::format("GPU [{}] {} XCP_{}: [{:02}] (S)", device_id,
                                     metric_name, xcp_idx.value(), i);
        }
        else
        {
            track_name =
                fmt::format("GPU [{}] {} [{:02}] (S)", device_id, metric_name, i);
        }

        auto unique_key = (static_cast<std::uint64_t>(device_id) << 16) |
                          (static_cast<std::uint64_t>(xcp_idx.value_or(0)) << 8) |
                          static_cast<std::uint64_t>(i);

        if(!Track::exists(unique_key))
        {
            Track::emplace(unique_key, track_name, "%");
        }
        emit(unique_key, ts, static_cast<double>(value));
    }
}

void
emit_xgmi_metrics(std::uint32_t device_id, size_t ts, const pmc::readers::gpu::metrics& m)
{
    emit_gpu_scalar<amd_smi_xgmi_link_width_track>(device_id, ts, true, "XGMI Link Width",
                                                   "lanes", m.xgmi.link.width);
    emit_gpu_scalar<amd_smi_xgmi_link_speed_track>(device_id, ts, true, "XGMI Link Speed",
                                                   "Mbps", m.xgmi.link.speed);

    for(size_t link = 0; link < m.xgmi.data_acc.read.size(); ++link)
    {
        const auto read_val = m.xgmi.data_acc.read[link];
        if(read_val != std::numeric_limits<std::uint64_t>::max())
        {
            auto unique_key = (static_cast<std::uint64_t>(device_id) << 8) | link;
            if(!amd_smi_xgmi_read_track::exists(unique_key))
            {
                amd_smi_xgmi_read_track::emplace(
                    unique_key,
                    fmt::format("GPU [{}] XGMI Read Data [{:02}] (S)", device_id, link),
                    "KB");
            }
            TRACE_COUNTER("device_xgmi_read_data",
                          amd_smi_xgmi_read_track::at(unique_key, 0), ts,
                          static_cast<double>(read_val));
        }

        const auto write_val = m.xgmi.data_acc.write[link];
        if(write_val != std::numeric_limits<std::uint64_t>::max())
        {
            auto unique_key = (static_cast<std::uint64_t>(device_id) << 8) | link;
            if(!amd_smi_xgmi_write_track::exists(unique_key))
            {
                amd_smi_xgmi_write_track::emplace(
                    unique_key,
                    fmt::format("GPU [{}] XGMI Write Data [{:02}] (S)", device_id, link),
                    "KB");
            }
            TRACE_COUNTER("device_xgmi_write_data",
                          amd_smi_xgmi_write_track::at(unique_key, 0), ts,
                          static_cast<double>(write_val));
        }
    }
}

void
emit_pcie_metrics(std::uint32_t device_id, size_t ts, const pmc::readers::gpu::metrics& m)
{
    emit_gpu_scalar<amd_smi_pcie_link_width_track>(device_id, ts, true, "PCIe Link Width",
                                                   "lanes", m.pcie.link.width);
    emit_gpu_scalar<amd_smi_pcie_link_speed_track>(device_id, ts, true, "PCIe Link Speed",
                                                   "MT/s", m.pcie.link.speed);
    emit_gpu_scalar<amd_smi_pcie_bandwidth_acc_track>(
        device_id, ts, true, "PCIe Bandwidth Acc", "bytes", m.pcie.bandwidth.acc);
    emit_gpu_scalar<amd_smi_pcie_bandwidth_inst_track>(
        device_id, ts, true, "PCIe Bandwidth Inst", "bytes/s", m.pcie.bandwidth.inst);
}

template <typename Category>
void
write_sampling_track_data(core::perfetto::track_names_t&        track_names,
                          const struct backtrace_region_sample& _sample,
                          bool                                  use_annotations)
{
    auto       thread_id = _sample.thread_id;
    auto const main_name = _sample.name;

    auto const track =
        get_track(track_names, Category{}, std::string{ _sample.track_name }, thread_id);

    auto add_annotations = [&](::perfetto::EventContext& ctx) {
        if(!use_annotations)
        {
            return;
        }

        std::vector<annotation_entry> annotations = {
            { .key = "begin_ns", .value = _sample.start_timestamp },
            { .key = "end_ns", .value = _sample.end_timestamp }
        };

        auto const _call_stack = _sample.call_stack;
        if(!_call_stack.empty())
        {
            try
            {
                auto backtrace = nlohmann::json::parse(_call_stack);
                for(const auto& [key, val] : backtrace.items())
                {
                    annotations.push_back(
                        { .key = key, .value = val.template get<std::string>() });
                }
            } catch(const std::exception& e)
            {
                LOG_WARNING("Failed to parse call_stack JSON: {}", e.what());
            }
        }
        annotate_perfetto(ctx, annotations);
    };

    core::perfetto::push_perfetto_track(Category{}, main_name.data(), track,
                                        _sample.start_timestamp, add_annotations);
    core::perfetto::pop_perfetto_track(Category{}, main_name.data(), track,
                                       _sample.end_timestamp);
}

template <typename CategoryT>
void
write_in_time_sample_data(core::perfetto::track_names_t& track_names, CategoryT,
                          const in_time_sample& _sample, bool use_annotations)
{
    const auto event_metadata = nlohmann::json::parse(_sample.event_metadata);

    const auto track_name = std::string(_sample.track_name);
    const auto timestamp  = _sample.timestamp_ns;

    const std::string _name       = event_metadata.value("name", "");
    const std::string _event_type = event_metadata.value("event_type", "");
    const std::string _target     = event_metadata.value("target", "");

    const auto track_uuid = std::hash<std::string>{}(track_name);

    auto track = get_track(track_names, CategoryT{}, track_name, track_uuid);
    auto add_perfetto_annotations = [&](::perfetto::EventContext ctx) {
        if(!use_annotations)
        {
            return;
        }

        annotate_perfetto(ctx, { { .key = "timestamp_ns", .value = timestamp },
                                 { .key = "event_type", .value = _event_type },
                                 { .key = "target", .value = _target } });
    };

    TRACE_EVENT_INSTANT(trait::name<CategoryT>::value, ::perfetto::DynamicString{ _name },
                        track, timestamp, add_perfetto_annotations);
}

// Dispatch to write_in_time_sample_data with the correct category type
// based on runtime category_enum_id, using category_type_id mapping from categories.hpp
template <size_t... Idx>
bool
dispatch_in_time_sample(core::perfetto::track_names_t& track_names,
                        size_t category_enum_id, const in_time_sample& _sample,
                        bool use_annotations, std::index_sequence<Idx...>)
{
    return ((category_enum_id == Idx
                 ? (write_in_time_sample_data(track_names, category_type_id_t<Idx>{},
                                              _sample, use_annotations),
                    true)
                 : false) ||
            ...);
}

inline bool
dispatch_in_time_sample(core::perfetto::track_names_t& track_names,
                        size_t category_enum_id, const in_time_sample& _sample,
                        bool use_annotations)
{
    return dispatch_in_time_sample(
        track_names, category_enum_id, _sample, use_annotations,
        rocprofsys::utility::make_index_sequence_range<1, ROCPROFSYS_CATEGORY_LAST>{});
}

inline std::string
hip_activity_stream_track_desc(std::uint64_t _stream_id_v)
{
    return fmt::format("HIP Activity Stream {}", _stream_id_v);
}

template <typename QueueCategory, typename QueueTrackFactory, typename StreamTrackFactory,
          typename Annotate>
void
emit_grouped_event(bool group_by_queue, QueueCategory queue_cat,
                   QueueTrackFactory&&  make_queue_track,
                   StreamTrackFactory&& make_stream_track, const char* push_name,
                   const char* pop_name, std::uint64_t beg_ts, std::uint64_t end_ts,
                   std::uint64_t corr_id, const Annotate& annotate)
{
    const auto _flow = ::perfetto::Flow::ProcessScoped(corr_id);
    if(group_by_queue)
    {
        const auto _track = std::forward<QueueTrackFactory>(make_queue_track)();
        core::perfetto::push_perfetto_track(queue_cat, push_name, _track, beg_ts, _flow,
                                            annotate);
        core::perfetto::pop_perfetto_track(queue_cat, pop_name, _track, end_ts);
    }
    else
    {
        const auto _track = std::forward<StreamTrackFactory>(make_stream_track)();
        core::perfetto::push_perfetto_track(category::rocm_hip_stream{}, push_name,
                                            _track, beg_ts, _flow, annotate);
        core::perfetto::pop_perfetto_track(category::rocm_hip_stream{}, pop_name, _track,
                                           end_ts);
    }
}
}  // namespace

perfetto_processor_t::perfetto_processor_t(
    const std::shared_ptr<metadata_registry>& metadata,
    const std::shared_ptr<agent_manager>& agent_mngr, pid_t pid)
: sample_processor_interface()
, m_metadata(*metadata)
, m_process_id(pid)
, m_agent_manager(*agent_mngr)
, m_use_annotations(config::get_perfetto_annotations())
, m_default_group_by_queue(config::get_group_by_queue())
{
    for(const auto& agent_ptr : m_agent_manager.get_agents())
    {
        if(!agent_ptr)
        {
            continue;
        }
        m_kfd_node_type_cache[agent_ptr->node_id] = agent_ptr->type;
        if(agent_ptr->type == agent_type::gpu)
        {
            m_kfd_node_to_gpu_index_cache[agent_ptr->node_id] =
                static_cast<std::uint32_t>(agent_ptr->device_type_index);
        }
    }
}

void
perfetto_processor_t::prepare_for_processing()
{
    LOG_DEBUG("Preparing perfetto processor for pid={}", m_process_id);
    // Tag this parser thread's emissions with our pid so the cached interceptor
    // TLS keys them correctly.
    core::set_emitting_pid(static_cast<int>(m_process_id));
    // Emit the per-pid ProcessTrack descriptor up front so every per-pid
    // sink carries it (and so single_file concat shows the cached pid as
    // its own process, not the post-processing OS pid).
    core::perfetto::ensure_synthetic_process_track_emitted(
        static_cast<int>(m_process_id));
    core::perfetto::emit_system_info_packet(node_info::get_instance());
    m_counters.build(
        m_metadata.get_counter_schemas(),
        [](const collection::counter_schema&, const collection::column_spec& column) {
            return resolve_counter_slot(column);
        });
}

template <typename CategoryT, typename FuncT, typename... Args>
::perfetto::Track
perfetto_processor_t::get_or_create_track(CategoryT, FuncT&& desc_gen, Args&&... args)
{
    return core::perfetto::get_perfetto_track(m_track_names, CategoryT{},
                                              std::forward<FuncT>(desc_gen),
                                              std::forward<Args>(args)...);
}

::perfetto::ThreadTrack
perfetto_processor_t::get_thread_track(std::uint64_t thread_id)
{
    if(auto const it = m_thread_track_cache.find(thread_id);
       it != m_thread_track_cache.end())
    {
        return it->second;
    }

    auto _track = ::perfetto::ThreadTrack::ForThread(
        static_cast<::perfetto::base::PlatformThreadId>(thread_id));

    auto _desc = _track.Serialize();

    // ThreadTrack::ForThread anchors the descriptor's pid to the post-processor's
    // own OS pid (ProcessTrack::Current().pid). Re-anchor it to the cached process
    // so the thread is grouped under the correct (synthetic) ProcessTrack that the
    // parallel cached-Perfetto path emits, rather than the post-processor process.
    _desc.mutable_thread()->set_pid(static_cast<std::int32_t>(m_process_id));

    const auto& _info = thread_info::get(static_cast<std::int64_t>(thread_id), SystemTID);
    if(_info && _info->index_data)
    {
        if(_info->index_data->sequent_value > 0)
        {
            // Worker threads (sequent_value > 0) get a "Thread N" descriptor.
            _desc.mutable_thread()->set_thread_name(
                fmt::format("Thread {}", _info->index_data->sequent_value));
        }
        else
        {
            // Main thread (sequent_value == 0): Perfetto labels a thread as the
            // process "main thread" (and sorts it to the top) when its descriptor
            // has thread.tid == thread.pid. Force that relationship so the
            // application's main thread is identified correctly under the cached
            // process.
            _desc.mutable_thread()->set_tid(static_cast<std::int32_t>(m_process_id));
        }
    }

    ::perfetto::TrackEvent::SetTrackDescriptor(_track, _desc);

    m_thread_track_cache.emplace(thread_id, _track);
    return _track;
}

void
perfetto_processor_t::handle(const kernel_dispatch_sample& _kds)
{
    static auto const _track_desc = [](std::uint64_t _device_id_v,
                                       std::uint64_t _queue_id_v) {
        return fmt::format("GPU Kernel Dispatch [{}] Queue {}", _device_id_v,
                           _queue_id_v);
    };

    auto kernel_symbol = m_metadata.get_kernel_symbol(_kds.kernel_id);
    auto _agent_device_id =
        m_agent_manager.get_agent_by_handle(_kds.agent_id_handle).device_type_index;
    auto _queue_id_handle = _kds.queue_id_handle;
    auto _stream_handle   = _kds.stream_handle;
    auto _corr_id         = _kds.correlation_id_internal;
    auto _beg_ts          = _kds.start_timestamp;
    auto _end_ts          = _kds.end_timestamp;

    if(!kernel_symbol.has_value())
    {
        throw std::runtime_error("Kernel symbol is missing for kernel dispatch");
    }

    auto const kernel_name = rocprofsys::utility::demangle(kernel_symbol->kernel_name);

    // Force queue grouping when sample is not associated with a HIP stream
    const bool _group_by_queue = m_default_group_by_queue || _stream_handle == 0;

    auto const add_annotations = [&](::perfetto::EventContext ctx) {
        if(!m_use_annotations)
        {
            return;
        }

        annotate_perfetto(
            ctx, { { .key = "begin_ns", .value = _beg_ts },
                   { .key = "end_ns", .value = _end_ts },
                   { .key = "corr_id", .value = _corr_id },
                   { .key = "stream_id", .value = _stream_handle },
                   { .key = "queue", .value = _queue_id_handle },
                   { .key = "dispatch_id", .value = _kds.dispatch_id },
                   { .key = "kernel_id", .value = _kds.kernel_id },
                   { .key = "private_segment_size", .value = _kds.private_segment_size },
                   { .key = "group_segment_size", .value = _kds.group_segment_size },
                   { .key   = "workgroup_size",
                     .value = fmt::format("({},{},{})", _kds.workgroup_size_x,
                                          _kds.workgroup_size_y, _kds.workgroup_size_z) },
                   { .key   = "grid_size",
                     .value = fmt::format("({},{},{})", _kds.grid_size_x,
                                          _kds.grid_size_y, _kds.grid_size_z) } });
    };

    auto const _make_queue_track = [&] {
        return get_or_create_track(category::rocm_kernel_dispatch{}, _track_desc,
                                   _agent_device_id, _queue_id_handle);
    };
    auto const _make_stream_track = [&] {
        return get_or_create_track(category::rocm_hip_stream{},
                                   hip_activity_stream_track_desc, _stream_handle);
    };
    emit_grouped_event(_group_by_queue, category::rocm_kernel_dispatch{},
                       _make_queue_track, _make_stream_track, kernel_name.c_str(),
                       kernel_name.c_str(), _beg_ts, _end_ts, _corr_id, add_annotations);
}

void
perfetto_processor_t::handle(const scratch_memory_sample& _sms)
{
    auto        _corr_id         = _sms.correlation_id_internal;
    auto        _stream_id       = _sms.stream_handle;
    auto        _queue_id_handle = _sms.queue_id_handle;
    const auto& _t_info =
        thread_info::get(static_cast<std::int64_t>(_sms.thread_id), SystemTID);
    const auto _thread_id_sequent =
        (_t_info && _t_info->index_data) ? _t_info->index_data->sequent_value : 0U;
    auto _beg_ts = _sms.start_timestamp;
    auto _end_ts = _sms.end_timestamp;

    auto _agent_device_id =
        m_agent_manager.get_agent_by_handle(_sms.agent_id_handle).device_type_index;

// Scratch memory samples from SDK versions prior to 7.0.2 do not include
// allocation_size field, so counter tracks are not needed
#if ROCPROFSYS_ROCM_VERSION >= 70002
    using counter_track =
        counter_track<rocprofiler_buffer_tracing_scratch_memory_record_t>;

    if(!counter_track::exists(_agent_device_id))
    {
        auto const _track_desc_alloc_size = fmt::format(
            "GPU Scratch Memory [{}] Thread {}", _agent_device_id, _thread_id_sequent);
        counter_track::emplace(_agent_device_id, _track_desc_alloc_size, "bytes");
    }

    if(_sms.operation == ROCPROFILER_SCRATCH_MEMORY_ALLOC)
    {
        TRACE_COUNTER("rocm_scratch_memory", counter_track::at(_agent_device_id, 0),
                      _beg_ts, _sms.allocation_size);
    }
#endif

    auto _track_desc_events = [&]() {
        return fmt::format("GPU Scratch Memory Events Thread {}", _thread_id_sequent);
    };

    // Force queue grouping when sample is not associated with a HIP stream
    const bool _group_by_queue = m_default_group_by_queue || _stream_id == 0;

    auto const add_perfetto_annotations = [&](::perfetto::EventContext ctx) {
        if(!m_use_annotations)
        {
            return;
        }

        annotate_perfetto(ctx,
                          { { .key = "begin_ns", .value = _beg_ts },
                            { .key = "end_ns", .value = _end_ts },
                            { .key = "corr_id", .value = _corr_id },
                            { .key = "stream_id", .value = _stream_id },
                            { .key = "queue", .value = _queue_id_handle },
                            { .key = "allocation_size", .value = _sms.allocation_size },
                            { .key = "agent_id", .value = _agent_device_id },
                            { .key = "operation", .value = std::string{ _sms.name } },
                            { .key = "flags", .value = _sms.flags } });
    };

    auto const _make_queue_track = [&] {
        return get_or_create_track(category::rocm_scratch_memory{}, _track_desc_events);
    };
    auto const _make_stream_track = [&] {
        return get_or_create_track(category::rocm_hip_stream{},
                                   hip_activity_stream_track_desc, _stream_id);
    };
    emit_grouped_event(_group_by_queue, category::rocm_scratch_memory{},
                       _make_queue_track, _make_stream_track, _sms.name.data(), "",
                       _beg_ts, _end_ts, _corr_id, add_perfetto_annotations);
}

void
perfetto_processor_t::handle(const memory_copy_sample& _mcs)
{
    auto _corr_id   = _mcs.correlation_id_internal;
    auto _thrd_id   = _mcs.thread_id;
    auto _stream_id = _mcs.stream_handle;
    auto _beg_ts    = _mcs.start_timestamp;
    auto _end_ts    = _mcs.end_timestamp;

    auto _src_agent_log_node_id =
        m_agent_manager.get_agent_by_handle(_mcs.src_agent_id_handle).logical_node_id;
    auto _dst_agent_log_node_id =
        m_agent_manager.get_agent_by_handle(_mcs.dst_agent_id_handle).logical_node_id;

    auto _track_desc = [](std::int32_t _device_id_v, rocprofiler_thread_id_t _tid) {
        const auto& _tid_v = thread_info::get(_tid, SystemTID);
        return fmt::format("GPU Memory Copy to Agent [{}] Thread {}", _device_id_v,
                           _tid_v->index_data->sequent_value);
    };

    // Force queue grouping when sample is not associated with a HIP stream
    const bool _group_by_queue = m_default_group_by_queue || _stream_id == 0;

    auto const add_perfetto_annotations = [&](::perfetto::EventContext ctx) {
        if(!m_use_annotations)
        {
            return;
        }

        annotate_perfetto(ctx,
                          { { .key = "begin_ns", .value = _beg_ts },
                            { .key = "end_ns", .value = _end_ts },
                            { .key = "corr_id", .value = _corr_id },
                            { .key = "stream_id", .value = _stream_id },
                            { .key = "bytes", .value = _mcs.bytes },
                            { .key = "src_agent_id", .value = _src_agent_log_node_id },
                            { .key = "dst_agent_id", .value = _dst_agent_log_node_id },
                            { .key = "operation", .value = std::string{ _mcs.name } },
                            { .key = "src_address", .value = _mcs.src_address_value },
                            { .key = "dst_address", .value = _mcs.dst_address_value } });
    };

    auto const _make_queue_track = [&] {
        return get_or_create_track(category::rocm_memory_copy{}, _track_desc,
                                   _dst_agent_log_node_id, _thrd_id);
    };
    auto const _make_stream_track = [&] {
        return get_or_create_track(category::rocm_hip_stream{},
                                   hip_activity_stream_track_desc, _stream_id);
    };
    emit_grouped_event(_group_by_queue, category::rocm_memory_copy{}, _make_queue_track,
                       _make_stream_track, _mcs.name.data(), "", _beg_ts, _end_ts,
                       _corr_id, add_perfetto_annotations);
}

void
perfetto_processor_t::handle([[maybe_unused]] const memory_allocate_sample& _mas)
{
#if ROCPROFILER_VERSION >= 600
    auto const memop_to_string =
        [](rocprofiler_memory_allocation_operation_t op) -> const char* {
        switch(op)
        {
            case ROCPROFILER_MEMORY_ALLOCATION_NONE: return "NONE";
            case ROCPROFILER_MEMORY_ALLOCATION_ALLOCATE: return "ALLOCATE";
            case ROCPROFILER_MEMORY_ALLOCATION_VMEM_ALLOCATE: return "VMEM_ALLOCATE";
            case ROCPROFILER_MEMORY_ALLOCATION_FREE: return "FREE";
            case ROCPROFILER_MEMORY_ALLOCATION_VMEM_FREE: return "VMEM_FREE";
            default: return "UNKNOWN";
        }
    };

    const auto _thrd_id    = _mas.thread_id;
    const auto _corr_id    = _mas.correlation_id_internal;
    const auto _stream_id  = _mas.stream_handle;
    const auto _beg_ts     = _mas.start_timestamp;
    const auto _end_ts     = _mas.end_timestamp;
    const auto _addr_val   = _mas.address_value;
    const auto _alloc_size = _mas.allocation_size;

    const auto invalid_context = ROCPROFILER_CONTEXT_NONE;
    if(_mas.agent_id_handle != invalid_context.handle)
    {
        const auto* operation = memop_to_string(
            static_cast<rocprofiler_memory_allocation_operation_t>(_mas.operation));

        auto const _track_desc = [](std::int32_t            _device_id_v,
                                    rocprofiler_thread_id_t _tid) {
            const auto& _tid_v = thread_info::get(_tid, SystemTID);
            return fmt::format("GPU Memory Allocation to Agent [{}] Thread {}",
                               _device_id_v, _tid_v->index_data->sequent_value);
        };

        auto _agent_logical_node_id =
            m_agent_manager.get_agent_by_handle(_mas.agent_id_handle).logical_node_id;

        const auto _track =
            get_or_create_track(category::rocm_memory_allocate{}, _track_desc,
                                _agent_logical_node_id, _thrd_id);

        auto add_perfetto_annotations = [&](::perfetto::EventContext ctx) {
            if(!m_use_annotations)
            {
                return;
            }

            annotate_perfetto(ctx,
                              { { .key = "begin_ns", .value = _beg_ts },
                                { .key = "end_ns", .value = _end_ts },
                                { .key = "corr_id", .value = _corr_id },
                                { .key = "stream_id", .value = _stream_id },
                                { .key = "bytes", .value = _alloc_size },
                                { .key = "agent_id", .value = _agent_logical_node_id },
                                { .key = "address", .value = _addr_val } });
        };

        core::perfetto::push_perfetto_track(
            category::rocm_memory_allocate{}, operation, _track, _beg_ts,
            ::perfetto::Flow::ProcessScoped(_corr_id), add_perfetto_annotations);
        core::perfetto::pop_perfetto_track(category::rocm_memory_allocate{}, "", _track,
                                           _end_ts);
    }
#endif
}

void
perfetto_processor_t::handle(const region_sample& _rs)
{
    const auto _corr_id  = _rs.correlation_id_internal;
    const auto _beg_ts   = _rs.start_timestamp;
    const auto _end_ts   = _rs.end_timestamp;
    const auto _category = _rs.category;
    const auto _name     = _rs.name;

    auto args = process_arguments_string(_rs.args_str);

    auto add_annotations = [&](::perfetto::EventContext ctx) {
        if(!m_use_annotations)
        {
            return;
        }

        std::vector<annotation_entry> annotations = {
            { .key = "begin_ns", .value = _beg_ts },
            { .key = "corr_id", .value = _corr_id }
        };
        for(const auto& arg : args)
        {
            annotations.push_back({ .key = arg.arg_name, .value = arg.arg_value });
        }

        if(!_rs.call_stack.empty())
        {
            try
            {
                auto backtrace = nlohmann::json::parse(_rs.call_stack);
                for(const auto& [key, val] : backtrace.items())
                {
                    annotations.push_back(
                        { .key = key, .value = val.template get<std::string>() });
                }
            } catch(const std::exception& e)
            {
                LOG_ERROR("Failed to parse call_stack JSON: {}", e.what());
            }
        }

        annotate_perfetto(ctx, annotations);
    };

    // Emit on the originating thread's track so multi-threaded runs keep one track
    // per thread (as the live path does implicitly via the calling thread), instead
    // of collapsing every thread onto the single replay thread.
    // ThreadTrack -> Track slicing here is the intended Perfetto SDK usage: Track
    // is the plain uuid carrier that all concrete track types decay to.
    // NOLINTNEXTLINE(cppcoreguidelines-slicing)
    const ::perfetto::Track thread_track = get_thread_track(_rs.thread_id);

    auto emit_trace = [&](auto category_tag) {
        using CategoryT = decltype(category_tag);
        if(_corr_id != 0)
        {
            core::perfetto::push_perfetto_track(
                CategoryT{}, _name.data(), thread_track, _beg_ts,
                ::perfetto::Flow::ProcessScoped(_corr_id), add_annotations);
        }
        else
        {
            core::perfetto::push_perfetto_track(CategoryT{}, _name.data(), thread_track,
                                                _beg_ts, add_annotations);
        }

        core::perfetto::pop_perfetto_track(CategoryT{}, _name.data(), thread_track,
                                           _end_ts);
    };

    auto const try_category = [&](auto category_tag) {
        using CategoryT = decltype(category_tag);
        if(_category == trait::name<CategoryT>::value)
        {
            emit_trace(category_tag);
            return true;
        }
        return false;
    };

    const bool dispatched =
        (try_category(category::host{}) || try_category(category::user{}) ||
         try_category(category::python{}) || try_category(category::mpi{}) ||
         try_category(category::pthread{}) || try_category(category::kokkos{}) ||
         try_category(category::rocm_hip_api{}) ||
         try_category(category::rocm_hsa_api{}) ||
         try_category(category::rocm_marker_api{}) ||
         try_category(category::rocm_ompt_api{}) || try_category(category::rocm_rccl{}) ||
         try_category(category::rocm_rocdecode_api{}) ||
         try_category(category::rocm_rocjpeg_api{}) ||
         try_category(category::rocm_rocshmem_api{}) ||
         try_category(category::rocm_hipfile_api{}) || try_category(category::ucx{}) ||
         try_category(category::shmem{}) || try_category(category::vaapi{}));

    if(!dispatched)
    {
        // Default to rocm category for backward compatibility
        emit_trace(category::rocm{});
    }
}

void
perfetto_processor_t::handle(const cpu_pmc_sample& _cpu_sample)
{
    using process_page_track = counter_track<category::process_page>;
    using process_virt_track = counter_track<category::process_virt>;
    using process_peak_track = counter_track<category::process_peak>;
    using process_cntx_track = counter_track<category::process_context_switch>;
    using process_flts_track = counter_track<category::process_page_fault>;
    using process_user_track = counter_track<category::process_user_mode_time>;
    using process_kern_track = counter_track<category::process_kernel_mode_time>;
    using cpu_freq_track     = counter_track<category::cpu_freq>;
    using cpu_load_track     = counter_track<category::cpu_load>;

    struct core_freq_sample
    {
        size_t id;
        float  value;
    };

    struct core_load_sample
    {
        size_t id;
        double value;
    };

    auto const deserialize_freqs = [](const std::vector<std::uint8_t>& buffer) {
        std::vector<core_freq_sample> result;
        size_t                        offset = 0;

        while(offset + sizeof(float) + sizeof(size_t) <= buffer.size())
        {
            core_freq_sample core_sample;
            std::memcpy(&core_sample.id, buffer.data() + offset, sizeof(size_t));
            offset += sizeof(size_t);
            std::memcpy(&core_sample.value, buffer.data() + offset, sizeof(float));
            offset += sizeof(float);
            result.push_back(core_sample);
        }
        return result;
    };

    auto const deserialize_loads = [](const std::vector<std::uint8_t>& buffer) {
        std::vector<core_load_sample> result;
        size_t                        offset = 0;

        while(offset + sizeof(double) + sizeof(size_t) <= buffer.size())
        {
            core_load_sample core_sample;
            std::memcpy(&core_sample.id, buffer.data() + offset, sizeof(size_t));
            offset += sizeof(size_t);
            std::memcpy(&core_sample.value, buffer.data() + offset, sizeof(double));
            offset += sizeof(double);
            result.push_back(core_sample);
        }
        return result;
    };

    if(!m_cpu_pmc_initialized)
    {
        process_page_track::emplace(0, "CPU Memory Usage (S)", "MB");
        process_virt_track::emplace(0, "CPU Virtual Memory (S)", "MB");
        process_peak_track::emplace(0, "CPU Peak Memory (S)", "MB");
        process_cntx_track::emplace(0, "CPU Context Switches (S)", "");
        process_flts_track::emplace(0, "CPU Page Faults (S)", "");
        process_user_track::emplace(0, "CPU User Time (S)", "sec");
        process_kern_track::emplace(0, "CPU Kernel Time (S)", "sec");
        m_cpu_pmc_initialized = true;
    }

    const auto  _ts        = _cpu_sample.timestamp;
    const auto& _em        = _cpu_sample.enabled_metric;
    const auto  _device_id = _cpu_sample.device_id;

    if(!m_cpu_pmc_owner_device_id.has_value())
    {
        m_cpu_pmc_owner_device_id = _device_id;
    }
    const bool _is_process_owner = (_device_id == *m_cpu_pmc_owner_device_id);

    if(_is_process_owner)
    {
        if(_em.bits.page_rss)
        {
            const auto page_rss_b =
                bytes{ static_cast<double>(_cpu_sample.process_data.page_rss) };

            TRACE_COUNTER(trait::name<category::process_page>::value,
                          process_page_track::at(0, 0), _ts,
                          data_size_cast<megabytes>(page_rss_b).count());
        }

        if(_em.bits.virt_mem)
        {
            const auto virt_mem_b =
                bytes{ static_cast<double>(_cpu_sample.process_data.virt_mem) };

            TRACE_COUNTER(trait::name<category::process_virt>::value,
                          process_virt_track::at(0, 0), _ts,
                          data_size_cast<megabytes>(virt_mem_b).count());
        }
        if(_em.bits.peak_rss)
        {
            const auto peak_rss_b =
                bytes{ static_cast<double>(_cpu_sample.process_data.peak_rss) };
            TRACE_COUNTER(trait::name<category::process_peak>::value,
                          process_peak_track::at(0, 0), _ts,
                          data_size_cast<megabytes>(peak_rss_b).count());
        }

        if(_em.bits.ctx_switches)
        {
            TRACE_COUNTER(trait::name<category::process_context_switch>::value,
                          process_cntx_track::at(0, 0), _ts,
                          static_cast<double>(_cpu_sample.process_data.context_switches));
        }

        if(_em.bits.page_faults)
        {
            TRACE_COUNTER(trait::name<category::process_page_fault>::value,
                          process_flts_track::at(0, 0), _ts,
                          static_cast<double>(_cpu_sample.process_data.page_faults));
        }

        if(_em.bits.user_time)
        {
            const auto user_mode_time_us =
                std::chrono::microseconds{ _cpu_sample.process_data.user_mode_time };
            const auto user_mode_time_s =
                std::chrono::duration<double>{ user_mode_time_us };

            TRACE_COUNTER(trait::name<category::process_user_mode_time>::value,
                          process_user_track::at(0, 0), _ts, user_mode_time_s.count());
        }

        if(_em.bits.kernel_time)
        {
            const auto kernel_mode_time_us =
                std::chrono::microseconds{ _cpu_sample.process_data.kernel_mode_time };
            const auto kernel_mode_time_s =
                std::chrono::duration<double>{ kernel_mode_time_us };

            TRACE_COUNTER(trait::name<category::process_kernel_mode_time>::value,
                          process_kern_track::at(0, 0), _ts, kernel_mode_time_s.count());
        }
    }

    if(_em.bits.frequency)
    {
        const auto cpu_freqs = deserialize_freqs(_cpu_sample.freqs);
        for(const auto& cpu_data : cpu_freqs)
        {
            const size_t cpu_id = cpu_data.id;
            if(!cpu_freq_track::exists(cpu_id))
            {
                const auto track_name = "CPU [" + std::to_string(_device_id) +
                                        "] Core [" + std::to_string(cpu_id) +
                                        "] Frequency (S)";
                cpu_freq_track::emplace(cpu_id, track_name, "MHz");
            }
            TRACE_COUNTER(trait::name<category::cpu_freq>::value,
                          cpu_freq_track::at(cpu_id, 0), _ts,
                          static_cast<double>(cpu_data.value));
        }
    }

    if(_em.bits.load)
    {
        const auto cpu_loads = deserialize_loads(_cpu_sample.loads);
        for(const auto& cpu_data : cpu_loads)
        {
            const size_t cpu_id = cpu_data.id;
            if(!cpu_load_track::exists(cpu_id))
            {
                const auto track_name = "CPU [" + std::to_string(_device_id) +
                                        "] Core [" + std::to_string(cpu_id) +
                                        "] Load (S)";
                cpu_load_track::emplace(cpu_id, track_name, "%");
            }
            TRACE_COUNTER(trait::name<category::cpu_load>::value,
                          cpu_load_track::at(cpu_id, 0), _ts, cpu_data.value);
        }
    }
}

void
perfetto_processor_t::handle(const gpu_perf_counter_sample& _gpu_perf_counter)
{
    using counter_collection_track = counter_track<category::rocm_counter_collection>;

    const auto _ts        = _gpu_perf_counter.timestamp;
    const auto _device_id = _gpu_perf_counter.device_id;

    for(const auto& entry : _gpu_perf_counter.entries)
    {
        const auto _name_info =
            m_metadata.find_gpu_perf_counter_by_id(_device_id, entry.counter_id);
        if(!_name_info)
        {
            continue;
        }

        const auto& _track_name = _name_info->get().track_name;
        const auto  _track_key  = std::hash<std::string>{}(_track_name);

        if(!counter_collection_track::exists(_track_key))
        {
            counter_collection_track::emplace(_track_key, _track_name, ROCM_COUNTER_UNIT);
        }
        TRACE_COUNTER(trait::name<category::rocm_counter_collection>::value,
                      counter_collection_track::at(_track_key, 0), _ts, entry.value);
    }
}

namespace
{
// A lambda: readability-function-size counts the lambdas inside TRACE_COUNTER as
// nesting of an enclosing function, and a namespace-scope lambda has none
template <typename CategoryT>
constexpr auto k_emit_counter =
    [](const ::perfetto::CounterTrack& track, std::uint64_t timestamp, double value) {
        TRACE_COUNTER(trait::name<CategoryT>::value, track, timestamp, value);
    };
}  // namespace

template <typename CategoryT>
perfetto_processor_t::counter_slot
perfetto_processor_t::make_counter_slot(const collection::column_spec& column)
{
    using counter_track_t = counter_track<CategoryT>;

    const auto track_key = std::hash<std::string>{}(column.perfetto_track_name);
    if(!counter_track_t::exists(track_key))
    {
        counter_track_t::emplace(track_key, column.perfetto_track_name,
                                 column.unit.c_str());
    }
    return counter_slot{ .track     = counter_track_t::at(track_key, 0),
                         .emit      = k_emit_counter<CategoryT>,
                         .had_value = false };
}

perfetto_processor_t::counter_slot
perfetto_processor_t::resolve_counter_slot(const collection::column_spec& column)
{
    using slot_factory_t = counter_slot (*)(const collection::column_spec&);

    const auto find_factory = []<size_t... Idx>(std::uint32_t category_id,
                                                std::index_sequence<Idx...>) {
        slot_factory_t factory = nullptr;
        static_cast<void>(
            ((category_id == Idx
                  ? (factory = &make_counter_slot<category_type_id_t<Idx>>, true)
                  : false) ||
             ...));
        return factory;
    };

    const auto factory = find_factory(
        column.category_id,
        rocprofsys::utility::make_index_sequence_range<1, ROCPROFSYS_CATEGORY_LAST>{});
    if(factory == nullptr)
    {
        LOG_WARNING("Counter column '{}' has unknown category id {}",
                    column.perfetto_track_name, column.category_id);
        return counter_slot{};
    }
    return factory(column);
}

void
perfetto_processor_t::handle(const parsed_counter_sample& sample)
{
    m_counters.for_each_value(sample, [&sample](counter_slot& slot, double value) {
        if(!slot.track.has_value())
        {
            return;
        }
        slot.emit(*slot.track, sample.timestamp_ns, value);
        slot.had_value = true;
    });
}

void
perfetto_processor_t::handle(const gap_marker& gap)
{
    // columns that never had a value get no zero
    m_counters.for_each_slot([&gap](const counter_slot& slot) {
        if(slot.track.has_value() && slot.had_value)
        {
            slot.emit(*slot.track, gap.begin_ns, 0.0);
        }
    });
}

void
perfetto_processor_t::handle([[maybe_unused]] const backtrace_region_sample& _bts)
{
    (_bts.category == trait::name<category::timer_sampling>::value)
        ? write_sampling_track_data<category::timer_sampling>(m_track_names, _bts,
                                                              m_use_annotations)
        : write_sampling_track_data<category::overflow_sampling>(m_track_names, _bts,
                                                                 m_use_annotations);
}

void
perfetto_processor_t::handle([[maybe_unused]] const pmc_event_with_sample& _pmc)
{
    using counter_collection_track    = counter_track<category::rocm_counter_collection>;
    using thread_cpu_time_track       = counter_track<category::thread_cpu_time>;
    using thread_peak_memory_track    = counter_track<category::thread_peak_memory>;
    using thread_context_switch_track = counter_track<category::thread_context_switch>;
    using thread_page_fault_track     = counter_track<category::thread_page_fault>;
    using thread_hardware_counter_track =
        counter_track<category::thread_hardware_counter>;
    using comm_data_track = counter_track<category::comm_data>;

    static const std::unordered_map<size_t, pmc_track_info> PMC_TRACK_MAP = {
        { ROCPROFSYS_CATEGORY_ROCM_COUNTER_COLLECTION,
          { .default_units = ROCM_COUNTER_UNIT,
            .exists_fn     = [](auto id) { return counter_collection_track::exists(id); },
            .emplace_fn =
                [](auto id, auto& n, auto& u) {
                    counter_collection_track::emplace(id, n, u.c_str());
                },
            .trace_fn =
                [](auto id, auto idx, auto ts, auto val) {
                    TRACE_COUNTER(trait::name<category::rocm_counter_collection>::value,
                                  counter_collection_track::at(id, idx), ts, val);
                } } },

        { ROCPROFSYS_CATEGORY_THREAD_CPU_TIME,
          { .default_units = "sec",
            .exists_fn     = [](auto id) { return thread_cpu_time_track::exists(id); },
            .emplace_fn =
                [](auto id, auto& n, auto& u) {
                    thread_cpu_time_track::emplace(id, n, u.c_str());
                },
            .trace_fn =
                [](auto id, auto idx, auto ts, auto val) {
                    TRACE_COUNTER(trait::name<category::thread_cpu_time>::value,
                                  thread_cpu_time_track::at(id, idx), ts, val);
                } } },

        { ROCPROFSYS_CATEGORY_THREAD_PEAK_MEMORY,
          { .default_units = "MB",
            .exists_fn     = [](auto id) { return thread_peak_memory_track::exists(id); },
            .emplace_fn =
                [](auto id, auto& n, auto& u) {
                    thread_peak_memory_track::emplace(id, n, u.c_str());
                },
            .trace_fn =
                [](auto id, auto idx, auto ts, auto val) {
                    TRACE_COUNTER(trait::name<category::thread_peak_memory>::value,
                                  thread_peak_memory_track::at(id, idx), ts, val);
                } } },

        { ROCPROFSYS_CATEGORY_THREAD_CONTEXT_SWITCH,
          { .default_units = "",
            .exists_fn = [](auto id) { return thread_context_switch_track::exists(id); },
            .emplace_fn =
                [](auto id, auto& n, auto& u) {
                    thread_context_switch_track::emplace(id, n, u.c_str());
                },
            .trace_fn =
                [](auto id, auto idx, auto ts, auto val) {
                    TRACE_COUNTER(trait::name<category::thread_context_switch>::value,
                                  thread_context_switch_track::at(id, idx), ts, val);
                } } },

        { ROCPROFSYS_CATEGORY_THREAD_PAGE_FAULT,
          { .default_units = "",
            .exists_fn     = [](auto id) { return thread_page_fault_track::exists(id); },
            .emplace_fn =
                [](auto id, auto& n, auto& u) {
                    thread_page_fault_track::emplace(id, n, u.c_str());
                },
            .trace_fn =
                [](auto id, auto idx, auto ts, auto val) {
                    TRACE_COUNTER(trait::name<category::thread_page_fault>::value,
                                  thread_page_fault_track::at(id, idx), ts, val);
                } } },

        { ROCPROFSYS_CATEGORY_THREAD_HARDWARE_COUNTER,
          { .default_units = "",
            .exists_fn =
                [](auto id) { return thread_hardware_counter_track::exists(id); },
            .emplace_fn =
                [](auto id, auto& n, auto& u) {
                    thread_hardware_counter_track::emplace(id, n, u.c_str());
                },
            .trace_fn =
                [](auto id, auto idx, auto ts, auto val) {
                    TRACE_COUNTER(trait::name<category::thread_hardware_counter>::value,
                                  thread_hardware_counter_track::at(id, idx), ts, val);
                } } },

        { ROCPROFSYS_CATEGORY_COMM_DATA,
          { .default_units = "bytes",
            .exists_fn     = [](auto id) { return comm_data_track::exists(id); },
            .emplace_fn                                                   = [](auto id, auto& n,
                             auto& u) { comm_data_track::emplace(id, n, u.c_str()); },
            .trace_fn =
                [](auto id, auto idx, auto ts, auto val) {
                    TRACE_COUNTER(trait::name<category::comm_data>::value,
                                  comm_data_track::at(id, idx), ts, val);
                } } },

        { ROCPROFSYS_CATEGORY_MPI,
          { .default_units = "bytes",
            .exists_fn     = [](auto id) { return comm_data_track::exists(id); },
            .emplace_fn                                                   = [](auto id, auto& n,
                             auto& u) { comm_data_track::emplace(id, n, u.c_str()); },
            .trace_fn =
                [](auto id, auto idx, auto ts, auto val) {
                    TRACE_COUNTER(trait::name<category::comm_data>::value,
                                  comm_data_track::at(id, idx), ts, val);
                } } }
    };

    const auto track_name = std::string(_pmc.track_name);
    const auto value      = _pmc.value;
    const auto beg_ts     = _pmc.timestamp_ns;
    const auto device_id  = _pmc.device_id;

    auto const track_key =
        std::hash<std::string>{}(track_name + std::to_string(device_id));

    auto const track_it = PMC_TRACK_MAP.find(_pmc.category_enum_id);
    if(track_it != PMC_TRACK_MAP.end())
    {
        const auto& track_info = track_it->second;

        if(!track_info.exists_fn(track_key))
        {
            track_info.emplace_fn(track_key, track_name, track_info.default_units);
        }

        track_info.trace_fn(track_key, 0, beg_ts, value);
    }
    else
    {
        LOG_WARNING("Unknown PMC event category_enum_id: {} for track '{}'",
                    _pmc.category_enum_id, track_name);
    }
}

void
perfetto_processor_t::handle([[maybe_unused]] const gpu_pmc_sample& _gpu_pmc)
{
    const auto  _ts        = _gpu_pmc.timestamp;
    const auto  _device_id = _gpu_pmc.device_id;
    const auto& _em        = _gpu_pmc.enabled_metric;
    const auto& _m         = _gpu_pmc.metric_values;

    // Scalar metrics
    emit_gpu_scalar<amd_smi_gfx_track>(_device_id, _ts, _em.bits.gfx_activity, "GFX Busy",
                                       "%", _m.gfx_activity);
    emit_gpu_scalar<amd_smi_umc_track>(_device_id, _ts, _em.bits.umc_activity,
                                       "UMC Avg. Busy", "%", _m.umc_activity);
    emit_gpu_scalar<amd_smi_mm_track>(_device_id, _ts, _em.bits.mm_activity, "MM Busy",
                                      "%", _m.mm_activity);

    emit_gpu_scalar<amd_smi_temp_track>(
        _device_id, _ts, _em.bits.hotspot_temperature || _em.bits.edge_temperature,
        "Temperature", "deg C",
        _em.bits.hotspot_temperature ? _m.hotspot_temperature : _m.edge_temperature);

    emit_gpu_scalar<amd_smi_power_track>(
        _device_id, _ts, _em.bits.current_socket_power || _em.bits.average_socket_power,
        pmc::readers::gpu::socket_power_track_label(_em), "watts",
        pmc::readers::gpu::select_socket_power(_em, _m));

    emit_gpu_scalar<amd_smi_mem_track>(
        _device_id, _ts, _em.bits.memory_usage, "Memory Usage", "megabytes",
        data_size_cast<megabytes>(bytes{ static_cast<double>(_m.memory_usage) }).count());

    emit_gpu_scalar<amd_smi_sdma_track>(_device_id, _ts, _em.bits.sdma_usage,
                                        "SDMA Usage", "%", _m.sdma_usage);

    emit_gpu_scalar<amd_smi_gfx_clock_track>(_device_id, _ts, _em.bits.gfx_clock,
                                             "GFX Clock", "MHz", _m.gfx_clock_mhz);
    emit_gpu_scalar<amd_smi_mem_clock_track>(_device_id, _ts, _em.bits.mem_clock,
                                             "Memory Clock", "MHz", _m.mem_clock_mhz);

    // Per-XCP VCN busy metrics (MI300)
    if(_em.bits.vcn_busy)
    {
        for(size_t xcp = 0; xcp < _m.xcp_stats.size(); ++xcp)
        {
            emit_xcp_array_metrics<amd_smi_vcn_track>(
                _device_id, _ts, "VCN Busy", _m.xcp_stats[xcp].vcn_busy, xcp,
                [](size_t key, size_t t, double v) {
                    TRACE_COUNTER("device_vcn_activity", amd_smi_vcn_track::at(key, 0), t,
                                  v);
                });
        }
    }

    // Device-level VCN activity (Radeon)
    if(_em.bits.vcn_activity)
    {
        emit_xcp_array_metrics<amd_smi_vcn_track>(
            _device_id, _ts, "VCN Activity", _m.vcn_activity, std::nullopt,
            [](size_t key, size_t t, double v) {
                TRACE_COUNTER("device_vcn_activity", amd_smi_vcn_track::at(key, 0), t, v);
            });
    }

    // Per-XCP JPEG busy metrics (MI300)
    if(_em.bits.jpeg_busy)
    {
        for(size_t xcp = 0; xcp < _m.xcp_stats.size(); ++xcp)
        {
            emit_xcp_array_metrics<amd_smi_jpeg_track>(
                _device_id, _ts, "JPEG Busy", _m.xcp_stats[xcp].jpeg_busy, xcp,
                [](size_t key, size_t t, double v) {
                    TRACE_COUNTER("device_jpeg_activity", amd_smi_jpeg_track::at(key, 0),
                                  t, v);
                });
        }
    }

    // Device-level JPEG activity (Radeon)
    if(_em.bits.jpeg_activity)
    {
        emit_xcp_array_metrics<amd_smi_jpeg_track>(
            _device_id, _ts, "JPEG Activity", _m.jpeg_activity, std::nullopt,
            [](size_t key, size_t t, double v) {
                TRACE_COUNTER("device_jpeg_activity", amd_smi_jpeg_track::at(key, 0), t,
                              v);
            });
    }

    // Grouped interconnect metrics
    if(_em.bits.xgmi)
    {
        emit_xgmi_metrics(_device_id, _ts, _m);
    }
    if(_em.bits.pcie)
    {
        emit_pcie_metrics(_device_id, _ts, _m);
    }
}

void
perfetto_processor_t::handle([[maybe_unused]] const ainic_pmc_sample& _nic_sample)
{
    auto _ts        = _nic_sample.timestamp;
    auto _device_id = _nic_sample.device_id;

    // Helper to create track names
    auto const make_track_name = [&](const char* metric) {
        return fmt::format("NIC [{}] {} (S)", _device_id, metric);
    };

    if(_nic_sample.enabled_metric.bits.rx_rdma_ucast_bytes)
    {
        if(!amd_smi_nic_rx_ucast_bytes_track::exists(_device_id))
        {
            amd_smi_nic_rx_ucast_bytes_track::emplace(
                _device_id, make_track_name("RX RDMA BYTES"), "bytes");
        }
        TRACE_COUNTER(trait::name<category::amd_smi_nic_rx_ucast_bytes>::value,
                      amd_smi_nic_rx_ucast_bytes_track::at(_device_id, 0), _ts,
                      static_cast<double>(_nic_sample.metric_values.rx_rdma_ucast_bytes));
    }

    if(_nic_sample.enabled_metric.bits.tx_rdma_ucast_bytes)
    {
        if(!amd_smi_nic_tx_ucast_bytes_track::exists(_device_id))
        {
            amd_smi_nic_tx_ucast_bytes_track::emplace(
                _device_id, make_track_name("TX RDMA BYTES"), "bytes");
        }
        TRACE_COUNTER(trait::name<category::amd_smi_nic_tx_ucast_bytes>::value,
                      amd_smi_nic_tx_ucast_bytes_track::at(_device_id, 0), _ts,
                      static_cast<double>(_nic_sample.metric_values.tx_rdma_ucast_bytes));
    }

    if(_nic_sample.enabled_metric.bits.rx_rdma_ucast_pkts)
    {
        if(!amd_smi_nic_rx_ucast_pkts_track::exists(_device_id))
        {
            amd_smi_nic_rx_ucast_pkts_track::emplace(
                _device_id, make_track_name("RX RDMA PACKETS"), "packets");
        }
        TRACE_COUNTER(trait::name<category::amd_smi_nic_rx_ucast_pkts>::value,
                      amd_smi_nic_rx_ucast_pkts_track::at(_device_id, 0), _ts,
                      static_cast<double>(_nic_sample.metric_values.rx_rdma_ucast_pkts));
    }

    if(_nic_sample.enabled_metric.bits.tx_rdma_ucast_pkts)
    {
        if(!amd_smi_nic_tx_ucast_pkts_track::exists(_device_id))
        {
            amd_smi_nic_tx_ucast_pkts_track::emplace(
                _device_id, make_track_name("TX RDMA PACKETS"), "packets");
        }
        TRACE_COUNTER(trait::name<category::amd_smi_nic_tx_ucast_pkts>::value,
                      amd_smi_nic_tx_ucast_pkts_track::at(_device_id, 0), _ts,
                      static_cast<double>(_nic_sample.metric_values.tx_rdma_ucast_pkts));
    }

    if(_nic_sample.enabled_metric.bits.rx_rdma_cnp_pkts)
    {
        if(!amd_smi_nic_rx_cnp_pkts_track::exists(_device_id))
        {
            amd_smi_nic_rx_cnp_pkts_track::emplace(
                _device_id, make_track_name("RX CNP PACKETS"), "packets");
        }
        TRACE_COUNTER(trait::name<category::amd_smi_nic_rx_cnp_pkts>::value,
                      amd_smi_nic_rx_cnp_pkts_track::at(_device_id, 0), _ts,
                      static_cast<double>(_nic_sample.metric_values.rx_rdma_cnp_pkts));
    }

    if(_nic_sample.enabled_metric.bits.tx_rdma_cnp_pkts)
    {
        if(!amd_smi_nic_tx_cnp_pkts_track::exists(_device_id))
        {
            amd_smi_nic_tx_cnp_pkts_track::emplace(
                _device_id, make_track_name("TX CNP PACKETS"), "packets");
        }
        TRACE_COUNTER(trait::name<category::amd_smi_nic_tx_cnp_pkts>::value,
                      amd_smi_nic_tx_cnp_pkts_track::at(_device_id, 0), _ts,
                      static_cast<double>(_nic_sample.metric_values.tx_rdma_cnp_pkts));
    }

    if(_nic_sample.enabled_metric.bits.tx_rdma_ack_timeout)
    {
        if(!amd_smi_nic_tx_rdma_ack_timeout_track::exists(_device_id))
        {
            amd_smi_nic_tx_rdma_ack_timeout_track::emplace(
                _device_id, make_track_name("TX ACK TIMEOUT"), "timeouts");
        }
        TRACE_COUNTER(trait::name<category::amd_smi_nic_tx_rdma_ack_timeout>::value,
                      amd_smi_nic_tx_rdma_ack_timeout_track::at(_device_id, 0), _ts,
                      static_cast<double>(_nic_sample.metric_values.tx_rdma_ack_timeout));
    }

    if(_nic_sample.enabled_metric.bits.resp_tx_pkt_seq_err)
    {
        if(!amd_smi_nic_resp_tx_pkt_seq_err_track::exists(_device_id))
        {
            amd_smi_nic_resp_tx_pkt_seq_err_track::emplace(
                _device_id, make_track_name("RESP TX PKT SEQ ERR"), "errors");
        }
        TRACE_COUNTER(trait::name<category::amd_smi_nic_resp_tx_pkt_seq_err>::value,
                      amd_smi_nic_resp_tx_pkt_seq_err_track::at(_device_id, 0), _ts,
                      static_cast<double>(_nic_sample.metric_values.resp_tx_pkt_seq_err));
    }

    if(_nic_sample.enabled_metric.bits.req_rx_pkt_seq_err)
    {
        if(!amd_smi_nic_req_rx_pkt_seq_err_track::exists(_device_id))
        {
            amd_smi_nic_req_rx_pkt_seq_err_track::emplace(
                _device_id, make_track_name("REQ RX PKT SEQ ERR"), "errors");
        }
        TRACE_COUNTER(trait::name<category::amd_smi_nic_req_rx_pkt_seq_err>::value,
                      amd_smi_nic_req_rx_pkt_seq_err_track::at(_device_id, 0), _ts,
                      static_cast<double>(_nic_sample.metric_values.req_rx_pkt_seq_err));
    }

    if(_nic_sample.enabled_metric.bits.req_rx_impl_nak_seq_err)
    {
        if(!amd_smi_nic_req_rx_impl_nak_seq_err_track::exists(_device_id))
        {
            amd_smi_nic_req_rx_impl_nak_seq_err_track::emplace(
                _device_id, make_track_name("REQ RX IMPL NAK SEQ ERR"), "errors");
        }
        TRACE_COUNTER(
            trait::name<category::amd_smi_nic_req_rx_impl_nak_seq_err>::value,
            amd_smi_nic_req_rx_impl_nak_seq_err_track::at(_device_id, 0), _ts,
            static_cast<double>(_nic_sample.metric_values.req_rx_impl_nak_seq_err));
    }
}

void
perfetto_processor_t::handle(const hipfile_pmc_sample& _hipfile_sample)
{
    using hipfile_track = counter_track<category::hipfile>;
    namespace collector = pmc::readers::hipfile;

    const auto _ts        = _hipfile_sample.timestamp;
    const auto _device_id = _hipfile_sample.device_id;
    const auto _enabled   = _hipfile_sample.enabled_metric.value;

    for(const auto& _metric : collector::METRIC_TABLE)
    {
        if((_enabled & (1U << _metric.bit)) == 0U)
        {
            continue;
        }

        auto       _name      = collector::track_name(_device_id, _metric.suffix);
        const auto _track_key = std::hash<std::string>{}(_name);

        if(!hipfile_track::exists(_track_key))
        {
            hipfile_track::emplace(_track_key, _name, _metric.unit);
        }

        TRACE_COUNTER(trait::name<category::hipfile>::value,
                      hipfile_track::at(_track_key, 0), _ts,
                      _metric.value(_hipfile_sample.metric_values));
    }
}

void
perfetto_processor_t::handle([[maybe_unused]] const in_time_sample& _sample)
{
    // Dispatch based on category_enum_id using the category type mapping
    if(!dispatch_in_time_sample(m_track_names, _sample.category_enum_id, _sample,
                                m_use_annotations))
    {
        LOG_DEBUG("Unknown in_time_sample category_enum_id: {}, using user category",
                  _sample.category_enum_id);
        write_in_time_sample_data(m_track_names, category::user{}, _sample,
                                  m_use_annotations);
    }
}

template <typename CategoryT>
void
perfetto_processor_t::emit_kfd_event(const kfd_sample& sample)
{
    const auto track_name = std::string(sample.track_name);
    const auto name       = sample.name;
    const auto track_hash = std::hash<std::string>{}(track_name);
    auto       track      = get_track(m_track_names, CategoryT{}, track_name, track_hash);

    auto add_annotations = [&](::perfetto::EventContext ctx) {
        if(!m_use_annotations)
        {
            return;
        }

        std::vector<annotation_entry> annotations = {
            { .key = "begin_ns", .value = sample.start_timestamp },
            { .key = "end_ns", .value = sample.end_timestamp },
        };

        auto const args = process_arguments_string(sample.args_str);
        for(const auto& arg : args)
        {
            annotations.push_back({ .key = arg.arg_name, .value = arg.arg_value });
        }

        annotate_perfetto(ctx, annotations);
    };

    if(sample.start_timestamp == sample.end_timestamp)
    {
        const ::perfetto::DynamicString dynamic_name{ name.data(), name.size() };
        TRACE_EVENT_INSTANT(trait::name<CategoryT>::value, dynamic_name, track,
                            sample.start_timestamp, add_annotations);
    }
    else
    {
        core::perfetto::push_perfetto_track(CategoryT{}, name.data(), track,
                                            sample.start_timestamp, add_annotations);
        core::perfetto::pop_perfetto_track(CategoryT{}, name.data(), track,
                                           sample.end_timestamp);
    }
}

void
perfetto_processor_t::handle_kfd_page_fault(const kfd_sample& sample)
{
    emit_kfd_event<category::rocm_kfd_page_fault>(sample);

    m_unified_memory_fault_counts[sample.device_id]++;

    if(!unified_memory_fault_rate_track::exists(sample.device_id))
    {
        auto const track_name =
            fmt::format("Unified Memory Page Faults [Device {}]", sample.device_id);
        unified_memory_fault_rate_track::emplace(
            sample.device_id, track_name, "faults",
            trait::name<category::unified_memory_fault_rate>::value);
    }
    TRACE_COUNTER(trait::name<category::unified_memory_fault_rate>::value,
                  unified_memory_fault_rate_track::at(sample.device_id, 0),
                  sample.end_timestamp,
                  static_cast<double>(m_unified_memory_fault_counts[sample.device_id]));
}

void
perfetto_processor_t::handle_kfd_page_migrate(const kfd_sample& sample)
{
    emit_kfd_event<category::rocm_kfd_page_migrate>(sample);

    const std::uint64_t duration_ns = (sample.end_timestamp >= sample.start_timestamp)
                                          ? sample.end_timestamp - sample.start_timestamp
                                          : 0;
    if(duration_ns == 0)
    {
        return;
    }

    auto gpu_node_id =
        resolve_kfd_migration_gpu_bucket(sample.args_str, m_kfd_node_type_cache);
    if(!gpu_node_id.has_value())
    {
        LOG_TRACE("Failed to resolve unified memory migration throughput track for KFD "
                  "migration args '{}'",
                  sample.args_str);
        return;
    }

    // Convert KFD node_id to GPU index so "Device N" matches page-fault tracks.
    auto const gpu_index_it = m_kfd_node_to_gpu_index_cache.find(*gpu_node_id);
    if(gpu_index_it == m_kfd_node_to_gpu_index_cache.end())
    {
        LOG_TRACE("KFD node {} has no associated GPU device index; skipping "
                  "unified memory migration throughput sample",
                  *gpu_node_id);
        return;
    }
    const auto gpu_device_index = gpu_index_it->second;

    if(!unified_memory_migration_throughput_track::exists(gpu_device_index))
    {
        auto const track_name = fmt::format(
            "Unified Memory Migration Throughput [Device {}]", gpu_device_index);
        unified_memory_migration_throughput_track::emplace(
            gpu_device_index, track_name, "GB/s",
            trait::name<category::unified_memory_migration_throughput>::value);
    }

    // bytes / ns == GB/s (decimal)
    const double migration_throughput_gbps =
        sample.value / static_cast<double>(duration_ns);
    TRACE_COUNTER(trait::name<category::unified_memory_migration_throughput>::value,
                  unified_memory_migration_throughput_track::at(gpu_device_index, 0),
                  sample.end_timestamp, migration_throughput_gbps);
}

void
perfetto_processor_t::handle(const kfd_sample& sample)
{
    using handler_fn = void (perfetto_processor_t::*)(const kfd_sample&);

    static const std::array<std::pair<std::string_view, handler_fn>, 8> k_dispatch{ {
        { trait::name<category::rocm_kfd_page_fault>::value,
          &perfetto_processor_t::handle_kfd_page_fault },
        { trait::name<category::rocm_kfd_page_migrate>::value,
          &perfetto_processor_t::handle_kfd_page_migrate },
        { trait::name<category::rocm_kfd_queue>::value,
          &perfetto_processor_t::emit_kfd_event<category::rocm_kfd_queue> },
        { trait::name<category::rocm_kfd_event_queue>::value,
          &perfetto_processor_t::emit_kfd_event<category::rocm_kfd_event_queue> },
        { trait::name<category::rocm_kfd_event_unmap_from_gpu>::value,
          &perfetto_processor_t::emit_kfd_event<
              category::rocm_kfd_event_unmap_from_gpu> },
        { trait::name<category::rocm_kfd_event_dropped_events>::value,
          &perfetto_processor_t::emit_kfd_event<
              category::rocm_kfd_event_dropped_events> },
        { trait::name<category::rocm_kfd_event_page_fault>::value,
          &perfetto_processor_t::emit_kfd_event<category::rocm_kfd_event_page_fault> },
        { trait::name<category::rocm_kfd_event_page_migrate>::value,
          &perfetto_processor_t::emit_kfd_event<category::rocm_kfd_event_page_migrate> },
    } };

    const auto entry = std::ranges::find_if(
        k_dispatch, [&](const auto& row) { return row.first == sample.category; });
    if(entry == k_dispatch.end())
    {
        LOG_WARNING("Unknown KFD category: {}", sample.category);
        return;
    }
    (this->*entry->second)(sample);
}
}  // namespace rocprofsys::trace_cache
