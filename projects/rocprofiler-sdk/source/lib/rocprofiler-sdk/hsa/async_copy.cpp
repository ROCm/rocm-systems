// MIT License
//
// Copyright (c) 2023-2026 Advanced Micro Devices, Inc. All rights reserved.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
// THE SOFTWARE.

#include "lib/rocprofiler-sdk/hsa/async_copy.hpp"
#include "lib/common/defines.hpp"
#include "lib/common/environment.hpp"
#include "lib/common/logging.hpp"
#include "lib/common/scope_destructor.hpp"
#include "lib/common/static_object.hpp"
#include "lib/common/synchronized.hpp"
#include "lib/common/utility.hpp"
#include "lib/rocprofiler-sdk/agent.hpp"
#include "lib/rocprofiler-sdk/context/context.hpp"
#include "lib/rocprofiler-sdk/hsa/hsa.hpp"
#include "lib/rocprofiler-sdk/hsa/signal_pool.hpp"
#include "lib/rocprofiler-sdk/range_replay/range_state.hpp"
#include "lib/rocprofiler-sdk/range_replay/replay_callbacks.hpp"
#include "lib/rocprofiler-sdk/registration.hpp"
#include "lib/rocprofiler-sdk/tracing/fwd.hpp"
#include "lib/rocprofiler-sdk/tracing/profiling_time.hpp"
#include "lib/rocprofiler-sdk/tracing/tracing.hpp"

#include <rocprofiler-sdk/callback_tracing.h>
#include <rocprofiler-sdk/external_correlation.h>
#include <rocprofiler-sdk/fwd.h>
#include <rocprofiler-sdk/hsa/api_id.h>
#include <rocprofiler-sdk/hsa/table_id.h>
#include <rocprofiler-sdk/cxx/constants.hpp>
#include <rocprofiler-sdk/cxx/hash.hpp>
#include <rocprofiler-sdk/cxx/operators.hpp>

#include <hsa/hsa.h>

#include <chrono>
#include <cstdlib>
#include <mutex>
#include <type_traits>
#include <unordered_map>
#include <utility>

#define ROCPROFILER_LIB_ROCPROFILER_HSA_ASYNC_COPY_CPP_IMPL 1

// template specializations
#include "hsa.def.cpp"

namespace rocprofiler
{
namespace hsa
{
namespace async_copy
{
namespace
{
class copy_time_cache
{
public:
    using value_type = copy_time_t;

    void create(hsa_signal_t signal);
    void retain(hsa_signal_t signal);
    void release(hsa_signal_t signal);
    void record(hsa_signal_t signal, hsa_status_t status, hsa_amd_profiling_async_copy_time_t time);
    std::optional<value_type> find(hsa_signal_t signal) const;
    void                      clear();

    auto lock_lifetime() { return std::unique_lock<std::recursive_mutex>{m_lifetime_mutex}; }

private:
    struct entry
    {
        size_t                    references = 1;
        std::optional<value_type> time       = std::nullopt;
    };

    using map_type                                  = std::unordered_map<hsa_signal_t, entry>;
    common::Synchronized<map_type> m_data           = {};
    std::recursive_mutex           m_lifetime_mutex = {};
};

void
copy_time_cache::create(hsa_signal_t signal)
{
    m_data.wlock([signal](map_type& data) { data.erase(signal); });
}

void
copy_time_cache::retain(hsa_signal_t signal)
{
    m_data.wlock([signal](map_type& data) {
        ++data.try_emplace(signal, entry{0, std::nullopt}).first->second.references;
    });
}

void
copy_time_cache::release(hsa_signal_t signal)
{
    m_data.wlock([signal](map_type& data) {
        if(auto itr = data.find(signal); itr != data.end())
        {
            if(--itr->second.references == 0) data.erase(itr);
        }
    });
}

void
copy_time_cache::record(hsa_signal_t                        signal,
                        hsa_status_t                        status,
                        hsa_amd_profiling_async_copy_time_t time)
{
    m_data.wlock([=](map_type& data) {
        auto& value = data[signal].time;
        if(!value || value->first != HSA_STATUS_SUCCESS ||
           (status == HSA_STATUS_SUCCESS && time.end >= value->second.end))
            value = value_type{status, time};
    });
}

std::optional<copy_time_cache::value_type>
copy_time_cache::find(hsa_signal_t signal) const
{
    return m_data.rlock([signal](const map_type& data) -> std::optional<value_type> {
        if(auto itr = data.find(signal); itr != data.end()) return itr->second.time;
        return std::nullopt;
    });
}

void
copy_time_cache::clear()
{
    m_data.wlock([](map_type& data) { data.clear(); });
}

using context_t              = context::context;
using context_array_t        = common::container::small_vector<const context_t*>;
using external_corr_id_map_t = tracing::external_correlation_id_map_t;

template <size_t OpIdx>
struct async_copy_info;

#define SPECIALIZE_ASYNC_COPY_INFO(DIRECTION)                                                      \
    template <>                                                                                    \
    struct async_copy_info<ROCPROFILER_MEMORY_COPY_##DIRECTION>                                    \
    {                                                                                              \
        static constexpr auto operation_idx = ROCPROFILER_MEMORY_COPY_##DIRECTION;                 \
        static constexpr auto name          = "MEMORY_COPY_" #DIRECTION;                           \
    };

SPECIALIZE_ASYNC_COPY_INFO(NONE)
SPECIALIZE_ASYNC_COPY_INFO(HOST_TO_HOST)
SPECIALIZE_ASYNC_COPY_INFO(HOST_TO_DEVICE)
SPECIALIZE_ASYNC_COPY_INFO(DEVICE_TO_HOST)
SPECIALIZE_ASYNC_COPY_INFO(DEVICE_TO_DEVICE)

#undef SPECIALIZE_ASYNC_COPY_INFO

template <size_t Idx, size_t... IdxTail>
const char*
name_by_id(const uint32_t id, std::index_sequence<Idx, IdxTail...>)
{
    if(Idx == id) return async_copy_info<Idx>::name;
    if constexpr(sizeof...(IdxTail) > 0)
        return name_by_id(id, std::index_sequence<IdxTail...>{});
    else
        return nullptr;
}

template <size_t Idx, size_t... IdxTail>
uint32_t
id_by_name(const char* name, std::index_sequence<Idx, IdxTail...>)
{
    if(std::string_view{async_copy_info<Idx>::name} == std::string_view{name})
        return async_copy_info<Idx>::operation_idx;
    if constexpr(sizeof...(IdxTail) > 0)
        return id_by_name(name, std::index_sequence<IdxTail...>{});
    else
        return ROCPROFILER_MEMORY_COPY_LAST;
}

template <size_t... Idx>
void
get_ids(std::vector<uint32_t>& _id_list, std::index_sequence<Idx...>)
{
    auto _emplace = [](auto& _vec, uint32_t _v) {
        if(_v < static_cast<uint32_t>(ROCPROFILER_MEMORY_COPY_LAST)) _vec.emplace_back(_v);
    };

    (_emplace(_id_list, async_copy_info<Idx>::operation_idx), ...);
}

template <size_t... Idx>
void
get_names(std::vector<const char*>& _name_list, std::index_sequence<Idx...>)
{
    auto _emplace = [](auto& _vec, const char* _v) {
        if(_v != nullptr && strnlen(_v, 1) > 0) _vec.emplace_back(_v);
    };

    (_emplace(_name_list, async_copy_info<Idx>::name), ...);
}

bool
context_filter(const context::context* ctx)
{
    auto has_buffered = (ctx->buffered_tracer &&
                         (ctx->buffered_tracer->domains(ROCPROFILER_BUFFER_TRACING_MEMORY_COPY)));

    auto has_callback = (ctx->callback_tracer &&
                         (ctx->callback_tracer->domains(ROCPROFILER_CALLBACK_TRACING_MEMORY_COPY)));

    return (has_buffered || has_callback);
}

struct traced_copy_data
{
    using timestamp_t     = rocprofiler_timestamp_t;
    using callback_data_t = rocprofiler_callback_tracing_memory_copy_data_t;
    using buffered_data_t = rocprofiler_buffer_tracing_memory_copy_record_t;

    rocprofiler_agent_id_t              dst_agent    = sdk::null_agent_id;
    rocprofiler_agent_id_t              src_agent    = sdk::null_agent_id;
    rocprofiler_address_t               dst_address  = {.value = 0};
    rocprofiler_address_t               src_address  = {.value = 0};
    rocprofiler_memory_copy_operation_t direction    = ROCPROFILER_MEMORY_COPY_NONE;
    uint64_t                            bytes_copied = 0;
    tracing::tracing_data               tracing_data = {};

    callback_data_t get_callback_data(timestamp_t _beg = 0, timestamp_t _end = 0) const;
    buffered_data_t get_buffered_record(const context_t*               _ctx,
                                        const context::correlation_id* _corr_id,
                                        timestamp_t                    _beg = 0,
                                        timestamp_t                    _end = 0) const;
};

using traced_copy_data_vec_t = common::container::small_vector<traced_copy_data, 1>;

struct async_copy_data
{
    using pooled_signal_t = common::container::pool_object<signal_t>;

    hsa_signal_t             orig_signal        = {};
    hsa_signal_t             rocp_signal        = {};
    pooled_signal_t*         rocp_pooled_signal = nullptr;
    rocprofiler_thread_id_t  tid                = common::get_tid();
    uint64_t                 start_ts           = 0;
    context::correlation_id* correlation_id     = nullptr;
    traced_copy_data_vec_t   traced_copies      = {};

    auto get_lock() { return std::make_unique<std::unique_lock<std::mutex>>(m_mtx); }

private:
    std::mutex m_mtx = {};
};

/**
 * @brief Builds the callback payload for one logical copy described by a traced signal.
 */
traced_copy_data::callback_data_t
traced_copy_data::get_callback_data(timestamp_t _beg, timestamp_t _end) const
{
    ROCP_FATAL_IF(direction == ROCPROFILER_MEMORY_COPY_NONE) << "direction has not been set";

    return common::init_public_api_struct(callback_data_t{},
                                          _beg,
                                          _end,
                                          dst_agent,
                                          src_agent,
                                          bytes_copied,
                                          dst_address,
                                          src_address);
}

/**
 * @brief Builds the buffered tracing record for one logical copy.
 */
traced_copy_data::buffered_data_t
traced_copy_data::get_buffered_record(const context_t*               _ctx,
                                      const context::correlation_id* _corr_id,
                                      timestamp_t                    _beg,
                                      timestamp_t                    _end) const
{
    ROCP_FATAL_IF(direction == ROCPROFILER_MEMORY_COPY_NONE) << "direction has not been set";
    ROCP_FATAL_IF(_corr_id == nullptr) << "correlation id has not been set";

    auto _external_corr_id =
        (_ctx) ? tracing_data.external_correlation_ids.at(_ctx) : context::null_user_data;
    auto _async_corr_id = rocprofiler_async_correlation_id_t{_corr_id->internal, _external_corr_id};

    return common::init_public_api_struct(buffered_data_t{},
                                          ROCPROFILER_BUFFER_TRACING_MEMORY_COPY,
                                          direction,
                                          _async_corr_id,
                                          _corr_id->thread_idx,
                                          _beg,
                                          _end,
                                          dst_agent,
                                          src_agent,
                                          bytes_copied,
                                          dst_address,
                                          src_address);
}

struct active_signals
{
    active_signals();
    ~active_signals()                         = default;
    active_signals(const active_signals&)     = delete;
    active_signals(active_signals&&) noexcept = delete;
    active_signals& operator=(const active_signals&) = delete;
    active_signals& operator=(active_signals&&) noexcept = delete;

    void create();   // create hsa signal
    void destroy();  // destroy hsa signal
    // Wait for outstanding signal completion callbacks. Returns number of in-flight records if
    // timeout is hit
    uint64_t sync(const uint64_t timeout_ns);
    void     fetch_add(int v);    // increment hsa signal value
    void     fetch_sub(int v);    // decrement hsa signal value
    uint64_t peek_count() const;  // Peek hsa signal value

private:
    hsa_signal_t         m_signal = {.handle = 0};
    std::atomic<int64_t> m_count  = 0;
};

active_signals::active_signals()
{
    // only create if not started finalization
    if(registration::get_fini_status() == 0) create();
}

void
active_signals::create()
{
    if(m_signal.handle != 0) return;

    // function pointer may be null during unit testing
    if(hsa::get_hsa_ref_count() > 0 && get_core_table()->hsa_signal_create_fn)
    {
        ROCP_HSA_TABLE_CALL(ERROR,
                            get_core_table()->hsa_signal_create_fn(0, 0, nullptr, &m_signal));
    }
}

void
active_signals::destroy()
{
    if(m_signal.handle == 0) return;

    // function pointer may be null during unit testing
    if(hsa::get_hsa_ref_count() > 0 && get_core_table()->hsa_signal_destroy_fn)
    {
        ROCP_HSA_TABLE_CALL(ERROR, get_core_table()->hsa_signal_destroy_fn(m_signal));
        m_signal.handle = 0;
    }
}

uint64_t
active_signals::sync(const uint64_t timeout_ns)
{
    if(m_signal.handle == 0) return 0;

#if defined(ROCPROFILER_CI_STRICT_TIMESTAMPS) && ROCPROFILER_CI_STRICT_TIMESTAMPS > 0
    constexpr auto timeout_sec = std::chrono::seconds{5};
#else
    // wait a maximum of thirty seconds
    constexpr auto timeout_sec = std::chrono::seconds{30};
#endif
    const auto timeout =
        timeout_ns == 0 ? std::chrono::duration_cast<std::chrono::nanoseconds>(timeout_sec).count()
                        : std::chrono::nanoseconds{timeout_ns}.count();

    if(m_count.load() > 0)
    {
        auto _cnt_beg      = m_count.load();
        auto _signal_value = get_core_table()->hsa_signal_wait_scacquire_fn(
            m_signal, HSA_SIGNAL_CONDITION_LT, 1, timeout, HSA_WAIT_STATE_ACTIVE);
        auto _cnt_end = m_count.load();
        if(_signal_value != 0)
        {
            ROCP_CI_LOG_IF(WARNING, _cnt_end > 0)
                << "rocprofiler-sdk timed out after " << timeout_sec.count()
                << " seconds waiting for " << _cnt_beg
                << " completion callbacks from HSA for async memory copy tracing. " << _cnt_end
                << " completion callbacks were not delivered";
        }
        return _cnt_end > 0 ? static_cast<uint64_t>(_cnt_end) : 0;
    }

    return 0;
}

void
active_signals::fetch_add(int v)
{
    create();
    if(m_signal.handle == 0) return;

    m_count.fetch_add(1);
    get_core_table()->hsa_signal_add_screlease_fn(m_signal, v);
}

void
active_signals::fetch_sub(int v)
{
    if(m_signal.handle == 0) return;

    auto _cnt = m_count.load();
    ROCP_CI_LOG_IF(WARNING, _cnt == 0) << "active_signals count (currently = 0) was requested to "
                                          "decrement more times than it was incremented";

    if(_cnt > 0) m_count.fetch_sub(1);
    get_core_table()->hsa_signal_subtract_screlease_fn(m_signal, v);
}

uint64_t
active_signals::peek_count() const
{
    const auto _cnt = m_count.load(std::memory_order_relaxed);
    return _cnt >= 0 ? static_cast<uint64_t>(_cnt) : 0;
}

active_signals*
get_active_signals()
{
    static auto*& _v = common::static_object<active_signals>::construct();
    return _v;
}

/**
 * @brief Copy times and application references for completion signals in the current HSA instance.
 */
copy_time_cache*
get_copy_time_cache()
{
    static auto*& _v = common::static_object<copy_time_cache>::construct();
    return _v;
}

struct copy_metadata
{
    rocprofiler_agent_id_t              dst_agent = sdk::null_agent_id;
    rocprofiler_agent_id_t              src_agent = sdk::null_agent_id;
    rocprofiler_memory_copy_operation_t direction = ROCPROFILER_MEMORY_COPY_NONE;
};

bool
async_copy_handler(hsa_signal_value_t, void* arg);

/**
 * @brief Resolves rocprofiler agent ids and copy direction from HSA agents.
 *
 * When both HSA agents are GPU type, the agent handles alone are not sufficient to determine
 * the true transfer direction. OpenMP RTL (libomptarget) pins host memory and registers it
 * under a GPU agent, causing HSA to report src_agent == dst_agent (both GPU) even for
 * HOST<->DEVICE transfers, while a peer copy passes two different GPU agents. In that case,
 * hsa_amd_pointer_info is used to classify each pointer as host or device memory
 * (ROCM-9863, ROCM-30981).
 */
copy_metadata
get_copy_metadata(hsa_agent_t      _hsa_dst_agent,
                  hsa_agent_t      _hsa_src_agent,
                  const void*      _dst_address,
                  const void*      _src_address,
                  bool             _pointers_are_direct,
                  std::string_view _name)
{
    auto        _copy_meta      = copy_metadata{};
    const auto* _rocp_dst_agent = agent::get_rocprofiler_agent(_hsa_dst_agent);
    const auto* _rocp_src_agent = agent::get_rocprofiler_agent(_hsa_src_agent);

    if(_rocp_dst_agent && _rocp_src_agent)
    {
        _copy_meta.src_agent = _rocp_src_agent->id;
        _copy_meta.dst_agent = _rocp_dst_agent->id;

        if(_rocp_src_agent->type == ROCPROFILER_AGENT_TYPE_CPU)
        {
            if(_rocp_dst_agent->type == ROCPROFILER_AGENT_TYPE_CPU)
                _copy_meta.direction = ROCPROFILER_MEMORY_COPY_HOST_TO_HOST;
            else if(_rocp_dst_agent->type == ROCPROFILER_AGENT_TYPE_GPU)
                _copy_meta.direction = ROCPROFILER_MEMORY_COPY_HOST_TO_DEVICE;
            else
                ROCP_CI_LOG(WARNING)
                    << _name << " had an unhandled destination type: " << _rocp_dst_agent->type;
        }
        else if(_rocp_src_agent->type == ROCPROFILER_AGENT_TYPE_GPU)
        {
            if(_rocp_dst_agent->type == ROCPROFILER_AGENT_TYPE_CPU)
                _copy_meta.direction = ROCPROFILER_MEMORY_COPY_DEVICE_TO_HOST;
            else if(_rocp_dst_agent->type == ROCPROFILER_AGENT_TYPE_GPU)
            {
                // hsa_amd_pointer_info reports what each pointer actually is:
                //   HSA_EXT_POINTER_TYPE_UNKNOWN - unregistered host memory
                //   HSA_EXT_POINTER_TYPE_LOCKED  - pinned host memory; agentOwner is the
                //                                  agent it was locked for, may be a GPU
                //   everything else              - ROCr allocation owned by agentOwner
                //
                // ROCM-9863: OpenMP offload transfers reported as DEVICE_TO_DEVICE.
                // ROCM-30981: peer copies reported as HOST_TO_DEVICE / DEVICE_TO_HOST
                // because agentOwner was compared against an agent handle of the copy
                // rather than classified on its own.
                auto _src_info = hsa_amd_pointer_info_t{};
                auto _dst_info = hsa_amd_pointer_info_t{};
                _src_info.size = sizeof(hsa_amd_pointer_info_t);
                _dst_info.size = sizeof(hsa_amd_pointer_info_t);

                auto* _ptr_info_fn = get_amd_ext_table()->hsa_amd_pointer_info_fn;

                bool _src_query_ok = false;
                bool _dst_query_ok = false;
                if(_ptr_info_fn)
                {
                    _src_query_ok =
                        (_ptr_info_fn(_src_address, &_src_info, nullptr, nullptr, nullptr) ==
                         HSA_STATUS_SUCCESS);
                    _dst_query_ok =
                        (_ptr_info_fn(_dst_address, &_dst_info, nullptr, nullptr, nullptr) ==
                         HSA_STATUS_SUCCESS);
                }

                struct pointer_classification
                {
                    bool                       is_device = true;
                    const rocprofiler_agent_t* owner     = nullptr;
                };

                auto _classify_pointer = [](bool _query_ok, const hsa_amd_pointer_info_t& _info) {
                    auto _result = pointer_classification{};

                    // both HSA agents are GPUs, so assume device memory when the
                    // allocation cannot be inspected
                    if(!_query_ok) return _result;

                    // locked and unknown pointers are host memory regardless of
                    // agentOwner, which is the agent the memory was locked for
                    if(_info.type == HSA_EXT_POINTER_TYPE_UNKNOWN ||
                       _info.type == HSA_EXT_POINTER_TYPE_LOCKED)
                    {
                        _result.is_device = false;
                        return _result;
                    }

                    if(_info.agentOwner.handle != 0)
                        _result.owner = agent::get_rocprofiler_agent(_info.agentOwner);

                    _result.is_device = (_result.owner == nullptr) ||
                                        (_result.owner->type == ROCPROFILER_AGENT_TYPE_GPU);
                    return _result;
                };

                auto _get_device_owner = [](bool                          _query_ok,
                                            const hsa_amd_pointer_info_t& _info,
                                            const pointer_classification& _classification)
                    -> const rocprofiler_agent_t* {
                    if(!_query_ok || _info.agentOwner.handle == 0) return nullptr;

                    switch(_info.type)
                    {
                        case HSA_EXT_POINTER_TYPE_HSA:
                        case HSA_EXT_POINTER_TYPE_IPC:
                        case HSA_EXT_POINTER_TYPE_GRAPHICS: break;
                        default: return nullptr;
                    }

                    return (_classification.owner &&
                            _classification.owner->type == ROCPROFILER_AGENT_TYPE_GPU)
                               ? _classification.owner
                               : nullptr;
                };

                const auto _src_classification = _classify_pointer(_src_query_ok, _src_info);
                const auto _dst_classification = _classify_pointer(_dst_query_ok, _dst_info);

                if(!_src_classification.is_device && _dst_classification.is_device)
                    _copy_meta.direction = ROCPROFILER_MEMORY_COPY_HOST_TO_DEVICE;
                else if(_src_classification.is_device && !_dst_classification.is_device)
                    _copy_meta.direction = ROCPROFILER_MEMORY_COPY_DEVICE_TO_HOST;
                else
                    _copy_meta.direction = ROCPROFILER_MEMORY_COPY_DEVICE_TO_DEVICE;

                // P2P agents may be ordered for SDMA routing instead of pointer direction.
                // Reorder only when direct pointer owners prove the same pair is reversed.
                if(_pointers_are_direct &&
                   _copy_meta.direction == ROCPROFILER_MEMORY_COPY_DEVICE_TO_DEVICE)
                {
                    const auto* _src_owner =
                        _get_device_owner(_src_query_ok, _src_info, _src_classification);
                    const auto* _dst_owner =
                        _get_device_owner(_dst_query_ok, _dst_info, _dst_classification);

                    if(_src_owner && _dst_owner &&
                       _copy_meta.src_agent.handle != _copy_meta.dst_agent.handle &&
                       _src_owner->id.handle == _copy_meta.dst_agent.handle &&
                       _dst_owner->id.handle == _copy_meta.src_agent.handle)
                        std::swap(_copy_meta.src_agent, _copy_meta.dst_agent);
                }
            }
            else
                ROCP_CI_LOG(WARNING)
                    << _name << " had an unhandled destination type: " << _rocp_dst_agent->type;
        }
        else
        {
            ROCP_CI_LOG(WARNING) << _name
                                 << " had an unhandled source type: " << _rocp_src_agent->type;
        }
    }
    else
    {
        ROCP_ERROR_IF(!_rocp_src_agent)
            << "failed to find source rocprofiler agent for hsa agent with handle="
            << _hsa_src_agent.handle;
        ROCP_ERROR_IF(!_rocp_dst_agent)
            << "failed to find destination rocprofiler agent for hsa agent with handle="
            << _hsa_dst_agent.handle;
    }

    return _copy_meta;
}

/**
 * @brief Declines an open range replay range when this copy writes device memory.
 *
 * A copy that writes device memory while a range is open on that agent writes state the recorded
 * dispatch sequence does not contain, so a replayed pass would run without it. Callers invoke
 * this before deciding whether anything traces the copy, because the decline must happen whether
 * or not anything is tracing memory copies.
 */
void
note_range_replay_device_write(const copy_metadata& _copy_meta)
{
    if(range_replay::any_range_open() &&
       (_copy_meta.direction == ROCPROFILER_MEMORY_COPY_HOST_TO_DEVICE ||
        _copy_meta.direction == ROCPROFILER_MEMORY_COPY_DEVICE_TO_DEVICE))
        range_replay::note_device_write(_copy_meta.dst_agent.handle);
}

/**
 * @brief Fills a logical copy record and captures the tracing contexts interested in it.
 */
bool
populate_traced_copy_data(traced_copy_data&     _traced_copy,
                          const copy_metadata&  _copy_meta,
                          uint64_t              _bytes_copied,
                          rocprofiler_address_t _dst_address,
                          rocprofiler_address_t _src_address)
{
    if(_copy_meta.direction == ROCPROFILER_MEMORY_COPY_NONE) return false;

    _traced_copy.dst_agent    = _copy_meta.dst_agent;
    _traced_copy.src_agent    = _copy_meta.src_agent;
    _traced_copy.direction    = _copy_meta.direction;
    _traced_copy.bytes_copied = _bytes_copied;
    _traced_copy.dst_address  = _dst_address;
    _traced_copy.src_address  = _src_address;

    tracing::populate_contexts(ROCPROFILER_CALLBACK_TRACING_MEMORY_COPY,
                               ROCPROFILER_BUFFER_TRACING_MEMORY_COPY,
                               _traced_copy.direction,
                               _traced_copy.tracing_data);

    return !_traced_copy.tracing_data.empty();
}

/**
 * @brief Creates the rocprofiler-owned completion signal and installs its async handler.
 */
bool
create_async_copy_signal(async_copy_data* _data)
{
    constexpr auto _completion_signal_val = hsa_signal_value_t{1};
    auto*          _signal_pool           = get_signal_pool();

    if(!_signal_pool)
    {
        ROCP_ERROR << "failed to get the HSA signal pool";
        return false;
    }

    auto& _pooled_signal = _signal_pool->acquire();

    // A released pool entry retains its HSA handle. Only construct empty entries and reset the
    // signal value explicitly before installing this submission's handler.
    if(_pooled_signal.get().value.handle == 0)
        construct_hsa_signal(_pooled_signal.get(), 0, 0, nullptr, 0);

    ROCP_FATAL_IF(!_pooled_signal.in_use() || _pooled_signal.get().value.handle == 0)
        << "acquired an invalid pooled async-copy signal";

    _data->rocp_pooled_signal = &_pooled_signal;
    _data->rocp_signal        = _pooled_signal.get().value;

    get_core_table()->hsa_signal_store_screlease_fn(_data->rocp_signal, _completion_signal_val);

    auto _status = get_amd_ext_table()->hsa_amd_signal_async_handler_fn(_data->rocp_signal,
                                                                        HSA_SIGNAL_CONDITION_LT,
                                                                        _completion_signal_val,
                                                                        async_copy_handler,
                                                                        _data);

    if(_status != HSA_STATUS_SUCCESS)
    {
        ROCP_ERROR << "hsa_amd_signal_async_handler returned non-zero error code " << _status;

        ROCP_WARNING_IF(!_data->rocp_pooled_signal->release())
            << "failed to release pooled signal after async handler registration failed";
        _data->rocp_pooled_signal = nullptr;
        _data->rocp_signal        = {};
        return false;
    }

    return true;
}

/**
 * @brief Releases the rocprofiler-owned signal for reuse after its async handler completes.
 */
void
release_async_copy_signal(async_copy_data* _data)
{
    if(!_data || !_data->rocp_pooled_signal) return;

    ROCP_WARNING_IF(!_data->rocp_pooled_signal->release())
        << "failed to release pooled async-copy signal";
    _data->rocp_pooled_signal = nullptr;
    _data->rocp_signal        = {};
}

/**
 * @brief Tears down an incomplete intercepted submission and refreshes its pooled signal.
 */
void
destroy_async_copy_data(async_copy_data* _data)
{
    if(!_data) return;

    if(_data->rocp_pooled_signal)
    {
        if(_data->rocp_signal.handle != 0 && get_core_table()->hsa_signal_destroy_fn)
        {
            ROCP_HSA_TABLE_CALL(ERROR, get_core_table()->hsa_signal_destroy_fn(_data->rocp_signal));
            _data->rocp_pooled_signal->get().value = {};
            construct_hsa_signal(_data->rocp_pooled_signal->get(), 0, 0, nullptr, 0);
        }

        release_async_copy_signal(_data);
    }

    delete _data;
}

/**
 * @brief Emits enter callbacks and external correlation ids for all logical copies on a signal.
 */
void
initialize_async_copy_tracing(async_copy_data* _data)
{
    ROCP_FATAL_IF(_data == nullptr || _data->correlation_id == nullptr)
        << "async copy tracing requires valid correlation data";

    auto _thread_id = _data->correlation_id->thread_idx;

    for(auto& _copy : _data->traced_copies)
    {
        tracing::populate_external_correlation_ids(
            _copy.tracing_data.external_correlation_ids,
            _thread_id,
            ROCPROFILER_EXTERNAL_CORRELATION_REQUEST_MEMORY_COPY,
            _copy.direction,
            _data->correlation_id->internal);

        if(!_copy.tracing_data.callback_contexts.empty())
        {
            auto _tracer_data = _copy.get_callback_data();

            tracing::execute_phase_enter_callbacks(_copy.tracing_data.callback_contexts,
                                                   _thread_id,
                                                   _data->correlation_id->internal,
                                                   _copy.tracing_data.external_correlation_ids,
                                                   _data->correlation_id->ancestor,
                                                   ROCPROFILER_CALLBACK_TRACING_MEMORY_COPY,
                                                   _copy.direction,
                                                   _tracer_data);
        }
    }
}

bool
async_copy_handler(hsa_signal_value_t, void* arg)
{
    // if we have fully finalized, delete the data and return
    if(registration::get_fini_status() > 0)
    {
        auto* _data = static_cast<async_copy_data*>(arg);
        delete _data;
        return false;
    }

    auto  ts               = common::timestamp_ns();
    auto* _data            = static_cast<async_copy_data*>(arg);
    auto  _lk              = _data->get_lock();
    auto  copy_time        = hsa_amd_profiling_async_copy_time_t{};
    auto  copy_time_status = get_amd_ext_table()->hsa_amd_profiling_get_async_copy_time_fn(
        _data->rocp_signal, &copy_time);

    auto _profile_time = tracing::profiling_time{copy_time_status, copy_time.start, copy_time.end};

    // Keep the active-signal count nonzero until all handler-owned state, including the pooled
    // signal, has been released. Finalization waits on this count before clearing the signal pool.
    auto* _corr_id = _data->correlation_id;
    auto  _dtor    = common::scope_destructor{[&_lk, &_data, &_corr_id]() {
        _lk.reset();  // reset the unique_ptr so the lock is released
        release_async_copy_signal(_data);
        delete _data;

        if(_corr_id) _corr_id->sub_ref_count();
        if(get_active_signals()) get_active_signals()->fetch_sub(1);
    }};

    if(_profile_time.status == HSA_STATUS_SUCCESS)
    {
        _profile_time = tracing::adjust_profiling_time(
            "memcpy",
            "hsa_amd_profiling_get_async_copy_time",
            _profile_time,
            tracing::profiling_time{HSA_STATUS_SUCCESS, _data->start_ts, ts});
    }
    else
    {
        if(!_data->traced_copies.empty())
        {
            const auto& _copy = _data->traced_copies.front();
            ROCP_CI_LOG(ERROR) << fmt::format(
                "hsa_amd_profiling_get_async_copy_time for the {} copy operation from agent-{} "
                "to agent-{} returned status={} :: {}",
                std::string_view{hsa::async_copy::name_by_id(_copy.direction)},
                CHECK_NOTNULL(agent::get_agent(_copy.src_agent))->node_id,
                CHECK_NOTNULL(agent::get_agent(_copy.dst_agent))->node_id,
                static_cast<int>(copy_time_status),
                hsa::get_hsa_status_string(copy_time_status));
        }
    }

    if(_profile_time.status == HSA_STATUS_SUCCESS)
    {
        for(auto& _copy : _data->traced_copies)
        {
            if(!_copy.tracing_data.empty())
            {
                if(!_copy.tracing_data.callback_contexts.empty())
                {
                    auto _tracer_data =
                        _copy.get_callback_data(_profile_time.start, _profile_time.end);

                    tracing::execute_phase_exit_callbacks(
                        _copy.tracing_data.callback_contexts,
                        _copy.tracing_data.external_correlation_ids,
                        ROCPROFILER_CALLBACK_TRACING_MEMORY_COPY,
                        _copy.direction,
                        _tracer_data);
                }

                if(!_copy.tracing_data.buffered_contexts.empty())
                {
                    auto _record = _copy.get_buffered_record(
                        nullptr, _data->correlation_id, _profile_time.start, _profile_time.end);

                    tracing::execute_buffer_record_emplace(
                        _copy.tracing_data.buffered_contexts,
                        _data->tid,
                        _data->correlation_id->internal,
                        _copy.tracing_data.external_correlation_ids,
                        _data->correlation_id->ancestor,
                        ROCPROFILER_BUFFER_TRACING_MEMORY_COPY,
                        _copy.direction,
                        _record);
                }
            }
        }
    }

    // Original intercepted signal completion
    if(_data->orig_signal.handle != 0)
    {
        // Hold the signal-lifetime lock across hsa_signal_subtract_screlease so a waiting
        // thread cannot destroy orig_signal (freeing its HsaEvent) before SetEvent() returns.
        auto* _cache = get_copy_time_cache();
        auto  _lock  = _cache ? _cache->lock_lifetime() : std::unique_lock<std::recursive_mutex>{};
        record_copy_time(_data->orig_signal, copy_time_status, copy_time);

        ROCP_TRACE << "Decrementing Signal: " << std::hex << _data->orig_signal.handle << std::dec;
        get_core_table()->hsa_signal_subtract_screlease_fn(_data->orig_signal, 1);
    }

    return false;
}

enum async_copy_id
{
    async_copy_id           = ROCPROFILER_HSA_AMD_EXT_API_ID_hsa_amd_memory_async_copy,
    async_copy_on_engine_id = ROCPROFILER_HSA_AMD_EXT_API_ID_hsa_amd_memory_async_copy_on_engine,
    async_copy_rect_id      = ROCPROFILER_HSA_AMD_EXT_API_ID_hsa_amd_memory_async_copy_rect,
#if HSA_AMD_EXT_API_TABLE_STEP_VERSION >= 0x0A
    async_batch_copy_id = ROCPROFILER_HSA_AMD_EXT_API_ID_hsa_amd_memory_async_batch_copy,
#endif
#if HSA_AMD_EXT_API_TABLE_STEP_VERSION >= 0x18
    async_batch_copy_v2_id = ROCPROFILER_HSA_AMD_EXT_API_ID_hsa_amd_memory_async_batch_copy_v2,
#endif
};

template <size_t TableIdx, size_t OpIdx>
auto&
get_next_dispatch()
{
    using function_t     = typename hsa_api_meta<TableIdx, OpIdx>::function_type;
    static function_t _v = nullptr;
    return _v;
}

/**
 * @brief Reconciles native and intercepted completions in the HSA system clock domain.
 */
hsa_status_t
get_async_copy_time_impl(hsa_signal_t _signal, hsa_amd_profiling_async_copy_time_t* _time)
{
    auto& _next =
        get_next_dispatch<ROCPROFILER_HSA_TABLE_ID_AmdExt,
                          ROCPROFILER_HSA_AMD_EXT_API_ID_hsa_amd_profiling_get_async_copy_time>();
    auto _status = _next(_signal, _time);
    if(!_time) return _status;

    if(auto _entry = find_copy_time(_signal);
       _entry && (_status == HSA_STATUS_ERROR ||
                  (_status == HSA_STATUS_SUCCESS && _entry->first == HSA_STATUS_SUCCESS &&
                   (_time->end <= _time->start || _entry->second.end > _time->end))))
    {
        *_time = _entry->second;
        return _entry->first;
    }

    return _status;
}

hsa_status_t
signal_destroy_impl(hsa_signal_t _signal)
{
    auto& _next  = get_next_dispatch<ROCPROFILER_HSA_TABLE_ID_Core,
                                    ROCPROFILER_HSA_CORE_API_ID_hsa_signal_destroy>();
    auto* _cache = get_copy_time_cache();
    if(!_cache) return _next(_signal);

    auto _lock   = _cache->lock_lifetime();
    auto _status = _next(_signal);
    if(_status == HSA_STATUS_SUCCESS) release_copy_signal(_signal);
    return _status;
}

hsa_status_t
ipc_signal_attach_impl(const hsa_amd_ipc_signal_t* _handle, hsa_signal_t* _signal)
{
    auto& _next  = get_next_dispatch<ROCPROFILER_HSA_TABLE_ID_AmdExt,
                                    ROCPROFILER_HSA_AMD_EXT_API_ID_hsa_amd_ipc_signal_attach>();
    auto* _cache = get_copy_time_cache();
    if(!_cache) return _next(_handle, _signal);

    auto _lock   = _cache->lock_lifetime();
    auto _status = _next(_handle, _signal);
    if(_status == HSA_STATUS_SUCCESS) retain_copy_signal(*_signal);
    return _status;
}

template <size_t TableIdx, size_t OpIdx, typename TableT>
void
save_table_func(TableT* _orig, uint64_t _tbl_instance)
{
    auto  _meta      = hsa_api_meta<TableIdx, OpIdx>{};
    auto& _orig_func = _meta.get_table_func(_meta.get_table(_orig));
    auto& _next_func = get_next_dispatch<TableIdx, OpIdx>();

    if(_tbl_instance == 0 && _orig_func != _next_func)
    {
        ROCP_TRACE << "copying table entry for " << _meta.name;
        _next_func = _orig_func;
    }
    else
    {
        ROCP_TRACE << "skipping copying table entry for " << _meta.name << " from table instance "
                   << _tbl_instance;
    }
}

template <size_t TableIdx, size_t OpIdx, typename TableT, typename FuncT>
void
wrap_table_func(TableT* _orig, FuncT _impl)
{
    auto  _meta = hsa_api_meta<TableIdx, OpIdx>{};
    auto& _func = _meta.get_table_func(_meta.get_table(_orig));

    auto& _dispatch = get_next_dispatch<TableIdx, OpIdx>();
    CHECK_NOTNULL(_dispatch);
    _func = _impl;
}

template <size_t Idx>
struct arg_indices;

#define HSA_ASYNC_COPY_DEFINE_ARG_INDICES(ENUM_ID,                                                 \
                                          DST_AGENT_IDX,                                           \
                                          SRC_AGENT_IDX,                                           \
                                          COMPLETION_SIGNAL_IDX,                                   \
                                          COPY_SIZE_IDX,                                           \
                                          DST_ADDR_IDX,                                            \
                                          SRC_ADDR_IDX)                                            \
    template <>                                                                                    \
    struct arg_indices<ENUM_ID>                                                                    \
    {                                                                                              \
        static constexpr auto dst_agent_idx         = DST_AGENT_IDX;                               \
        static constexpr auto src_agent_idx         = SRC_AGENT_IDX;                               \
        static constexpr auto completion_signal_idx = COMPLETION_SIGNAL_IDX;                       \
        static constexpr auto copy_size_idx         = COPY_SIZE_IDX;                               \
        static constexpr auto dst_address_idx       = DST_ADDR_IDX;                                \
        static constexpr auto src_address_idx       = SRC_ADDR_IDX;                                \
    };

HSA_ASYNC_COPY_DEFINE_ARG_INDICES(async_copy_id, 1, 3, 7, 4, 0, 2)
HSA_ASYNC_COPY_DEFINE_ARG_INDICES(async_copy_on_engine_id, 1, 3, 7, 4, 0, 2)
HSA_ASYNC_COPY_DEFINE_ARG_INDICES(async_copy_rect_id, 5, 5, 9, 4, 0, 2)

template <typename FuncT, typename ArgsT, size_t... Idx>
decltype(auto)
invoke(FuncT&& _func, ArgsT&& _args, std::index_sequence<Idx...>)
{
    return std::forward<FuncT>(_func)(std::get<Idx>(_args)...);
}

template <size_t TableIdx, size_t OpIdx, typename... Args>
hsa_status_t
signal_create_impl(Args... args)
{
    auto& _next  = get_next_dispatch<TableIdx, OpIdx>();
    auto* _cache = get_copy_time_cache();
    if(!_cache) return _next(args...);

    auto _lock   = _cache->lock_lifetime();
    auto _status = _next(args...);
    if(_status == HSA_STATUS_SUCCESS)
    {
        auto _signal = *std::get<sizeof...(Args) - 1>(std::tie(args...));
        create_copy_signal(_signal);
        if constexpr(TableIdx == ROCPROFILER_HSA_TABLE_ID_AmdExt &&
                     OpIdx == ROCPROFILER_HSA_AMD_EXT_API_ID_hsa_amd_signal_create)
        {
            // IPC attachments can share this handle before any copy records its time.
            if(std::get<3>(std::tie(args...)) & HSA_AMD_SIGNAL_IPC) retain_copy_signal(_signal);
        }
    }
    return _status;
}

template <size_t TableIdx, size_t OpIdx, typename RetT, typename... Args>
auto get_signal_create_impl(RetT (*)(Args...))
{
    return &signal_create_impl<TableIdx, OpIdx, Args...>;
}

template <typename Tp>
uint64_t compute_copy_bytes(Tp);

template <typename Tp>
rocprofiler_address_t
compute_address(const Tp*);

template <>
uint64_t
compute_copy_bytes(size_t val)
{
    return val;
}

template <>
uint64_t
compute_copy_bytes(const hsa_dim3_t* val)
{
    return (val) ? (val->x * val->y * val->z) : 0;
}

template <>
rocprofiler_address_t
compute_address(const void* val)
{
    return rocprofiler_address_t{.ptr = val};
}

template <>
rocprofiler_address_t
compute_address(const hsa_pitched_ptr_t* val)
{
    return rocprofiler_address_t{.ptr = val->base};
}

#if HSA_AMD_EXT_API_TABLE_STEP_VERSION >= 0x0A
/**
 * @brief Appends one logical copy from a batch descriptor when tracing is enabled for it.
 */
bool
append_batch_traced_copy_data(traced_copy_data_vec_t& _traced_copies,
                              hsa_agent_t             _dst_agent,
                              hsa_agent_t             _src_agent,
                              const void*             _dst_address,
                              const void*             _src_address,
                              uint64_t                _bytes_copied,
                              bool                    _pointers_are_direct,
                              std::string_view        _name)
{
    if(_bytes_copied == 0) return false;

    auto _traced_copy = traced_copy_data{};
    auto _copy_meta   = get_copy_metadata(
        _dst_agent, _src_agent, _dst_address, _src_address, _pointers_are_direct, _name);

    if(!populate_traced_copy_data(_traced_copy,
                                  _copy_meta,
                                  _bytes_copied,
                                  compute_address(_dst_address),
                                  compute_address(_src_address)))
        return false;

    _traced_copies.emplace_back(std::move(_traced_copy));
    return true;
}

/**
 * @brief Expands a batch descriptor into the logical copy records rocprofiler can represent.
 */
template <typename CopyOpT>
void
populate_batch_traced_copy_data(traced_copy_data_vec_t& _traced_copies,
                                const CopyOpT&          _copy_op,
                                std::string_view        _name)
{
    switch(_copy_op.type)
    {
        case HSA_AMD_MEMORY_COPY_OP_LINEAR:
            if(_copy_op.num_entries > 0)
            {
                for(size_t i = 0; i < _copy_op.num_entries; ++i)
                {
                    append_batch_traced_copy_data(_traced_copies,
                                                  _copy_op.dst_agent_list[i],
                                                  _copy_op.src_agent,
                                                  _copy_op.dst_list[i],
                                                  _copy_op.src_list[i],
                                                  _copy_op.size_list[i],
                                                  true,
                                                  _name);
                }
            }
            else
            {
                append_batch_traced_copy_data(_traced_copies,
                                              _copy_op.dst_agent,
                                              _copy_op.src_agent,
                                              _copy_op.dst,
                                              _copy_op.src,
                                              _copy_op.size,
                                              true,
                                              _name);
            }
            break;
        case HSA_AMD_MEMORY_COPY_OP_LINEAR_BROADCAST:
            for(size_t i = 0; i < _copy_op.num_entries; ++i)
            {
                append_batch_traced_copy_data(_traced_copies,
                                              _copy_op.dst_agent_list[i],
                                              _copy_op.src_agent,
                                              _copy_op.dst_list[i],
                                              _copy_op.src,
                                              _copy_op.size,
                                              true,
                                              _name);
            }
            break;
        case HSA_AMD_MEMORY_COPY_OP_LINEAR_SWAP:
            if(_copy_op.num_entries > 0)
            {
                for(size_t i = 0; i < _copy_op.num_entries; ++i)
                {
                    append_batch_traced_copy_data(_traced_copies,
                                                  _copy_op.dst_agent_list[i],
                                                  _copy_op.src_agent,
                                                  _copy_op.dst_list[i],
                                                  _copy_op.src_list[i],
                                                  _copy_op.size_list[i],
                                                  true,
                                                  _name);
                    append_batch_traced_copy_data(_traced_copies,
                                                  _copy_op.src_agent,
                                                  _copy_op.dst_agent_list[i],
                                                  _copy_op.src_list[i],
                                                  _copy_op.dst_list[i],
                                                  _copy_op.size_list[i],
                                                  true,
                                                  _name);
                }
            }
            else
            {
                append_batch_traced_copy_data(_traced_copies,
                                              _copy_op.dst_agent,
                                              _copy_op.src_agent,
                                              _copy_op.dst,
                                              _copy_op.src,
                                              _copy_op.src_size,
                                              true,
                                              _name);
                append_batch_traced_copy_data(_traced_copies,
                                              _copy_op.src_agent,
                                              _copy_op.dst_agent,
                                              _copy_op.src,
                                              _copy_op.dst,
                                              _copy_op.dst_size,
                                              true,
                                              _name);
            }
            break;
        case HSA_AMD_MEMORY_COPY_OP_LINEAR_INDIRECT_SRC:
        case HSA_AMD_MEMORY_COPY_OP_LINEAR_INDIRECT_DST:
        case HSA_AMD_MEMORY_COPY_OP_LINEAR_INDIRECT_SRCDST:
            append_batch_traced_copy_data(_traced_copies,
                                          _copy_op.dst_agent,
                                          _copy_op.src_agent,
                                          _copy_op.dst,
                                          _copy_op.src,
                                          _copy_op.size,
                                          false,
                                          _name);
            break;
        default: break;
    }
}

/**
 * @brief Declines open range replay ranges on every GPU agent a batch copy operation names.
 *
 * Unlike note_range_replay_device_write(), this does not rely on the per-copy classification that
 * memory copy tracing uses. An indirect destination is resolved by the copy engine at execution
 * time and the signal-after-copy is an arbitrary GPU-side write, so neither can be ruled out from
 * the descriptor, and declining a range that would have replayed correctly costs one replay
 * while missing a device write corrupts every replayed pass.
 */
void
note_range_replay_batch_device_writes(const hsa_amd_memory_copy_op_t& _copy_op)
{
    if(!range_replay::any_range_open()) return;

    const auto _note = [](hsa_agent_t _hsa_agent) {
        const auto* _rocp_agent = agent::get_rocprofiler_agent(_hsa_agent);
        if(_rocp_agent != nullptr && _rocp_agent->type == ROCPROFILER_AGENT_TYPE_GPU)
            range_replay::note_device_write(_rocp_agent->id.handle);
    };

    _note(_copy_op.src_agent);

    // BROADCAST always, and every other type in its multi-entry form, names its destinations
    // through dst_agent_list rather than dst_agent; the two share storage.
    const bool _multi_entry =
        _copy_op.type == HSA_AMD_MEMORY_COPY_OP_LINEAR_BROADCAST || _copy_op.num_entries > 0;
    if(!_multi_entry)
        _note(_copy_op.dst_agent);
    else if(_copy_op.dst_agent_list != nullptr)
    {
        for(uint32_t i = 0; i < _copy_op.num_entries; ++i)
            _note(_copy_op.dst_agent_list[i]);
    }
}

/**
 * @brief Intercepts batch copy submission and replaces traced op signals with rocprofiler signals.
 */
template <size_t TableIdx, size_t OpIdx>
hsa_status_t
async_batch_copy_impl(const hsa_amd_memory_copy_op_t* copy_ops,
                      uint32_t                        num_copy_ops,
                      uint32_t                        num_dep_signals,
                      const hsa_signal_t*             dep_signals)
{
    using meta_type        = hsa_api_meta<TableIdx, OpIdx>;
    using intercept_data_t = std::pair<uint32_t, async_copy_data*>;
    using intercept_lock_t = std::unique_ptr<std::unique_lock<std::mutex>>;

    auto& _dispatch = get_next_dispatch<TableIdx, OpIdx>();

    if(copy_ops == nullptr || num_copy_ops == 0)
        return _dispatch(copy_ops, num_copy_ops, num_dep_signals, dep_signals);

    auto _submit_runtime_batch = [&]() {
        return _dispatch(copy_ops, num_copy_ops, num_dep_signals, dep_signals);
    };

    auto _intercept_data  = std::vector<intercept_data_t>{};
    auto _intercept_locks = std::vector<intercept_lock_t>{};

    _intercept_data.reserve(num_copy_ops);
    _intercept_locks.reserve(num_copy_ops);

    for(uint32_t i = 0; i < num_copy_ops; ++i)
    {
        note_range_replay_batch_device_writes(copy_ops[i]);

        auto _traced_copies = traced_copy_data_vec_t{};
        populate_batch_traced_copy_data(_traced_copies, copy_ops[i], meta_type::name);

        if(_traced_copies.empty()) continue;

        auto* _data          = new async_copy_data{};
        _data->traced_copies = std::move(_traced_copies);

        if(!create_async_copy_signal(_data))
        {
            destroy_async_copy_data(_data);
            continue;
        }

        _intercept_data.emplace_back(i, _data);
    }

    if(_intercept_data.empty()) return _submit_runtime_batch();

    auto _wrapped_copy_ops =
        std::vector<hsa_amd_memory_copy_op_t>{copy_ops, copy_ops + num_copy_ops};

    auto _cleanup = [&_intercept_data](bool _decrement_active_signals,
                                       bool _decrement_corr_ref_count) {
        for(auto& [_idx, _data] : _intercept_data)
        {
            auto* _corr_id = (_data) ? _data->correlation_id : nullptr;

            if(_decrement_corr_ref_count && _corr_id) _corr_id->sub_ref_count();

            destroy_async_copy_data(_data);
            _data = nullptr;

            if(_decrement_active_signals && get_active_signals())
                get_active_signals()->fetch_sub(1);
        }
    };

    auto*                    _corr_id     = context::get_latest_correlation_id();
    context::correlation_id* _corr_id_pop = nullptr;

    if(!_corr_id)
    {
        constexpr auto ref_count = 1;
        _corr_id                 = context::correlation_tracing_service::construct(ref_count);
        _corr_id_pop             = _corr_id;
    }

    if(!_corr_id)
    {
        _cleanup(false, false);
        return _submit_runtime_batch();
    }

    for(auto& [_idx, _data] : _intercept_data)
    {
        _intercept_locks.emplace_back(_data->get_lock());
        _data->correlation_id = _corr_id;
        _data->correlation_id->add_ref_count();

        auto& _completion_signal = _wrapped_copy_ops.at(_idx).completion_signal;
        auto  _original_value = get_core_table()->hsa_signal_load_scacquire_fn(_completion_signal);

        _data->orig_signal = _completion_signal;
        _completion_signal = _data->rocp_signal;

        ROCP_TRACE << "Memcpy Batch Original Signal " << std::hex << _data->orig_signal.handle
                   << std::dec << ": " << _original_value << " | Replacement Signal: " << std::hex
                   << _completion_signal.handle << std::dec << ": 1";

        CHECK_NOTNULL(get_active_signals())->fetch_add(1);
    }

    auto _start_ts = common::timestamp_ns();
    for(auto& [_idx, _data] : _intercept_data)
    {
        _data->start_ts = _start_ts;
        initialize_async_copy_tracing(_data);
    }

    auto _status = _dispatch(_wrapped_copy_ops.data(), num_copy_ops, num_dep_signals, dep_signals);

    if(_corr_id_pop)
    {
        context::pop_latest_correlation_id(_corr_id_pop);
        _corr_id_pop->sub_ref_count();
    }

    if(_status != HSA_STATUS_SUCCESS)
    {
        _intercept_locks.clear();
        _cleanup(true, true);
        return _status;
    }

    _intercept_locks.clear();

    return _status;
}

#    if HSA_AMD_EXT_API_TABLE_STEP_VERSION >= 0x18
/**
 * @brief Intercepts v2 batch copy submission; on a post-validation failure, only the
 * entries after fail_index were never queued, so only those are cleaned up here.
 */
template <size_t TableIdx, size_t OpIdx>
hsa_status_t
async_batch_copy_v2_impl(const hsa_amd_memory_copy_op_v2_t* copy_ops,
                         uint32_t                           num_copy_ops,
                         uint32_t                           num_dep_signals,
                         const hsa_signal_t*                dep_signals,
                         size_t*                            fail_index)
{
    using meta_type        = hsa_api_meta<TableIdx, OpIdx>;
    using intercept_data_t = std::pair<uint32_t, async_copy_data*>;
    using intercept_lock_t = std::unique_ptr<std::unique_lock<std::mutex>>;

    auto& _dispatch = get_next_dispatch<TableIdx, OpIdx>();

    if(copy_ops == nullptr || num_copy_ops == 0)
        return _dispatch(copy_ops, num_copy_ops, num_dep_signals, dep_signals, fail_index);

    auto _submit_runtime_batch = [&]() {
        return _dispatch(copy_ops, num_copy_ops, num_dep_signals, dep_signals, fail_index);
    };

    auto _intercept_data  = std::vector<intercept_data_t>{};
    auto _intercept_locks = std::vector<intercept_lock_t>{};

    _intercept_data.reserve(num_copy_ops);
    _intercept_locks.reserve(num_copy_ops);

    for(uint32_t i = 0; i < num_copy_ops; ++i)
    {
        auto _traced_copies = traced_copy_data_vec_t{};
        populate_batch_traced_copy_data(_traced_copies, copy_ops[i], meta_type::name);

        if(_traced_copies.empty()) continue;

        auto* _data          = new async_copy_data{};
        _data->traced_copies = std::move(_traced_copies);

        if(!create_async_copy_signal(_data))
        {
            destroy_async_copy_data(_data);
            continue;
        }

        _intercept_data.emplace_back(i, _data);
    }

    if(_intercept_data.empty()) return _submit_runtime_batch();

    auto _wrapped_copy_ops =
        std::vector<hsa_amd_memory_copy_op_v2_t>{copy_ops, copy_ops + num_copy_ops};

    // Only entries at an index greater than the reported fail_index were never queued by
    // the runtime; entries at or below it either completed or were already submitted (the
    // entry at fail_index itself may be partially queued, so its rocprofiler signal must
    // still be allowed to be decremented by the runtime and is not torn down here).
    // _reported_index < 0 means the runtime never wrote fail_index (validation failed
    // before anything was queued), so every intercepted entry is cleaned up.
    auto _cleanup_after = [&_intercept_data](int64_t _reported_index) {
        for(auto& [_idx, _data] : _intercept_data)
        {
            if(_data == nullptr) continue;
            if(_reported_index >= 0 && static_cast<int64_t>(_idx) <= _reported_index) continue;

            auto* _corr_id = _data->correlation_id;
            if(_corr_id) _corr_id->sub_ref_count();

            destroy_async_copy_data(_data);
            _data = nullptr;

            if(get_active_signals()) get_active_signals()->fetch_sub(1);
        }
    };

    auto*                    _corr_id     = context::get_latest_correlation_id();
    context::correlation_id* _corr_id_pop = nullptr;

    if(!_corr_id)
    {
        constexpr auto ref_count = 1;
        _corr_id                 = context::correlation_tracing_service::construct(ref_count);
        _corr_id_pop             = _corr_id;
    }

    if(!_corr_id)
    {
        _cleanup_after(-1);
        return _submit_runtime_batch();
    }

    for(auto& [_idx, _data] : _intercept_data)
    {
        _intercept_locks.emplace_back(_data->get_lock());
        _data->correlation_id = _corr_id;
        _data->correlation_id->add_ref_count();

        auto& _completion_signal = _wrapped_copy_ops.at(_idx).completion_signal;
        auto  _original_value = get_core_table()->hsa_signal_load_scacquire_fn(_completion_signal);

        _data->orig_signal = _completion_signal;
        _completion_signal = _data->rocp_signal;

        ROCP_TRACE << "Memcpy Batch v2 Original Signal " << std::hex << _data->orig_signal.handle
                   << std::dec << ": " << _original_value << " | Replacement Signal: " << std::hex
                   << _completion_signal.handle << std::dec << ": 1";

        CHECK_NOTNULL(get_active_signals())->fetch_add(1);
    }

    auto _start_ts = common::timestamp_ns();
    for(auto& [_idx, _data] : _intercept_data)
    {
        _data->start_ts = _start_ts;
        initialize_async_copy_tracing(_data);
    }

    size_t _local_fail_index = std::numeric_limits<size_t>::max();
    auto   _status           = _dispatch(
        _wrapped_copy_ops.data(), num_copy_ops, num_dep_signals, dep_signals, &_local_fail_index);

    if(_corr_id_pop)
    {
        context::pop_latest_correlation_id(_corr_id_pop);
        _corr_id_pop->sub_ref_count();
    }

    if(_status != HSA_STATUS_SUCCESS)
    {
        const bool _fail_index_written = (_local_fail_index != std::numeric_limits<size_t>::max());
        if(fail_index != nullptr && _fail_index_written) *fail_index = _local_fail_index;
        _intercept_locks.clear();
        _cleanup_after(_fail_index_written ? static_cast<int64_t>(_local_fail_index) : -1);
        return _status;
    }

    _intercept_locks.clear();

    return _status;
}
#    endif
#endif

template <size_t TableIdx, size_t OpIdx, typename... Args>
hsa_status_t
async_copy_impl(Args... args)
{
    using meta_type = hsa_api_meta<TableIdx, OpIdx>;

    constexpr auto N             = sizeof...(Args);
    constexpr auto copy_size_idx = arg_indices<OpIdx>::copy_size_idx;
    constexpr auto dst_addr_idx  = arg_indices<OpIdx>::dst_address_idx;
    constexpr auto src_addr_idx  = arg_indices<OpIdx>::src_address_idx;
    constexpr auto dst_agent_idx = arg_indices<OpIdx>::dst_agent_idx;
    constexpr auto src_agent_idx = arg_indices<OpIdx>::src_agent_idx;

    auto&& _tied_args = std::tie(args...);

    constexpr auto completion_signal_idx = arg_indices<OpIdx>::completion_signal_idx;
    auto&          _completion_signal    = std::get<completion_signal_idx>(_tied_args);
    auto           _submit_untraced      = [&]() {
        return invoke(get_next_dispatch<TableIdx, OpIdx>(),
                      std::move(_tied_args),
                      std::make_index_sequence<N>{});
    };

    async_copy_data* _data = nullptr;

    {
        auto _traced_copy = traced_copy_data{};
        auto _copy_meta   = get_copy_metadata(std::get<dst_agent_idx>(_tied_args),
                                            std::get<src_agent_idx>(_tied_args),
                                            compute_address(std::get<dst_addr_idx>(_tied_args)).ptr,
                                            compute_address(std::get<src_addr_idx>(_tied_args)).ptr,
                                            OpIdx != async_copy_rect_id,
                                            meta_type::name);

        note_range_replay_device_write(_copy_meta);

        if(!populate_traced_copy_data(_traced_copy,
                                      _copy_meta,
                                      compute_copy_bytes(std::get<copy_size_idx>(_tied_args)),
                                      compute_address(std::get<dst_addr_idx>(_tied_args)),
                                      compute_address(std::get<src_addr_idx>(_tied_args))))
        {
            return _submit_untraced();
        }

        _data = new async_copy_data{};
        _data->traced_copies.emplace_back(std::move(_traced_copy));
    }

    auto _lk = _data->get_lock();

    auto original_value = get_core_table()->hsa_signal_load_scacquire_fn(_completion_signal);

    if(!create_async_copy_signal(_data))
    {
        _lk.reset();
        destroy_async_copy_data(_data);
        return _submit_untraced();
    }

    _data->correlation_id                 = context::get_latest_correlation_id();
    context::correlation_id* _corr_id_pop = nullptr;

    if(!_data->correlation_id)
    {
        constexpr auto ref_count = 1;
        _data->correlation_id    = context::correlation_tracing_service::construct(ref_count);
        _corr_id_pop             = _data->correlation_id;
    }

    if(!_data->correlation_id)
    {
        // During finalization - cleanup and execute without tracing
        _lk.reset();
        destroy_async_copy_data(_data);
        return _submit_untraced();
    }

    // increase the reference count to denote that this correlation id is being used in a kernel
    _data->correlation_id->add_ref_count();

    _data->orig_signal = _completion_signal;
    _completion_signal = _data->rocp_signal;

    ROCP_TRACE << "Memcpy Original Signal " << std::hex << _data->orig_signal.handle << std::dec
               << ": " << original_value << " | Replacement Signal: " << std::hex
               << _completion_signal.handle << std::dec << ": 1";

    CHECK_NOTNULL(get_active_signals())->fetch_add(1);

    _data->start_ts = common::timestamp_ns();
    initialize_async_copy_tracing(_data);

    auto _status = invoke(
        get_next_dispatch<TableIdx, OpIdx>(), std::move(_tied_args), std::make_index_sequence<N>{});

    if(_corr_id_pop)
    {
        context::pop_latest_correlation_id(_corr_id_pop);
        _corr_id_pop->sub_ref_count();
    }

    if(_status != HSA_STATUS_SUCCESS)
    {
        auto* _corr_id = _data->correlation_id;
        _lk.reset();
        destroy_async_copy_data(_data);
        _data = nullptr;
        if(_corr_id) _corr_id->sub_ref_count();
        if(get_active_signals()) get_active_signals()->fetch_sub(1);
        return _status;
    }

    return _status;
}

template <size_t TableIdx, size_t OpIdx, typename RetT, typename... Args>
auto get_async_copy_impl(RetT (*)(Args...))
{
#if HSA_AMD_EXT_API_TABLE_STEP_VERSION >= 0x18
    if constexpr(OpIdx == async_batch_copy_v2_id)
    {
        return &async_batch_copy_v2_impl<TableIdx, OpIdx>;
    }
    else
#endif
    {
#if HSA_AMD_EXT_API_TABLE_STEP_VERSION >= 0x0A
        if constexpr(OpIdx == async_batch_copy_id)
            return &async_batch_copy_impl<TableIdx, OpIdx>;
        else
#endif
            return &async_copy_impl<TableIdx, OpIdx, Args...>;
    }
}

template <size_t TableIdx, size_t... OpIdx>
void
async_copy_save(hsa_amd_ext_table_t* _orig, uint64_t _tbl_instance, std::index_sequence<OpIdx...>)
{
    static_assert(
        std::is_same<hsa_amd_ext_table_t, typename hsa_table_lookup<TableIdx>::type>::value,
        "unexpected type");

    (save_table_func<TableIdx, OpIdx>(_orig, _tbl_instance), ...);
}

template <size_t TableIdx, size_t OpIdx>
void
async_copy_wrap(hsa_amd_ext_table_t* _orig)
{
    static_assert(
        std::is_same<hsa_amd_ext_table_t, typename hsa_table_lookup<TableIdx>::type>::value,
        "unexpected type");

    auto  _meta  = hsa_api_meta<TableIdx, OpIdx>{};
    auto& _table = _meta.get_table(_orig);
    auto& _func  = _meta.get_table_func(_table);

    auto& _dispatch = get_next_dispatch<TableIdx, OpIdx>();
    CHECK_NOTNULL(_dispatch);
    _func = get_async_copy_impl<TableIdx, OpIdx>(_func);
}

template <size_t TableIdx, size_t... OpIdx>
void
async_copy_wrap(hsa_amd_ext_table_t* _orig, std::index_sequence<OpIdx...>)
{
    static_assert(
        std::is_same<hsa_amd_ext_table_t, typename hsa_table_lookup<TableIdx>::type>::value,
        "unexpected type");

    (async_copy_wrap<TableIdx, OpIdx>(_orig), ...);
}

using async_copy_index_seq_t = std::index_sequence<async_copy_id,
                                                   async_copy_on_engine_id,
                                                   async_copy_rect_id
#if HSA_AMD_EXT_API_TABLE_STEP_VERSION >= 0x0A
                                                   ,
                                                   async_batch_copy_id
#endif
#if HSA_AMD_EXT_API_TABLE_STEP_VERSION >= 0x18
                                                   ,
                                                   async_batch_copy_v2_id
#endif
                                                   >;
}  // namespace

void
create_copy_signal(hsa_signal_t signal)
{
    if(auto* cache = get_copy_time_cache()) cache->create(signal);
}

void
retain_copy_signal(hsa_signal_t signal)
{
    if(auto* cache = get_copy_time_cache()) cache->retain(signal);
}

void
release_copy_signal(hsa_signal_t signal)
{
    if(auto* cache = get_copy_time_cache()) cache->release(signal);
}

void
record_copy_time(hsa_signal_t signal, hsa_status_t status, hsa_amd_profiling_async_copy_time_t time)
{
    if(auto* cache = get_copy_time_cache()) cache->record(signal, status, time);
}

std::optional<copy_time_t>
find_copy_time(hsa_signal_t signal)
{
    if(auto* cache = get_copy_time_cache()) return cache->find(signal);
    return std::nullopt;
}

void
clear_copy_time_cache()
{
    if(auto* cache = common::static_object<copy_time_cache>::get())
    {
        async_copy_sync();
        auto lock = cache->lock_lifetime();
        cache->clear();
    }
}

// check out the assembly here... this compiles to a switch statement
const char*
name_by_id(uint32_t id)
{
    return name_by_id(id, std::make_index_sequence<ROCPROFILER_MEMORY_COPY_LAST>{});
}

uint32_t
id_by_name(const char* name)
{
    return id_by_name(name, std::make_index_sequence<ROCPROFILER_MEMORY_COPY_LAST>{});
}

std::vector<uint32_t>
get_ids()
{
    auto _data = std::vector<uint32_t>{};
    _data.reserve(ROCPROFILER_MEMORY_COPY_LAST);
    get_ids(_data, std::make_index_sequence<ROCPROFILER_MEMORY_COPY_LAST>{});
    return _data;
}

std::vector<const char*>
get_names()
{
    auto _data = std::vector<const char*>{};
    _data.reserve(ROCPROFILER_MEMORY_COPY_LAST);
    get_names(_data, std::make_index_sequence<ROCPROFILER_MEMORY_COPY_LAST>{});
    return _data;
}
}  // namespace async_copy

void
async_copy_init(hsa_api_table_t* _orig, uint64_t _tbl_instance)
{
    if(_orig && _orig->amd_ext_)
    {
        async_copy::async_copy_save<ROCPROFILER_HSA_TABLE_ID_AmdExt>(
            _orig->amd_ext_, _tbl_instance, async_copy::async_copy_index_seq_t{});
        async_copy::save_table_func<
            ROCPROFILER_HSA_TABLE_ID_AmdExt,
            ROCPROFILER_HSA_AMD_EXT_API_ID_hsa_amd_profiling_get_async_copy_time>(_orig->amd_ext_,
                                                                                  _tbl_instance);
        async_copy::save_table_func<ROCPROFILER_HSA_TABLE_ID_AmdExt,
                                    ROCPROFILER_HSA_AMD_EXT_API_ID_hsa_amd_signal_create>(
            _orig->amd_ext_, _tbl_instance);
        async_copy::save_table_func<ROCPROFILER_HSA_TABLE_ID_AmdExt,
                                    ROCPROFILER_HSA_AMD_EXT_API_ID_hsa_amd_ipc_signal_attach>(
            _orig->amd_ext_, _tbl_instance);
        if(_orig->core_)
        {
            async_copy::save_table_func<ROCPROFILER_HSA_TABLE_ID_Core,
                                        ROCPROFILER_HSA_CORE_API_ID_hsa_signal_create>(
                _orig->core_, _tbl_instance);
            async_copy::save_table_func<ROCPROFILER_HSA_TABLE_ID_Core,
                                        ROCPROFILER_HSA_CORE_API_ID_hsa_signal_destroy>(
                _orig->core_, _tbl_instance);
        }

        auto ctxs = context::get_registered_contexts(async_copy::context_filter);
        if(!ctxs.empty())
        {
            _orig->amd_ext_->hsa_amd_profiling_async_copy_enable_fn(true);
            async_copy::async_copy_wrap<ROCPROFILER_HSA_TABLE_ID_AmdExt>(
                _orig->amd_ext_, async_copy::async_copy_index_seq_t{});
            async_copy::wrap_table_func<
                ROCPROFILER_HSA_TABLE_ID_AmdExt,
                ROCPROFILER_HSA_AMD_EXT_API_ID_hsa_amd_profiling_get_async_copy_time>(
                _orig->amd_ext_, async_copy::get_async_copy_time_impl);
            async_copy::wrap_table_func<ROCPROFILER_HSA_TABLE_ID_AmdExt,
                                        ROCPROFILER_HSA_AMD_EXT_API_ID_hsa_amd_signal_create>(
                _orig->amd_ext_,
                async_copy::get_signal_create_impl<
                    ROCPROFILER_HSA_TABLE_ID_AmdExt,
                    ROCPROFILER_HSA_AMD_EXT_API_ID_hsa_amd_signal_create>(
                    _orig->amd_ext_->hsa_amd_signal_create_fn));
            async_copy::wrap_table_func<ROCPROFILER_HSA_TABLE_ID_AmdExt,
                                        ROCPROFILER_HSA_AMD_EXT_API_ID_hsa_amd_ipc_signal_attach>(
                _orig->amd_ext_, async_copy::ipc_signal_attach_impl);
            if(_orig->core_)
            {
                async_copy::wrap_table_func<ROCPROFILER_HSA_TABLE_ID_Core,
                                            ROCPROFILER_HSA_CORE_API_ID_hsa_signal_create>(
                    _orig->core_,
                    async_copy::get_signal_create_impl<
                        ROCPROFILER_HSA_TABLE_ID_Core,
                        ROCPROFILER_HSA_CORE_API_ID_hsa_signal_create>(
                        _orig->core_->hsa_signal_create_fn));
                async_copy::wrap_table_func<ROCPROFILER_HSA_TABLE_ID_Core,
                                            ROCPROFILER_HSA_CORE_API_ID_hsa_signal_destroy>(
                    _orig->core_, async_copy::signal_destroy_impl);
            }
        }
        else if(range_replay::has_registered_range_replay_context())
        {
            // Range replay has to see every copy that writes device memory while a range is open,
            // whether or not anything traces memory copies, so it needs the copy wrappers on its
            // own. It neither reads copy times nor replaces completion signals, so it needs no
            // profiling and none of the completion-signal wrappers above.
            async_copy::async_copy_wrap<ROCPROFILER_HSA_TABLE_ID_AmdExt>(
                _orig->amd_ext_, async_copy::async_copy_index_seq_t{});
        }
    }
}

uint64_t
async_copy_sync(const uint64_t timeout_ns)
{
    if(!async_copy::get_active_signals()) return 0;

    return async_copy::get_active_signals()->sync(timeout_ns);
}

void
async_copy_reset()
{
    async_copy::clear_copy_time_cache();
}

void
async_copy_fini()
{
    if(!async_copy::get_active_signals()) return;

    async_copy_sync();
    async_copy::get_active_signals()->destroy();
}

uint64_t
async_copy_peek_count()
{
    if(!async_copy::get_active_signals()) return 0;

    return async_copy::get_active_signals()->peek_count();
}
}  // namespace hsa
}  // namespace rocprofiler
