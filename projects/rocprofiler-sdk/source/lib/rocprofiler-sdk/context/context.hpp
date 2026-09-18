// MIT License
//
// Copyright (c) 2023-2025 Advanced Micro Devices, Inc. All rights reserved.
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

#pragma once

#include "lib/common/container/small_vector.hpp"
#include "lib/common/synchronized.hpp"
#include "lib/rocprofiler-sdk/context/correlation_id.hpp"
#include "lib/rocprofiler-sdk/context/domain.hpp"
#include "lib/rocprofiler-sdk/counters/core.hpp"
#include "lib/rocprofiler-sdk/counters/device_counting.hpp"
#include "lib/rocprofiler-sdk/external_correlation.hpp"
#include "lib/rocprofiler-sdk/pc_sampling/types.hpp"
#include "lib/rocprofiler-sdk/spm/core.hpp"
#include "lib/rocprofiler-sdk/spm/device_counting.hpp"
#include "lib/rocprofiler-sdk/thread_trace/core.hpp"

#include <rocprofiler-sdk/fwd.h>
#include <rocprofiler-sdk/registration.h>
#include <rocprofiler-sdk/cxx/hash.hpp>
#include <rocprofiler-sdk/cxx/operators.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <unordered_map>
#include <unordered_set>

namespace rocprofiler
{
namespace context
{
using external_cid_cb_t = uint64_t (*)(rocprofiler_callback_tracing_kind_t, uint32_t, uint64_t);

constexpr auto null_user_data     = rocprofiler_user_data_t{.value = 0};
constexpr auto invalid_client_idx = std::numeric_limits<uint32_t>::max();

struct callback_tracing_service
{
    struct callback_data
    {
        rocprofiler_callback_tracing_cb_t callback = nullptr;
        void*                             data     = nullptr;
    };

    using domain_t         = rocprofiler_callback_tracing_kind_t;
    using callback_array_t = std::array<callback_data, domain_info<domain_t>::last>;

    domain_context<domain_t> domains       = {};
    callback_array_t         callback_data = {};
};

struct buffer_tracing_service
{
    using domain_t       = rocprofiler_buffer_tracing_kind_t;
    using buffer_array_t = std::array<rocprofiler_buffer_id_t, domain_info<domain_t>::last>;

    domain_context<domain_t> domains     = {};
    buffer_array_t           buffer_data = {};
};

struct dispatch_counter_collection_service
{
    // Contains a vector of counter collection instances associated with this context.
    // Each instance is associated with an agent and a counter collection profile.
    // Contains callback information along with other data needed to collect/process
    // counters.
    std::vector<std::shared_ptr<counters::counter_callback_info>> callbacks{};
    // GPU agents this context collects on. An empty set means every GPU agent, which is what a
    // plain configure_{buffer,callback}_dispatch call produces;
    // rocprofiler_dispatch_counting_service_set_agents narrows it. The set is read on the
    // dispatch path and when scoping serialization, so it is fixed at configure time and never
    // mutated once the context is started.
    std::unordered_set<rocprofiler_agent_id_t> agents{};
    // A flag to state whether or not the counter set is currently enabled. This is primarily
    // to protect against multithreaded calls to enable a context (and enabling already enabled
    // counters).
    common::Synchronized<bool> enabled{false};

    // An empty agent set means "all GPU agents", so an unrestricted context keeps behaving
    // exactly as it did before per-agent scoping existed.
    bool collects_on(rocprofiler_agent_id_t agent_id) const
    {
        return agents.empty() || agents.count(agent_id) > 0;
    }

    // Two counter-collection contexts can coexist as long as they do not both want the same
    // GPU. An unrestricted context claims every agent, so it intersects with everything.
    bool intersects(const dispatch_counter_collection_service& rhs) const;
};

struct spm_dispatch_counter_collection_service
{
    // Contains a SPM collection instance associated with this context.
    // Contains callback information along with other data needed to collect/process
    // SPM counters.
    std::vector<std::shared_ptr<spm::spm_counter_callback_info>> callbacks{};
    // GPU agents this context collects on. An empty set means every GPU agent, which is what a
    // plain configure_{buffer,callback}_dispatch call produces;
    // rocprofiler_spm_dispatch_counting_service_set_agents narrows it. The set is read on the
    // dispatch path and when scoping serialization, so it is fixed at configure time and never
    // mutated once the context is started.
    std::unordered_set<rocprofiler_agent_id_t> agents{};
    // A flag to state whether or not the counter set is currently enabled. This is primarily
    // to protect against multithreaded calls to enable a context (and enabling already enabled
    // counters).
    common::Synchronized<bool> enabled{false};

    bool collects_on(rocprofiler_agent_id_t agent_id) const
    {
        return agents.empty() || agents.count(agent_id) > 0;
    }

    bool intersects(const spm_dispatch_counter_collection_service& rhs) const;
};

struct device_counting_service
{
    std::unordered_set<uint64_t>                            conf_agents;
    std::vector<rocprofiler::counters::agent_callback_data> agent_data;

    enum class state
    {
        DISABLED,
        LOCKED,
        ENABLED,
        EXIT
    };
    std::atomic<state> status{state::DISABLED};

    common::Synchronized<bool> enabled{false};
};

struct pc_sampling_service
{
    // Contains a map with pairs (rocprofiler_agent_id_t, PCSAgentSession*).
    // The PCSAgentSession encapsulates the information about the configured PC sampling session
    // used on the agent with `rocprofiler_agent_id_t`.
    // Uses shared_ptr for shared ownership with global sessions map.
    std::unordered_map<rocprofiler_agent_id_t,
                       std::shared_ptr<rocprofiler::pc_sampling::PCSAgentSession>>
        agent_sessions;

    // Atomic flag for CAS-based start/stop operations
    std::atomic<bool> enabled{false};
};

struct spm_device_counting_service
{
    std::unordered_set<uint64_t>                           conf_agents;
    std::vector<rocprofiler::SPM::spm_agent_callback_data> agent_data;

    enum class state
    {
        DISABLED,
        LOCKED,
        ENABLED,
        EXIT
    };
    std::atomic<state> status{state::DISABLED};

    common::Synchronized<bool> enabled{false};
};

struct context
{
    // size is used to ensure that we never read past the end of the version
    size_t                                    size               = 0;
    uint64_t                                  context_idx        = 0;  // context id
    uint32_t                                  client_idx         = 0;  // tool id
    correlation_tracing_service               correlation_tracer = {};
    std::unique_ptr<callback_tracing_service> callback_tracer    = {};
    std::unique_ptr<buffer_tracing_service>   buffered_tracer    = {};
    // Only one of counter collection/agent counter collection can exists in the ctx.
    std::unique_ptr<dispatch_counter_collection_service> dispatch_counter_collection = {};
    std::unique_ptr<device_counting_service>             device_counter_collection   = {};
    std::unique_ptr<pc_sampling_service>                 pc_sampler                  = {};
    std::unique_ptr<thread_trace::DispatchThreadTracer>  dispatch_thread_trace       = {};
    std::unique_ptr<thread_trace::DeviceThreadTracer>    device_thread_trace         = {};

    std::unique_ptr<spm_dispatch_counter_collection_service> dispatch_spm = {};
    std::unique_ptr<spm_device_counting_service>             device_spm   = {};

    template <typename KindT>
    bool is_tracing(KindT _kind) const;

    template <typename KindT>
    bool is_tracing(KindT _kind, uint32_t _operation) const;

    template <typename... Args>
    bool is_tracing_one_of(Args... _args) const
    {
        return (is_tracing(_args) || ...);
    }
};

// set the client index needs to be called before allocate_context()
void push_client(uint32_t);

// remove the client index
void pop_client(uint32_t);

std::optional<uint32_t>
get_current_client();

/// @brief creates a context struct and returns a handle for locating the context struct
///
std::optional<rocprofiler_context_id_t>
allocate_context();

/// \brief rocprofiler validates context, checks for conflicts, etc. Ensures that
///  the contexturation is valid *in isolation*, e.g. it may check that the user
///  set the compat_version field and that required context fields, such as buffer
///  are set. This function will be called before \ref start_context
///  but is provided to help the user validate one or more contexts without starting
///  them
///
/// \param [in] cfg contexturation to validate
rocprofiler_status_t
validate_context(const context* cfg);

/// \brief rocprofiler activates contexturation and provides a context identifier
/// \param [in] id the context identifier to start.
rocprofiler_status_t
start_context(rocprofiler_context_id_t id);

/// \brief remove context from active array
rocprofiler_status_t
stop_context(rocprofiler_context_id_t id);

using context_array_t    = common::container::small_vector<const context*>;
using context_id_array_t = common::container::small_vector<rocprofiler_context_id_t>;

// defined in context.cpp
struct registered_context_storage;

/// \brief An immutable view of the registered contexts, taken at the point of construction.
///
/// The registry itself may only be walked with get_contexts_mutex() held: allocate_context()
/// appends to it while dispatch and completion paths read it. The completion path cannot take
/// that mutex, because stop_context() waits on the GPU drain and the drain waits on completions,
/// so it reads a snapshot instead. A snapshot also owns the contexts it names, which is what makes
/// it safe against deregister_client_contexts() destroying a context mid-iteration.
class registered_contexts_snapshot
{
public:
    registered_contexts_snapshot() = default;

    const context* const* begin() const { return m_begin; }
    const context* const* end() const { return m_end; }
    size_t                size() const { return m_end - m_begin; }
    bool                  empty() const { return m_begin == m_end; }

private:
    friend registered_contexts_snapshot get_registered_contexts_snapshot();

    explicit registered_contexts_snapshot(std::shared_ptr<const registered_context_storage>&&);

    std::shared_ptr<const registered_context_storage> m_data  = {};
    const context* const*                             m_begin = nullptr;
    const context* const*                             m_end   = nullptr;
};

/// \brief Returns the currently published snapshot of the registered contexts.
registered_contexts_snapshot
get_registered_contexts_snapshot();

context*
get_mutable_registered_context(rocprofiler_context_id_t id);

const context*
get_registered_context(rocprofiler_context_id_t id);

using context_filter_t = bool (*)(const context*);

inline bool
default_context_filter(const context* val);

// These read the published snapshot and then drop it, so the pointers they return outlive it. The
// contexts themselves stay alive regardless: deregister_client_contexts() retires a context out of
// the registry without destroying it, so a pointer obtained here stays dereferenceable until
// static teardown. Which contexts are reachable is still a snapshot-in-time answer, so a caller
// that needs a stable set across a long operation should hold a registered_contexts_snapshot.
context_array_t&
get_registered_contexts(context_array_t& data, context_filter_t filter = default_context_filter);

context_array_t
get_registered_contexts(context_filter_t filter = default_context_filter);

context_array_t&
get_registered_contexts(context_array_t& data, context_filter_t filter);

context_array_t
get_registered_contexts(context_filter_t filter);

context_array_t&
get_active_contexts(context_array_t& data, context_filter_t filter = default_context_filter);

context_array_t
get_active_contexts(context_filter_t filter = default_context_filter);

const context*
get_active_context(rocprofiler_context_id_t id);

context_id_array_t
get_client_contexts(rocprofiler_client_id_t id);

/// \brief disable the contexturation.
rocprofiler_status_t
stop_client_contexts(rocprofiler_client_id_t id);

void
deactivate_client_contexts(rocprofiler_client_id_t id);

// should only be called if the client failed to initialize
void
deregister_client_contexts(rocprofiler_client_id_t id);

// The mutex that serialises start_context / stop_context and any mutation that must be
// atomic with activation state (e.g. setting the agent restriction on a context).
std::mutex&
get_contexts_mutex();

// Blocks until no context stop is in progress. stop_context() releases get_contexts_mutex()
// across the GPU drain, so holding the mutex alone is not enough to exclude a stop: for that
// window the context is still in the active array with nothing held. Anything that reads
// activation state to decide whether a context is running has to wait here first.
//
// _lk must own get_contexts_mutex(); it is released while waiting and re-acquired on return.
void
wait_for_stopping_contexts(std::unique_lock<std::mutex>& _lk);

inline bool
default_context_filter(const context* val)
{
    return (val != nullptr);
}
}  // namespace context
}  // namespace rocprofiler
