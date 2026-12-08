// MIT License
//
// Copyright (c) 2024-2025 Advanced Micro Devices, Inc. All rights reserved.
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

// Implements the core coordination logic for thread trace start/stop, buffer
// iteration, and integration with the public API surface.
#include "lib/rocprofiler-sdk/thread_trace/core.hpp"
#include "lib/rocprofiler-sdk/thread_trace/threading.hpp"

#include "lib/common/static_object.hpp"
#include "lib/rocprofiler-sdk/agent.hpp"
#include "lib/rocprofiler-sdk/aql/packet_construct.hpp"
#include "lib/rocprofiler-sdk/context/context.hpp"
#include "lib/rocprofiler-sdk/hsa/queue.hpp"
#include "lib/rocprofiler-sdk/hsa/queue_controller.hpp"
#include "lib/rocprofiler-sdk/internal_threading.hpp"
#include "lib/rocprofiler-sdk/kernel_replay/local_context.hpp"

#include <rocprofiler-sdk/fwd.h>
#include <rocprofiler-sdk/hsa.h>
#include <rocprofiler-sdk/intercept_table.h>

#include <hsa/hsa_api_trace.h>

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

namespace rocprofiler
{
namespace thread_trace
{
// A SERIALIZE_ALL dispatch arriving during a drain still needs the serializer until
// its completion releases the queue token. It does not own the shared trace buffers.
struct dispatch_serializer_t
{
    explicit dispatch_serializer_t(rocprofiler_agent_id_t id)
    : agent{id}
    {
        CHECK_NOTNULL(hsa::get_queue_controller())->enable_serialization({agent});
    }
    ~dispatch_serializer_t()
    {
        if(can_release_hsa_resources())
            if(auto* controller = hsa::get_queue_controller())
                controller->disable_serialization({agent});
    }
    const rocprofiler_agent_id_t agent;
};

struct trace_claim_t
{
    trace_claim_t(rocprofiler_agent_id_t   id,
                  rocprofiler_context_id_t ctx,
                  bool                     dispatch,
                  bool                     serialize)
    : agent{id}
    , context_id{ctx}
    , serializer{dispatch ? std::make_shared<dispatch_serializer_t>(id) : nullptr}
    , serialize_all{serialize}
    {}
    const rocprofiler_agent_id_t                 agent;
    const rocprofiler_context_id_t               context_id;
    const std::shared_ptr<dispatch_serializer_t> serializer;
    // Protected by the registry mutex.
    bool serialize_all;
    bool open = true;
};

// Only packets that actually program SQTT share this reference. A code-object marker
// takes a copy while it is submitted, so the last dispatch cannot hand off the GPU mid-marker.
struct dispatch_trace_t
{
    explicit dispatch_trace_t(std::shared_ptr<const trace_claim_t> owner)
    : claim{std::move(owner)}
    {}
    const std::shared_ptr<const trace_claim_t> claim;
};

namespace
{
using claim_ptr_t = std::shared_ptr<const trace_claim_t>;
struct trace_registry_t
{
    std::mutex                                                     mutex;
    std::map<rocprofiler_agent_id_t, std::weak_ptr<trace_claim_t>> agents;
};

trace_registry_t&
trace_registry()
{
    static auto*& registry = common::static_object<trace_registry_t>::construct();
    return *CHECK_NOTNULL(registry);
}

// Taking the open reference admits a callback. After stop, SERIALIZE_ALL still covers
// new kernels, but observing a drain never adds another kernel to the old activation.
struct dispatch_access_t
{
    claim_ptr_t                                  claim;
    std::shared_ptr<const dispatch_serializer_t> serialize_all;
};

dispatch_access_t
dispatch_access(rocprofiler_agent_id_t id)
{
    auto* controller = hsa::get_queue_controller();
    if(!controller || !controller->is_serialization_enabled()) return {};
    auto& registry = trace_registry();
    auto  lock     = std::lock_guard{registry.mutex};
    auto  it       = registry.agents.find(id);
    if(it == registry.agents.end()) return {};
    auto owner = it->second.lock();
    if(!owner || !owner->serializer) return {};
    return {owner->open ? owner : nullptr, owner->serialize_all ? owner->serializer : nullptr};
}

struct serialization_packet_t final : hsa::EmptyAQLPacket
{
    explicit serialization_packet_t(dispatch_access_t access)
    : access{std::move(access)}
    {}
    dispatch_access_t access;
};
}  // namespace

bool
is_active_on_agent(rocprofiler_agent_id_t id)
{
    auto [claim, serialize_all] = dispatch_access(id);
    return claim || serialize_all;
}

constexpr uint64_t MIN_BUFFER_SIZE = 1 << 20;  // 1MB minimum to give the GPU room before copies

struct cbdata_t
{
    rocprofiler_agent_id_t                          agent    = {.handle = 0};
    rocprofiler_thread_trace_shader_data_callback_t cb_fn    = nullptr;
    const rocprofiler_user_data_t*                  userdata = nullptr;
    std::vector<uint64_t>                           next_chunks{};

    aqlprofile_handle_t handle{};
};

// True once the HSA runtime is registered. Gates start_context() so pre-init
// start requests are deferred and replayed by start_active_contexts().
std::atomic<bool>&
hsa_inited()
{
    static std::atomic<bool> inited{false};
    return inited;
}

hsa_status_t
thread_trace_callback(uint32_t shader, void* buffer, uint64_t size, void* callback_data)
{
    auto& cb_data = *static_cast<cbdata_t*>(callback_data);

    // Clock storage is per XCC; select it using this callback's shader engine.
    auto clock = hsa::get_gpu_clock(cb_data.handle, shader);

    auto shader_data             = rocprofiler_thread_trace_shader_data_t{};
    shader_data.size             = sizeof(shader_data);
    shader_data.data             = buffer;
    shader_data.data_size        = size;
    shader_data.shader_engine_id = shader;
    shader_data.chunk_index      = cb_data.next_chunks[shader]++;
    shader_data.read_offset      = 0;
    shader_data.agent            = cb_data.agent;
    shader_data.flags            = ROCPROFILER_THREAD_TRACE_SHADER_DATA_FLAGS_END;
    shader_data.start_timestamp  = convert_timestamp(cb_data.agent, clock.start);
    shader_data.end_timestamp    = convert_timestamp(cb_data.agent, clock.latest);

    cb_data.cb_fn(shader_data, *cb_data.userdata);
    // The iterator guarantees the last chunk is tagged with END; here we just
    // ferry the data to the user callback.
    return HSA_STATUS_SUCCESS;
}

bool
thread_trace_parameter_pack::are_params_valid() const
{
    // Guard against the most common misconfigurations before touching HSA
    // state so we can fail early with a descriptive message.
    if(shader_cb_fn == nullptr)
    {
        ROCP_CI_LOG(WARNING) << "Callback cannot be null!";
        return false;
    }

    if(shader_engine_mask == 0) return false;

    if(buffer_size < MIN_BUFFER_SIZE)
    {
        ROCP_CI_LOG(WARNING) << "Invalid buffer size: " << buffer_size;
        return false;
    }

    if(target_cu > 0xF) return false;
    if(simd_select > 0xF) return false;  // Only 16 CUs and 4 SIMDs

    return true;
}

ThreadTracerAgent::ThreadTracerAgent(thread_trace_parameter_pack _params,
                                     rocprofiler_agent_id_t      cache)
: params(std::move(_params))
, agent_id(cache)
{
    if(params.resource_mode != ROCPROFILER_THREAD_TRACE_PARAMETER_RESOURCE_MODE_CODE_OBJECT)
        initialize_resources();

    codeobj_reg = std::make_unique<code_object::CodeobjCallbackRegistry>(
        [this](rocprofiler_agent_id_t _agent, uint64_t codeobj_id, uint64_t addr, uint64_t size) {
            if(_agent == this->agent_id) this->load_codeobj(codeobj_id, addr, size);
        },
        [this](uint64_t codeobj_id) { this->unload_codeobj(codeobj_id); });

    codeobj_reg->IterateLoaded();
}

void
ThreadTracerAgent::initialize_resources()
{
    ROCP_TRACE << "Constructing ATT instance for agent " << agent_id.handle;
    const auto* agent  = CHECK_NOTNULL(rocprofiler::agent::get_agent(agent_id));
    num_shader_engines = agent->num_shader_banks;
    params.shader_engine_mask =
        clamp_shader_engine_mask(params.shader_engine_mask, num_shader_engines);

    aql::ThreadTraceAQLPacketFactory factory{agent_id, params};
    control_packet = factory.construct_control_packet();
}

ThreadTracerAgent::~ThreadTracerAgent()
{
    {
        auto lock = std::lock_guard{trace_resources_mut};
        if(worker_flag) worker_flag->store(WORKER_FLAG_DESTRUCTOR);
    }
    codeobj_reg.reset();
    if(auto completion = stop_thread_trace())
    {
        signal_wait(*completion);
        iterate_data();
    }
}

std::unique_ptr<hsa::TraceControlAQLPacket>
ThreadTracerAgent::make_control_packet() const
{
    auto packet = std::make_unique<hsa::TraceControlAQLPacket>(*control_packet);
    packet->populate_before();
    packet->populate_after();
    return packet;
}

std::unique_ptr<hsa::TraceControlAQLPacket>
ThreadTracerAgent::get_start_packet(claim_ptr_t claim)
{
    auto lock = std::unique_lock{trace_resources_mut};
    if(!control_packet) return nullptr;
    if(!att_queue_enabled(*control_packet->pool().queue))
    {
        LOG_FIRST_N(WARNING, 1)
            << "Skipping dispatch ATT packet because the shared ATT queue is disabled on agent "
            << agent_id.handle;
        return nullptr;
    }
    auto packet = make_control_packet();
    auto trace  = dispatches.lock();
    if(!trace) dispatches = trace = std::make_shared<dispatch_trace_t>(std::move(claim));
    packet->dispatch_trace = std::move(trace);
    return packet;
}

void
ThreadTracerAgent::iterate_data(aqlprofile_handle_t handle, rocprofiler_user_data_t data)
{
    cbdata_t cb_dt{};

    cb_dt.agent  = agent_id;
    cb_dt.handle = handle;
    cb_dt.next_chunks.resize(num_shader_engines);
    // Walk each buffer produced by the ATT runtime and forward it to the
    // registered shader callback.
    cb_dt.cb_fn    = params.shader_cb_fn;
    cb_dt.userdata = &data;

    auto status = aqlprofile_att_iterate_data(handle, thread_trace_callback, &cb_dt);
    if(status == HSA_STATUS_ERROR_OUT_OF_RESOURCES)
        ROCP_WARNING << "Thread trace buffer full!";
    else if(status != HSA_STATUS_SUCCESS)
        ROCP_CI_LOG(ERROR) << "Failed to iterate ATT data: " << status;
}

void
ThreadTracerAgent::read_dispatch(const hsa::TraceControlAQLPacket& packet,
                                 rocprofiler_user_data_t           data)
{
    {
        auto lock = std::lock_guard{trace_resources_mut};
        if(dispatches.lock() != packet.dispatch_trace) return;
    }
    iterate_data(packet.GetHandle(), data);
}

void
ThreadTracerAgent::iterate_data()
{
    auto lock    = std::unique_lock{trace_resources_mut};
    auto capture = std::move(device_capture);
    if(capture) iterate_data(capture->GetHandle(), params.callback_userdata);
}

void
ThreadTracerAgent::load_codeobj(code_object_id_t id, uint64_t addr, uint64_t size)
{
    auto lk = std::unique_lock{trace_resources_mut};

    if(!control_packet)
    {
        try
        {
            initialize_resources();
        } catch(const std::exception& e)
        {
            // A deferred allocation failure must not escape the HSA code-object callback.
            ROCP_ERROR << "Unable to initialize thread-trace resources for agent "
                       << agent_id.handle << ": " << e.what();
            return;
        }
    }

    control_packet->add_codeobj(id, addr, size);
    // Keep shader metadata in sync while traces are live so symbol resolution
    // remains accurate in the emitted stream.

    auto trace = dispatches.lock();
    if(!trace && !device_capture && workers.empty())
    {
        // A device context may have started before this agent loaded any code objects.
        // Include the first code-object marker in the start packets and wait before
        // allowing the application's code-object load to finish.
        if(worker_flag && worker_flag->load() == WORKER_FLAG_RUNNING)
        {
            auto sig = start_thread_trace_locked();
            if(sig) signal_wait(*sig);
        }
        return;
    }

    hsa::CodeobjMarkerAQLPacket packet{control_packet->pool(), id, addr, size, false, false};
    auto sig = att_queue_submit(*control_packet->pool().queue, &packet.packet, true);
    if(sig) signal_wait(*sig);
}

void
ThreadTracerAgent::unload_codeobj(code_object_id_t id)
{
    auto lk = std::unique_lock{trace_resources_mut};

    if(!control_packet || !control_packet->remove_codeobj(id)) return;
    // Tear down metadata when code objects disappear to avoid dangling
    // references in the trace stream.
    auto trace = dispatches.lock();
    if(!trace && !device_capture && workers.empty()) return;

    hsa::CodeobjMarkerAQLPacket packet{control_packet->pool(), id, 0, 0, false, true};
    auto sig = att_queue_submit(*control_packet->pool().queue, &packet.packet, true);
    if(sig) signal_wait(*sig);
}

signal_ptr_t
ThreadTracerAgent::start_thread_trace(std::shared_ptr<std::atomic<int>> _flag)
{
    auto lock   = std::unique_lock{trace_resources_mut};
    worker_flag = std::move(_flag);
    if(!control_packet) return nullptr;
    return start_thread_trace_locked();
}

signal_ptr_t
ThreadTracerAgent::start_thread_trace_locked()
{
    ROCP_TRACE << "Starting thread trace for agent " << agent_id.handle;
    auto& queue = *control_packet->pool().queue;
    if(!att_queue_enabled(queue))
    {
        ROCP_WARNING << "Cannot restart thread trace after GPU buffer overflow for agent "
                     << agent_id.handle;
        return nullptr;
    }
    signal_ptr_t                                            producer_signal;
    std::vector<std::unique_ptr<hsa::SQTTBufferingPackets>> buffer_packets;
    if(params.num_buffers > 1)
    {
        workers.reserve(1 + params.num_buffers);
        producer_signal = make_signal(queue);
        if(!producer_signal) return nullptr;
        uint32_t i = 0;
        for(auto mask = params.shader_engine_mask; mask != 0; mask >>= 1, ++i)
        {
            if(mask & 1)
                buffer_packets.emplace_back(
                    std::make_unique<hsa::SQTTBufferingPackets>(control_packet->GetHandle(), i));
        }
    }
    auto control_packet_copy = make_control_packet();

    // Warm up the copy backend before tracing starts.
    if(params.num_buffers > 1)
    {
        auto& buffer = queue.cpu_buffers;
        if(!att_queue_copy(queue, buffer.at(0), buffer.at(1), MIN_BUFFER_SIZE)) return nullptr;
    }

    // Submit without waiting so all agents can be started in parallel.
    auto start_signal = att_queue_submit_signal_last(queue, control_packet_copy->before_krn_pkt);
    if(!start_signal) return nullptr;
    if(params.num_buffers > 1)
    {
        // Emit the optional buffer header first so consumers can prime state
        // before the main payload arrives. The header is chunk_index 0; the
        // producer thread continues the sequence from 1.

        auto worker_data         = std::make_shared<triple_buffer_shared_data_t>();
        worker_data->queue       = control_packet->pool().queue;
        worker_data->num_buffers = params.num_buffers;

        // Wire each slot to its CPU staging buffer. Slots default to FREE.
        for(size_t i = 0; i < worker_data->num_buffers; i++)
            worker_data->buffers[i].memory = queue.cpu_buffers.at(i);

        auto producer_data             = triple_buffer_producer_data_t{};
        producer_data.producer_running = worker_flag;
        producer_data.submit_signal    = std::move(producer_signal);
        producer_data.control_packet   = std::move(control_packet_copy);
        producer_data.copy_data_fn     = att_queue_copy;
        producer_data.shared           = worker_data;
        // gfx9 restarts the trace after a GPU buffer overflow.
        producer_data.restart_on_gpu_full =
            CHECK_NOTNULL(agent::get_agent(agent_id))->gfx_target_version < 100000;
        producer_data.buffer_size = params.buffer_size;
        producer_data.buffer_packets     = std::move(buffer_packets);
        producer_data.restart_trace      = [this](auto& snapshot) {
            auto snapshot_lock = std::unique_lock{trace_resources_mut};
            if(worker_flag->load() == WORKER_FLAG_DESTRUCTOR) return false;
            // Keep marker allocations alive in the producer until the next completed stop.
            snapshot = make_control_packet();
            return att_queue_submit_packets(*control_packet->pool().queue,
                                            snapshot->before_krn_pkt);
        };

        // Other call sites (kfd, internal_threading) wrap each std::thread
        // creation in its own pre/post pair, so match that convention.
        internal_threading::notify_pre_internal_thread_create(ROCPROFILER_LIBRARY);
        workers.emplace_back(producer_loop, std::move(producer_data));
        internal_threading::notify_post_internal_thread_create(ROCPROFILER_LIBRARY);

        // One consumer thread per slot. Each thread owns a single slot and
        // waits on its per-slot cv; callbacks run in parallel across slots.
        for(size_t i = 0; i < params.num_buffers; i++)
        {
            auto consumer_data        = triple_buffer_consumer_data_t{};
            consumer_data.callback_fn = params.shader_cb_fn;
            consumer_data.userdata    = params.callback_userdata;
            consumer_data.shared      = worker_data;
            consumer_data.slot_index  = i;

            internal_threading::notify_pre_internal_thread_create(ROCPROFILER_LIBRARY);
            workers.emplace_back(consumer_loop, std::move(consumer_data));
            internal_threading::notify_post_internal_thread_create(ROCPROFILER_LIBRARY);
        }
    }
    else
        device_capture = std::move(control_packet_copy);
    return start_signal;
}

signal_ptr_t
ThreadTracerAgent::stop_thread_trace()
{
    ROCP_TRACE << "Stopping Thread trace for agent " << agent_id.handle;
    auto lock = std::unique_lock{trace_resources_mut};

    if(!workers.empty())
    {
        int expected = WORKER_FLAG_RUNNING;
        worker_flag->compare_exchange_strong(expected, WORKER_FLAG_STOP);
        // Keep workers visible to code-object callbacks while the producer drains.
        lock.unlock();
        for(auto& thread : workers)
            thread.join();
        lock.lock();
        workers.clear();
    }
    worker_flag.reset();
    if(!device_capture) return {};
    auto signal =
        att_queue_submit_signal_last(*control_packet->pool().queue, device_capture->after_krn_pkt);
    if(!signal) device_capture.reset();
    return signal;
}

rocprofiler_status_t
ThreadTraceService::add_agent(rocprofiler_agent_id_t id, thread_trace_parameter_pack pack)
{
    auto& registry = trace_registry();
    auto  lock     = std::lock_guard{registry.mutex};
    // Tools may add or reconfigure an agent after starting a context during initialization.
    const bool started =
        !claims.empty() || (params.empty() && context::get_active_context(context_id));
    auto& slot  = registry.agents[id];
    auto  owner = slot.lock();
    if(started && owner && (!owner->open || owner->context_id != context_id))
        return ROCPROFILER_STATUS_ERROR_CONTEXT_CONFLICT;

    auto status = register_shared_trace_requirements(
        id, pack.buffer_size, pack.num_buffers, pack.shader_engine_mask);
    if(status != ROCPROFILER_STATUS_SUCCESS) return status;
    if(started)
    {
        if(owner)
            owner->serialize_all = pack.bSerialize;
        else
            slot = claims.emplace_back(
                std::make_shared<trace_claim_t>(id, context_id, is_dispatch(), pack.bSerialize));
    }
    params[id] = std::move(pack);
    return ROCPROFILER_STATUS_SUCCESS;
}

rocprofiler_status_t
ThreadTraceService::claim_agents()
{
    auto& registry = trace_registry();
    auto  lock     = std::lock_guard{registry.mutex};
    for(const auto& [id, _] : params)
        if(!registry.agents[id].expired()) return ROCPROFILER_STATUS_ERROR_CONTEXT_CONFLICT;

    claims_t pending;
    for(const auto& [id, pack] : params)
        pending.emplace_back(
            std::make_shared<trace_claim_t>(id, context_id, is_dispatch(), pack.bSerialize));
    for(auto& claim : pending)
        registry.agents.at(claim->agent) = claim;
    claims = std::move(pending);
    return ROCPROFILER_STATUS_SUCCESS;
}

ThreadTraceService::claims_t
ThreadTraceService::close_admission()
{
    auto lock = std::lock_guard{trace_registry().mutex};
    for(auto& claim : claims)
        claim->open = false;
    return std::exchange(claims, {});
}

bool
ThreadTraceService::requires_queue_intercept(std::optional<rocprofiler_agent_id_t> agent) const
{
    auto lock = std::lock_guard{trace_registry().mutex};
    for(const auto& [id, pack] : params)
    {
        if(agent && *agent != id) continue;
        if(is_dispatch()) return true;
        if(pack.perfcounter_ctrl && !pack.perfcounters.empty() &&
           rocprofiler::agent::get_agent(id)->gfx_target_version / 10000 == 9)
            return true;
    }
    return false;
}

void
ThreadTraceService::resource_init()
{
    auto lock       = std::unique_lock{agents_mut};
    auto configured = [this] {
        auto config_lock = std::lock_guard{trace_registry().mutex};
        return params;
    }();
    for(const auto& [id, pack] : configured)
    {
        if(!agent::get_hsa_agent(id).has_value()) continue;
        if(!agents.count(id)) agents[id] = std::make_unique<ThreadTracerAgent>(pack, id);
    }
}

void
ThreadTraceService::resource_deinit()
{
    // Agent destructors join workers and may destroy an HSA queue which waits on the
    // async completion thread. Drop the map lock before either, retaining GPU ownership.
    claims_t         retired_claims;
    decltype(agents) retired_agents;
    {
        auto lock = std::unique_lock{agents_mut};
        if(device_run) device_run->store(WORKER_FLAG_DESTRUCTOR);
        device_run.reset();
        retired_agents.swap(agents);
        retired_claims = close_admission();
    }
}

/**
 * Callback we get from HSA interceptor when a kernel packet is being enqueued.
 * We return an AQLPacket containing the start/stop/read packets for injection.
 */
hsa::write_packet_t
ThreadTraceService::pre_kernel_call(const rocprofiler_kernel_dispatch_info_t& dispatch,
                                    rocprofiler_user_data_t*                  user_data,
                                    const context::correlation_id*            corr_id)
{
    auto  id       = dispatch.agent_id;
    auto  access   = dispatch_access(id);
    auto& claim    = access.claim;
    auto  untraced = [&]() -> hsa::write_packet_t {
        if(!access.serialize_all) return {nullptr, false};
        return {std::make_unique<serialization_packet_t>(std::move(access)), true};
    };
    if(!claim) return untraced();
    auto* ctx = context::get_active_context(claim->context_id);
    if(!ctx || !ctx->thread_trace) return untraced();
    auto& service = *ctx->thread_trace;
    auto  lock    = std::shared_lock{service.agents_mut};
    auto  agent   = service.agents.find(id);
    if(agent == service.agents.end()) return untraced();
    const auto& parameters = agent->second->params;

    // Kernel-replay localized context control: a replay pass may disable this ATT context for the
    // pass -- skip the trace (but keep serialization) when it's forced off. No-op outside a replay
    // loop. See kernel_replay/local_context.hpp.
    if(auto ov = kernel_replay::local_context_override(claim->context_id); ov && !*ov)
        return untraced();

    auto control_flags = parameters.dispatch_cb_fn(
        id,
        dispatch.queue_id,
        {.internal = corr_id ? corr_id->internal : 0, .external = context::null_user_data},
        dispatch.kernel_id,
        dispatch.dispatch_id,
        parameters.callback_userdata.ptr,
        user_data);

    if(control_flags == ROCPROFILER_THREAD_TRACE_CONTROL_NONE) return untraced();

    auto packet = agent->second->get_start_packet(claim);
    if(!packet) return untraced();
    return {std::move(packet), true};
}

void
ThreadTraceService::post_kernel_call(const hsa::TraceControlAQLPacket& packet,
                                     rocprofiler_user_data_t           user_data)
{
    if(packet.after_krn_pkt.empty() || !packet.dispatch_trace) return;
    auto* ctx = context::get_registered_context(packet.dispatch_trace->claim->context_id);
    if(!ctx || !ctx->thread_trace) return;

    auto& tracer = *ctx->thread_trace;
    auto  lock   = std::shared_lock{tracer.agents_mut};
    auto  it     = tracer.agents.find(packet.dispatch_trace->claim->agent);
    if(it != tracer.agents.end()) it->second->read_dispatch(packet, user_data);
}

void
ThreadTraceService::release_claimed_agents()
{
    if(!is_dispatch())
    {
        auto lock = std::shared_lock{agents_mut};
        if(device_run) return;  // Running device hardware retains ownership until drained.
        close_admission();
        return;
    }
    close_admission();
}

void
ThreadTraceService::start_device()
{
    if(is_dispatch() || !hsa_inited().load()) return;
    auto lock = std::unique_lock{agents_mut};
    // A stop may have closed admission since start_active_contexts took its snapshot.
    if(device_run || agents.empty()) return;
    {
        auto guard = std::lock_guard{trace_registry().mutex};
        if(claims.empty()) return;
    }
    device_run     = std::make_shared<std::atomic<int>>(WORKER_FLAG_RUNNING);
    auto wait_list = std::vector<signal_ptr_t>{};
    for(auto& [_, tracer] : agents)
        wait_list.emplace_back(tracer->start_thread_trace(device_run));
    for(auto& sig : wait_list)
        if(sig) signal_wait(*sig);
}

void
ThreadTraceService::stop_context()
{
    if(is_dispatch())
    {
        close_admission();
        return;
    }
    auto lock    = std::unique_lock{agents_mut};
    auto retired = close_admission();
    if(!device_run) return;
    device_run->store(WORKER_FLAG_STOP);
    device_run.reset();
    auto wait_list = std::vector<signal_ptr_t>{};
    for(auto& [_, tracer] : agents)
        wait_list.emplace_back(tracer->stop_thread_trace());
    for(auto& sig : wait_list)
        if(sig) signal_wait(*sig);
    for(auto& [_, tracer] : agents)
        tracer->iterate_data();
}

void
initialize(HsaApiTable* table)
{
    ROCP_FATAL_IF(!table->core_ || !table->amd_ext_);

    try
    {
        for(auto& ctx : context::get_registered_contexts())
        {
            if(ctx->thread_trace) ctx->thread_trace->resource_init();
        }
    } catch(...)
    {
        for(auto& ctx : context::get_registered_contexts())
        {
            if(ctx->thread_trace) ctx->thread_trace->resource_deinit();
        }
        throw;
    }
}

void
start_active_contexts()
{
    // HSA resources now exist; allow start_context() to program the hardware.
    hsa_inited().store(true);

    // Replay device contexts started before hsa_init() (their start_context()
    // returned early). Must run after the queue infrastructure is initialized
    // (see registration.cpp); starting the SQTT hardware earlier hangs the GPU.
    for(auto& ctx : context::get_active_contexts())
    {
        if(ctx->thread_trace) ctx->thread_trace->start_device();
    }
}

void
finalize()
{
    ROCP_TRACE << "Finalize called";
    for(auto& ctx : context::get_registered_contexts())
    {
        if(ctx->thread_trace) ctx->thread_trace->resource_deinit();
    }

    // Packets retain their resource owners beyond tracer teardown.
    free_shared_trace_resources();

    code_object::finalize();
}
}  // namespace thread_trace
}  // namespace rocprofiler
