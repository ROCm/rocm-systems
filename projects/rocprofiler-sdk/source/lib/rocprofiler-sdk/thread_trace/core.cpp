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
#include "lib/rocprofiler-sdk/kfd/resource.hpp"
#include "lib/rocprofiler-sdk/thread_trace/threading.hpp"

#include "lib/common/container/stable_vector.hpp"
#include "lib/common/environment.hpp"
#include "lib/common/filesystem.hpp"
#include "lib/common/utility.hpp"
#include "lib/rocprofiler-sdk/agent.hpp"
#include "lib/rocprofiler-sdk/buffer.hpp"
#include "lib/rocprofiler-sdk/context/context.hpp"
#include "lib/rocprofiler-sdk/hsa/queue.hpp"
#include "lib/rocprofiler-sdk/hsa/queue_controller.hpp"
#include "lib/rocprofiler-sdk/hsa/queue_hooks/client_ids.hpp"
#include "lib/rocprofiler-sdk/internal_threading.hpp"
#include "lib/rocprofiler-sdk/kernel_replay/local_context.hpp"
#include "lib/rocprofiler-sdk/registration.hpp"

#ifndef _WIN32
#    include "lib/rocprofiler-sdk/platform/wsl/agent.hpp"
#endif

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

#define CHECK_HSA(fn, message)                                                                     \
    {                                                                                              \
        auto _status = (fn);                                                                       \
        if(_status != HSA_STATUS_SUCCESS)                                                          \
        {                                                                                          \
            ROCP_ERROR << "HSA Err: " << _status << '\n';                                          \
            throw std::runtime_error(message);                                                     \
        }                                                                                          \
    }

namespace rocprofiler
{
namespace thread_trace
{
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

// True between thread_trace::initialize(HsaApiTable*) and
// thread_trace::start_active_contexts(). Keeps ROCr attach-mode code-object
// replays from starting SQTT hardware before queue setup/interposition finish.
std::atomic<bool>&
hsa_registration_in_progress()
{
    static std::atomic<bool> in_progress{false};
    return in_progress;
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

    if(target_cu > 0xF) return false;    // negative values are resolved per agent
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
    // Subsequent starts reuse the queue and packet factory.
    ROCP_TRACE << "Constructing ATT instance for agent " << agent_id.handle;
    const auto* agent  = CHECK_NOTNULL(rocprofiler::agent::get_agent(agent_id));
    num_shader_engines = agent->num_shader_banks;
    params.shader_engine_mask &= (uint64_t{1} << num_shader_engines) - 1;

    const bool   multi_buffer = params.num_buffers > 1;
    const size_t staging_n    = multi_buffer ? params.num_buffers : 0;

    std::shared_ptr<kfd_memory_pool_t> memory;
#ifndef _WIN32
    if(!common::get_env("ROCPROFILER_SQTT_FORCE_HSA", false))
    {
        const auto& gpu = *CHECK_NOTNULL(agent::get_agent(agent_id));
        if(kfd_copy_queue_t::is_supported(gpu.gfx_target_version) &&
           common::filesystem::exists("/dev/kfd"))
        {
            memory = kfd_memory_pool_t::create(gpu);
            if(!memory) throw std::runtime_error{"Could not create KFD thread-trace memory pool"};
        }
        else if(!platform::wsl::is_available())
        {
            static auto once = std::once_flag{};
            std::call_once(once, []() {
                ROCP_CI_LOG(WARNING)
                    << "Direct KFD thread trace is unavailable or unsupported for this "
                       "GPU; using the ROCr/HSA thread-trace backend";
            });
        }
    }
#endif

    auto new_queue = make_att_queue(agent_id, params.buffer_size, staging_n, memory);
    if(!new_queue) throw std::runtime_error{"Could not create thread-trace queue"};
    auto new_factory = std::make_unique<aql::ThreadTraceAQLPacketFactory>(
        agent_id, params, memory, new_queue->kfd_copy_queue);
    auto new_control_packet = new_factory->construct_control_packet();

    queue          = std::move(new_queue);
    factory        = std::move(new_factory);
    control_packet = std::move(new_control_packet);
}

ThreadTracerAgent::~ThreadTracerAgent()
{
    if(active_traces.load() > 0)
        if(auto flag = worker_flag) flag->store(WORKER_FLAG_DESTRUCTOR);
    codeobj_reg.reset();
    signal_ptr_t completion;

    if(active_traces.load() > 0)
    {
        completion = stop_thread_trace();
        if(completion)
        {
            signal_wait(*completion);
            iterate_data();
        }
    }
    // Packet/marker destructors share the pool. Close the engines while all
    // command, signal and trace allocations are still owned.
    if(queue && queue->kfd_copy_queue) queue->kfd_copy_queue->close();
}

/**
 * Callback we get from HSA interceptor when a kernel packet is being enqueued.
 * We return an AQLPacket containing the start/stop/read packets for injection.
 */
std::unique_ptr<hsa::TraceControlAQLPacket>
ThreadTracerAgent::get_control(bool bStart)
{
    auto active_resources = std::make_unique<hsa::TraceControlAQLPacket>(*control_packet);
    // Clone the control packet so callers can safely mutate state without
    // racing with concurrent dispatches.
    active_resources->clear();

    if(bStart) active_traces.fetch_add(1);

    return active_resources;
}

std::unique_ptr<hsa::TraceControlAQLPacket>
ThreadTracerAgent::get_start_packet()
{
    auto lock = std::unique_lock{trace_resources_mut};
    if(!control_packet) return nullptr;
    return get_control(true);
}

void
ThreadTracerAgent::iterate_data(aqlprofile_handle_t handle, rocprofiler_user_data_t data)
{
    if(active_traces.load() <= 0) return;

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

    active_traces.fetch_sub(1);
}

void
ThreadTracerAgent::iterate_data()
{
    // Already executed by producer thread, skip
    if(params.num_buffers > 1) return;

    auto lock = std::unique_lock{trace_resources_mut};
    if(!control_packet) return;
    iterate_data(control_packet->GetHandle(), params.callback_userdata);
}

void
ThreadTracerAgent::load_codeobj(code_object_id_t id, uint64_t addr, uint64_t size)
{
    auto lk = std::unique_lock{trace_resources_mut};

    if(!queue)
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

    if(active_traces.load() < 1)
    {
        // A device context may have started before this agent loaded any code objects.
        // Include the first code-object marker in the start packets and wait before
        // allowing the application's code-object load to finish.
        if(!hsa_registration_in_progress().load(std::memory_order_acquire) && worker_flag &&
           worker_flag->load() == WORKER_FLAG_RUNNING)
        {
            auto sig = start_thread_trace_locked();
            if(sig) signal_wait(*sig);
        }
        return;
    }

    auto packet = factory->construct_load_marker_packet(id, addr, size);
    auto sig    = att_queue_submit(*queue, &packet->packet, true);
    if(sig) signal_wait(*sig);
}

void
ThreadTracerAgent::unload_codeobj(code_object_id_t id)
{
    auto lk = std::unique_lock{trace_resources_mut};

    if(!control_packet || !control_packet->remove_codeobj(id)) return;
    // Tear down metadata when code objects disappear to avoid dangling
    // references in the trace stream.
    if(!queue || active_traces.load() < 1) return;

    auto packet = factory->construct_unload_marker_packet(id);
    auto sig    = att_queue_submit(*queue, &packet->packet, true);
    if(sig) signal_wait(*sig);
}

signal_ptr_t
ThreadTracerAgent::start_thread_trace(std::shared_ptr<std::atomic<int>> _flag)
{
    auto lock   = std::unique_lock{trace_resources_mut};
    worker_flag = std::move(_flag);
    if(!queue || active_traces.load() > 0) return nullptr;
    return start_thread_trace_locked();
}

namespace
{
bool
is_kfd_supported_agent(rocprofiler_agent_id_t agent_id)
{
#ifndef _WIN32
    if(common::get_env("ROCPROFILER_SQTT_FORCE_HSA", false)) return false;
    const auto* gpu = agent::get_agent(agent_id);
    return gpu != nullptr && kfd::kfd_copy_queue_t::is_supported(gpu->gfx_target_version) &&
           common::filesystem::exists("/dev/kfd");
#else
    (void) agent_id;
    return false;
#endif
}
}  // namespace

signal_ptr_t
ThreadTracerAgent::start_thread_trace_locked()
{
    ROCP_TRACE << "Starting thread trace for agent " << agent_id.handle;
    if(!att_queue_enabled(*queue))
    {
        ROCP_WARNING << "Cannot restart thread trace after GPU buffer overflow for agent "
                     << agent_id.handle;
        return nullptr;
    }
    signal_ptr_t                                            producer_signal;
    std::vector<std::unique_ptr<hsa::SQTTBufferingPackets>> buffer_packets;
    if(params.num_buffers > 1)
    {
        producer_signal = make_signal(*queue);
        if(!producer_signal) return nullptr;
        for(uint64_t i = 0; (params.shader_engine_mask >> i) != 0; i++)
        {
            if((params.shader_engine_mask >> i) % 2 == 1)
                buffer_packets.emplace_back(
                    std::make_unique<hsa::SQTTBufferingPackets>(control_packet->GetHandle(), i));
        }
    }
    auto control_packet_copy = get_control(true);
    control_packet_copy->populate_before();
    control_packet_copy->populate_after();

    // Warm up the copy backend before tracing starts.
    if(params.num_buffers > 1)
    {
        auto& buffer = queue->cpu_buffers;
        if(!att_queue_copy(*queue, buffer.at(0), buffer.at(1), MIN_BUFFER_SIZE))
        {
            active_traces.fetch_sub(1);
            return nullptr;
        }
    }

    // Submit without waiting so all agents can be started in parallel.
    auto start_signal = att_queue_submit_signal_last(*queue, control_packet_copy->before_krn_pkt);
    if(!start_signal)
    {
        active_traces.fetch_sub(1);
        return nullptr;
    }
    if(params.num_buffers > 1)
    {
        // Emit the optional buffer header first so consumers can prime state
        // before the main payload arrives. The header is chunk_index 0; the
        // producer thread continues the sequence from 1.

        auto worker_data         = std::make_shared<triple_buffer_shared_data_t>();
        worker_data->queue       = queue.get();  // non-owning; ThreadTracerAgent owns queue
        worker_data->num_buffers = params.num_buffers;

        // Wire each slot to its CPU staging buffer. Slots default to FREE.
        for(size_t i = 0; i < worker_data->num_buffers; i++)
            worker_data->buffers[i].memory = worker_data->queue->cpu_buffers.at(i);

        auto producer_data             = triple_buffer_producer_data_t{};
        producer_data.producer_running = worker_flag;
        producer_data.submit_signal    = std::move(producer_signal);
        producer_data.control_packet   = std::move(control_packet_copy);
        producer_data.copy_data_fn     = att_queue_copy;
        producer_data.shared           = worker_data;
        // gfx9 restarts the trace after a GPU buffer overflow.
        producer_data.restart_on_gpu_full =
            CHECK_NOTNULL(agent::get_agent(agent_id))->gfx_target_version < 100000;
        producer_data.buffer_packets = std::move(buffer_packets);
        producer_data.restart_trace  = [this](auto& snapshot) {
            auto snapshot_lock = std::unique_lock{trace_resources_mut};
            // Keep marker allocations alive in the producer until the next completed stop.
            snapshot = get_control();
            snapshot->populate_before();
            snapshot->populate_after();
            return att_queue_submit_packets(*queue, snapshot->before_krn_pkt);
        };

        // Other call sites (kfd, internal_threading) wrap each std::thread
        // creation in its own pre/post pair, so match that convention.
        internal_threading::notify_pre_internal_thread_create(ROCPROFILER_LIBRARY);
        producer = std::thread{producer_loop, std::move(producer_data)};
        internal_threading::notify_post_internal_thread_create(ROCPROFILER_LIBRARY);

        // One consumer thread per slot. Each thread owns a single slot and
        // waits on its per-slot cv; callbacks run in parallel across slots.
        consumers.reserve(params.num_buffers);
        for(size_t i = 0; i < params.num_buffers; i++)
        {
            auto consumer_data        = triple_buffer_consumer_data_t{};
            consumer_data.callback_fn = params.shader_cb_fn;
            consumer_data.userdata    = params.callback_userdata;
            consumer_data.shared      = worker_data;
            consumer_data.slot_index  = i;

            internal_threading::notify_pre_internal_thread_create(ROCPROFILER_LIBRARY);
            consumers.emplace_back(consumer_loop, std::move(consumer_data));
            internal_threading::notify_post_internal_thread_create(ROCPROFILER_LIBRARY);
        }
    }
    return start_signal;
}

signal_ptr_t
ThreadTracerAgent::stop_thread_trace()
{
    ROCP_TRACE << "Stopping Thread trace for agent " << agent_id.handle;
    auto lock = std::unique_lock{trace_resources_mut};

    if(active_traces.load() == 0)
    {
        worker_flag = nullptr;
        return nullptr;
    }

    if(params.num_buffers > 1)
    {
        int expected = WORKER_FLAG_RUNNING;
        worker_flag->compare_exchange_strong(expected, WORKER_FLAG_STOP);

        // agent_mut serializes lifecycle calls; the producer may lock resources while finishing.
        lock.unlock();
        if(producer.joinable()) producer.join();
        for(auto& t : consumers)
            if(t.joinable()) t.join();
        lock.lock();
        consumers.clear();
        active_traces.fetch_sub(1);
        worker_flag = nullptr;
        return nullptr;
    }
    else
    {
        worker_flag = nullptr;
        control_packet->clear();
        control_packet->populate_after();
        // Submit without waiting; DeviceThreadTracer::stop_context fans out
        // submissions across agents and waits on every signal in parallel
        // before calling iterate_data.
        return att_queue_submit_signal_last(*queue, control_packet->after_krn_pkt);
    }
}

// Single buffering: inject the stop packets directly and return.
void
DispatchThreadTracer::resource_init()
{
    auto rocp_agents = rocprofiler::agent::get_agents();

    auto lk = std::unique_lock{agents_map_mut};

    for(const auto* rocp_agent : rocp_agents)
    {
        auto it = params.find(rocp_agent->id);
        if(it == params.end()) continue;

        // Dispatch mode traces through intercepted HSA queues, so it still requires an
        // agent that ROCr exposes.
        if(!rocprofiler::agent::get_hsa_agent(rocp_agent).has_value())
        {
            ROCP_CI_LOG_IF(TRACE, rocp_agent->runtime_visibility.hsa != 0)
                << fmt::format("Could not find HSA Agent for agent-{} (handle={}, name={})",
                               rocp_agent->node_id,
                               rocp_agent->id.handle,
                               rocp_agent->name);
            continue;
        }
        agents[rocp_agent->id] = std::make_unique<ThreadTracerAgent>(it->second, rocp_agent->id);
    }
}

uint64_t
DispatchThreadTracer::allocate_tracer_id()
{
    static auto _counter = std::atomic<uint64_t>{1};
    return _counter.fetch_add(1, std::memory_order_relaxed);
}

void
DispatchThreadTracer::resource_deinit()
{
    if(enabled.exchange(false, std::memory_order_acq_rel))
    {
        const auto serialization_agents = configured_agents();
        if(auto* controller = hsa::get_queue_controller())
            controller->disable_serialization(serialization_agents);
    }

    ROCP_TRACE << "Clearing agents";
    // Destroy the agents only after releasing agents_map_mut: a completion can be waiting for it
    // in post_kernel_call on ROCr's async signal handler thread, and on the HSA backend an
    // agent's destructor calls hsa_queue_destroy(), which waits on that same thread.
    auto retired = decltype(agents){};
    {
        auto lk = std::unique_lock{agents_map_mut};
        retired.swap(agents);
    }
}

/**
 * Callback we get from HSA interceptor when a kernel packet is being enqueued.
 * We return an AQLPacket containing the start/stop/read packets for injection.
 */
hsa::write_packet_t
DispatchThreadTracer::pre_kernel_call(const hsa::Queue&              queue,
                                      rocprofiler_kernel_id_t        kernel_id,
                                      rocprofiler_dispatch_id_t      dispatch_id,
                                      rocprofiler_user_data_t*       user_data,
                                      const context::correlation_id* corr_id)
{
    rocprofiler_async_correlation_id_t rocprof_corr_id =
        rocprofiler_async_correlation_id_t{.internal = 0, .external = context::null_user_data};

    if(corr_id)
    {
        rocprof_corr_id.internal = corr_id->internal;
    }
    // TODO: Get external

    std::shared_lock<std::shared_mutex> lk(agents_map_mut);

    auto it = agents.find(queue.get_agent().get_rocp_agent()->id);

    if(it == agents.end()) return {nullptr, false};

    auto&       agent      = *CHECK_NOTNULL(it->second);
    const auto& parameters = agent.params;

    // stop_context() clears enabled before it drops the serialization reference, and the context
    // stays in the active array until both are done. A dispatch in that window is treated like an
    // untraced one: with SERIALIZE_ALL it must still take the barriers, or it overlaps a traced
    // dispatch that is still running. Once serialization is disabled the serializer ignores it.
    if(!enabled.load(std::memory_order_acquire)) return {nullptr, parameters.bSerialize};

    // Kernel-replay localized context control: a replay pass may disable this ATT context for the
    // pass -- skip the trace (but keep serialization) when it's forced off. No-op outside a replay
    // loop. See kernel_replay/local_context.hpp.
    if(auto ov = kernel_replay::local_context_override(parameters.context_id); ov && !*ov)
        return {nullptr, parameters.bSerialize};

    auto control_flags = parameters.dispatch_cb_fn(queue.get_agent().get_rocp_agent()->id,
                                                   queue.get_id(),
                                                   rocprof_corr_id,
                                                   kernel_id,
                                                   dispatch_id,
                                                   parameters.callback_userdata.ptr,
                                                   user_data);

    if(control_flags == ROCPROFILER_THREAD_TRACE_CONTROL_NONE)
        return {nullptr, parameters.bSerialize};

    auto packet = agent.get_start_packet();
    if(!packet) return {nullptr, parameters.bSerialize};
    packet->SetOwner(tracer_id);
    post_move_data.fetch_add(1);
    packet->populate_before();
    packet->populate_after();
    return {std::move(packet), true};
}

void
DispatchThreadTracer::post_kernel_call(DispatchThreadTracer::inst_pkt_t& aql,
                                       const hsa::queue_info_session_t& /*session*/,
                                       const hsa::packet_data_t& packet_data)
{
    if(post_move_data.load() < 1) return;

    for(auto& aql_pkt : aql)
    {
        if(aql_pkt.second != hsa::queue_hooks::THREAD_TRACE_CLIENT_ID) continue;

        auto* pkt = dynamic_cast<hsa::TraceControlAQLPacket*>(aql_pkt.first.get());
        if(!pkt) continue;
        if(pkt->GetOwner() != tracer_id) continue;

        std::shared_lock<std::shared_mutex> lk(agents_map_mut);
        post_move_data.fetch_sub(1);

        if(pkt->after_krn_pkt.empty()) continue;

        auto it = agents.find(pkt->GetAgent());
        if(it != agents.end() && it->second != nullptr)
            it->second->iterate_data(pkt->GetHandle(), packet_data.user_data);
    }
}

std::unordered_set<rocprofiler_agent_id_t>
DispatchThreadTracer::configured_agents() const
{
    auto                                result = std::unordered_set<rocprofiler_agent_id_t>{};
    std::shared_lock<std::shared_mutex> lk(agents_map_mut);
    for(const auto& [agent_id, _] : params)
        result.insert(agent_id);
    return result;
}

bool
DispatchThreadTracer::collects_on(rocprofiler_agent_id_t agent_id) const
{
    std::shared_lock<std::shared_mutex> lk(agents_map_mut);
    return params.count(agent_id) > 0;
}

bool
DispatchThreadTracer::intersects(const DispatchThreadTracer& rhs) const
{
    if(this == &rhs)
    {
        std::shared_lock<std::shared_mutex> lk(agents_map_mut);
        return !params.empty();
    }

    auto lk     = std::shared_lock<std::shared_mutex>{agents_map_mut, std::defer_lock};
    auto lk_rhs = std::shared_lock<std::shared_mutex>{rhs.agents_map_mut, std::defer_lock};
    std::lock(lk, lk_rhs);
    for(const auto& [agent_id, _] : params)
    {
        if(rhs.params.count(agent_id) > 0) return true;
    }
    return false;
}

void
DispatchThreadTracer::start_context()
{
    // An empty agent set means every agent.
    const auto serialization_agents = configured_agents();
    CHECK_NOTNULL(hsa::get_queue_controller())->enable_serialization(serialization_agents);
    enabled.store(true, std::memory_order_release);
}

void
DispatchThreadTracer::stop_context()
{
    // Stop injecting ATT packets before transitioning serialization. Completion hooks continue
    // to route already-tagged packets via kernel_dispatch_phase_exit_hook even after the context
    // stops.
    if(!enabled.exchange(false, std::memory_order_acq_rel)) return;

    const auto serialization_agents = configured_agents();
    if(auto* controller = hsa::get_queue_controller())
        controller->disable_serialization(serialization_agents);
}

DeviceThreadTracer::DeviceThreadTracer()
{
    worker_flag = std::make_shared<std::atomic<int>>(WORKER_FLAG_STOP);
}

void
DeviceThreadTracer::add_agent(rocprofiler_agent_id_t id, thread_trace_parameter_pack _params)
{
    std::unique_lock<std::mutex> lk(agent_mut);
    auto [it, _] = params.insert_or_assign(id, std::move(_params));
    // Re-configuring an agent replaces any pre-allocated shell so params stay in sync.
    agents.erase(id);
    // In CODE_OBJECT resource mode on KFD-capable agents, register the lightweight
    // ThreadTracerAgent shell immediately (it defers KFD/GPU allocation until the
    // first code-object load) so non-ROCr runtimes can drive ATT without HSA init.
    if(it->second.resource_mode == ROCPROFILER_THREAD_TRACE_PARAMETER_RESOURCE_MODE_CODE_OBJECT &&
       is_kfd_supported_agent(id))
    {
        agents[id] = std::make_unique<ThreadTracerAgent>(it->second, id);
    }
}

void
DeviceThreadTracer::resource_init()
{
    auto rocp_agents = rocprofiler::agent::get_agents();

    std::unique_lock<std::mutex> lk(agent_mut);

    for(const auto* rocp_agent : rocp_agents)
    {
        auto it = params.find(CHECK_NOTNULL(rocp_agent)->id);
        if(it == params.end()) continue;
        if(agents.find(it->first) != agents.end()) continue;

        if(!rocprofiler::agent::get_hsa_agent(rocp_agent).has_value())
        {
            ROCP_TRACE << "Could not find HSA Agent for " << rocp_agent->id.handle
                       << ". This agent maybe isolated by ROCR_VISIBLE_DEVICES env variable";
            continue;
        }

        agents[it->first] = std::make_unique<ThreadTracerAgent>(it->second, rocp_agent->id);
    }
}

void
DeviceThreadTracer::resource_deinit()
{
    ROCP_TRACE << "Clearing agents";
    std::unique_lock<std::mutex> lk(agent_mut);
    agents.clear();
}

void
DeviceThreadTracer::start_context()
{
    if(hsa_registration_in_progress().load(std::memory_order_acquire))
    {
        ROCP_INFO << "Device thread trace start requested during HSA registration; deferring";
        return;
    }

    ROCP_INFO << "Start device thread trace context";
    CHECK_NOTNULL(worker_flag);
    std::unique_lock<std::mutex> lk(agent_mut);

    if(agents.empty())
    {
        if(!hsa_inited().load())
            ROCP_INFO << "Device thread trace start requested before hsa_init; deferring";
        else
            ROCP_WARNING << "Thread trace context not present for agent!";
        return;
    }
    int expected = WORKER_FLAG_STOP;
    if(!worker_flag->compare_exchange_strong(expected, WORKER_FLAG_RUNNING) &&
       expected != WORKER_FLAG_RUNNING)
    {
        ROCP_CI_LOG(ERROR) << "Unable to start thread trace worker thread";
        return;
    }
    auto wait_list = std::vector<signal_ptr_t>{};

    for(auto& [_, tracer] : agents)
        wait_list.emplace_back(tracer->start_thread_trace(worker_flag));

    for(auto& sig : wait_list)
        if(sig) signal_wait(*sig);
}

void
DeviceThreadTracer::stop_context()
{
    auto lock = std::unique_lock{agent_mut};

    if(agents.empty()) return;

    ROCP_INFO << "Stopping device thread trace context";

    int expected = WORKER_FLAG_RUNNING;
    if(auto flag = worker_flag) flag->compare_exchange_strong(expected, WORKER_FLAG_STOP);

    auto wait_list = std::vector<signal_ptr_t>{};

    for(auto& [_, tracer] : agents)
        wait_list.emplace_back(tracer->stop_thread_trace());

    // Wait on every agent's after-packets explicitly so iterate_data only runs
    // once the GPU has drained the trace; mirrors start_context's parallel wait.
    for(auto& sig : wait_list)
        if(sig) signal_wait(*sig);

    for(auto& [_, tracer] : agents)
        tracer->iterate_data();
}

void
initialize(HsaApiTable* table)
{
    ROCP_FATAL_IF(!table->core_ || !table->amd_ext_);

    hsa_registration_in_progress().store(true, std::memory_order_release);
    try
    {
        for(auto& ctx : context::get_registered_contexts())
        {
            if(ctx->device_thread_trace) ctx->device_thread_trace->resource_init();
            if(ctx->dispatch_thread_trace) ctx->dispatch_thread_trace->resource_init();
        }
    } catch(...)
    {
        hsa_registration_in_progress().store(false, std::memory_order_release);
        for(auto& ctx : context::get_registered_contexts())
        {
            if(ctx->device_thread_trace) ctx->device_thread_trace->resource_deinit();
            if(ctx->dispatch_thread_trace) ctx->dispatch_thread_trace->resource_deinit();
        }
        throw;
    }
}

void
start_active_contexts()
{
    // HSA resources now exist; allow start_context() to program the hardware.
    hsa_registration_in_progress().store(false, std::memory_order_release);
    hsa_inited().store(true, std::memory_order_release);

    // Replay device contexts started before hsa_init() (their start_context()
    // returned early). Must run after the queue infrastructure is initialized
    // (see registration.cpp); starting the SQTT hardware earlier hangs the GPU.
    for(auto& ctx : context::get_active_contexts())
    {
        if(ctx->device_thread_trace) ctx->device_thread_trace->start_context();
    }
}

void
finalize()
{
    ROCP_TRACE << "Finalize called";
    for(auto& ctx : context::get_registered_contexts())
    {
        // A forked child inherits the tracers but not their producer/consumer threads, queues or
        // signals. Stopping them would join threads that only exist in the parent, or wait on a
        // stop packet that never runs, and hang the child at exit. Leak them, as the other
        // services do (see internal_threading::fork_stale()).
        if(internal_threading::fork_stale())
        {
            auto* mctx =
                context::get_mutable_registered_context(rocprofiler_context_id_t{ctx->context_idx});
            if(mctx)
            {
                (void) mctx->device_thread_trace.release();
                (void) mctx->dispatch_thread_trace.release();
            }
            continue;
        }

        if(ctx->device_thread_trace) ctx->device_thread_trace->resource_deinit();
        if(ctx->dispatch_thread_trace) ctx->dispatch_thread_trace->resource_deinit();
    }

    code_object::finalize();
}
}  // namespace thread_trace
}  // namespace rocprofiler
