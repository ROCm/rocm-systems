// MIT License
//
// Copyright (c) 2024-2026 Advanced Micro Devices, Inc. All rights reserved.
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

#include "lib/rocprofiler-sdk/thread_trace/hsa_util.hpp"

#include "lib/common/environment.hpp"
#include "lib/common/filesystem.hpp"
#include "lib/common/static_object.hpp"
#include "lib/common/utility.hpp"
#include "lib/rocprofiler-sdk/agent.hpp"
#include "lib/rocprofiler-sdk/hsa/queue_controller.hpp"
#include "lib/rocprofiler-sdk/kfd/resource.hpp"

#ifndef _WIN32
#    include "lib/rocprofiler-sdk/platform/wsl/agent.hpp"
#endif
#include "lib/rocprofiler-sdk/registration.hpp"

#include <algorithm>
#include <atomic>
#include <bitset>
#include <cstring>
#include <map>
#include <thread>
#include <utility>

namespace rocprofiler
{
namespace thread_trace
{
using kfd::kfd_memory_kind_t;
namespace
{
constexpr size_t QUEUE_SIZE = 512;

bool
hsa_submit(const att_queue_t& queue, hsa_ext_amd_aql_pm4_packet_t* packet, att_signal_t* completion)
{
    auto*          core        = CHECK_NOTNULL(hsa::get_core_table());
    const uint64_t write_index = core->hsa_queue_add_write_index_relaxed_fn(queue.hsa_queue, 1);
    const size_t   index       = (write_index % queue.hsa_queue->size) * sizeof(*packet);
    auto*          slot =
        reinterpret_cast<uint32_t*>(static_cast<char*>(queue.hsa_queue->base_address) + index);
    const auto* packet_words = reinterpret_cast<const uint32_t*>(packet);

    std::memcpy(&slot[1], &packet_words[1], sizeof(*packet) - sizeof(uint32_t));
    if(completion)
    {
        completion->reset();
        reinterpret_cast<hsa_ext_amd_aql_pm4_packet_t*>(slot)->completion_signal =
            completion->handle();
    }
    reinterpret_cast<std::atomic<uint32_t>*>(slot)->store(packet_words[0],
                                                          std::memory_order_release);
    core->hsa_signal_store_screlease_fn(queue.hsa_queue->doorbell_signal, write_index);
    return true;
}

bool
kfd_submit(const att_queue_t& queue, hsa_ext_amd_aql_pm4_packet_t* packet, att_signal_t* completion)
{
    auto completion_handle = hsa_signal_t{};
    if(completion)
    {
        completion->reset();
        completion_handle = completion->handle();
    }
    if(!CHECK_NOTNULL(queue.kfd_copy_queue.get())->submit(*packet, completion_handle))
    {
        if(completion) completion->reset(0);
        ROCP_CI_LOG(ERROR) << "KFD ATT packet submission rejected";
        return false;
    }
    return true;
}
}  // namespace

att_signal_t::att_signal_t(const std::shared_ptr<kfd_memory_pool_t>& kfd_memory)
{
    if(kfd_memory)
    {
        _kfd_signal = kfd_signal_t::create(kfd_memory);
        return;
    }

    auto* ext    = CHECK_NOTNULL(hsa::get_amd_ext_table());
    auto  status = ext->hsa_amd_signal_create_fn(0, 0, nullptr, 0, &_hsa_signal);
    ROCP_FATAL_IF(status != HSA_STATUS_SUCCESS) << "Failed to create thread trace signal";
}

att_signal_t::~att_signal_t()
{
    if(_kfd_signal || _hsa_signal.handle == 0 || !can_release_hsa_resources()) return;
    wait();
    auto status = CHECK_NOTNULL(hsa::get_core_table())->hsa_signal_destroy_fn(_hsa_signal);
    ROCP_CI_LOG_IF(WARNING, status != HSA_STATUS_SUCCESS)
        << "Failed to destroy thread trace signal";
}

hsa_signal_t
att_signal_t::handle() const
{
    return _kfd_signal ? _kfd_signal->handle() : _hsa_signal;
}

void
att_signal_t::reset(int64_t value)
{
    if(_kfd_signal)
        _kfd_signal->reset(value);
    else
        CHECK_NOTNULL(hsa::get_core_table())->hsa_signal_store_screlease_fn(_hsa_signal, value);
}

void
att_signal_t::wait() const
{
    if(_kfd_signal)
    {
        _kfd_signal->wait();
        return;
    }

    auto wait_fn = CHECK_NOTNULL(hsa::get_core_table())->hsa_signal_wait_scacquire_fn;
    if(_hsa_signal.handle == 0) return;
    while(wait_fn(_hsa_signal, HSA_SIGNAL_CONDITION_EQ, 0, UINT64_MAX, HSA_WAIT_STATE_BLOCKED) != 0)
        std::this_thread::yield();
}

void
signal_wait(const att_signal_t& signal)
{
    signal.wait();
}

signal_ptr_t
make_signal(const att_queue_t& queue)
{
    auto result = std::make_unique<att_signal_t>(queue.kfd_memory);
    if(result->handle().handle == 0) return nullptr;
    return result;
}

namespace
{
struct agent_config_t
{
    std::vector<att_queue_t::output_buffer_t> output_buffers;
    uint64_t                                  staging_size  = 0;
    uint64_t                                  staging_count = 0;
    std::shared_ptr<att_queue_t>              queue;
};

struct shared_queues_t
{
    std::mutex                                       mutex;
    std::map<rocprofiler_agent_id_t, agent_config_t> agents;
};

shared_queues_t&
shared_queues()
{
    static auto*& queues = common::static_object<shared_queues_t>::construct();
    return *CHECK_NOTNULL(queues);
}

std::shared_ptr<att_queue_t>
make_att_queue(rocprofiler_agent_id_t agent_id, const agent_config_t& config)
{
    auto  result   = std::make_shared<att_queue_t>();
    auto& queue    = *result;
    queue.agent_id = agent_id;

#ifndef _WIN32
    if(!common::get_env(FORCE_HSA_ENV, false))
    {
        const auto& gpu = *CHECK_NOTNULL(agent::get_agent(agent_id));
        if(kfd_copy_queue_t::is_supported(gpu.gfx_target_version) &&
           common::filesystem::exists("/dev/kfd"))
        {
            queue.kfd_memory = kfd_memory_pool_t::create(gpu);
            if(!queue.kfd_memory)
                throw std::runtime_error{"Could not create KFD thread-trace memory pool"};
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

    if(queue.kfd_memory)
    {
        queue.kfd_copy_queue =
            kfd_copy_queue_t::create(queue.kfd_memory, config.output_buffers.front().capacity);
        if(!queue.kfd_copy_queue) return nullptr;
        queue.submit_fn = kfd_submit;
        queue.cpu_buffers.resize(config.staging_count, nullptr);
        for(auto& memory : queue.cpu_buffers)
        {
            memory = queue.kfd_memory->allocate(config.staging_size, kfd_memory_kind_t::host);
            if(!memory) return nullptr;
        }
        return result;
    }

    const auto* cache =
        CHECK_NOTNULL(rocprofiler::agent::get_agent_cache(rocprofiler::agent::get_agent(agent_id)));
    queue.hsa_agent = cache->get_hsa_agent();
    queue.near_cpu  = cache->near_cpu();

    queue.submit_fn = hsa_submit;
    auto* core      = CHECK_NOTNULL(hsa::get_core_table());
    auto* ext       = CHECK_NOTNULL(hsa::get_amd_ext_table());
    auto  status    = core->hsa_queue_create_fn(queue.hsa_agent,
                                            QUEUE_SIZE,
                                            HSA_QUEUE_TYPE_MULTI,
                                            nullptr,
                                            nullptr,
                                            UINT32_MAX,
                                            UINT32_MAX,
                                            &queue.hsa_queue);
    ROCP_FATAL_IF(status != HSA_STATUS_SUCCESS) << "Failed to create thread trace async queue";

    queue.cpu_buffers.resize(config.staging_count, nullptr);
    for(auto& memory : queue.cpu_buffers)
    {
        status = ext->hsa_amd_memory_pool_allocate_fn(
            cache->cpu_pool(), config.staging_size, 0, &memory);
        ROCP_FATAL_IF(status != HSA_STATUS_SUCCESS) << "Failed to allocate thread trace memory";
        status = ext->hsa_amd_agents_allow_access_fn(1, &queue.near_cpu, nullptr, memory);
        ROCP_FATAL_IF(status != HSA_STATUS_SUCCESS) << "Failed to allow CPU access";
        status = ext->hsa_amd_agents_allow_access_fn(1, &queue.hsa_agent, nullptr, memory);
        ROCP_FATAL_IF(status != HSA_STATUS_SUCCESS) << "Failed to allow GPU access";
    }
    if(config.staging_count > 0) queue.copy_signal = make_signal(queue);
    return result;
}

}  // namespace

rocprofiler_status_t
register_shared_trace_requirements(rocprofiler_agent_id_t agent_id,
                                   uint64_t               buffer_size,
                                   uint64_t               num_buffers,
                                   uint64_t               shader_engine_mask)
{
    const auto* agent = rocprofiler::agent::get_agent(agent_id);
    if(!agent) return ROCPROFILER_STATUS_ERROR_AGENT_NOT_FOUND;

    // Slot zero holds the whole capture. Each enabled SE also gets two ring slots in
    // multi-buffer mode. Grow only the slots actually used by this configuration.
    const auto mask    = clamp_shader_engine_mask(shader_engine_mask, agent->num_shader_banks);
    const auto engines = num_buffers > 1 ? std::bitset<64>{mask}.count() : 0;
    const auto slots   = 1 + (GPU_RING_BUFFERS - 1) * engines;
    const auto per_se  = engines ? buffer_size / engines + (buffer_size % engines != 0) : 0;
    const auto staging = num_buffers > 1 ? num_buffers : 0;

    auto& queues = shared_queues();
    auto  lock   = std::lock_guard{queues.mutex};
    auto& config = queues.agents[agent_id];
    if(config.queue)
    {
        const auto& buffers = config.queue->output_buffers;
        if(slots > buffers.size() || staging > config.staging_count ||
           (staging && buffer_size > config.staging_size))
            return ROCPROFILER_STATUS_ERROR_OUT_OF_RESOURCES;
        for(size_t i = 0; i < slots; ++i)
            if((i == 0 ? buffer_size : per_se) > buffers[i].capacity)
                return ROCPROFILER_STATUS_ERROR_OUT_OF_RESOURCES;
    }
    else
    {
        auto& buffers = config.output_buffers;
        if(slots > buffers.size()) buffers.resize(slots);
        for(size_t i = 0; i < slots; ++i)
            buffers[i].capacity = std::max(buffers[i].capacity, i == 0 ? buffer_size : per_se);
        if(staging) config.staging_size = std::max(config.staging_size, buffer_size);
        config.staging_count = std::max(config.staging_count, staging);
    }
    return ROCPROFILER_STATUS_SUCCESS;
}

std::shared_ptr<att_queue_t>
acquire_shared_trace_resources(rocprofiler_agent_id_t agent_id)
{
    auto& queues = shared_queues();
    auto  lock   = std::lock_guard{queues.mutex};
    auto& config = queues.agents.at(agent_id);
    if(!config.queue)
    {
        auto queue = make_att_queue(agent_id, config);
        if(!queue) throw std::runtime_error{"Could not create thread-trace queue"};
        queue->output_buffers = std::move(config.output_buffers);
        config.queue          = std::move(queue);
    }
    return config.queue;
}

void
free_shared_trace_resources()
{
    auto* queues = common::static_object<shared_queues_t>::get();
    if(!queues) return;
    decltype(queues->agents) retired;
    {
        auto lock = std::lock_guard{queues->mutex};
        retired.swap(queues->agents);
    }
    for(auto& [_, config] : retired)
        if(config.queue) att_queue_close(*config.queue);
}

bool
can_release_hsa_resources()
{
    return registration::get_fini_status() <= 0;
}

void*
att_queue_t::acquire_output_buffer(const hsa::TraceMemoryPool& pool, size_t slot, size_t size)
{
    auto lock = std::lock_guard{output_mutex};
    if(slot >= output_buffers.size() || size > output_buffers[slot].capacity)
    {
        ROCP_ERROR << "ATT output slot " << slot << " exceeds registered capacity for agent "
                   << agent_id.handle << " (requested " << size << " bytes)";
        return nullptr;
    }

    auto& buffer = output_buffers[slot];
    if(buffer.aligned) return buffer.aligned;
    if(kfd_memory)
    {
        buffer.raw     = kfd_memory->allocate(buffer.capacity, kfd_memory_kind_t::device);
        buffer.aligned = buffer.raw;
    }
    else
    {
        if(!pool.allocate_fn || !pool.free_fn) return nullptr;
        // Page-align the output and leave a guard page for cache flushes at the end.
        void* raw = nullptr;
        if(pool.allocate_fn(pool.gpu_pool_,
                            buffer.capacity + 0x2000,
                            hsa::hsa_amd_memory_pool_executable_flag,
                            &raw) != HSA_STATUS_SUCCESS)
            return nullptr;
        buffer.raw     = raw;
        buffer.free_fn = pool.free_fn;
        buffer.aligned =
            reinterpret_cast<void*>((reinterpret_cast<uintptr_t>(raw) + 0xFFF) & ~uintptr_t{0xFFF});
    }
    return buffer.aligned;
}

bool
att_queue_t::owns_output_buffer(void* ptr) const
{
    auto lock = std::lock_guard{output_mutex};
    return ptr && std::any_of(output_buffers.begin(),
                              output_buffers.end(),
                              [ptr](const auto& buffer) { return buffer.aligned == ptr; });
}

att_queue_t::~att_queue_t()
{
    copy_signal.reset();
    att_queue_close(*this);
    if(kfd_copy_queue) kfd_copy_queue->close();
    for(const auto& buffer : output_buffers)
    {
        if(!buffer.raw) continue;
        if(kfd_memory)
            kfd_memory->deallocate(buffer.raw);
        else if(can_release_hsa_resources())
            buffer.free_fn(buffer.raw);
    }
    if(kfd_memory)
    {
        for(auto* memory : cpu_buffers)
            kfd_memory->deallocate(memory);
    }
    else if(can_release_hsa_resources())
    {
        auto* ext = CHECK_NOTNULL(hsa::get_amd_ext_table());
        for(auto* memory : cpu_buffers)
        {
            auto status = ext->hsa_amd_memory_pool_free_fn(memory);
            ROCP_CI_LOG_IF(WARNING, status != HSA_STATUS_SUCCESS)
                << "Failed to free thread trace memory";
        }
    }
}

void
att_queue_close(att_queue_t& queue)
{
    auto* retired = static_cast<hsa_queue_t*>(nullptr);
    {
        auto lock       = std::unique_lock{queue.submit_mutex};
        queue.submit_fn = nullptr;
        retired         = std::exchange(queue.hsa_queue, nullptr);
    }
    if(retired && can_release_hsa_resources())
    {
        auto status = CHECK_NOTNULL(hsa::get_core_table())->hsa_queue_destroy_fn(retired);
        ROCP_CI_LOG_IF(WARNING, status != HSA_STATUS_SUCCESS)
            << "Failed to destroy thread trace queue";
    }
}

bool
att_queue_enabled(const att_queue_t& queue)
{
    auto lock = std::unique_lock{queue.submit_mutex};
    return queue.submit_fn != nullptr;
}

bool
att_queue_submit(const att_queue_t&            queue,
                 hsa_ext_amd_aql_pm4_packet_t* packet,
                 att_signal_t*                 completion)
{
    auto lock = std::unique_lock{queue.submit_mutex};
    if(!queue.submit_fn)
    {
        ROCP_TRACE << "Discarding ATT packet submission on disabled queue for agent "
                   << queue.agent_id.handle;
        return false;
    }
    return queue.submit_fn(queue, packet, completion);
}

signal_ptr_t
att_queue_submit(const att_queue_t& queue, hsa_ext_amd_aql_pm4_packet_t* packet, bool wait)
{
    auto signal = signal_ptr_t{};
    if(wait)
    {
        signal = make_signal(queue);
        if(!signal) return nullptr;
    }
    if(!att_queue_submit(queue, packet, signal.get())) return nullptr;
    return signal;
}

bool
att_queue_copy(att_queue_t& queue, void* dst, const void* src, size_t size)
{
    if(size == 0) return true;
    if(queue.kfd_copy_queue)
    {
        return queue.kfd_copy_queue->copy(dst, src, size);
    }

    auto& completion = *CHECK_NOTNULL(queue.copy_signal.get());
    completion.reset();
    auto status =
        CHECK_NOTNULL(hsa::get_amd_ext_table())
            ->hsa_amd_memory_async_copy_fn(
                dst, queue.near_cpu, src, queue.hsa_agent, size, 0, nullptr, completion.handle());
    if(status != HSA_STATUS_SUCCESS)
    {
        CHECK_NOTNULL(hsa::get_core_table())->hsa_signal_store_screlease_fn(completion.handle(), 0);
        ROCP_CI_LOG(ERROR) << "Failed to copy thread trace memory: " << status;
        return false;
    }
    completion.wait();
    return true;
}

}  // namespace thread_trace
}  // namespace rocprofiler
