// MIT License
//
// Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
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

#include "lib/rocprofiler-sdk/thread_trace/shared_trace_resources.hpp"

#include "lib/common/environment.hpp"
#include "lib/common/filesystem.hpp"
#include "lib/common/logging.hpp"
#include "lib/common/static_object.hpp"
#include "lib/rocprofiler-sdk/agent.hpp"
#include "lib/rocprofiler-sdk/hsa/hsa.hpp"
#include "lib/rocprofiler-sdk/kfd/resource.hpp"
#ifndef _WIN32
#    include "lib/rocprofiler-sdk/platform/wsl/agent.hpp"
#endif
#include "lib/rocprofiler-sdk/registration.hpp"
#include "lib/rocprofiler-sdk/thread_trace/hsa_util.hpp"

#include <rocprofiler-sdk/cxx/operators.hpp>

#include <hsa/hsa_ext_amd.h>

#include <algorithm>
#include <map>
#include <mutex>
#include <stdexcept>
#include <utility>
#include <variant>
#include <vector>

namespace rocprofiler
{
namespace thread_trace
{
namespace
{
// Over-allocate, then round the returned pointer up to a 4K page. The round-up consumes
// up to one page of the padding; the second padding page is a tail guard so cache-flush
// operations at the end of the buffer cannot spill into the next allocation. The KFD
// allocator pads and page-aligns internally, so this only applies to the ROCr path.
constexpr size_t PAGE_ALIGN_PADDING = 0x2000;
constexpr size_t PAGE_ALIGN_MASK    = 0xFFFul;

// The first acquisition freezes the registered capacity in the live resource object.
using manager_entry_t = std::variant<trace_resource_requirements_t, agent_trace_resources_ptr_t>;

class SharedTraceResourceManager
{
public:
    rocprofiler_status_t register_requirements(rocprofiler_agent_id_t agent_id,
                                               uint64_t               buffer_size,
                                               uint64_t               num_buffers,
                                               uint64_t               shader_engine_mask)
    {
        const auto* agent = rocprofiler::agent::get_agent(agent_id);
        if(!agent) return ROCPROFILER_STATUS_ERROR_AGENT_NOT_FOUND;

        // Coupled to AQLProfile's ATT allocation sequence: slot 0 is the common output buffer
        // of buffer_size, followed in multi-buffer mode by (GPU_RING_BUFFERS - 1) * active_se
        // per-SE buffers whose size AQLProfile rounds down from buffer_size / active_se.
        auto requested_output_sizes = std::vector<uint64_t>{buffer_size};
        if(num_buffers > 1)
        {
            shader_engine_mask =
                clamp_shader_engine_mask(shader_engine_mask, agent->num_shader_banks);
            auto active_se = uint64_t{0};
            for(; shader_engine_mask != 0; shader_engine_mask >>= 1)
                active_se += shader_engine_mask & 1;
            if(active_se > 0)
                requested_output_sizes.resize(
                    1 + (GPU_RING_BUFFERS - 1) * active_se,
                    buffer_size / active_se + (buffer_size % active_se != 0 ? 1 : 0));
        }
        const uint64_t output_slot_count  = requested_output_sizes.size();
        const uint64_t staging_slot_count = num_buffers > 1 ? num_buffers : 0;

        auto  lk    = std::lock_guard{m_mutex};
        auto& entry = m_agents[agent_id];

        if(auto* resources = std::get_if<agent_trace_resources_ptr_t>(&entry))
        {
            const auto& capacity          = (*resources)->requirements();
            const auto& output_slot_sizes = capacity.output_slot_sizes;
            bool        fits              = output_slot_count <= output_slot_sizes.size() &&
                        staging_slot_count <= capacity.staging_slot_count &&
                        (staging_slot_count == 0 || buffer_size <= capacity.max_staging_size);
            for(uint64_t slot = 0; fits && slot < output_slot_count; ++slot)
                fits = requested_output_sizes.at(slot) <= output_slot_sizes.at(slot);

            ROCP_WARNING_IF(!fits)
                << "ATT configuration for agent " << agent_id.handle
                << " exceeds initialized shared capacity (output_slots=" << output_slot_count << "/"
                << output_slot_sizes.size() << ", staging_slots=" << staging_slot_count << "/"
                << capacity.staging_slot_count << ", buffer_size=" << buffer_size
                << ", max_staging_size=" << capacity.max_staging_size << ")";
            return fits ? ROCPROFILER_STATUS_SUCCESS : ROCPROFILER_STATUS_ERROR_OUT_OF_RESOURCES;
        }

        auto& requirements      = std::get<trace_resource_requirements_t>(entry);
        auto& output_slot_sizes = requirements.output_slot_sizes;
        if(output_slot_sizes.size() < output_slot_count)
            output_slot_sizes.resize(output_slot_count, 0);
        for(uint64_t slot = 0; slot < output_slot_count; ++slot)
            output_slot_sizes[slot] =
                std::max(output_slot_sizes[slot], requested_output_sizes.at(slot));

        if(staging_slot_count > 0)
        {
            requirements.staging_slot_count =
                std::max(requirements.staging_slot_count, staging_slot_count);
            requirements.max_staging_size = std::max(requirements.max_staging_size, buffer_size);
        }
        return ROCPROFILER_STATUS_SUCCESS;
    }

    agent_trace_resources_ptr_t acquire(rocprofiler_agent_id_t agent_id)
    {
        auto lk = std::lock_guard{m_mutex};
        auto it = m_agents.find(agent_id);

        if(it == m_agents.end())
            throw std::runtime_error{"ATT resource requirements were not registered"};

        auto& entry = it->second;
        if(auto* requirements = std::get_if<trace_resource_requirements_t>(&entry))
            entry = std::make_shared<AgentTraceResources>(agent_id, *requirements);
        return std::get<agent_trace_resources_ptr_t>(entry);
    }

    void shutdown()
    {
        auto retired = agent_resource_map_t{};
        {
            auto lock = std::lock_guard{m_mutex};
            retired.swap(m_agents);
        }
        for(auto& [_, entry] : retired)
            if(auto* resources = std::get_if<agent_trace_resources_ptr_t>(&entry))
                (*resources)->close_submission_queue();
    }

private:
    using agent_resource_map_t = std::map<rocprofiler_agent_id_t, manager_entry_t>;

    std::mutex           m_mutex  = {};
    agent_resource_map_t m_agents = {};
};

SharedTraceResourceManager&
get_manager()
{
    static auto*& manager = common::static_object<SharedTraceResourceManager>::construct();
    return *CHECK_NOTNULL(manager);
}

SharedTraceResourceManager*
peek_manager()
{
    return common::static_object<SharedTraceResourceManager>::get();
}

}  // namespace

AgentTraceResources::AgentTraceResources(rocprofiler_agent_id_t        agent_id,
                                         trace_resource_requirements_t requirements)
: m_requirements(std::move(requirements))
, m_output_buffers(m_requirements.output_slot_sizes.size())
{
    // Slot zero holds the full trace buffer. Every per-SE slot is at most this large.
    const auto max_copy_size = m_requirements.output_slot_sizes.at(0);

    auto kfd_memory = std::shared_ptr<kfd_memory_pool_t>{};
#ifndef _WIN32
    if(!common::get_env(FORCE_HSA_ENV, false))
    {
        const auto& gpu = *CHECK_NOTNULL(agent::get_agent(agent_id));
        if(kfd_copy_queue_t::is_supported(gpu.gfx_target_version) &&
           common::filesystem::exists("/dev/kfd"))
        {
            kfd_memory = kfd_memory_pool_t::create(gpu);
            if(!kfd_memory)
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

    m_queue = make_att_queue(agent_id,
                             m_requirements.max_staging_size,
                             m_requirements.staging_slot_count,
                             std::move(kfd_memory),
                             max_copy_size);
    if(!m_queue) throw std::runtime_error{"Could not create thread-trace queue"};
}

AgentTraceResources::~AgentTraceResources()
{
    // The queue closes its engines before the output slots they reference are released.
    auto kfd_mem = kfd_memory();
    m_queue.reset();

    for(auto& buffer : m_output_buffers)
    {
        if(!buffer.raw) continue;
        if(kfd_mem)
            kfd_mem->deallocate(buffer.raw);
        else if(buffer.free_fn && can_release_hsa_resources())
            buffer.free_fn(buffer.raw);
    }
}

att_queue_t&
AgentTraceResources::queue()
{
    return *CHECK_NOTNULL(m_queue.get());
}

void
AgentTraceResources::close_submission_queue()
{
    if(m_queue) att_queue_close(*m_queue);
}

const std::shared_ptr<kfd_memory_pool_t>&
AgentTraceResources::kfd_memory() const
{
    return CHECK_NOTNULL(m_queue.get())->kfd_memory;
}

const std::shared_ptr<kfd_copy_queue_t>&
AgentTraceResources::kfd_copy_queue() const
{
    return CHECK_NOTNULL(m_queue.get())->kfd_copy_queue;
}

void*
AgentTraceResources::acquire_output_buffer(const rocr_output_allocator_t& allocator,
                                           size_t                         slot,
                                           uint64_t                       requested_size)
{
    auto lk = std::lock_guard{m_mutex};
    if(slot >= m_requirements.output_slot_sizes.size() ||
       requested_size > m_requirements.output_slot_sizes.at(slot))
    {
        ROCP_ERROR << "ATT output request exceeds registered capacity for agent "
                   << agent_id().handle << " (slot=" << slot
                   << ", registered_slots=" << m_requirements.output_slot_sizes.size()
                   << ", requested_size=" << requested_size << ", slot_capacity="
                   << (slot < m_requirements.output_slot_sizes.size()
                           ? m_requirements.output_slot_sizes.at(slot)
                           : 0)
                   << ")";
        return nullptr;
    }

    const uint64_t slot_size = m_requirements.output_slot_sizes.at(slot);

    auto& buffer = m_output_buffers.at(slot);
    if(buffer.aligned) return buffer.aligned;

    if(const auto& kfd_mem = kfd_memory())
    {
        // KFD rounds the allocation up to a page and honours the page alignment
        // itself, so no manual padding is needed here.
        buffer.raw = kfd_mem->allocate(slot_size, kfd::kfd_memory_kind_t::device);
        if(!buffer.raw)
        {
            ROCP_ERROR << "Failed to allocate " << slot_size << " byte thread trace buffer (slot "
                       << slot << ") for agent " << agent_id().handle;
            return nullptr;
        }
        buffer.aligned = buffer.raw;
        return buffer.aligned;
    }

    if(!allocator.allocate_fn || !allocator.free_fn)
    {
        ROCP_ERROR << "Missing ROCr allocator callbacks for ATT output buffer on agent "
                   << agent_id().handle;
        return nullptr;
    }

    auto* raw    = static_cast<void*>(nullptr);
    auto  status = allocator.allocate_fn(allocator.gpu_pool,
                                        slot_size + PAGE_ALIGN_PADDING,
                                        hsa::hsa_amd_memory_pool_executable_flag,
                                        &raw);
    if(status != HSA_STATUS_SUCCESS || raw == nullptr)
    {
        ROCP_ERROR << "Failed to allocate " << slot_size << " byte thread trace buffer (slot "
                   << slot << ") for agent " << agent_id().handle << ": " << status;
        return nullptr;
    }

    buffer.raw     = raw;
    buffer.aligned = reinterpret_cast<void*>(  // NOLINT(performance-no-int-to-ptr)
        (reinterpret_cast<uintptr_t>(raw) + PAGE_ALIGN_MASK) & ~PAGE_ALIGN_MASK);
    buffer.free_fn = allocator.free_fn;
    return buffer.aligned;
}

bool
AgentTraceResources::owns_output_buffer(void* ptr) const
{
    if(!ptr) return false;
    auto lk = std::lock_guard{m_mutex};
    return std::any_of(m_output_buffers.begin(), m_output_buffers.end(), [ptr](const auto& buffer) {
        return buffer.aligned == ptr;
    });
}

rocprofiler_agent_id_t
AgentTraceResources::agent_id() const
{
    return m_queue->agent_id;
}

bool
can_release_hsa_resources()
{
    return registration::get_fini_status() <= 0;
}

rocprofiler_status_t
register_shared_trace_requirements(rocprofiler_agent_id_t agent_id,
                                   uint64_t               buffer_size,
                                   uint64_t               num_buffers,
                                   uint64_t               shader_engine_mask)
{
    return get_manager().register_requirements(
        agent_id, buffer_size, num_buffers, shader_engine_mask);
}

agent_trace_resources_ptr_t
acquire_shared_trace_resources(rocprofiler_agent_id_t agent_id)
{
    return get_manager().acquire(agent_id);
}

void
free_shared_trace_resources()
{
    // Finalization runs for every process, including those that never configured ATT.
    // Skip it entirely rather than constructing the manager just to clear nothing.
    if(auto* manager = peek_manager()) manager->shutdown();
}

}  // namespace thread_trace
}  // namespace rocprofiler
