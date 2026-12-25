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

#include "agent.hpp"
#include <cstring>

#define CHECK_HSA(x)                                                                               \
    if((x) != HSA_STATUS_SUCCESS)                                                                  \
    {                                                                                              \
        std::cerr << __FILE__ << " error at " << __LINE__ << std::endl;                            \
        exit(-1);                                                                                  \
    }

std::vector<std::shared_ptr<AgentInfo>> AgentInfo::gpu_agents{};
hsa_agent_t                             AgentInfo::cpu_agent{0};

hsa_amd_memory_pool_t AgentInfo::cpu_pool;
hsa_amd_memory_pool_t AgentInfo::kernarg_pool;

void
AgentInfo::add_event(aqlprofile_pmc_event_t block,
                     const std::string&     counter,
                     int                    block_cnt,
                     int                    event_id)
{
    block.event_id = event_id;
    std::vector<aqlprofile_pmc_event_t> cnt{};
    for(int i = 0; i < block_cnt; i++)
    {
        block.block_index = i;
        cnt.push_back(block);
    }
    counters[counter] = std::move(cnt);
}

hsa_status_t
AgentInfo::get_agent_handle_cb(hsa_agent_t agent, void* /*userdata*/)
{
    hsa_device_type_t type;

    CHECK_HSA(hsa_agent_get_info(agent, HSA_AGENT_INFO_DEVICE, &type));

    if(type == HSA_DEVICE_TYPE_CPU)
    {
        cpu_agent = agent;
        return HSA_STATUS_SUCCESS;
    }

    std::shared_ptr<AgentInfo> info = std::make_shared<AgentInfo>();
    info->hsa_agent                 = agent;
    CHECK_HSA(hsa_agent_get_info(agent, HSA_AGENT_INFO_NAME, info->gfxip.data()));
    CHECK_HSA(hsa_agent_get_info(
        agent, static_cast<hsa_agent_info_t>(HSA_AMD_AGENT_INFO_NUM_XCC), &info->info.xcc_num));
    CHECK_HSA(
        hsa_agent_get_info(agent,
                           static_cast<hsa_agent_info_t>(HSA_AMD_AGENT_INFO_NUM_SHADER_ENGINES),
                           &info->info.se_num));
    CHECK_HSA(
        hsa_agent_get_info(agent,
                           static_cast<hsa_agent_info_t>(HSA_AMD_AGENT_INFO_COMPUTE_UNIT_COUNT),
                           &info->info.cu_num));
    CHECK_HSA(hsa_agent_get_info(
        agent,
        static_cast<hsa_agent_info_t>(HSA_AMD_AGENT_INFO_NUM_SHADER_ARRAYS_PER_SE),
        &info->info.shader_arrays_per_se));

    info->info.agent_gfxip = info->gfxip.data();
    CHECK_HSA(aqlprofile_register_agent(&info->handle, &info->info));

    gpu_agents.push_back(info);
    return HSA_STATUS_SUCCESS;
}

hsa_status_t
FindGlobalPool(hsa_amd_memory_pool_t pool, void* /*data*/)
{
    hsa_amd_segment_t segment;
    CHECK_HSA(hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_SEGMENT, &segment));

    if(HSA_AMD_SEGMENT_GLOBAL != segment) return HSA_STATUS_SUCCESS;

    uint32_t flag;
    CHECK_HSA(hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS, &flag));
    uint32_t karg_st = flag & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_KERNARG_INIT;

    if(karg_st != 0u)
        AgentInfo::kernarg_pool = pool;
    else
        AgentInfo::cpu_pool = pool;

    return HSA_STATUS_SUCCESS;
}

void
AgentInfo::iterate_agents()
{
    CHECK_HSA(hsa_iterate_agents(get_agent_handle_cb, nullptr));
    CHECK_HSA(hsa_amd_agent_iterate_memory_pools(cpu_agent, FindGlobalPool, nullptr));
}

bool
Queue::Submit(hsa_ext_amd_aql_pm4_packet_t* packet, bool wait) const
{
    hsa_signal_t completion_signal{};
    if(wait)
    {
        CHECK_HSA(hsa_signal_create(1, 0, nullptr, &completion_signal));
        packet->completion_signal = completion_signal;
    }

    const uint64_t write_idx = hsa_queue_add_write_index_relaxed(queue, 1);

    size_t index      = (write_idx % queue->size) * sizeof(hsa_ext_amd_aql_pm4_packet_t);
    auto*  queue_slot = reinterpret_cast<uint32_t*>(size_t(queue->base_address) + index);  // NOLINT

    const auto* slot_data = reinterpret_cast<const uint32_t*>(packet);

    std::memcpy(
        &queue_slot[1], &slot_data[1], sizeof(hsa_ext_amd_aql_pm4_packet_t) - sizeof(uint32_t));
    auto* header = reinterpret_cast<std::atomic<uint32_t>*>(queue_slot);

    header->store(slot_data[0], std::memory_order_release);
    hsa_signal_store_screlease(queue->doorbell_signal, write_idx);

    if(wait)
    {
        hsa_signal_wait_acquire(completion_signal,
                                HSA_SIGNAL_CONDITION_LT,
                                1,
                                static_cast<uint64_t>(-1),
                                HSA_WAIT_STATE_BLOCKED);
        hsa_signal_destroy(completion_signal);
        packet->completion_signal.handle = 0;
    }

    return true;
}

Queue::Queue(std::shared_ptr<AgentInfo>& _agent)
: agent(_agent)
{
    CHECK_HSA(hsa_queue_create(agent->hsa_agent,
                               64,
                               HSA_QUEUE_TYPE_SINGLE,
                               nullptr,
                               nullptr,
                               UINT32_MAX,
                               UINT32_MAX,
                               &this->queue));
}

void
Queue::flush()
{
    return;
    hsa_barrier_and_packet_t barrier{};
    barrier.header = HSA_PACKET_TYPE_BARRIER_OR | (1 << HSA_PACKET_HEADER_BARRIER);
    barrier.header |= HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE;
    barrier.header |= HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE;
    Submit((hsa_ext_amd_aql_pm4_packet_t*) &barrier);
}
