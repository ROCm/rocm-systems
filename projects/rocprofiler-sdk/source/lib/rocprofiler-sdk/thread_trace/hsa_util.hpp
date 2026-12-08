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

#pragma once

#include "lib/rocprofiler-sdk/hsa/agent_cache.hpp"
#include "lib/rocprofiler-sdk/hsa/aql_packet.hpp"

#include <memory>
#include <mutex>
#include <vector>

namespace rocprofiler
{
namespace kfd
{
class kfd_copy_queue_t;
class kfd_memory_pool_t;
class kfd_signal_t;
}  // namespace kfd
namespace thread_trace
{
using kfd::kfd_copy_queue_t;
using kfd::kfd_memory_pool_t;
using kfd::kfd_signal_t;

class att_signal_t
{
public:
    explicit att_signal_t(const std::shared_ptr<kfd_memory_pool_t>& kfd_memory = {});
    ~att_signal_t();

    att_signal_t(const att_signal_t&) = delete;
    att_signal_t& operator=(const att_signal_t&) = delete;

    hsa_signal_t handle() const;
    void         reset(int64_t value = 1);
    void         wait() const;

private:
    hsa_signal_t                  _hsa_signal{};
    std::unique_ptr<kfd_signal_t> _kfd_signal{};
};

using signal_ptr_t = std::unique_ptr<att_signal_t>;

struct att_queue_t
{
    ~att_queue_t();

    // AQLProfile borrows the same per-agent output slot for each context's nth allocation.
    struct output_buffer_t
    {
        uint64_t                            capacity{};
        void*                               raw{};
        void*                               aligned{};
        decltype(hsa_amd_memory_pool_free)* free_fn{};
    };
    std::vector<output_buffer_t> output_buffers{};
    mutable std::mutex           output_mutex{};
    void* acquire_output_buffer(const hsa::TraceMemoryPool& pool, size_t slot, size_t size);
    bool  owns_output_buffer(void* ptr) const;

    std::shared_ptr<kfd_memory_pool_t> kfd_memory{};
    std::shared_ptr<kfd_copy_queue_t>  kfd_copy_queue{};
    signal_ptr_t                       copy_signal{};
    hsa_queue_t*                       hsa_queue{nullptr};
    std::vector<void*>                 cpu_buffers{};
    rocprofiler_agent_id_t             agent_id{};
    hsa_agent_t                        hsa_agent{};
    hsa_agent_t                        near_cpu{};

    // Serializes submissions with terminal disable after GPU overflow.
    mutable std::mutex submit_mutex{};
    bool (*submit_fn)(const att_queue_t&            self,
                      hsa_ext_amd_aql_pm4_packet_t* packet,
                      att_signal_t*                 completion){nullptr};
};

void
signal_wait(const att_signal_t& signal);

signal_ptr_t
make_signal(const att_queue_t& queue);

bool
att_queue_enabled(const att_queue_t& queue);

void
att_queue_close(att_queue_t& queue);

signal_ptr_t
att_queue_submit(const att_queue_t& queue, hsa_ext_amd_aql_pm4_packet_t* packet, bool wait);

bool
att_queue_submit(const att_queue_t&            queue,
                 hsa_ext_amd_aql_pm4_packet_t* packet,
                 att_signal_t*                 completion);

bool
att_queue_copy(att_queue_t& queue, void* dst, const void* src, size_t size);

template <typename VecType>
bool
att_queue_submit_packets(const att_queue_t& queue, VecType& packets, att_signal_t* signal = nullptr)
{
    for(size_t i = 0; i < packets.size(); ++i)
    {
        if(!att_queue_submit(queue, &packets.at(i), i + 1 == packets.size() ? signal : nullptr))
            return false;
    }
    return true;
}

template <typename VecType>
signal_ptr_t
att_queue_submit_signal_last(const att_queue_t& queue, VecType& packets)
{
    if(packets.empty()) return nullptr;
    auto signal = make_signal(queue);
    if(!signal || !att_queue_submit_packets(queue, packets, signal.get())) return nullptr;
    return signal;
}

inline constexpr uint64_t GPU_RING_BUFFERS = 3;
inline constexpr auto     FORCE_HSA_ENV    = "ROCPROFILER_SQTT_FORCE_HSA";

inline uint64_t
clamp_shader_engine_mask(uint64_t mask, uint32_t num_shader_banks)
{
    if(num_shader_banks < 64) mask &= (uint64_t{1} << num_shader_banks) - 1;
    return mask;
}

bool
can_release_hsa_resources();

rocprofiler_status_t
register_shared_trace_requirements(rocprofiler_agent_id_t agent_id,
                                   uint64_t               buffer_size,
                                   uint64_t               num_buffers,
                                   uint64_t               shader_engine_mask = 1);

std::shared_ptr<att_queue_t>
acquire_shared_trace_resources(rocprofiler_agent_id_t agent_id);

void
free_shared_trace_resources();

}  // namespace thread_trace
}  // namespace rocprofiler
