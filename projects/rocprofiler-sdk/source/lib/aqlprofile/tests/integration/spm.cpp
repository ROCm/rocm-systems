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

#include "spm.hpp"

#include <cassert>
#include <iomanip>
#include <iostream>
#include <stdexcept>

#include "counter.hpp"
#include "workload.hpp"

namespace
{
struct DebugSpmBufferDesc
{
    uint32_t version;
    uint32_t global_num_line;
    uint32_t se_num_line;
    uint32_t num_se;
    uint32_t num_sa;
    uint32_t num_wgp;
    uint32_t num_xcc;
    size_t   num_events;

    const uint16_t* counter_map() const { return reinterpret_cast<const uint16_t*>(this + 1); }
};

}  // namespace

SPMPacket::SPMPacket(AgentInfo&                      agent,
                     const std::vector<std::string>& counters,
                     const SpmOptions&               options)
: hsa_agent_(agent.hsa_agent)
, options_(options)
{
    constexpr hsa_ext_amd_aql_pm4_packet_t null_packet = {
        .header            = 0,
        .pm4_command       = {0},
        .completion_signal = {.handle = 0},
    };
    packets_.start_packet = null_packet;
    packets_.stop_packet  = null_packet;

    for(const auto& counter : counters)
    {
        const auto it = agent.counters.find(counter);
        if(it == agent.counters.end()) throw std::runtime_error("Unknown SPM counter: " + counter);

        if(it->second.empty()) throw std::runtime_error("Empty SPM counter: " + counter);

        const auto& event = it->second.at(0);
        bool        valid = false;
        CHECK_HSA(aqlprofile_validate_pmc_event(agent.handle, &event, &valid));
        if(!valid) throw std::runtime_error("Unsupported SPM counter: " + counter);

        for(const auto& ev : it->second)
            events_.push_back(ev);
        for(size_t i = 0; i < it->second.size(); ++i)
            event_names_.push_back(counter);
        results_.emplace(counter, 0);
    }

    aqlprofile_spm_parameter_t parameters[] = {
        {AQLPROFILE_SPM_PARAMETER_TYPE_SAMPLE_INTERVAL, options_.sample_interval},
        {AQLPROFILE_SPM_PARAMETER_TYPE_SAMPLE_MODE, options_.sample_mode},
        {AQLPROFILE_SPM_PARAMETER_TYPE_TIMEOUT, options_.timeout},
    };

    aqlprofile_spm_profile_t profile{};
    profile.aql_agent       = agent.handle;
    profile.hsa_agent       = agent.hsa_agent;
    profile.events          = events_.data();
    profile.event_count     = events_.size();
    profile.parameters      = parameters;
    profile.parameter_count = sizeof(parameters) / sizeof(parameters[0]);
    profile.alloc_cb        = &SPMPacket::Alloc;
    profile.dealloc_cb      = &SPMPacket::Free;
    profile.memcpy_cb       = &SPMPacket::Copy;
    profile.userdata        = this;

    CHECK_HSA(aqlprofile_spm_create_packets(&handle_, &desc_, &packets_, profile, 0));
    packets_.start_packet.header = HSA_PACKET_TYPE_VENDOR_SPECIFIC << HSA_PACKET_HEADER_TYPE;
    packets_.stop_packet.header  = HSA_PACKET_TYPE_VENDOR_SPECIFIC << HSA_PACKET_HEADER_TYPE;
}

SPMPacket::~SPMPacket()
{
    if(handle_.handle != 0) aqlprofile_spm_delete_packets(handle_);
}

hsa_status_t
SPMPacket::Alloc(void** ptr, size_t size, aqlprofile_buffer_desc_flags_t flags, void* data)
{
    auto* packet = reinterpret_cast<SPMPacket*>(data);
    assert(packet && "Invalid spm packet");
    if(flags.memory_hint != AQLPROFILE_MEMORY_HINT_DEVICE_UNCACHED)
    {
        CHECK_HSA(hsa_amd_memory_pool_allocate(
            AgentInfo::cpu_pool, size, HSA_AMD_MEMORY_POOL_EXECUTABLE_FLAG, ptr));
        CHECK_HSA(hsa_amd_memory_fill(*ptr, 0u, size / sizeof(uint32_t)));
        return hsa_amd_agents_allow_access(1, &packet->hsa_agent_, nullptr, *ptr);
    }

    CHECK_HSA(hsa_amd_memory_pool_allocate(
        AgentInfo::kernarg_pool, size, HSA_AMD_MEMORY_POOL_EXECUTABLE_FLAG, ptr));
    CHECK_HSA(hsa_amd_memory_fill(*ptr, 0u, size / sizeof(uint32_t)));
    return hsa_amd_agents_allow_access(1, &packet->hsa_agent_, nullptr, *ptr);
}

void
SPMPacket::Free(void* ptr, void*)
{
    if(ptr == nullptr) return;
    hsa_amd_memory_pool_free(ptr);
}

hsa_status_t
SPMPacket::Copy(void* dst, const void* src, size_t size, void*)
{
    if(size == 0) return HSA_STATUS_SUCCESS;
    return hsa_memory_copy(dst, src, size);
}

void
SPMPacket::decode_callback(uint64_t, uint64_t value, uint64_t index, int, void* userdata)
{
    auto* state = static_cast<DecodeState*>(userdata);
    if(index >= state->packet->event_names_.size())
    {
        state->status = HSA_STATUS_ERROR_INVALID_ARGUMENT;
        return;
    }
    state->packet->results_.at(state->packet->event_names_.at(index)) +=
        static_cast<int64_t>(value);
}

void
SPMPacket::data_callback(aqlprofile_spm_buffer_handle_t handle,
                         void*                          spm_data,
                         size_t                         size,
                         int,
                         void* userdata)
{
    auto* state = static_cast<DecodeState*>(userdata);
    state->callback_count++;
    state->callback_handles.push_back(handle);
    state->callback_sizes.push_back(size);
    if(state->status != HSA_STATUS_SUCCESS) return;

    uint64_t seg_size = 0;
    state->status     = aqlprofile_spm_decode_query(
        state->packet->desc_, AQLPROFILE_SPM_DECODE_QUERY_SEG_SIZE, &seg_size);
    if(state->status != HSA_STATUS_SUCCESS) return;

    const auto* bytes = static_cast<const uint8_t*>(spm_data);
    state->raw_data.insert(state->raw_data.end(), bytes, bytes + size);
}

void
SPMPacket::start()
{
    decode_state_.callback_count = 0;
    decode_state_.status         = HSA_STATUS_SUCCESS;
    decode_state_.callback_handles.clear();
    decode_state_.callback_sizes.clear();
    decode_state_.raw_data.clear();
    for(auto& [name, value] : results_)
    {
        (void) name;
        value = 0;
    }
    CHECK_HSA(aqlprofile_spm_start(handle_, &SPMPacket::data_callback, &decode_state_));
}

void
SPMPacket::stop()
{
    CHECK_HSA(aqlprofile_spm_stop(handle_));
    if(decode_state_.status == HSA_STATUS_SUCCESS && !decode_state_.raw_data.empty())
    {
        decode_state_.status = aqlprofile_spm_decode_stream_v1(desc_,
                                                               &SPMPacket::decode_callback,
                                                               decode_state_.raw_data.data(),
                                                               decode_state_.raw_data.size(),
                                                               &decode_state_);
    }
    if(options_.dump_segments || decode_state_.status != HSA_STATUS_SUCCESS) dump_first_segment();
    CHECK_HSA(decode_state_.status);
}

void
SPMPacket::dump_first_segment() const
{
    if(decode_state_.raw_data.empty()) return;

    uint64_t seg_size = 0;
    CHECK_HSA(aqlprofile_spm_decode_query(desc_, AQLPROFILE_SPM_DECODE_QUERY_SEG_SIZE, &seg_size));
    if(seg_size == 0 || decode_state_.raw_data.size() < seg_size) return;

    const size_t words16       = seg_size / sizeof(uint16_t);
    const size_t segment_count = decode_state_.raw_data.size() / seg_size;
    const auto*  desc          = reinterpret_cast<const DebugSpmBufferDesc*>(desc_.data);
    std::vector<aqlprofile_spm_buffer_handle_t> segment_xcc(segment_count, 0);

    std::cout << "SPM non-zero segment dump (16-bit words)" << std::endl;
    std::cout << " - seg_size_bytes: " << seg_size << std::endl;
    std::cout << " - global_num_line: " << desc->global_num_line << std::endl;
    std::cout << " - se_num_line: " << desc->se_num_line << std::endl;
    std::cout << " - num_se: " << desc->num_se << std::endl;
    std::cout << " - num_sa: " << desc->num_sa << std::endl;
    std::cout << " - num_wgp: " << desc->num_wgp << std::endl;
    std::cout << " - num_events: " << desc->num_events << std::endl;
    std::cout << " - segment_count: " << segment_count << std::endl;

    if(seg_size != 0 && !decode_state_.callback_handles.empty())
    {
        size_t segment_begin = 0;
        std::cout << " - callback segment ownership:" << std::endl;
        for(size_t i = 0; i < decode_state_.callback_handles.size(); ++i)
        {
            const auto bytes = decode_state_.callback_sizes.at(i);
            const auto segs  = bytes / seg_size;
            const auto end   = (segs == 0) ? segment_begin : (segment_begin + segs - 1);
            std::cout << "   handle=" << decode_state_.callback_handles.at(i) << " segments=["
                      << segment_begin << ',' << end << "]"
                      << " count=" << segs << " bytes=" << bytes << std::endl;
            for(size_t j = 0; j < segs && segment_begin + j < segment_count; ++j)
            {
                segment_xcc[segment_begin + j] = decode_state_.callback_handles.at(i);
            }
            segment_begin += segs;
        }
    }

    for(size_t i = 0; i < event_names_.size(); ++i)
    {
        const uint16_t map = desc->counter_map()[i];
        std::cout << " - counter_map[" << i << "] " << event_names_[i] << ": raw=0x" << std::hex
                  << map << std::dec << std::endl;
    }

    for(size_t seg = 0; seg < segment_count; ++seg)
    {
        const auto* segment =
            reinterpret_cast<const uint16_t*>(decode_state_.raw_data.data() + seg * seg_size);
        bool has_non_zero = false;
        for(size_t word = 0; word < words16; ++word)
        {
            if(segment[word] != 0)
            {
                has_non_zero = true;
                break;
            }
        }
        if(!has_non_zero) continue;

        std::cout << " - global_segment[" << seg << "] xcc[" << segment_xcc[seg] << ']'
                  << std::endl;
        for(size_t line = 0; line < words16; line += 16)
        {
            std::cout << "   " << std::setw(3) << line / 16 << ':';
            for(size_t col = 0; col < 16 && line + col < words16; ++col)
            {
                std::cout << ' ' << std::hex << std::setw(4) << std::setfill('0')
                          << segment[line + col];
            }
            std::cout << std::dec << std::setfill(' ') << std::endl;
        }
    }
}

std::map<std::string, int64_t>
SPMPacket::collect(Queue& queue, IWorkload& load)
{
    start();
    queue.flush();
    if(!queue.Submit(&packets_.start_packet))
        throw std::runtime_error("SPM packet submission failed");

    load.run();

    queue.flush();
    if(!queue.Submit(&packets_.stop_packet))
        throw std::runtime_error("SPM packet submission failed");

    stop();

    if(decode_state_.callback_count == 0)
        throw std::runtime_error("SPM callback did not receive data");

    return results_;
}
