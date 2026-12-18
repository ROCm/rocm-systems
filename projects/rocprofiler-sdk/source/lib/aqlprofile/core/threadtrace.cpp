// MIT License
//
// Copyright (c) 2017-2025 Advanced Micro Devices, Inc.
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
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
// THE SOFTWARE.

#include "lib/aqlprofile/core/aql_profile.hpp"
#include "lib/aqlprofile/aqlprofile.hpp"

#include <cstdint>
#include <future>
#include <map>
#include <string>
#include <vector>
#include <shared_mutex>

#include "lib/aqlprofile/core/logger.hpp"
#include "lib/aqlprofile/core/pm4_factory.h"
#include "lib/aqlprofile/pm4/cmd_builder.h"
#include "lib/aqlprofile/pm4/sqtt_builder.h"

#include "lib/aqlprofile/core/commandbuffermgr.hpp"
#include "lib/common/scope_destructor.hpp"
#include "lib/aqlprofile/core/memorymanager.hpp"

#define THREAD_TRACE_PREFIX_SIZE  0x100
#define DEFAULT_TRACE_BUFFER_SIZE (3 << 26)

inline rocprof_trace_decoder_gfx9_header_t
getHeaderPacket(int SE, int CU, int simd_mask, aql_profile::gpu_id_t id, bool double_buffer)
{
    rocprof_trace_decoder_gfx9_header_t header{.raw = 0};
    // Requires decoder version 0.1.2 or higher
    if(id == aql_profile::MI300_GPU_ID)
        header.gfx9_version2 = 5;
    else if(id == aql_profile::MI350_GPU_ID)
        header.gfx9_version2 = 6;
    else
        header.gfx9_version2 = 4;

    header.legacy_version = 0x11;
    header.SEID           = SE;
    header.DCU            = CU;
    header.DSIMDM         = simd_mask;
    header.DSA            = 0;
    header.double_buffer  = double_buffer ? 1 : 0;
    return header;
}

namespace aql_profile_v2
{
namespace
{
// Buffers the hardware filled and moved past since the last swap, in multi-buffer mode. One is a
// buffer awaiting its swap; more means the pending buffer overflowed and data was lost.
uint64_t
pending_buffers(const TraceMemoryManager& manager,
                aql_profile::Pm4Factory&  pm4_factory,
                int                       shader_engine_id,
                uint32_t                  status,
                uint32_t                  cntr,
                uint32_t                  wptr)
{
    const auto& sqtt_builder = *pm4_factory.GetSqttBuilder();
    if((status & sqtt_builder.GetLockDownFailMask()) != 0) return 2;
    if(pm4_factory.GetGpuId() >= aql_profile::GFX10_GPU_ID)
        return (status & sqtt_builder.GetBufferFullMask()) != 0 ? 1 : 0;

    // gfx9 has no lockdown bit. SQ_THREAD_TRACE_CNTR counts every 32-byte block written across
    // buffer rollovers; modular arithmetic handles CNTR wrapping.
    const uint64_t blocks = manager.config.capacity_per_se / sqtt_builder.GetWritePtrBlk();
    const auto swapped = static_cast<uint32_t>(manager.buffer_swaps.at(shader_engine_id) * blocks +
                                               (wptr & sqtt_builder.GetWritePtrMask()));
    return static_cast<uint32_t>(cntr - swapped) / blocks;
}
}  // namespace

hsa_status_t
_internal_aqlprofile_att_iterate_data(aqlprofile_handle_t            handle,
                                      aqlprofile_att_data_callback_t callback,
                                      void*                          userdata)
{
    hsa_status_t status = HSA_STATUS_SUCCESS;

    auto                shared_memorymgr = MemoryManager::GetManager(handle.handle);
    TraceMemoryManager* memorymgr = dynamic_cast<TraceMemoryManager*>(shared_memorymgr.get());
    if(!memorymgr) return HSA_STATUS_ERROR_INVALID_ARGUMENT;

    auto reset_swaps = rocprofiler::common::scope_destructor{[memorymgr]() {
        std::fill(memorymgr->buffer_swaps.begin(), memorymgr->buffer_swaps.end(), 0);
        std::fill(memorymgr->read_offsets.begin(), memorymgr->read_offsets.end(), 0);
    }};

    aql_profile::Pm4Factory* pm4_factory =
        aql_profile::Pm4Factory::Create(memorymgr->AgentHandle());
    pm4_builder::SqttBuilder* sqttbuilder     = pm4_factory->GetSqttBuilder();
    const size_t              se_number_total = pm4_factory->GetShaderEnginesNumber();
    auto* control_ptr = memorymgr->GetTraceControlBuf<pm4_builder::TraceControl>();

    std::vector<size_t> sample_sizes(se_number_total, 0);
    size_t              max_sample_size = 0;

    // Check if SQTT buffer was wrapped
    for(size_t se_index = 0; se_index < se_number_total; se_index++)
    {
        bool bMaskedIn = memorymgr->config.GetTargetCU(se_index) >= 0;
        if(!bMaskedIn) continue;

        if(control_ptr[se_index].status & sqttbuilder->GetUTCErrorMask())
        {
            ERR_LOGGING("SQTT memory error received, SE({})", se_index);
            if(status == HSA_STATUS_SUCCESS) status = HSA_STATUS_ERROR_OUT_OF_RESOURCES;
        }
        auto status2_value = (pm4_factory->GetGpuId() >= aql_profile::GFX12_GPU_ID)
                                 ? control_ptr[se_index].status2
                                 : control_ptr[se_index].status;
        // With multiple buffers, FULL means the hardware moved on to the next buffer and the
        // filled one still awaits a swap; data is only lost if that buffer overflowed too.
        uint64_t pending = 0;
        if(memorymgr->isDoubleBuffer())
            pending = pending_buffers(*memorymgr,
                                      *pm4_factory,
                                      se_index,
                                      status2_value,
                                      control_ptr[se_index].cntr,
                                      control_ptr[se_index].wptr);
        const bool retired_pending = pending == 1;

        uint64_t sample_capacity = memorymgr->config.GetCapacity(se_index);
        void*    sample_ptr = reinterpret_cast<void*>(memorymgr->config.GetSEBaseAddr(se_index));

        // WPTR specifies the index in thread trace buffer where next token will be
        // written by hardware. The index is incremented by size of 32 bytes.
        size_t wptr_mask = sqttbuilder->GetWritePtrMask();
        size_t sample_size =
            (control_ptr[se_index].wptr & wptr_mask) * sqttbuilder->GetWritePtrBlk();

        if(pm4_factory->GetGpuId() == aql_profile::GFX11_GPU_ID)
        {
            sample_size = sample_size - reinterpret_cast<uint64_t>(sample_ptr);
            sample_size &= (1ull << 29) - 1;
        }

        const bool single_buffer_full =
            !memorymgr->isDoubleBuffer() &&
            ((status2_value & sqttbuilder->GetBufferFullMask()) != 0 ||
             (sample_capacity > 0 &&
              sample_size + sqttbuilder->GetWritePtrBlk() >= sample_capacity));
        if(memorymgr->isDoubleBuffer() ? pending > 1 : single_buffer_full)
        {
            AQL_WARNING << "SQTT data buffer full, SE(" << se_index << ")";
            if(status == HSA_STATUS_SUCCESS) status = HSA_STATUS_ERROR_OUT_OF_RESOURCES;
        }

        if(sample_size > sample_capacity)
        {
            ERR_LOGGING("SQTT data out of bounds, sample_id({}) size({}/{})",
                        se_index,
                        sample_size,
                        sample_capacity);
            sample_size = sample_capacity;
            if(status == HSA_STATUS_SUCCESS) status = HSA_STATUS_ERROR_OUT_OF_RESOURCES;
        }

        sample_sizes.at(se_index) = sample_size;
        max_sample_size           = std::max(sample_size, max_sample_size);

        if(memorymgr->isDoubleBuffer())
        {
            auto&  buffer_swap = memorymgr->buffer_swaps.at(se_index);
            auto&  buffer_data = memorymgr->config.buffer_data.at(se_index);
            size_t buf_num     = buffer_data.size();
            if(retired_pending)
            {
                // Deliver the filled buffer as a status query + swap would have. Like the
                // active buffer below, it starts at byte 0 so concatenated data stays intact.
                auto callback_status = callback(se_index,
                                                buffer_data[(buffer_swap + buf_num - 1) % buf_num],
                                                sample_capacity,
                                                userdata);
                if(callback_status != HSA_STATUS_SUCCESS) return callback_status;
                ++buffer_swap;
            }
            sample_ptr           = buffer_data[(buffer_swap + buf_num - 1) % buf_num];
            auto callback_status = callback(se_index, sample_ptr, sample_size, userdata);
            if(callback_status != HSA_STATUS_SUCCESS) return callback_status;
        }
    }

    // The next section only applies to single buffer
    if(memorymgr->isDoubleBuffer()) return status;

    constexpr size_t gfx9_header_size = sizeof(rocprof_trace_decoder_gfx9_header_t);

    // The landing buffer is allocated through the caller's allocator so that it is
    // GPU-accessible: the copy callback can then write trace data into it directly.
    auto  host_buffer = memorymgr->AllocHostBuffer(max_sample_size + gfx9_header_size);
    auto* cpu_sample  = static_cast<char*>(host_buffer.get());

    // The samples sizes are returned in the control buffer
    for(uint64_t se_index = 0; se_index < se_number_total; se_index++)
    {
        int target_cu = memorymgr->config.GetTargetCU(se_index);
        if(target_cu < 0) continue;

        void*  sample_ptr  = reinterpret_cast<void*>(memorymgr->config.GetSEBaseAddr(se_index));
        size_t sample_size = sample_sizes.at(se_index);
        size_t sample_size_plus_header = sample_size;

        char* sample_data_ptr = cpu_sample;
        if(pm4_factory->GetGpuId() < aql_profile::GFX10_GPU_ID)
        {
            auto* header = reinterpret_cast<rocprof_trace_decoder_gfx9_header_t*>(cpu_sample);
            *header      = getHeaderPacket(
                se_index, target_cu, memorymgr->config.simd_sel, pm4_factory->GetGpuId(), false);
            sample_data_ptr += gfx9_header_size;
            sample_size_plus_header = sample_size + gfx9_header_size;
        }

        auto copy_status = memorymgr->CopyMemory(sample_data_ptr, sample_ptr, sample_size);
        if(copy_status != HSA_STATUS_SUCCESS) return copy_status;
        auto callback_status = callback(se_index, cpu_sample, sample_size_plus_header, userdata);
        if(callback_status != HSA_STATUS_SUCCESS) return callback_status;
    }

    return status;
}

hsa_status_t
_internal_aqlprofile_att_create_packets(aqlprofile_handle_t*                  handle,
                                        aqlprofile_att_control_aql_packets_t* packets,
                                        aqlprofile_att_profile_t              profile,
                                        aqlprofile_memory_alloc_callback_t    alloc_cb,
                                        aqlprofile_memory_dealloc_callback_t  dealloc_cb,
                                        aqlprofile_memory_copy_t              copy_fn,
                                        void*                                 userdata)
{
    pm4_builder::CmdBuffer start_cmd;
    pm4_builder::CmdBuffer stop_cmd;

    aql_profile::Pm4Factory* pm4_factory = aql_profile::Pm4Factory::Create(profile.agent);

    auto memorymgr = std::make_shared<TraceMemoryManager>(
        profile.agent, alloc_cb, dealloc_cb, copy_fn, userdata);

    auto& trace_config = memorymgr->config;

    trace_config.vmIdMask            = 0;
    trace_config.simd_sel            = 0xF;
    trace_config.perfMASK            = ~0u;
    trace_config.se_mask             = 0x1;
    trace_config.enable_rt_timestamp = true;
    size_t buffer_num                = 1;

    const size_t se_number_total = pm4_factory->GetShaderEnginesNumber();
    uint64_t     buffer_size     = DEFAULT_TRACE_BUFFER_SIZE;

    if(profile.parameters)
        for(const auto* p = profile.parameters; p < profile.parameters + profile.parameter_count;
            p++)
            switch(p->parameter_name)
            {
                case HSA_VEN_AMD_AQLPROFILE_PARAMETER_NAME_SE_MASK:
                    trace_config.se_mask = p->value & ((1ull << se_number_total) - 1);
                    break;
                case HSA_VEN_AMD_AQLPROFILE_PARAMETER_NAME_COMPUTE_UNIT_TARGET:
                    if(p->value > 15)
                        throw aql_profile::aql_profile_exc_val<uint32_t>(
                            "ThreadTraceConfig: CuId must be between 0 and 15, TargetCu", p->value);
                    trace_config.targetCu = p->value;
                    break;
                case HSA_VEN_AMD_AQLPROFILE_PARAMETER_NAME_SIMD_SELECTION:
                    trace_config.simd_sel = p->value & 0xF;
                    break;
                case HSA_VEN_AMD_AQLPROFILE_PARAMETER_NAME_OCCUPANCY_MODE:
                    trace_config.occupancy_mode = p->value ? 1 : 0;
                    break;
                case HSA_VEN_AMD_AQLPROFILE_PARAMETER_NAME_ATT_BUFFER_SIZE:
                    buffer_size = (buffer_size & ~static_cast<uint64_t>(UINT32_MAX)) | p->value;
                    break;
                case AQLPROFILE_ATT_PARAMETER_NAME_BUFFER_SIZE_HIGH:
                    buffer_size =
                        (buffer_size & UINT32_MAX) | (uint64_t(p->value) << 32);  // High 32 bits
                    break;
                case AQLPROFILE_ATT_PARAMETER_NAME_RT_TIMESTAMP:
                    trace_config.enable_rt_timestamp =
                        p->value !=
                        static_cast<uint32_t>(AQLPROFILE_ATT_PARAMETER_RT_TIMESTAMP_DISABLE);
                    break;
                case AQLPROFILE_ATT_PARAMETER_NAME_NUM_BUFFERS:
                    if(p->value < 1) return HSA_STATUS_ERROR_INVALID_ARGUMENT;
                    buffer_num = p->value;
                    break;
                case HSA_VEN_AMD_AQLPROFILE_PARAMETER_NAME_PERFCOUNTER_MASK:
                    trace_config.perfMASK = p->value;
                    break;
                case HSA_VEN_AMD_AQLPROFILE_PARAMETER_NAME_PERFCOUNTER_CTRL:
                    trace_config.perfCTRL   = ((p->value & 0x1F) << 8) | 0xFFFF007F;
                    trace_config.perfPeriod = p->value + 1;
                    break;
                case HSA_VEN_AMD_AQLPROFILE_PARAMETER_NAME_PERFCOUNTER_NAME:
                    if(trace_config.perfcounters.size() >= 8)
                        return HSA_STATUS_ERROR_INVALID_ARGUMENT;
                    trace_config.perfcounters.push_back({p->counter_id, p->simd_mask});
                    break;
                case AQLPROFILE_ATT_PARAMETER_NAME_EXEC_MASK_TRACE:
                    trace_config.texec = p->value != 0;
                    break;
                default:
                    ERR_LOGGING("Bad trace parameter name ({})",
                                static_cast<int>(p->parameter_name));
                    return HSA_STATUS_ERROR_INVALID_ARGUMENT;
            }

    const size_t   control_size = sizeof(pm4_builder::TraceControl) * se_number_total;
    const uint64_t se_num       = pm4_factory->GetShaderEnginesNumber();

    memorymgr->CreateTraceControlBuf(control_size + THREAD_TRACE_PREFIX_SIZE);
    memorymgr->CreateOutputBuf(buffer_size);
    memorymgr->buffer_swaps.resize(se_num);
    memorymgr->read_offsets.resize(se_num);

    if(trace_config.se_mask == 0) return HSA_STATUS_ERROR_INVALID_ARGUMENT;

    trace_config.active_se = 0;
    {
        // Count number of active SEs in the mask
        uint64_t temp_mask = trace_config.se_mask;
        while(temp_mask)
        {
            trace_config.active_se += temp_mask & 1;
            temp_mask >>= 1;
        }
    }

    pm4_builder::SqttBuilder* sqtt_builder = pm4_factory->GetSqttBuilder();

    if(pm4_factory->GetGpuId() == aql_profile::GFX10_GPU_ID || pm4_factory->IsGFX11())
        trace_config.capacity_per_disabled_se = uint64_t(1) << sqtt_builder->BufferAlignment();

    const uint64_t TT_BUF_ALIGN_MASK = ~((uint64_t(1) << sqtt_builder->BufferAlignment()) - 1);
    const uint64_t reserved_bytes    = se_num * trace_config.capacity_per_disabled_se;

    trace_config.capacity_per_se =
        (buffer_size / trace_config.active_se - reserved_bytes) & TT_BUF_ALIGN_MASK;

    constexpr uint64_t MIN_BUFFER_SIZE = uint64_t(1) << 17;
    uint64_t           MAX_BUFFER_SIZE = uint64_t(1) << 34;
    if(pm4_factory->IsGFX11()) MAX_BUFFER_SIZE = uint64_t(1) << 29;

    if(trace_config.capacity_per_se >= MAX_BUFFER_SIZE) return HSA_STATUS_ERROR_INVALID_ARGUMENT;
    if(trace_config.capacity_per_se < MIN_BUFFER_SIZE) return HSA_STATUS_ERROR_INVALID_ARGUMENT;

    void* sqtt_buffer           = memorymgr->GetOutputBuf();
    auto  increment_sqtt_buffer = [&sqtt_buffer](uint64_t size) {
        sqtt_buffer = static_cast<void*>(static_cast<char*>(sqtt_buffer) + size);
    };

    for(int se_id = 0; se_id < se_num; se_id++)
    {
        bool is_se_active = (trace_config.se_mask >> se_id) % 2 != 0;

        auto& buffer_data = trace_config.buffer_data[se_id];

        if(is_se_active)
        {
            for(int64_t i = 1; i < buffer_num; i++)
                buffer_data.emplace_back(memorymgr->AddSqttOutputBuf(trace_config.capacity_per_se));
        }

        // First == Last buf for ring
        buffer_data.emplace_back(sqtt_buffer);

        if(pm4_factory->GetGpuId() >= aql_profile::GFX10_GPU_ID && buffer_num > 1 && buffer_num % 2)
        {
            // For gfxip != 9, an odd number of buffers in the ring causes buf0 and buf1 to have
            // swapped pointers after a round trip. We need two turns around the ring to restore
            // the state. Think about a Mobius Strip
            for(int i = 0; i < buffer_num; i++)
                buffer_data.emplace_back(buffer_data.at(i));
        }

        if(is_se_active)
            increment_sqtt_buffer(trace_config.capacity_per_se);
        else
            increment_sqtt_buffer(trace_config.capacity_per_disabled_se);
    }

    auto* control_ptr = memorymgr->GetTraceControlBuf<pm4_builder::TraceControl>();
    // The allocation callback returns uninitialized storage; initialize clocks before GPU writes.
    for(size_t i = 0; i < se_number_total; ++i)
    {
        control_ptr[i].gpu_clock_start  = 0;
        control_ptr[i].gpu_clock_latest = 0;
    }

    trace_config.control_buffer_ptr  = control_ptr;
    trace_config.control_buffer_size = control_size;
    trace_config.data_buffer_ptr     = memorymgr->GetOutputBuf();
    trace_config.data_buffer_size    = memorymgr->GetOutputBufSize();

    // Generate start commands
    sqtt_builder->Begin(&start_cmd, &trace_config);
    // Generate stop commands
    sqtt_builder->End(&stop_cmd, &trace_config);

    // Copy generated commands
    const size_t start_size = aql_profile::CommandBufferMgr::Align(start_cmd.Size());
    const size_t stop_size  = aql_profile::CommandBufferMgr::Align(stop_cmd.Size());
    memorymgr->CreateCmdBuf(start_size + stop_size);

    pm4_builder::CmdBuilder* cmd_writer = pm4_factory->GetCmdBuilder();
    uint8_t*                 cmdbuf     = reinterpret_cast<uint8_t*>(memorymgr->GetCmdBuf());

    auto copy_status = copy_fn(cmdbuf, start_cmd.Data(), start_cmd.Size(), userdata);
    if(copy_status != HSA_STATUS_SUCCESS) return copy_status;
    aql_profile::PopulateAql(cmdbuf, start_cmd.Size(), cmd_writer, &packets->start_packet);
    cmdbuf += start_size;
    copy_status = copy_fn(cmdbuf, stop_cmd.Data(), stop_cmd.Size(), userdata);
    if(copy_status != HSA_STATUS_SUCCESS) return copy_status;
    aql_profile::PopulateAql(cmdbuf, stop_cmd.Size(), cmd_writer, &packets->stop_packet);

    MemoryManager::RegisterManager(memorymgr);
    handle->handle = memorymgr->GetHandler();
    return HSA_STATUS_SUCCESS;
}

// Method to populate the provided AQL packet with ATT Markers
hsa_status_t
_internal_aqlprofile_att_codeobj_marker(hsa_ext_amd_aql_pm4_packet_t*        packet,
                                        aqlprofile_handle_t*                 handle,
                                        aqlprofile_att_codeobj_data_t        data,
                                        aqlprofile_memory_alloc_callback_t   alloc_cb,
                                        aqlprofile_memory_dealloc_callback_t dealloc_cb,
                                        void*                                userdata)
{
    static auto  mut           = new std::shared_mutex{};
    static auto* factory_cache = new std::map<uint64_t, aql_profile::Pm4Factory*>{};

    auto _slk = std::shared_lock{*mut};

    if(factory_cache->find(data.agent.handle) == factory_cache->end())
    {
        _slk.unlock();
        {
            auto _unique = std::unique_lock{*mut};
            factory_cache->emplace(data.agent.handle, aql_profile::Pm4Factory::Create(data.agent));
        }
        _slk.lock();
    }

    aql_profile::Pm4Factory*  pm4_factory = factory_cache->at(data.agent.handle);
    pm4_builder::SqttBuilder* sqttbuilder = pm4_factory->GetSqttBuilder();
    pm4_builder::CmdBuilder*  cmd_writer  = pm4_factory->GetCmdBuilder();
    pm4_builder::CmdBuffer    commands;

    if(!data.isUnload)
    {
        sqttbuilder->InsertCodeobjMarker(
            &commands, uint32_t(data.addr), ROCPROF_TRACE_DECODER_CODEOBJ_MARKER_TYPE_ADDR_LO);
        sqttbuilder->InsertCodeobjMarker(
            &commands, data.addr >> 32, ROCPROF_TRACE_DECODER_CODEOBJ_MARKER_TYPE_ADDR_HI);
        sqttbuilder->InsertCodeobjMarker(
            &commands, uint32_t(data.size), ROCPROF_TRACE_DECODER_CODEOBJ_MARKER_TYPE_SIZE_LO);
        sqttbuilder->InsertCodeobjMarker(
            &commands, data.size >> 32, ROCPROF_TRACE_DECODER_CODEOBJ_MARKER_TYPE_SIZE_HI);
    }

    rocprof_trace_decoder_codeobj_marker_tail_t header{};
    header.bFromStart = data.fromStart;
    header.isUnload   = data.isUnload;

    if(data.id >= (1 << 30))
    {
        sqttbuilder->InsertCodeobjMarker(
            &commands, uint32_t(data.id), ROCPROF_TRACE_DECODER_CODEOBJ_MARKER_TYPE_ID_LO);
        sqttbuilder->InsertCodeobjMarker(
            &commands, data.id >> 32, ROCPROF_TRACE_DECODER_CODEOBJ_MARKER_TYPE_ID_HI);
    }
    else
        header.legacy_id = data.id;

    sqttbuilder->InsertCodeobjMarker(
        &commands, header.raw, ROCPROF_TRACE_DECODER_CODEOBJ_MARKER_TYPE_TAIL);

    auto memorymgr = std::make_shared<CodeobjMemoryManager>(
        data.agent, alloc_cb, dealloc_cb, commands.Size(), userdata);
    MemoryManager::RegisterManager(memorymgr);
    handle->handle  = memorymgr->GetHandler();
    void* cmdbuffer = memorymgr->cmd_buffer.get();

    memcpy(cmdbuffer, commands.Data(), commands.Size());
    aql_profile::PopulateAql(cmdbuffer, commands.Size(), cmd_writer, packet);

    return HSA_STATUS_SUCCESS;
}

hsa_status_t
_internal_aqlprofile_att_update_buffer_status(aqlprofile_att_buffer_status_t* out,
                                              aqlprofile_handle_t             handle,
                                              int                             shader_engine_id)
{
    if(out == nullptr) return HSA_STATUS_ERROR_INVALID_ARGUMENT;

    auto generic_manager = MemoryManager::GetManager(handle.handle);

    auto* manager = dynamic_cast<TraceMemoryManager*>(generic_manager.get());
    if(manager == nullptr) return HSA_STATUS_ERROR;

    auto it = manager->config.buffer_data.find(shader_engine_id);
    if(it == manager->config.buffer_data.end()) return HSA_STATUS_ERROR_INVALID_ARGUMENT;

    volatile auto& control =
        manager->GetTraceControlBuf<pm4_builder::TraceControl>()[shader_engine_id];
    uint32_t status = control.status_double_buffer;

    out->_size       = sizeof(aqlprofile_att_buffer_status_t);
    out->is_too_late = false;
    out->needs_swap  = (status & aql_profile::Pm4Factory::Create(manager->AgentHandle())
                                    ->GetSqttBuilder()
                                    ->GetBufferFullMask()) != 0;

    if(out->needs_swap)
    {
        // An overflowed pending buffer means the trace lost data (and stopped, on gfx10+)
        auto* pm4_factory = aql_profile::Pm4Factory::Create(manager->AgentHandle());
        out->is_too_late  = aql_profile_v2::pending_buffers(*manager,
                                                           *pm4_factory,
                                                           shader_engine_id,
                                                           status,
                                                           control.cntr_doublebuffer,
                                                           control.wptr_doublebuffer) > 1;

        ROCP_WARNING_IF(out->is_too_late) << "GPU buffer full!";

        auto& buffer_data = it->second;
        out->read_size    = manager->config.capacity_per_se;
        out->num_swaps    = manager->buffer_swaps.at(shader_engine_id)++;
        out->data = buffer_data.at((out->num_swaps + buffer_data.size() - 1) % buffer_data.size());

        // READ_OFFSET describes the buffer the hardware just moved into, which retires next swap.
        auto& read_offset = manager->read_offsets.at(shader_engine_id);
        out->read_offset  = read_offset;
        read_offset       = sizeof(uint16_t) * (control.wptr_doublebuffer >> 30);
    }

    return HSA_STATUS_SUCCESS;
}

hsa_status_t
_internal_aqlprofile_att_get_gpu_clock(aqlprofile_att_gpu_clock_t* out,
                                       aqlprofile_handle_t         handle,
                                       int                         shader_engine_id)
{
    if(out == nullptr || shader_engine_id < 0) return HSA_STATUS_ERROR_INVALID_ARGUMENT;

    auto  generic_manager = MemoryManager::GetManager(handle.handle);
    auto* manager         = dynamic_cast<TraceMemoryManager*>(generic_manager.get());
    if(manager == nullptr) return HSA_STATUS_ERROR;

    auto* factory = aql_profile::Pm4Factory::Create(manager->AgentHandle());
    if(static_cast<uint32_t>(shader_engine_id) >= factory->GetShaderEnginesNumber())
        return HSA_STATUS_ERROR_INVALID_ARGUMENT;

    const auto se_per_xcc =
        factory->GetShaderEnginesNumber() / std::max(1u, factory->GetXccNumber());
    volatile auto& control = manager->GetTraceControlBuf<
        pm4_builder::TraceControl>()[static_cast<uint32_t>(shader_engine_id) / se_per_xcc];

    out->start  = control.gpu_clock_start;
    out->latest = control.gpu_clock_latest;
    return HSA_STATUS_SUCCESS;
}

hsa_status_t
_internal_aqlprofile_att_get_buffer_packets(uint64_t*                      header,
                                            hsa_ext_amd_aql_pm4_packet_t*  query_status,
                                            hsa_ext_amd_aql_pm4_packet_t** buffer_swap,
                                            uint64_t*                      num_buffer_packets,
                                            aqlprofile_handle_t            handle,
                                            int                            shader_engine_id)
{
    auto generic_manager = MemoryManager::GetManager(handle.handle);

    auto* manager = dynamic_cast<TraceMemoryManager*>(generic_manager.get());
    if(manager == nullptr) return HSA_STATUS_ERROR;

    auto it = manager->config.buffer_data.find(shader_engine_id);
    if(it == manager->config.buffer_data.end()) return HSA_STATUS_ERROR_INVALID_ARGUMENT;

    auto& buffers = it->second;
    if(buffers.size() < 2) return HSA_STATUS_ERROR_INVALID_ARGUMENT;

    aql_profile::Pm4Factory*  pm4_factory = aql_profile::Pm4Factory::Create(manager->AgentHandle());
    pm4_builder::SqttBuilder* sqttbuilder = pm4_factory->GetSqttBuilder();
    pm4_builder::CmdBuilder*  cmd_writer  = pm4_factory->GetCmdBuilder();

    if(buffers.size() > *num_buffer_packets) return HSA_STATUS_ERROR_OUT_OF_RESOURCES;
    *num_buffer_packets = buffers.size();

    if(pm4_factory->GetGpuId() < aql_profile::GFX10_GPU_ID)
        *header = getHeaderPacket(shader_engine_id,
                                  manager->config.GetTargetCU(shader_engine_id),
                                  manager->config.simd_sel,
                                  pm4_factory->GetGpuId(),
                                  true)
                      .raw;
    else
        *header = 0;

    for(size_t i = 0; i < buffers.size(); i++)
    {
        pm4_builder::CmdBuffer commands;
        // Swap and then flush the buffer this packet retires so SDMA picks up changes in VRAM
        sqttbuilder->Swapbuffer(&commands,
                                &manager->config,
                                buffers.at((i + 1) % buffers.size()),
                                buffers.at((i + buffers.size() - 1) % buffers.size()),
                                shader_engine_id,
                                i % 2);

        void* cmdbuffer = manager->AddExtraCmdBuf(commands.Size());
        memcpy(cmdbuffer, commands.Data(), commands.Size());
        aql_profile::PopulateAql(cmdbuffer, commands.Size(), cmd_writer, buffer_swap[i]);
    }

    // TODO: Reuse cmdbuf memory from the status packets, since they are all identical
    pm4_builder::CmdBuffer commands;
    for(int se_id = 0; (manager->config.se_mask >> se_id) != 0; se_id++)
    {
        if(((manager->config.se_mask >> se_id) & 1) == 0) continue;

        auto& status = manager->GetTraceControlBuf<pm4_builder::TraceControl>()[se_id];
        sqttbuilder->GetStatusPacket(&commands, status, se_id);
    }

    // If more than one SE is active, we flush the entire trace control buffer.
    // Otherwise, flush just the active SE's control
    int num_controls = manager->config.active_se > 1 ? pm4_factory->GetShaderEnginesNumber() : 1;
    int base_se      = manager->config.active_se > 1 ? 0 : shader_engine_id;

    const auto* base_control = &manager->GetTraceControlBuf<pm4_builder::TraceControl>()[base_se];
    sqttbuilder->flushControl(&commands, base_control, num_controls);

    void* cmdbuffer = manager->AddExtraCmdBuf(commands.Size());
    memcpy(cmdbuffer, commands.Data(), commands.Size());
    aql_profile::PopulateAql(cmdbuffer, commands.Size(), cmd_writer, query_status);

    return HSA_STATUS_SUCCESS;
}

}  // namespace aql_profile_v2

extern "C" {

PUBLIC_API hsa_status_t
aqlprofile_att_update_buffer_status(aqlprofile_att_buffer_status_t* out,
                                    aqlprofile_handle_t             handle,
                                    int                             shader_engine_id,
                                    int                             flags)
{
    try
    {
        return aql_profile_v2::_internal_aqlprofile_att_update_buffer_status(
            out, handle, shader_engine_id);
    } catch(hsa_status_t err)
    {
        ERR_LOGGING("{}", static_cast<int>(err));
        return err;
    } catch(std::exception& e)
    {
        ERR_LOGGING("{}", e.what());
        return HSA_STATUS_ERROR;
    } catch(...)
    {
        return HSA_STATUS_ERROR;
    }
}

PUBLIC_API hsa_status_t
aqlprofile_att_get_gpu_clock(aqlprofile_att_gpu_clock_t* out,
                             aqlprofile_handle_t         handle,
                             int                         shader_engine_id)
{
    try
    {
        return aql_profile_v2::_internal_aqlprofile_att_get_gpu_clock(
            out, handle, shader_engine_id);
    } catch(hsa_status_t err)
    {
        ERR_LOGGING("{}", static_cast<int>(err));
        return err;
    } catch(std::exception& e)
    {
        ERR_LOGGING("{}", e.what());
        return HSA_STATUS_ERROR;
    } catch(...)
    {
        return HSA_STATUS_ERROR;
    }
}

PUBLIC_API hsa_status_t
aqlprofile_att_get_buffer_packets(uint64_t*                      header,
                                  hsa_ext_amd_aql_pm4_packet_t*  query_status,
                                  hsa_ext_amd_aql_pm4_packet_t** buffer_swap,
                                  uint64_t*                      num_buffer_packets,
                                  aqlprofile_handle_t            handle,
                                  int                            shader_engine_id,
                                  int                            flags)
{
    try
    {
        return aql_profile_v2::_internal_aqlprofile_att_get_buffer_packets(
            header, query_status, buffer_swap, num_buffer_packets, handle, shader_engine_id);
    } catch(hsa_status_t err)
    {
        ERR_LOGGING("{}", static_cast<int>(err));
        return err;
    } catch(std::exception& e)
    {
        ERR_LOGGING("{}", e.what());
        return HSA_STATUS_ERROR;
    } catch(...)
    {
        return HSA_STATUS_ERROR;
    }
}

// Method to populate the provided AQL packet with ATT Markers
PUBLIC_API hsa_status_t
aqlprofile_att_codeobj_marker(hsa_ext_amd_aql_pm4_packet_t*        packet,
                              aqlprofile_handle_t*                 handle,
                              aqlprofile_att_codeobj_data_t        data,
                              aqlprofile_memory_alloc_callback_t   alloc_cb,
                              aqlprofile_memory_dealloc_callback_t dealloc_cb,
                              void*                                userdata)
{
    try
    {
        return aql_profile_v2::_internal_aqlprofile_att_codeobj_marker(
            packet, handle, data, alloc_cb, dealloc_cb, userdata);
    } catch(hsa_status_t err)
    {
        ERR_LOGGING("{}", static_cast<int>(err));
        return err;
    } catch(std::exception& e)
    {
        ERR_LOGGING("{}", e.what());
        return HSA_STATUS_ERROR;
    } catch(...)
    {
        return HSA_STATUS_ERROR;
    }
    return HSA_STATUS_SUCCESS;
}

PUBLIC_API hsa_status_t
aqlprofile_att_iterate_data(aqlprofile_handle_t            handle,
                            aqlprofile_att_data_callback_t callback,
                            void*                          userdata)
{
    try
    {
        return aql_profile_v2::_internal_aqlprofile_att_iterate_data(handle, callback, userdata);
    } catch(hsa_status_t err)
    {
        ERR_LOGGING("{}", static_cast<int>(err));
        return err;
    } catch(std::exception& e)
    {
        ERR_LOGGING("{}", e.what());
        return HSA_STATUS_ERROR;
    } catch(...)
    {
        return HSA_STATUS_ERROR;
    }
}

PUBLIC_API hsa_status_t
aqlprofile_att_create_packets(aqlprofile_handle_t*                  handle,
                              aqlprofile_att_control_aql_packets_t* packets,
                              aqlprofile_att_profile_t              profile,
                              aqlprofile_memory_alloc_callback_t    alloc_cb,
                              aqlprofile_memory_dealloc_callback_t  dealloc_cb,
                              aqlprofile_memory_copy_t              copy_fn,
                              void*                                 userdata)
{
    try
    {
        return aql_profile_v2::_internal_aqlprofile_att_create_packets(
            handle, packets, profile, alloc_cb, dealloc_cb, copy_fn, userdata);
    } catch(hsa_status_t err)
    {
        ERR_LOGGING("{}", static_cast<int>(err));
        return err;
    } catch(std::exception& e)
    {
        ERR_LOGGING("{}", e.what());
        return HSA_STATUS_ERROR;
    } catch(...)
    {
        return HSA_STATUS_ERROR;
    }
};

PUBLIC_API void
aqlprofile_att_delete_packets(aqlprofile_handle_t handle)
{
    try
    {
        MemoryManager::DeleteManager(handle.handle);
    } catch(std::exception& e)
    {
        return;
    } catch(...)
    {
        return;
    }
}

}  // extern "C"
