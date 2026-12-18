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

#include "lib/common/lite_trace_internal.hpp"
#include "lib/rocprofiler-sdk/agent.hpp"
#include "lib/rocprofiler-sdk/aql/helpers.hpp"
#include "lib/rocprofiler-sdk/context/context.hpp"
#include "lib/rocprofiler-sdk/hsa/agent_cache.hpp"
#include "lib/rocprofiler-sdk/registration.hpp"
#include "lib/rocprofiler-sdk/thread_trace/dl.hpp"
#include "lib/rocprofiler-sdk/thread_trace/threading.hpp"

#include <rocprofiler-sdk/experimental/thread_trace.h>

#include "lib/common/logging.hpp"

#include <fmt/format.h>
#include <fmt/ranges.h>

#include <algorithm>
#include <cstdint>
#include <vector>

using DispatchThreadTracer = rocprofiler::thread_trace::DispatchThreadTracer;
using DeviceThreadTracer   = rocprofiler::thread_trace::DeviceThreadTracer;

namespace
{
using parameter_pack = rocprofiler::thread_trace::thread_trace_parameter_pack;

// SQTT traces WGP target_cu (a CU on GFX9) of shader array 0 on every selected
// shader engine, and a WGP that is not available never runs waves. A negative
// target_cu selects the first index available on every selected shader engine,
// or else the one available on the most of them. Warns about selected shader
// engines where the final target_cu is not available.
void
resolve_target_cu(const rocprofiler_agent_t& agent, parameter_pack& pack)
{
    const auto* bitmap = rocprofiler::agent::get_cu_bitmap(agent.id);
    if(bitmap == nullptr)
    {
        if(pack.target_cu < 0)
        {
            ROCP_WARNING << fmt::format("CU bitmap of agent {} ({}) is not available; using "
                                        "thread trace target_cu=1",
                                        agent.node_id,
                                        agent.name);
            pack.target_cu = 1;
        }
        return;
    }

    // Selected shader engines described by the bitmap
    auto           selected_se = std::vector<uint32_t>{};
    const uint32_t num_se      = std::min(bitmap->num_xcc * bitmap->num_se, 64u);
    for(uint32_t se = 0; se < num_se; ++se)
        if((pack.shader_engine_mask & (uint64_t{1} << se)) != 0) selected_se.emplace_back(se);

    const auto is_available = [bitmap](uint32_t se, int64_t cu) {
        return bitmap->is_wgp_active(
            se / bitmap->num_se, se % bitmap->num_se, 0, static_cast<uint32_t>(cu));
    };
    const auto count_available = [&](int64_t cu) {
        return std::count_if(selected_se.begin(), selected_se.end(), [&](uint32_t se) {
            return is_available(se, cu);
        });
    };

    if(pack.target_cu < 0)
    {
        pack.target_cu = 0;
        for(int64_t cu = 1; cu <= 0xF; ++cu)
            if(count_available(cu) > count_available(pack.target_cu)) pack.target_cu = cu;
        ROCP_INFO << fmt::format("Thread trace selected target_cu={} on agent {} ({})",
                                 pack.target_cu,
                                 agent.node_id,
                                 agent.name);
    }

    auto unavailable_se = std::vector<uint32_t>{};
    for(auto se : selected_se)
        if(!is_available(se, pack.target_cu)) unavailable_se.emplace_back(se);

    if(unavailable_se.empty()) return;

    ROCP_WARNING << fmt::format(
        "Thread trace target_cu={} on agent {} ({}) selects a WGP that is not available on "
        "shader engine(s) [{}]; no wave data will be collected from them. Select an available "
        "WGP with target_cu, or a negative target_cu to select one automatically.",
        pack.target_cu,
        agent.node_id,
        agent.name,
        fmt::join(unavailable_se, ", "));
}

rocprofiler_status_t
build_pack_from_array(parameter_pack&                             pack,
                      const rocprofiler_thread_trace_parameter_t* params,
                      size_t                                      num_parameters,
                      rocprofiler_agent_id_t                      agent_id)
{
    const auto* agent = rocprofiler::agent::get_agent(agent_id);
    if(agent == nullptr) return ROCPROFILER_STATUS_ERROR_INVALID_ARGUMENT;

    auto id_map = rocprofiler::counters::getPerfCountersIdMap(agent);

    for(size_t p = 0; p < num_parameters; p++)
    {
        const rocprofiler_thread_trace_parameter_t& param = params[p];
        if(param.type > ROCPROFILER_THREAD_TRACE_PARAMETER_LAST)
            return ROCPROFILER_STATUS_ERROR_INVALID_ARGUMENT;

        switch(param.type)
        {
            case ROCPROFILER_THREAD_TRACE_PARAMETER_TARGET_CU:
                pack.target_cu = static_cast<int64_t>(param.value);
                break;
            case ROCPROFILER_THREAD_TRACE_PARAMETER_SHADER_ENGINE_MASK:
                pack.shader_engine_mask = param.value;
                break;
            case ROCPROFILER_THREAD_TRACE_PARAMETER_BUFFER_SIZE:
                pack.buffer_size = param.value;
                break;
            case ROCPROFILER_THREAD_TRACE_PARAMETER_SIMD_SELECT:
                pack.simd_select = param.value;
                break;
            case ROCPROFILER_THREAD_TRACE_PARAMETER_PERFCOUNTER:
            {
                auto event_it = id_map.find(param.counter_id.handle);
                if(event_it != id_map.end())
                    pack.perfcounters.push_back({event_it->second, param.simd_mask});
                else
                    return ROCPROFILER_STATUS_ERROR_INVALID_ARGUMENT;
            }
            break;
            case ROCPROFILER_THREAD_TRACE_PARAMETER_PERFCOUNTERS_CTRL:
                pack.perfcounter_ctrl = param.value;
                break;
            case ROCPROFILER_THREAD_TRACE_PARAMETER_SERIALIZE_ALL:
                pack.bSerialize = param.value != 0;
                break;
            case ROCPROFILER_THREAD_TRACE_PARAMETER_PERFCOUNTER_EXCLUDE_MASK:
                pack.perf_exclude_mask = param.value;
                break;
            case ROCPROFILER_THREAD_TRACE_PARAMETER_NO_DETAIL:
                pack.no_detail_simd = param.value != 0;
                break;
            case ROCPROFILER_THREAD_TRACE_PARAMETER_EXEC_MASK_TRACE:
                pack.exec_mask_trace = param.value != 0;
                break;
            case ROCPROFILER_THREAD_TRACE_PARAMETER_RESOURCE_MODE:
            {
                switch(param.value)
                {
                    case ROCPROFILER_THREAD_TRACE_PARAMETER_RESOURCE_MODE_HSA:
                        pack.resource_mode = ROCPROFILER_THREAD_TRACE_PARAMETER_RESOURCE_MODE_HSA;
                        break;
                    case ROCPROFILER_THREAD_TRACE_PARAMETER_RESOURCE_MODE_DEFAULT:
                    case ROCPROFILER_THREAD_TRACE_PARAMETER_RESOURCE_MODE_CODE_OBJECT:
                        pack.resource_mode =
                            ROCPROFILER_THREAD_TRACE_PARAMETER_RESOURCE_MODE_CODE_OBJECT;
                        break;
                    case ROCPROFILER_THREAD_TRACE_PARAMETER_RESOURCE_MODE_HIP:
                    case ROCPROFILER_THREAD_TRACE_PARAMETER_RESOURCE_MODE_ALL:
                    case ROCPROFILER_THREAD_TRACE_PARAMETER_RESOURCE_MODE_DISPATCH:
                        return ROCPROFILER_STATUS_ERROR_NOT_IMPLEMENTED;
                    default: return ROCPROFILER_STATUS_ERROR_INVALID_ARGUMENT;
                }
                break;
            }
            case ROCPROFILER_THREAD_TRACE_PARAMETER_NUM_BUFFERS:
            {
                uint64_t n = (param.value == 0) ? 1 : param.value;
                if(n == 2) return ROCPROFILER_STATUS_ERROR_INVALID_ARGUMENT;
                if(n > rocprofiler::thread_trace::triple_buffer_shared_data_t::MAX_SLOTS)
                    return ROCPROFILER_STATUS_ERROR_INVALID_ARGUMENT;
                pack.num_buffers = n;
                break;
            }
            case ROCPROFILER_THREAD_TRACE_PARAMETER_LAST:
                return ROCPROFILER_STATUS_ERROR_INVALID_ARGUMENT;
        }
    }
    if(pack.exec_mask_trace && agent->gfx_target_version / 10000 < 12)
        return ROCPROFILER_STATUS_ERROR_AGENT_ARCH_NOT_SUPPORTED;
    if(pack.exec_mask_trace && pack.no_detail_simd)
        return ROCPROFILER_STATUS_ERROR_INVALID_ARGUMENT;
    if(!pack.are_params_valid()) return ROCPROFILER_STATUS_ERROR_INVALID_ARGUMENT;

    resolve_target_cu(*agent, pack);

    return ROCPROFILER_STATUS_SUCCESS;
}
};  // namespace

extern "C" {
rocprofiler_status_t
rocprofiler_configure_dispatch_thread_trace_service(
    rocprofiler_context_id_t                        context_id,
    rocprofiler_agent_id_t                          agent_id,
    rocprofiler_thread_trace_parameter_t*           parameters,
    size_t                                          num_parameters,
    rocprofiler_thread_trace_dispatch_callback_t    dispatch_callback,
    rocprofiler_thread_trace_shader_data_callback_t shader_callback,
    void*                                           callback_userdata)
{
    ROCP_TRACE << "Configuring Dispatch ATT for agent " << agent_id.handle;

    if(rocprofiler::common::lite_trace::enabled()) return ROCPROFILER_STATUS_ERROR_INVALID_ARGUMENT;

    if(rocprofiler::registration::get_init_status() > -1)
        return ROCPROFILER_STATUS_ERROR_CONFIGURATION_LOCKED;

    auto* ctx = rocprofiler::context::get_mutable_registered_context(context_id);
    if(!ctx) return ROCPROFILER_STATUS_ERROR_CONTEXT_NOT_FOUND;
    if(ctx->device_thread_trace) return ROCPROFILER_STATUS_ERROR_CONTEXT_INVALID;

    if(!ctx->dispatch_thread_trace)
        ctx->dispatch_thread_trace = std::make_unique<DispatchThreadTracer>();

    auto pack = rocprofiler::thread_trace::thread_trace_parameter_pack{};

    pack.context_id            = context_id;
    pack.dispatch_cb_fn        = dispatch_callback;
    pack.shader_cb_fn          = shader_callback;
    pack.callback_userdata.ptr = callback_userdata;

    if(pack.dispatch_cb_fn == nullptr) return ROCPROFILER_STATUS_ERROR_INVALID_ARGUMENT;

    {
        auto status = build_pack_from_array(pack, parameters, num_parameters, agent_id);
        if(status != ROCPROFILER_STATUS_SUCCESS) return status;
    }

    // Multi-buffer mode not supported in dispatch mode
    if(pack.num_buffers > 1) return ROCPROFILER_STATUS_ERROR_INVALID_ARGUMENT;

    ctx->dispatch_thread_trace->add_agent(agent_id, pack);
    return ROCPROFILER_STATUS_SUCCESS;
}

rocprofiler_status_t
rocprofiler_configure_device_thread_trace_service(
    rocprofiler_context_id_t                        context_id,
    rocprofiler_agent_id_t                          agent_id,
    rocprofiler_thread_trace_parameter_t*           parameters,
    size_t                                          num_parameters,
    rocprofiler_thread_trace_shader_data_callback_t shader_callback,
    rocprofiler_user_data_t                         userdata)
{
    ROCP_TRACE << "Configuring Device ATT for agent " << agent_id.handle;

    if(rocprofiler::common::lite_trace::enabled()) return ROCPROFILER_STATUS_ERROR_INVALID_ARGUMENT;

    if(rocprofiler::registration::get_init_status() > -1)
        return ROCPROFILER_STATUS_ERROR_CONFIGURATION_LOCKED;

    auto* ctx = rocprofiler::context::get_mutable_registered_context(context_id);
    if(!ctx) return ROCPROFILER_STATUS_ERROR_CONTEXT_NOT_FOUND;
    if(ctx->dispatch_thread_trace) return ROCPROFILER_STATUS_ERROR_CONTEXT_INVALID;

    if(!ctx->device_thread_trace) ctx->device_thread_trace = std::make_unique<DeviceThreadTracer>();

    auto pack = rocprofiler::thread_trace::thread_trace_parameter_pack{};

    pack.context_id        = context_id;
    pack.shader_cb_fn      = shader_callback;
    pack.callback_userdata = userdata;

    {
        auto status = build_pack_from_array(pack, parameters, num_parameters, agent_id);
        if(status != ROCPROFILER_STATUS_SUCCESS) return status;
    }

    // Serialization not supported in device mode
    if(pack.bSerialize) return ROCPROFILER_STATUS_ERROR_INVALID_ARGUMENT;

    if(pack.num_buffers > 1)
    {
        // Multi-buffer mode requires specific AQLProfile symbols that may not be available
        auto* aqlprofile_dl = rocprofiler::thread_trace::get_aqlprofile_dl();
        if(!aqlprofile_dl || !aqlprofile_dl->valid()) return ROCPROFILER_STATUS_ERROR_NOT_AVAILABLE;
    }

    ctx->device_thread_trace->add_agent(agent_id, pack);
    return ROCPROFILER_STATUS_SUCCESS;
}
}
