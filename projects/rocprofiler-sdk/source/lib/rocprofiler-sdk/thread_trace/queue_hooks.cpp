// MIT License
//
// Copyright (c) 2025 Advanced Micro Devices, Inc. All rights reserved.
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
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
// THE SOFTWARE.

#include "lib/rocprofiler-sdk/thread_trace/queue_hooks.hpp"
#include "lib/rocprofiler-sdk/hsa/queue_hooks/client_ids.hpp"
#include "lib/rocprofiler-sdk/thread_trace/core.hpp"

namespace rocprofiler
{
namespace thread_trace
{
void
kernel_dispatch_phase_enter_hook(hsa::packet_data_t&            data,
                                 const context::correlation_id* correlation)
{
    auto [packet, serialize] = ThreadTraceService::pre_kernel_call(
        data.callback_record.dispatch_info, &data.user_data, correlation);
    if(packet)
        data.instrumentation_packets.emplace_back(std::move(packet),
                                                  hsa::queue_hooks::THREAD_TRACE_CLIENT_ID);
    data.is_serialized |= serialize;
}

void
kernel_dispatch_phase_exit_hook(const hsa::packet_data_t& packet_data)
{
    for(const auto& [packet, client] : packet_data.instrumentation_packets)
    {
        if(client != hsa::queue_hooks::THREAD_TRACE_CLIENT_ID) continue;
        if(auto* trace = dynamic_cast<const hsa::TraceControlAQLPacket*>(packet.get()))
            ThreadTraceService::post_kernel_call(*trace, packet_data.user_data);
    }
}

}  // namespace thread_trace
}  // namespace rocprofiler
