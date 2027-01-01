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
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
// THE SOFTWARE.

#include "lib/rocprofiler-sdk/range_replay/queue_hooks.hpp"
#include "lib/common/logging.hpp"
#include "lib/rocprofiler-sdk/code_object/code_object.hpp"
#include "lib/rocprofiler-sdk/range_replay/range_state.hpp"

#include <hsa/hsa.h>

namespace rocprofiler
{
namespace range_replay
{
namespace
{
struct batch_dispatch_info_t
{
    size_t dispatch_count = 0;
    bool   any_rccl       = false;
    bool   all_rccl       = false;
};

batch_dispatch_info_t
inspect_dispatch_batch(const hsa::rocprofiler_packet* packets, uint64_t pkt_count)
{
    auto info = batch_dispatch_info_t{};
    if(packets == nullptr || pkt_count == 0) return info;

    auto rccl_count = size_t{0};
    for(uint64_t i = 0; i < pkt_count; ++i)
    {
        const auto& packet = packets[i];
        const auto  type   = (packet.kernel_dispatch.header >> HSA_PACKET_HEADER_TYPE) &
                          ((1U << HSA_PACKET_HEADER_WIDTH_TYPE) - 1U);

        uint64_t kernel_object = 0;
        bool     is_dispatch   = false;
        if(type == HSA_PACKET_TYPE_KERNEL_DISPATCH)
        {
            is_dispatch   = true;
            kernel_object = packet.kernel_dispatch.kernel_object;
        }
#if HSA_AMD_EXT_API_TABLE_STEP_VERSION >= 0x0D
        else if(type == HSA_PACKET_TYPE_VENDOR_SPECIFIC &&
                packet.ext_kernel_dispatch.amd_format == HSA_AMD_PACKET_TYPE_EXT_KERNEL_DISPATCH)
        {
            is_dispatch   = true;
            kernel_object = packet.ext_kernel_dispatch.kernel_object;
        }
#endif
#if HSA_AMD_EXT_API_TABLE_STEP_VERSION >= 0x18
        else if(type == HSA_PACKET_TYPE_VENDOR_SPECIFIC &&
                packet.ext_kernel_dispatch.amd_format == HSA_AMD_PACKET_TYPE_EXT_KERNEL_DISPATCH_LD)
        {
            is_dispatch = true;
        }
#endif
        if(!is_dispatch) continue;
        ++info.dispatch_count;
        if(kernel_object != 0)
        {
            if(const auto loc = code_object::locate_kernel(kernel_object);
               loc && loc->name != nullptr && is_rccl_kernel_name(*loc->name))
            {
                ++rccl_count;
            }
        }
    }
    info.any_rccl = rccl_count > 0;
    info.all_rccl = info.dispatch_count > 0 && rccl_count == info.dispatch_count;
    return info;
}
}  // namespace

void
submission_hook(const hsa::Queue* queue, const hsa::rocprofiler_packet* packets, uint64_t pkt_count)
{
    if(!any_range_open()) return;

    const auto& _queue     = *CHECK_NOTNULL(queue);
    const auto  batch_info = inspect_dispatch_batch(packets, pkt_count);

    auto* open_range = current_range();
    if(open_range != nullptr && open_range->host.enabled && open_range->external &&
       batch_info.any_rccl)
    {
        open_range->external->rccl_seen.store(true, std::memory_order_release);
    }

    if(const auto* rocp_agent = _queue.get_agent().get_rocp_agent(); rocp_agent != nullptr)
    {
        note_foreign_dispatch(
            rocp_agent->id.handle, batch_info.all_rccl, batch_info.dispatch_count);
    }

    if(open_range != nullptr) note_submission(_queue, packets, pkt_count);
}
}  // namespace range_replay
}  // namespace rocprofiler
