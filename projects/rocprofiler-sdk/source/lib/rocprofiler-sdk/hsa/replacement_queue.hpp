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

#pragma once

#include <hsa/hsa_api_trace.h>

#if defined(HSA_AMD_EXT_API_TABLE_STEP_VERSION) && HSA_AMD_EXT_API_TABLE_STEP_VERSION >= 0x10
namespace rocprofiler::hsa
{
// Publish the replacement only after both attributes are effective. Until registration,
// the caller owns the two serializer signals; Queue owns its active-kernel signal.
inline hsa_status_t
finish_replacement_queue(hsa_amd_queue_create_desc_t& desc,
                         hsa_queue_t*                 queue,
                         hsa_signal_t                 ready,
                         hsa_signal_t                 block,
                         const CoreApiTable&          core,
                         const AmdExtTable&           ext)
{
    auto status = HSA_STATUS_SUCCESS;
    if(desc.priority != HSA_AMD_QUEUE_PRIORITY_NORMAL)
        status = ext.hsa_amd_queue_set_priority_fn(queue, desc.priority);
    const auto& compute = desc.engine.compute;
    if(status == HSA_STATUS_SUCCESS && compute.cu_mask_count != 0)
        status = ext.hsa_amd_queue_cu_set_mask_fn(queue, compute.cu_mask_count, compute.cu_mask);
    if(status == HSA_STATUS_SUCCESS ||
       status == static_cast<hsa_status_t>(HSA_STATUS_CU_MASK_REDUCED))
    {
        desc.queue = queue;
        return HSA_STATUS_SUCCESS;
    }
    core.hsa_queue_destroy_fn(queue);
    core.hsa_signal_destroy_fn(ready);
    core.hsa_signal_destroy_fn(block);
    desc.queue = nullptr;
    return status;
}
}  // namespace rocprofiler::hsa
#endif
