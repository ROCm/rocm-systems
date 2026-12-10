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
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

// Verify the queue-ownership split used when startup profiling and attachment coexist: ROCr
// retains descriptor creation semantics while the SDK owns inline write-index interposition and
// retires its queue state before the real queue is destroyed.

#include <hsa/amd_hsa_queue.h>
#include <hsa/hsa.h>
#include <hsa/hsa_api_trace_version.h>
#include <hsa/hsa_ext_amd.h>

#include <dlfcn.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <iostream>

namespace
{
#if defined(HSA_AMD_EXT_API_TABLE_STEP_VERSION) && HSA_AMD_EXT_API_TABLE_STEP_VERSION >= 0x10
hsa_status_t
find_gpu(hsa_agent_t agent, void* data)
{
    auto type = hsa_device_type_t{};
    if(hsa_agent_get_info(agent, HSA_AGENT_INFO_DEVICE, &type) == HSA_STATUS_SUCCESS &&
       type == HSA_DEVICE_TYPE_GPU)
    {
        *static_cast<hsa_agent_t*>(data) = agent;
        return HSA_STATUS_INFO_BREAK;
    }
    return HSA_STATUS_SUCCESS;
}

void
queue_error(hsa_status_t, hsa_queue_t*, void*)
{}
#endif
}  // namespace

int
main(int argc, char** argv)
{
#if !defined(HSA_AMD_EXT_API_TABLE_STEP_VERSION) || HSA_AMD_EXT_API_TABLE_STEP_VERSION < 0x10
    (void) argc;
    (void) argv;
    std::cout << "hsa_amd_queue_create is unavailable\n";
    return 0;
#else
    if(argc != 2)
    {
        std::cerr << "usage: descriptor-queue-startup-test STARTUP_TOOL\n";
        return 1;
    }

    setenv("ROCP_TOOL_ATTACH", "1", 1);
    setenv("ROCP_TOOL_LIBRARIES", argv[1], 1);

    // Resolve dynamically so older ROCr installations can skip this test instead of failing to
    // load the executable.
    auto create_descriptor_queue         = decltype(&hsa_amd_queue_create){};
    *(void**) (&create_descriptor_queue) = dlsym(RTLD_DEFAULT, "hsa_amd_queue_create");
    if(create_descriptor_queue == nullptr)
    {
        std::cout << "hsa_amd_queue_create is unavailable\n";
        return 0;
    }

    if(hsa_init() != HSA_STATUS_SUCCESS) return 1;

    auto gpu    = hsa_agent_t{};
    auto status = hsa_iterate_agents(find_gpu, &gpu);
    if(status != HSA_STATUS_SUCCESS && status != HSA_STATUS_INFO_BREAK) return 1;
    if(gpu.handle == 0)
    {
        std::cout << "no ROCm-capable device is detected\n";
        return 0;
    }

    auto max_packets = uint32_t{0};
    if(hsa_agent_get_info(gpu, HSA_AGENT_INFO_QUEUE_MAX_SIZE, &max_packets) != HSA_STATUS_SUCCESS)
        return 1;

    auto descriptor    = hsa_amd_queue_create_desc_t{};
    descriptor.version = HSA_AMD_QUEUE_CREATE_DESC_VERSION;
    descriptor.queue_size_bytes =
        std::min(max_packets, uint32_t{256}) * sizeof(hsa_kernel_dispatch_packet_t);
    descriptor.priority                            = HSA_AMD_QUEUE_PRIORITY_NORMAL;
    descriptor.callback                            = queue_error;
    descriptor.engine_type                         = HSA_AMD_QUEUE_ENGINE_COMPUTE;
    descriptor.engine.compute.type                 = HSA_QUEUE_TYPE_MULTI;
    descriptor.engine.compute.private_segment_size = HSA_AMD_PRIVATE_SEGMENT_SIZE_DEFAULT;

    if(create_descriptor_queue(gpu, &descriptor, 1) != HSA_STATUS_SUCCESS ||
       descriptor.queue == nullptr)
        return 1;

    // SDK interposition advances its virtual write pointer. The underlying ROCr write_dispatch_id
    // must not move until a packet is actually submitted to the real queue.
    auto*      amd_queue   = reinterpret_cast<amd_queue_v2_t*>(descriptor.queue);
    const auto real_before = __atomic_load_n(&amd_queue->write_dispatch_id, __ATOMIC_ACQUIRE);
    const auto previous    = hsa_queue_add_write_index_relaxed(descriptor.queue, 1);
    const auto virtual_now = hsa_queue_load_write_index_relaxed(descriptor.queue);
    const auto real_after  = __atomic_load_n(&amd_queue->write_dispatch_id, __ATOMIC_ACQUIRE);

    // Restore the empty queue before destruction. Depending on the path under test, this updates
    // either the SDK's virtual pointer or the real runtime pointer.
    hsa_queue_store_write_index_relaxed(descriptor.queue, real_before);
    const auto destroy_status  = hsa_queue_destroy(descriptor.queue);
    const auto shutdown_status = hsa_shut_down();

    if(previous != real_before || virtual_now != real_before + 1 || real_after != real_before ||
       destroy_status != HSA_STATUS_SUCCESS || shutdown_status != HSA_STATUS_SUCCESS)
    {
        std::cerr << "Descriptor queue startup test FAILED: expected SDK-owned inline "
                     "interposition and one successful ROCr destruction"
                  << " (previous=" << previous << ", virtual=" << virtual_now
                  << ", real_before=" << real_before << ", real_after=" << real_after
                  << ", destroy_status=" << destroy_status
                  << ", shutdown_status=" << shutdown_status << ")\n";
        return 1;
    }

    std::cout << "Descriptor queue startup test PASSED\n";
    return 0;
#endif
}
