#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>
#include <cstdio>
static hsa_status_t
probe(hsa_agent_t agent, void* data)
{
    hsa_device_type_t type{};
    if(hsa_agent_get_info(agent, HSA_AGENT_INFO_DEVICE, &type) != HSA_STATUS_SUCCESS)
        return HSA_STATUS_ERROR;
    if(type != HSA_DEVICE_TYPE_GPU) return HSA_STATUS_SUCCESS;
    uint32_t                    bits = 0xf;
    hsa_amd_queue_create_desc_t desc{};
    desc.version                      = HSA_AMD_QUEUE_CREATE_DESC_VERSION;
    desc.engine_type                  = HSA_AMD_QUEUE_ENGINE_COMPUTE;
    desc.priority                     = HSA_AMD_QUEUE_PRIORITY_NORMAL;
    desc.engine.compute.type          = HSA_QUEUE_TYPE_MULTI;
    desc.engine.compute.cu_mask_count = 32;
    desc.engine.compute.cu_mask       = &bits;
    uint32_t size{};
    if(hsa_agent_get_info(agent, HSA_AGENT_INFO_QUEUE_MIN_SIZE, &size) != HSA_STATUS_SUCCESS)
        return HSA_STATUS_ERROR;
    desc.queue_size_bytes = size * sizeof(hsa_kernel_dispatch_packet_t);
    auto     status       = hsa_amd_queue_create(agent, &desc, 1);
    uint32_t actual{};
    bool     valid = desc.queue != nullptr;
    if(valid)
    {
        if(hsa_amd_queue_cu_get_mask(desc.queue, 32, &actual) != HSA_STATUS_SUCCESS)
            return HSA_STATUS_ERROR;
        hsa_queue_destroy(desc.queue);
    }
    std::printf("status=%u valid=%d effective=%x\n", unsigned(status), valid, actual);
    *static_cast<bool*>(data) =
        (status == static_cast<hsa_status_t>(HSA_STATUS_CU_MASK_REDUCED) && !valid);

    return HSA_STATUS_INFO_BREAK;
}
int
main()
{
    bool ok = false;
    if(hsa_init() != HSA_STATUS_SUCCESS) return 1;
    auto status = hsa_iterate_agents(probe, &ok);
    hsa_shut_down();
    return !(status == HSA_STATUS_INFO_BREAK && ok);
}
