#include <dlfcn.h>
#include <hsa/hsa.h>
#include <hsa/hsa_api_trace.h>
#include <rocprofiler-register/rocprofiler-register.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>

// Install test counters below the SDK so its saved API table sees the injected failure.
namespace
{
decltype(&hsa_queue_destroy)              real_queue_destroy{};
decltype(&hsa_signal_destroy)             real_signal_destroy{};
decltype(&hsa_amd_signal_create)          real_signal_create{};
decltype(&hsa_amd_queue_cu_set_mask)      real_set_mask{};
thread_local bool                         recording      = false;
thread_local bool                         injected       = false;
thread_local const hsa_queue_t*           failed_queue   = nullptr;
thread_local unsigned                     queue_destroys = 0;
thread_local std::map<uint64_t, unsigned> signals;

hsa_status_t
create_signal(hsa_signal_value_t value,
              uint32_t           count,
              const hsa_agent_t* agents,
              uint64_t           attributes,
              hsa_signal_t*      signal)
{
    auto status = real_signal_create(value, count, agents, attributes, signal);
    if(recording && !injected && status == HSA_STATUS_SUCCESS) signals.emplace(signal->handle, 0);
    return status;
}
hsa_status_t
destroy_signal(hsa_signal_t signal)
{
    if(recording && injected && signals.count(signal.handle)) ++signals.at(signal.handle);
    return real_signal_destroy(signal);
}
hsa_status_t
destroy_queue(hsa_queue_t* queue)
{
    if(recording && queue == failed_queue) ++queue_destroys;
    return real_queue_destroy(queue);
}
hsa_status_t
set_mask(const hsa_queue_t* queue, uint32_t size, const uint32_t* mask)
{
    if(recording && !injected)
    {
        injected     = true;
        failed_queue = queue;
        return HSA_STATUS_ERROR_OUT_OF_RESOURCES;
    }
    return real_set_mask(queue, size, mask);
}
}  // namespace

extern "C" rocprofiler_register_error_code_t
rocprofiler_register_library_api_table(const char*                                 name,
                                       rocprofiler_register_import_func_t          import,
                                       uint32_t                                    version,
                                       void**                                      tables,
                                       uint64_t                                    count,
                                       rocprofiler_register_library_indentifier_t* id)
{
    if(std::strcmp(name, "hsa") == 0 && count == 1)
    {
        auto* api                                   = static_cast<HsaApiTable*>(tables[0]);
        real_queue_destroy                          = api->core_->hsa_queue_destroy_fn;
        real_signal_destroy                         = api->core_->hsa_signal_destroy_fn;
        real_signal_create                          = api->amd_ext_->hsa_amd_signal_create_fn;
        real_set_mask                               = api->amd_ext_->hsa_amd_queue_cu_set_mask_fn;
        api->core_->hsa_queue_destroy_fn            = destroy_queue;
        api->core_->hsa_signal_destroy_fn           = destroy_signal;
        api->amd_ext_->hsa_amd_signal_create_fn     = create_signal;
        api->amd_ext_->hsa_amd_queue_cu_set_mask_fn = set_mask;
    }
    auto next = reinterpret_cast<decltype(&rocprofiler_register_library_api_table)>(
        dlsym(RTLD_NEXT, "rocprofiler_register_library_api_table"));
    if(!next) std::abort();
    return next(name, import, version, tables, count, id);
}

static hsa_status_t
probe(hsa_agent_t agent, void* result)
{
    hsa_device_type_t type{};
    if(hsa_agent_get_info(agent, HSA_AGENT_INFO_DEVICE, &type) != HSA_STATUS_SUCCESS)
        return HSA_STATUS_ERROR;
    if(type != HSA_DEVICE_TYPE_GPU) return HSA_STATUS_SUCCESS;
    uint32_t size{};
    if(hsa_agent_get_info(agent, HSA_AGENT_INFO_QUEUE_MIN_SIZE, &size) != HSA_STATUS_SUCCESS)
        return HSA_STATUS_ERROR;
    hsa_amd_queue_create_desc_t desc[2]{};
    for(auto& d : desc)
    {
        d.version             = HSA_AMD_QUEUE_CREATE_DESC_VERSION;
        d.engine_type         = HSA_AMD_QUEUE_ENGINE_COMPUTE;
        d.priority            = HSA_AMD_QUEUE_PRIORITY_NORMAL;
        d.engine.compute.type = HSA_QUEUE_TYPE_MULTI;
        d.queue_size_bytes    = size * sizeof(hsa_kernel_dispatch_packet_t);
    }
    // Initialize the shared signal pool before counting per-queue allocations.
    if(hsa_amd_queue_create(agent, desc, 1) != HSA_STATUS_SUCCESS) return HSA_STATUS_ERROR;
    if(hsa_queue_destroy(desc[0].queue) != HSA_STATUS_SUCCESS) return HSA_STATUS_ERROR;
    uint32_t bits                        = 0xf;
    desc[0].engine.compute.cu_mask_count = 32;
    desc[0].engine.compute.cu_mask       = &bits;
    recording                            = true;
    auto status                          = hsa_amd_queue_create(agent, desc, 2);
    recording                            = false;
    bool once                            = !signals.empty();
    for(const auto& entry : signals)
        once &= entry.second == 1;
    bool ok = injected && once && queue_destroys == 1 && !desc[0].queue && desc[1].queue &&
              status == HSA_STATUS_ERROR_OUT_OF_RESOURCES;
    uint32_t effective{};
    if(desc[1].queue)
        ok &= hsa_amd_queue_cu_get_mask(desc[1].queue, 32, &effective) == HSA_STATUS_SUCCESS &&
              effective != 0;
    for(auto& d : desc)
        if(d.queue) ok &= hsa_queue_destroy(d.queue) == HSA_STATUS_SUCCESS;
    std::printf(
        "status=%u injected=%d failed_queue_destroys=%u signals=%zu once=%d sibling_mask=%x\n",
        unsigned(status),
        injected,
        queue_destroys,
        signals.size(),
        once,
        effective);
    *static_cast<bool*>(result) = ok;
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
