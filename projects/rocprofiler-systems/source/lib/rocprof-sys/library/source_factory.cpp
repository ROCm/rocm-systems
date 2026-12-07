// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "library/source_factory.hpp"

#include "backends/amd_smi/backend.hpp"
#include "backends/amd_smi/device.hpp"
#include "backends/amd_smi/wrapper.hpp"
#include "backends/procfs/backend.hpp"
#include "core/agent.hpp"
#include "core/collection/source_interface.hpp"
#include "core/collection/source_options.hpp"
#include "core/config.hpp"
#include "library/pmc/broadcast_counters.hpp"
#include "library/pmc/device_providers/amd_smi/provider.hpp"
#include "library/pmc/device_providers/create_provider.hpp"
#include "library/pmc/device_providers/procfs/provider.hpp"
#include "library/pmc/pollers/cpu.hpp"
#include "library/pmc/pollers/cpu_hw_counter.hpp"
#include "library/pmc/pollers/gpu_smi.hpp"
#include "library/pmc/readers/common/settings.hpp"
#include "library/pmc/readers/gpu/device.hpp"
#include "library/thread_info.hpp"
#include "logger/debug.hpp"
#include "services/papi_counter/service_interface.hpp"

#include <rocprofiler-sdk/version.h>

#if ROCPROFILER_VERSION >= 600
#    include "backends/rocprofiler_sdk/backend.hpp"
#    include "backends/rocprofiler_sdk/wrapper.hpp"
#    include "library/pmc/device_providers/rocprofiler_sdk/provider.hpp"
#    include "library/pmc/pollers/gpu_perf_counter.hpp"
#    include "library/pmc/readers/gpu_perf_counter/types.hpp"
#endif

#if defined(ROCPROFSYS_BUILD_AINIC) && ROCPROFSYS_BUILD_AINIC == 1
#    include "library/pmc/pollers/nic_smi.hpp"
#    include "library/pmc/readers/nic/device.hpp"
#endif

#if defined(ROCPROFSYS_BUILD_HIPFILE) && ROCPROFSYS_BUILD_HIPFILE == 1
#    include "backends/hipfile/backend.hpp"
#    include "backends/hipfile/wrapper.hpp"
#    include "library/pmc/device_providers/hipfile/provider.hpp"
#    include "library/pmc/pollers/hipfile.hpp"
#    include "library/pmc/readers/hipfile/device.hpp"
#endif

#include <sys/types.h>

#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace rocprofsys
{
namespace
{
using settings_t = pmc::readers::settings_policy;

using cpu_provider_factory_t =
    pmc::device_providers::procfs::provider_factory<backends::procfs::backend_factory>;
using cpu_provider_t = cpu_provider_factory_t::provider_t;

using amd_smi_provider_factory_t = pmc::device_providers::amd_smi::provider_factory<
    backends::amd_smi::backend_factory<backends::amd_smi::wrapper>>;
using amd_smi_provider_t = amd_smi_provider_factory_t::provider_t;
using amd_smi_device_t   = backends::amd_smi::device<amd_smi_provider_t::backend_t>;
using gpu_device_t       = pmc::readers::gpu::device<amd_smi_device_t>;

#if defined(ROCPROFSYS_BUILD_AINIC) && ROCPROFSYS_BUILD_AINIC == 1
using nic_device_t = pmc::readers::nic::device<amd_smi_device_t>;
#endif

#if defined(ROCPROFSYS_BUILD_HIPFILE) && ROCPROFSYS_BUILD_HIPFILE == 1
using hipfile_provider_factory_t = pmc::device_providers::hipfile::provider_factory<
    backends::hipfile::backend_factory<backends::hipfile::wrapper>>;
using hipfile_provider_t = hipfile_provider_factory_t::provider_t;
using hipfile_device_t   = pmc::readers::hipfile::device<hipfile_provider_t::backend_t>;
#endif

using sources_t = std::vector<std::unique_ptr<collection::source_interface>>;

/** Adds the GPU and NIC pollers. They share the provider; its destructor shuts AMD SMI
 * down after the last poller released it. */
void
add_amd_smi_sources(sources_t& result, const collection::source_options& options)
{
    const auto provider =
        pmc::device_providers::create_provider<amd_smi_provider_factory_t>("AMD SMI");
    if(!provider)
    {
        return;
    }
    result.push_back(std::make_unique<
                     pmc::pollers::gpu_smi<amd_smi_provider_t, gpu_device_t, settings_t>>(
        provider, options));
#if defined(ROCPROFSYS_BUILD_AINIC) && ROCPROFSYS_BUILD_AINIC == 1
    if(config::get_use_ainic())
    {
        result.push_back(
            std::make_unique<
                pmc::pollers::nic_smi<amd_smi_provider_t, nic_device_t, settings_t>>(
                provider, options));
    }
#endif
}

#if defined(ROCPROFSYS_BUILD_HIPFILE) && ROCPROFSYS_BUILD_HIPFILE == 1
/** Adds the hipFile poller. */
void
add_hipfile_source(sources_t& result, const collection::source_options& options)
{
    if(auto provider =
           pmc::device_providers::create_provider<hipfile_provider_factory_t>("hipFile"))
    {
        result.push_back(
            std::make_unique<
                pmc::pollers::hipfile<hipfile_provider_t, hipfile_device_t, settings_t>>(
                std::move(provider), options));
    }
}
#endif

// The index that names a thread's other tracks; none while it has no thread_info.
[[nodiscard]] std::optional<std::int64_t>
thread_index(pid_t tid)
{
    const auto& info = thread_info::get(static_cast<std::int64_t>(tid), SystemTID);
    if(!info || !info->index_data)
    {
        return std::nullopt;
    }
    return info->index_data->sequent_value;
}
}  // namespace

std::vector<std::unique_ptr<collection::source_interface>>
make_default_sources(
    const collection::source_options& options,
    [[maybe_unused]] const std::shared_ptr<services::papi_counter::service_interface>&
        cpu_hw_counters)
{
    sources_t result;
    if(auto provider =
           pmc::device_providers::create_provider<cpu_provider_factory_t>("CPU"))
    {
        result.push_back(std::make_unique<pmc::pollers::cpu<cpu_provider_t, settings_t>>(
            std::move(provider), options));
    }
    if(config::get_use_amd_smi())
    {
        add_amd_smi_sources(result, options);
    }
#if defined(ROCPROFSYS_BUILD_HIPFILE) && ROCPROFSYS_BUILD_HIPFILE == 1
    if(config::get_use_hipfile())
    {
        add_hipfile_source(result, options);
    }
#endif
    if(cpu_hw_counters)
    {
        result.push_back(std::make_unique<pmc::pollers::cpu_hw_counter>(
            cpu_hw_counters, options, &thread_index));
    }
    return result;
}

#if ROCPROFILER_VERSION >= 600
namespace
{
using gpu_perf_counter_provider_t = pmc::device_providers::rocprofiler_sdk::provider<
    backends::rocprofiler_sdk::backend_factory<::rocprofsys::rocprofiler_sdk::wrapper>>;
}  // namespace

std::unique_ptr<collection::source_interface>
make_gpu_perf_counter_source(const std::vector<std::shared_ptr<agent>>& gpu_agents,
                             const collection::source_options&          options)
{
    try
    {
        // The provider creates the SDK contexts, which cannot be destroyed, and the SDK
        // calls their callbacks with data the provider owns. It is created once and every
        // attach session builds a new source on it.
        static std::shared_ptr<gpu_perf_counter_provider_t> s_provider;
        if(!s_provider)
        {
            auto counters = pmc::broadcast_counters(
                settings_t::get_gpu_perf_counter_enabled_metrics(), gpu_agents);
            if(counters.empty())
            {
                return nullptr;
            }
            s_provider = std::make_shared<gpu_perf_counter_provider_t>(
                gpu_agents,
                pmc::readers::gpu_perf_counter::enabled_metrics{ std::move(counters) });
        }
        LOG_DEBUG("Created the GPU perf counter source");
        return std::make_unique<
            pmc::pollers::gpu_perf_counter<gpu_perf_counter_provider_t, settings_t>>(
            s_provider, options);
    } catch(const std::runtime_error& error)
    {
        LOG_ERROR("Failed to create the GPU perf counter source: {}", error.what());
        return nullptr;
    }
}
#else
std::unique_ptr<collection::source_interface>
make_gpu_perf_counter_source(const std::vector<std::shared_ptr<agent>>& /*gpu_agents*/,
                             const collection::source_options& /*options*/)
{
    return nullptr;
}
#endif
}  // namespace rocprofsys
