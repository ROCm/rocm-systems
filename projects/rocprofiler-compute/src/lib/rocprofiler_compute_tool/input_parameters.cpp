// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier:  MIT
#include "input_parameters.h"

#include "environ_cache.h"

#include <unistd.h>

#include <cstdlib>
#include <utility>

using namespace rocprofiler_compute_tool;

EnvInputParameters::EnvInputParameters(std::shared_ptr<const EnvironCache> environ)
    : m_environ{std::move(environ)}
{
}

void EnvInputParameters::reload()
{
    m_environ = std::make_shared<const EnvironCache>(environ);
}

void EnvInputParameters::clear()
{
    for (const auto& [name, value] : m_environ->values())
        ::unsetenv(name.c_str());
}

std::string_view EnvInputParameters::get(std::string_view env_var_name, std::string_view default_value)
{
    const auto v = m_environ->get(env_var_name);
    if (v && !v->empty())
        return *v;
    return default_value;
}

std::string_view EnvInputParameters::get_output_path()
{
    return get("ROCPROF_OUTPUT_PATH", kDefaultOutputPath);
}

std::string_view EnvInputParameters::get_requested_counters()
{
    return get("ROCPROF_COUNTERS", kDefaultRequestedCounters);
}

std::string_view EnvInputParameters::get_iteration_multiplexing()
{
    return get("ROCPROF_ITERATION_MULTIPLEXING", kDefaultIterationMultiplexing);
}

std::string_view EnvInputParameters::get_kernel_filter_include_regex()
{
    return get("ROCPROF_KERNEL_FILTER_INCLUDE_REGEX", kDefaultKernelFilterIncludeRegex);
}

std::string_view EnvInputParameters::get_kernel_filter_range()
{
    return get("ROCPROF_KERNEL_FILTER_RANGE", kDefaultKernelFilterRange);
}

std::string_view EnvInputParameters::get_pc_sampling_method()
{
    return get("ROCPROF_PC_SAMPLING_METHOD", kDefaultPcSamplingMethod);
}

std::string_view EnvInputParameters::get_pc_sampling_interval()
{
    return get("ROCPROF_PC_SAMPLING_INTERVAL", kDefaultPcSamplingInterval);
}

std::string_view EnvInputParameters::get_ml_api_trace()
{
    return get("ROCPROF_ML_API_TRACE", kDefaultMlApiTrace);
}

std::string_view EnvInputParameters::get_attach_pid()
{
    return get("ROCPROF_ATTACH_PID", kDefaultAttachPid);
}
