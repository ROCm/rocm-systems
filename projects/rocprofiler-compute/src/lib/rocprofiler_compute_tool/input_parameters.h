// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier:  MIT
#pragma once

#include "environ_cache.h"

#include <memory>
#include <string_view>

namespace rocprofiler_compute_tool
{
class InputParameters
{
public:
    virtual ~InputParameters() = default;

    /// Reads the variables again, because each attach sends new values. Strings
    /// returned by the getters before this call are no longer valid.
    virtual void reload() = 0;

    /// The SDK leaves the variables of an attach in the application.
    virtual void clear() = 0;

    virtual std::string_view get_output_path()                 = 0;
    virtual std::string_view get_requested_counters()          = 0;
    virtual std::string_view get_iteration_multiplexing()      = 0;
    virtual std::string_view get_kernel_filter_include_regex() = 0;
    virtual std::string_view get_kernel_filter_range()         = 0;
    virtual std::string_view get_pc_sampling_method()          = 0;
    virtual std::string_view get_pc_sampling_interval()        = 0;
    virtual std::string_view get_ml_api_trace()                = 0;
    /// The process to attach to. Empty in a launch.
    virtual std::string_view get_attach_pid() = 0;
};

class EnvInputParameters : public InputParameters
{
public:
    static constexpr std::string_view kDefaultOutputPath{"./"};
    static constexpr std::string_view kDefaultRequestedCounters{""};
    static constexpr std::string_view kDefaultIterationMultiplexing{""};
    static constexpr std::string_view kDefaultKernelFilterIncludeRegex{""};
    static constexpr std::string_view kDefaultKernelFilterRange{""};
    static constexpr std::string_view kDefaultPcSamplingMethod{""};
    static constexpr std::string_view kDefaultPcSamplingInterval{""};
    static constexpr std::string_view kDefaultMlApiTrace{""};
    static constexpr std::string_view kDefaultAttachPid{""};

    explicit EnvInputParameters(std::shared_ptr<const EnvironCache> environ = EnvironCache::instance());
    void             reload() override;
    void             clear() override;
    std::string_view get_output_path() override;
    std::string_view get_requested_counters() override;
    std::string_view get_iteration_multiplexing() override;
    std::string_view get_kernel_filter_include_regex() override;
    std::string_view get_kernel_filter_range() override;
    std::string_view get_pc_sampling_method() override;
    std::string_view get_pc_sampling_interval() override;
    std::string_view get_ml_api_trace() override;
    std::string_view get_attach_pid() override;

private:
    std::string_view get(std::string_view env_var_name, std::string_view default_value);

    std::shared_ptr<const EnvironCache> m_environ;
};
}  // namespace rocprofiler_compute_tool
