// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier:  MIT
#pragma once

#include "environ_cache.h"

#include <functional>
#include <memory>
#include <string_view>

namespace rocprofiler_compute_tool
{
class InputParameters
{
public:
    virtual ~InputParameters() = default;

    /// Reads the environment again. Views returned before this are invalid.
    virtual void reload() = 0;

    virtual std::string_view get_output_path()                 = 0;
    virtual std::string_view get_requested_counters()          = 0;
    virtual std::string_view get_iteration_multiplexing()      = 0;
    virtual std::string_view get_kernel_filter_include_regex() = 0;
    virtual std::string_view get_kernel_filter_range()         = 0;
    virtual std::string_view get_pc_sampling_method()          = 0;
    virtual std::string_view get_pc_sampling_interval()        = 0;
    virtual std::string_view get_ml_api_trace()                = 0;
    /// Empty unless the tool was loaded by an attach.
    virtual std::string_view get_attach_pid() = 0;
};

class EnvInputParameters : public InputParameters
{
public:
    using snapshot_source_t = std::function<std::shared_ptr<const EnvironCache>()>;

    static constexpr std::string_view kDefaultOutputPath{"./"};
    static constexpr std::string_view kDefaultRequestedCounters{""};
    static constexpr std::string_view kDefaultIterationMultiplexing{""};
    static constexpr std::string_view kDefaultKernelFilterIncludeRegex{""};
    static constexpr std::string_view kDefaultKernelFilterRange{""};
    static constexpr std::string_view kDefaultPcSamplingMethod{""};
    static constexpr std::string_view kDefaultPcSamplingInterval{""};
    static constexpr std::string_view kDefaultMlApiTrace{""};
    static constexpr std::string_view kDefaultAttachPid{""};

    explicit EnvInputParameters(std::shared_ptr<const EnvironCache> environ = EnvironCache::instance(),
                                snapshot_source_t take_snapshot = &EnvironCache::snapshot);
    void             reload() override;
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
    snapshot_source_t                   m_take_snapshot;
};
}  // namespace rocprofiler_compute_tool
