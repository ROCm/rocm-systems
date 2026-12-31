// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocsys/schema.hpp"
#include "rocsys/options.hpp"
#include "rocsys/verb/parse.hpp"

#include "parser/backend.hpp"
#include "parser/schema.hpp"

#include "common/env_vars.hpp"

#include <fmt/format.h>
#include <fmt/ranges.h>

#include <algorithm>
#include <array>
#include <iterator>
#include <memory>
#include <ranges>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace rocprofsys::rocsys
{
namespace
{
/// A short --trace name for a ROCPROFSYS_ROCM_DOMAINS value.
struct domain_alias
{
    std::string_view name;
    std::string_view domain;
};

/// A --trace name that turns on a host runtime through its ROCPROFSYS_USE_* switch.
struct runtime_trace
{
    std::string_view name;
    std::string_view use_switch;
    /// The switch's default in the tool.
    bool on_by_default = false;
};

/// The domain the OpenMP tool traces, which starts only with ROCPROFSYS_USE_OMPT on.
constexpr std::string_view k_ompt_domain = "ompt";

constexpr auto k_domain_aliases = std::to_array<domain_alias>({
    { .name = "hip", .domain = "hip_api" },
    { .name = "hsa", .domain = "hsa_api" },
    { .name = "rccl", .domain = "rccl_api" },
    { .name = "openmp", .domain = k_ompt_domain },
});

constexpr auto k_runtime_traces = std::to_array<runtime_trace>({
    { .name = "mpi", .use_switch = env_vars::USE_MPIP, .on_by_default = true },
    { .name = "ucx", .use_switch = env_vars::USE_UCX },
    { .name = "openshmem", .use_switch = env_vars::USE_OPENSHMEM },
});

constexpr std::string_view k_trace_backend = "rocprofiler-sdk";

class trace_backend final : public parser::backend_interface
{
public:
    explicit trace_backend(std::vector<std::string> supported_domains)
    : m_supported_domains{ std::move(supported_domains) }
    {}

    [[nodiscard]] std::string_view name() const override { return k_trace_backend; }

    [[nodiscard]] std::vector<std::string> choices(
        const parser::schema_param&) const override
    {
        const auto supported = [this](const domain_alias& item) {
            return std::ranges::find(m_supported_domains, item.domain) !=
                   m_supported_domains.end();
        };
        std::vector<std::string> names;
        names.reserve(k_runtime_traces.size() + k_domain_aliases.size() +
                      m_supported_domains.size());
        for(const auto& item : k_runtime_traces)
        {
            names.emplace_back(item.name);
        }
        for(const auto& item : k_domain_aliases | std::views::filter(supported))
        {
            names.emplace_back(item.name);
        }
        names.insert(names.end(), m_supported_domains.begin(), m_supported_domains.end());
        return names;
    }

private:
    std::vector<std::string> m_supported_domains;
};

parser::schema_param
trace(const std::vector<std::string>& default_domains)
{
    auto param        = parser::schema_param{};
    param.id          = "trace";
    param.category    = "tracing";
    param.description = "APIs and runtimes to trace; names left out are not traced";
    auto defaults =
        std::vector<std::string_view>(default_domains.begin(), default_domains.end());
    std::ranges::copy(k_runtime_traces |
                          std::views::filter(&runtime_trace::on_by_default) |
                          std::views::transform(&runtime_trace::name),
                      std::back_inserter(defaults));
    auto choices = std::vector<std::string>{};
    for(const auto& item : k_domain_aliases)
    {
        choices.push_back(fmt::format("{} ({})", item.name, item.domain));
    }
    for(const auto& item : k_runtime_traces)
    {
        choices.emplace_back(item.name);
    }
    param.details = {
        fmt::format("choices: {}", fmt::join(choices, ", ")),
        "Run 'rocsys avail -S -d -r ROCM_DOMAINS' to list every supported SDK trace "
        "domain name",
    };
    param.type = parser::param_type::enumeration_list;
    param.default_value =
        fmt::format("{}", fmt::join(defaults, parser::k_list_separator));
    param.arg         = "--trace";
    param.arg_aliases = { "--traces" };
    param.deprecated =
        parser::deprecation{ .replacement = "--trace", .spellings = { "--traces" } };
    param.backend = std::string{ k_trace_backend };
    return param;
}

parser::schema_param
output_path()
{
    auto param          = parser::schema_param{};
    param.id            = "output_path";
    param.category      = "output";
    param.description   = "Directory for output files";
    param.type          = parser::param_type::path;
    param.default_value = "rocprofiler-systems-%tag%-output";
    param.env           = env_vars::OUTPUT_PATH;
    param.arg           = "--output-path";
    return param;
}

parser::schema_param
log_level()
{
    auto param          = parser::schema_param{};
    param.id            = "log_level";
    param.category      = "logging";
    param.description   = "Log level";
    param.type          = parser::param_type::enumeration;
    param.default_value = "info";
    param.env           = env_vars::LOG_LEVEL;
    param.arg           = "--log-level";
    // Every spelling the tool's logger reads: warning is warn, and err is error.
    param.choices = { "trace", "debug", "info",     "warn", "warning",
                      "error", "err",   "critical", "off" };
    return param;
}
}  // namespace

parser::schema
make_schema(const std::vector<std::string>& default_domains)
{
    auto catalog = parser::schema{};
    for(auto& param : std::vector{ trace(default_domains), output_path(), log_level() })
    {
        const auto param_id = param.id;
        if(!catalog.add_param(std::move(param)))
        {
            throw std::logic_error(
                fmt::format("rocsys option '{}' is not unique", param_id));
        }
    }
    return catalog;
}

std::unique_ptr<parser::backend_interface>
make_trace_backend(std::vector<std::string> supported_domains)
{
    return std::make_unique<trace_backend>(std::move(supported_domains));
}

verb::catalog
make_catalog(const rocm_domains& domains)
{
    return { .schema       = make_schema(domains.defaults),
             .make_backend = [supported = domains.supported] {
                 return make_trace_backend(supported);
             } };
}

parser::value_map_t
trace_environment(const std::vector<std::string>& names)
{
    const auto listed = [&names](std::string_view name) {
        return std::ranges::find(names, name) != names.end();
    };
    const auto is_domain = [](std::string_view name) {
        return std::ranges::find(k_runtime_traces, name, &runtime_trace::name) ==
               k_runtime_traces.end();
    };
    const auto domain_of = [](std::string_view name) {
        const auto* alias =
            std::ranges::find(k_domain_aliases, name, &domain_alias::name);
        return alias == k_domain_aliases.end() ? name : alias->domain;
    };
    std::vector<std::string_view> domains;
    for(const auto domain :
        names | std::views::filter(is_domain) | std::views::transform(domain_of))
    {
        if(std::ranges::find(domains, domain) == domains.end())
        {
            domains.push_back(domain);
        }
    }
    auto environment =
        parser::value_map_t{ { env_vars::ROCM_DOMAINS,
                               fmt::format("{}", fmt::join(domains, ",")) } };
    for(const auto& item : k_runtime_traces)
    {
        environment.emplace(item.use_switch, listed(item.name) ? "true" : "false");
    }
    const bool traces_ompt = std::ranges::find(domains, k_ompt_domain) != domains.end();
    environment.emplace(env_vars::USE_OMPT, traces_ompt ? "true" : "false");
    // This switch adds the rccl_api domain on its own, even when the names leave it out.
    environment.emplace(env_vars::USE_RCCLP, "false");
    return environment;
}
}  // namespace rocprofsys::rocsys
