// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocsys/schema.hpp"

#include "common/env_vars.hpp"
#include "parser/configuration_parser.hpp"
#include "parser/schema.hpp"

#include <fmt/format.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <string>
#include <vector>

namespace rocprofsys::rocsys::testing
{
namespace
{
/// What --trace writes when it lists nothing: no ROCm domain and every switch off.
parser::value_map_t
nothing_traced()
{
    return { { env_vars::ROCM_DOMAINS, "" },   { env_vars::USE_MPIP, "false" },
             { env_vars::USE_OMPT, "false" },  { env_vars::USE_OPENSHMEM, "false" },
             { env_vars::USE_RCCLP, "false" }, { env_vars::USE_UCX, "false" } };
}

/// Domains as an SDK lists them, the tool's own aliases among them.
std::vector<std::string>
sdk_domains()
{
    return { "hip_api",      "hip_runtime_api", "hsa_api",       "kernel_dispatch",
             "marker_api",   "memory_copy",     "ompt",          "rccl_api",
             "rocshmem_api", "roctx",           "scratch_memory" };
}

/// The domains the tool traces by default.
std::vector<std::string>
default_domains()
{
    return { "hip_runtime_api", "marker_api", "kernel_dispatch", "memory_copy",
             "scratch_memory" };
}

/// "id arg env" for each option, in help order.
std::vector<std::string>
row_summaries(const parser::schema& catalog)
{
    std::vector<std::string> rows;
    for(const auto& param : catalog.params())
    {
        rows.push_back(fmt::format("{} {} {}", param.id, param.arg.value_or(""),
                                   param.env.value_or("-")));
    }
    return rows;
}

TEST(rocsys_schema, catalog_is_valid_with_every_default_and_no_short_spellings)
{
    parser::configuration_parser config;
    EXPECT_TRUE(config.initialize(make_schema(default_domains()))) << config.failure();
    const auto catalog = make_schema(default_domains());
    for(const auto& param : catalog.params())
    {
        EXPECT_TRUE(param.default_value.has_value()) << param.id;
        EXPECT_TRUE(std::ranges::all_of(param.arg_aliases, [](const std::string& alias) {
            return alias.starts_with("--");
        })) << param.id;
    }
}

TEST(rocsys_schema, options_have_their_spelling_and_variable)
{
    EXPECT_EQ(row_summaries(make_schema(default_domains())),
              (std::vector<std::string>{
                  "trace --trace -", "output_path --output-path ROCPROFSYS_OUTPUT_PATH",
                  "log_level --log-level ROCPROFSYS_LOG_LEVEL" }));
}

TEST(rocsys_schema, every_trace_name_comes_from_the_backend)
{
    const auto  catalog = make_schema(default_domains());
    const auto* traces  = catalog.find_param("trace");
    ASSERT_NE(traces, nullptr);
    EXPECT_TRUE(traces->choices.empty());
    EXPECT_EQ(traces->backend, "rocprofiler-sdk");
}

TEST(rocsys_schema, trace_details_list_the_choices_and_avail)
{
    const auto  catalog = make_schema(default_domains());
    const auto* traces  = catalog.find_param("trace");
    ASSERT_NE(traces, nullptr);
    EXPECT_EQ(
        traces->details,
        (std::vector<std::string>{
            "choices: hip (hip_api), hsa (hsa_api), rccl (rccl_api), openmp (ompt), "
            "mpi, ucx, openshmem",
            "Run 'rocsys avail -S -d -r ROCM_DOMAINS' to list every supported SDK "
            "trace domain name" }));
}

TEST(rocsys_schema, trace_default_is_the_default_domains_then_the_runtimes)
{
    const auto  catalog = make_schema(default_domains());
    const auto* traces  = catalog.find_param("trace");
    ASSERT_NE(traces, nullptr);
    EXPECT_EQ(traces->default_value, "hip_runtime_api,marker_api,kernel_dispatch,"
                                     "memory_copy,scratch_memory,mpi");
}

TEST(rocsys_schema, trace_default_without_default_domains_is_the_runtimes)
{
    const auto  catalog = make_schema({});
    const auto* traces  = catalog.find_param("trace");
    ASSERT_NE(traces, nullptr);
    EXPECT_EQ(traces->default_value, "mpi");
}

TEST(rocsys_schema, output_path_and_log_level_defaults_are_the_runtimes)
{
    const auto catalog    = make_schema(default_domains());
    const auto default_of = [&catalog](std::string_view param_id) {
        const auto* param = catalog.find_param(param_id);
        return param == nullptr ? std::string{ "<no row>" }
                                : param->default_value.value_or("<none>");
    };
    EXPECT_EQ(default_of("output_path"), "rocprofiler-systems-%tag%-output");
    EXPECT_EQ(default_of("log_level"), "info");
}

TEST(rocsys_schema, the_backend_lists_runtimes_aliases_then_every_sdk_domain)
{
    const auto  catalog = make_schema(default_domains());
    const auto* traces  = catalog.find_param("trace");
    ASSERT_NE(traces, nullptr);
    const auto backend = make_trace_backend(sdk_domains());
    EXPECT_EQ(backend->name(), "rocprofiler-sdk");
    auto       expected = std::vector<std::string>{ "mpi", "ucx",  "openshmem", "hip",
                                                    "hsa", "rccl", "openmp" };
    const auto domains  = sdk_domains();
    expected.insert(expected.end(), domains.begin(), domains.end());
    EXPECT_EQ(backend->choices(*traces), expected);
}

TEST(rocsys_schema, the_backend_lists_an_alias_only_when_its_domain_is_supported)
{
    const auto  catalog = make_schema(default_domains());
    const auto* traces  = catalog.find_param("trace");
    ASSERT_NE(traces, nullptr);
    EXPECT_EQ(make_trace_backend({ "marker_api", "hip_api" })->choices(*traces),
              (std::vector<std::string>{ "mpi", "ucx", "openshmem", "hip", "marker_api",
                                         "hip_api" }));
    EXPECT_EQ(make_trace_backend({})->choices(*traces),
              (std::vector<std::string>{ "mpi", "ucx", "openshmem" }));
}

TEST(rocsys_schema, the_backend_refuses_the_old_dash_names)
{
    const auto  catalog = make_schema(default_domains());
    const auto* traces  = catalog.find_param("trace");
    ASSERT_NE(traces, nullptr);
    const auto backend = make_trace_backend(sdk_domains());
    for(const auto* name :
        { "hip-api", "hsa-api", "kernel-dispatch", "memory-copy", "rocshmem" })
    {
        EXPECT_FALSE(backend->accepts(*traces, name)) << name;
    }
    EXPECT_TRUE(backend->accepts(*traces, "kernel_dispatch,hip,mpi"));
}

TEST(rocsys_schema, every_trace_name_sets_something)
{
    const auto  catalog = make_schema(default_domains());
    const auto* traces  = catalog.find_param("trace");
    ASSERT_NE(traces, nullptr);
    for(const auto& name : make_trace_backend(sdk_domains())->choices(*traces))
    {
        EXPECT_NE(trace_environment({ name }), nothing_traced()) << name;
    }
}

TEST(rocsys_schema, a_domain_name_passes_through_as_typed)
{
    EXPECT_EQ(trace_environment({ "hip_runtime_api" }).at(env_vars::ROCM_DOMAINS),
              "hip_runtime_api");
    EXPECT_EQ(trace_environment({ "roctx" }).at(env_vars::ROCM_DOMAINS), "roctx");
}

TEST(rocsys_schema, an_alias_is_its_domain)
{
    EXPECT_EQ(trace_environment({ "hip" }), trace_environment({ "hip_api" }));
    EXPECT_EQ(trace_environment({ "hsa" }), trace_environment({ "hsa_api" }));
    EXPECT_EQ(trace_environment({ "rccl" }), trace_environment({ "rccl_api" }));
    EXPECT_EQ(trace_environment({ "openmp" }), trace_environment({ "ompt" }));
    EXPECT_EQ(trace_environment({ "hip", "hip_api" }).at(env_vars::ROCM_DOMAINS),
              "hip_api");
}

TEST(rocsys_schema, rccl_is_a_domain_with_its_switch_off)
{
    auto expected                    = nothing_traced();
    expected[env_vars::ROCM_DOMAINS] = "rccl_api";
    EXPECT_EQ(trace_environment({ "rccl" }), expected);
}

TEST(rocsys_schema, the_ompt_domain_turns_the_openmp_tool_on)
{
    auto expected                    = nothing_traced();
    expected[env_vars::ROCM_DOMAINS] = "hip_api,ompt";
    expected[env_vars::USE_OMPT]     = "true";
    EXPECT_EQ(trace_environment({ "hip", "openmp" }), expected);
    EXPECT_EQ(trace_environment({ "hip", "ompt" }), expected);
}

TEST(rocsys_schema, a_selection_without_ompt_turns_the_openmp_tool_off)
{
    EXPECT_EQ(trace_environment({ "hip" }).at(env_vars::USE_OMPT), "false");
    EXPECT_EQ(trace_environment({ "mpi" }).at(env_vars::USE_OMPT), "false");
}

TEST(rocsys_schema, trace_environment_is_the_whole_selection)
{
    auto expected                    = nothing_traced();
    expected[env_vars::ROCM_DOMAINS] = "kernel_dispatch,hip_api";
    expected[env_vars::USE_MPIP]     = "true";
    EXPECT_EQ(trace_environment({ "kernel_dispatch", "mpi", "hip" }), expected);
    EXPECT_EQ(trace_environment({}), nothing_traced());
}
}  // namespace
}  // namespace rocprofsys::rocsys::testing
