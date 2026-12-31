// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier:  MIT
#include "test_rocprofiler_compute_tool.h"

#include "mocks.h"
#include "rocprofiler_compute_tool.h"

#include <gtest/gtest.h>
#include <unistd.h>

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <string_view>

using namespace rocprofiler_compute_tool;

namespace
{
// Profile mode looks for this exact name, so it is pinned here rather than
// derived. The .gz is the counters writer compressing its output.
constexpr std::string_view kCountersSuffix = "_native_counter_collection.csv.gz";

std::filesystem::path expected_output_path(std::string_view output_path, std::string_view suffix)
{
    const auto filename = std::to_string(getpid()) + std::string{suffix};
    return std::filesystem::path{std::string{output_path}} / filename;
}

std::filesystem::path expected_output_directory(std::string_view output_path,
                                                std::string_view directory_name)
{
    return std::filesystem::path{std::string{output_path}} /
           std::filesystem::path{std::string{directory_name}};
}

rocprofiler_agent_t make_agent(uint64_t handle, rocprofiler_agent_type_t type, uint32_t node_id)
{
    rocprofiler_agent_t agent{};
    agent.id.handle              = handle;
    agent.type                   = type;
    agent.node_id                = node_id;
    agent.name                   = "gfx942";
    agent.product_name           = "AMD Instinct MI300X";
    agent.runtime_visibility.hsa = 1;
    return agent;
}

rocprofiler_agent_t make_hidden_gpu(uint64_t handle, uint32_t node_id)
{
    auto agent                   = make_agent(handle, ROCPROFILER_AGENT_TYPE_GPU, node_id);
    agent.runtime_visibility.hsa = 0;
    return agent;
}
}  // namespace

TEST_F(TestRocprofilerComputeTool, ProvidedEmptyOutputPath_UsesDefault)
{
    m_input_parameters->set_output_path("");
    EXPECT_NO_THROW(rocprofiler_configure(1, "", 1, &m_client_id));
    const auto cfg       = rocprofiler_configure(1, "", 1, &m_client_id);
    const auto tool_data = get_tool_data(cfg);
    EXPECT_EQ(tool_data->output_filename,
              expected_output_path(EnvInputParameters::kDefaultOutputPath, kCountersSuffix).string());
}

TEST_F(TestRocprofilerComputeTool, ProvidedPcSamplingMethod_EnablesPcSampling)
{
    m_input_parameters->set_output_path("out");
    m_input_parameters->set_pc_sampling_method("host_trap");
    const auto cfg       = rocprofiler_configure(1, "", 1, &m_client_id);
    const auto tool_data = get_tool_data(cfg);
    EXPECT_TRUE(tool_data->pc_sampling->enabled());
    EXPECT_EQ(tool_data->pc_sampling->mode(), PcSamplingMode::HostTrap);
    EXPECT_EQ(tool_data->pc_sampling->code_object_info_path(),
              expected_output_path("out", "_code_obj_info.json"));
    EXPECT_EQ(tool_data->pc_sampling->source_snapshot_path(), expected_output_directory("out", "src"));
}

TEST_F(TestRocprofilerComputeTool, RocprofilerConfigure_NamesThePcSamplesFile)
{
    m_input_parameters->set_output_path("out");
    m_input_parameters->set_pc_sampling_method("stochastic");
    const auto cfg = rocprofiler_configure(1, "", 1, &m_client_id);
    EXPECT_EQ(get_tool_data(cfg)->pc_sampling->samples_path(),
              expected_output_path("out", "_pc_samples.csv.gz"));
}

TEST_F(TestRocprofilerComputeTool, ToolInit_WithPcSampling_ConfiguresEveryVisibleGpuWithTheRequestedSetup)
{
    m_sdk_wrapper->set_available_agents({make_agent(10, ROCPROFILER_AGENT_TYPE_GPU, 2),
                                         make_agent(11, ROCPROFILER_AGENT_TYPE_CPU, 0),
                                         make_agent(12, ROCPROFILER_AGENT_TYPE_GPU, 3),
                                         make_hidden_gpu(13, 4)});
    m_input_parameters->set_pc_sampling_method("host_trap");
    m_input_parameters->set_pc_sampling_interval("512");
    const auto cfg = rocprofiler_configure(1, "", 1, &m_client_id);

    ASSERT_EQ(cfg->initialize(nullptr, cfg->tool_data), 0);

    auto services = m_sdk_wrapper->get_pc_sampling_service_info();
    std::sort(services.begin(),
              services.end(),
              [](const auto& left, const auto& right) { return left.agent < right.agent; });
    ASSERT_EQ(services.size(), 2);
    EXPECT_EQ(services[0].agent, 10);
    EXPECT_EQ(services[1].agent, 12);
    for (const auto& service : services)
    {
        EXPECT_EQ(service.method, ROCPROFILER_PC_SAMPLING_METHOD_HOST_TRAP);
        EXPECT_EQ(service.unit, ROCPROFILER_PC_SAMPLING_UNIT_TIME);
        EXPECT_EQ(service.interval, 512);
    }
}

TEST_F(TestRocprofilerComputeTool, ToolInit_OneGpuRefusesPcSampling_KeepsTheOther)
{
    m_sdk_wrapper->set_available_agents({make_agent(10, ROCPROFILER_AGENT_TYPE_GPU, 2),
                                         make_agent(12, ROCPROFILER_AGENT_TYPE_GPU, 3)});
    m_sdk_wrapper->set_pc_sampling_refusal(10, ROCPROFILER_STATUS_ERROR_NOT_AVAILABLE);
    m_input_parameters->set_pc_sampling_method("stochastic");
    m_input_parameters->set_pc_sampling_interval("1048576");
    const auto cfg = rocprofiler_configure(1, "", 1, &m_client_id);

    EXPECT_EQ(cfg->initialize(nullptr, cfg->tool_data), 0);

    const auto& services = m_sdk_wrapper->get_pc_sampling_service_info();
    EXPECT_TRUE(std::any_of(services.begin(),
                            services.end(),
                            [](const auto& service) { return service.agent == 12; }));
}

TEST_F(TestRocprofilerComputeTool, ToolInit_NoGpuAcceptsPcSampling_ExitsWithAnError)
{
    m_sdk_wrapper->set_available_agents({make_agent(10, ROCPROFILER_AGENT_TYPE_GPU, 2)});
    m_sdk_wrapper->set_pc_sampling_refusal(10, ROCPROFILER_STATUS_ERROR_INVALID_ARGUMENT);
    m_input_parameters->set_pc_sampling_method("stochastic");
    m_input_parameters->set_pc_sampling_interval("1000");
    const auto cfg = rocprofiler_configure(1, "", 1, &m_client_id);

    EXPECT_EXIT(cfg->initialize(nullptr, cfg->tool_data),
                ::testing::ExitedWithCode(EXIT_FAILURE),
                "No GPU accepts PC sampling");
}

TEST_F(TestRocprofilerComputeTool, ToolInit_OnlyAHiddenGpuWouldAcceptPcSampling_ExitsWithAnError)
{
    m_sdk_wrapper->set_available_agents(
        {make_agent(10, ROCPROFILER_AGENT_TYPE_GPU, 2), make_hidden_gpu(12, 3)});
    m_sdk_wrapper->set_pc_sampling_refusal(10, ROCPROFILER_STATUS_ERROR_NOT_AVAILABLE);
    m_input_parameters->set_pc_sampling_method("stochastic");
    m_input_parameters->set_pc_sampling_interval("1048576");
    const auto cfg = rocprofiler_configure(1, "", 1, &m_client_id);

    EXPECT_EXIT(cfg->initialize(nullptr, cfg->tool_data),
                ::testing::ExitedWithCode(EXIT_FAILURE),
                "No GPU accepts PC sampling");
}

TEST_F(TestRocprofilerComputeTool, CodeObjectWithoutMachineCode_KeepsTheKernelNameAndDoesNotThrow)
{
    m_sdk_wrapper->set_available_agents({make_agent(10, ROCPROFILER_AGENT_TYPE_GPU, 2)});
    m_input_parameters->set_pc_sampling_method("stochastic");
    m_input_parameters->set_pc_sampling_interval("1048576");
    const auto cfg = rocprofiler_configure(1, "", 1, &m_client_id);
    ASSERT_EQ(cfg->initialize(nullptr, cfg->tool_data), 0);
    const auto& services = m_sdk_wrapper->get_callback_tracing_service_info();
    const auto  service  = std::find_if(services.begin(),
                                        services.end(),
                                        [](const auto& candidate)
                                        {
                                          return candidate.kind ==
                                                 ROCPROFILER_CALLBACK_TRACING_CODE_OBJECT;
                                        });
    ASSERT_NE(service, services.end());

    rocprofiler_callback_tracing_code_object_load_data_t code_object{};
    code_object.code_object_id = 1;
    code_object.storage_type   = ROCPROFILER_CODE_OBJECT_STORAGE_TYPE_MEMORY;
    rocprofiler_callback_tracing_code_object_kernel_symbol_register_data_t symbol{};
    symbol.kernel_id      = 7;
    symbol.code_object_id = 1;
    symbol.kernel_name    = "transpose.kd";

    rocprofiler_user_data_t               user_data{};
    rocprofiler_callback_tracing_record_t record{};
    record.kind      = ROCPROFILER_CALLBACK_TRACING_CODE_OBJECT;
    record.phase     = ROCPROFILER_CALLBACK_PHASE_LOAD;
    record.operation = ROCPROFILER_CODE_OBJECT_LOAD;
    record.payload   = &code_object;
    EXPECT_NO_THROW(service->callback(record, &user_data, service->callback_args));
    record.operation = ROCPROFILER_CODE_OBJECT_DEVICE_KERNEL_SYMBOL_REGISTER;
    record.payload   = &symbol;
    EXPECT_NO_THROW(service->callback(record, &user_data, service->callback_args));

    EXPECT_EQ(get_tool_data(cfg)->kernel_symbols.at(7).kernel_name, "transpose");
}

TEST_F(TestRocprofilerComputeTool, ProvidedNoPcSamplingMethod_DoesNotEnablePcSampling)
{
    const auto cfg       = rocprofiler_configure(1, "", 1, &m_client_id);
    const auto tool_data = get_tool_data(cfg);
    EXPECT_FALSE(tool_data->pc_sampling->enabled());
}

TEST_F(TestRocprofilerComputeTool, ProvidedNoRequestedCounters_Throws)
{
    m_input_parameters->set_requested_counters("");
    EXPECT_NO_THROW(rocprofiler_configure(1, "", 1, &m_client_id));
}

TEST_F(TestRocprofilerComputeTool, ProvidedEmptyIterationMultiplexing_DoesntThrow)
{
    m_input_parameters->set_iteration_multiplexing("");
    EXPECT_NO_THROW(rocprofiler_configure(1, "", 1, &m_client_id));
}

TEST_F(TestRocprofilerComputeTool, ProvidedEmptyKernelFilterIncludeRegex_DoesntThrow)
{
    m_input_parameters->set_kernel_filter_include_regex("");
    EXPECT_NO_THROW(rocprofiler_configure(1, "", 1, &m_client_id));
}

TEST_F(TestRocprofilerComputeTool, ProvidedEmptyKernelFilterRange_DoesntThrow)
{
    m_input_parameters->set_kernel_filter_range("");
    EXPECT_NO_THROW(rocprofiler_configure(1, "", 1, &m_client_id));
}

TEST_F(TestRocprofilerComputeTool, ProvidedUnsetOutputPath_UsesDefault)
{
    m_input_parameters->unset_output_path();
    EXPECT_NO_THROW(rocprofiler_configure(1, "", 1, &m_client_id));
    const auto cfg       = rocprofiler_configure(1, "", 1, &m_client_id);
    const auto tool_data = get_tool_data(cfg);
    EXPECT_EQ(tool_data->output_filename,
              expected_output_path(EnvInputParameters::kDefaultOutputPath, kCountersSuffix).string());
}

TEST_F(TestRocprofilerComputeTool, ProvidedUnsetRequestedCounters_UsesDefault)
{
    m_input_parameters->unset_requested_counters();
    const auto cfg       = rocprofiler_configure(1, "", 1, &m_client_id);
    const auto tool_data = get_tool_data(cfg);
    EXPECT_EQ(tool_data->requested_counters, EnvInputParameters::kDefaultRequestedCounters);
}

TEST_F(TestRocprofilerComputeTool, ProvidedUnsetIterationMultiplexing_UsesDefault)
{
    m_input_parameters->unset_iteration_multiplexing();
    const auto cfg       = rocprofiler_configure(1, "", 1, &m_client_id);
    const auto tool_data = get_tool_data(cfg);
    EXPECT_FALSE(tool_data->iteration_multiplexing);
}

TEST_F(TestRocprofilerComputeTool, ProvidedUnsetKernelFilterIncludeRegex_UsesDefault)
{
    m_input_parameters->unset_kernel_filter_include_regex();
    const auto cfg       = rocprofiler_configure(1, "", 1, &m_client_id);
    const auto tool_data = get_tool_data(cfg);
    EXPECT_EQ(tool_data->kernel_filter_include_regex,
              EnvInputParameters::kDefaultKernelFilterIncludeRegex);
}

TEST_F(TestRocprofilerComputeTool, ProvidedUnsetKernelFilterRange_UsesDefault)
{
    m_input_parameters->unset_kernel_filter_range();
    const auto cfg       = rocprofiler_configure(1, "", 1, &m_client_id);
    const auto tool_data = get_tool_data(cfg);
    EXPECT_TRUE(EnvInputParameters::kDefaultKernelFilterRange.empty());
    EXPECT_TRUE(tool_data->kernel_filter_ranges.empty());
}

TEST_F(TestRocprofilerComputeTool, ProvidedNonEmptyOutputPath_ReturnsItExtended)
{
    m_input_parameters->set_output_path("out");
    const auto cfg       = rocprofiler_configure(1, "", 1, &m_client_id);
    const auto tool_data = get_tool_data(cfg);
    EXPECT_EQ(tool_data->output_filename, expected_output_path("out", kCountersSuffix).string());
}

TEST_F(TestRocprofilerComputeTool, ProvidedRequestedCounters_ReturnsIt)
{
    const auto cfg       = rocprofiler_configure(1, "", 1, &m_client_id);
    const auto tool_data = get_tool_data(cfg);
    EXPECT_EQ(tool_data->requested_counters, m_input_parameters->get_requested_counters());
}

TEST_F(TestRocprofilerComputeTool, ProvidedIncorrectIterationMultiplexing_ReturnsDisabled)
{
    m_input_parameters->set_iteration_multiplexing("incorrect");
    const auto cfg       = rocprofiler_configure(1, "", 1, &m_client_id);
    const auto tool_data = get_tool_data(cfg);
    EXPECT_FALSE(tool_data->iteration_multiplexing);
}

TEST_F(TestRocprofilerComputeTool, ProvidedEnabledIterationMultiplexing_SetsIt)
{
    m_input_parameters->set_iteration_multiplexing("1");
    const auto cfg       = rocprofiler_configure(1, "", 1, &m_client_id);
    const auto tool_data = get_tool_data(cfg);
    EXPECT_TRUE(tool_data->iteration_multiplexing);
}

TEST_F(TestRocprofilerComputeTool, ProvidedKernelFilterIncludeRegex_ReturnsIt)
{
    const auto cfg       = rocprofiler_configure(1, "", 1, &m_client_id);
    const auto tool_data = get_tool_data(cfg);
    EXPECT_EQ(tool_data->kernel_filter_include_regex,
              m_input_parameters->get_kernel_filter_include_regex());
}

TEST_F(TestRocprofilerComputeTool, ProvidedIncorrectKernelFilterRange_ReturnsEmpty)
{
    m_input_parameters->set_kernel_filter_range("invalid");
    const auto cfg       = rocprofiler_configure(1, "", 1, &m_client_id);
    const auto tool_data = get_tool_data(cfg);
    EXPECT_TRUE(tool_data->kernel_filter_ranges.empty());
}

TEST_F(TestRocprofilerComputeTool, ProvidedSingleRangeWithSquareBrackets_ReturnsRangeWithoutBrackets)
{
    m_input_parameters->set_kernel_filter_range("[4]");
    const auto cfg       = rocprofiler_configure(1, "", 1, &m_client_id);
    const auto tool_data = get_tool_data(cfg);
    EXPECT_EQ(tool_data->kernel_filter_ranges.size(), 1);
    EXPECT_EQ(tool_data->kernel_filter_ranges[0].first, 4);
    EXPECT_EQ(tool_data->kernel_filter_ranges[0].second, 4);
}

TEST_F(TestRocprofilerComputeTool, ProvidedSingleRangeWithoutSquareBrackets_ReturnsRange)
{
    m_input_parameters->set_kernel_filter_range("4");
    const auto cfg       = rocprofiler_configure(1, "", 1, &m_client_id);
    const auto tool_data = get_tool_data(cfg);
    EXPECT_EQ(tool_data->kernel_filter_ranges.size(), 1);
    EXPECT_EQ(tool_data->kernel_filter_ranges[0].first, 4);
    EXPECT_EQ(tool_data->kernel_filter_ranges[0].second, 4);
}

TEST_F(TestRocprofilerComputeTool, ProvidedMixOfRanges_ReturnsThem)
{
    m_input_parameters->set_kernel_filter_range("4, 10-11, 12-23, 5");
    const auto cfg       = rocprofiler_configure(1, "", 1, &m_client_id);
    const auto tool_data = get_tool_data(cfg);
    EXPECT_EQ(tool_data->kernel_filter_ranges.size(), 4);
    EXPECT_EQ(tool_data->kernel_filter_ranges[0].first, 4);
    EXPECT_EQ(tool_data->kernel_filter_ranges[0].second, 4);
    EXPECT_EQ(tool_data->kernel_filter_ranges[1].first, 10);
    EXPECT_EQ(tool_data->kernel_filter_ranges[1].second, 11);
    EXPECT_EQ(tool_data->kernel_filter_ranges[2].first, 12);
    EXPECT_EQ(tool_data->kernel_filter_ranges[2].second, 23);
    EXPECT_EQ(tool_data->kernel_filter_ranges[3].first, 5);
    EXPECT_EQ(tool_data->kernel_filter_ranges[3].second, 5);
}

TEST_F(TestRocprofilerComputeTool, DISABLED_ProvidedInvalidRangeWithEndSmallerStart_Throws)
{
    m_input_parameters->set_kernel_filter_range("10-5");
    EXPECT_THROW(rocprofiler_configure(1, "", 1, &m_client_id), std::runtime_error);
}

TEST_F(TestRocprofilerComputeTool, DISABLED_ProvidedIncompleteRange_Throws)
{
    m_input_parameters->set_kernel_filter_range("-5");
    EXPECT_THROW(rocprofiler_configure(1, "", 1, &m_client_id), std::runtime_error);
    m_input_parameters->set_kernel_filter_range("5-");
    EXPECT_THROW(rocprofiler_configure(1, "", 1, &m_client_id), std::runtime_error);
}

TEST_F(TestRocprofilerComputeTool, DISABLED_ProvidedIntersectingRanges_Throws)
{
    m_input_parameters->set_kernel_filter_range("2-5, 3-6");
    EXPECT_THROW(rocprofiler_configure(1, "", 1, &m_client_id), std::runtime_error);
}

TEST_F(TestRocprofilerComputeTool, OnToolInit_CreatesPostHsaAndPreHsaContexts)
{
    const auto cfg = rocprofiler_configure(1, "", 1, &m_client_id);
    cfg->initialize(nullptr, cfg->tool_data);
    EXPECT_EQ(m_sdk_wrapper->get_created_contexts().size(), 2u);
}

TEST_F(TestRocprofilerComputeTool, OnToolInit_ConfiguresDispatchCountingService)
{
    const auto cfg = rocprofiler_configure(1, "", 1, &m_client_id);
    ASSERT_EQ(cfg->initialize(nullptr, cfg->tool_data), 0);
    ASSERT_EQ(m_sdk_wrapper->get_dispatch_counting_service_info().size(), 1u);
    const auto& args = m_sdk_wrapper->get_dispatch_counting_service_info()[0];
    EXPECT_EQ(args.context, m_sdk_wrapper->get_created_contexts()[0]);
    EXPECT_TRUE(args.dispatch_callback != nullptr);
    EXPECT_TRUE(args.dispatch_callback_args != nullptr);
    EXPECT_TRUE(args.record_callback != nullptr);
    EXPECT_TRUE(args.record_callback_args != nullptr);
}

// In an attach, the SDK reports the loaded kernels only to contexts that already run.
TEST_F(TestRocprofilerComputeTool, OnToolInit_TracesCodeObjectsInTheContextItStarts)
{
    const auto cfg = rocprofiler_configure(1, "", 1, &m_client_id);
    ASSERT_EQ(cfg->initialize(nullptr, cfg->tool_data), 0);
    const auto& services     = m_sdk_wrapper->get_callback_tracing_service_info();
    const auto  code_objects = std::find_if(services.begin(),
                                            services.end(),
                                            [](const auto& service)
                                            {
                                               return service.kind ==
                                                      ROCPROFILER_CALLBACK_TRACING_CODE_OBJECT;
                                            });
    ASSERT_NE(code_objects, services.end());
    EXPECT_EQ(m_sdk_wrapper->get_started_contexts(), std::vector<uint64_t>{code_objects->context});
}

TEST_F(TestRocprofilerComputeTool, OnToolInit_ConfiguresKernelDispatchTracingForCompletions)
{
    const auto cfg = rocprofiler_configure(1, "", 1, &m_client_id);
    ASSERT_EQ(cfg->initialize(nullptr, cfg->tool_data), 0);
    const auto& services = m_sdk_wrapper->get_callback_tracing_service_info();
    const auto  dispatch = std::find_if(services.begin(),
                                        services.end(),
                                        [](const auto& service)
                                        {
                                           return service.kind ==
                                                  ROCPROFILER_CALLBACK_TRACING_KERNEL_DISPATCH;
                                        });
    ASSERT_NE(dispatch, services.end());
    EXPECT_EQ(dispatch->operations,
              std::vector<rocprofiler_tracing_operation_t>{ROCPROFILER_KERNEL_DISPATCH_COMPLETE});
    EXPECT_EQ(dispatch->callback_args, cfg->tool_data);
}

TEST_F(TestRocprofilerComputeTool, OnFiniEmptyCounterRecords_DoesntWriteCounters)
{
    const auto cfg = rocprofiler_configure(1, "", 1, &m_client_id);
    ASSERT_TRUE(test_knobs::replace_writer("counters", m_counters_writer));
    cfg->finalize(cfg->tool_data);
    EXPECT_EQ(m_counters_writer->get_write_counters_info().size(), 0);
}

TEST_F(TestRocprofilerComputeTool, OnFiniWithNonEmptyCounterRecords_WritesCounters)
{
    const auto cfg = rocprofiler_configure(1, "", 1, &m_client_id);
    ASSERT_TRUE(test_knobs::replace_writer("counters", m_counters_writer));
    const auto         tool_data  = get_tool_data(cfg);
    constexpr uint64_t counter_id = 20;
    constexpr uint64_t kernel_id  = 11;
    tool_data->counter_records.push_back(create_counter_record(counter_id, kernel_id));
    cfg->finalize(cfg->tool_data);
    EXPECT_EQ(m_counters_writer->get_write_counters_info().size(), 1);
    EXPECT_EQ(m_counters_writer->get_write_counters_info()[0].counter_ids, std::vector{counter_id});
}

TEST_F(TestRocprofilerComputeTool, OnFiniWithNonEmptyCountersAndKernelFiltering_WriteOnlyFilteredCounters)
{
    const auto cfg = rocprofiler_configure(1, "", 1, &m_client_id);
    ASSERT_TRUE(test_knobs::replace_writer("counters", m_counters_writer));
    const auto         tool_data  = get_tool_data(cfg);
    constexpr uint64_t counter_id = 20;
    constexpr uint64_t kernel_id0 = 11;
    constexpr uint64_t kernel_id1 = 22;
    tool_data->counter_records.push_back(create_counter_record(counter_id, kernel_id0));
    tool_data->counter_records.push_back(create_counter_record(counter_id, kernel_id1));
    tool_data->target_kernel_ids.insert(kernel_id0);
    cfg->finalize(cfg->tool_data);
    EXPECT_EQ(m_counters_writer->get_write_counters_info().size(), 1);
    EXPECT_EQ(m_counters_writer->get_write_counters_info()[0].counter_ids, std::vector{counter_id});
    EXPECT_EQ(m_counters_writer->get_write_counters_info()[0].kernel_id, std::vector{kernel_id0});
}

// Counter intent is declared in tool_init so the SDK queue-interposition gate
// sees it before HSA loads. The HSA-touching start_context must stay deferred
// to the intercept callback (regression guard for the fork deadlock when the
// tool is preloaded into non-GPU processes).
TEST_F(TestRocprofilerComputeTool, ToolInit_ConfiguresCountingServiceButStartsOnlyThePreHsaContext)
{
    const auto cfg = rocprofiler_configure(1, "", 1, &m_client_id);
    ASSERT_EQ(cfg->initialize(nullptr, cfg->tool_data), 0);
    EXPECT_EQ(m_sdk_wrapper->get_dispatch_counting_service_info().size(), 1u);
    EXPECT_EQ(m_sdk_wrapper->get_started_contexts(),
              std::vector<uint64_t>{m_sdk_wrapper->get_created_contexts()[1]});
}

// Without requested counters there is nothing to collect, so tool_init must not
// configure the counting service.
TEST_F(TestRocprofilerComputeTool, ToolInit_WithoutRequestedCounters_DoesNotConfigureCountingService)
{
    m_input_parameters->set_requested_counters("");
    const auto cfg = rocprofiler_configure(1, "", 1, &m_client_id);
    ASSERT_EQ(cfg->initialize(nullptr, cfg->tool_data), 0);
    EXPECT_TRUE(m_sdk_wrapper->get_dispatch_counting_service_info().empty());
    EXPECT_EQ(m_sdk_wrapper->get_started_contexts(),
              std::vector<uint64_t>{m_sdk_wrapper->get_created_contexts()[1]});
}

TEST_F(TestRocprofilerComputeTool, ToolInit_WithoutRequestedCounters_StillTracesKernelDispatches)
{
    m_input_parameters->set_requested_counters("");
    const auto cfg = rocprofiler_configure(1, "", 1, &m_client_id);
    ASSERT_EQ(cfg->initialize(nullptr, cfg->tool_data), 0);
    const auto& services = m_sdk_wrapper->get_callback_tracing_service_info();
    EXPECT_TRUE(std::any_of(services.begin(),
                            services.end(),
                            [](const auto& service)
                            { return service.kind == ROCPROFILER_CALLBACK_TRACING_KERNEL_DISPATCH; }));
}

TEST_F(TestRocprofilerComputeTool, ToolInit_WithMlApiTrace_TracesRoctxRangesBeforeHsaLoads)
{
    m_input_parameters->set_ml_api_trace("1");
    const auto cfg = rocprofiler_configure(1, "", 1, &m_client_id);
    ASSERT_EQ(cfg->initialize(nullptr, cfg->tool_data), 0);
    const auto& services = m_sdk_wrapper->get_callback_tracing_service_info();
    const auto  markers  = std::find_if(services.begin(),
                                        services.end(),
                                        [](const auto& service)
                                        {
                                          return service.kind ==
                                                 ROCPROFILER_CALLBACK_TRACING_MARKER_CORE_RANGE_API;
                                        });
    ASSERT_NE(markers, services.end());
    EXPECT_EQ(markers->operations,
              (std::vector<rocprofiler_tracing_operation_t>{
                  ROCPROFILER_MARKER_CORE_RANGE_API_ID_roctxMarkA,
                  ROCPROFILER_MARKER_CORE_RANGE_API_ID_roctxThreadRangeA,
                  ROCPROFILER_MARKER_CORE_RANGE_API_ID_roctxProcessRangeA}));
    EXPECT_EQ(markers->callback_args, cfg->tool_data);
    EXPECT_EQ(markers->context, m_sdk_wrapper->get_created_contexts()[1]);
    EXPECT_EQ(m_sdk_wrapper->get_started_contexts(),
              std::vector<uint64_t>{m_sdk_wrapper->get_created_contexts()[1]});
}

TEST_F(TestRocprofilerComputeTool, ToolInit_WithoutMlApiTrace_DoesNotTraceMarkers)
{
    const auto cfg = rocprofiler_configure(1, "", 1, &m_client_id);
    ASSERT_EQ(cfg->initialize(nullptr, cfg->tool_data), 0);
    const auto& services = m_sdk_wrapper->get_callback_tracing_service_info();
    EXPECT_TRUE(
        std::none_of(services.begin(),
                     services.end(),
                     [](const auto& service)
                     { return service.kind == ROCPROFILER_CALLBACK_TRACING_MARKER_CORE_RANGE_API; }));
}

TEST_F(TestRocprofilerComputeTool, RocprofilerConfigure_NamesTheMarkersFile)
{
    m_input_parameters->set_output_path("out");
    const auto cfg = rocprofiler_configure(1, "", 1, &m_client_id);
    EXPECT_EQ(get_tool_data(cfg)->markers_filename,
              expected_output_path("out", "_markers.csv.gz").string());
}

TEST_F(TestRocprofilerComputeTool, RocprofilerConfigure_RegistersHsaInterceptCallback)
{
    const auto cfg = rocprofiler_configure(1, "", 1, &m_client_id);
    ASSERT_EQ(m_sdk_wrapper->get_hsa_intercept_registration_info().size(), 1u);
    EXPECT_NE(m_sdk_wrapper->get_hsa_intercept_registration_info()[0].callback, nullptr);
    EXPECT_EQ(m_sdk_wrapper->get_hsa_intercept_registration_info()[0].user_data, cfg->tool_data);
}

TEST_F(TestRocprofilerComputeTool, HsaInterceptCallback_StartsContext)
{
    const auto cfg = rocprofiler_configure(1, "", 1, &m_client_id);
    ASSERT_EQ(cfg->initialize(nullptr, cfg->tool_data), 0);
    ASSERT_EQ(m_sdk_wrapper->get_hsa_intercept_registration_info().size(), 1u);
    const auto reg = m_sdk_wrapper->get_hsa_intercept_registration_info()[0];
    reg.callback(ROCPROFILER_HSA_TABLE, 0, 0, nullptr, 0, reg.user_data);
    const auto& created = m_sdk_wrapper->get_created_contexts();
    compare_counter_config_ids({created[1], created[0]}, m_sdk_wrapper->get_started_contexts());
}

// The SDK may fire the HSA intercept callback more than once. Context start
// must run exactly once per process.
TEST_F(TestRocprofilerComputeTool, HsaInterceptCallback_IsIdempotent)
{
    const auto cfg = rocprofiler_configure(1, "", 1, &m_client_id);
    ASSERT_EQ(cfg->initialize(nullptr, cfg->tool_data), 0);
    ASSERT_EQ(m_sdk_wrapper->get_hsa_intercept_registration_info().size(), 1u);
    const auto reg = m_sdk_wrapper->get_hsa_intercept_registration_info()[0];
    reg.callback(ROCPROFILER_HSA_TABLE, 0, 0, nullptr, 0, reg.user_data);
    reg.callback(ROCPROFILER_HSA_TABLE, 0, 0, nullptr, 0, reg.user_data);
    EXPECT_EQ(m_sdk_wrapper->get_started_contexts().size(), 2u);
}

// If HSA loads after tool_fini has run, the callback must not start a context
// or dereference the freed tool_data pointer it captured at registration time.
TEST_F(TestRocprofilerComputeTool, HsaInterceptCallback_AfterToolFini_IsNoOp)
{
    const auto cfg = rocprofiler_configure(1, "", 1, &m_client_id);
    ASSERT_EQ(cfg->initialize(nullptr, cfg->tool_data), 0);
    ASSERT_EQ(m_sdk_wrapper->get_hsa_intercept_registration_info().size(), 1u);
    cfg->finalize(cfg->tool_data);
    const auto reg = m_sdk_wrapper->get_hsa_intercept_registration_info()[0];
    reg.callback(ROCPROFILER_HSA_TABLE, 0, 0, nullptr, 0, reg.user_data);
    EXPECT_EQ(m_sdk_wrapper->get_started_contexts(),
              std::vector<uint64_t>{m_sdk_wrapper->get_created_contexts()[1]});
}

TEST_F(TestRocprofilerComputeTool, RocprofilerConfigure_NamesTheAgentsFile)
{
    m_input_parameters->set_output_path("out");
    const auto cfg = rocprofiler_configure(1, "", 1, &m_client_id);
    EXPECT_EQ(get_tool_data(cfg)->agents_filename,
              expected_output_path("out", "_agents.csv.gz").string());
}

TEST_F(TestRocprofilerComputeTool, ToolInit_DoesNotQueryAgents)
{
    m_sdk_wrapper->set_available_agents({make_agent(4000, ROCPROFILER_AGENT_TYPE_GPU, 2)});
    const auto cfg = rocprofiler_configure(1, "", 1, &m_client_id);
    ASSERT_EQ(cfg->initialize(nullptr, cfg->tool_data), 0);
    EXPECT_TRUE(get_tool_data(cfg)->agents.empty());
}

TEST_F(TestRocprofilerComputeTool, HsaInterceptCallback_RecordsOnlyGpuAgents)
{
    m_sdk_wrapper->set_available_agents({make_agent(4000, ROCPROFILER_AGENT_TYPE_CPU, 0),
                                         make_agent(4002, ROCPROFILER_AGENT_TYPE_GPU, 2),
                                         make_agent(4003, ROCPROFILER_AGENT_TYPE_GPU, 3)});
    const auto cfg = rocprofiler_configure(1, "", 1, &m_client_id);
    ASSERT_EQ(cfg->initialize(nullptr, cfg->tool_data), 0);
    const auto reg = m_sdk_wrapper->get_hsa_intercept_registration_info()[0];
    reg.callback(ROCPROFILER_HSA_TABLE, 0, 0, nullptr, 0, reg.user_data);

    const auto& agents = get_tool_data(cfg)->agents;
    ASSERT_EQ(agents.size(), 2u);
    EXPECT_EQ(agents.at(4002).node_id, 2u);
    EXPECT_EQ(agents.at(4002).name, "gfx942");
    EXPECT_EQ(agents.at(4003).node_id, 3u);
}

TEST_F(TestRocprofilerComputeTool, HsaInterceptCallback_AgentQueryFails_StillStartsContext)
{
    m_sdk_wrapper->set_query_available_agents_fails(true);
    const auto cfg = rocprofiler_configure(1, "", 1, &m_client_id);
    ASSERT_EQ(cfg->initialize(nullptr, cfg->tool_data), 0);
    const auto reg = m_sdk_wrapper->get_hsa_intercept_registration_info()[0];
    reg.callback(ROCPROFILER_HSA_TABLE, 0, 0, nullptr, 0, reg.user_data);

    EXPECT_TRUE(get_tool_data(cfg)->agents.empty());
    EXPECT_EQ(m_sdk_wrapper->get_started_contexts().size(), 2u);
}

TEST_F(TestRocprofilerComputeTool, PcSamplingWithoutCounters_InitializesDispatchTracing)
{
    m_sdk_wrapper->set_available_agents({make_agent(10, ROCPROFILER_AGENT_TYPE_GPU, 2)});
    m_input_parameters->set_requested_counters("");
    m_input_parameters->set_pc_sampling_method("stochastic");
    const auto cfg = rocprofiler_configure(1, "", 1, &m_client_id);
    ASSERT_EQ(cfg->initialize(nullptr, cfg->tool_data), 0);
    EXPECT_TRUE(get_tool_data(cfg)->pc_sampling->enabled());
    const auto& services = m_sdk_wrapper->get_callback_tracing_service_info();
    ASSERT_EQ(services.size(), 2);
    EXPECT_EQ(services[0].kind, ROCPROFILER_CALLBACK_TRACING_CODE_OBJECT);
    EXPECT_EQ(services[1].kind, ROCPROFILER_CALLBACK_TRACING_KERNEL_DISPATCH);
    EXPECT_EQ(services[1].operations,
              std::vector<rocprofiler_tracing_operation_t>{ROCPROFILER_KERNEL_DISPATCH_COMPLETE});
}

//////////////////////////////////////////////////////////////////////////
/// TestRocprofilerComputeTool
void TestRocprofilerComputeTool::SetUp()
{
    m_input_parameters = std::make_shared<MockInputParameters>();
    m_sdk_wrapper      = std::make_shared<MockSdkWrapper>();
    m_counters_writer  = std::make_shared<MockCountersWriter>();

    test_knobs::set_input_parameters(m_input_parameters);
    test_knobs::set_sdk_wrapper(m_sdk_wrapper);
}

void TestRocprofilerComputeTool::TearDown()
{
    test_knobs::reset_cfg();
}

tool_data_t* TestRocprofilerComputeTool::get_tool_data(const rocprofiler_tool_configure_result_t* cfg)
{
    return (static_cast<std::unique_ptr<tool_data_t>*>(cfg->tool_data))->get();
}

void TestRocprofilerComputeTool::compare_counter_config_ids(const std::vector<uint64_t>& expected,
                                                            const std::vector<uint64_t>& actual)
{
    EXPECT_EQ(expected.size(), actual.size());
    for (size_t i = 0; i < expected.size(); ++i)
    {
        EXPECT_EQ(expected[i], actual[i]) << "Counter config ID at index " << i << " does not match";
    }
}

counter_info_record_t TestRocprofilerComputeTool::create_counter_record(uint64_t counter_id,
                                                                        uint64_t kernel_id)
{
    counter_info_record_t record = {};
    record.counter_id            = counter_id;
    record.kernel_id             = kernel_id;
    return record;
}
