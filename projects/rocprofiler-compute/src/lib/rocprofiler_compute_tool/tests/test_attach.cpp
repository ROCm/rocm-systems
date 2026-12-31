// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier:  MIT
#include "test_attach.h"

#if __has_include(<rocprofiler-sdk/experimental/registration.h>)

#    include <gmock/gmock.h>
#    include <unistd.h>

#    include <algorithm>
#    include <filesystem>
#    include <vector>

using namespace rocprofiler_compute_tool;

namespace
{
constexpr uint64_t kGpuHandle = 10;

rocprofiler_agent_t make_gpu()
{
    rocprofiler_agent_t agent{};
    agent.id.handle              = kGpuHandle;
    agent.type                   = ROCPROFILER_AGENT_TYPE_GPU;
    agent.name                   = "gfx942";
    agent.product_name           = "AMD Instinct MI300X";
    agent.runtime_visibility.hsa = 1;
    return agent;
}
}  // namespace

TEST_F(TestAttach, AttachThenDetach_WritesTheDataOnce)
{
    load_tool();
    ASSERT_EQ(attach(), 0);
    record_dispatch(1);
    detach();
    exit_application();

    const auto& outputs = m_writer->get_outputs();
    ASSERT_EQ(outputs.size(), 1u);
    EXPECT_EQ(outputs[0].filename, counters_file("first"));
    EXPECT_EQ(outputs[0].dispatch_ids, std::vector<uint64_t>{1});
}

TEST_F(TestAttach, ExitWhileAttached_WritesTheData)
{
    load_tool();
    ASSERT_EQ(attach(), 0);
    record_dispatch(1);
    exit_application();

    const auto& outputs = m_writer->get_outputs();
    ASSERT_EQ(outputs.size(), 1u);
    EXPECT_EQ(outputs[0].dispatch_ids, std::vector<uint64_t>{1});
}

TEST_F(TestAttach, EachAttach_StartsAllContexts)
{
    load_tool();
    ASSERT_EQ(attach(), 0);
    EXPECT_TRUE(all_contexts_active());
    detach();

    ASSERT_EQ(attach(), 0);
    EXPECT_TRUE(all_contexts_active());
}

TEST_F(TestAttach, Reattach_WritesOnlyItsOwnDataToTheNewFolder)
{
    load_tool();
    ASSERT_EQ(attach(), 0);
    record_dispatch(1);
    detach();

    m_input_parameters->set_output_path("second");
    ASSERT_EQ(attach(), 0);
    record_dispatch(2);
    detach();

    const auto& outputs = m_writer->get_outputs();
    ASSERT_EQ(outputs.size(), 2u);
    EXPECT_EQ(outputs[1].filename, counters_file("second"));
    EXPECT_EQ(outputs[1].counter_dispatch_ids, std::vector<uint64_t>{2});
    EXPECT_EQ(outputs[1].dispatch_ids, std::vector<uint64_t>{2});
    EXPECT_EQ(outputs[1].marker_messages, std::vector<std::string>{"range 2"});
}

TEST_F(TestAttach, Reattach_MovesEveryOutputFile)
{
    m_sdk_wrapper->set_available_agents({make_gpu()});
    m_input_parameters->set_pc_sampling_method("stochastic");
    load_tool();
    ASSERT_EQ(attach(), 0);
    detach();

    m_input_parameters->set_output_path("second");
    ASSERT_EQ(attach(), 0);

    const auto& data = tool_data();
    EXPECT_EQ(data.output_filename, counters_file("second"));
    EXPECT_EQ(data.dispatch_filename, output_file("second", "_dispatch.csv.gz"));
    EXPECT_EQ(data.kernel_symbols_filename, output_file("second", "_kernel_symbols.csv.gz"));
    EXPECT_EQ(data.agents_filename, output_file("second", "_agents.csv.gz"));
    EXPECT_EQ(data.markers_filename, output_file("second", "_markers.csv.gz"));
    EXPECT_EQ(data.pc_sampling->samples_path(), output_file("second", "_pc_samples.csv.gz"));
    EXPECT_EQ(data.pc_sampling->code_object_info_path(), output_file("second", "_code_obj_info.json"));
    EXPECT_EQ(data.pc_sampling->source_snapshot_path(), std::filesystem::path{"second"} / "src");
}

TEST_F(TestAttach, Reattach_UsesTheNewCountersAndKernelFilters)
{
    constexpr uint64_t kConv = 7;
    constexpr uint64_t kGemm = 8;
    m_sdk_wrapper->set_available_counters({"SQ_WAVES", "SQ_CYCLES"});
    m_input_parameters->set_requested_counters("pmc: SQ_WAVES");
    m_input_parameters->set_kernel_filter_include_regex("conv");
    load_tool();
    tool_data().kernel_symbols[kConv].kernel_short_name = "conv";
    tool_data().kernel_symbols[kGemm].kernel_short_name = "gemm";
    ASSERT_EQ(attach(), 0);
    EXPECT_TRUE(dispatch_collects_counters(kConv));
    EXPECT_FALSE(dispatch_collects_counters(kGemm));
    detach();

    m_input_parameters->set_requested_counters("pmc: SQ_CYCLES");
    m_input_parameters->set_kernel_filter_include_regex("gemm");
    ASSERT_EQ(attach(), 0);
    EXPECT_FALSE(dispatch_collects_counters(kConv));
    EXPECT_TRUE(dispatch_collects_counters(kGemm));
    EXPECT_EQ(m_sdk_wrapper->get_create_counter_config_info().back().counter_names,
              std::vector<std::string>{"SQ_CYCLES"});
}

TEST_F(TestAttach, ReattachWithDispatchRange_CountsDispatchesFromOneAgain)
{
    m_input_parameters->set_kernel_filter_range("[1]");
    m_sdk_wrapper->set_available_counters({"SQ_WAVES"});
    load_tool();
    ASSERT_EQ(attach(), 0);
    EXPECT_TRUE(dispatch_collects_counters(7));
    EXPECT_FALSE(dispatch_collects_counters(7));
    detach();

    ASSERT_EQ(attach(), 0);
    EXPECT_TRUE(dispatch_collects_counters(7));
}

TEST_F(TestAttach, ReattachWithOtherPcSamplingSettings_IsRefusedUntilTheOldOnesAreBack)
{
    m_sdk_wrapper->set_available_agents({make_gpu()});
    m_input_parameters->set_pc_sampling_method("stochastic");
    load_tool();
    ASSERT_EQ(attach(), 0);
    detach();

    m_input_parameters->set_pc_sampling_method("host_trap");
    EXPECT_NE(attach(), 0);
    EXPECT_FALSE(all_contexts_active());

    m_input_parameters->set_pc_sampling_method("stochastic");
    EXPECT_EQ(attach(), 0);
}

TEST_F(TestAttach, NoGpuForPcSampling_FailsTheAttachWithoutExiting)
{
    m_sdk_wrapper->set_available_agents({make_gpu()});
    m_sdk_wrapper->set_pc_sampling_refusal(kGpuHandle, ROCPROFILER_STATUS_ERROR_NOT_AVAILABLE);
    m_input_parameters->set_pc_sampling_method("stochastic");

    ::testing::internal::CaptureStderr();
    load_tool();
    const auto errors = ::testing::internal::GetCapturedStderr();
    EXPECT_THAT(errors, ::testing::HasSubstr("No GPU accepts PC sampling"));

    EXPECT_NE(attach(), 0);
    exit_application();
    EXPECT_TRUE(m_writer->get_outputs().empty());
}

TEST_F(TestAttach, SetupFails_FailsTheAttachWithoutThrowing)
{
    m_sdk_wrapper->set_start_context_fails(true);
    EXPECT_NO_THROW(load_tool());
    EXPECT_NE(attach(), 0);
}

TEST_F(TestAttach, ContextStartFails_FailsTheAttachWithoutThrowing)
{
    load_tool();
    m_sdk_wrapper->set_start_context_fails(true);
    int status = 0;
    EXPECT_NO_THROW(status = attach());
    EXPECT_NE(status, 0);
}

//////////////////////////////////////////////////////////////////////////
/// TestAttach
void TestAttach::SetUp()
{
    m_input_parameters = std::make_shared<MockInputParameters>();
    m_input_parameters->set_attach_pid("1234");
    m_input_parameters->set_output_path("first");
    m_input_parameters->set_requested_counters("pmc: SQ_WAVES");
    m_input_parameters->unset_iteration_multiplexing();
    m_input_parameters->unset_kernel_filter_include_regex();
    m_input_parameters->unset_kernel_filter_range();
    m_sdk_wrapper = std::make_shared<MockSdkWrapper>();
    m_writer      = std::make_shared<RecordingOutputWriter>("counters");
    test_knobs::set_input_parameters(m_input_parameters);
    test_knobs::set_sdk_wrapper(m_sdk_wrapper);
}

void TestAttach::TearDown()
{
    test_knobs::reset_cfg();
}

void TestAttach::load_tool()
{
    m_cfg        = rocprofiler_configure(1, "", 1, &m_client_id);
    m_attach_cfg = rocprofiler_configure_attach(1, "", 1, &m_client_id);

    // The other writers are replaced as well, so that no test writes a file.
    test_knobs::replace_writer("counters", m_writer);
    for (const auto* name : {"dispatch", "kernel_symbols", "agents", "markers", "pc_sampling"})
        test_knobs::replace_writer(name, std::make_shared<RecordingOutputWriter>(name));

    EXPECT_EQ(m_cfg->initialize(nullptr, m_cfg->tool_data), 0);
    const auto hsa = m_sdk_wrapper->get_hsa_intercept_registration_info().at(0);
    hsa.callback(ROCPROFILER_HSA_TABLE, 0, 0, nullptr, 0, hsa.user_data);
}

int TestAttach::attach()
{
    std::vector<rocprofiler_context_id_t> contexts;
    for (const auto context : m_sdk_wrapper->get_created_contexts())
        contexts.push_back(rocprofiler_context_id_t{context});

    return m_attach_cfg->tool_attach(nullptr, contexts.data(), contexts.size(), m_attach_cfg->tool_data);
}

void TestAttach::detach()
{
    m_sdk_wrapper->stop_all_contexts();
    m_attach_cfg->tool_detach(m_attach_cfg->tool_data);
}

void TestAttach::exit_application()
{
    m_cfg->finalize(m_cfg->tool_data);
}

void TestAttach::record_dispatch(uint64_t dispatch_id)
{
    counter_info_record_t counter{};
    counter.dispatch_id = dispatch_id;
    dispatch_record_t dispatch{};
    dispatch.dispatch_id = dispatch_id;
    marker_record_t marker{};
    marker.message = "range " + std::to_string(dispatch_id);

    tool_data().counter_records.push_back(counter);
    tool_data().dispatch_records.push_back(dispatch);
    tool_data().marker_records.push_back(marker);
}

bool TestAttach::dispatch_collects_counters(uint64_t kernel_id)
{
    const auto& service  = m_sdk_wrapper->get_dispatch_counting_service_info().at(0);
    const auto  callback = reinterpret_cast<rocprofiler_dispatch_counting_service_cb_t>(
        service.dispatch_callback);

    rocprofiler_dispatch_counting_service_data_t dispatch_data{};
    dispatch_data.dispatch_info.kernel_id = kernel_id;

    constexpr uint64_t              kNoConfig = ~uint64_t{0};
    rocprofiler_counter_config_id_t config{kNoConfig};
    callback(dispatch_data, &config, nullptr, service.dispatch_callback_args);
    return config.handle != kNoConfig;
}

bool TestAttach::all_contexts_active()
{
    const auto& contexts = m_sdk_wrapper->get_created_contexts();
    return std::all_of(contexts.begin(),
                       contexts.end(),
                       [this](const auto context)
                       {
                           return m_sdk_wrapper->is_context_active(rocprofiler_context_id_t{context});
                       });
}

tool_data_t& TestAttach::tool_data()
{
    return *static_cast<std::unique_ptr<tool_data_t>*>(m_cfg->tool_data)->get();
}

std::string TestAttach::output_file(std::string_view output_path, std::string_view suffix)
{
    const auto filename = std::to_string(getpid()) + std::string{suffix};
    return (std::filesystem::path{std::string{output_path}} / filename).string();
}

std::string TestAttach::counters_file(std::string_view output_path)
{
    return output_file(output_path, "_native_counter_collection.csv.gz");
}

#endif
