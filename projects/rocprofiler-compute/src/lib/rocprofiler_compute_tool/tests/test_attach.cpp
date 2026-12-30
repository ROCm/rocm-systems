// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier:  MIT
#include "test_attach.h"

#if __has_include(<rocprofiler-sdk/experimental/registration.h>)

#    include <gmock/gmock.h>
#    include <unistd.h>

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

TEST_F(TestAttach, AttachThenDetach_WritesTheSessionOnce)
{
    load_tool();
    ASSERT_EQ(attach(), 0);
    record_dispatch(1);
    detach();

    const auto& sessions = m_writer->get_sessions();
    ASSERT_EQ(sessions.size(), 1u);
    EXPECT_EQ(sessions[0].output_filename, counters_file("first"));
    EXPECT_EQ(sessions[0].dispatch_ids, std::vector<uint64_t>{1});
}

TEST_F(TestAttach, ExitAfterDetach_WritesNothingMore)
{
    load_tool();
    ASSERT_EQ(attach(), 0);
    record_dispatch(1);
    detach();
    exit_application();

    EXPECT_EQ(m_writer->get_sessions().size(), 1u);
}

TEST_F(TestAttach, ExitWhileAttached_WritesTheSession)
{
    load_tool();
    ASSERT_EQ(attach(), 0);
    record_dispatch(1);
    exit_application();

    const auto& sessions = m_writer->get_sessions();
    ASSERT_EQ(sessions.size(), 1u);
    EXPECT_EQ(sessions[0].dispatch_ids, std::vector<uint64_t>{1});
}

TEST_F(TestAttach, DetachWithoutAttach_LeavesTheOutputForTheExit)
{
    m_environment->erase("ROCPROF_ATTACH_PID");
    load_tool();
    record_dispatch(1);

    m_attach_cfg->tool_detach(m_attach_cfg->tool_data);
    EXPECT_TRUE(m_writer->get_sessions().empty());

    exit_application();
    const auto& sessions = m_writer->get_sessions();
    ASSERT_EQ(sessions.size(), 1u);
    EXPECT_EQ(sessions[0].dispatch_ids, std::vector<uint64_t>{1});
}

TEST_F(TestAttach, FirstAttach_KeepsRecordsMadeBeforeIt)
{
    load_tool();
    record_dispatch(1);
    ASSERT_EQ(attach(), 0);
    record_dispatch(2);
    detach();

    const auto& sessions = m_writer->get_sessions();
    ASSERT_EQ(sessions.size(), 1u);
    EXPECT_EQ(sessions[0].dispatch_ids, (std::vector<uint64_t>{1, 2}));
}

TEST_F(TestAttach, FirstAttach_DoesNotStartRunningContextsAgain)
{
    load_tool();
    const auto started_on_load = m_sdk_wrapper->get_started_contexts();
    ASSERT_EQ(attach(), 0);

    EXPECT_EQ(m_sdk_wrapper->get_started_contexts(), started_on_load);
}

TEST_F(TestAttach, Reattach_StartsTheStoppedContextsAgain)
{
    load_tool();
    ASSERT_EQ(attach(), 0);
    detach();
    ASSERT_EQ(attach(), 0);

    for (const auto context : m_sdk_wrapper->get_created_contexts())
        EXPECT_TRUE(m_sdk_wrapper->is_context_active(rocprofiler_context_id_t{context}));
}

TEST_F(TestAttach, Reattach_WritesOnlyItsOwnRecordsToTheNewPath)
{
    load_tool();
    ASSERT_EQ(attach(), 0);
    record_dispatch(1);
    detach();

    set_environment("ROCPROF_OUTPUT_PATH", "second");
    ASSERT_EQ(attach(), 0);
    record_dispatch(2);
    detach();
    exit_application();

    const auto& sessions = m_writer->get_sessions();
    ASSERT_EQ(sessions.size(), 2u);
    EXPECT_EQ(sessions[0].output_filename, counters_file("first"));
    EXPECT_EQ(sessions[1].output_filename, counters_file("second"));
    EXPECT_EQ(sessions[1].counter_dispatch_ids, std::vector<uint64_t>{2});
    EXPECT_EQ(sessions[1].dispatch_ids, std::vector<uint64_t>{2});
    EXPECT_EQ(sessions[1].marker_messages, std::vector<std::string>{"range 2"});
}

TEST_F(TestAttach, Reattach_MovesEveryOutputFile)
{
    m_sdk_wrapper->set_available_agents({make_gpu()});
    set_environment("ROCPROF_PC_SAMPLING_METHOD", "stochastic");
    load_tool();
    ASSERT_EQ(attach(), 0);
    detach();

    set_environment("ROCPROF_OUTPUT_PATH", "second");
    ASSERT_EQ(attach(), 0);

    const auto& data = tool_data();
    EXPECT_EQ(data.output_filename, counters_file("second"));
    EXPECT_EQ(data.dispatch_filename, session_file("second", "_dispatch.csv.gz"));
    EXPECT_EQ(data.kernel_symbols_filename, session_file("second", "_kernel_symbols.csv.gz"));
    EXPECT_EQ(data.agents_filename, session_file("second", "_agents.csv.gz"));
    EXPECT_EQ(data.markers_filename, session_file("second", "_markers.csv.gz"));
    EXPECT_EQ(data.pc_sampling->samples_path(), session_file("second", "_pc_samples.csv.gz"));
    EXPECT_EQ(data.pc_sampling->code_object_info_path(), session_file("second", "_code_obj_info.json"));
    EXPECT_EQ(data.pc_sampling->source_snapshot_path(), std::filesystem::path{"second"} / "src");
}

TEST_F(TestAttach, ReattachWithDispatchRange_CountsDispatchesFromOneAgain)
{
    set_environment("ROCPROF_KERNEL_FILTER_RANGE", "[1]");
    m_sdk_wrapper->set_available_counters({"SQ_WAVES", "GRBM_COUNT"});
    load_tool();
    ASSERT_EQ(attach(), 0);
    EXPECT_TRUE(dispatch_collects_counters(7));
    EXPECT_FALSE(dispatch_collects_counters(7));
    detach();

    ASSERT_EQ(attach(), 0);
    EXPECT_TRUE(dispatch_collects_counters(7));
}

TEST_F(TestAttach, SameCountersInAnotherOrder_AreAccepted)
{
    set_environment("ROCPROF_COUNTERS", "pmc: SQ_WAVES GRBM_COUNT, pmc: SQ_CYCLES TA_BUSY");
    load_tool();
    ASSERT_EQ(attach(), 0);
    detach();

    set_environment("ROCPROF_COUNTERS", "pmc: TA_BUSY SQ_CYCLES, pmc: GRBM_COUNT SQ_WAVES");
    EXPECT_EQ(attach(), 0);
}

TEST_F(TestAttach, ExitAfterRefusedReattach_WritesNothingMore)
{
    load_tool();
    ASSERT_EQ(attach(), 0);
    detach();

    set_environment("ROCPROF_COUNTERS", "pmc: SQ_CYCLES");
    ASSERT_NE(attach(), 0);
    exit_application();

    EXPECT_EQ(m_writer->get_sessions().size(), 1u);
}

TEST_F(TestAttach, NoGpuForPcSampling_FailsTheAttachWithoutExiting)
{
    m_sdk_wrapper->set_available_agents({make_gpu()});
    m_sdk_wrapper->set_pc_sampling_refusal(kGpuHandle, ROCPROFILER_STATUS_ERROR_NOT_AVAILABLE);
    set_environment("ROCPROF_PC_SAMPLING_METHOD", "stochastic");

    ::testing::internal::CaptureStderr();
    load_tool();
    const auto errors = ::testing::internal::GetCapturedStderr();
    EXPECT_THAT(errors, ::testing::HasSubstr("No GPU accepts PC sampling"));

    EXPECT_NE(attach(), 0);
    record_dispatch(1);
    exit_application();
    EXPECT_TRUE(m_writer->get_sessions().empty());
}

TEST_F(TestAttach, SetupFails_FailsTheFirstAttachWithoutThrowing)
{
    m_sdk_wrapper->set_start_context_fails(true);
    EXPECT_NO_THROW(load_tool());
    EXPECT_NE(attach(), 0);
}

TEST_F(TestAttach, ContextStartFails_FailsTheAttachWithoutThrowing)
{
    load_tool();
    ASSERT_EQ(attach(), 0);
    detach();

    m_sdk_wrapper->set_start_context_fails(true);
    int status = 0;
    EXPECT_NO_THROW(status = attach());
    EXPECT_NE(status, 0);
}

TEST_P(TestAttachRefusal, ChangedSetting_IsRefusedUntilTheOriginalIsBack)
{
    load_tool();
    ASSERT_EQ(attach(), 0);
    detach();
    const auto original = *m_environment;

    set_environment(GetParam().variable, GetParam().value);
    set_environment("ROCPROF_OUTPUT_PATH", "refused");
    EXPECT_NE(attach(), 0);
    EXPECT_EQ(tool_data().output_filename, counters_file("first"));
    for (const auto context : m_sdk_wrapper->get_created_contexts())
        EXPECT_FALSE(m_sdk_wrapper->is_context_active(rocprofiler_context_id_t{context}));

    *m_environment = original;
    set_environment("ROCPROF_OUTPUT_PATH", "third");
    ASSERT_EQ(attach(), 0);
    record_dispatch(3);
    detach();

    const auto& sessions = m_writer->get_sessions();
    ASSERT_EQ(sessions.size(), 2u);
    EXPECT_EQ(sessions[1].output_filename, counters_file("third"));
    EXPECT_EQ(sessions[1].dispatch_ids, std::vector<uint64_t>{3});
}

INSTANTIATE_TEST_SUITE_P(
    Settings,
    TestAttachRefusal,
    ::testing::Values(
        changed_setting_t{"OtherCounters", "ROCPROF_COUNTERS", "pmc: SQ_CYCLES"},
        changed_setting_t{"OtherKernelRegex", "ROCPROF_KERNEL_FILTER_INCLUDE_REGEX", "gemm"},
        changed_setting_t{"DroppedKernelRegex", "ROCPROF_KERNEL_FILTER_INCLUDE_REGEX", ""},
        changed_setting_t{"OtherDispatchRange", "ROCPROF_KERNEL_FILTER_RANGE", "[2-3]"},
        changed_setting_t{"OtherPcSamplingMethod", "ROCPROF_PC_SAMPLING_METHOD", "host_trap"},
        changed_setting_t{"OtherPcSamplingInterval", "ROCPROF_PC_SAMPLING_INTERVAL", "512"}),
    [](const auto& info) { return std::string{info.param.test_name}; });

//////////////////////////////////////////////////////////////////////////
/// TestAttach
void TestAttach::SetUp()
{
    m_environment = std::make_shared<FakeEnvironCache::values_t>(
        FakeEnvironCache::values_t{{"ROCPROF_ATTACH_PID", "1234"},
                                   {"ROCPROF_OUTPUT_PATH", "first"},
                                   {"ROCPROF_COUNTERS", "pmc: SQ_WAVES GRBM_COUNT"}});
    m_sdk_wrapper = std::make_shared<MockSdkWrapper>();
    m_writer      = std::make_shared<RecordingOutputWriter>("counters");
    test_knobs::set_sdk_wrapper(m_sdk_wrapper);
}

void TestAttach::TearDown()
{
    test_knobs::reset_cfg();
}

void TestAttach::set_environment(const std::string& name, const std::string& value)
{
    (*m_environment)[name] = value;
}

void TestAttach::load_tool()
{
    const auto take_snapshot = [environment = m_environment]
    {
        return std::make_shared<FakeEnvironCache>(*environment);
    };
    test_knobs::set_input_parameters(std::make_shared<EnvInputParameters>(take_snapshot(), take_snapshot));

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

tool_data_t& TestAttach::tool_data()
{
    return *static_cast<std::unique_ptr<tool_data_t>*>(m_cfg->tool_data)->get();
}

std::string TestAttach::session_file(std::string_view output_path, std::string_view suffix)
{
    const auto filename = std::to_string(getpid()) + std::string{suffix};
    return (std::filesystem::path{std::string{output_path}} / filename).string();
}

std::string TestAttach::counters_file(std::string_view output_path)
{
    return session_file(output_path, "_native_counter_collection.csv.gz");
}

//////////////////////////////////////////////////////////////////////////
/// TestAttachRefusal
void TestAttachRefusal::SetUp()
{
    TestAttach::SetUp();
    m_sdk_wrapper->set_available_agents({make_gpu()});
    set_environment("ROCPROF_KERNEL_FILTER_INCLUDE_REGEX", "conv");
    set_environment("ROCPROF_KERNEL_FILTER_RANGE", "[1-4]");
    set_environment("ROCPROF_PC_SAMPLING_METHOD", "stochastic");
    set_environment("ROCPROF_PC_SAMPLING_INTERVAL", "1048576");
}

#endif
