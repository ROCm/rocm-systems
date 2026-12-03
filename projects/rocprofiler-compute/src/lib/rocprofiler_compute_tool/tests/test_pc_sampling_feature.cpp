// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier:  MIT
#include "test_pc_sampling_feature.h"

#include <unistd.h>

#include <filesystem>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

using namespace rocprofiler_compute_tool;

namespace
{
std::filesystem::path test_directory()
{
    return std::filesystem::temp_directory_path() /
           ("pc_sampling_feature_test_" + std::to_string(::getpid()));
}

rocprofiler_pc_sampling_record_stochastic_v0_t make_stochastic_record(uint64_t code_object_offset)
{
    rocprofiler_pc_sampling_record_stochastic_v0_t record{};
    record.dispatch_id           = 9;
    record.pc.code_object_id     = 3;
    record.pc.code_object_offset = code_object_offset;
    return record;
}

rocprofiler_record_header_t make_header(uint32_t category, uint32_t kind, void* payload)
{
    rocprofiler_record_header_t header{};
    header.category = category;
    header.kind     = kind;
    header.payload  = payload;
    return header;
}

void deliver_to_feature(rocprofiler_context_id_t /*context_id*/,
                        rocprofiler_buffer_id_t /*buffer_id*/,
                        rocprofiler_record_header_t** headers,
                        size_t                        num_headers,
                        void*                         feature,
                        uint64_t /*drop_count*/)
{
    static_cast<pc_sampling_feature_t*>(feature)->on_buffer_records(headers, num_headers);
}

std::unordered_map<uint64_t, agent_record_t> two_gpus()
{
    return {{41, agent_record_t{2, "gfx950", ""}}, {42, agent_record_t{3, "gfx950", ""}}};
}
}  // namespace

void TestPcSamplingFeature::SetUp()
{
    m_sdk_wrapper = std::make_shared<MockSdkWrapper>();
    m_collector   = std::make_shared<MockPcSamplingCollector>();
    m_snapshotter = std::make_shared<MockSourceSnapshotter>();
    m_writer      = std::make_shared<MockCodeObjectWriter>();

    m_settings.mode                  = PcSamplingMode::Stochastic;
    m_settings.interval              = 1048576;
    m_settings.code_object_info_path = "code_obj_info.json";
    m_settings.source_snapshot_path  = "src";
}

pc_sampling_feature_t TestPcSamplingFeature::create_feature()
{
    return pc_sampling_feature_t{m_settings, m_sdk_wrapper, m_collector, m_snapshotter, m_writer};
}

TEST_F(TestPcSamplingFeature, OnCodeObjectLoad_ForwardsToCollector)
{
    auto feature = create_feature();

    rocprofiler_callback_tracing_code_object_load_data_t payload = {};
    feature.on_code_object_load(payload);

    EXPECT_EQ(m_collector->load_count, 1);
}

TEST_F(TestPcSamplingFeature, Write_WritesCollectorAndSnapshotsCollectorSourcePaths)
{
    const std::set<std::filesystem::path> source_paths = {
        "/tmp/project/header.h",
        "kernel.cpp",
    };
    m_collector->set_source_paths(source_paths);
    m_collector->set_has_code_objects(true);
    auto feature = create_feature();

    feature.write(m_tool_data);

    EXPECT_EQ(m_collector->finalize_count, 1);
    const auto& flush_calls = m_writer->get_flush_calls();
    ASSERT_EQ(flush_calls.size(), 1);
    EXPECT_EQ(flush_calls[0], m_settings.code_object_info_path);

    const auto& snapshot_calls = m_snapshotter->get_snapshot_calls();
    ASSERT_EQ(snapshot_calls.size(), 1);
    EXPECT_EQ(snapshot_calls[0].source_paths, source_paths);
    EXPECT_EQ(snapshot_calls[0].destination_root, m_settings.source_snapshot_path);
}

TEST_F(TestPcSamplingFeature, Write_WithNoCodeObjects_DoesNotWriteFileOrSnapshotSources)
{
    auto feature = create_feature();

    feature.write(m_tool_data);

    EXPECT_EQ(m_collector->finalize_count, 1);
    EXPECT_TRUE(m_writer->get_flush_calls().empty());
    EXPECT_TRUE(m_snapshotter->get_snapshot_calls().empty());
}

TEST_F(TestPcSamplingFeature, DispatchRecords_FinalizesUniqueSymbolKeysRegardlessOfSelection)
{
    m_tool_data.kernel_symbols[7].code_object_id = 1;
    m_tool_data.kernel_symbols[7].mangled_name   = "_Z3fooi";
    m_tool_data.kernel_symbols[8].code_object_id = 2;
    m_tool_data.kernel_symbols[8].mangled_name   = "_Z3barv";
    m_tool_data.target_kernel_ids.insert(7);
    for (const auto kernel_id : {7, 8, 7})
    {
        dispatch_record_t dispatch = {};
        dispatch.kernel_id         = kernel_id;
        m_tool_data.dispatch_records.push_back(dispatch);
    }
    auto feature = create_feature();

    feature.write(m_tool_data);

    const std::set<std::pair<uint64_t, std::string>> expected = {{1, "_Z3fooi"}, {2, "_Z3barv"}};
    EXPECT_EQ(m_collector->last_dispatched_symbols, expected);
}

TEST_F(TestPcSamplingFeature, DispatchWithoutSymbolRecord_Throws)
{
    dispatch_record_t dispatch = {};
    dispatch.kernel_id         = 7;
    m_tool_data.dispatch_records.push_back(dispatch);
    auto feature = create_feature();

    EXPECT_THROW(feature.write(m_tool_data), std::runtime_error);
    EXPECT_EQ(m_collector->finalize_count, 0);
}

TEST_F(TestPcSamplingFeature, Configure_RequestsStochasticSamplingInCyclesOnEveryGpu)
{
    auto feature = create_feature();

    EXPECT_EQ(feature.configure(rocprofiler_context_id_t{5}, two_gpus(), deliver_to_feature, &feature), 2);

    const auto& buffers = m_sdk_wrapper->get_create_buffer_info();
    ASSERT_EQ(buffers.size(), 1);
    EXPECT_EQ(buffers[0].policy, ROCPROFILER_BUFFER_POLICY_LOSSLESS);
    const auto& services = m_sdk_wrapper->get_pc_sampling_service_info();
    ASSERT_EQ(services.size(), 2);
    for (const auto& service : services)
    {
        EXPECT_EQ(service.context, 5);
        EXPECT_EQ(service.method, ROCPROFILER_PC_SAMPLING_METHOD_STOCHASTIC);
        EXPECT_EQ(service.unit, ROCPROFILER_PC_SAMPLING_UNIT_CYCLES);
        EXPECT_EQ(service.interval, 1048576);
        EXPECT_EQ(service.buffer, buffers[0].buffer);
    }
}

TEST_F(TestPcSamplingFeature, RefusedGpu_IsNotCounted)
{
    m_sdk_wrapper->set_pc_sampling_refusal(42, ROCPROFILER_STATUS_ERROR_NOT_AVAILABLE);
    auto feature = create_feature();

    EXPECT_EQ(feature.configure(rocprofiler_context_id_t{5}, two_gpus(), deliver_to_feature, &feature), 1);
}

TEST_F(TestPcSamplingFeature, SamplesDeliveredOnFlush_AreWrittenToTheSamplesFile)
{
    const auto directory = test_directory();
    std::filesystem::remove_all(directory);
    ASSERT_TRUE(std::filesystem::create_directories(directory));
    m_settings.samples_path = directory / "1234_pc_samples.csv.gz";
    auto feature            = create_feature();
    ASSERT_EQ(feature.configure(rocprofiler_context_id_t{5}, two_gpus(), deliver_to_feature, &feature), 2);

    auto record = make_stochastic_record(0x40);
    auto header = make_header(ROCPROFILER_BUFFER_CATEGORY_PC_SAMPLING,
                              ROCPROFILER_PC_SAMPLING_RECORD_STOCHASTIC_V0_SAMPLE,
                              &record);
    m_sdk_wrapper->set_records_delivered_on_flush({&header});

    feature.write(m_tool_data);

    EXPECT_EQ(m_sdk_wrapper->get_flushed_buffers().size(), 1);
    EXPECT_TRUE(std::filesystem::exists(m_settings.samples_path));

    std::filesystem::remove_all(directory);
}

TEST_F(TestPcSamplingFeature, InvalidAndOtherRecords_WriteNoSamplesFile)
{
    const auto directory = test_directory();
    std::filesystem::remove_all(directory);
    ASSERT_TRUE(std::filesystem::create_directories(directory));
    m_settings.samples_path = directory / "1234_pc_samples.csv.gz";
    auto feature            = create_feature();

    auto                                     sample = make_stochastic_record(0x40);
    rocprofiler_pc_sampling_record_invalid_t invalid{};
    auto                                     headers = std::vector<rocprofiler_record_header_t>{
        make_header(ROCPROFILER_BUFFER_CATEGORY_PC_SAMPLING,
                    ROCPROFILER_PC_SAMPLING_RECORD_INVALID_SAMPLE,
                    &invalid),
        make_header(ROCPROFILER_BUFFER_CATEGORY_TRACING,
                    ROCPROFILER_PC_SAMPLING_RECORD_STOCHASTIC_V0_SAMPLE,
                    &sample)};
    std::vector<rocprofiler_record_header_t*> header_pointers;
    for (auto& header : headers)
        header_pointers.push_back(&header);

    feature.on_buffer_records(header_pointers.data(), header_pointers.size());
    feature.write(m_tool_data);

    EXPECT_FALSE(std::filesystem::exists(m_settings.samples_path));

    std::filesystem::remove_all(directory);
}

TEST(TestPcSamplingSettings, Interval_ParsesOnlyAWholeNumber)
{
    EXPECT_EQ(parse_pc_sampling_interval("1048576"), 1048576);
    EXPECT_EQ(parse_pc_sampling_interval("512us"), 0);
    EXPECT_EQ(parse_pc_sampling_interval(""), 0);
}
