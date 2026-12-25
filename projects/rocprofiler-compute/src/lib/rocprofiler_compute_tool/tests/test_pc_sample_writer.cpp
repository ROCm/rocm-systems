// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier:  MIT
#include "test_pc_sample_writer.h"

#include <unistd.h>

#include <filesystem>
#include <iterator>
#include <string>
#include <string_view>

using namespace rocprofiler_compute_tool;

namespace
{
constexpr const char* kHeader =
    "dispatch_id,code_object_id,code_object_offset,exec_mask,"
    "wave_issued,inst_type,stall_reason,wave_count,"
    "arb_state_issue_valu,arb_state_issue_matrix,arb_state_issue_lds,arb_state_issue_scalar,"
    "arb_state_issue_vmem_tex,arb_state_issue_flat,arb_state_issue_misc,"
    "arb_state_stall_valu,arb_state_stall_matrix,arb_state_stall_lds,arb_state_stall_scalar,"
    "arb_state_stall_vmem_tex,arb_state_stall_flat,arb_state_stall_misc\n";

std::filesystem::path test_directory()
{
    return std::filesystem::temp_directory_path() /
           ("pc_sample_writer_test_" + std::to_string(::getpid()));
}

pc_sample_record_t make_host_trap_sample()
{
    pc_sample_record_t sample{};
    sample.dispatch_id        = 7;
    sample.code_object_id     = 2;
    sample.code_object_offset = 0x1a30;
    sample.exec_mask          = 0xffffffffffffffff;
    return sample;
}

pc_sample_record_t make_stochastic_sample(rocprofiler_pc_sampling_instruction_not_issued_reason_t stall_reason)
{
    auto sample                       = make_host_trap_sample();
    sample.stochastic                 = true;
    sample.wave_issued                = 0;
    sample.inst_type                  = ROCPROFILER_PC_SAMPLING_INSTRUCTION_TYPE_VALU;
    sample.snapshot.reason_not_issued = stall_reason;
    sample.wave_count                 = 12;
    return sample;
}
}  // namespace

std::string TestPcSampleWriter::format()
{
    std::string csv;
    EXPECT_TRUE(format_pc_samples_csv(m_samples,
                                      m_sdk_wrapper,
                                      [&csv](std::string_view batch)
                                      {
                                          csv.append(batch);
                                          return true;
                                      }));
    return csv;
}

TEST_F(TestPcSampleWriter, HostTrapSample_LeavesTheStochasticColumnsEmpty)
{
    m_samples = {make_host_trap_sample()};

    EXPECT_EQ(format(), std::string{kHeader} + "7,2,6704,18446744073709551615,,,,,,,,,,,,,,,,,,\n");
}

TEST_F(TestPcSampleWriter, StochasticSample_WritesTheSdkEnumNames)
{
    m_sdk_wrapper.set_instruction_type_name(ROCPROFILER_PC_SAMPLING_INSTRUCTION_TYPE_VALU, "TYPE_VALU");
    m_sdk_wrapper.set_not_issued_reason_name(ROCPROFILER_PC_SAMPLING_INSTRUCTION_NOT_ISSUED_REASON_WAITCNT,
                                             "REASON_WAITCNT");
    m_samples = {make_stochastic_sample(ROCPROFILER_PC_SAMPLING_INSTRUCTION_NOT_ISSUED_REASON_WAITCNT)};

    EXPECT_EQ(format(),
              std::string{kHeader} + "7,2,6704,18446744073709551615,0,TYPE_VALU,REASON_WAITCNT,12,"
                                     "0,0,0,0,0,0,0,0,0,0,0,0,0,0\n");
}

TEST_F(TestPcSampleWriter, StochasticSample_WritesTheIssueAndStallBitsOfEachPipeline)
{
    m_sdk_wrapper.set_instruction_type_name(ROCPROFILER_PC_SAMPLING_INSTRUCTION_TYPE_VALU, "TYPE_VALU");
    m_sdk_wrapper.set_not_issued_reason_name(ROCPROFILER_PC_SAMPLING_INSTRUCTION_NOT_ISSUED_REASON_WAITCNT,
                                             "REASON_WAITCNT");
    auto sample = make_stochastic_sample(ROCPROFILER_PC_SAMPLING_INSTRUCTION_NOT_ISSUED_REASON_WAITCNT);
    sample.snapshot.arb_state_issue_valu     = 1;
    sample.snapshot.arb_state_issue_lds      = 1;
    sample.snapshot.arb_state_issue_vmem_tex = 1;
    sample.snapshot.arb_state_issue_misc     = 1;
    sample.snapshot.arb_state_stall_lds      = 1;
    sample.snapshot.arb_state_stall_misc     = 1;
    m_samples                                = {sample};

    EXPECT_EQ(format(),
              std::string{kHeader} + "7,2,6704,18446744073709551615,0,TYPE_VALU,REASON_WAITCNT,12,"
                                     "1,0,1,0,1,0,1,0,0,1,0,0,0,1\n");
}

TEST_F(TestPcSampleWriter, UnknownStallReason_LeavesItsColumnEmpty)
{
    m_sdk_wrapper.set_instruction_type_name(ROCPROFILER_PC_SAMPLING_INSTRUCTION_TYPE_VALU, "TYPE_VALU");
    m_samples = {make_stochastic_sample(ROCPROFILER_PC_SAMPLING_INSTRUCTION_NOT_ISSUED_REASON_LAST)};

    EXPECT_EQ(format(),
              std::string{kHeader} + "7,2,6704,18446744073709551615,0,TYPE_VALU,,12,"
                                     "0,0,0,0,0,0,0,0,0,0,0,0,0,0\n");
}

TEST_F(TestPcSampleWriter, NoSamples_WritesNoFile)
{
    const auto directory = test_directory();
    std::filesystem::remove_all(directory);
    ASSERT_TRUE(std::filesystem::create_directories(directory));

    write_pc_samples_csv(directory / "1234_pc_samples.csv.gz", m_samples, m_sdk_wrapper);

    EXPECT_EQ(std::distance(std::filesystem::directory_iterator{directory},
                            std::filesystem::directory_iterator{}),
              0);

    std::filesystem::remove_all(directory);
}

TEST_F(TestPcSampleWriter, Samples_AreWrittenToTheSamplesFile)
{
    const auto directory = test_directory();
    std::filesystem::remove_all(directory);
    ASSERT_TRUE(std::filesystem::create_directories(directory));
    const auto path = directory / "1234_pc_samples.csv.gz";
    m_samples       = {make_host_trap_sample()};

    write_pc_samples_csv(path, m_samples, m_sdk_wrapper);

    EXPECT_TRUE(std::filesystem::exists(path));

    std::filesystem::remove_all(directory);
}
