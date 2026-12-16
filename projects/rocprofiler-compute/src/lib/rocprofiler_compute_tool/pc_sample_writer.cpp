// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier:  MIT
#include "pc_sample_writer.h"

#include "compression/gzip_output_stream.h"

#include <iostream>
#include <ostream>

namespace rocprofiler_compute_tool
{
namespace
{
constexpr std::string_view kHeader =
    "dispatch_id,code_object_id,code_object_offset,exec_mask,"
    "wave_issued,inst_type,stall_reason,wave_count,"
    "arb_state_issue_valu,arb_state_issue_matrix,arb_state_issue_lds,arb_state_issue_scalar,"
    "arb_state_issue_vmem_tex,arb_state_issue_flat,arb_state_issue_misc,"
    "arb_state_stall_valu,arb_state_stall_matrix,arb_state_stall_lds,arb_state_stall_scalar,"
    "arb_state_stall_vmem_tex,arb_state_stall_flat,arb_state_stall_misc\n";

// A host trap sample has values only in the columns up to exec_mask.
constexpr std::string_view kHostTrapEmptyCells = ",,,,,,,,,,,,,,,,,,";

// The filename advertises gzip, so the writer must actually produce it.
static_assert(kPcSamplesFileSuffix.size() >= compression::kGzipSuffix.size() &&
                  kPcSamplesFileSuffix.substr(kPcSamplesFileSuffix.size() -
                                              compression::kGzipSuffix.size()) == compression::kGzipSuffix,
              "kPcSamplesFileSuffix must end in the gzip suffix");

void write_row(std::ostream& out, const pc_sample_record_t& sample, SdkWrapper& sdk_wrapper)
{
    out << sample.dispatch_id << ',' << sample.code_object_id << ',' << sample.code_object_offset
        << ',' << sample.exec_mask;
    if (!sample.stochastic)
    {
        out << kHostTrapEmptyCells;
        return;
    }

    const auto& snapshot = sample.snapshot;
    const auto inst_type = static_cast<rocprofiler_pc_sampling_instruction_type_t>(sample.inst_type);
    const auto stall_reason = static_cast<rocprofiler_pc_sampling_instruction_not_issued_reason_t>(
        snapshot.reason_not_issued);
    out << ',' << static_cast<unsigned>(sample.wave_issued) << ','
        << sdk_wrapper.pc_sampling_instruction_type_name(inst_type) << ','
        << sdk_wrapper.pc_sampling_not_issued_reason_name(stall_reason) << ',' << sample.wave_count
        << ',' << snapshot.arb_state_issue_valu << ',' << snapshot.arb_state_issue_matrix << ','
        << snapshot.arb_state_issue_lds << ',' << snapshot.arb_state_issue_scalar << ','
        << snapshot.arb_state_issue_vmem_tex << ',' << snapshot.arb_state_issue_flat << ','
        << snapshot.arb_state_issue_misc << ',' << snapshot.arb_state_stall_valu << ','
        << snapshot.arb_state_stall_matrix << ',' << snapshot.arb_state_stall_lds << ','
        << snapshot.arb_state_stall_scalar << ',' << snapshot.arb_state_stall_vmem_tex << ','
        << snapshot.arb_state_stall_flat << ',' << snapshot.arb_state_stall_misc;
}
}  // namespace

bool format_pc_samples_csv(const std::vector<pc_sample_record_t>& samples,
                           SdkWrapper&                            sdk_wrapper,
                           const csv::Sink&                       sink)
{
    return csv::format(
        kHeader,
        samples,
        [&sdk_wrapper](std::ostream& out, const pc_sample_record_t& sample)
        { write_row(out, sample, sdk_wrapper); },
        sink);
}

void write_pc_samples_csv(const std::filesystem::path&           path,
                          const std::vector<pc_sample_record_t>& samples,
                          SdkWrapper&                            sdk_wrapper)
{
    if (samples.empty() || path.empty())
        return;

    compression::GzipFileOutputStream stream(path.string());
    if (!stream.is_open())
    {
        std::cerr << "Failed to open output file: " << path << std::endl;
        return;
    }

    const auto wrote = format_pc_samples_csv(samples,
                                             sdk_wrapper,
                                             [&stream](std::string_view text)
                                             { return stream.write(text); });

    if (!stream.close() || !wrote)
    {
        std::cerr << "Failed to write output file: " << path << std::endl;
        return;
    }

    std::clog << "[rocprofiler-compute] PC samples have been written to: " << path.string() << std::endl;
}

}  // namespace rocprofiler_compute_tool
