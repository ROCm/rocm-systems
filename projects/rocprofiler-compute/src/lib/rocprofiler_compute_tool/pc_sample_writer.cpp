// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier:  MIT
#include "pc_sample_writer.h"

#include "compression/gzip_output_stream.h"

#include <algorithm>
#include <array>
#include <iostream>
#include <iterator>
#include <ostream>
#include <string>
#include <string_view>

namespace rocprofiler_compute_tool
{
namespace
{
constexpr std::string_view kLeadingColumns =
    "dispatch_id,code_object_id,code_object_offset,exec_mask";

using write_value_t = void (*)(std::ostream&, const pc_sample_record_t&, SdkWrapper&);

struct stochastic_column_t
{
    std::string_view name;
    write_value_t    write_value;
};

// Host trap samples have no values in these columns.
constexpr std::array<stochastic_column_t, 18> kStochasticColumns{{
    {"wave_issued",
     [](std::ostream& out, const pc_sample_record_t& sample, SdkWrapper&)
     { out << static_cast<unsigned>(sample.wave_issued); }},
    {"inst_type",
     [](std::ostream& out, const pc_sample_record_t& sample, SdkWrapper& sdk_wrapper)
     {
         out << sdk_wrapper.pc_sampling_instruction_type_name(
             static_cast<rocprofiler_pc_sampling_instruction_type_t>(sample.inst_type));
     }},
    {"stall_reason",
     [](std::ostream& out, const pc_sample_record_t& sample, SdkWrapper& sdk_wrapper)
     {
         out << sdk_wrapper.pc_sampling_not_issued_reason_name(
             static_cast<rocprofiler_pc_sampling_instruction_not_issued_reason_t>(
                 sample.snapshot.reason_not_issued));
     }},
    {"wave_count",
     [](std::ostream& out, const pc_sample_record_t& sample, SdkWrapper&)
     { out << sample.wave_count; }},
    {"arb_state_issue_valu",
     [](std::ostream& out, const pc_sample_record_t& sample, SdkWrapper&)
     { out << sample.snapshot.arb_state_issue_valu; }},
    {"arb_state_issue_matrix",
     [](std::ostream& out, const pc_sample_record_t& sample, SdkWrapper&)
     { out << sample.snapshot.arb_state_issue_matrix; }},
    {"arb_state_issue_lds",
     [](std::ostream& out, const pc_sample_record_t& sample, SdkWrapper&)
     { out << sample.snapshot.arb_state_issue_lds; }},
    {"arb_state_issue_scalar",
     [](std::ostream& out, const pc_sample_record_t& sample, SdkWrapper&)
     { out << sample.snapshot.arb_state_issue_scalar; }},
    {"arb_state_issue_vmem_tex",
     [](std::ostream& out, const pc_sample_record_t& sample, SdkWrapper&)
     { out << sample.snapshot.arb_state_issue_vmem_tex; }},
    {"arb_state_issue_flat",
     [](std::ostream& out, const pc_sample_record_t& sample, SdkWrapper&)
     { out << sample.snapshot.arb_state_issue_flat; }},
    {"arb_state_issue_misc",
     [](std::ostream& out, const pc_sample_record_t& sample, SdkWrapper&)
     { out << sample.snapshot.arb_state_issue_misc; }},
    {"arb_state_stall_valu",
     [](std::ostream& out, const pc_sample_record_t& sample, SdkWrapper&)
     { out << sample.snapshot.arb_state_stall_valu; }},
    {"arb_state_stall_matrix",
     [](std::ostream& out, const pc_sample_record_t& sample, SdkWrapper&)
     { out << sample.snapshot.arb_state_stall_matrix; }},
    {"arb_state_stall_lds",
     [](std::ostream& out, const pc_sample_record_t& sample, SdkWrapper&)
     { out << sample.snapshot.arb_state_stall_lds; }},
    {"arb_state_stall_scalar",
     [](std::ostream& out, const pc_sample_record_t& sample, SdkWrapper&)
     { out << sample.snapshot.arb_state_stall_scalar; }},
    {"arb_state_stall_vmem_tex",
     [](std::ostream& out, const pc_sample_record_t& sample, SdkWrapper&)
     { out << sample.snapshot.arb_state_stall_vmem_tex; }},
    {"arb_state_stall_flat",
     [](std::ostream& out, const pc_sample_record_t& sample, SdkWrapper&)
     { out << sample.snapshot.arb_state_stall_flat; }},
    {"arb_state_stall_misc",
     [](std::ostream& out, const pc_sample_record_t& sample, SdkWrapper&)
     { out << sample.snapshot.arb_state_stall_misc; }},
}};

static_assert(!kStochasticColumns.back().name.empty(), "kStochasticColumns has too few entries");

const std::string& header()
{
    static const std::string text = []
    {
        std::string line{kLeadingColumns};
        for (const auto& column : kStochasticColumns)
        {
            line += ',';
            line += column.name;
        }
        line += '\n';
        return line;
    }();
    return text;
}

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
        std::fill_n(std::ostream_iterator<char>(out), kStochasticColumns.size(), ',');
        return;
    }

    for (const auto& column : kStochasticColumns)
    {
        out << ',';
        column.write_value(out, sample, sdk_wrapper);
    }
}
}  // namespace

bool format_pc_samples_csv(const std::vector<pc_sample_record_t>& samples,
                           SdkWrapper&                            sdk_wrapper,
                           const csv::Sink&                       sink)
{
    return csv::format(
        header(),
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
