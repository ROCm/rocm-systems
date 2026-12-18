// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier:  MIT
#pragma once
#include "csv/csv.h"
#include "sdk_wrapper.h"

#include <cstdint>
#include <filesystem>
#include <string_view>
#include <vector>

namespace rocprofiler_compute_tool
{

/// One PC sample. Host trap samples leave the fields after exec_mask unset.
struct pc_sample_record_t
{
    uint64_t dispatch_id    = 0;
    uint64_t code_object_id = 0;
    /// Offset of the PC from the load address of its code object.
    uint64_t code_object_offset = 0;
    uint64_t exec_mask          = 0;
    uint32_t wave_count         = 0;
    uint8_t  wave_issued        = 0;
    uint8_t  inst_type          = 0;
    /// Why the sampled wave did not issue, and which execution pipelines of its SIMD issued or
    /// stalled.
    rocprofiler_pc_sampling_snapshot_v0_t snapshot{};
    bool                                  stochastic = false;
};

/// File name suffix of the PC samples CSV.
inline constexpr std::string_view kPcSamplesFileSuffix = "_pc_samples.csv.gz";

/// Formats the PC samples CSV. Instruction types and stall reasons are
/// written as SDK enum names.
bool format_pc_samples_csv(const std::vector<pc_sample_record_t>& samples,
                           SdkWrapper&                            sdk_wrapper,
                           const csv::Sink&                       sink);

/// Writes one CSV line per sample. Writes no file when there are no samples.
void write_pc_samples_csv(const std::filesystem::path&           path,
                          const std::vector<pc_sample_record_t>& samples,
                          SdkWrapper&                            sdk_wrapper);

}  // namespace rocprofiler_compute_tool
