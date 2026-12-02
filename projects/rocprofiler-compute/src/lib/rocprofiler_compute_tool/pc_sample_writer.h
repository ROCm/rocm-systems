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

/// One PC sample. Host trap sampling measures only the fields up to exec_mask.
struct pc_sample_record_t
{
    uint64_t dispatch_id    = 0;
    uint64_t code_object_id = 0;
    /// The PC minus the load base of its code object.
    uint64_t code_object_offset = 0;
    uint64_t exec_mask          = 0;
    uint32_t wave_count         = 0;
    uint8_t  wave_issued        = 0;
    uint8_t  inst_type          = 0;
    uint8_t  stall_reason       = 0;
    bool     stochastic         = false;
};

/// Artifact suffix of the PC samples CSV, gzip container included.
inline constexpr std::string_view kPcSamplesFileSuffix = "_pc_samples.csv.gz";

/// Formats the PC samples CSV; separate from the file for testing. Instruction
/// types and stall reasons are written as SDK enum names.
bool format_pc_samples_csv(const std::vector<pc_sample_record_t>& samples,
                           SdkWrapper&                            sdk_wrapper,
                           const csv::Sink&                       sink);

/// Writes one row per sample to path, and no file without samples.
void write_pc_samples_csv(const std::filesystem::path&           path,
                          const std::vector<pc_sample_record_t>& samples,
                          SdkWrapper&                            sdk_wrapper);

}  // namespace rocprofiler_compute_tool
