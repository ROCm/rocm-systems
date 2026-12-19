// SPDX-License-Identifier: MIT
#pragma once

#include <rocprofiler-sdk/callback_tracing.h>

#include <cstdint>
#include <optional>
#include <set>
#include <string>

namespace rocprofiler::tool::att_markers
{
struct CaptureOptions
{
    std::string       directory;
    uint64_t          shader_engine_mask;
    uint64_t          buffer_bytes;  // Total GPU trace buffer size per agent.
    std::set<int64_t> gpu_indices;
};

bool
start(const CaptureOptions& options);
void
code_object_load(const rocprofiler_callback_tracing_code_object_load_data_t& data);
// Completed raw trace bytes across all shader engines, or nullopt on capture failure.
std::optional<uint64_t>
finish();
}  // namespace rocprofiler::tool::att_markers
