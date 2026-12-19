// SPDX-License-Identifier: MIT
#pragma once

#include <rocprof_trace_decoder/trace_decoder_types.h>
#include <cstddef>
#include <cstdint>
#include <string>

namespace rocprofiler::tool::att_markers
{
struct ExportSink
{
    virtual ~ExportSink()                                                        = default;
    virtual void marker(uint64_t                                         agent,
                        uint64_t                                         se,
                        size_t                                           segment,
                        int64_t                                          ns,
                        const rocprofiler_thread_trace_decoder_marker_t& record) = 0;
    virtual void counter(uint64_t agent, const std::string& name, uint64_t ns, int64_t value) = 0;
};
void
decode(const std::string& directory, ExportSink& output);
}  // namespace rocprofiler::tool::att_markers
