// MIT License
//
// Copyright (c) 2025 Advanced Micro Devices, Inc. All rights reserved.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
// THE SOFTWARE.

#pragma once

#include "lib/rocprofiler-sdk/hsa/queue_info_session.hpp"

namespace rocprofiler
{
namespace thread_trace
{
// Admit the dispatch on its GPU and append any ATT instrumentation it requires.
void
kernel_dispatch_phase_enter_hook(hsa::packet_data_t&            packet,
                                 const context::correlation_id* correlation);

// Route a completion to the registered context that admitted its dispatch.
void
kernel_dispatch_phase_exit_hook(const hsa::packet_data_t& packet);

// Dispatch tracing or a draining SERIALIZE_ALL trace requires queue interception on this GPU.
bool
is_active_on_agent(rocprofiler_agent_id_t agent_id);
}  // namespace thread_trace
}  // namespace rocprofiler
