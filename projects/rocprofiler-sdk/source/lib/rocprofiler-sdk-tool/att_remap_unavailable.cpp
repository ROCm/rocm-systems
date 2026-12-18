// MIT License
//
// Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
// THE SOFTWARE.

// The SDK can be packaged without the optional remapper development header.
#include "att_remap.hpp"
#include "lib/common/logging.hpp"

namespace rocprofiler
{
namespace tool
{
namespace att_remap
{
bool
enabled()
{
    return get_config().att_remap;
}
void
init(const std::string&)
{
    ROCP_FATAL << "--att-remap requires rocprofv3 built with remapper.h. "
                  "Install the remapper and configure the SDK with -Dremapper_ROOT=<prefix>.";
}
void
fini(const std::string&)
{}
void
configure_agent(rocprofiler_agent_id_t,
                uint64_t,
                const std::vector<rocprofiler_thread_trace_parameter_t>&,
                rocprofiler_thread_trace_shader_data_callback_t)
{}
bool traces_agent(rocprofiler_agent_id_t) { return false; }
void add_code_object(uint64_t, std::vector<uint8_t>) {}
bool
begin(rocprofiler_callback_tracing_kernel_replay_data_t*,
      rocprofiler_user_data_t*,
      const dispatch_source&)
{
    return false;
}
bool
active()
{
    return false;
}
void
pass_enter(rocprofiler_callback_tracing_kernel_replay_data_t*, rocprofiler_user_data_t)
{}
void
pass_exit(rocprofiler_callback_tracing_kernel_replay_data_t*, rocprofiler_user_data_t)
{}
void                       end(rocprofiler_user_data_t) {}
std::optional<traced_pass> traced_pass_on(rocprofiler_agent_id_t) { return std::nullopt; }
}  // namespace att_remap
}  // namespace tool
}  // namespace rocprofiler
