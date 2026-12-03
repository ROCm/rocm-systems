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
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#include "lib/rocprofiler-sdk/spm/interface.hpp"
#include "lib/common/static_object.hpp"

namespace rocprofiler
{
namespace spm
{
const spm_interface*
construct_spm_interface()
{
#if !defined(ROCPROFILER_BUILD_AQLPROFILE) || !ROCPROFILER_BUILD_AQLPROFILE
    return nullptr;
#endif

    static auto*& cached = common::static_object<spm_interface>::construct();

#if defined(ROCPROFILER_BUILD_AQLPROFILE) && ROCPROFILER_BUILD_AQLPROFILE
    cached->spm_create_packets             = &aqlprofile_spm_create_packets;
    cached->spm_delete_packets             = &aqlprofile_spm_delete_packets;
    cached->spm_start                      = &aqlprofile_spm_start;
    cached->spm_stop                       = &aqlprofile_spm_stop;
    cached->spm_get_timestamps             = &aqlprofile_spm_get_timestamps;
    cached->spm_decode_stream_v1           = &aqlprofile_spm_decode_stream_v1;
    cached->spm_decode_query               = &aqlprofile_spm_decode_query;
    cached->spm_decode_shader_engine       = &aqlprofile_spm_decode_shader_engine;
    cached->spm_is_event_supported         = &aqlprofile_spm_is_event_supported;
    cached->spm_query_agent_configurations = &aqlprofile_spm_query_agent_configurations;
#endif

    return cached;
}

}  // namespace spm
}  // namespace rocprofiler
