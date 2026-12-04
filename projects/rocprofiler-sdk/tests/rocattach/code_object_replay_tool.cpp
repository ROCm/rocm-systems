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
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#include <rocprofiler-sdk/callback_tracing.h>
#include <rocprofiler-sdk/registration.h>
#include <rocprofiler-sdk/rocprofiler.h>

#include "../common/defines.hpp"

#include <atomic>
#include <cstdint>
#include <cstdio>

namespace
{
auto context_id          = rocprofiler_context_id_t{};
auto code_object_loads   = std::atomic<uint64_t>{0};
auto kernel_symbol_loads = std::atomic<uint64_t>{0};

void
callback(rocprofiler_callback_tracing_record_t record, rocprofiler_user_data_t*, void*)
{
    if(record.kind != ROCPROFILER_CALLBACK_TRACING_CODE_OBJECT ||
       record.phase != ROCPROFILER_CALLBACK_PHASE_LOAD)
        return;

    if(record.operation == ROCPROFILER_CODE_OBJECT_LOAD)
        ++code_object_loads;
    else if(record.operation == ROCPROFILER_CODE_OBJECT_DEVICE_KERNEL_SYMBOL_REGISTER)
        ++kernel_symbol_loads;
}

int
tool_initialize(rocprofiler_client_finalize_t, void*)
{
    if(rocprofiler_create_context(&context_id) != ROCPROFILER_STATUS_SUCCESS ||
       rocprofiler_configure_callback_tracing_service(
           context_id, ROCPROFILER_CALLBACK_TRACING_CODE_OBJECT, nullptr, 0, callback, nullptr) !=
           ROCPROFILER_STATUS_SUCCESS ||
       rocprofiler_start_context(context_id) != ROCPROFILER_STATUS_SUCCESS)
    {
        std::fprintf(stderr, "Code-object replay tool FAILED to initialize\n");
        return -1;
    }
    return 0;
}
}  // namespace

extern "C" rocprofiler_tool_configure_result_t*
rocprofiler_configure(uint32_t, const char*, uint32_t, rocprofiler_client_id_t* client_id)
    ROCPROFILER_TEST_PUBLIC_API;

extern "C" rocprofiler_tool_configure_result_t*
rocprofiler_configure(uint32_t, const char*, uint32_t, rocprofiler_client_id_t* client_id)
{
    client_id->name    = "code-object-replay-tool";
    static auto result = rocprofiler_tool_configure_result_t{
        sizeof(rocprofiler_tool_configure_result_t),
        tool_initialize,
        nullptr,
        nullptr,
    };
    return &result;
}

extern "C" uint64_t
rocprofiler_test_code_object_load_count() ROCPROFILER_TEST_PUBLIC_API;

extern "C" uint64_t
rocprofiler_test_code_object_load_count()
{
    return code_object_loads.load();
}

extern "C" uint64_t
rocprofiler_test_kernel_symbol_load_count() ROCPROFILER_TEST_PUBLIC_API;

extern "C" uint64_t
rocprofiler_test_kernel_symbol_load_count()
{
    return kernel_symbol_loads.load();
}
