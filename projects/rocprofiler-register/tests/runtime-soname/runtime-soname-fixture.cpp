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

#include "common/defines.hpp"

#include <rocprofiler-register/rocprofiler-register.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string_view>

#if defined(ROCPROFILER_REGISTER_TEST_INCOMPATIBLE_ATTACH_FIXTURE)

extern "C" int
rocprofiler_incompatible_attach_fixture() ROCPROFILER_REGISTER_TEST_PUBLIC_API;

extern "C" int
rocprofiler_incompatible_attach_fixture()
{
    return 0;
}

#elif defined(ROCPROFILER_REGISTER_TEST_SDK_FIXTURE)

namespace
{
uint32_t set_api_table_calls = 0;
}

extern "C" {
int
rocprofiler_set_api_table(const char*, uint64_t, uint64_t, void**, uint64_t)
    ROCPROFILER_REGISTER_TEST_PUBLIC_API;

uint32_t
rocprofiler_test_set_api_table_calls() ROCPROFILER_REGISTER_TEST_PUBLIC_API;

int
rocprofiler_set_api_table(const char*, uint64_t, uint64_t, void**, uint64_t)
{
    ++set_api_table_calls;
    std::puts("runtime SONAME SDK fixture loaded");
    return 0;
}

int
rocprofiler_internal_configure_attachment_tools_v1(const char*)
    ROCPROFILER_REGISTER_TEST_PUBLIC_API;

int
rocprofiler_internal_configure_attachment_tools_v1(const char* tool_path)
{
    const auto* startup_tools = std::getenv("ROCP_TOOL_LIBRARIES");
    return std::string_view{ tool_path } == "runtime-soname-unused-tool" &&
                   startup_tools &&
                   std::string_view{ startup_tools } == "runtime-soname-startup-tool"
               ? 0
               : 1;
}

int
rocprofiler_attach() ROCPROFILER_REGISTER_TEST_PUBLIC_API;

int
rocprofiler_attach()
{
    const auto* filter = std::getenv("ROCPROF_KERNEL_FILTER_INCLUDE_REGEX");
    if(filter && std::string_view{ filter } == "rejected")
        return ROCP_ATTACH_RESULT_KERNEL_INCLUDE_MISMATCH;
    if(filter && std::string_view{ filter } == "non-protocol-error")
        return ROCP_REG_ATTACH_KERNEL_INCLUDE_MISMATCH;
    return ROCP_ATTACH_RESULT_SUCCESS;
}

uint32_t
rocprofiler_test_set_api_table_calls()
{
    return set_api_table_calls;
}
}

#elif defined(ROCPROFILER_REGISTER_TEST_ATTACH_FIXTURE)

using register_api_table_func_t = decltype(&rocprofiler_register_library_api_table);

extern "C" {
int
rocprofiler_attach_set_api_table(const char*,
                                 uint64_t,
                                 uint64_t,
                                 void**,
                                 uint64_t,
                                 register_api_table_func_t)
    ROCPROFILER_REGISTER_TEST_PUBLIC_API;

int
rocprofiler_attach_set_api_table(const char*,
                                 uint64_t,
                                 uint64_t,
                                 void**,
                                 uint64_t,
                                 register_api_table_func_t register_api_table)
{
    std::puts("runtime SONAME attach fixture loaded");

    // register like the real attach library so rocprofiler_register_attach can proceed
    static void* api_table = nullptr;
    auto         lib_id    = rocprofiler_register_library_indentifier_t{};
    return register_api_table("rocattach", nullptr, 1, &api_table, 1, &lib_id);
}
}

#else
#    error "A runtime SONAME fixture type must be selected"
#endif
