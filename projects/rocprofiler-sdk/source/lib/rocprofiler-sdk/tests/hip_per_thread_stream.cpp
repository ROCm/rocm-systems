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

// The clang option -fgpu-default-stream=per-thread defines this macro. HIP then defines hipMemcpy,
// etc. as macros for hipMemcpy_spt, etc. and the public headers must still compile.
#define HIP_API_PER_THREAD_DEFAULT_STREAM 1

#include <rocprofiler-sdk/rocprofiler.h>

#include <gtest/gtest.h>

#include <cstddef>

#define ROCPROFILER_TEST_STR_IMPL(A) #A
#define ROCPROFILER_TEST_STR(A)      ROCPROFILER_TEST_STR_IMPL(A)

extern "C" {
size_t
rocprofiler_test_c_hip_api_args_size(void);
}

TEST(hip_per_thread_stream, hip_macros_active_after_include)
{
    EXPECT_STREQ(ROCPROFILER_TEST_STR(hipMemcpy), "hipMemcpy_spt");
    EXPECT_STREQ(ROCPROFILER_TEST_STR(hipLaunchKernel), "hipLaunchKernel_spt");
}

TEST(hip_per_thread_stream, c_and_cxx_size_agree)
{
    EXPECT_EQ(rocprofiler_test_c_hip_api_args_size(), sizeof(rocprofiler_hip_api_args_t));
}

// without the macro, the member can be named as written in the header
#undef hipMemcpy

TEST(hip_per_thread_stream, both_members_declared)
{
    auto args                    = rocprofiler_hip_api_args_t{};
    args.hipMemcpy.sizeBytes     = 1;
    args.hipMemcpy_spt.sizeBytes = 2;
    EXPECT_EQ(args.hipMemcpy.sizeBytes, 2);
}
