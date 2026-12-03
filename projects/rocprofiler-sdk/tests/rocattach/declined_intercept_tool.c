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

#include <rocprofiler-sdk/intercept_table.h>
#include <rocprofiler-sdk/registration.h>

#include "../common/defines.hpp"

#include <stdint.h>

static int callback_registered = 0;

static void
intercept_callback(rocprofiler_intercept_table_t kind,
                   uint64_t                      version,
                   uint64_t                      instance,
                   void**                        tables,
                   uint64_t                      num_tables,
                   void*                         user_data)
{
    (void) kind;
    (void) version;
    (void) instance;
    (void) tables;
    (void) num_tables;
    (void) user_data;
}

ROCPROFILER_TEST_PUBLIC_API int
rocprofiler_test_declined_intercept_callback_registered(void)
{
    return callback_registered;
}

ROCPROFILER_TEST_PUBLIC_API rocprofiler_tool_configure_result_t*
rocprofiler_configure(uint32_t, const char*, uint32_t, rocprofiler_client_id_t* client_id)
{
    client_id->name = "declined-intercept-tool";
    callback_registered =
        (rocprofiler_at_intercept_table_registration(
             intercept_callback, ROCPROFILER_HSA_TABLE, 0) == ROCPROFILER_STATUS_SUCCESS);
    return 0;
}
