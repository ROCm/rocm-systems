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
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
// THE SOFTWARE.

// Compiled with -DROCTX_DISABLE_RANGE_REPLAY to verify that translation units built against older
// roctx.h or opting out explicitly bind to plain roctxRangePushA and are never replayed.

#ifndef ROCTX_DISABLE_RANGE_REPLAY
#    define ROCTX_DISABLE_RANGE_REPLAY
#endif

#include "roctx_range.hpp"

#include <rocprofiler-sdk-roctx/roctx.h>

int
rr_roctx_disabled_run_range(const char* name, void (*body)(void*), void* arg)
{
    const int level = roctxRangePushA(name);
    if(body != nullptr) body(arg);
    (void) roctxRangePop();
    return level;
}
