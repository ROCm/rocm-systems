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
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
// THE SOFTWARE.

// Compiled with -DROCTX_DISABLE_RANGE_REPLAY (see CMakeLists.txt) to emulate a translation unit
// built against an older roctx.h or explicitly opting out of range replay. Every call to
// roctxRangePushA in this TU binds to the plain roctxRangePushA symbol and must never be replayed.

#ifndef ROCTX_DISABLE_RANGE_REPLAY
#    define ROCTX_DISABLE_RANGE_REPLAY
#endif

#include <rocprofiler-sdk-roctx/roctx.h>

namespace rocprofiler
{
namespace range_replay
{
namespace test
{
int
roctx_disabled_run_range(const char* name, void (*body)(void*), void* arg)
{
    const int level = roctxRangePushA(name);
    if(body != nullptr) body(arg);
    (void) roctxRangePop();
    return level;
}
}  // namespace test
}  // namespace range_replay
}  // namespace rocprofiler
