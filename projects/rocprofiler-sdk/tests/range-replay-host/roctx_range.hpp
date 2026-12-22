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

#pragma once

#include <rocprofiler-sdk-roctx/roctx.h>

#include <cstdint>

// Shared contract between roctx_main.cpp and roctx_client.cpp.

constexpr const char* kRoctxTargetRangeName = "roctx_solver";
constexpr const char* kRoctxSetupRangeName  = "roctx_setup";
constexpr const char* kRoctxInnerRangeName  = "roctx_inner";
constexpr const char* kRoctxPlainInnerName  = "roctx_plain_inner";

constexpr uint64_t kMacroEquivRangeId = 0x5E4058;

constexpr int kRoctxElems     = 1024;
constexpr int kRoctxSteps     = 4;
constexpr int kRoctxMaxPasses = 16;

// Kernels launched inside one pass of the solver workload (used by both the ROCTx range and the
// macro-equivalent range).
constexpr const char* kRoctxKernelPrefix   = "rr_roctx_";
constexpr int         kRoctxKernelsPerPass = kRoctxSteps;

// A plain roctxRangePushA/roctxRangePop range around `body`, which is never replayed.
inline int
rr_roctx_plain_run_range(const char* name, void (*body)(void*), void* arg)
{
    const int level = roctxRangePushA(name);
    if(body != nullptr) body(arg);
    (void) roctxRangePop();
    return level;
}
