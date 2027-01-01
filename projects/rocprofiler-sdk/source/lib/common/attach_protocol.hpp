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

#pragma once

namespace rocprofiler
{
namespace attach_protocol
{
// Mirror the attach results in rocprofiler-register.h so the SDK can build
// against older register packages. Older headers lack these codes and may
// redeclare SDK registration types. The attach helper checks both enums below
// against newer register headers at compile time.
//
// Results returned by the tool callback and SDK attach entry point.
enum result_t : int
{
    success                 = 0,
    error                   = -1,
    config_mismatch         = -0x10001,
    kernel_include_mismatch = -0x10002,
    kernel_exclude_mismatch = -0x10003,
    kernel_range_mismatch   = -0x10004,
};

// Rejection statuses returned by register to the attach controller.
enum register_result_t : int
{
    register_config_mismatch         = 10,
    register_kernel_include_mismatch = 11,
    register_kernel_exclude_mismatch = 12,
    register_kernel_range_mismatch   = 13,
};
}  // namespace attach_protocol
}  // namespace rocprofiler
