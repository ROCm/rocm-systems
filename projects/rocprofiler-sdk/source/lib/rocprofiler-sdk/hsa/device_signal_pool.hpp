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

#include <hsa/hsa_api_trace.h>

#include <memory>

namespace rocprofiler
{
namespace hsa
{
// Private timing signals for one GPU and one ROCr lifetime. No host waits or
// read-modify-writes are permitted on these handles. A separate, ordered
// host-signal completion proves that the timestamps can be read and recycled.
struct device_signal_pool;

// Returns null if the APIs or a signal-capable memory pool are unavailable.
std::shared_ptr<device_signal_pool>
create_device_signal_pool(hsa_agent_t agent, const CoreApiTable& core, const AmdExtTable& ext);

// Initialized to 1; a null signal means use a host signal.
hsa_signal_t
acquire_device_signal(device_signal_pool& pool);

// Only after proven completion.
void
release_device_signal(device_signal_pool& pool, hsa_signal_t signal);

// Before ROCr shutdown, never from a static destructor.
void
close_device_signal_pool(device_signal_pool& pool);
}  // namespace hsa
}  // namespace rocprofiler
