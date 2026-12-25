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

#pragma once

#include <cstdint>
#include <string>
#include <string_view>

namespace rocprofiler
{
namespace collector
{
// Each traced process gets its own ring buffer per possible CPU, of num_subbuffers + 1
// sub-buffers (LTTng adds one for the reader). The consumer daemon allocates them in its
// /dev/shm and passes them to the process, and every page is committed when the process
// registers. A process whose buffers do not fit is not traced at all, without an error.
struct buffer_request
{
    uint64_t subbuffer_size = 0;  // 0: sized from the budget below
    uint64_t num_subbuffers = 0;  // 0: 4
    uint64_t possible_cpus  = 0;
    uint64_t shm_available  = 0;  // bytes free in /dev/shm; UINT64_MAX when unknown
};

struct buffer_plan
{
    uint64_t subbuffer_size    = 0;
    uint64_t num_subbuffers    = 0;
    uint64_t bytes_per_process = 0;  // shared memory one traced process needs
};

// The sub-buffer size, when not given: the largest power of 2 that keeps one traced
// process within buffer_budget_per_process, and within a quarter of the free /dev/shm so
// that at least four traced processes fit, clamped to [min_subbuffer_size,
// max_subbuffer_size]. Returns false, with the reason, when the buffers of one traced
// process, given or clamped, take more than that quarter: the free space is read once, and
// the next process (a child, another session) would otherwise find none and not be traced.
bool
plan_buffers(const buffer_request& request, buffer_plan* plan, std::string* reason);

// Where the buffers go: in /dev/shm when they fit there (in a quarter of it); otherwise in a
// directory of an ordinary file system (fallback_available: its free bytes), sized as if there were
// room, when they fit there. A container's /dev/shm is often 64 MiB, less than the buffers of one
// traced process on a large node; buffers in a file system directory measured the same. Returns
// false, with the reason, when they fit in neither.
struct buffer_location
{
    buffer_plan plan        = {};
    bool        outside_shm = false;  // in the fallback directory
};

bool
choose_buffer_location(const buffer_request& request,
                       uint64_t              fallback_available,
                       buffer_location*      location,
                       std::string*          reason);

constexpr uint64_t buffer_budget_per_process = 256ULL * 1024 * 1024;
constexpr uint64_t min_subbuffer_size        = 64ULL * 1024;
constexpr uint64_t max_subbuffer_size        = 4ULL * 1024 * 1024;
constexpr uint64_t default_num_subbuffers    = 4;
// The buffers of one traced process take at most 1/this of the free space.
constexpr uint64_t traced_processes_with_room = 4;
// Per-process shared memory LTTng allocates besides the ring buffers (measured: about 2 MiB).
constexpr uint64_t buffer_overhead_per_process = 4ULL * 1024 * 1024;

// The number of CPUs in a list such as "0-31" or "0-3,8-11" (/sys/devices/system/cpu/possible);
// 0 when it cannot be parsed.
uint64_t
count_cpu_list(std::string_view list);

// The CPUs LTTng allocates buffers for: every possible CPU, not only the online ones.
uint64_t
get_possible_cpus();

// Bytes free in the file system at path (/dev/shm); UINT64_MAX when it cannot be read.
uint64_t
get_shm_available(const std::string& path);
}  // namespace collector
}  // namespace rocprofiler
