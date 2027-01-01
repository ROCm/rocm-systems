// MIT License
//
// Copyright (c) 2023-2026 Advanced Micro Devices, Inc.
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
//

#pragma once

#include <cstddef>
#include <string>
#include <string_view>
#include <unordered_set>

namespace rocprofiler
{
namespace tool
{
inline constexpr auto kernel_filter_range_env = "ROCPROF_KERNEL_FILTER_RANGE";

// Parse a kernel-iteration-range string into the set of 1-based launch indices,
// e.g. "[1, 3, 5, [8-12]]" -> {1,3,5,8,9,10,11,12}, "3-6" -> {3,4,5,6}, "3" ->
// {3}. Empty string -> empty set (== all iterations). Malformed / non-integer
// input aborts via ROCP_FATAL.
std::unordered_set<size_t>
get_kernel_filter_range(const std::string& kernel_filter);

// Reject malformed or changed ranges on reattach without expanding beyond the accepted set.
bool
matches_kernel_filter_range(std::string_view requested, const std::unordered_set<size_t>& accepted);
}  // namespace tool
}  // namespace rocprofiler
