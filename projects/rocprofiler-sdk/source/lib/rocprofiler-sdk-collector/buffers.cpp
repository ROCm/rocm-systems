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

#include "lib/rocprofiler-sdk-collector/buffers.hpp"

#include <sys/statvfs.h>
#include <unistd.h>

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <string_view>

namespace rocprofiler
{
namespace collector
{
namespace
{
constexpr uint64_t mib = 1024ULL * 1024;

uint64_t
floor_power_of_2(uint64_t value)
{
    if(value == 0) return 0;
    auto result = uint64_t{1};
    while(result <= value / 2)
        result *= 2;
    return result;
}

uint64_t
bytes_needed(uint64_t subbuffer_size, uint64_t num_subbuffers, uint64_t cpus)
{
    return (num_subbuffers + 1) * subbuffer_size * cpus + buffer_overhead_per_process;
}

std::string
to_mib(uint64_t bytes)
{
    return std::to_string((bytes + mib - 1) / mib) + " MiB";
}
}  // namespace

bool
plan_buffers(const buffer_request& request, buffer_plan* plan, std::string* reason)
{
    auto cpus = std::max<uint64_t>(request.possible_cpus, 1);
    auto num  = (request.num_subbuffers > 0) ? request.num_subbuffers : default_num_subbuffers;
    auto size = request.subbuffer_size;
    if(size == 0)
    {
        auto budget = buffer_budget_per_process;
        if(request.shm_available != std::numeric_limits<uint64_t>::max())
            budget = std::min(budget, request.shm_available / traced_processes_with_room);
        auto per_subbuffer = (budget > buffer_overhead_per_process)
                                 ? (budget - buffer_overhead_per_process) / ((num + 1) * cpus)
                                 : 0;
        size = std::clamp(floor_power_of_2(per_subbuffer), min_subbuffer_size, max_subbuffer_size);
    }

    plan->subbuffer_size    = size;
    plan->num_subbuffers    = num;
    plan->bytes_per_process = bytes_needed(size, num, cpus);

    // The space is checked once, here, and taken later by each traced process (its child
    // processes too, and other sessions): buffers that would leave less than three more
    // processes room do not go there.
    if(request.shm_available != std::numeric_limits<uint64_t>::max() &&
       plan->bytes_per_process > request.shm_available / traced_processes_with_room)
    {
        if(reason)
        {
            auto msg = std::ostringstream{};
            msg << "the trace buffers of one traced process need "
                << to_mib(plan->bytes_per_process) << " of shared memory (" << (num + 1)
                << " sub-buffers of " << (size / 1024) << " KiB for each of " << cpus
                << " possible CPUs), more than a quarter of the " << to_mib(request.shm_available)
                << " free in /dev/shm (kept for " << traced_processes_with_room
                << " traced processes). To keep them in shared memory, make /dev/shm larger (in a "
                   "container: docker run --shm-size, or a memory-backed volume at /dev/shm)";
            if(request.subbuffer_size > 0) msg << ", or use smaller sub-buffers";
            *reason = msg.str();
        }
        return false;
    }
    return true;
}

bool
choose_buffer_location(const buffer_request& request,
                       uint64_t              fallback_available,
                       buffer_location*      location,
                       std::string*          reason)
{
    auto shm_reason = std::string{};
    if(plan_buffers(request, &location->plan, &shm_reason))
    {
        location->outside_shm = false;
        return true;
    }

    auto fallback          = request;
    fallback.shm_available = fallback_available;
    if(plan_buffers(fallback, &location->plan, nullptr))
    {
        location->outside_shm = true;
        if(reason) *reason = shm_reason;
        return true;
    }
    if(reason)
    {
        *reason = shm_reason + "; nor in a quarter of the " + to_mib(fallback_available) +
                  " free in the temporary directory";
    }
    return false;
}

uint64_t
count_cpu_list(std::string_view list)
{
    auto count = uint64_t{0};
    while(!list.empty())
    {
        auto comma = list.find(',');
        auto item  = list.substr(0, comma);
        list = (comma == std::string_view::npos) ? std::string_view{} : list.substr(comma + 1);
        while(!item.empty() && (item.back() == '\n' || item.back() == ' '))
            item.remove_suffix(1);
        if(item.empty()) continue;

        auto first = uint64_t{0};
        auto last  = uint64_t{0};
        auto dash  = item.find('-');
        auto parse = [](std::string_view text, uint64_t* value) {
            auto [ptr, ec] = std::from_chars(text.data(), text.data() + text.size(), *value);
            return ec == std::errc{} && ptr == text.data() + text.size();
        };
        if(dash == std::string_view::npos)
        {
            if(!parse(item, &first)) return 0;
            last = first;
        }
        else if(!parse(item.substr(0, dash), &first) || !parse(item.substr(dash + 1), &last) ||
                last < first)
        {
            return 0;
        }
        count += last - first + 1;
    }
    return count;
}

uint64_t
get_possible_cpus()
{
    auto file = std::ifstream{"/sys/devices/system/cpu/possible"};
    auto line = std::string{};
    if(file && std::getline(file, line))
    {
        if(auto count = count_cpu_list(line); count > 0) return count;
    }
    auto configured = ::sysconf(_SC_NPROCESSORS_CONF);
    return (configured > 0) ? static_cast<uint64_t>(configured) : 1;
}

uint64_t
get_shm_available(const std::string& path)
{
    struct statvfs info = {};
    if(::statvfs(path.c_str(), &info) != 0) return std::numeric_limits<uint64_t>::max();
    return static_cast<uint64_t>(info.f_bavail) * static_cast<uint64_t>(info.f_frsize);
}
}  // namespace collector
}  // namespace rocprofiler
