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

#include "lib/rocprofiler-sdk-collector/daemon.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

namespace collector = ::rocprofiler::collector;

TEST(daemon, finds_processes_it_could_not_trace)
{
    // lttng-sessiond 2.13's log when the second of two traced processes found /dev/shm full
    // (reproduced by filling /dev/shm between the two launches).
    constexpr auto log =
        "Error: Failed to setup event notifier error accounting for app\n"
        "Warning: UST app global update of event notifiers for app skipped since "
        "communication handle is null: app = 'collector-test-' pid = 43)\n"
        "Error: ask_channel_creation consumer command failed\n"
        "Error: Error creating UST channel \"rocprofiler_collector\" on the consumer daemon\n"
        "Error: ask_channel_creation consumer command failed\n"
        "Error: Metadata creation failed for app sock 56 for session id 0\n"
        "Error: UST consumer flush channel 3 not found\n"
        "Error: Error flushing consumer channel\n"
        "Error: 1 trace chunks are leaked by lttng-consumerd. This can be caused by an internal "
        "error of the session daemon.\n";
    auto found = collector::find_untraced_processes(log);
    EXPECT_EQ(found.count, 1u);
    EXPECT_EQ(found.pids, (std::vector<uint64_t>{43}));

    // Two processes, the same one named twice, and no newline at the end.
    constexpr auto two = "Warning: UST app ... handle is null: app = 'a' pid = 7)\n"
                         "Error: Error creating UST channel \"c\" on the consumer daemon\n"
                         "Warning: UST app ... handle is null: app = 'a' pid = 7)\n"
                         "Warning: UST app ... handle is null: app = 'b' pid = 9)\n"
                         "Error: Error creating UST channel \"c\" on the consumer daemon";
    found = collector::find_untraced_processes(two);
    EXPECT_EQ(found.count, 2u);
    EXPECT_EQ(found.pids, (std::vector<uint64_t>{7, 9}));

    // A daemon that traced everything logs none of this.
    found = collector::find_untraced_processes("");
    EXPECT_EQ(found.count, 0u);
    EXPECT_TRUE(found.pids.empty());
    found = collector::find_untraced_processes("Warning: something else pid = 12)\n");
    EXPECT_EQ(found.count, 0u);
    EXPECT_TRUE(found.pids.empty());
}
