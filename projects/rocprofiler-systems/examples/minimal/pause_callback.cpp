// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "dl/dl.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <thread>

namespace
{
// Longer than the trace window of the test, so the window opens and closes.
constexpr auto k_run_time = std::chrono::seconds{ 2 };

std::atomic<int> g_pause_count{ 0 };
std::atomic<int> g_resume_count{ 0 };
std::atomic<int> g_late_count{ 0 };

void
on_late_event()
{
    ++g_late_count;
}

// Both callbacks register a callback from inside the callback, and count only
// once that call has returned.
void
on_pause()
{
    rocprofsys_external_register_pause_callbacks(nullptr, &on_late_event);
    ++g_pause_count;
}

void
on_resume()
{
    rocprofsys_external_register_pause_callbacks(&on_late_event, nullptr);
    ++g_resume_count;
}
}  // namespace

int
main()
{
    rocprofsys_external_register_pause_callbacks(&on_pause, &on_resume);

    std::this_thread::sleep_for(k_run_time);

    printf("pause_callback: pause=%d resume=%d late=%d\n", g_pause_count.load(),
           g_resume_count.load(), g_late_count.load());
    fflush(stdout);
    return 0;
}
