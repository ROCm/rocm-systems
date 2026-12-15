// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "dl/dl.hpp"

#include <chrono>
#include <string>
#include <sys/syscall.h>
#include <thread>
#include <unistd.h>

constexpr auto k_worker_work_time = std::chrono::milliseconds{ 100 };
constexpr auto k_main_settle_time = std::chrono::milliseconds{ 500 };

int
main()
{
    std::thread worker{ []() {
        auto    name = std::string{ "orphaned_worker_" } +
                    std::to_string(static_cast<long>(syscall(SYS_gettid)));
        rocprofsys_push_trace(name.c_str());
        std::this_thread::sleep_for(k_worker_work_time);
        // Deliberately leave the region open. Thread-local teardown must preserve
        // this worker's TID and use the hand-off time as the incomplete region's end.
    } };

    worker.join();
    std::this_thread::sleep_for(k_main_settle_time);
    return 0;
}
