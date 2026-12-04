// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "dl/dl.hpp"

#include <chrono>
#include <string>
#include <sys/syscall.h>
#include <thread>
#include <unistd.h>

int
main()
{
    std::thread worker{ []() {
        auto    name = std::string{ "orphaned_worker_" } +
                    std::to_string(static_cast<long>(syscall(SYS_gettid)));
        rocprofsys_push_trace(name.c_str());
        std::this_thread::sleep_for(std::chrono::milliseconds{ 100 });
        // Deliberately leave the region open. Thread-local teardown must preserve
        // this worker's TID and use the hand-off time as the incomplete region's end.
    } };

    worker.join();
    std::this_thread::sleep_for(std::chrono::milliseconds{ 500 });
    return 0;
}
