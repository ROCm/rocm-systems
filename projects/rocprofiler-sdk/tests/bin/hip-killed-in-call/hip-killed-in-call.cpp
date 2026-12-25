// MIT License
//
// Copyright (c) 2023-2025 Advanced Micro Devices, Inc. All rights reserved.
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

// Threads blocked inside a HIP call when the process is killed. Each thread starts a kernel
// that runs for <spin_ms> on a stream of its own and waits for it in hipStreamSynchronize;
// once every thread is waiting, the main thread kills the process with SIGKILL. Tools see
// the calls made before, which completed, and one hipStreamSynchronize per thread that never
// returned.
//
// Usage: hip-killed-in-call [threads (default 2)] [spin_ms (default 5000)]

#include <hip/hip_runtime.h>

#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

#define HIP_CHECK(CALL)                                                                            \
    do                                                                                             \
    {                                                                                              \
        auto _status = (CALL);                                                                     \
        if(_status != hipSuccess)                                                                  \
        {                                                                                          \
            std::fprintf(stderr, "%s failed: %s\n", #CALL, hipGetErrorString(_status));            \
            std::exit(EXIT_FAILURE);                                                               \
        }                                                                                          \
    } while(0)

__global__ void
spin(uint64_t ticks)
{
    auto start = static_cast<uint64_t>(wall_clock64());
    while(static_cast<uint64_t>(wall_clock64()) - start < ticks)
        __builtin_amdgcn_s_sleep(127);
}

int
main(int argc, char** argv)
{
    auto threads = (argc > 1) ? std::atoi(argv[1]) : 2;
    auto spin_ms = (argc > 2) ? std::atol(argv[2]) : 5000;
    if(threads < 1 || spin_ms < 1)
    {
        std::fprintf(stderr, "usage: %s [threads] [spin_ms]\n", argv[0]);
        return EXIT_FAILURE;
    }

    auto device = int{0};
    HIP_CHECK(hipGetDevice(&device));
    auto rate_khz = int{0};
    HIP_CHECK(hipDeviceGetAttribute(&rate_khz, hipDeviceAttributeWallClockRate, device));
    auto ticks = static_cast<uint64_t>(rate_khz) * static_cast<uint64_t>(spin_ms);

    auto waiting = std::atomic<int>{0};
    auto workers = std::vector<std::thread>{};
    for(auto i = 0; i < threads; ++i)
    {
        workers.emplace_back([ticks, &waiting]() {
            auto stream = hipStream_t{};
            HIP_CHECK(hipStreamCreate(&stream));
            hipLaunchKernelGGL(spin, dim3(1), dim3(1), 0, stream, ticks);
            HIP_CHECK(hipGetLastError());
            ++waiting;
            HIP_CHECK(hipStreamSynchronize(stream));  // killed before the kernel ends
        });
    }

    // Every thread is about to wait; give the calls time to start, then die inside them.
    while(waiting.load() < threads)
        std::this_thread::sleep_for(std::chrono::milliseconds{1});
    std::this_thread::sleep_for(std::chrono::milliseconds{500});
    std::fprintf(
        stderr, "killing the process with %d threads inside hipStreamSynchronize\n", threads);
    std::fflush(stderr);
    std::raise(SIGKILL);

    for(auto& itr : workers)
        itr.join();
    return EXIT_FAILURE;  // not reached
}
