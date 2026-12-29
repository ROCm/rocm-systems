// MIT License
//
// Copyright (c) 2025 Advanced Micro Devices, Inc. All rights reserved.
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

#include <hip/hip_runtime.h>
#include <rocprofiler-sdk-roctx/roctx.h>
#include <sys/wait.h>
#include <unistd.h>
#include <charconv>
#include <chrono>
#include <csignal>
#include <cstdlib>
#include <iostream>
#include <sstream>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

namespace
{
// required type for signal handlers
volatile std::sig_atomic_t sigint_received   = 0;
volatile std::sig_atomic_t sigwinch_received = 0;
}  // namespace

// signal handler - must have C linkage
extern "C" void
attachment_test_signal_handler(int signum)
{
    if(signum == SIGINT)
    {
        sigint_received = signum;
    }
    else if(signum == SIGWINCH)
    {
        sigwinch_received = signum;
    }
}

/* Macro for checking GPU API return values */
#define HIP_ASSERT(call)                                                                           \
    do                                                                                             \
    {                                                                                              \
        hipError_t gpuErr = call;                                                                  \
        if(hipSuccess != gpuErr)                                                                   \
        {                                                                                          \
            printf(                                                                                \
                "GPU API Error - %s:%d: '%s'\n", __FILE__, __LINE__, hipGetErrorString(gpuErr));   \
            exit(1);                                                                               \
        }                                                                                          \
    } while(0)

__global__ void
simple_kernel(float* data, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx < size)
    {
        data[idx] = data[idx] * 2.0f + 1.0f;
    }
}

void
execute_kernels(const size_t                    tid,
                const size_t                    device_id,
                const std::chrono::milliseconds iteration_delay)
{
    // Set device
    HIP_ASSERT(hipSetDevice(device_id));
    // Workaround for MI325: ensure device ready before allocations
    HIP_ASSERT(hipDeviceSynchronize());

    auto* stream = hipStream_t{nullptr};
    HIP_ASSERT(hipStreamCreate(&stream));

    // Allocate memory
    const int    size  = 512 * 512;  // 256K elements
    const size_t bytes = size * sizeof(float);

    float* h_data = nullptr;
    float* d_data = nullptr;

    HIP_ASSERT(hipHostMalloc(&h_data, bytes));
    HIP_ASSERT(hipDeviceSynchronize());
    HIP_ASSERT(hipMalloc(&d_data, bytes));
    HIP_ASSERT(hipDeviceSynchronize());

    // Initialize data
    for(int i = 0; i < size; ++i)
    {
        h_data[i] = static_cast<float>(i);
    }

    // Run kernels in a loop for a while
    {
        // compose string first to avoid multithreaded handling of cout << operator
        auto msg = std::stringstream{};
        msg << "Starting kernel execution loop for thread " << tid << " on device " << device_id
            << "...\n";
        std::cout << msg.str();
    }
    size_t iter = 0;

    while(!sigint_received)
    {
        // Add ROCTX markers for better profiling
        std::string range_name = "Iteration_" + std::to_string(iter + 1);
        roctxRangePush(range_name.c_str());

        // Copy data to device
        roctxMark("Start_H2D_Copy");
        auto err = hipMemcpyAsync(d_data, h_data, bytes, hipMemcpyHostToDevice, stream);
        if(err != hipSuccess)
        {
            std::cerr << "Failed to copy data for thread " << tid << " on device " << device_id
                      << "...\n";
            roctxRangePop();
            break;
        }

        // Launch kernel
        roctxMark("Launch_Kernel");
        int threads_per_block = 256;
        int blocks_per_grid   = size / threads_per_block;

        hipLaunchKernelGGL(
            simple_kernel, dim3(blocks_per_grid), dim3(threads_per_block), 0, stream, d_data, size);

        // Copy data back
        roctxMark("Start_D2H_Copy");
        err = hipMemcpyAsync(h_data, d_data, bytes, hipMemcpyDeviceToHost, stream);
        if(err != hipSuccess)
        {
            std::cerr << "Failed to copy data for thread " << tid << " on device " << device_id
                      << "...\n";
            roctxRangePop();
            break;
        }

        // Wait for completion
        roctxMark("Stream_Synchronize");
        err = hipStreamSynchronize(stream);
        if(err != hipSuccess)
        {
            std::cerr << "Failed to synchronize stream " << stream << " with thread " << tid
                      << " on device " << device_id << "...\n";
            roctxRangePop();
            break;
        }

        roctxRangePop();

        if(sigint_received)
        {
            break;
        }

        if(iteration_delay.count() > 0) std::this_thread::sleep_for(iteration_delay);
        iter++;
    }

    {
        // compose string first to avoid multithreaded handling of cout << operator
        auto msg = std::stringstream{};
        msg << "Kernel execution loop completed " << iter << " iterations for thread " << tid
            << " on device " << device_id << "\n";
        std::cout << msg.str();
    }

    HIP_ASSERT(hipStreamDestroy(stream));
    // Cleanup
    HIP_ASSERT(hipHostFree(h_data));
    HIP_ASSERT(hipFree(d_data));
}

int
main(int argc, char** argv)
{
    // Install signal handler for SIGINT and SIGWINCH
    std::signal(SIGINT, attachment_test_signal_handler);
    std::signal(SIGWINCH, attachment_test_signal_handler);

    constexpr auto default_iteration_delay = std::chrono::milliseconds{50};
    auto           iteration_delay         = default_iteration_delay;

    size_t nthreads{8};
    int    ndevices{0};
    bool   fork_child{false};
    bool   fork_child_after_init{false};
    int    positional{0};
    for(int i = 1; i < argc; ++i)
    {
        auto arg = std::string_view{argv[i]};
        if(arg == "--fork-child")
        {
            fork_child = true;
        }
        else if(arg == "--fork-child-after-init")
        {
            fork_child_after_init = true;
        }
        else if(arg == "--delay-msec")
        {
            if(++i == argc)
            {
                std::cerr << "--delay-msec requires a non-negative integer\n";
                return EXIT_FAILURE;
            }
            auto                           value = std::string_view{argv[i]};
            std::chrono::milliseconds::rep delay = 0;
            const auto                     end   = value.data() + value.size();
            auto [ptr, error]                    = std::from_chars(value.data(), end, delay);
            if(error != std::errc{} || ptr != end || delay < 0)
            {
                std::cerr << "Invalid --delay-msec value '" << value
                          << "': expected a non-negative integer\n";
                return EXIT_FAILURE;
            }
            iteration_delay = std::chrono::milliseconds{delay};
        }
        else if(arg == "?" || arg == "-h" || arg == "--help")
        {
            std::cerr << "usage: attachment-test [--fork-child|--fork-child-after-init] "
                         "[--delay-msec N] [NUM_THREADS ("
                      << nthreads << ")] [NUM_DEVICES (" << ndevices << ")]\n"
                      << "  --delay-msec N  Delay between iterations in milliseconds (default: "
                      << default_iteration_delay.count() << ")\n";
            return EXIT_SUCCESS;
        }
        else if(positional == 0)
        {
            nthreads = std::atoll(argv[i]);
            ++positional;
        }
        else if(positional == 1)
        {
            ndevices = std::stoi(argv[i]);
            ++positional;
        }
    }

    if(fork_child && fork_child_after_init)
    {
        std::cerr << "--fork-child and --fork-child-after-init are mutually exclusive\n";
        return 1;
    }

    // Fork a child process before HIP initialization so each process gets a
    // clean HIP context. Used by the attach-tree test to exercise --attach-children.
    auto child_processes = std::vector<std::pair<pid_t, int>>{};
    if(fork_child)
    {
        auto child_pid = fork();
        if(child_pid < 0)
        {
            std::cerr << "fork failed\n";
            return 1;
        }
        if(child_pid > 0) child_processes.emplace_back(child_pid, SIGINT);
    }

    std::cout << "Attachment test app started with PID: " << getpid() << std::endl;

    // Initialize HIP
    int device_count = 0;
    HIP_ASSERT(hipGetDeviceCount(&device_count));
    if(device_count == 0)
    {
        std::cerr << "No HIP devices found or error getting device count" << std::endl;
        return 1;
    }

    // Only the exec child initializes a new HIP runtime and attach listener. The
    // fork-only child does not use any of the inherited runtime state.
    if(fork_child_after_init)
    {
        auto fork_only_pid = fork();
        if(fork_only_pid < 0)
        {
            std::cerr << "fork after HIP initialization failed\n";
            return 1;
        }
        if(fork_only_pid == 0)
        {
            while(true)
                pause();
        }
        child_processes.emplace_back(fork_only_pid, SIGKILL);

        auto exec_child_pid = fork();
        if(exec_child_pid < 0)
        {
            std::cerr << "fork for exec child failed\n";
            kill(fork_only_pid, SIGKILL);
            waitpid(fork_only_pid, nullptr, 0);
            return 1;
        }
        if(exec_child_pid == 0)
        {
            execl(argv[0], argv[0], "1", "1", nullptr);
            _exit(1);
        }
        child_processes.emplace_back(exec_child_pid, SIGKILL);
    }

    // Default ndevices to device_count. Ensure that we do not use more devices than are available
    ndevices = ndevices == 0 ? device_count : ndevices;
    if(ndevices > device_count)
    {
        std::cout << "Using " << device_count << " HIP devices instead of the requested "
                  << ndevices << "\n";
        ndevices = device_count;
    }

    auto _threads = std::vector<std::thread>{};
    _threads.reserve(nthreads);

    for(size_t i = 0; i < nthreads; ++i)
        _threads.emplace_back(execute_kernels, i, i % ndevices, iteration_delay);
    for(auto& itr : _threads)
        itr.join();

    if(sigwinch_received)
    {
        std::cout << "Attachment test process " << getpid() << " received signal " << SIGWINCH
                  << "\n";
    }
    if(const auto* forwarding_test = std::getenv("ROCPROFILER_TEST_FORWARDING"))
    {
        std::cout << "Attachment test observed ROCPROFILER_TEST_FORWARDING=" << forwarding_test
                  << "\n";
    }
    std::cout << "Attachment test app finished" << std::endl;

    for(const auto& [child_pid, shutdown_signal] : child_processes)
    {
        kill(child_pid, shutdown_signal);
        int child_status = 0;
        waitpid(child_pid, &child_status, 0);
        if(shutdown_signal == SIGINT && child_status != 0)
        {
            std::cout << "Child process " << child_pid
                      << " returned non-zero status: " << child_status << std::endl;
            return 1;
        }
    }

    return 0;
}
