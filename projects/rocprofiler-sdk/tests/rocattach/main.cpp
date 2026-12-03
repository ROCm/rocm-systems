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

#include <rocprofiler-sdk-rocattach/defines.h>
#include <rocprofiler-sdk-rocattach/rocattach.h>
#include <rocprofiler-sdk-rocattach/types.h>

#include <signal.h>
#include <stdlib.h>
#include <sys/wait.h>
#include <unistd.h>

#include <array>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <thread>

static bool
wait_for_attach_ready(pid_t pid)
{
    constexpr int max_wait_sec = 30;
    auto          task_dir     = "/proc/" + std::to_string(pid) + "/task";

    std::cout << "Waiting for rocp-bg-attach thread in PID " << pid << "...\n";
    for(int elapsed = 0; elapsed < max_wait_sec; ++elapsed)
    {
        std::error_code ec;
        for(const auto& entry : std::filesystem::directory_iterator(task_dir, ec))
        {
            if(!entry.is_directory()) continue;
            std::ifstream comm(entry.path() / "comm");
            std::string   name;
            if(std::getline(comm, name) && name == "rocp-bg-attach")
            {
                std::cout << "Attachment ready (" << elapsed << "s elapsed)\n";
                return true;
            }
        }
        std::this_thread::sleep_for(std::chrono::seconds(1));
    }
    std::cout << "Timed out after " << max_wait_sec << "s waiting for rocp-bg-attach thread\n";
    return false;
}

#define ROCATTACH_CALL(func)                                                                       \
    {                                                                                              \
        std::cout << "starting call to " #func << std::endl;                                       \
        rocattach_status_t status = func;                                                          \
        if(status != ROCATTACH_STATUS_SUCCESS)                                                     \
        {                                                                                          \
            std::cout << "error: call to " #func " returned non zero status " << status            \
                      << std::endl;                                                                \
            return 1;                                                                              \
        }                                                                                          \
        else                                                                                       \
        {                                                                                          \
            std::cout << "call to " #func " successful" << std::endl;                              \
        }                                                                                          \
    }

int
main(int argc, char** argv)
{
    if(argc < 3)
    {
        std::cout << "error: wrong number of arguments\n";
        return 1;
    }

    bool reattach                    = false;
    bool retry_failed_attach         = false;
    bool send_signal                 = false;
    bool poison_register_library_env = false;
    bool concurrent_detach           = false;
    for(int i = 3; i < argc; ++i)
    {
        std::string arg{argv[i]};
        if(arg == "--send-signal")
        {
            send_signal = true;
        }
        else if(arg == "--stale-register-library")
        {
            poison_register_library_env = true;
        }
        else if(arg == "--reattach")
        {
            reattach = true;
        }
        else if(arg == "--retry-failed-attach")
        {
            retry_failed_attach = true;
        }
        else if(arg == "--concurrent-detach")
        {
            concurrent_detach = true;
        }
        else
        {
            std::cout << "error: unknown argument " << arg << "\n";
            return 1;
        }
    }

    pid_t pid1 = fork();
    if(pid1 < 0)
    {
        std::cout << "error: Fork 1 failed.\n";
        return 1;
    }

    pid_t pid2 = 0;
    if(pid1 > 0)
    {
        // Parent process, will fork again to spawn 2 processes
        pid2 = fork();
    }

    if(pid2 < 0)
    {
        std::cout << "error: Fork 2 failed.\n";
        return 1;
    }

    if(pid1 == 0 || pid2 == 0)
    {
        // Child process
        if(poison_register_library_env)
        {
            // These values should reach the target only through rocattach's injected
            // environment buffer, not through normal fork/exec inheritance.
            unsetenv("ROCPROFILER_REGISTER_LIBRARY");
            unsetenv("ROCP_TOOL_LIBRARIES");
            unsetenv("ROCPROFILER_TEST_FORWARDING");
        }
        std::cout << "child executing " << argv[1] << std::endl;
        int ret = execl(argv[1], argv[1], nullptr);
        if(ret == -1)
        {
            std::cout << "error in execl(), errno=" << errno << std::endl;
            return 1;
        }
    }
    else
    {
        auto kill_children = [&]() {
            kill(pid1, SIGKILL);
            kill(pid2, SIGKILL);
            waitpid(pid1, nullptr, 0);
            waitpid(pid2, nullptr, 0);
        };

        // Wait for child processes to be ready for attachment
        if(!wait_for_attach_ready(pid1))
        {
            kill_children();
            return 1;
        }
        if(!wait_for_attach_ready(pid2))
        {
            kill_children();
            return 1;
        }

        setenv("ROCPROF_ATTACH_TOOL_LIBRARY", argv[2], true);
        if(poison_register_library_env)
        {
            // Model a stale host SDK path in the attaching process. The sentinel verifies
            // that other ROCPROFILER_* variables are still forwarded to the target.
            setenv("ROCPROFILER_REGISTER_LIBRARY",
                   "/tmp/rocattach-missing-librocprofiler-sdk.so.999.999.999",
                   true);
            setenv("ROCP_TOOL_LIBRARIES", "/tmp/rocattach-missing-startup-tool.so", true);
            setenv("ROCPROFILER_TEST_FORWARDING", "preserved", true);
        }

        auto attach_process = [](pid_t pid) {
            std::cout << "starting call to rocattach_attach(" << pid << ")" << std::endl;
            rocattach_status_t status = rocattach_attach(pid);
            if(status != ROCATTACH_STATUS_SUCCESS)
            {
                std::cout << "error: call to rocattach_attach(" << pid
                          << ") returned non zero status " << status << std::endl;
                return false;
            }
            std::cout << "call to rocattach_attach(" << pid << ") successful" << std::endl;
            return true;
        };

        auto detach_process = [](pid_t pid) {
            std::cout << "starting call to rocattach_detach(" << pid << ")" << std::endl;
            rocattach_status_t status = rocattach_detach(pid);
            if(status != ROCATTACH_STATUS_SUCCESS)
            {
                std::cout << "error: call to rocattach_detach(" << pid
                          << ") returned non zero status " << status << std::endl;
                return false;
            }
            std::cout << "call to rocattach_detach(" << pid << ") successful" << std::endl;
            return true;
        };

        if(retry_failed_attach)
        {
            setenv("ROCPROFILER_TEST_EXPECT_ATTACH_COUNT", "2", true);
            setenv("ROCPROFILER_TEST_EXPECT_DETACH_COUNT", "2", true);
            setenv("ROCPROFILER_TEST_FAIL_ATTACH", "1", true);

            auto expect_attach_failure = [](pid_t pid) {
                auto status = rocattach_attach(pid);
                if(status != ROCATTACH_STATUS_SUCCESS)
                {
                    std::cout << "Expected initial attachment failure for PID " << pid << std::endl;
                    return true;
                }
                std::cout << "error: initial attachment unexpectedly succeeded for PID " << pid
                          << std::endl;
                return false;
            };

            if(!expect_attach_failure(pid1) || !expect_attach_failure(pid2))
            {
                kill_children();
                return 1;
            }
            setenv("ROCPROFILER_TEST_FAIL_ATTACH", "0", true);
        }

        if(!attach_process(pid1) || !attach_process(pid2))
        {
            kill_children();
            return 1;
        }

        // Send signal to child processes after attaching
        if(send_signal)
        {
            std::cout << "Sending SIGWINCH to PID " << pid1 << "\n";
            if(kill(pid1, SIGWINCH) == -1)
            {
                std::cout << "error: Failed to send SIGWINCH signal to pid1\n";
            }
            std::cout << "Sending SIGWINCH to PID " << pid2 << "\n";
            if(kill(pid2, SIGWINCH) == -1)
            {
                std::cout << "error: Failed to send SIGWINCH signal to pid2\n";
            }
        }

        // Wait for child processes to continue executing
        std::this_thread::sleep_for(std::chrono::milliseconds(500));

        if(concurrent_detach)
        {
            auto statuses = std::array<rocattach_status_t, 2>{};
            auto first    = std::thread{[&]() { statuses[0] = rocattach_detach(pid1); }};
            auto second   = std::thread{[&]() { statuses[1] = rocattach_detach(pid1); }};
            first.join();
            second.join();
            auto successes = static_cast<int>(statuses[0] == ROCATTACH_STATUS_SUCCESS) +
                             static_cast<int>(statuses[1] == ROCATTACH_STATUS_SUCCESS);
            auto rejected =
                static_cast<int>(statuses[0] == ROCATTACH_STATUS_ERROR_INVALID_ARGUMENT) +
                static_cast<int>(statuses[1] == ROCATTACH_STATUS_ERROR_INVALID_ARGUMENT);
            if(successes != 1 || rejected != 1 || !detach_process(pid2))
            {
                std::cout << "error: concurrent detach did not serialize ownership\n";
                kill_children();
                return 1;
            }
            std::cout << "Concurrent detach test PASSED\n";
        }
        else if(!detach_process(pid1) || !detach_process(pid2))
        {
            kill_children();
            return 1;
        }

        if(reattach)
        {
            if(!attach_process(pid1) || !attach_process(pid2))
            {
                kill_children();
                return 1;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(250));
            if(!detach_process(pid1) || !detach_process(pid2))
            {
                kill_children();
                return 1;
            }
        }

        if(kill(pid1, SIGINT) == -1)
        {
            std::cout << "error: Failed to send signal SIGINT to pid1\n";
        }
        if(kill(pid2, SIGINT) == -1)
        {
            std::cout << "error: Failed to send signal SIGINT to pid2\n";
        }

        int pid1status = 0;
        waitpid(pid1, &pid1status, 0);
        int pid2status = 0;
        waitpid(pid2, &pid2status, 0);

        if(pid1status != 0)
        {
            std::cout << "error in pid1, returned non-zero status: " << pid1status;
            return 1;
        }
        if(pid2status != 0)
        {
            std::cout << "error in pid2, returned non-zero status: " << pid2status;
            return 1;
        }
    }
    return 0;
}
