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
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#include <rocprofiler-sdk/registration.h>

#include <dlfcn.h>

#include <cstdlib>
#include <iostream>
#include <string_view>

extern "C" rocprofiler_status_t
rocprofiler_load_attachment_tool(const char*);

extern "C" rocprofiler_status_t
rocprofiler_attach();

extern "C" rocprofiler_status_t
rocprofiler_detach();

namespace
{
bool
load_register()
{
    auto* handle = dlopen("librocprofiler-register.so", RTLD_GLOBAL | RTLD_LAZY);
    if(handle != nullptr) return true;

    std::cerr << "Direct attachment lifecycle test FAILED: could not load "
                 "rocprofiler-register: "
              << dlerror() << '\n';
    return false;
}

bool
configure_anytime_client(const char* tool_path)
{
    auto* handle = dlopen(tool_path, RTLD_LOCAL | RTLD_LAZY);
    if(handle == nullptr)
    {
        std::cerr << "Direct attachment lifecycle test FAILED: could not load "
                     "anytime tool: "
                  << dlerror() << '\n';
        return false;
    }

    auto configure         = rocprofiler_configure_func_t{};
    *(void**) (&configure) = dlsym(handle, "rocprofiler_configure");
    if(configure == nullptr || rocprofiler_force_configure(configure) != ROCPROFILER_STATUS_SUCCESS)
    {
        std::cerr << "Direct attachment lifecycle test FAILED: anytime "
                     "configuration failed\n";
        return false;
    }

    setenv("ROCP_TOOL_LIBRARIES", tool_path, 1);
    setenv("ROCPROFILER_TEST_EXPECT_CLIENT_PRIORITY", "1", 1);
    return true;
}

bool
verify_declined_tool_retained(const char* tool_path)
{
    auto* handle = dlopen(tool_path, RTLD_LOCAL | RTLD_LAZY | RTLD_NOLOAD);
    if(handle == nullptr)
    {
        std::cerr << "Direct attachment lifecycle test FAILED: declined tool was unloaded\n";
        return false;
    }

    using callback_registered_t = int (*)();
    auto callback_registered    = callback_registered_t{};
    *(void**) (&callback_registered) =
        dlsym(handle, "rocprofiler_test_declined_intercept_callback_registered");
    auto retained = (callback_registered != nullptr && callback_registered() == 1);
    dlclose(handle);

    if(!retained)
        std::cerr << "Direct attachment lifecycle test FAILED: declined tool callback "
                     "was not retained safely\n";
    return retained;
}
}  // namespace

int
main(int argc, char** argv)
{
    if(argc != 2 && argc != 3 && argc != 4)
    {
        std::cerr << "usage: direct-attachment-lifecycle [ANYTIME_TOOL] ATTACHMENT_TOOL\n";
        return 1;
    }

    if(!load_register()) return 1;

    const auto expect_decline = (argc == 3 && std::string_view{argv[1]} == "--expect-decline");
    const auto expect_declined_retained =
        (argc == 3 && std::string_view{argv[1]} == "--expect-declined-retained");
    const auto expect_callbackless =
        (argc == 3 && std::string_view{argv[1]} == "--expect-callbackless");
    const auto decline_then_attach =
        (argc == 4 && std::string_view{argv[1]} == "--decline-then-attach");
    if(argc == 4 && !decline_then_attach) return 1;
    const auto* attachment_tool = argv[argc - 1];
    setenv("ROCPROFILER_TEST_EXPECT_ATTACH_COUNT", "1", 1);
    setenv("ROCPROFILER_TEST_EXPECT_CLIENT_PRIORITY", "0", 1);

    if(argc == 3 && !expect_decline && !expect_declined_retained && !expect_callbackless &&
       !configure_anytime_client(argv[1]))
        return 1;

    if(expect_decline || expect_declined_retained || decline_then_attach)
    {
        auto load_status = rocprofiler_load_attachment_tool(argv[2]);
        if(load_status == ROCPROFILER_STATUS_ERROR_NOT_AVAILABLE)
        {
            if(expect_declined_retained && !verify_declined_tool_retained(argv[2])) return 1;
            std::cout << "Declined attachment client test PASSED\n";
            if(expect_decline || expect_declined_retained) return 0;
            setenv("ROCPROFILER_TEST_EXPECT_CLIENT_PRIORITY", "1", 1);
        }
        else
        {
            std::cerr << "Direct attachment lifecycle test FAILED: declined tool returned "
                      << load_status << '\n';
            return 1;
        }
    }

    auto load_status = rocprofiler_load_attachment_tool(attachment_tool);
    if(load_status != ROCPROFILER_STATUS_SUCCESS)
    {
        std::cerr << "Direct attachment lifecycle test FAILED: attachment tool "
                     "load failed\n";
        return 1;
    }

    using context_active_t  = int (*)();
    auto* attachment_handle = dlopen(attachment_tool, RTLD_LOCAL | RTLD_LAZY | RTLD_NOLOAD);
    auto  context_active    = context_active_t{};
    if(attachment_handle != nullptr)
        *(void**) (&context_active) =
            dlsym(attachment_handle, "rocprofiler_test_callbackless_context_active");
    if(expect_callbackless && context_active == nullptr)
    {
        std::cerr << "Direct attachment lifecycle test FAILED: callback-less "
                     "context probe was not exported\n";
        return 1;
    }

    auto check_context = [context_active](int expected, const char* phase) {
        if(context_active == nullptr || context_active() == expected) return true;
        std::cerr << "Direct attachment lifecycle test FAILED: callback-less "
                     "context had the wrong state "
                  << phase << '\n';
        return false;
    };

    const auto num_cycles = (expect_callbackless) ? 2 : 1;
    if(!check_context(0, "before attach")) return 1;
    for(int cycle = 0; cycle < num_cycles; ++cycle)
    {
        if(rocprofiler_attach() != ROCPROFILER_STATUS_SUCCESS ||
           !check_context(1, "after attach") ||
           rocprofiler_detach() != ROCPROFILER_STATUS_SUCCESS || !check_context(0, "after detach"))
        {
            std::cerr << "Direct attachment lifecycle test FAILED: attachment "
                         "lifecycle call failed in cycle "
                      << cycle + 1 << '\n';
            return 1;
        }
    }

    std::cout << "Direct attachment lifecycle test completed\n";
    return 0;
}
