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

#include <rocprofiler-sdk/experimental/registration.h>
#include <rocprofiler-sdk/registration.h>
#include <rocprofiler-sdk/version.h>

#include <dlfcn.h>
#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <iostream>
#include <limits>
#include <string>

namespace
{
struct remove_path
{
    std::string path = {};
    ~remove_path() { std::remove(path.c_str()); }
};
}  // namespace

int
main(int argc, char** argv)
{
    if(argc != 2)
    {
        std::cerr << "Usage: " << argv[0] << " <rocprofiler-sdk-tool>\n";
        return 1;
    }

    auto* handle = dlopen(argv[1], RTLD_LOCAL | RTLD_LAZY);
    if(handle == nullptr)
    {
        std::cerr << "Tool attach error test FAILED: could not load tool: " << dlerror() << '\n';
        return 1;
    }

    auto configure_attach         = rocprofiler_configure_attach_func_t{};
    *(void**) (&configure_attach) = dlsym(handle, "rocprofiler_configure_attach");
    if(configure_attach == nullptr)
    {
        std::cerr << "Tool attach error test FAILED: configure_attach was not exported\n";
        return 1;
    }

    auto  client_id = rocprofiler_client_id_t{};
    auto* result = configure_attach(ROCPROFILER_VERSION, ROCPROFILER_VERSION_STRING, 0, &client_id);
    if(result == nullptr || result->tool_attach == nullptr)
    {
        std::cerr << "Tool attach error test FAILED: tool_attach was not provided\n";
        return 1;
    }

    auto session_path =
        std::string{"/tmp/rocprofv3_attach_"} + std::to_string(getpid()) + ".session";
    auto cleanup = remove_path{session_path};

    auto invalid_context = rocprofiler_context_id_t{.handle = std::numeric_limits<uint64_t>::max()};
    if(result->tool_attach(nullptr, &invalid_context, 1, result->tool_data) == 0)
    {
        std::cerr << "Tool attach error test FAILED: invalid context was accepted\n";
        return 1;
    }

    dlclose(handle);
    std::cout << "Tool attach error test PASSED: invalid context rejected without aborting\n";
    return 0;
}
