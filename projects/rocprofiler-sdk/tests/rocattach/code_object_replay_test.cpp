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

#include <rocprofiler-sdk/rocprofiler.h>

#include <dlfcn.h>

#include <cstdint>
#include <cstdlib>
#include <iostream>

namespace
{
template <typename Tp>
Tp
load_symbol(void* handle, const char* name)
{
    auto value         = Tp{};
    *(void**) (&value) = dlsym(handle, name);
    return value;
}

bool
check_metadata_counts(void* tool, const char* phase, uint64_t* code_objects, uint64_t* symbols)
{
    using count_t          = uint64_t (*)();
    auto code_object_count = load_symbol<count_t>(tool, "rocprofiler_test_code_object_load_count");
    auto kernel_symbol_count =
        load_symbol<count_t>(tool, "rocprofiler_test_kernel_symbol_load_count");
    if(code_object_count == nullptr || kernel_symbol_count == nullptr)
    {
        std::cerr << "Code-object replay test FAILED: missing count symbol " << phase << '\n';
        return false;
    }

    *code_objects = code_object_count();
    *symbols      = kernel_symbol_count();
    if(*code_objects == 0 || *symbols == 0)
    {
        std::cerr << "Code-object replay test FAILED: missing metadata " << phase
                  << " (code_objects=" << *code_objects << ", symbols=" << *symbols << ")\n";
        return false;
    }
    return true;
}
}  // namespace

int
main(int argc, char** argv)
{
    if(argc != 4)
    {
        std::cerr << "usage: code-object-replay-test KERNELS STARTUP_TOOL ATTACHMENT_TOOL\n";
        return 1;
    }

    const auto* kernels_path         = argv[1];
    const auto* startup_tool_path    = argv[2];
    const auto* attachment_tool_path = argv[3];

    setenv("ROCP_TOOL_ATTACH", "1", 1);
    setenv("ROCP_TOOL_LIBRARIES", startup_tool_path, 1);

    auto* register_handle = dlopen("librocprofiler-register.so", RTLD_GLOBAL | RTLD_LAZY);
    if(register_handle == nullptr)
    {
        std::cerr << "Code-object replay test FAILED: could not load rocprofiler-register: "
                  << dlerror() << '\n';
        return 1;
    }

    auto* kernels = dlopen(kernels_path, RTLD_GLOBAL | RTLD_NOW);
    if(kernels == nullptr)
    {
        std::cerr << "Code-object replay test FAILED: could not load kernels: " << dlerror()
                  << '\n';
        return 1;
    }

    using stream_count_func_t = int (*)(int);
    using stream_func_t       = int (*)();
    auto create_streams  = load_symbol<stream_count_func_t>(kernels, "hip_kernels_create_streams");
    auto launch          = load_symbol<stream_count_func_t>(kernels, "hip_kernels_launch");
    auto synchronize     = load_symbol<stream_func_t>(kernels, "hip_kernels_synchronize");
    auto destroy_streams = load_symbol<stream_func_t>(kernels, "hip_kernels_destroy_streams");
    if(create_streams == nullptr || launch == nullptr || synchronize == nullptr ||
       destroy_streams == nullptr || create_streams(1) != 0 || launch(0) != 0 || synchronize() != 0)
        return 1;

    auto* startup_tool         = dlopen(startup_tool_path, RTLD_LOCAL | RTLD_LAZY | RTLD_NOLOAD);
    auto  startup_code_objects = uint64_t{0};
    auto  startup_symbols      = uint64_t{0};
    if(startup_tool == nullptr ||
       !check_metadata_counts(
           startup_tool, "for startup client", &startup_code_objects, &startup_symbols))
        return 1;

    using load_attachment_tool_t = rocprofiler_status_t (*)(const char*);
    using attachment_op_t        = rocprofiler_status_t (*)();
    auto load_attachment_tool =
        load_symbol<load_attachment_tool_t>(RTLD_DEFAULT, "rocprofiler_load_attachment_tool");
    auto attach = load_symbol<attachment_op_t>(RTLD_DEFAULT, "rocprofiler_attach");
    auto detach = load_symbol<attachment_op_t>(RTLD_DEFAULT, "rocprofiler_detach");
    if(load_attachment_tool == nullptr || attach == nullptr || detach == nullptr ||
       load_attachment_tool(attachment_tool_path) != ROCPROFILER_STATUS_SUCCESS ||
       attach() != ROCPROFILER_STATUS_SUCCESS)
    {
        std::cerr << "Code-object replay test FAILED: attachment setup failed\n";
        return 1;
    }

    auto* attachment_tool = dlopen(attachment_tool_path, RTLD_LOCAL | RTLD_LAZY | RTLD_NOLOAD);
    auto  attachment_code_objects = uint64_t{0};
    auto  attachment_symbols      = uint64_t{0};
    if(attachment_tool == nullptr ||
       !check_metadata_counts(attachment_tool,
                              "for attachment client",
                              &attachment_code_objects,
                              &attachment_symbols) ||
       detach() != ROCPROFILER_STATUS_SUCCESS)
        return 1;

    if(attach() != ROCPROFILER_STATUS_SUCCESS || detach() != ROCPROFILER_STATUS_SUCCESS) return 1;

    auto reattach_code_objects = uint64_t{0};
    auto reattach_symbols      = uint64_t{0};
    if(!check_metadata_counts(
           attachment_tool, "after reattachment", &reattach_code_objects, &reattach_symbols) ||
       reattach_code_objects != attachment_code_objects || reattach_symbols != attachment_symbols)
    {
        std::cerr << "Code-object replay test FAILED: duplicate metadata on reattachment\n";
        return 1;
    }

    if(destroy_streams() != 0) return 1;

    std::cout << "Code-object replay test PASSED: startup=" << startup_code_objects << '/'
              << startup_symbols << ", attachment=" << attachment_code_objects << '/'
              << attachment_symbols << '\n';
    return 0;
}
