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
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
// THE SOFTWARE.

#include "registry.h"

#include <cstdio>
#include <cstring>

#if defined(RCOT_FUNCTION_REGISTRY)
extern "C" __attribute__((visibility("default"))) int
_amdgpu_code_object_registry()
{
    return 0;
}
#elif defined(RCOT_ZERO_REGISTRY) || defined(RCOT_EMPTY_REGISTRY)
extern "C"
{
#    if defined(RCOT_EMPTY_REGISTRY)
__attribute__((
    visibility("default"))) struct amd_code_object_registry_v1 _amdgpu_code_object_registry = {
    AMD_CODE_OBJECT_REGISTRY_MAGIC,
    AMD_CODE_OBJECT_REGISTRY_VERSION,
    sizeof(amd_code_object_registry_entry_v1),
    0,
    0,
    0,
    0};
#    else
__attribute__((
    visibility("default"))) struct amd_code_object_registry_v1 _amdgpu_code_object_registry = {};
__attribute__((visibility("default"))) uint64_t
rcot_test_set_inactive_seq(uint64_t value)
{
    _amdgpu_code_object_registry.seq = value;
    return _amdgpu_code_object_registry.seq;
}
#    endif
}
#else
extern "C" struct amd_code_object_registry_v1 _amdgpu_code_object_registry
    __attribute__((weak, visibility("default")));
#endif
#if defined(RCOT_FUNCTION_REGISTRY)
volatile const void* fixture_undefined_symbol = nullptr;
#else
volatile const void* fixture_undefined_symbol = &_amdgpu_code_object_registry;
#endif

extern "C" __attribute__((visibility("default"))) int
rcot_fixture_main(int, char**)
{
    std::puts("READY");
    (void) std::fflush(stdout);
    char line[4096];
    while(std::fgets(line, sizeof(line), stdin) != nullptr)
    {
        if(std::strcmp(line, "quit\n") == 0) return 0;
#if defined(RCOT_ZERO_REGISTRY)
        if(std::strcmp(line, "inactive_seq\n") == 0)
        {
            _amdgpu_code_object_registry.seq = 42;
            std::printf("%llu\n",
                        static_cast<unsigned long long>(_amdgpu_code_object_registry.seq));
            (void) std::fflush(stdout);
            continue;
        }
#endif
        std::puts("ERR");
        (void) std::fflush(stdout);
    }
    return 0;
}

#if defined(RCOT_FUNCTION_EXECUTABLE)
int
main(int argc, char** argv)
{
    return rcot_fixture_main(argc, argv);
}
#endif
