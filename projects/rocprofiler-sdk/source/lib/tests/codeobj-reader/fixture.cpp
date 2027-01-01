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
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
// THE SOFTWARE.

#include "fixture.hpp"

extern "C" {
#if defined(RCOT_FIXTURE_LARGE_BSS)
__attribute__((used)) volatile uint8_t rcot_fixture_large_bss[64 * 1024] = {};
#endif
#if defined(RCOT_FIXTURE_PAGE_REGISTRY)
__attribute__((section(".bss.rcot_registry"), aligned(4096))) rcot_registry_page _rcot_page = {};
asm(".globl _amdgpu_code_object_registry\n"
    ".type _amdgpu_code_object_registry,@object\n"
    ".set _amdgpu_code_object_registry, _rcot_page + 4088\n");
#else
RCOT_FIXTURE_REGISTRY_VISIBILITY RCOT_FIXTURE_REGISTRY_SECTION struct amd_code_object_registry_v1
    _amdgpu_code_object_registry = {};
#endif
__attribute__((visibility("default"))) struct r_debug _amdgpu_r_debug = {};
#if defined(RCOT_FIXTURE_INACTIVE_R_DEBUG)
__attribute__((
    visibility("hidden"))) struct amd_code_object_registry_v1 _rcot_fallback_registry = {};
#endif
}

using rcot_test::elf_size;
using rcot_test::fixture;

#if defined(RCOT_FIXTURE_SHARED)
extern "C" __attribute__((visibility("default"))) int
rcot_fixture_main(int argc, char** argv)
#else
int
main(int argc, char** argv)
#endif
{
    if((argc != 3 && argc != 5) || std::string{argv[1]} != "--file" ||
       (argc == 5 && std::string{argv[3]} != "--map-elf"))
    {
        std::cerr << "usage: fixture --file PATH [--map-elf PATH]\n";
        return 2;
    }

    try
    {
        fixture target;
        target.initialize(argv[2]);
        if(argc == 5) target.map_extra(argv[4]);
#if defined(RCOT_FIXTURE_INACTIVE_R_DEBUG)
        _rcot_fallback_registry      = _amdgpu_code_object_registry;
        _amdgpu_code_object_registry = {};
        _amdgpu_r_debug.r_ldbase     = as_address(&_rcot_fallback_registry);
#elif !defined(RCOT_FIXTURE_NO_REGISTRY) && !defined(RCOT_FIXTURE_LARGE_BSS)
        _amdgpu_r_debug.r_ldbase = as_address(&_amdgpu_code_object_registry);
#endif
        std::cout << "READY\n" << std::flush;

        std::string line;
        while(std::getline(std::cin, line))
        {
            if(line == "quit") break;
            if(line == "extend")
                target.extend_entries();
            else if(line == "rewrite_file")
                target.rewrite_file();
            else if(line == "reuse_memory")
                target.reuse_memory();
            else if(line == "free_memory")
                target.free_memory();
            else if(line == "whole_file")
                target.whole_file_uri();
            else if(line == "non_elf")
                target.replace_memory(std::vector<uint8_t>(elf_size, 0x5a));
            else if(line == "wrong_machine")
            {
                auto           bytes   = rcot_test::make_elf(1);
                const uint16_t machine = EM_X86_64;
                std::memcpy(
                    bytes.data() + offsetof(Elf64_Ehdr, e_machine), &machine, sizeof(machine));
                target.replace_memory(bytes);
            }
            else if(line == "long_valid_uri")
                target.long_valid_uri();
            else if(line == "page_boundary_uri")
                target.page_boundary_uri();
            else if(line.compare(0, 13, "uri_absolute ") == 0)
                target.replace_file_uri(line.substr(13));
            else if(line == "flags")
                target.set_flags();
            else if(line == "registry_is_anonymous")
            {
                std::cout << (target.registry_is_anonymous() ? "YES\n" : "NO\n") << std::flush;
                continue;
            }
            else if(line == "registry_address")
            {
                std::cout << std::hex << as_address(&_amdgpu_code_object_registry) << std::dec
                          << '\n'
                          << std::flush;
                continue;
            }
            else if(line == "deny_access")
            {
                if(::prctl(PR_SET_DUMPABLE, 0, 0, 0, 0) != 0)
                    throw std::runtime_error("prctl failed");
            }
            else if(line.compare(0, 11, "uri_suffix ") == 0)
                target.malformed_uri(line.substr(11));
            else if(line.compare(0, 17, "init_churn_start ") == 0)
                target.start_writers(1, static_cast<unsigned>(std::stoul(line.substr(17))), true);
            else if(line.compare(0, 5, "grow ") == 0)
                target.grow_entries(std::stoul(line.substr(5)));
            else if(line.compare(0, 12, "churn_start ") == 0)
            {
                const auto args      = line.substr(12);
                const auto separator = args.find(' ');
                target.start_writers(
                    static_cast<unsigned>(std::stoul(args.substr(0, separator))),
                    separator == std::string::npos
                        ? 100
                        : static_cast<unsigned>(std::stoul(args.substr(separator + 1))));
            }
            else if(line == "churn_stop")
            {
                target.stop_writers();
                if(target.writer_failed()) throw std::runtime_error("writer failed");
            }
            else if(line.compare(0, 7, "verify ") == 0)
            {
                std::cout << (target.verify(line.substr(7)) ? "YES\n" : "NO\n") << std::flush;
                continue;
            }
            else if(line == "inactive_seq")
            {
                const char* observed = std::getenv("RCOT_TEST_INACTIVE_SEQ");
                if(observed == nullptr)
                    throw std::runtime_error("inactive registry is unavailable");
                std::cout << observed << '\n' << std::flush;
                continue;
            }
            else
                target.corrupt(line);
            std::cout << "OK\n" << std::flush;
        }
        target.stop_writers();
        return 0;
    } catch(const std::exception& error)
    {
        std::cerr << "fixture failure: " << error.what() << '\n';
        return 1;
    }
}
