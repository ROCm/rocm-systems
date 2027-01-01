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

#include <dlfcn.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>

int
main(int argc, char** argv)
{
    if(argc < 2) return 2;
    const bool  late          = std::string{argv[1]} == "--late";
    int         library_index = late ? 2 : 1;
    void*       undef_handle  = nullptr;
    std::string late_path;
    if(late)
    {
        std::cout << "READY\n" << std::flush;
        std::string command;
        if(!std::getline(std::cin, command) || command.compare(0, 5, "load ") != 0) return 1;
        late_path = command.substr(5);
    }
    else if(std::string{argv[1]} == "--with-undef")
    {
        if(argc < 4) return 2;
        undef_handle = ::dlopen(argv[2], RTLD_NOW | RTLD_LOCAL);
        if(undef_handle == nullptr) return 1;
        using setter_t  = uint64_t (*)(uint64_t);
        void*    symbol = ::dlsym(undef_handle, "rcot_test_set_inactive_seq");
        setter_t setter = nullptr;
        static_assert(sizeof(setter) == sizeof(symbol), "function pointer size");
        std::memcpy(&setter, &symbol, sizeof(setter));
        if(setter != nullptr)
        {
            const std::string observed = std::to_string(setter(42));
            if(::setenv("RCOT_TEST_INACTIVE_SEQ", observed.c_str(), 1) != 0) return 1;
        }
        library_index = 3;
    }
    const char* path   = late ? late_path.c_str() : argv[library_index];
    void*       handle = ::dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if(handle == nullptr)
    {
        std::cerr << ::dlerror() << '\n';
        if(undef_handle != nullptr) (void) ::dlclose(undef_handle);
        return 1;
    }

    const int   fd      = ::open(path, O_RDONLY | O_CLOEXEC);
    struct stat statbuf = {};
    if(fd < 0 || ::fstat(fd, &statbuf) != 0 || statbuf.st_size <= 0) return 1;
    const size_t data_size = static_cast<size_t>(statbuf.st_size);
    void*        data_map  = ::mmap(nullptr, data_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if(::close(fd) != 0 || data_map == MAP_FAILED) return 1;

    using entry_t  = int (*)(int, char**);
    void*   symbol = ::dlsym(handle, "rcot_fixture_main");
    entry_t entry  = nullptr;
    static_assert(sizeof(entry) == sizeof(symbol), "unsupported function pointer size");
    std::memcpy(&entry, &symbol, sizeof(entry));
    if(entry == nullptr) return 1;
    const int result =
        late ? entry(argc - 1, argv + 1) : entry(argc - library_index, argv + library_index);
    const int close_result = ::dlclose(handle);
    const int unmap_result = ::munmap(data_map, data_size);
    if(undef_handle != nullptr && ::dlclose(undef_handle) != 0) return 1;
    return close_result == 0 && unmap_result == 0 ? result : 1;
}
