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

#pragma once

#include "lib/common/filesystem.hpp"

#include <sys/types.h>

#include <cerrno>
#include <fstream>
#include <string>
#include <system_error>

namespace rocprofiler
{
namespace rocattach
{
struct attach_thread_scan_result
{
    pid_t           tid = -1;
    std::error_code error;
};

// An incomplete scan cannot establish that the listener is missing, but it can
// still find the listener if another thread's comm file is unreadable.
inline attach_thread_scan_result
scan_attach_thread(const common::filesystem::path& task_dir)
{
    namespace fs = common::filesystem;

    std::error_code traversal_error;
    std::error_code inspection_error;
    for(auto itr = fs::directory_iterator(task_dir, traversal_error);
        !traversal_error && itr != fs::directory_iterator{};
        itr.increment(traversal_error))
    {
        // A thread can exit between enumeration and opening or reading its comm file.
        auto comm_path = itr->path() / "comm";
        auto name      = std::string{};
        errno          = 0;
        auto comm_file = std::ifstream{comm_path};
        auto opened    = comm_file.is_open();
        if(opened) errno = 0;
        if(!opened || !std::getline(comm_file, name))
        {
            const auto code = errno;
            if(code != ENOENT && code != ESRCH && !inspection_error)
                inspection_error = code != 0 ? std::error_code{code, std::generic_category()}
                                             : std::make_error_code(std::errc::io_error);
            continue;
        }

        if(name == "rocp-bg-attach")
            return {static_cast<pid_t>(std::stoi(itr->path().filename().string())), {}};
    }

    if(traversal_error) return {-1, traversal_error};
    if(inspection_error) return {-1, inspection_error};

    if(!fs::exists(task_dir, traversal_error) && !traversal_error)
        traversal_error = std::make_error_code(std::errc::no_such_file_or_directory);

    return {-1, traversal_error};
}
}  // namespace rocattach
}  // namespace rocprofiler
