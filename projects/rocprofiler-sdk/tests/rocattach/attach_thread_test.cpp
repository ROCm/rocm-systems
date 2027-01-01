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

#include "lib/rocprofiler-sdk-rocattach/attach_thread.hpp"
#include "lib/common/filesystem.hpp"
#include "lib/common/scope_destructor.hpp"

#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <string_view>
#include <system_error>

namespace
{
namespace fs = rocprofiler::common::filesystem;

bool
write_comm(const fs::path& path, std::string_view contents)
{
    auto file = std::ofstream{path};
    file << contents;
    file.close();
    return static_cast<bool>(file);
}

int
fail(std::string_view message)
{
    std::cerr << "Test FAILED: " << message << '\n';
    return EXIT_FAILURE;
}
}  // namespace

int
main()
{
    auto  task_template = (fs::temp_directory_path() / "rocattach-task-XXXXXX").string();
    auto* directory     = ::mkdtemp(task_template.data());
    if(!directory) return fail("could not create fixture directory");

    auto task_dir = fs::path{directory};
    auto cleanup  = rocprofiler::common::scope_destructor{[&]() {
        std::error_code error;
        fs::remove_all(task_dir, error);
    }};

    fs::create_directory(task_dir / "101");
    fs::create_directory(task_dir / "102");

    // Put the failed read first in the actual traversal order without assuming
    // that the filesystem enumerates numeric TIDs in order.
    auto itr      = fs::directory_iterator(task_dir);
    auto bad_comm = itr->path() / "comm";
    ++itr;
    auto candidate_tid  = std::stoi(itr->path().filename().string());
    auto candidate_comm = itr->path() / "comm";
    if(!write_comm(bad_comm, "") || !write_comm(candidate_comm, "rocp-bg-attach\n"))
        return fail("could not prepare comm files");

    using rocprofiler::rocattach::scan_attach_thread;
    auto found = scan_attach_thread(task_dir);
    if(found.tid != candidate_tid || found.error)
        return fail("failed read prevented discovery of the later listener");

    if(!write_comm(candidate_comm, "worker\n")) return fail("could not replace listener comm");
    auto incomplete = scan_attach_thread(task_dir);
    if(incomplete.tid != -1 || incomplete.error != std::errc::io_error)
        return fail("incomplete scan was not reported as a read error");

    if(!write_comm(bad_comm, "application\n")) return fail("could not repair comm file");
    auto listenerless = scan_attach_thread(task_dir);
    if(listenerless.tid != -1 || listenerless.error)
        return fail("complete scan did not report a missing listener");

    return EXIT_SUCCESS;
}
