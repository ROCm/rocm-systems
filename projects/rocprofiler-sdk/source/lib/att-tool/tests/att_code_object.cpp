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

#include "lib/rocprofiler-sdk-tool/att_code_object.hpp"
#include <gtest/gtest.h>
#include <cstdio>
#include <memory>

namespace
{
using rocprofiler::tool::att_remap::code_object_bytes;

TEST(att_code_object, reads_borrowed_descriptor_without_seeking_or_closing)
{
    auto file = std::unique_ptr<FILE, decltype(&std::fclose)>{std::tmpfile(), &std::fclose};
    ASSERT_NE(file, nullptr);
    const int fd = fileno(file.get());
    ASSERT_EQ(write(fd, "01234567", 8), 8);
    auto obj         = rocprofiler_callback_tracing_code_object_load_data_t{};
    obj.storage_type = ROCPROFILER_CODE_OBJECT_STORAGE_TYPE_FILE;
    obj.storage_file = fd;
    obj.uri          = "file:///unlinked#offset=2&size=3";
    auto data        = code_object_bytes(obj);
    ASSERT_TRUE(data);
    EXPECT_EQ(*data, (std::vector<uint8_t>{'2', '3', '4'}));
    EXPECT_EQ(lseek(fd, 0, SEEK_CUR), 8);
    obj.uri = "file:///unlinked#offset=0x6";
    data    = code_object_bytes(obj);
    ASSERT_TRUE(data);
    EXPECT_EQ(*data, (std::vector<uint8_t>{'6', '7'}));
    for(const auto* uri : {"file:///unlinked#offset=7&size=2",
                           "file:///unlinked#offset=bad",
                           "file:///unlinked#offset=9",
                           "file:///unlinked#size=-1"})
    {
        obj.uri = uri;
        EXPECT_FALSE(code_object_bytes(obj)) << uri;
    }
}

TEST(att_code_object, reads_uri_when_descriptor_is_unavailable)
{
    auto file = std::unique_ptr<FILE, decltype(&std::fclose)>{std::tmpfile(), &std::fclose};
    ASSERT_NE(file, nullptr);
    ASSERT_EQ(write(fileno(file.get()), "xyz", 3), 3);
    const auto uri   = "file:///proc/self/fd/" + std::to_string(fileno(file.get())) + "#size=2";
    auto       obj   = rocprofiler_callback_tracing_code_object_load_data_t{};
    obj.storage_type = ROCPROFILER_CODE_OBJECT_STORAGE_TYPE_FILE;
    obj.storage_file = -1;
    obj.uri          = uri.c_str();
    const auto data  = code_object_bytes(obj);
    ASSERT_TRUE(data);
    EXPECT_EQ(*data, (std::vector<uint8_t>{'x', 'y'}));
}
}  // namespace
