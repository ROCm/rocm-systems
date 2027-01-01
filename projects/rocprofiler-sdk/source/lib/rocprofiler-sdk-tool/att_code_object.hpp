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

#pragma once

#include "lib/common/scope_destructor.hpp"

#include <rocprofiler-sdk/callback_tracing.h>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace rocprofiler
{
namespace tool
{
namespace att_remap
{
inline std::string
percent_decode(const std::string& s)
{
    auto out = std::string{};
    for(size_t i = 0; i < s.size(); ++i)
    {
        if(s[i] == '%' && i + 2 < s.size() &&
           std::isxdigit(static_cast<unsigned char>(s[i + 1])) != 0 &&
           std::isxdigit(static_cast<unsigned char>(s[i + 2])) != 0)
        {
            out += static_cast<char>(std::stoi(s.substr(i + 1, 2), nullptr, 16));
            i += 2;
        }
        else
            out += s[i];
    }
    return out;
}

// Read the URI range through the loader's borrowed descriptor without changing
// its file position. Only the fallback descriptor opened here belongs to us.
inline std::optional<std::vector<uint8_t>>
code_object_bytes(const rocprofiler_callback_tracing_code_object_load_data_t& code_object)
{
    if(code_object.storage_type == ROCPROFILER_CODE_OBJECT_STORAGE_TYPE_MEMORY)
    {
        if(code_object.memory_base == 0 || code_object.memory_size == 0) return std::nullopt;
        // NOLINTNEXTLINE(performance-no-int-to-ptr)
        const auto* begin = reinterpret_cast<const uint8_t*>(code_object.memory_base);
        return std::vector<uint8_t>(begin, begin + code_object.memory_size);
    }
    if(code_object.storage_type != ROCPROFILER_CODE_OBJECT_STORAGE_TYPE_FILE) return std::nullopt;

    constexpr auto prefix = std::string_view{"file://"};
    auto           text   = std::string{(code_object.uri != nullptr) ? code_object.uri : ""};
    if(text.compare(0, prefix.size(), prefix) != 0) return std::nullopt;
    text = text.substr(prefix.size());

    uint64_t offset = 0;
    uint64_t size   = 0;
    if(auto hash = text.find('#'); hash != std::string::npos)
    {
        auto fragment = text.substr(hash + 1);
        text          = text.substr(0, hash);
        for(size_t pos = 0; pos <= fragment.size();)
        {
            auto end   = std::min(fragment.find('&', pos), fragment.size());
            auto field = fragment.substr(pos, end - pos);
            auto eq    = field.find('=');
            if(eq != std::string::npos)
            {
                auto        key    = field.substr(0, eq);
                const auto* first  = field.c_str() + eq + 1;
                char*       endptr = nullptr;
                errno              = 0;
                auto value         = std::strtoull(first, &endptr, 0);
                if((key == "offset" || key == "size") &&
                   (errno != 0 || endptr == first || *endptr != 0 || *first == '-'))
                    return std::nullopt;
                if(key == "offset") offset = value;
                if(key == "size") size = value;
            }
            pos = end + 1;
        }
    }

    auto        fd    = code_object.storage_file;
    struct stat st    = {};
    const bool  owned = fd < 0 || fstat(fd, &st) != 0;
    if(owned) fd = open(percent_decode(text).c_str(), O_RDONLY | O_CLOEXEC);
    if(fd < 0) return std::nullopt;
    auto close_file = common::scope_destructor{[fd, owned] {
        if(owned) close(fd);
    }};
    if(owned && fstat(fd, &st) != 0) return std::nullopt;
    if(st.st_size <= 0) return std::nullopt;
    const auto file_size = static_cast<uint64_t>(st.st_size);
    if(offset >= file_size || size > file_size - offset) return std::nullopt;
    if(size == 0) size = file_size - offset;
    auto data = std::vector<uint8_t>(size);
    for(size_t done = 0; done < size;)
    {
        const auto n =
            pread(fd, data.data() + done, size - done, static_cast<off_t>(offset + done));
        if(n < 0 && errno == EINTR) continue;
        if(n <= 0) return std::nullopt;
        done += static_cast<size_t>(n);
    }
    return data;
}
}  // namespace att_remap
}  // namespace tool
}  // namespace rocprofiler
