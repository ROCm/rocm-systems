// MIT License
//
// Copyright (c) 2023-2026 Advanced Micro Devices, Inc.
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
//

#include "kernel_filter_range.hpp"

#include "lib/common/logging.hpp"

#include <rocprofiler-sdk/cxx/details/tokenize.hpp>

#include <cctype>
#include <charconv>
#include <string>
#include <system_error>

namespace rocprofiler
{
namespace tool
{
namespace
{
constexpr auto range_delimiters = "[], ";

bool
parse_index(std::string_view text, size_t& index)
{
    if(text.empty()) return false;
    const auto* end          = text.data() + text.size();
    auto [parsed_end, error] = std::from_chars(text.data(), end, index);
    return error == std::errc{} && parsed_end == end;
}

bool
parse_range_endpoint(std::string_view text, size_t& index)
{
    // At startup, std::stoul accepts leading whitespace and an optional '+' on
    // range endpoints only. Preserve that syntax without accepting trailing junk.
    while(!text.empty() && std::isspace(static_cast<unsigned char>(text.front())) != 0)
        text.remove_prefix(1);
    if(!text.empty() && text.front() == '+') text.remove_prefix(1);
    return parse_index(text, index);
}
}  // namespace

std::unordered_set<size_t>
get_kernel_filter_range(const std::string& kernel_filter)
{
    if(kernel_filter.empty()) return {};

    auto delim     = rocprofiler::sdk::parse::tokenize(kernel_filter, range_delimiters);
    auto range_set = std::unordered_set<size_t>{};
    for(const auto& itr : delim)
    {
        if(itr.find('-') != std::string::npos)
        {
            auto drange = rocprofiler::sdk::parse::tokenize(itr, "- ");

            ROCP_FATAL_IF(drange.size() != 2)
                << "bad range format for '" << itr << "'. Expected [A-B] where A and B are numbers";

            size_t start_range = std::stoul(drange.front());
            size_t end_range   = std::stoul(drange.back());
            for(auto i = start_range; i <= end_range; i++)
                range_set.emplace(i);
        }
        else
        {
            ROCP_FATAL_IF(itr.find_first_not_of("0123456789") != std::string::npos)
                << "expected integer for " << itr << ". Non-integer value detected";
            range_set.emplace(std::stoul(itr));
        }
    }
    return range_set;
}

bool
matches_kernel_filter_range(std::string_view requested, const std::unordered_set<size_t>& accepted)
{
    auto bracket_depth = size_t{0};
    for(auto ch : requested)
    {
        if(ch == '[') ++bracket_depth;
        if(ch == ']')
        {
            if(bracket_depth == 0) return false;
            --bracket_depth;
        }
    }
    if(bracket_depth != 0) return false;

    auto matched = std::unordered_set<size_t>{};
    for(auto begin = requested.find_first_not_of(range_delimiters);
        begin != std::string_view::npos;)
    {
        auto end   = requested.find_first_of(range_delimiters, begin);
        auto token = requested.substr(begin, end - begin);
        auto dash  = token.find('-');
        auto first = size_t{0};
        auto last  = size_t{0};

        if(dash == std::string_view::npos)
        {
            if(!parse_index(token, first)) return false;
            last = first;
        }
        else if(!parse_range_endpoint(token.substr(0, dash), first) ||
                !parse_range_endpoint(token.substr(dash + 1), last))
        {
            return false;
        }

        // A span wider than the accepted set cannot match. Avoid computing last + 1,
        // since a valid endpoint can equal the largest size_t.
        if(last < first || last - first >= accepted.size()) return false;
        for(auto index = first;; ++index)
        {
            if(accepted.count(index) == 0) return false;
            matched.emplace(index);
            if(index == last) break;
        }
        begin = requested.find_first_not_of(range_delimiters, end);
    }
    return matched.size() == accepted.size();
}
}  // namespace tool
}  // namespace rocprofiler
