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

#include "kernel_filter_range.hpp"

#include <gtest/gtest.h>

#include <cstddef>
#include <limits>
#include <string>
#include <unordered_set>

namespace
{
using set_t = std::unordered_set<size_t>;
using rocprofiler::tool::get_kernel_filter_range;
using rocprofiler::tool::matches_kernel_filter_range;
}  // namespace

TEST(kernel_filter_range, mixed_singles_and_ranges)
{
    // singles and an inclusive nested range
    EXPECT_EQ(get_kernel_filter_range("[1, 3, 5, [8-12]]"), (set_t{1, 3, 5, 8, 9, 10, 11, 12}));
}

TEST(kernel_filter_range, bare_range_without_brackets)
{
    EXPECT_EQ(get_kernel_filter_range("3-6"), (set_t{3, 4, 5, 6}));
}

TEST(kernel_filter_range, single_bracketed_range)
{
    EXPECT_EQ(get_kernel_filter_range("[8-12]"), (set_t{8, 9, 10, 11, 12}));
}

TEST(kernel_filter_range, single_integer) { EXPECT_EQ(get_kernel_filter_range("3"), (set_t{3})); }

TEST(kernel_filter_range, empty_string_means_all_iterations)
{
    // empty set is the sentinel callers treat as "profile all iterations"
    EXPECT_TRUE(get_kernel_filter_range("").empty());
}

TEST(kernel_filter_range, comma_join_form_matches_bracket_form)
{
    // the CLI joins multi-token ranges (e.g. `--kernel-iteration-range 1 2`)
    // with ", " before parsing; assert that form is equivalent to "[1-2]"
    EXPECT_EQ(get_kernel_filter_range("1, 2"), get_kernel_filter_range("[1-2]"));
    EXPECT_EQ(get_kernel_filter_range("1, 2"), (set_t{1, 2}));
}

TEST(kernel_filter_range, duplicate_indices_collapse)
{
    // overlapping specifications collapse to a set (no duplicates)
    EXPECT_EQ(get_kernel_filter_range("[2, [1-3]]"), (set_t{1, 2, 3}));
}

TEST(kernel_filter_range, malformed_range_aborts)
{
    EXPECT_DEATH(get_kernel_filter_range("[1-]"), "bad range format");
}

TEST(kernel_filter_range, non_integer_token_aborts)
{
    EXPECT_DEATH(get_kernel_filter_range("[a]"), "Non-integer value detected");
}

TEST(kernel_filter_range, reattach_accepts_equivalent_ranges)
{
    const auto accepted = set_t{1, 2, 3, 5};
    EXPECT_TRUE(matches_kernel_filter_range("[1, [1-3], 5]", accepted));
    EXPECT_TRUE(matches_kernel_filter_range("5, 3, 2, 1", accepted));
    EXPECT_TRUE(matches_kernel_filter_range("", {}));
    EXPECT_TRUE(matches_kernel_filter_range("[]", {}));
    EXPECT_FALSE(matches_kernel_filter_range("", accepted));
    EXPECT_FALSE(matches_kernel_filter_range("[1-3]", accepted));
    EXPECT_FALSE(matches_kernel_filter_range("[1-4]", accepted));
}

TEST(kernel_filter_range, reattach_accepts_startup_range_endpoints)
{
    const auto expected = set_t{1, 2, 3};
    for(const auto* text : {"[+1-3]", "[1-+3]", "[\t+1-\t+3]"})
    {
        const auto accepted = get_kernel_filter_range(text);
        ASSERT_EQ(accepted, expected) << text;
        EXPECT_TRUE(matches_kernel_filter_range(text, accepted)) << text;
    }
}

TEST(kernel_filter_range, reattach_rejects_malformed_ranges)
{
    const auto accepted = set_t{1, 2, 3};
    for(const auto* text : {"[1-]", "[a-2]", "1x-3", "1--3", "[1-3", "1-3]", "[3-1]"})
        EXPECT_FALSE(matches_kernel_filter_range(text, accepted)) << text;
    EXPECT_FALSE(matches_kernel_filter_range("[3-1]", {}));
    EXPECT_FALSE(matches_kernel_filter_range("+1", {1}));
    EXPECT_FALSE(matches_kernel_filter_range("[++1-3]", accepted));
    EXPECT_FALSE(matches_kernel_filter_range("[+1-+]", accepted));
    EXPECT_FALSE(matches_kernel_filter_range("[+1-+3x]", accepted));
}

TEST(kernel_filter_range, reattach_handles_size_t_limits)
{
    const auto max_index = std::numeric_limits<size_t>::max();
    const auto max_text  = std::to_string(max_index);
    EXPECT_TRUE(matches_kernel_filter_range(max_text + "-" + max_text, {max_index}));
    EXPECT_FALSE(matches_kernel_filter_range(max_text + "0", {max_index}));
    EXPECT_FALSE(matches_kernel_filter_range("1-" + max_text, {1, 2, 3}));
}
