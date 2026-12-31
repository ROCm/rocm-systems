// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "library/coverage.hpp"
#include "library/coverage/aggregation.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <functional>
#include <iterator>
#include <map>
#include <random>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

namespace rocprofsys::coverage
{
namespace
{
using entries_t = std::vector<coverage_data>;
using hit_t     = std::pair<coverage_data::data_tuple_t, size_t>;

constexpr size_t k_addr_first   = 0x10;
constexpr size_t k_addr_second  = 0x20;
constexpr size_t k_count_big    = 9;
constexpr size_t k_seed         = 12345;
constexpr size_t k_rounds       = 20;
constexpr size_t k_entry_count  = 300;
constexpr size_t k_hit_count    = 100;
constexpr size_t k_addr_range   = 64;
constexpr size_t k_count_range  = 4;
constexpr size_t k_addr_base    = 0x1000;
constexpr size_t k_odd_in_range = 5;

// Reference: the former linear lookup of post_process, comparing data members.
std::pair<entries_t::iterator, bool>
reference_find(entries_t& data, const coverage_data::data_tuple_t& key)
{
    auto itr = std::ranges::find_if(data, [&key](const coverage_data& entry) {
        return std::tie(entry.module, entry.function, entry.address) ==
               std::tie(std::get<0>(key), std::get<1>(key), std::get<2>(key));
    });
    return { itr, itr != data.end() };
}

// Reference: the former linear scan of `_find_in_tmp`, comparing data members.
bool
reference_scan_matches(const entries_t& kept, const coverage_data& entry)
{
    return std::ranges::any_of(kept, [&entry](const coverage_data& other) {
        return other.source == entry.source && other.address != entry.address &&
               other.count == entry.count;
    });
}

// Reference: the former `_find_in_tmp` dedup of post_process, with its cache. The cache
// only needs to remember which (module, function, address) keys were dropped.
entries_t
reference_deduplicate(const entries_t& data)
{
    using cache_t =
        std::unordered_map<std::string,
                           std::unordered_map<std::string, std::map<size_t, bool>>>;
    auto cache = cache_t{};
    auto kept  = entries_t{};
    for(const auto& entry : data)
    {
        auto&      cached = cache[entry.module][entry.function];
        const bool found =
            cached.contains(entry.address) || reference_scan_matches(kept, entry);
        if(found)
        {
            cached[entry.address] = true;
        }
        else
        {
            kept.emplace_back(entry);
        }
    }
    return kept;
}

auto
fields(const coverage_data& entry)
{
    return std::tie(entry.count, entry.address, entry.line, entry.module, entry.function,
                    entry.source);
}

void
expect_same(const entries_t& expected, const entries_t& actual)
{
    ASSERT_EQ(expected.size(), actual.size());
    for(size_t i = 0; i < expected.size(); ++i)
    {
        EXPECT_EQ(fields(expected[i]), fields(actual[i])) << "index " << i;
    }
}

size_t
index_size(const coverage_data_map& index)
{
    size_t total = 0;
    for(const auto& module : index)
    {
        for(const auto& function : module.second)
        {
            total += function.second.size();
        }
    }
    return total;
}

entries_t
sorted_descending(entries_t data)
{
    std::ranges::stable_sort(data, std::greater<>{}, &coverage_data::count);
    return data;
}

void
expect_dedup_matches_reference(entries_t data)
{
    const auto expected = reference_deduplicate(data);
    deduplicate_by_source(data);
    expect_same(expected, data);
}

// Applies the hits through the reference lookup and through the index; both must
// resolve every hit to the same element.
void
expect_hits_match_reference(const entries_t& data, const std::vector<hit_t>& hits)
{
    auto expected = data;
    auto actual   = data;
    auto index    = build_coverage_index(actual);
    for(const auto& hit : hits)
    {
        const auto ref   = reference_find(expected, hit.first);
        const auto found = find_coverage(index, actual, hit.first);
        ASSERT_EQ(ref.second, found.second);
        if(!ref.second)
        {
            continue;
        }
        ASSERT_EQ(std::distance(expected.begin(), ref.first),
                  std::distance(actual.begin(), found.first));
        ref.first->count += hit.second;
        found.first->count += hit.second;
    }
    expect_same(expected, actual);
}

class random_input
{
public:
    random_input()
    : m_rng{ k_seed }
    {}

    size_t pick(size_t bound)
    {
        return std::uniform_int_distribution<size_t>{ 0, bound - 1 }(m_rng);
    }

    entries_t entries()
    {
        auto data = entries_t{};
        for(size_t i = 0; i < k_entry_count; ++i)
        {
            const auto source = m_sources[pick(m_sources.size())];
            const auto count  = pick(k_count_range);
            // Mostly one address per (source, count) so the dedup drops entries, with
            // some outliers so it also keeps some.
            const auto address = pick(k_odd_in_range) == 0
                                     ? pick(k_addr_range)
                                     : k_addr_base + source.size() + count;
            data.emplace_back(
                coverage_data{ .count    = count,
                               .address  = address,
                               .line     = i,
                               .module   = m_modules[pick(m_modules.size())],
                               .function = m_functions[pick(m_functions.size())],
                               .source   = source });
        }
        return data;
    }

    std::vector<hit_t> hits()
    {
        auto result = std::vector<hit_t>{};
        for(size_t i = 0; i < k_hit_count; ++i)
        {
            result.emplace_back(
                coverage_data::data_tuple_t{ m_modules[pick(m_modules.size())],
                                             m_functions[pick(m_functions.size())],
                                             pick(k_addr_range) },
                i);
        }
        return result;
    }

private:
    std::mt19937                   m_rng;
    const std::vector<std::string> m_modules   = { "m0", "m1", "m2" };
    const std::vector<std::string> m_functions = { "f0", "f1", "f2", "f3" };
    const std::vector<std::string> m_sources   = { "s", "ss", "sss", "ssss", "sssss" };
};
}  // namespace

TEST(CoverageAggregationTest, find_returns_first_of_duplicated_keys)
{
    auto data =
        entries_t{ { .address = k_addr_first, .module = "mod", .function = "fn" },
                   { .address = k_addr_first, .module = "mod", .function = "fn" },
                   { .address = k_addr_second, .module = "mod", .function = "fn" } };
    auto index = build_coverage_index(data);

    const auto found = find_coverage(index, data, { "mod", "fn", k_addr_first });
    ASSERT_TRUE(found.second);
    EXPECT_EQ(found.first, data.begin());
    EXPECT_EQ(index_size(index), 2);
}

TEST(CoverageAggregationTest, accumulated_counts_match_reference_with_duplicates)
{
    const auto data = entries_t{
        { .address = k_addr_first, .module = "mod", .function = "fn", .source = "a.c" },
        { .address = k_addr_first, .module = "mod", .function = "fn", .source = "b.c" },
        { .address = k_addr_second, .module = "mod", .function = "fn", .source = "a.c" },
        { .address = k_addr_first, .module = "mod", .function = "other", .source = "a.c" }
    };
    const auto hits = std::vector<hit_t>{
        { { "mod", "fn", k_addr_first }, 2 },
        { { "mod", "fn", k_addr_first }, 3 },
        { { "mod", "fn", k_addr_second }, 4 },
        { { "mod", "other", k_addr_first }, k_count_big },
        { { "mod", "fn", k_addr_second + 1 }, 1 },
    };
    expect_hits_match_reference(data, hits);

    auto       actual = data;
    const auto index  = build_coverage_index(actual);
    for(const auto& hit : hits)
    {
        if(auto found = find_coverage(index, actual, hit.first); found.second)
        {
            found.first->count += hit.second;
        }
    }
    EXPECT_EQ(actual[0].count, 5);
    EXPECT_EQ(actual[1].count, 0);
}

TEST(CoverageAggregationTest, find_miss_returns_end_and_leaves_index_unchanged)
{
    auto data =
        entries_t{ { .address = k_addr_first, .module = "mod", .function = "fn" } };
    const auto index  = build_coverage_index(data);
    const auto before = index_size(index);

    for(const auto& key : { coverage_data::data_tuple_t{ "nomod", "fn", k_addr_first },
                            coverage_data::data_tuple_t{ "mod", "nofn", k_addr_first },
                            coverage_data::data_tuple_t{ "mod", "fn", k_addr_second } })
    {
        const auto found = find_coverage(index, data, key);
        EXPECT_FALSE(found.second);
        EXPECT_EQ(found.first, data.end());
    }
    EXPECT_EQ(index.size(), 1);
    EXPECT_EQ(index_size(index), before);
}

TEST(CoverageAggregationTest, dedup_drops_same_source_and_count_at_different_address)
{
    auto data = entries_t{ { .count = 4, .address = k_addr_first, .source = "a.c" },
                           { .count = 4, .address = k_addr_second, .source = "a.c" } };
    expect_dedup_matches_reference(data);
    deduplicate_by_source(data);
    ASSERT_EQ(data.size(), 1);
    EXPECT_EQ(data[0].address, k_addr_first);
}

TEST(CoverageAggregationTest, dedup_keeps_same_source_and_count_at_same_address)
{
    auto data = entries_t{
        { .count = 4, .address = k_addr_first, .module = "mod", .source = "a.c" },
        { .count = 4, .address = k_addr_first, .module = "mod2", .source = "a.c" }
    };
    expect_dedup_matches_reference(data);
    deduplicate_by_source(data);
    EXPECT_EQ(data.size(), 2);
}

TEST(CoverageAggregationTest, dedup_keeps_entries_differing_only_in_count)
{
    auto data = entries_t{ { .count = 4, .address = k_addr_first, .source = "a.c" },
                           { .count = 3, .address = k_addr_second, .source = "a.c" } };
    expect_dedup_matches_reference(data);
    deduplicate_by_source(data);
    EXPECT_EQ(data.size(), 2);
}

TEST(CoverageAggregationTest, dedup_cache_drops_repeated_key_with_different_source)
{
    // The second entry is dropped by the scan; the cache then drops the third entry
    // although its source and count differ.
    auto       data     = entries_t{ { .count    = 4,
                                       .address  = k_addr_first,
                                       .module   = "mod",
                                       .function = "fn",
                                       .source   = "a.c" },
                                     { .count    = 4,
                                       .address  = k_addr_second,
                                       .module   = "mod",
                                       .function = "fn",
                                       .source   = "a.c" },
                                     { .count    = k_count_big,
                                       .address  = k_addr_second,
                                       .module   = "mod",
                                       .function = "fn",
                                       .source   = "z.c" } };
    const auto expected = reference_deduplicate(data);
    ASSERT_EQ(expected.size(), 1);
    deduplicate_by_source(data);
    expect_same(expected, data);
}

TEST(CoverageAggregationTest, dedup_matches_reference_for_sorted_and_unsorted_input)
{
    const auto data = entries_t{ { .count    = 2,
                                   .address  = k_addr_first,
                                   .line     = 1,
                                   .module   = "m1",
                                   .function = "f1",
                                   .source   = "a.c" },
                                 { .count    = k_count_big,
                                   .address  = k_addr_second,
                                   .line     = 2,
                                   .module   = "m1",
                                   .function = "f2",
                                   .source   = "a.c" },
                                 { .count    = k_count_big,
                                   .address  = k_addr_second + k_addr_first,
                                   .line     = 3,
                                   .module   = "m1",
                                   .function = "f3",
                                   .source   = "b.c" },
                                 { .count    = 2,
                                   .address  = k_addr_first * 4,
                                   .line     = 4,
                                   .module   = "m2",
                                   .function = "f1",
                                   .source   = "a.c" },
                                 { .count    = k_count_big,
                                   .address  = k_addr_first,
                                   .line     = 5,
                                   .module   = "m2",
                                   .function = "f2",
                                   .source   = "b.c" },
                                 { .count    = k_count_big,
                                   .address  = k_addr_second * 2,
                                   .line     = 6,
                                   .module   = "m1",
                                   .function = "f1",
                                   .source   = "a.c" } };
    expect_dedup_matches_reference(data);
    expect_dedup_matches_reference(sorted_descending(data));
}

TEST(CoverageAggregationTest, randomized_equivalence_with_reference)
{
    auto input = random_input{};
    for(size_t round = 0; round < k_rounds; ++round)
    {
        const auto data = input.entries();
        expect_dedup_matches_reference(data);
        expect_dedup_matches_reference(sorted_descending(data));
        expect_hits_match_reference(data, input.hits());
    }
}
}  // namespace rocprofsys::coverage
