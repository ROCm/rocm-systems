// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

// Header-only so the unit-test binary can use it without linking the object library.
// Only coverage_data data members are used: its operators are defined non-inline in
// impl.hpp, which must not be included more than once (see impl.hpp).
#include "library/coverage.hpp"

#include <cstddef>
#include <map>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace rocprofsys::coverage
{
/// Entries of a coverage_data vector indexed by [module][function][address].
using coverage_data_map = std::unordered_map<
    std::string_view,
    std::unordered_map<std::string_view,
                       std::map<size_t, std::vector<coverage_data>::iterator>>>;

/**
 * @brief Index every entry of @p data by (module, function, address).
 *
 * The first entry of a duplicated key wins, like a linear front-to-back scan.
 * The index holds iterators and string_views into @p data, so @p data must not be
 * resized or have its elements modified in module, function or address afterwards.
 */
[[nodiscard("the index is the only result")]] inline coverage_data_map
build_coverage_index(std::vector<coverage_data>& data)
{
    auto index = coverage_data_map{};
    for(auto itr = data.begin(); itr != data.end(); ++itr)
    {
        index[itr->module][itr->function].emplace(itr->address, itr);
    }
    return index;
}

/**
 * @brief Look up @p key in @p index without modifying it.
 *
 * @return The matching entry and true, or `{data.end(), false}` on a miss.
 */
[[nodiscard("the iterator is the only result")]] inline std::pair<
    std::vector<coverage_data>::iterator, bool>
find_coverage(const coverage_data_map& index, std::vector<coverage_data>& data,
              const coverage_data::data_tuple_t& key)
{
    const auto mitr = index.find(std::get<0>(key));
    if(mitr == index.end())
    {
        return { data.end(), false };
    }

    const auto fitr = mitr->second.find(std::get<1>(key));
    if(fitr == mitr->second.end())
    {
        return { data.end(), false };
    }

    const auto aitr = fitr->second.find(std::get<2>(key));
    if(aitr == fitr->second.end())
    {
        return { data.end(), false };
    }

    return { aitr->second, true };
}

/**
 * @brief Drop entries that share source and count with an earlier kept entry at a
 * different address.
 *
 * Walks @p data in order and keeps the survivors in the same order. An entry whose
 * (module, function, address) was already dropped is dropped too (cache semantics kept
 * from the former linear implementation). Kept entries with equal (source, count) share
 * one address, so one stored address per (source, count) is enough to detect a match.
 */
inline void
deduplicate_by_source(std::vector<coverage_data>& data)
{
    using address_set_t = std::unordered_set<size_t>;
    using source_map_t =
        std::unordered_map<std::string_view, std::unordered_map<size_t, size_t>>;

    auto dropped =
        std::unordered_map<std::string_view,
                           std::unordered_map<std::string_view, address_set_t>>{};
    auto kept_address = source_map_t{};
    auto kept         = std::vector<coverage_data>{};
    kept.reserve(data.size());

    for(const auto& entry : data)
    {
        auto& dropped_addresses = dropped[entry.module][entry.function];
        if(dropped_addresses.contains(entry.address))
        {
            continue;
        }

        const auto [sitr, inserted] =
            kept_address[entry.source].emplace(entry.count, entry.address);
        if(!inserted && sitr->second != entry.address)
        {
            dropped_addresses.emplace(entry.address);
            continue;
        }
        kept.emplace_back(entry);
    }

    data = std::move(kept);
}
}  // namespace rocprofsys::coverage
