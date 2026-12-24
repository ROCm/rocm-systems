// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "writer/core/string_cache.hpp"

namespace profiler_hub::writer
{

std::optional<row_id_t>
string_cache_t::find(std::string_view text) const
{
    const auto entry = m_ids.find(text);
    return entry != m_ids.end() ? std::optional{ entry->second } : std::nullopt;
}

void
string_cache_t::add(std::string_view text, row_id_t id)
{
    if(!m_in_transaction)
    {
        m_ids.emplace(text, id);
        return;
    }

    // Grow the list first. Once the string is in the map, nothing can fail anymore.
    m_pending.emplace_back();
    m_pending.back() = m_ids.emplace(text, id).first->first;
}

void
string_cache_t::begin() noexcept
{
    m_in_transaction = true;
}

void
string_cache_t::commit() noexcept
{
    m_pending.clear();
    m_in_transaction = false;
}

void
string_cache_t::rollback() noexcept
{
    for(const auto text : m_pending)
    {
        const auto entry = m_ids.find(text);
        if(entry != m_ids.end()) m_ids.erase(entry);
    }
    m_pending.clear();
    m_in_transaction = false;
}

}  // namespace profiler_hub::writer
