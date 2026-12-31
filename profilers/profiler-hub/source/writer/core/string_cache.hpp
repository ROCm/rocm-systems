// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "writer/interfaces/rows.hpp"

#include <cstddef>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace profiler_hub::writer
{

/**
 * The strings stored so far and their row ids.
 *
 * A string added while a transaction is open is kept only when the transaction commits,
 * because its row disappears with a rollback.
 */
class string_cache_t
{
public:
    [[nodiscard]] std::optional<row_id_t> find(std::string_view text) const;
    void                                  add(std::string_view text, row_id_t id);

    void begin() noexcept;
    void commit() noexcept;
    void rollback() noexcept;

private:
    struct hash_t
    {
        using is_transparent = void;

        [[nodiscard]] std::size_t operator()(std::string_view text) const noexcept
        {
            return std::hash<std::string_view>{}(text);
        }
    };

    std::unordered_map<std::string, row_id_t, hash_t, std::equal_to<>> m_ids;
    std::vector<std::string_view> m_pending;  ///< Views of keys in m_ids
    bool                          m_in_transaction = false;
};

}  // namespace profiler_hub::writer
