// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <functional>
#include <optional>
#include <string>

// Keys of the entities that are identified by more than one number. They own their texts,
// because the records of the client only live for the duration of a call.

namespace profiler_hub::writer
{

struct agent_key_t
{
    std::optional<std::string> type;
    std::size_t                type_index{};

    bool operator==(const agent_key_t&) const = default;
};

/** A counter of an agent and a counter of the same name without agent are different. */
struct pmc_key_t
{
    std::string                name;
    std::optional<agent_key_t> agent;

    bool operator==(const pmc_key_t&) const = default;
};

struct track_key_t
{
    std::optional<std::string> name;
    std::size_t                node_id{};
    std::optional<std::size_t> process_id;
    std::optional<std::size_t> thread_id;

    bool operator==(const track_key_t&) const = default;
};

struct key_hash_t
{
    [[nodiscard]] std::size_t operator()(std::size_t key) const noexcept
    {
        return std::hash<std::size_t>{}(key);
    }

    [[nodiscard]] std::size_t operator()(const agent_key_t& key) const noexcept
    {
        return combine(hash(key.type), hash(key.type_index));
    }

    [[nodiscard]] std::size_t operator()(const pmc_key_t& key) const noexcept
    {
        return combine(hash(key.name), key.agent.has_value() ? (*this)(*key.agent) : 0);
    }

    [[nodiscard]] std::size_t operator()(const track_key_t& key) const noexcept
    {
        return combine(combine(hash(key.name), hash(key.node_id)),
                       combine(hash(key.process_id), hash(key.thread_id)));
    }

private:
    template <typename T>
    [[nodiscard]] static std::size_t hash(const T& value) noexcept
    {
        return std::hash<T>{}(value);
    }

    [[nodiscard]] static std::size_t combine(std::size_t left, std::size_t right) noexcept
    {
        return left ^ (right + 0x9e3779b9U + (left << 6U) + (left >> 2U));
    }
};

}  // namespace profiler_hub::writer
