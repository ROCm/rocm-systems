// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "writer/core/keys.hpp"
#include "writer/interfaces/rows.hpp"

#include <fmt/format.h>

#include <cstddef>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <unordered_map>

namespace profiler_hub::writer
{

/** The registered entities of one kind: from the id the client uses to the row id. */
template <typename Key>
using entity_map_t = std::unordered_map<Key, row_id_t, key_hash_t>;

/** The entities registered in one trace. */
struct registry_t
{
    entity_map_t<std::size_t> nodes;
    entity_map_t<std::size_t> processes;
    entity_map_t<std::size_t> threads;
    entity_map_t<agent_key_t> agents;
    entity_map_t<pmc_key_t>   pmcs;
    entity_map_t<std::size_t> streams;
    entity_map_t<std::size_t> queues;
    entity_map_t<std::size_t> code_objects;
    entity_map_t<std::size_t> kernel_symbols;
    entity_map_t<track_key_t> tracks;
};

/** Row id of a registered entity. `name` is used in the message of the exception. */
template <typename Key>
[[nodiscard]] row_id_t
require(const entity_map_t<Key>& entities, const Key& key, std::string_view name)
{
    const auto entity = entities.find(key);
    if(entity == entities.end())
    {
        throw std::runtime_error(fmt::format("The {} is not registered", name));
    }
    return entity->second;
}

/** Like above, and an id that is not set is an error too. */
template <typename Key>
[[nodiscard]] row_id_t
require(const entity_map_t<Key>&  entities,
        const std::optional<Key>& key,
        std::string_view          name)
{
    if(!key.has_value())
    {
        throw std::invalid_argument(fmt::format("The {} is required but not set", name));
    }
    return require(entities, *key, name);
}

/** Row id of an entity that may be left out. When it is given it must be registered. */
template <typename Key>
[[nodiscard]] std::optional<row_id_t>
require_if_set(const entity_map_t<Key>&  entities,
               const std::optional<Key>& key,
               std::string_view          name)
{
    if(!key.has_value()) return std::nullopt;
    return require(entities, *key, name);
}

}  // namespace profiler_hub::writer
