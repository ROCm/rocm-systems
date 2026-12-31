// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "services/callstack/module_map.hpp"
#include "services/callstack/records.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace rocprofsys::services::callstack
{
namespace
{
constexpr std::uint64_t k_base    = 0x7f00'0000'0000;
constexpr std::uint64_t k_size    = 0x2000;
constexpr std::uint64_t k_load    = 1000;
constexpr std::uint64_t k_unload  = 2000;
constexpr std::uint64_t k_later   = 3000;
constexpr const char*   k_lib     = "/lib/first.so";
constexpr const char*   k_new_lib = "/lib/second.so";

module_info
make_module(const char* path, std::uint64_t base_va = k_base, std::uint64_t size = k_size)
{
    return { .base_va = base_va, .size = size, .file_offset = 0, .path = path };
}

void
load(module_map& map, const module_info& mod, std::uint64_t timestamp_ns)
{
    map.apply(maps_delta_record{ .timestamp_ns = timestamp_ns,
                                 .operation    = maps_delta_record::op::add,
                                 .module       = mod });
}

void
unload(module_map& map, const module_info& mod, std::uint64_t timestamp_ns)
{
    map.apply(maps_delta_record{ .timestamp_ns = timestamp_ns,
                                 .operation    = maps_delta_record::op::remove,
                                 .module       = mod });
}

/// The path of the module at @p address at @p time, or nothing.
std::optional<std::string>
path_at(const module_map& map, std::uint64_t address, std::uint64_t time)
{
    const auto found = map.resolve(address, time);
    if(!found)
    {
        return std::nullopt;
    }
    return found->path;
}

std::vector<std::string>
paths_loaded_at(const module_map& map, std::uint64_t time)
{
    std::vector<std::string> paths;
    for(const auto& mod : map.loaded_at(time))
    {
        paths.push_back(mod.path);
    }
    return paths;
}
}  // namespace

TEST(module_map_test, address_range_is_half_open)
{
    constexpr std::uint64_t k_file_offset = 0x1000;
    constexpr std::uint64_t k_other_base  = k_base + 0x10'0000;

    // With a larger module in the map, only the size of the first one ends its range.
    module_map map;
    auto       mod    = make_module(k_lib);
    mod.file_offset   = k_file_offset;
    const auto larger = make_module(k_new_lib, k_other_base, 2 * k_size);
    map.apply(maps_init_record{ .timestamp_ns = k_load, .modules = { mod, larger } });

    EXPECT_EQ(path_at(map, k_base - 1, k_load), std::nullopt);
    EXPECT_EQ(path_at(map, k_base + k_size - 1, k_load), k_lib);
    EXPECT_EQ(path_at(map, k_base + k_size, k_load), std::nullopt);

    const auto found = map.resolve(k_base, k_load);
    ASSERT_TRUE(found.has_value());
    EXPECT_EQ(found->base_va, k_base);
    EXPECT_EQ(found->size, k_size);
    EXPECT_EQ(found->file_offset, k_file_offset);
    EXPECT_EQ(found->path, k_lib);
}

TEST(module_map_test, load_time_is_half_open)
{
    module_map map;
    load(map, make_module(k_lib), k_load);
    unload(map, make_module(k_lib), k_unload);

    EXPECT_EQ(path_at(map, k_base, k_load - 1), std::nullopt);
    EXPECT_EQ(path_at(map, k_base, k_load), k_lib);
    EXPECT_EQ(path_at(map, k_base, k_unload - 1), k_lib);
    EXPECT_EQ(path_at(map, k_base, k_unload), std::nullopt);
}

TEST(module_map_test, library_replaced_at_one_address_is_found_by_time)
{
    module_map map;
    load(map, make_module(k_lib), k_load);
    unload(map, make_module(k_lib), k_unload);
    load(map, make_module(k_new_lib), k_unload);

    EXPECT_EQ(path_at(map, k_base, k_unload - 1), k_lib);
    EXPECT_EQ(path_at(map, k_base, k_unload), k_new_lib);
    EXPECT_EQ(path_at(map, k_base, k_later), k_new_lib);
}

TEST(module_map_test, removal_picks_the_right_path_of_two_at_one_address)
{
    module_map map;
    load(map, make_module(k_lib), k_load);
    load(map, make_module(k_new_lib), k_load);

    // The first of the two, so that "the last one loaded" is the wrong answer.
    unload(map, make_module(k_lib), k_unload);

    EXPECT_EQ(paths_loaded_at(map, k_unload), (std::vector<std::string>{ k_new_lib }));
    EXPECT_EQ(path_at(map, k_base, k_unload), k_new_lib);
    EXPECT_EQ(paths_loaded_at(map, k_load),
              (std::vector<std::string>{ k_lib, k_new_lib }));
}

TEST(module_map_test, large_module_behind_a_small_one_is_found)
{
    constexpr std::uint64_t k_large_size = 0x10'0000;
    constexpr std::uint64_t k_inside     = k_base + 0x8'0000;

    // The small module lies inside the range of the large one, at another time.
    module_map map;
    load(map, make_module(k_new_lib, k_inside), k_load);
    unload(map, make_module(k_new_lib, k_inside), k_unload);
    load(map, make_module(k_lib, k_base, k_large_size), k_unload);

    // The search passes the small module, whose size does not reach the address, and
    // goes on to the large one below it.
    EXPECT_EQ(path_at(map, k_inside + k_size, k_later), k_lib);
    // A small module at a lower address than the large one is found too.
    load(map, make_module(k_new_lib, k_base - k_size), k_later);
    EXPECT_EQ(path_at(map, k_base - 1, k_later), k_new_lib);
    // The large module is still found after that small one was loaded.
    EXPECT_EQ(path_at(map, k_inside + k_size, k_later), k_lib);
}

TEST(module_map_test, loaded_at_lists_the_modules_of_that_time_by_address)
{
    module_map map;
    load(map, make_module(k_new_lib, k_base + k_size), k_load);
    load(map, make_module(k_lib), k_unload);
    unload(map, make_module(k_new_lib, k_base + k_size), k_later);

    EXPECT_TRUE(map.loaded_at(k_load - 1).empty());
    EXPECT_EQ(paths_loaded_at(map, k_load), (std::vector<std::string>{ k_new_lib }));
    EXPECT_EQ(paths_loaded_at(map, k_unload),
              (std::vector<std::string>{ k_lib, k_new_lib }));
    EXPECT_EQ(paths_loaded_at(map, k_later), (std::vector<std::string>{ k_lib }));
}

TEST(module_map_test, set_id_changes_exactly_at_an_event)
{
    module_map map;
    load(map, make_module(k_lib), k_load);
    unload(map, make_module(k_lib), k_unload);

    EXPECT_EQ(map.set_id_at(0), map.set_id_at(k_load - 1));
    EXPECT_NE(map.set_id_at(k_load - 1), map.set_id_at(k_load));
    EXPECT_EQ(map.set_id_at(k_load), map.set_id_at(k_unload - 1));
    EXPECT_NE(map.set_id_at(k_unload - 1), map.set_id_at(k_unload));
    EXPECT_EQ(map.set_id_at(k_unload), map.set_id_at(k_later));

    // A record that is applied afterwards changes the value of an earlier time too.
    const auto before = map.set_id_at(k_load);
    load(map, make_module(k_new_lib, k_base + k_size), k_later);
    EXPECT_NE(map.set_id_at(k_load), before);
}
}  // namespace rocprofsys::services::callstack
