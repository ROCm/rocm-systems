// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "services/callstack/symbols/symbol_table.hpp"
#include "services/callstack/tests/elf_file.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <elf.h>

namespace rocprofsys::services::callstack::symbols
{

namespace
{

constexpr std::uint64_t k_start = 0x3100;
constexpr std::uint64_t k_size  = 0x10;

std::optional<std::string>
name_at(const std::vector<elf_symbol>& symbols, std::uint64_t address)
{
    const elf_file file{ symbols };
    return symbol_table{ file.path() }.find(address);
}

}  // namespace

TEST(symbol_table, names_addresses_inside_a_function_only)
{
    const elf_file     file{ { { .name = "first", .address = 0x3100, .size = 0x10 },
                               { .name = "second", .address = 0x3200, .size = 0x20 } } };
    const symbol_table table{ file.path() };

    ASSERT_TRUE(table.is_open());
    EXPECT_EQ(table.find(0x30ff), std::nullopt);
    EXPECT_EQ(table.find(0x3100), "first");
    EXPECT_EQ(table.find(0x310f), "first");
    EXPECT_EQ(table.find(0x3110), std::nullopt);
    EXPECT_EQ(table.find(0x31ff), std::nullopt);
    EXPECT_EQ(table.find(0x3200), "second");
    EXPECT_EQ(table.find(0x321f), "second");
    EXPECT_EQ(table.find(0x3220), std::nullopt);
}

TEST(symbol_table, nested_function_wins_inside_its_own_range)
{
    const elf_file     file{ { { .name = "outer", .address = 0x3100, .size = 0x100 },
                               { .name = "inner", .address = 0x3140, .size = 0x10 },
                               { .name = "inner_2", .address = 0x3160, .size = 0x10 } } };
    const symbol_table table{ file.path() };

    EXPECT_EQ(table.find(0x313f), "outer");
    EXPECT_EQ(table.find(0x3140), "inner");
    EXPECT_EQ(table.find(0x3150), "outer");
    EXPECT_EQ(table.find(0x3160), "inner_2");
    EXPECT_EQ(table.find(0x31ff), "outer");
    EXPECT_EQ(table.find(0x3200), std::nullopt);
}

TEST(symbol_table, of_two_sizes_at_one_start_the_smaller_that_contains_the_address_wins)
{
    const elf_file     file{ { { .name = "short_one", .address = 0x3100, .size = 0x10 },
                               { .name = "long_one", .address = 0x3100, .size = 0x20 } } };
    const symbol_table table{ file.path() };

    EXPECT_EQ(table.find(0x3108), "short_one");
    EXPECT_EQ(table.find(0x3118), "long_one");
}

TEST(symbol_table, preferred_alias_wins_in_any_order)
{
    struct alias_case
    {
        std::string_view rule;
        elf_symbol       preferred;
        elf_symbol       other;
    };
    const std::vector<alias_case> cases{
        { .rule      = "a global symbol before a local one",
          .preferred = { .name = "__b" },
          .other     = { .name = "a", .bind = STB_LOCAL } },
        { .rule      = "a weak symbol before a local one",
          .preferred = { .name = "__b", .bind = STB_WEAK },
          .other     = { .name = "a", .bind = STB_LOCAL } },
        { .rule      = "a current name before an old one",
          .preferred = { .name = "__current" },
          .other     = { .name = "old", .is_old = true } },
        { .rule      = "fewer leading underscores",
          .preferred = { .name = "_write" },
          .other     = { .name = "__read" } },
        { .rule      = "a shorter name",
          .preferred = { .name = "fma" },
          .other     = { .name = "f32xfmaf64" } },
        { .rule      = "a shorter name, not counting the version",
          .preferred = { .name = "fopen@@GLIBC_2.2.5" },
          .other     = { .name = "fopen64" } },
        { .rule      = "alphabetical order",
          .preferred = { .name = "read" },
          .other     = { .name = "seek" } },
    };
    for(auto [rule, preferred, other] : cases)
    {
        preferred.address = other.address = k_start;
        preferred.size = other.size = k_size;

        const auto name = preferred.name.substr(0, preferred.name.find('@'));

        EXPECT_EQ(name_at({ preferred, other }, k_start), name) << rule;
        EXPECT_EQ(name_at({ other, preferred }, k_start), name) << rule;
    }
}

TEST(symbol_table, name_with_an_old_and_a_current_version_is_not_old)
{
    const auto name =
        name_at({ { .name = "pack", .address = k_start, .size = k_size, .is_old = true },
                  { .name = "pack", .address = k_start, .size = k_size },
                  { .name = "__pack", .address = k_start, .size = k_size } },
                k_start);

    EXPECT_EQ(name, "pack");
}

TEST(symbol_table, symbol_without_size_names_nothing)
{
    const elf_file     file{ { { .name = "function", .address = 0x3100, .size = 0x10 },
                               { .name = "label", .address = 0x3108 },
                               { .name = "no_size", .address = 0x3200 } } };
    const symbol_table table{ file.path() };

    EXPECT_EQ(table.find(0x3108), "function");
    EXPECT_EQ(table.find(0x3200), std::nullopt);
}

TEST(symbol_table, takes_code_symbols_defined_in_the_file_only)
{
    const auto name_of = [](elf_symbol sym) {
        sym.name    = "symbol";
        sym.address = k_start;
        sym.size    = k_size;
        return name_at({ sym }, k_start);
    };

    EXPECT_EQ(name_of({ .type = STT_FUNC }), "symbol");
    EXPECT_EQ(name_of({ .type = STT_GNU_IFUNC }), "symbol");
    EXPECT_EQ(name_of({ .type = STT_NOTYPE }), "symbol");
    EXPECT_EQ(name_of({ .type = STT_OBJECT }), std::nullopt);
    EXPECT_EQ(name_of({ .section = SHN_UNDEF }), std::nullopt);
}

TEST(symbol_table, gives_names_for_display)
{
    const std::vector<std::pair<std::string_view, std::string_view>> cases{
        { "main", "main" },
        { "memcpy@@GLIBC_2.14", "memcpy" },
        { "memcpy@GLIBC_2.2.5", "memcpy" },
        { "work.cold", "work" },
        { "work.part.0", "work" },
        { "work.constprop.0", "work" },
        { "work.isra.0", "work" },
        { "work.lto_priv.0", "work" },
        { "work.part.0.constprop.1.cold", "work" },
        { "_ZN1a1bEi", "a::b(int)" },
        { "_ZN1a1bEi.cold", "a::b(int)" },
        { "_ZN1a1bEi.llvm.123", "a::b(int)" },
        { "_ZN12_GLOBAL__N_14workEv", "work()" },
    };
    for(const auto& [raw, displayed] : cases)
    {
        const elf_symbol sym{ .name = raw, .address = k_start, .size = k_size };
        EXPECT_EQ(name_at({ sym }, k_start), displayed) << raw;
    }
}

TEST(symbol_table, translates_a_file_offset_to_an_address)
{
    const elf_file     file{ {} };
    const symbol_table table{ file.path() };

    EXPECT_EQ(table.address_of(elf_file::k_code_offset), elf_file::k_code_address);
    EXPECT_EQ(table.address_of(elf_file::k_code_offset + 0x123),
              elf_file::k_code_address + 0x123);
    EXPECT_EQ(table.address_of(elf_file::k_code_offset - 1), elf_file::k_code_offset - 1);
    EXPECT_EQ(table.address_of(elf_file::k_code_offset + elf_file::k_code_size),
              elf_file::k_code_offset + elf_file::k_code_size);
}

TEST(symbol_table, file_that_cannot_be_opened_gives_an_empty_table)
{
    const symbol_table table{ "/no/such/file.so" };

    EXPECT_FALSE(table.is_open());
    EXPECT_EQ(table.find(0x3100), std::nullopt);
    EXPECT_EQ(table.address_of(0x1100), 0x1100);
}

}  // namespace rocprofsys::services::callstack::symbols
