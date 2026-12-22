// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "services/callstack/module_map.hpp"
#include "services/callstack/symbols/symbolizer.hpp"
#include "services/callstack/tests/elf_file.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <string>
#include <utility>

namespace rocprofsys::services::callstack::symbols
{

namespace
{

constexpr std::uint64_t k_base = 0x7f0000400000;

/// The module that a process has at k_base after it loaded the file at @p path.
module_map::module_ref
loaded(std::string path)
{
    return { .base_va     = k_base,
             .size        = elf_file::k_code_size,
             .file_offset = elf_file::k_code_offset,
             .path        = std::move(path) };
}

}  // namespace

TEST(symbolizer, names_the_function_at_a_runtime_address)
{
    const elf_file file{ { { .name = "work", .address = 0x3100, .size = 0x10 } } };
    symbolizer     symbols;

    EXPECT_EQ(symbols.resolve(loaded(file.path()), k_base + 0x108), "work");
}

TEST(symbolizer, address_outside_every_function_gets_file_name_and_elf_address)
{
    const elf_file file{ { { .name = "work", .address = 0x3100, .size = 0x10 } } };
    const auto     module    = loaded(file.path());
    const auto     file_name = module.path.substr(module.path.rfind('/') + 1);
    symbolizer     symbols;

    EXPECT_EQ(symbols.resolve(module, k_base + 0x234), file_name + "+0x3234");
}

TEST(symbolizer, one_address_in_two_modules_gets_the_name_from_each)
{
    // The second library was loaded where the first one had been.
    const elf_file first{ { { .name = "before", .address = 0x3100, .size = 0x10 } } };
    const elf_file second{ { { .name = "after", .address = 0x3100, .size = 0x10 } } };
    symbolizer     symbols;

    EXPECT_EQ(symbols.resolve(loaded(first.path()), k_base + 0x100), "before");
    EXPECT_EQ(symbols.resolve(loaded(second.path()), k_base + 0x100), "after");
    EXPECT_EQ(symbols.resolve(loaded(first.path()), k_base + 0x100), "before");
}

TEST(symbolizer, file_that_cannot_be_opened_gives_no_name)
{
    symbolizer symbols;

    EXPECT_EQ(symbols.resolve(loaded("/no/such/file.so"), k_base + 0x100), "");
}

TEST(symbolizer, vdso_address_gets_an_offset_from_its_start)
{
    symbolizer symbols;

    EXPECT_EQ(symbols.resolve(loaded("linux-vdso.so.1"), k_base + 0x100),
              "linux-vdso.so.1+0x100");
    EXPECT_EQ(symbols.resolve(loaded("[vdso]"), k_base + 0x100), "[vdso]+0x100");
}

}  // namespace rocprofsys::services::callstack::symbols
