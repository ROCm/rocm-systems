// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "common/clocks.hpp"
#include "services/callstack/dl_module_watcher.hpp"
#include "services/callstack/records.hpp"
#include "services/callstack/self_exe.hpp"
#include "services/callstack/tests/loaded_module.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <string>

namespace rocprofsys::services::callstack
{
namespace
{
// The tests use the dynamic linker of this process.

std::uint64_t
address_of(const void* code)
{
    // Module records hold addresses as numbers.
    return reinterpret_cast<std::uint64_t>(code);
}

void
expect_inside(std::uint64_t address, const module_info& mod)
{
    EXPECT_GE(address, mod.base_va);
    EXPECT_LT(address, mod.base_va + mod.size);
}

/// A function of the unit test binary.
void
code_of_this_test()
{}
}  // namespace

TEST(dl_module_watcher_test, first_list_has_the_executable_with_the_code_of_this_test)
{
    dl_module_watcher watcher;

    const auto before = clocks::timeline::now_ns();
    const auto list   = watcher.snapshot();
    const auto after  = clocks::timeline::now_ns();

    EXPECT_GE(list.timestamp_ns, before);
    EXPECT_LE(list.timestamp_ns, after);
    EXPECT_EQ(watcher.last_observed_ns(), list.timestamp_ns);

    const auto executable =
        std::ranges::find(list.modules, self_exe_path(), &module_info::path);
    ASSERT_NE(executable, list.modules.end());
    // POSIX lets a function pointer be converted to void*, as dlsym() relies on.
    expect_inside(address_of(reinterpret_cast<const void*>(&code_of_this_test)),
                  *executable);
}

TEST(dl_module_watcher_test, no_change_gives_nothing)
{
    dl_module_watcher watcher;
    const auto        list = watcher.snapshot();

    EXPECT_TRUE(watcher.poll().empty());
    const auto first_look = watcher.last_observed_ns();
    EXPECT_GE(first_look, list.timestamp_ns);
    EXPECT_TRUE(watcher.poll().empty());
    EXPECT_GE(watcher.last_observed_ns(), first_look);
}

TEST(dl_module_watcher_test, loaded_library_gives_one_add_dated_with_the_previous_look)
{
    ASSERT_FALSE(is_test_module_loaded());
    dl_module_watcher watcher;
    const auto        list = watcher.snapshot();
    ASSERT_TRUE(watcher.poll().empty());
    const auto previous_look = watcher.last_observed_ns();
    ASSERT_GT(previous_look, list.timestamp_ns);

    loaded_module library;
    ASSERT_NE(library.function(), nullptr) << k_test_module_path;
    const auto deltas = watcher.poll();

    ASSERT_EQ(deltas.size(), 1U);
    EXPECT_EQ(deltas[0].operation, maps_delta_record::op::add);
    EXPECT_EQ(deltas[0].timestamp_ns, previous_look);
    EXPECT_EQ(deltas[0].module.path, k_test_module_path);
    expect_inside(address_of(library.function()), deltas[0].module);
    EXPECT_TRUE(watcher.poll().empty());

    // The watcher keeps what it saw: unloading the library is the next change.
    library.unload();
    ASSERT_FALSE(is_test_module_loaded());
    const auto removed = watcher.poll();

    ASSERT_EQ(removed.size(), 1U);
    EXPECT_EQ(removed[0].operation, maps_delta_record::op::remove);
    EXPECT_EQ(removed[0].module.path, k_test_module_path);
}

TEST(dl_module_watcher_test, unloaded_library_gives_one_remove)
{
    ASSERT_FALSE(is_test_module_loaded());
    loaded_module library;
    ASSERT_NE(library.function(), nullptr) << k_test_module_path;
    const auto function = address_of(library.function());

    dl_module_watcher watcher;
    const auto        list = watcher.snapshot();
    ASSERT_NE(std::ranges::find(list.modules, k_test_module_path, &module_info::path),
              list.modules.end());

    library.unload();
    ASSERT_FALSE(is_test_module_loaded());
    const auto before = clocks::timeline::now_ns();
    const auto deltas = watcher.poll();
    const auto after  = clocks::timeline::now_ns();

    ASSERT_EQ(deltas.size(), 1U);
    EXPECT_EQ(deltas[0].operation, maps_delta_record::op::remove);
    EXPECT_GE(deltas[0].timestamp_ns, before);
    EXPECT_LE(deltas[0].timestamp_ns, after);
    EXPECT_EQ(deltas[0].module.path, k_test_module_path);
    expect_inside(function, deltas[0].module);
    EXPECT_TRUE(watcher.poll().empty());
}
}  // namespace rocprofsys::services::callstack
