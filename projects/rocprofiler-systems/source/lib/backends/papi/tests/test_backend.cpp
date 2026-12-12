// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "fixture_interface.hpp"
#include "mock_wrapper.hpp"

#include "backends/papi/backend.hpp"
#include "backends/papi/types.hpp"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <iterator>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace rocprofsys::backends::papi::tests
{
namespace
{
using ::testing::_;
using ::testing::AnyNumber;
using ::testing::DoAll;
using ::testing::HasSubstr;
using ::testing::InSequence;
using ::testing::IsNull;
using ::testing::NotNull;
using ::testing::Pointee;
using ::testing::Return;
using ::testing::SetArgPointee;
using ::testing::StrEq;

using sut_t = backend<mock_wrapper>;

constexpr int k_component    = 2;
constexpr int k_event_code   = 0x40000010;
constexpr int k_old_version  = 0x06000000;
constexpr int k_preset_ins   = mock_wrapper::k_preset_mask | 0x32;
constexpr int k_preset_cyc   = mock_wrapper::k_preset_mask | 0x3b;
constexpr int k_native_a     = mock_wrapper::k_native_mask | 0x10;
constexpr int k_native_a_x   = mock_wrapper::k_native_mask | 0x11;
constexpr int k_native_a_mod = mock_wrapper::k_native_mask | 0x12;
constexpr int k_native_b     = mock_wrapper::k_native_mask | 0x20;
constexpr int k_native_rocm  = mock_wrapper::k_native_mask | 0x30;

// Enumeration answered from tables, the way PAPI walks its event lists: presets, then
// per component its natives, and after each native its unit masks.
struct fake_catalog
{
    struct native
    {
        int              code = 0;
        std::vector<int> unit_masks;
    };

    std::vector<int>                   presets;
    std::map<int, std::vector<native>> natives;  // by component index
    std::map<int, mock_event_info_t>   infos;    // by event code
    std::vector<mock_component_info_t> components;

    static int next_in(const std::vector<int>& codes, int* code)
    {
        const auto found = std::ranges::find(codes, *code);
        if(found == codes.end() || std::next(found) == codes.end())
        {
            return mock_wrapper::k_enoevnt;
        }
        *code = *std::next(found);
        return k_ok;
    }

    int enum_event(int* code, int modifier) const
    {
        if(modifier == mock_wrapper::k_enum_first)
        {
            if(presets.empty())
            {
                return mock_wrapper::k_enoevnt;
            }
            *code = presets.front();
            return k_ok;
        }
        return next_in(presets, code);
    }

    int enum_cmp_event(int* code, int modifier, int component) const
    {
        const auto& list = natives.at(component);
        if(modifier == mock_wrapper::k_enum_first)
        {
            if(list.empty())
            {
                return mock_wrapper::k_enoevnt;
            }
            *code = list.front().code;
            return k_ok;
        }
        if(modifier == mock_wrapper::k_enum_events)
        {
            std::vector<int> codes;
            std::ranges::transform(list, std::back_inserter(codes), &native::code);
            return next_in(codes, code);
        }
        for(const auto& event : list)
        {
            if(*code == event.code && !event.unit_masks.empty())
            {
                *code = event.unit_masks.front();
                return k_ok;
            }
            if(std::ranges::find(event.unit_masks, *code) != event.unit_masks.end())
            {
                return next_in(event.unit_masks, code);
            }
        }
        return mock_wrapper::k_enoevnt;
    }

    int get_event_info(int code, mock_event_info_t* info) const
    {
        *info = infos.at(code);
        return k_ok;
    }

    void install(gmock_api& api) const
    {
        EXPECT_CALL(api, enum_event(_, _))
            .Times(AnyNumber())
            .WillRepeatedly(
                [this](int* code, int modifier) { return enum_event(code, modifier); });
        EXPECT_CALL(api, num_components())
            .Times(AnyNumber())
            .WillRepeatedly(Return(static_cast<int>(components.size())));
        EXPECT_CALL(api, get_component_info(_))
            .Times(AnyNumber())
            .WillRepeatedly([this](int component) { return &components.at(component); });
        EXPECT_CALL(api, enum_cmp_event(_, _, _))
            .Times(AnyNumber())
            .WillRepeatedly([this](int* code, int modifier, int component) {
                return enum_cmp_event(code, modifier, component);
            });
        EXPECT_CALL(api, get_event_info(_, _))
            .Times(AnyNumber())
            .WillRepeatedly([this](int code, mock_event_info_t* info) {
                return get_event_info(code, info);
            });
    }
};

std::vector<std::string>
names_of(const std::vector<event_info>& events)
{
    std::vector<std::string> names;
    std::ranges::transform(events, std::back_inserter(names), &event_info::name);
    return names;
}

sut_t
make_backend()
{
    auto& api = *g_mock_api;
    EXPECT_CALL(api, library_init(mock_wrapper::k_ver_current))
        .WillOnce(Return(mock_wrapper::k_ver_current));
    EXPECT_CALL(api, thread_init(NotNull())).WillOnce(Return(k_ok));
    return sut_t{};
}

using papi_backend_test = fixture_interface;

// What releasing a started set does: PAPI_stop, then cleanup, then destroy.
void
expect_release_of_running_set(int handle = k_handle)
{
    EXPECT_CALL(*g_mock_api, stop(handle, IsNull())).WillOnce(Return(k_ok));
    EXPECT_CALL(*g_mock_api, cleanup_eventset(handle)).WillOnce(Return(k_ok));
    EXPECT_CALL(*g_mock_api, destroy_eventset(Pointee(handle))).WillOnce(Return(k_ok));
}

// What multiplexing a set on the component of name's event looks up first.
void
expect_component_lookup(const char* name)
{
    EXPECT_CALL(*g_mock_api, event_name_to_code(StrEq(name), NotNull()))
        .WillOnce(DoAll(SetArgPointee<1>(k_event_code), Return(k_ok)));
    EXPECT_CALL(*g_mock_api, get_event_component(k_event_code))
        .WillOnce(Return(k_component));
}

// ── Construction ────────────────────────────────────────────────────────────

TEST_F(papi_backend_test, constructor_initializes_library_then_threads)
{
    InSequence sequence;
    EXPECT_CALL(api(), library_init(mock_wrapper::k_ver_current))
        .WillOnce(Return(mock_wrapper::k_ver_current));
    EXPECT_CALL(api(), thread_init(NotNull())).WillOnce(Return(k_ok));

    const sut_t sut{};
}

TEST_F(papi_backend_test, constructor_throws_when_library_init_fails)
{
    EXPECT_CALL(api(), library_init(_)).WillOnce(Return(k_failure));
    expect_strerror(k_failure);

    try
    {
        const sut_t sut{};
        FAIL() << "expected error";
    } catch(const std::runtime_error& e)
    {
        EXPECT_THAT(e.what(), HasSubstr("PAPI_library_init"));
        EXPECT_THAT(e.what(), HasSubstr("mock error"));
    }
}

TEST_F(papi_backend_test, constructor_throws_when_library_version_differs)
{
    EXPECT_CALL(api(), library_init(_)).WillOnce(Return(k_old_version));

    try
    {
        const sut_t sut{};
        FAIL() << "expected error";
    } catch(const std::runtime_error& e)
    {
        EXPECT_THAT(e.what(), HasSubstr("version"));
    }
}

TEST_F(papi_backend_test, constructor_throws_when_thread_init_fails)
{
    EXPECT_CALL(api(), library_init(_)).WillOnce(Return(mock_wrapper::k_ver_current));
    EXPECT_CALL(api(), thread_init(_)).WillOnce(Return(k_failure));
    expect_strerror(k_failure);

    try
    {
        const sut_t sut{};
        FAIL() << "expected error";
    } catch(const std::runtime_error& e)
    {
        EXPECT_THAT(e.what(), HasSubstr("PAPI_thread_init"));
    }
}

TEST_F(papi_backend_test, error_names_unknown_code_when_strerror_returns_null)
{
    EXPECT_CALL(api(), library_init(_)).WillOnce(Return(k_failure));
    EXPECT_CALL(api(), strerror(k_failure)).WillOnce(Return(nullptr));

    try
    {
        const sut_t sut{};
        FAIL() << "expected error";
    } catch(const std::runtime_error& e)
    {
        EXPECT_THAT(e.what(), HasSubstr("unknown error"));
    }
}

// ── describe_events ─────────────────────────────────────────────────────────

constexpr int k_perf_event_index   = 0;
constexpr int k_net_index          = 1;
constexpr int k_other_index        = 2;  // coretemp: counted, for the whole process
constexpr int k_uncore_index       = 3;
constexpr int k_appio_index        = 4;  // thread granularity: counted per thread
constexpr int k_io_index           = 5;  // thread granularity, but process-wide
constexpr int k_system_granularity = 8;  // PAPI_GRN_SYS

const std::vector<mock_component_info_t>&
components()
{
    static const std::vector<mock_component_info_t> k_components = {
        { .name                = "perf_event",
          .disabled            = 0,
          .default_granularity = mock_wrapper::k_grn_thr },
        { .name = "net", .disabled = 0, .default_granularity = k_system_granularity },
        { .name                = "coretemp",
          .disabled            = 0,
          .default_granularity = k_system_granularity },
        { .name                = "perf_event_uncore",
          .disabled            = 0,
          .default_granularity = k_system_granularity },
        { .name                = "appio",
          .disabled            = 0,
          .default_granularity = mock_wrapper::k_grn_thr },
        { .name = "io", .disabled = 0, .default_granularity = mock_wrapper::k_grn_thr },
    };
    return k_components;
}

// PAPI knows name as code, with info, filed under the component of info.
void
expect_known_event(const char* name, int code, const mock_event_info_t& info)
{
    EXPECT_CALL(*g_mock_api, event_name_to_code(StrEq(name), NotNull()))
        .WillRepeatedly(DoAll(SetArgPointee<1>(code), Return(k_ok)));
    EXPECT_CALL(*g_mock_api, get_event_info(code, NotNull()))
        .WillRepeatedly(DoAll(SetArgPointee<1>(info), Return(k_ok)));
    EXPECT_CALL(*g_mock_api, get_component_info(info.component_index))
        .WillRepeatedly(Return(&components().at(info.component_index)));
}

// Throwaway sets that every name but those in refused can be added to.
void
allow_throwaway_sets(const std::vector<std::string>& refused = {})
{
    auto& api = *g_mock_api;
    EXPECT_CALL(api, create_eventset(NotNull()))
        .Times(AnyNumber())
        .WillRepeatedly(DoAll(SetArgPointee<0>(k_handle), Return(k_ok)));
    EXPECT_CALL(api, add_named_event(k_handle, _))
        .Times(AnyNumber())
        .WillRepeatedly(Return(k_ok));
    for(const auto& name : refused)
    {
        EXPECT_CALL(api, add_named_event(k_handle, StrEq(name)))
            .Times(AnyNumber())
            .WillRepeatedly(Return(k_conflict));
    }
    EXPECT_CALL(api, stop(k_handle, IsNull()))
        .Times(AnyNumber())
        .WillRepeatedly(Return(k_no_component));
    EXPECT_CALL(api, cleanup_eventset(k_handle))
        .Times(AnyNumber())
        .WillRepeatedly(Return(k_ok));
    EXPECT_CALL(api, destroy_eventset(NotNull()))
        .Times(AnyNumber())
        .WillRepeatedly(Return(k_ok));
    EXPECT_CALL(api, strerror(_)).Times(AnyNumber()).WillRepeatedly(Return("mock error"));
}

TEST_F(papi_backend_test, describe_events_tells_scope_and_title_of_each_name_in_order)
{
    const auto sut = make_backend();
    allow_throwaway_sets();
    expect_known_event("perf::INSTRUCTIONS", k_native_a,
                       { .symbol          = "perf::INSTRUCTIONS",
                         .short_descr     = "Instructions",
                         .long_descr      = "Retired instructions",
                         .component_index = k_perf_event_index });
    expect_known_event("PAPI_TOT_INS", k_preset_ins,
                       { .symbol          = "PAPI_TOT_INS",
                         .long_descr      = "Instructions completed",
                         .component_index = k_perf_event_index });
    expect_known_event("net:::eth0:rx", k_native_b,
                       { .symbol = "net:::eth0:rx", .component_index = k_net_index });
    const std::vector<std::string> names = { "perf::INSTRUCTIONS", "PAPI_TOT_INS",
                                             "net:::eth0:rx" };

    const auto events = sut.describe_events(names);

    ASSERT_EQ(events.size(), 3U);
    EXPECT_EQ(events[0].name, "perf::INSTRUCTIONS");
    EXPECT_EQ(events[0].title, "Instructions");
    EXPECT_EQ(events[0].description, "Retired instructions");
    EXPECT_EQ(events[0].scope, event_scope::thread);
    EXPECT_EQ(events[1].title, "PAPI_TOT_INS");  // no short description: the name
    EXPECT_EQ(events[1].scope, event_scope::thread);
    EXPECT_EQ(events[2].scope, event_scope::process);
}

TEST_F(papi_backend_test, uses_perf_event_by_component_of_the_event)
{
    const auto sut = make_backend();
    expect_known_event(
        "perf::INSTRUCTIONS", k_native_a,
        { .symbol = "perf::INSTRUCTIONS", .component_index = k_perf_event_index });
    expect_known_event("PAPI_TOT_INS", k_preset_ins,
                       { .symbol = "PAPI_TOT_INS", .component_index = k_net_index });
    expect_known_event("net:::eth0:rx", k_native_b,
                       { .symbol = "net:::eth0:rx", .component_index = k_net_index });
    EXPECT_CALL(api(), event_name_to_code(StrEq("NOT_AN_EVENT"), NotNull()))
        .WillOnce(Return(mock_wrapper::k_enoevnt));

    EXPECT_TRUE(sut.uses_perf_event("perf::INSTRUCTIONS"));
    EXPECT_TRUE(sut.uses_perf_event("PAPI_TOT_INS"));  // a preset, whatever its component
    EXPECT_FALSE(sut.uses_perf_event("net:::eth0:rx"));
    EXPECT_FALSE(sut.uses_perf_event("NOT_AN_EVENT"));
}

TEST_F(papi_backend_test, describe_events_keeps_the_name_the_caller_passed)
{
    const auto sut = make_backend();
    allow_throwaway_sets();
    expect_known_event(
        "perf::cycles", k_native_a,
        { .symbol = "perf::CYCLES", .component_index = k_perf_event_index });
    const std::vector<std::string> names = { "perf::cycles" };

    const auto events = sut.describe_events(names);

    ASSERT_EQ(events.size(), 1U);
    EXPECT_EQ(events[0].name, "perf::cycles");
}

TEST_F(papi_backend_test, describe_events_counts_a_preset_per_thread_in_any_component)
{
    const auto sut = make_backend();
    allow_throwaway_sets();
    expect_known_event("PAPI_TOT_INS", k_preset_ins,
                       { .symbol = "PAPI_TOT_INS", .component_index = k_other_index });
    const std::vector<std::string> names = { "PAPI_TOT_INS" };

    const auto events = sut.describe_events(names);

    ASSERT_EQ(events.size(), 1U);
    EXPECT_EQ(events[0].scope, event_scope::thread);
}

TEST_F(papi_backend_test, describe_events_names_every_name_that_cannot_be_counted_here)
{
    const auto sut = make_backend();
    allow_throwaway_sets({ "perf::REJECTED" });
    EXPECT_CALL(api(), event_name_to_code(StrEq("NOT_AN_EVENT"), NotNull()))
        .WillOnce(Return(mock_wrapper::k_enoevnt));
    expect_known_event(
        "perf::REJECTED", k_native_a,
        { .symbol = "perf::REJECTED", .component_index = k_perf_event_index });
    expect_known_event(
        "PAPI_TOT_INS", k_preset_ins,
        { .symbol = "PAPI_TOT_INS", .component_index = k_perf_event_index });
    const std::vector<std::string> names = { "NOT_AN_EVENT", "PAPI_TOT_INS",
                                             "perf::REJECTED" };

    try
    {
        static_cast<void>(sut.describe_events(names));
        FAIL() << "expected std::invalid_argument";
    } catch(const std::invalid_argument& e)
    {
        EXPECT_STREQ(e.what(),
                     "events that cannot be counted here: NOT_AN_EVENT, perf::REJECTED");
    }
}

TEST_F(papi_backend_test, describe_events_counts_a_thread_granular_component_per_thread)
{
    const auto sut = make_backend();
    allow_throwaway_sets();
    expect_known_event(
        "appio:::READ_BYTES", k_native_a,
        { .symbol = "appio:::READ_BYTES", .component_index = k_appio_index });
    const std::vector<std::string> names = { "appio:::READ_BYTES" };

    const auto events = sut.describe_events(names);

    ASSERT_EQ(events.size(), 1U);
    EXPECT_EQ(events[0].scope, event_scope::thread);
}

TEST_F(papi_backend_test,
       describe_events_counts_io_per_process_despite_thread_granularity)
{
    const auto sut = make_backend();
    allow_throwaway_sets();
    expect_known_event("io:::rchar", k_native_a,
                       { .symbol = "io:::rchar", .component_index = k_io_index });
    const std::vector<std::string> names = { "io:::rchar" };

    const auto events = sut.describe_events(names);

    ASSERT_EQ(events.size(), 1U);
    EXPECT_EQ(events[0].scope, event_scope::process);
}

TEST_F(papi_backend_test,
       describe_events_counts_events_of_any_other_component_per_process)
{
    const auto sut = make_backend();
    allow_throwaway_sets();
    expect_known_event("coretemp:::cpu", k_native_a,
                       { .symbol = "coretemp:::cpu", .component_index = k_other_index });
    const std::vector<std::string> names = { "coretemp:::cpu" };

    const auto events = sut.describe_events(names);

    ASSERT_EQ(events.size(), 1U);
    EXPECT_EQ(events[0].scope, event_scope::process);
}

TEST_F(papi_backend_test, describe_events_names_every_event_of_an_excluded_component)
{
    const auto sut = make_backend();
    allow_throwaway_sets();
    expect_known_event(
        "perf_event_uncore:::cpu", k_native_a,
        { .symbol = "perf_event_uncore:::cpu", .component_index = k_uncore_index });
    expect_known_event(
        "PAPI_TOT_INS", k_preset_ins,
        { .symbol = "PAPI_TOT_INS", .component_index = k_perf_event_index });
    const std::vector<std::string> names = { "PAPI_TOT_INS", "perf_event_uncore:::cpu" };

    try
    {
        static_cast<void>(sut.describe_events(names));
        FAIL() << "expected std::invalid_argument";
    } catch(const std::invalid_argument& e)
    {
        EXPECT_STREQ(e.what(), "events of an excluded component: "
                               "perf_event_uncore:::cpu (perf_event_uncore)");
    }
}

TEST_F(papi_backend_test, describe_events_throws_for_other_lookup_failures)
{
    const auto sut = make_backend();
    EXPECT_CALL(api(), event_name_to_code(_, _)).WillOnce(Return(k_failure));
    expect_strerror(k_failure);

    EXPECT_THROW(static_cast<void>(sut.describe_events(two_events())),
                 std::runtime_error);
}

TEST_F(papi_backend_test, describe_events_throws_when_event_cannot_be_described)
{
    const auto sut = make_backend();
    EXPECT_CALL(api(), event_name_to_code(_, _))
        .WillOnce(DoAll(SetArgPointee<1>(k_event_code), Return(k_ok)));
    EXPECT_CALL(api(), get_event_info(k_event_code, _)).WillOnce(Return(k_failure));
    expect_strerror(k_failure);

    EXPECT_THROW(static_cast<void>(sut.describe_events(two_events())),
                 std::runtime_error);
}

TEST_F(papi_backend_test, describe_events_throws_when_component_is_missing)
{
    const auto              sut = make_backend();
    const mock_event_info_t info{ .symbol          = "PAPI_TOT_INS",
                                  .component_index = k_component };
    EXPECT_CALL(api(), event_name_to_code(_, _))
        .WillOnce(DoAll(SetArgPointee<1>(k_event_code), Return(k_ok)));
    EXPECT_CALL(api(), get_event_info(k_event_code, _))
        .WillOnce(DoAll(SetArgPointee<1>(info), Return(k_ok)));
    EXPECT_CALL(api(), get_component_info(k_component)).WillOnce(Return(nullptr));

    EXPECT_THROW(static_cast<void>(sut.describe_events(two_events())),
                 std::runtime_error);
}

// ── countable_events ────────────────────────────────────────────────────────

TEST_F(papi_backend_test, countable_events_lists_presets_then_natives_with_unit_masks)
{
    const auto   sut = make_backend();
    fake_catalog catalog;
    catalog.presets    = { k_preset_ins, k_preset_cyc };
    catalog.components = { { .name                = "perf_event",
                             .disabled            = 0,
                             .default_granularity = mock_wrapper::k_grn_thr } };
    catalog.natives[0] = { { .code = k_native_a, .unit_masks = { k_native_a_x } },
                           { .code = k_native_b, .unit_masks = {} } };
    catalog.infos      = { { k_preset_ins, { .symbol = "PAPI_TOT_INS" } },
                           { k_preset_cyc, { .symbol = "PAPI_TOT_CYC" } },
                           { k_native_a, { .symbol = "perf::A" } },
                           { k_native_a_x, { .symbol = "perf::A:X" } },
                           { k_native_b, { .symbol = "perf::B" } } };
    catalog.install(api());
    allow_throwaway_sets();

    const auto events = sut.countable_events();

    EXPECT_EQ(names_of(events),
              (std::vector<std::string>{ "PAPI_TOT_INS", "PAPI_TOT_CYC", "perf::A",
                                         "perf::A:X", "perf::B" }));
    ASSERT_EQ(events.size(), 5U);
    EXPECT_EQ(events[2].scope, event_scope::thread);
    EXPECT_EQ(events[2].title, "perf::A");  // no short description: the name
}

TEST_F(papi_backend_test, countable_events_counts_net_events_per_process)
{
    const auto   sut = make_backend();
    fake_catalog catalog;
    catalog.components = { { .name                = "perf_event",
                             .disabled            = 0,
                             .default_granularity = mock_wrapper::k_grn_thr },
                           { .name = "net", .disabled = 0 } };
    catalog.natives[0] = { { .code = k_native_a, .unit_masks = {} } };
    catalog.natives[1] = { { .code = k_native_b, .unit_masks = {} } };
    catalog.infos      = { { k_native_a, { .symbol = "perf::A", .component_index = 0 } },
                           { k_native_b,
                             { .symbol = "net:::eth0:rx", .component_index = 1 } } };
    catalog.install(api());
    allow_throwaway_sets();

    const auto events = sut.countable_events();

    ASSERT_EQ(events.size(), 2U);
    EXPECT_EQ(events[0].scope, event_scope::thread);
    EXPECT_EQ(events[1].name, "net:::eth0:rx");
    EXPECT_EQ(events[1].scope, event_scope::process);
}

TEST_F(papi_backend_test, countable_events_counts_every_enabled_component_but_the_uncore)
{
    const auto   sut = make_backend();
    fake_catalog catalog;
    catalog.components = {
        { .name                = "perf_event",
          .disabled            = 0,
          .default_granularity = mock_wrapper::k_grn_thr },
        { .name = "coretemp", .disabled = 0, .default_granularity = k_system_granularity }
    };
    catalog.natives[0] = { { .code = k_native_a, .unit_masks = {} } };
    catalog.natives[1] = { { .code = k_native_b, .unit_masks = {} } };
    catalog.infos      = { { k_native_a, { .symbol = "perf::A", .component_index = 0 } },
                           { k_native_b,
                             { .symbol = "coretemp:::cpu", .component_index = 1 } } };
    catalog.install(api());
    allow_throwaway_sets();

    const auto events = sut.countable_events();

    ASSERT_EQ(events.size(), 2U);
    EXPECT_EQ(events[0].scope, event_scope::thread);
    EXPECT_EQ(events[1].name, "coretemp:::cpu");
    EXPECT_EQ(events[1].scope, event_scope::process);
}

TEST_F(papi_backend_test, countable_events_skips_the_uncore_and_disabled_components)
{
    const auto   sut = make_backend();
    fake_catalog catalog;
    catalog.components = {
        { .name                = "perf_event",
          .disabled            = 0,
          .default_granularity = mock_wrapper::k_grn_thr },
        { .name = "perf_event_uncore", .disabled = 0 },
        { .name = "net", .disabled = k_failure },
        { .name = "net", .disabled = mock_wrapper::k_edelay_init },
    };
    catalog.natives[0] = { { .code = k_native_a, .unit_masks = {} } };
    catalog.natives[3] = { { .code = k_native_rocm, .unit_masks = {} } };
    catalog.infos      = { { k_native_a, { .symbol = "perf::A" } },
                           { k_native_rocm,
                             { .symbol = "net:::lo:tx", .component_index = 3 } } };
    catalog.install(api());
    allow_throwaway_sets();

    // natives.at() throws for components 1 and 2, so enumerating either one fails.
    const auto events = sut.countable_events();

    EXPECT_EQ(names_of(events), (std::vector<std::string>{ "perf::A", "net:::lo:tx" }));
}

TEST_F(papi_backend_test, countable_events_drops_modifiers_and_repeated_symbols)
{
    const auto   sut = make_backend();
    fake_catalog catalog;
    catalog.presets    = { k_preset_ins };
    catalog.components = { { .name                = "perf_event",
                             .disabled            = 0,
                             .default_granularity = mock_wrapper::k_grn_thr },
                           { .name                = "perf_event",
                             .disabled            = 0,
                             .default_granularity = mock_wrapper::k_grn_thr } };
    catalog.natives[0] = { { .code = k_native_a, .unit_masks = { k_native_a_mod } } };
    catalog.natives[1] = catalog.natives[0];
    catalog.infos      = { { k_preset_ins, { .symbol = "PAPI_TOT_INS" } },
                           { k_native_a, { .symbol = "perf::A" } },
                           { k_native_a_mod, { .symbol = "perf::A:u=0" } } };
    catalog.install(api());
    allow_throwaway_sets();

    const auto events = sut.countable_events();

    EXPECT_EQ(names_of(events), (std::vector<std::string>{ "PAPI_TOT_INS", "perf::A" }));
}

TEST_F(papi_backend_test, countable_events_leaves_out_events_that_cannot_be_added_alone)
{
    const auto   sut = make_backend();
    fake_catalog catalog;
    catalog.presets    = { k_preset_ins, k_preset_cyc };
    catalog.components = { { .name                = "perf_event",
                             .disabled            = 0,
                             .default_granularity = mock_wrapper::k_grn_thr } };
    catalog.natives[0] = { { .code = k_native_a, .unit_masks = {} } };
    catalog.infos      = { { k_preset_ins, { .symbol = "PAPI_TOT_INS" } },
                           { k_preset_cyc, { .symbol = "PAPI_TOT_CYC" } },
                           { k_native_a, { .symbol = "perf::A" } } };
    catalog.install(api());
    allow_throwaway_sets({ "PAPI_TOT_CYC" });

    const auto events = sut.countable_events();

    EXPECT_EQ(names_of(events), (std::vector<std::string>{ "PAPI_TOT_INS", "perf::A" }));
}

TEST_F(papi_backend_test,
       countable_events_throws_when_an_enumerated_event_cannot_be_described)
{
    const auto sut = make_backend();
    EXPECT_CALL(api(), enum_event(NotNull(), mock_wrapper::k_enum_first))
        .WillOnce(DoAll(SetArgPointee<0>(k_preset_ins), Return(k_ok)));
    EXPECT_CALL(api(), get_event_info(k_preset_ins, _)).WillOnce(Return(k_failure));
    expect_strerror(k_failure);

    EXPECT_THROW(static_cast<void>(sut.countable_events()), std::runtime_error);
}

TEST_F(papi_backend_test, countable_events_throws_when_no_event_set_can_be_created)
{
    const auto   sut = make_backend();
    fake_catalog catalog;
    catalog.presets    = { k_preset_ins };
    catalog.components = { { .name                = "perf_event",
                             .disabled            = 0,
                             .default_granularity = mock_wrapper::k_grn_thr } };
    catalog.infos      = { { k_preset_ins, { .symbol = "PAPI_TOT_INS" } } };
    catalog.install(api());
    EXPECT_CALL(api(), create_eventset(_)).WillOnce(Return(k_failure));
    expect_strerror(k_failure);

    EXPECT_THROW(static_cast<void>(sut.countable_events()), std::runtime_error);
}

// ── reserve_counters ────────────────────────────────────────────────────────

TEST_F(papi_backend_test, reserve_counters_creates_count_sets_then_releases_all)
{
    constexpr int k_second_handle = k_handle + 1;
    const auto    sut             = make_backend();
    {
        InSequence sequence;
        expect_create(k_handle);
        expect_create(k_second_handle);
    }
    expect_release(k_handle);
    expect_release(k_second_handle);

    sut.reserve_counters(2);
}

TEST_F(papi_backend_test, reserve_counters_releases_created_sets_when_creation_fails)
{
    const auto sut = make_backend();
    {
        InSequence sequence;
        expect_create(k_handle);
        EXPECT_CALL(api(), create_eventset(NotNull())).WillOnce(Return(k_failure));
        expect_strerror(k_failure);
        expect_release(k_handle);
    }

    EXPECT_THROW(sut.reserve_counters(2), std::runtime_error);
}

// ── start_thread_counter ────────────────────────────────────────────────────

constexpr long long k_first_count  = 1000;
constexpr long long k_second_count = 2000;

auto
write_counts()
{
    return [](int /*event_set*/, long long* values) {
        values[0] = k_first_count;
        values[1] = k_second_count;
        return k_ok;
    };
}

// What starting a counter on two_events() does after the thread is registered.
void
expect_set_started()
{
    fixture_interface::expect_create();
    fixture_interface::expect_add(two_events());
    EXPECT_CALL(*g_mock_api, start(k_handle)).WillOnce(Return(k_ok));
}

TEST_F(papi_backend_test, start_thread_counter_registers_then_creates_adds_and_starts)
{
    const auto sut = make_backend();
    {
        InSequence sequence;
        EXPECT_CALL(api(), register_thread()).WillOnce(Return(k_ok));
        expect_set_started();
        // The set goes first, the thread last.
        expect_release_of_running_set();
        EXPECT_CALL(api(), unregister_thread()).WillOnce(Return(k_ok));
    }

    const auto counter = sut.start_thread_counter(two_events(), multiplexing::off);
}

TEST_F(papi_backend_test, start_thread_counter_multiplexes_on_first_events_component)
{
    const auto sut = make_backend();
    {
        InSequence sequence;
        EXPECT_CALL(api(), register_thread()).WillOnce(Return(k_ok));
        expect_component_lookup("PAPI_TOT_INS");
        expect_create();
        EXPECT_CALL(api(), assign_eventset_component(k_handle, k_component))
            .WillOnce(Return(k_ok));
        EXPECT_CALL(api(), set_multiplex(k_handle)).WillOnce(Return(k_ok));
        expect_add(two_events());
        EXPECT_CALL(api(), start(k_handle)).WillOnce(Return(k_ok));
        expect_release_of_running_set();
        EXPECT_CALL(api(), unregister_thread()).WillOnce(Return(k_ok));
    }

    const auto counter = sut.start_thread_counter(two_events(), multiplexing::on);
}

TEST_F(papi_backend_test, start_thread_counter_rejects_no_events_and_too_many_before_papi)
{
    const auto                     sut = make_backend();
    const std::vector<std::string> none;
    const std::vector<std::string> too_many(k_max_events + 1, "PAPI_TOT_INS");

    EXPECT_THROW(static_cast<void>(sut.start_thread_counter(none, multiplexing::on)),
                 std::invalid_argument);
    EXPECT_THROW(static_cast<void>(sut.start_thread_counter(too_many, multiplexing::off)),
                 std::invalid_argument);
}

TEST_F(papi_backend_test, start_thread_counter_accepts_max_events)
{
    const auto                     sut = make_backend();
    const std::vector<std::string> names(k_max_events, "PAPI_TOT_INS");
    EXPECT_CALL(api(), register_thread()).WillOnce(Return(k_ok));
    expect_create();
    EXPECT_CALL(api(), add_named_event(k_handle, StrEq("PAPI_TOT_INS")))
        .Times(k_max_events)
        .WillRepeatedly(Return(k_ok));
    EXPECT_CALL(api(), start(k_handle)).WillOnce(Return(k_ok));
    expect_release_of_running_set();
    EXPECT_CALL(api(), unregister_thread()).WillOnce(Return(k_ok));

    const auto counter = sut.start_thread_counter(names, multiplexing::off);
}

TEST_F(papi_backend_test,
       start_thread_counter_throws_and_unregisters_when_event_has_no_component)
{
    const auto sut = make_backend();
    {
        InSequence sequence;
        EXPECT_CALL(api(), register_thread()).WillOnce(Return(k_ok));
        EXPECT_CALL(api(), event_name_to_code(_, _))
            .WillOnce(DoAll(SetArgPointee<1>(k_event_code), Return(k_ok)));
        EXPECT_CALL(api(), get_event_component(k_event_code)).WillOnce(Return(k_failure));
        expect_strerror(k_failure);
        EXPECT_CALL(api(), unregister_thread()).WillOnce(Return(k_ok));
    }

    EXPECT_THROW(
        static_cast<void>(sut.start_thread_counter(two_events(), multiplexing::on)),
        std::runtime_error);
}

TEST_F(papi_backend_test,
       start_thread_counter_throws_and_registers_nothing_when_thread_fails)
{
    const auto sut = make_backend();
    EXPECT_CALL(api(), register_thread()).WillOnce(Return(k_failure));
    expect_strerror(k_failure);

    EXPECT_THROW(
        static_cast<void>(sut.start_thread_counter(two_events(), multiplexing::off)),
        std::runtime_error);
}

TEST_F(papi_backend_test, start_thread_counter_failure_releases_the_set_then_the_thread)
{
    const auto sut = make_backend();
    {
        InSequence sequence;
        EXPECT_CALL(api(), register_thread()).WillOnce(Return(k_ok));
        expect_create();
        expect_add(two_events());
        EXPECT_CALL(api(), start(k_handle)).WillOnce(Return(k_failure));
        expect_strerror(k_failure);
        expect_release_of_running_set();
        EXPECT_CALL(api(), unregister_thread()).WillOnce(Return(k_ok));
    }

    EXPECT_THROW(
        static_cast<void>(sut.start_thread_counter(two_events(), multiplexing::off)),
        std::runtime_error);
}

TEST_F(papi_backend_test, start_thread_counter_names_the_event_that_cannot_be_added)
{
    const auto sut = make_backend();
    {
        InSequence sequence;
        EXPECT_CALL(api(), register_thread()).WillOnce(Return(k_ok));
        expect_create();
        EXPECT_CALL(api(), add_named_event(k_handle, StrEq("PAPI_TOT_INS")))
            .WillOnce(Return(k_ok));
        EXPECT_CALL(api(), add_named_event(k_handle, StrEq("PAPI_TOT_CYC")))
            .WillOnce(Return(k_conflict));
        expect_strerror(k_conflict);
        expect_release_of_running_set();
        EXPECT_CALL(api(), unregister_thread()).WillOnce(Return(k_ok));
    }

    try
    {
        static_cast<void>(sut.start_thread_counter(two_events(), multiplexing::off));
        FAIL() << "expected error";
    } catch(const std::runtime_error& e)
    {
        EXPECT_THAT(e.what(), HasSubstr("PAPI_TOT_CYC"));
    }
}

TEST_F(papi_backend_test, start_thread_counter_multiplex_failure_throws_and_releases_all)
{
    const auto sut = make_backend();
    {
        InSequence sequence;
        EXPECT_CALL(api(), register_thread()).WillOnce(Return(k_ok));
        expect_component_lookup("PAPI_TOT_INS");
        expect_create();
        EXPECT_CALL(api(), assign_eventset_component(k_handle, k_component))
            .WillOnce(Return(k_ok));
        EXPECT_CALL(api(), set_multiplex(k_handle)).WillOnce(Return(k_failure));
        expect_strerror(k_failure);
        expect_release_of_running_set();
        EXPECT_CALL(api(), unregister_thread()).WillOnce(Return(k_ok));
    }

    EXPECT_THROW(
        static_cast<void>(sut.start_thread_counter(two_events(), multiplexing::on)),
        std::runtime_error);
}

// ── start_process_counter ───────────────────────────────────────────────────

TEST_F(papi_backend_test, start_process_counter_starts_a_set_without_touching_the_thread)
{
    const auto sut = make_backend();
    {
        InSequence sequence;
        expect_set_started();
        expect_release_of_running_set();
    }

    // StrictMock: register_thread and unregister_thread are not expected.
    const auto counter = sut.start_process_counter(two_events());
}

TEST_F(papi_backend_test, start_process_counter_rejects_no_events)
{
    const auto                     sut = make_backend();
    const std::vector<std::string> none;

    EXPECT_THROW(static_cast<void>(sut.start_process_counter(none)),
                 std::invalid_argument);
}

TEST_F(papi_backend_test, start_process_counter_failure_releases_the_set)
{
    const auto sut = make_backend();
    {
        InSequence sequence;
        expect_create();
        expect_add(two_events());
        EXPECT_CALL(api(), start(k_handle)).WillOnce(Return(k_failure));
        expect_strerror(k_failure);
        expect_release_of_running_set();
    }

    EXPECT_THROW(static_cast<void>(sut.start_process_counter(two_events())),
                 std::runtime_error);
}

// ── counter ─────────────────────────────────────────────────────────────────

class papi_counter_fixture_interface : public papi_backend_test
{
protected:
    // A started process counter on two_events(); it releases its set when destroyed.
    static sut_t::counter make_counter(const sut_t& sut)
    {
        expect_set_started();
        return sut.start_process_counter(two_events());
    }
};

using papi_counter_test = papi_counter_fixture_interface;

TEST_F(papi_counter_test, read_returns_counts_in_event_order)
{
    const auto sut     = make_backend();
    const auto counter = make_counter(sut);
    EXPECT_CALL(api(), read(k_handle, NotNull())).WillOnce(write_counts());
    expect_release_of_running_set();

    const auto counted = counter.read();

    EXPECT_EQ(counted[0], k_first_count);
    EXPECT_EQ(counted[1], k_second_count);
    EXPECT_EQ(counted[2], 0);
}

TEST_F(papi_counter_test, try_read_is_noexcept_and_writes_counts_in_event_order)
{
    static_assert(noexcept(
        std::declval<const sut_t::counter&>().try_read(std::declval<counter_values&>())));
    const auto sut     = make_backend();
    const auto counter = make_counter(sut);
    EXPECT_CALL(api(), read(k_handle, NotNull())).WillOnce(write_counts());
    expect_release_of_running_set();
    counter_values values = {};

    const bool is_read = counter.try_read(values);

    EXPECT_TRUE(is_read);
    EXPECT_EQ(values[0], k_first_count);
    EXPECT_EQ(values[1], k_second_count);
}

TEST_F(papi_counter_test, try_read_returns_false_on_failure_without_error_text)
{
    const auto sut     = make_backend();
    const auto counter = make_counter(sut);
    EXPECT_CALL(api(), read(k_handle, NotNull())).WillOnce(Return(k_failure));
    expect_release_of_running_set();
    counter_values values = {};

    const bool is_read = counter.try_read(values);

    EXPECT_FALSE(is_read);
}

TEST_F(papi_counter_test, read_and_stop_throw_on_failure)
{
    const auto sut     = make_backend();
    auto       counter = make_counter(sut);
    EXPECT_CALL(api(), read(k_handle, NotNull())).WillOnce(Return(k_failure));
    EXPECT_CALL(api(), stop(k_handle, NotNull())).WillOnce(Return(k_failure));
    expect_strerror(k_failure);
    expect_release_of_running_set();

    EXPECT_THROW(static_cast<void>(counter.read()), std::runtime_error);
    EXPECT_THROW(static_cast<void>(counter.stop()), std::runtime_error);
}

TEST_F(papi_counter_test, stop_returns_the_final_counts_and_the_destructor_releases)
{
    const auto sut     = make_backend();
    auto       counter = make_counter(sut);
    {
        InSequence sequence;
        EXPECT_CALL(api(), stop(k_handle, NotNull())).WillOnce(write_counts());
        expect_release_of_running_set();
    }

    const auto stopped = counter.stop();

    EXPECT_EQ(stopped[0], k_first_count);
    EXPECT_EQ(stopped[1], k_second_count);
}

TEST_F(papi_counter_test, move_construction_releases_once)
{
    const auto sut    = make_backend();
    auto       source = make_counter(sut);
    expect_release_of_running_set();

    // StrictMock fails if the moved-from counter also releases.
    const auto target = std::move(source);
}

TEST_F(papi_counter_test, move_construction_unregisters_the_thread_once)
{
    const auto sut = make_backend();
    EXPECT_CALL(api(), register_thread()).WillOnce(Return(k_ok));
    expect_set_started();
    auto source = sut.start_thread_counter(two_events(), multiplexing::off);
    expect_release_of_running_set();
    EXPECT_CALL(api(), unregister_thread()).WillOnce(Return(k_ok));

    const auto target = std::move(source);
}

// ── releasing a set and unregistering a thread ──────────────────────────────

TEST_F(papi_counter_test, release_ignores_the_status_of_stop)
{
    const auto                    sut = make_backend();
    std::optional<sut_t::counter> counter{ make_counter(sut) };
    // strerror is not expected: a failed stop is not reported, cleanup tells if it ran.
    EXPECT_CALL(api(), stop(k_handle, IsNull())).WillOnce(Return(k_failure));
    EXPECT_CALL(api(), cleanup_eventset(k_handle)).WillOnce(Return(k_ok));
    EXPECT_CALL(api(), destroy_eventset(Pointee(k_handle))).WillOnce(Return(k_ok));

    EXPECT_NO_THROW(counter.reset());
}

TEST_F(papi_counter_test, release_failure_is_logged_not_thrown)
{
    const auto                    sut = make_backend();
    std::optional<sut_t::counter> counter{ make_counter(sut) };
    EXPECT_CALL(api(), stop(k_handle, IsNull())).WillOnce(Return(k_no_component));
    EXPECT_CALL(api(), cleanup_eventset(k_handle)).WillOnce(Return(k_failure));
    EXPECT_CALL(api(), destroy_eventset(Pointee(k_handle))).WillOnce(Return(k_ok));
    EXPECT_CALL(api(), strerror(_)).WillRepeatedly(Return("mock error"));

    EXPECT_NO_THROW(counter.reset());
}

TEST_F(papi_counter_test, unregister_failure_is_logged_not_thrown)
{
    const auto sut = make_backend();
    EXPECT_CALL(api(), register_thread()).WillOnce(Return(k_ok));
    expect_set_started();
    std::optional<sut_t::counter> counter{ sut.start_thread_counter(two_events(),
                                                                    multiplexing::off) };
    expect_release_of_running_set();
    EXPECT_CALL(api(), unregister_thread()).WillOnce(Return(k_failure));
    expect_strerror(k_failure);

    EXPECT_NO_THROW(counter.reset());
}

// ── check_fit ───────────────────────────────────────────────────────────────

TEST_F(papi_backend_test, check_fit_adds_every_event_to_a_throwaway_set)
{
    const auto sut = make_backend();
    {
        InSequence sequence;
        expect_create();
        expect_add(two_events());
        expect_release();
    }

    sut.check_fit(two_events(), multiplexing::off);
}

TEST_F(papi_backend_test, check_fit_multiplexes_the_throwaway_set_when_asked)
{
    const auto sut = make_backend();
    {
        InSequence sequence;
        expect_component_lookup("PAPI_TOT_INS");
        expect_create();
        EXPECT_CALL(api(), assign_eventset_component(k_handle, k_component))
            .WillOnce(Return(k_ok));
        EXPECT_CALL(api(), set_multiplex(k_handle)).WillOnce(Return(k_ok));
        expect_add(two_events());
        expect_release();
    }

    sut.check_fit(two_events(), multiplexing::on);
}

TEST_F(papi_backend_test, check_fit_does_nothing_for_no_events)
{
    const auto                     sut = make_backend();
    const std::vector<std::string> none;

    sut.check_fit(none, multiplexing::on);
}

TEST_F(papi_backend_test, check_fit_names_the_first_event_that_does_not_fit)
{
    const auto                     sut    = make_backend();
    const std::vector<std::string> events = { "PAPI_TOT_INS", "PAPI_TOT_CYC",
                                              "PAPI_BR_INS", "PAPI_L1_DCM" };
    {
        InSequence sequence;
        expect_create();
        expect_add({ events[0], events[1] });
        EXPECT_CALL(api(), add_named_event(k_handle, StrEq(events[2])))
            .WillOnce(Return(k_conflict));
        expect_strerror(k_conflict);
        expect_release();
    }

    try
    {
        sut.check_fit(events, multiplexing::off);
        FAIL() << "expected std::invalid_argument";
    } catch(const std::invalid_argument& e)
    {
        EXPECT_STREQ(e.what(), "event 'PAPI_BR_INS' cannot be counted together with "
                               "PAPI_TOT_INS, PAPI_TOT_CYC: mock error");
    }
}

TEST_F(papi_backend_test, check_fit_throws_error_when_no_event_set_can_be_created)
{
    const auto sut = make_backend();
    EXPECT_CALL(api(), create_eventset(_)).WillOnce(Return(k_failure));
    expect_strerror(k_failure);

    EXPECT_THROW(sut.check_fit(two_events(), multiplexing::off), std::runtime_error);
}

}  // namespace
}  // namespace rocprofsys::backends::papi::tests
