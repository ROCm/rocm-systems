// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// backend<fake_wrapper> event description, listing and component classification.

#include "backends/papi/types.hpp"
#include "fake_wrapper.hpp"
#include "test_support.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace
{
using namespace rocprofsys::backends::papi;
using namespace rocprofsys::backends::papi::testing;

// PAPI_EBUF, the code PAPI gives a component it disabled; backend<> passes it through.
constexpr std::int32_t k_buffer_exceeded = -20;

TEST(papi_backend, countable_preset_uses_its_short_description_as_title)
{
    const fake_papi papi;
    papi.state.presets = { { .name        = "PAPI_TOT_INS",
                             .short_descr = "Instr completed",
                             .long_descr  = "Instructions completed",
                             .umasks      = {} } };

    const auto events = papi.make_backend().countable_events();

    ASSERT_EQ(events.size(), 1U);
    EXPECT_EQ(events.at(0), (event_info{ .name        = "PAPI_TOT_INS",
                                         .title       = "Instr completed",
                                         .description = "Instructions completed",
                                         .scope       = event_scope::thread }));
}

TEST(papi_backend, countable_native_without_short_description_uses_name_as_title)
{
    const fake_papi papi;
    papi.state.components = { fake_component{
        .name     = "perf_event",
        .disabled = false,
        .natives  = { { .name        = "perf::CYCLES",
                        .short_descr = {},
                        .long_descr  = "PERF_COUNT_HW_CPU_CYCLES",
                        .umasks      = {} } } } };

    const auto events = papi.make_backend().countable_events();

    ASSERT_EQ(events.size(), 1U);
    EXPECT_EQ(events.at(0), (event_info{ .name        = "perf::CYCLES",
                                         .title       = "perf::CYCLES",
                                         .description = "PERF_COUNT_HW_CPU_CYCLES",
                                         .scope       = event_scope::thread }));
}

TEST(papi_backend, countable_events_lists_presets_before_natives)
{
    const fake_papi papi;
    papi.state.presets    = { event("PAPI_TOT_INS") };
    papi.state.components = { perf_event({ event("perf::CYCLES") }) };

    const auto events = papi.make_backend().countable_events();

    ASSERT_EQ(names_of(events),
              (std::vector<std::string>{ "PAPI_TOT_INS", "perf::CYCLES" }));
    EXPECT_EQ(events.at(1).description, "perf::CYCLES description");
}

TEST(papi_backend, countable_events_reads_only_the_first_perf_event_component)
{
    const fake_papi papi;
    papi.state.components = {
        component("io", { event("io:::rchar") }),
        perf_event({ event("perf::CYCLES") }),
        perf_event({ event("perf::CYCLES"), event("ONLY_IN_SECOND") }),
    };

    const auto events = papi.make_backend().countable_events();

    EXPECT_EQ(names_of(events),
              (std::vector<std::string>{ "perf::CYCLES", "io:::rchar" }));
}

TEST(papi_backend, countable_events_lists_net_events_last_as_process_wide)
{
    const auto papi = papi_with_components();

    const auto events = papi.make_backend().countable_events();

    ASSERT_EQ(names_of(events),
              (std::vector<std::string>{ "PAPI_TOT_INS", "perf::CYCLES", "io:::rchar",
                                         "net:::lo:rx:byte", "net:::lo:tx:byte" }));
    EXPECT_EQ(events.at(0).scope, event_scope::thread);
    EXPECT_EQ(events.at(1).scope, event_scope::thread);
    EXPECT_EQ(events.at(2).scope, event_scope::process);
    EXPECT_EQ(events.at(3).scope, event_scope::process);
    EXPECT_EQ(events.at(4).scope, event_scope::process);
}

TEST(papi_backend, countable_events_without_enabled_net_lists_no_process_events)
{
    const auto papi                      = papi_with_components();
    papi.state.components.at(2).disabled = true;

    const auto events = papi.make_backend().countable_events();

    EXPECT_EQ(names_of(events),
              (std::vector<std::string>{ "PAPI_TOT_INS", "perf::CYCLES", "io:::rchar" }));
}

TEST(papi_backend, countable_events_lists_a_repeated_preset_once)
{
    const fake_papi papi;
    papi.state.presets = { event("PAPI_TOT_INS"), event("PAPI_TOT_CYC"),
                           event("PAPI_TOT_INS") };

    const auto events = papi.make_backend().countable_events();

    EXPECT_EQ(names_of(events),
              (std::vector<std::string>{ "PAPI_TOT_INS", "PAPI_TOT_CYC" }));
}

TEST(papi_backend, countable_events_lists_unit_masks_but_not_modifiers)
{
    const fake_papi papi;
    papi.state.components = { perf_event(
        { event("perf::CACHE_L1D", { "READ", "u=0", "period=0", "MISS" }) }) };

    const auto events = papi.make_backend().countable_events();

    EXPECT_EQ(names_of(events),
              (std::vector<std::string>{ "perf::CACHE_L1D", "perf::CACHE_L1D:READ",
                                         "perf::CACHE_L1D:MISS" }));
}

TEST(papi_backend, countable_events_leaves_out_events_that_do_not_add)
{
    const fake_papi papi;
    papi.state.presets     = { event("PAPI_TOT_INS"), event("PAPI_FP_OPS") };
    papi.state.components  = { perf_event({ event("RETIRED_X87_FP_OPS", { "ADD" }) }) };
    papi.state.uncountable = { "PAPI_FP_OPS", "RETIRED_X87_FP_OPS" };

    const auto events = papi.make_backend().countable_events();

    EXPECT_EQ(names_of(events),
              (std::vector<std::string>{ "PAPI_TOT_INS", "RETIRED_X87_FP_OPS:ADD" }));
    EXPECT_TRUE(papi.state.event_sets.empty()) << "every test event set is released";
}

TEST(papi_backend, countable_keeps_only_events_that_add_in_the_given_order)
{
    const fake_papi papi;
    papi.state.presets     = { event("PAPI_TOT_INS"), event("PAPI_TOT_CYC"),
                               event("PAPI_FP_OPS") };
    papi.state.uncountable = { "PAPI_FP_OPS" };

    const auto names = papi.make_backend().countable(
        { "PAPI_TOT_CYC", "PAPI_FP_OPS", "NOT_AN_EVENT", "PAPI_TOT_INS" });

    EXPECT_EQ(names, (std::vector<std::string>{ "PAPI_TOT_CYC", "PAPI_TOT_INS" }));
    EXPECT_TRUE(papi.state.event_sets.empty()) << "every test event set is released";
}

TEST(papi_backend, countable_events_without_enabled_perf_event_lists_presets_only)
{
    const fake_papi papi;
    papi.state.presets    = { event("PAPI_TOT_INS") };
    papi.state.components = { fake_component{
        .name = "perf_event", .disabled = true, .natives = { event("perf::CYCLES") } } };

    const auto events = papi.make_backend().countable_events();

    EXPECT_EQ(names_of(events), (std::vector<std::string>{ "PAPI_TOT_INS" }));
}

TEST(papi_backend, perf_event_attach_component_is_thread_scope)
{
    const fake_papi papi;
    papi.state.components = { perf_event({ event("perf::CYCLES") }) };
    ASSERT_TRUE(papi.state.components.at(0).attach);

    const auto events = papi.make_backend().validate_set({ "perf::CYCLES" });

    ASSERT_EQ(events.size(), 1U);
    EXPECT_EQ(events.at(0).scope, event_scope::thread);
    EXPECT_EQ(events.at(0).value, value_kind::counter);
}

TEST(papi_backend, net_io_coretemp_are_process_scope)
{
    auto papi = papi_with_components();
    papi.state.components.push_back(
        component("coretemp", { event("coretemp:::hwmon0:temp1_input") }));

    const auto events = papi.make_backend().validate_set(
        { "net:::lo:rx:byte", "io:::rchar", "coretemp:::hwmon0:temp1_input" });

    ASSERT_EQ(events.size(), 3U);
    for(const auto& info : events)
    {
        EXPECT_EQ(info.scope, event_scope::process) << info.name;
    }
}

TEST(papi_backend, appio_is_excluded)
{
    const auto papi = papi_with_components();
    papi.state.components.push_back(component("appio", { event("appio:::READ_BYTES") }));
    const auto backend = papi.make_backend();

    const auto names = names_of(backend.countable_events());
    EXPECT_EQ(std::count(names.begin(), names.end(), "appio:::READ_BYTES"), 0);
    const auto unavailable = backend.unavailable_components();
    ASSERT_EQ(unavailable.size(), 1U);
    EXPECT_EQ(unavailable.at(0).name, "appio");
    EXPECT_NE(unavailable.at(0).reason.find("thread-local"), std::string::npos);
}

TEST(papi_backend, component_without_native_events_is_not_process_scope)
{
    const fake_papi papi;
    papi.state.components = { perf_event({ event("perf::CYCLES") }),
                              component("net", {}) };
    const auto backend    = papi.make_backend();

    EXPECT_EQ(names_of(backend.countable_events()),
              (std::vector<std::string>{ "perf::CYCLES" }));
    EXPECT_TRUE(backend.unavailable_components().empty())
        << "an enabled component with nothing to count is not a problem to report";
}

TEST(papi_backend, disabled_component_is_never_listed)
{
    auto papi = papi_with_components();
    papi.state.components.at(2) =
        disabled_component("net", "Network interface not found", -3);
    papi.state.components.at(2).natives = { event("net:::lo:rx:byte") };
    const auto backend                  = papi.make_backend();

    const auto names = names_of(backend.countable_events());
    EXPECT_EQ(std::count(names.begin(), names.end(), "net:::lo:rx:byte"), 0);
    EXPECT_EQ(
        rejection_of(backend, { "net:::lo:rx:byte" }),
        "events of a component that cannot be counted here: net:::lo:rx:byte (net)");
}

TEST(papi_backend, unknown_process_component_is_reported_unavailable)
{
    const fake_papi papi;
    papi.state.components = { perf_event({ event("perf::CYCLES") }),
                              component("rapl", { event("rapl:::PACKAGE_ENERGY") }) };
    const auto backend    = papi.make_backend();

    EXPECT_EQ(names_of(backend.countable_events()),
              (std::vector<std::string>{ "perf::CYCLES" }));
    EXPECT_EQ(backend.unavailable_components(),
              (std::vector<component_status>{
                  { .name = "rapl", .reason = "unknown value semantics" } }));
}

TEST(papi_backend, uncounted_attachable_component_is_reported_unavailable)
{
    const fake_papi papi;
    auto uncore   = component("perf_event_uncore", { event("amd_l3:::REQUESTS") });
    uncore.attach = true;
    papi.state.components = { perf_event({ event("perf::CYCLES") }), uncore };
    const auto backend    = papi.make_backend();

    const auto unavailable = backend.unavailable_components();

    ASSERT_EQ(unavailable.size(), 1U);
    EXPECT_EQ(unavailable.at(0).name, "perf_event_uncore");
    EXPECT_NE(unavailable.at(0).reason.find("not supported"), std::string::npos);
}

TEST(papi_backend, io_reports_absolute_value_kind_net_counter_coretemp_gauge)
{
    auto papi = papi_with_components();
    papi.state.components.push_back(
        component("coretemp", { event("coretemp:::hwmon0:temp1_input") }));
    const auto backend = papi.make_backend();

    const auto events =
        backend.validate_set({ "io:::rchar", "net:::lo:rx:byte",
                               "coretemp:::hwmon0:temp1_input", "perf::CYCLES" });

    ASSERT_EQ(events.size(), 4U);
    EXPECT_EQ(events.at(0).value, value_kind::absolute);
    EXPECT_EQ(events.at(1).value, value_kind::counter);
    EXPECT_EQ(events.at(2).value, value_kind::gauge);
    EXPECT_EQ(events.at(3).value, value_kind::counter);
}

TEST(papi_backend, validate_set_of_each_countable_event_returns_its_listing)
{
    auto papi = papi_with_components();
    papi.state.components.push_back(
        component("coretemp", { event("coretemp:::hwmon0:temp1_input") }));
    const auto backend = papi.make_backend();

    for(const auto& info : backend.countable_events())
    {
        EXPECT_EQ(backend.validate_set({ info.name }), (std::vector<event_info>{ info }))
            << info.name;
    }
}

TEST(papi_backend, paranoid_0_1_2_perf_event_enabled)
{
    for(const std::int32_t level : { 0, 1, 2 })
    {
        SCOPED_TRACE(level);
        const fake_papi papi;
        papi.state.paranoid   = level;
        papi.state.components = { perf_event({ event("perf::CYCLES") }) };
        const auto backend    = papi.make_backend();

        EXPECT_EQ(names_of(backend.countable_events()),
                  (std::vector<std::string>{ "perf::CYCLES" }));
        EXPECT_TRUE(backend.unavailable_components().empty());
    }
}

TEST(papi_backend, paranoid_3_and_4_perf_event_disabled_with_reason)
{
    for(const std::int32_t level : { 3, 4 })
    {
        SCOPED_TRACE(level);
        const fake_papi papi;
        papi.state.paranoid   = level;
        papi.state.presets    = { event("PAPI_TOT_INS") };
        papi.state.components = { disabled_component(
            "perf_event", "Insufficient permissions for CPU counters",
            k_buffer_exceeded) };
        const auto backend    = papi.make_backend();

        EXPECT_EQ(names_of(backend.countable_events()),
                  (std::vector<std::string>{ "PAPI_TOT_INS" }));
        EXPECT_EQ(backend.unavailable_components(),
                  (std::vector<component_status>{
                      { .name   = "perf_event",
                        .reason = "Insufficient permissions for CPU counters "
                                  "(perf_event_paranoid=" +
                                  std::to_string(level) + ")" } }));
    }
}

TEST(papi_backend, unavailable_components_carry_reason_and_paranoid)
{
    const fake_papi papi;
    papi.state.paranoid   = 2;
    papi.state.components = { disabled_component("perf_event", "no perf",
                                                 k_buffer_exceeded),
                              disabled_component("coretemp", "no sensors", -3),
                              perf_event({ event("perf::CYCLES") }) };
    const auto backend    = papi.make_backend();

    EXPECT_EQ(backend.unavailable_components(),
              (std::vector<component_status>{
                  { .name = "perf_event", .reason = "no perf (perf_event_paranoid=2)" },
                  { .name = "coretemp", .reason = "no sensors" } }))
        << "paranoid only explains perf_event; a second perf_event is not repeated";

    papi.state.paranoid.reset();
    EXPECT_EQ(backend.unavailable_components().at(0).reason, "no perf")
        << "an unreadable paranoid level adds nothing";
}
}  // namespace
