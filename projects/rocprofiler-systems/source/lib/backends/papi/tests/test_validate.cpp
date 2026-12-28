// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// backend<fake_wrapper> validate_set and plan_process_sets.

#include "backends/papi/types.hpp"
#include "fake_wrapper.hpp"
#include "test_support.hpp"

#include <gtest/gtest.h>

#include <cstddef>
#include <string>
#include <vector>

namespace
{
using namespace rocprofsys::backends::papi;
using namespace rocprofsys::backends::papi::testing;

fake_papi
papi_with_events(const std::vector<std::string>& names)
{
    fake_papi papi;
    for(const auto& name : names)
    {
        papi.state.presets.push_back(event(name));
    }
    return papi;
}

TEST(papi_backend, validate_set_describes_the_events_in_order)
{
    const auto papi = papi_with_events({ "PAPI_TOT_INS", "PAPI_TOT_CYC" });

    const auto events =
        papi.make_backend().validate_set({ "PAPI_TOT_CYC", "PAPI_TOT_INS" });

    EXPECT_EQ(names_of(events),
              (std::vector<std::string>{ "PAPI_TOT_CYC", "PAPI_TOT_INS" }));
    EXPECT_EQ(events.at(0).description, "PAPI_TOT_CYC description");
}

TEST(papi_backend, validate_set_names_repeated_events)
{
    const auto papi = papi_with_events({ "PAPI_TOT_INS" });

    const auto message = rejection_of(papi.make_backend(),
                                      { "PAPI_TOT_INS", "PAPI_TOT_INS", "PAPI_TOT_INS" });

    EXPECT_EQ(message, "events listed more than once: PAPI_TOT_INS");
}

TEST(papi_backend, validate_set_names_every_event_that_cannot_be_counted)
{
    auto papi              = papi_with_events({ "PAPI_TOT_INS", "PAPI_FP_OPS" });
    papi.state.uncountable = { "PAPI_FP_OPS" };

    const auto message = rejection_of(papi.make_backend(),
                                      { "PAPI_FP_OPS", "PAPI_TOT_INS", "NOT_AN_EVENT" });

    EXPECT_EQ(message, "events that cannot be counted here: PAPI_FP_OPS, NOT_AN_EVENT");
}

TEST(papi_backend, validate_set_names_the_first_event_that_does_not_fit)
{
    const auto papi     = papi_with_events({ "EVENT_A", "EVENT_B", "EVENT_C" });
    papi.state.counters = 2;

    const auto message =
        rejection_of(papi.make_backend(), { "EVENT_A", "EVENT_B", "EVENT_C" });

    EXPECT_EQ(message,
              "event 'EVENT_C' cannot be counted together with EVENT_A, EVENT_B: "
              "Event exists, but cannot be counted");
    EXPECT_TRUE(papi.state.event_sets.empty()) << "the test event set is released";
}

TEST(papi_backend, validate_set_routes_events_by_component)
{
    const auto papi = papi_with_components();

    const auto events = papi.make_backend().validate_set(
        { "net:::lo:tx:byte", "perf::INSTRUCTIONS", "net:::lo:rx:byte" });

    ASSERT_EQ(names_of(events),
              (std::vector<std::string>{ "net:::lo:tx:byte", "perf::INSTRUCTIONS",
                                         "net:::lo:rx:byte" }));
    EXPECT_EQ(events.at(0).scope, event_scope::process);
    EXPECT_EQ(events.at(1).scope, event_scope::thread)
        << "an event of the second perf_event component is still per-thread";
    EXPECT_EQ(events.at(2).scope, event_scope::process);
    EXPECT_TRUE(papi.state.event_sets.empty()) << "every test event set is released";
}

TEST(papi_backend, validate_set_counts_presets_per_thread)
{
    const auto papi = papi_with_components();
    papi.state.presets.push_back(event("PAPI_TOT_CYC"));

    const auto events =
        papi.make_backend().validate_set({ "PAPI_TOT_INS", "PAPI_TOT_CYC" });

    ASSERT_EQ(events.size(), 2U);
    EXPECT_EQ(events.at(0).scope, event_scope::thread);
    EXPECT_EQ(events.at(1).scope, event_scope::thread);
}

TEST(papi_backend, validate_set_names_events_of_other_components)
{
    const auto papi = papi_with_components();
    papi.state.components.push_back(component("appio", { event("appio:::READ_BYTES") }));

    const auto message =
        rejection_of(papi.make_backend(), { "PAPI_TOT_INS", "appio:::READ_BYTES" });

    EXPECT_EQ(message, "events of a component that cannot be counted here: "
                       "appio:::READ_BYTES (appio)");
}

TEST(papi_backend, validate_set_checks_that_each_scope_fits_on_its_own)
{
    const auto papi     = papi_with_components();
    papi.state.counters = 1;
    const auto backend  = papi.make_backend();

    EXPECT_NO_THROW(
        static_cast<void>(backend.validate_set({ "PAPI_TOT_INS", "net:::lo:rx:byte" })))
        << "one event per scope fits one counter each";
    EXPECT_EQ(
        rejection_of(backend, { "net:::lo:rx:byte", "PAPI_TOT_INS", "net:::lo:tx:byte" }),
        "event 'net:::lo:tx:byte' cannot be counted together with "
        "net:::lo:rx:byte: Event exists, but cannot be counted");
}

TEST(papi_backend, validate_set_with_multiplexing_fits_more_events_than_counters)
{
    const auto papi     = papi_with_events({ "EVENT_A", "EVENT_B", "EVENT_C" });
    papi.state.counters = 2;
    const auto backend  = papi.make_backend();

    const auto events =
        backend.validate_set({ "EVENT_A", "EVENT_B", "EVENT_C" }, multiplexing::on);

    EXPECT_EQ(events.size(), 3U);
    EXPECT_TRUE(papi.state.event_sets.empty()) << "the test event set is released";
    EXPECT_TRUE(papi.state.multiplexed.empty());
}

TEST(papi_backend, validate_set_never_multiplexes_process_wide_events)
{
    const auto papi     = papi_with_components();
    papi.state.counters = 1;

    const auto message =
        rejection_of(papi.make_backend(), { "net:::lo:rx:byte", "net:::lo:tx:byte" },
                     multiplexing::on);

    EXPECT_EQ(message, "event 'net:::lo:tx:byte' cannot be counted together with "
                       "net:::lo:rx:byte: Event exists, but cannot be counted");
}

TEST(papi_backend, plan_process_sets_makes_one_set_per_component_keeping_positions)
{
    const auto papi    = papi_with_components();
    const auto backend = papi.make_backend();

    const auto plans = backend.plan_process_sets(
        { "net:::lo:rx:byte", "io:::rchar", "net:::lo:tx:byte" });

    ASSERT_EQ(plans.size(), 2U);
    EXPECT_EQ(plans[0].names,
              (std::vector<std::string>{ "net:::lo:rx:byte", "net:::lo:tx:byte" }));
    EXPECT_EQ(plans[0].positions, (std::vector<std::size_t>{ 0, 2 }));
    EXPECT_EQ(plans[1].names, (std::vector<std::string>{ "io:::rchar" }));
    EXPECT_EQ(plans[1].positions, (std::vector<std::size_t>{ 1 }));
}

TEST(papi_backend, plan_process_sets_of_no_events_is_empty)
{
    const auto papi = papi_with_components();

    EXPECT_TRUE(papi.make_backend().plan_process_sets({}).empty());
}

TEST(papi_backend, validate_set_rejects_more_than_12_events_per_set)
{
    const auto names   = numbered_events("EVENT_", 13);
    const auto papi    = papi_with_events(names);
    const auto backend = papi.make_backend();

    EXPECT_NO_THROW(static_cast<void>(
        backend.validate_set({ names.begin(), names.begin() + k_max_events })));
    const auto message = rejection_of(backend, names);

    EXPECT_NE(message.find("13 events of perf_event do not fit in one event set of at "
                           "most 12"),
              std::string::npos)
        << message;
}

TEST(papi_backend, validate_set_counts_the_cap_per_component_set)
{
    const fake_papi papi;
    papi.state.components = { perf_event({ event("perf::CYCLES") }),
                              component_with_events("io", k_max_events + 1),
                              component_with_events("net", k_max_events) };
    const auto backend    = papi.make_backend();
    auto       io_names   = numbered_events("io:::e", k_max_events);
    const auto net_names  = numbered_events("net:::e", k_max_events);
    auto       names      = io_names;
    names.insert(names.end(), net_names.begin(), net_names.end());

    EXPECT_EQ(backend.validate_set(names).size(), 2 * k_max_events)
        << "12 + 12 events fit: the cap is per set, not per call";
    io_names.push_back("io:::e12");  // the 13th
    EXPECT_NE(rejection_of(backend, io_names).find("13 events of io"), std::string::npos);
}

TEST(papi_backend, validate_set_accepts_presets_with_native_events)
{
    const auto papi    = papi_with_components();
    const auto backend = papi.make_backend();

    for(const auto& names :
        { std::vector<std::string>{ "PAPI_TOT_INS", "perf::CYCLES" },
          std::vector<std::string>{ "perf::CYCLES", "PAPI_TOT_INS" } })
    {
        const auto events = backend.validate_set(names);

        EXPECT_EQ(names_of(events), names);
        EXPECT_EQ(events.at(0).scope, event_scope::thread);
        EXPECT_EQ(events.at(1).scope, event_scope::thread);
    }
}

TEST(papi_backend, io_and_net_events_form_two_process_groups)
{
    const auto papi     = papi_with_components();
    papi.state.counters = 1;
    const auto backend  = papi.make_backend();

    EXPECT_NO_THROW(
        static_cast<void>(backend.validate_set({ "io:::rchar", "net:::lo:rx:byte" })))
        << "one event per component set fits one counter each";
    EXPECT_EQ(
        rejection_of(backend, { "net:::lo:rx:byte", "io:::rchar", "net:::lo:tx:byte" }),
        "event 'net:::lo:tx:byte' cannot be counted together with "
        "net:::lo:rx:byte: Event exists, but cannot be counted");
}
}  // namespace
