// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// backend<fake_wrapper> process sets and attached sets.

#include "backends/papi/types.hpp"
#include "fake_wrapper.hpp"
#include "test_support.hpp"

#include <gtest/gtest.h>

#include <sys/types.h>

#include <algorithm>
#include <cstdint>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{
using namespace rocprofsys::backends::papi;
using namespace rocprofsys::backends::papi::testing;

TEST(papi_backend, process_set_is_plain_and_running)
{
    const auto papi    = papi_with_components();
    const auto backend = papi.make_backend();

    const std::int32_t event_set = backend.start_process_set({ "net:::lo:rx:byte" });

    EXPECT_TRUE(papi.state.multiplexed.empty());
    EXPECT_EQ(papi.state.running, (std::set<std::int32_t>{ event_set }));
    counter_values values = {};
    ASSERT_EQ(backend.read(event_set, values), fake_wrapper::k_ok);
    EXPECT_EQ(values.at(0), fake_wrapper::value_of(0));
}

TEST(papi_backend, release_set_releases_a_process_set)
{
    const auto         papi      = papi_with_components();
    const auto         backend   = papi.make_backend();
    const std::int32_t event_set = backend.start_process_set({ "net:::lo:rx:byte" });

    backend.release_set(event_set);

    EXPECT_TRUE(papi.state.running.empty());
    EXPECT_TRUE(papi.state.event_sets.empty());
}

TEST(papi_backend, process_set_failure_releases_the_set)
{
    auto papi              = papi_with_components();
    papi.state.uncountable = { "net:::lo:rx:byte" };
    const auto backend     = papi.make_backend();

    EXPECT_THROW(static_cast<void>(backend.start_process_set({ "net:::lo:rx:byte" })),
                 std::runtime_error);
    EXPECT_TRUE(papi.state.event_sets.empty());
}

constexpr pid_t k_target_tid = 4242;

// A backend on the two-perf_event-component fake, with the call log emptied of what the
// constructor did.
fake_papi
papi_for_attach()
{
    auto papi = papi_with_components();
    papi.state.components.at(0).natives.push_back(event("perf::BRANCHES"));
    static_cast<void>(papi.make_backend());
    papi.state.calls.clear();
    return papi;
}

TEST(papi_backend, attached_set_calls_are_in_adr_015_order)
{
    const auto papi    = papi_for_attach();
    const auto backend = papi.make_backend();
    papi.state.calls.clear();

    const auto event_set =
        backend.start_attached_set(k_target_tid, { "perf::CYCLES", "perf::BRANCHES" });

    if(!event_set)
    {
        FAIL() << "no event set";
    }
    EXPECT_EQ(papi.state.calls, (std::vector<std::string>{
                                    "create_eventset", "event_name_to_code(perf::CYCLES)",
                                    "get_event_info", "assign_eventset_component(0)",
                                    "attach(4242)", "add_named_event(perf::CYCLES)",
                                    "add_named_event(perf::BRANCHES)", "start" }))
        << "attach comes after the component is assigned and before any event is added";
    EXPECT_EQ(papi.state.attached.at(*event_set),
              static_cast<std::uint64_t>(k_target_tid));
}

TEST(papi_backend, component_index_of_first_event_is_used_not_zero)
{
    const auto papi    = papi_for_attach();
    const auto backend = papi.make_backend();
    papi.state.calls.clear();

    const auto event_set =
        backend.start_attached_set(k_target_tid, { "perf::INSTRUCTIONS" });

    if(!event_set)
    {
        FAIL() << "no event set";
    }
    EXPECT_EQ(papi.state.assigned.at(*event_set), 3) << "the second perf_event component";
    EXPECT_TRUE(papi.state.multiplexed.empty()) << "assigned without multiplexing";
    EXPECT_NE(std::ranges::find(papi.state.calls, "assign_eventset_component(3)"),
              papi.state.calls.end());
    EXPECT_EQ(std::ranges::find(papi.state.calls, "assign_eventset_component(0)"),
              papi.state.calls.end());
}

TEST(papi_backend, attach_esys_reports_thread_gone_without_leaking_the_set)
{
    const auto papi                         = papi_for_attach();
    papi.state.attach_results[k_target_tid] = k_system_error;
    const auto backend                      = papi.make_backend();

    std::optional<std::int32_t> event_set;
    EXPECT_NO_THROW(event_set =
                        backend.start_attached_set(k_target_tid, { "perf::CYCLES" }));

    EXPECT_FALSE(event_set.has_value());
    EXPECT_TRUE(papi.state.event_sets.empty());
    EXPECT_TRUE(papi.state.attached.empty());
    EXPECT_TRUE(papi.state.running.empty());
}

TEST(papi_backend, attach_other_error_throws_and_releases_set)
{
    const auto papi                         = papi_for_attach();
    papi.state.attach_results[k_target_tid] = k_invalid;
    const auto backend                      = papi.make_backend();

    EXPECT_THROW(
        static_cast<void>(backend.start_attached_set(k_target_tid, { "perf::CYCLES" })),
        std::runtime_error);
    EXPECT_TRUE(papi.state.event_sets.empty());
    EXPECT_TRUE(papi.state.attached.empty());
}

TEST(papi_backend, add_failure_after_attach_releases_set)
{
    const auto papi        = papi_for_attach();
    papi.state.uncountable = { "perf::CYCLES" };
    const auto backend     = papi.make_backend();
    papi.state.calls.clear();

    EXPECT_THROW(
        static_cast<void>(backend.start_attached_set(k_target_tid, { "perf::CYCLES" })),
        std::runtime_error);

    EXPECT_TRUE(papi.state.event_sets.empty());
    EXPECT_TRUE(papi.state.attached.empty());
    const auto& calls = papi.state.calls;
    EXPECT_LT(std::ranges::find(calls, "attach(4242)"),
              std::ranges::find(calls, "add_named_event(perf::CYCLES)"));
    EXPECT_EQ(calls.back(), "destroy_eventset");
}

TEST(papi_backend, read_of_exited_target_returns_final_values)
{
    const auto papi    = papi_for_attach();
    const auto backend = papi.make_backend();
    const auto event_set =
        backend.start_attached_set(k_target_tid, { "perf::CYCLES", "perf::BRANCHES" });
    if(!event_set)
    {
        FAIL() << "no event set";
    }
    papi.state.exited_targets.insert(static_cast<std::uint64_t>(k_target_tid));
    papi.state.read_result = k_system_error;  // the kernel keeps the final count anyway

    counter_values values = {};
    EXPECT_EQ(backend.read(*event_set, values), fake_wrapper::k_ok);
    EXPECT_EQ(values.at(0), fake_wrapper::final_value_of(0));
    EXPECT_EQ(values.at(1), fake_wrapper::final_value_of(1));
}

TEST(papi_backend, read_of_a_live_attached_set_returns_the_status_and_counts)
{
    const auto papi      = papi_for_attach();
    const auto backend   = papi.make_backend();
    const auto event_set = backend.start_attached_set(k_target_tid, { "perf::CYCLES" });
    if(!event_set)
    {
        FAIL() << "no event set";
    }

    counter_values values = {};
    EXPECT_EQ(backend.read(*event_set, values), fake_wrapper::k_ok);
    EXPECT_EQ(values.at(0), fake_wrapper::value_of(0));
    papi.state.read_result = k_system_error;
    EXPECT_EQ(backend.read(*event_set, values), k_system_error);
}

TEST(papi_backend, release_set_destroys_an_attached_set)
{
    const auto papi      = papi_for_attach();
    const auto backend   = papi.make_backend();
    const auto event_set = backend.start_attached_set(k_target_tid, { "perf::CYCLES" });
    if(!event_set)
    {
        FAIL() << "no event set";
    }

    backend.release_set(*event_set);

    EXPECT_TRUE(papi.state.event_sets.empty());
}

TEST(papi_backend, multiplex_set_orders_assign_multiplex_attach)
{
    const auto papi    = papi_for_attach();
    const auto backend = papi.make_backend();
    papi.state.calls.clear();

    const auto event_set = backend.start_attached_set(
        k_target_tid, { "perf::CYCLES", "perf::BRANCHES" }, multiplexing::on);

    if(!event_set)
    {
        FAIL() << "no event set";
    }
    EXPECT_EQ(papi.state.calls,
              (std::vector<std::string>{
                  "create_eventset", "event_name_to_code(perf::CYCLES)", "get_event_info",
                  "assign_eventset_component(0)", "set_multiplex", "attach(4242)",
                  "add_named_event(perf::CYCLES)", "add_named_event(perf::BRANCHES)",
                  "start" }));
    EXPECT_EQ(papi.state.multiplexed, (std::set<std::int32_t>{ *event_set }));
}

TEST(papi_backend, thread_is_attached_after_an_event_that_does_not_add)
{
    auto papi              = papi_with_components();
    papi.state.uncountable = { "perf::CYCLES" };
    const auto backend     = papi.make_backend();

    const auto names = backend.countable({ "PAPI_TOT_INS", "perf::CYCLES" });
    const auto set   = backend.start_attached_set(k_target_tid, names);

    EXPECT_EQ(names, (std::vector<std::string>{ "PAPI_TOT_INS" }));
    ASSERT_TRUE(set.has_value());
    EXPECT_TRUE(papi.state.running.contains(set.value_or(-1)));
}

TEST(papi_backend, no_thread_is_attached_after_a_failed_stop)
{
    auto       papi      = papi_for_attach();
    const auto backend   = papi.make_backend();
    const auto event_set = backend.start_attached_set(k_target_tid, { "perf::CYCLES" });
    ASSERT_TRUE(event_set.has_value());
    papi.state.stop_result = k_system_error;

    backend.release_set(event_set.value_or(-1));
    papi.state.stop_result = fake_wrapper::k_ok;
    papi.state.calls.clear();

    EXPECT_THROW(
        static_cast<void>(backend.start_attached_set(k_target_tid, { "perf::CYCLES" })),
        std::runtime_error);
    EXPECT_TRUE(papi.state.calls.empty());
}

}  // namespace
