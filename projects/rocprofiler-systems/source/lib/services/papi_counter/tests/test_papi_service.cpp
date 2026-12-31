// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// papi_service<fake_wrapper, fake_posix>: the per-thread side of the service without
// hardware.

#include "backends/papi/tests/fake_posix.hpp"
#include "backends/papi/tests/fake_wrapper.hpp"
#include "backends/papi/tests/test_support.hpp"
#include "backends/papi/types.hpp"
#include "core/state.hpp"
#include "logger/logger.hpp"
#include "services/papi_counter/papi_service.hpp"
#include "services/papi_counter/types.hpp"
#include "services/threads/thread_registry.hpp"
#include "services/threads/types.hpp"

#include <gtest/gtest.h>

#include <sys/syscall.h>
#include <sys/types.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <functional>
#include <future>
#include <latch>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace
{
namespace papi = rocprofsys::backends::papi;
namespace cpu  = rocprofsys::services::papi_counter;

using papi::testing::fake_papi_state;
using papi::testing::fake_posix;
using papi::testing::fake_wrapper;
using papi::testing::get_state;
using papi::testing::k_no_event;
using papi::testing::k_system_error;
using fake_service = cpu::papi_service<fake_wrapper, fake_posix>;

constexpr pid_t k_first_tid = 1001;
constexpr int   k_paranoid  = 2;  // perf_event usable: nothing unavailable

// Values added to the fake's counts (value_bias) to make them grow between reads.
constexpr long long k_bias_seven     = 7;
constexpr long long k_bias_last_good = 300;

// Stable parts of the two warnings.
constexpr std::string_view k_capacity_warning = "capacity of";
constexpr std::string_view k_backend_warning  = "could not be attached";

// Resets the one scripted state to a perf_event component with two events.
fake_papi_state&
perf_event_state()
{
    papi::testing::reset_state();
    auto& state      = get_state();
    state.components = { papi::testing::perf_event(
        { papi::testing::event("perf::CYCLES"),
          papi::testing::event("perf::INSTRUCTIONS") }) };
    state.paranoid   = k_paranoid;
    return state;
}

// The service on a freshly reset fake. Plain struct instead of a ::testing::Test fixture
// (see backends/papi/tests/test_support.hpp).
struct rig_type
{
    void configure() const
    {
        service->configure({ "perf::CYCLES", "perf::INSTRUCTIONS" },
                           papi::multiplexing::off);
    }

    fake_papi_state&              state   = perf_event_state();
    std::shared_ptr<fake_service> service = std::make_shared<fake_service>();
};

std::vector<pid_t>
tids_of(const std::vector<cpu::thread_row>& rows)
{
    std::vector<pid_t> tids;
    tids.reserve(rows.size());
    for(const auto& row : rows)
    {
        tids.push_back(row.tid);
    }
    return tids;
}

// Statuses of the last count rows.
std::vector<cpu::row_status>
last_statuses(const std::vector<cpu::thread_row>& rows, std::size_t count)
{
    std::vector<cpu::row_status> statuses;
    for(auto index = rows.size() - count; index < rows.size(); ++index)
    {
        statuses.push_back(rows[index].status);
    }
    return statuses;
}

// Registers ROCPROFSYS_MAX_THREADS tids from 1 up: the service has no room left.
void
fill_capacity(const rig_type& rig)
{
    for(pid_t tid = 1; tid <= ROCPROFSYS_MAX_THREADS; ++tid)
    {
        rig.service->register_thread(tid);
    }
}

std::size_t
count_of(std::string_view text, std::string_view part)
{
    std::size_t count = 0;
    for(auto found = text.find(part); found != std::string_view::npos;
        found      = text.find(part, found + part.size()))
    {
        ++count;
    }
    return count;
}

// Everything the logger wrote to stdout while action ran.
std::string
captured_log(const std::function<void()>& action)
{
    testing::internal::CaptureStdout();
    action();
    rocprofsys::logger_t::instance().flush();
    return testing::internal::GetCapturedStdout();
}

TEST(papi_counter_papi_service, release_thread_counters_releases_and_attaches_again)
{
    const rig_type rig;
    rig.configure();
    rig.service->register_thread(k_first_tid);
    rig.service->register_thread(k_first_tid + 1);
    static_cast<void>(rig.service->read_threads());
    rig.service->unregister_thread(k_first_tid + 1);
    rig.service->register_thread(k_first_tid + 2);

    rig.service->release_thread_counters();

    EXPECT_TRUE(rig.state.event_sets.empty());
    const auto rows = rig.service->read_threads();
    EXPECT_EQ(tids_of(rows), (std::vector<pid_t>{ k_first_tid, k_first_tid + 2 }))
        << "no row for the unregistered thread, registration order kept";
    EXPECT_EQ(rig.state.event_sets.size(), 2U);
}

TEST(papi_counter_papi_service, countable_leaves_out_events_that_cannot_be_counted)
{
    const rig_type rig;

    EXPECT_EQ(
        rig.service->countable({ "perf::INSTRUCTIONS", "perf::NOPE", "perf::CYCLES" }),
        (std::vector<std::string>{ "perf::INSTRUCTIONS", "perf::CYCLES" }));
    EXPECT_TRUE(rig.service->countable({ "perf::NOPE" }).empty());
}

TEST(papi_counter_papi_service, register_before_configure_throws_logic_error)
{
    const rig_type rig;

    EXPECT_THROW(rig.service->register_thread(k_first_tid), std::logic_error);
}

TEST(papi_counter_papi_service, configure_after_a_thread_registered_throws_logic_error)
{
    const rig_type rig;
    rig.configure();
    EXPECT_NO_THROW(rig.configure()) << "nothing is counted yet";
    rig.service->register_thread(k_first_tid);

    EXPECT_THROW(rig.configure(), std::logic_error);
}

TEST(papi_counter_papi_service, configure_of_uncountable_event_throws_invalid_argument)
{
    const rig_type rig;

    EXPECT_THROW(rig.service->configure({ "perf::NOPE" }, papi::multiplexing::off),
                 std::invalid_argument);
    EXPECT_TRUE(rig.service->thread_events().empty());
}

TEST(papi_counter_papi_service,
     register_attaches_a_set_in_the_component_of_the_first_event)
{
    const rig_type rig;
    rig.configure();

    rig.service->register_thread(k_first_tid);
    static_cast<void>(rig.service->read_threads());

    ASSERT_EQ(rig.state.event_sets.size(), 1U);
    EXPECT_EQ(rig.state.assigned.begin()->second, 0);
    EXPECT_EQ(rig.state.attached.begin()->second,
              static_cast<unsigned long>(k_first_tid));
}

TEST(papi_counter_papi_service, register_of_exited_thread_is_not_counted)
{
    const rig_type rig;
    rig.configure();
    rig.state.attach_results[static_cast<unsigned long>(k_first_tid)] = k_system_error;

    rig.service->register_thread(k_first_tid);
    const auto rows = rig.service->read_threads();

    EXPECT_TRUE(rig.state.event_sets.empty()) << "nothing leaked";
    ASSERT_EQ(rows.size(), 1U);
    EXPECT_EQ(rows[0].tid, k_first_tid);
    EXPECT_EQ(rows[0].status, cpu::row_status::not_counted);
    EXPECT_EQ(rows[0].values, papi::counter_values{});
}

TEST(papi_counter_papi_service, register_attach_failure_is_not_counted)
{
    const rig_type rig;
    rig.configure();
    rig.state.attach_results[static_cast<unsigned long>(k_first_tid)] = k_no_event;

    rig.service->register_thread(k_first_tid);
    const auto rows = rig.service->read_threads();

    EXPECT_TRUE(rig.state.event_sets.empty()) << "nothing leaked";
    ASSERT_EQ(rows.size(), 1U);
    EXPECT_EQ(rows[0].status, cpu::row_status::not_counted);
    EXPECT_EQ(rows[0].values, papi::counter_values{});
}

TEST(papi_counter_papi_service, duplicate_register_throws_logic_error)
{
    const rig_type rig;
    rig.configure();
    rig.service->register_thread(k_first_tid);

    EXPECT_THROW(rig.service->register_thread(k_first_tid), std::logic_error);

    EXPECT_EQ(rig.service->read_threads().size(), 1U);
    EXPECT_EQ(rig.state.event_sets.size(), 1U);
}

TEST(papi_counter_papi_service, reused_tid_has_a_new_incarnation)
{
    const rig_type rig;
    rig.configure();
    rig.service->register_thread(k_first_tid);
    const auto first = rig.service->read_threads().at(0).incarnation;
    rig.service->unregister_thread(k_first_tid);

    rig.service->register_thread(k_first_tid);

    EXPECT_NE(first, 0U);
    EXPECT_GT(rig.service->read_threads().back().incarnation, first);
}

TEST(papi_counter_papi_service, unregister_of_unknown_tid_terminates)
{
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    const rig_type rig;
    rig.configure();
    rig.service->register_thread(k_first_tid);

    EXPECT_DEATH(rig.service->unregister_thread(k_first_tid + 1), "not registered");
}

TEST(papi_counter_papi_service, unregister_releases_the_set_at_the_next_read)
{
    const rig_type rig;
    rig.configure();
    rig.service->register_thread(k_first_tid);
    static_cast<void>(rig.service->read_threads());

    rig.service->unregister_thread(k_first_tid);
    static_cast<void>(rig.service->read_threads());

    EXPECT_TRUE(rig.state.event_sets.empty());
    EXPECT_TRUE(rig.service->read_threads().empty());
}

TEST(papi_counter_papi_service, is_driven_by_the_thread_registry_as_a_subscriber)
{
    const rig_type rig;
    rig.configure();
    rocprofsys::services::threads::thread_registry registry;
    registry.add_thread(k_first_tid,
                        rocprofsys::services::threads::thread_kind::application);
    registry.subscribe(rig.service);
    EXPECT_EQ(tids_of(rig.service->read_threads()), std::vector<pid_t>{ k_first_tid });

    registry.add_thread(k_first_tid + 1,
                        rocprofsys::services::threads::thread_kind::application);
    registry.remove_thread(k_first_tid);
    EXPECT_EQ(tids_of(rig.service->read_threads()),
              (std::vector<pid_t>{ k_first_tid, k_first_tid + 1 }))
        << "the removed thread's last row comes first";
    registry.remove_thread(k_first_tid + 1);
    EXPECT_EQ(tids_of(rig.service->read_threads()),
              std::vector<pid_t>{ k_first_tid + 1 });
    EXPECT_TRUE(rig.service->read_threads().empty());
}

TEST(papi_counter_papi_service, rows_are_in_registration_order_with_papi_totals)
{
    constexpr pid_t          k_third  = 30;
    constexpr pid_t          k_first  = 10;
    constexpr pid_t          k_second = 20;
    const rig_type           rig;
    const std::vector<pid_t> order{ k_third, k_first, k_second };
    rig.configure();
    for(const pid_t tid : order)
    {
        rig.service->register_thread(tid);
    }
    rig.state.value_bias = k_bias_seven;

    const auto rows = rig.service->read_threads();

    EXPECT_EQ(tids_of(rows), order);
    for(const auto& row : rows)
    {
        EXPECT_EQ(row.status, cpu::row_status::ok);
        EXPECT_EQ(row.values[0], fake_wrapper::value_of(0) + k_bias_seven);
        EXPECT_EQ(row.values[1], fake_wrapper::value_of(1) + k_bias_seven);
    }
}

TEST(papi_counter_papi_service, capacity_overflow_is_not_counted_and_warns_once)
{
    constexpr pid_t k_over      = ROCPROFSYS_MAX_THREADS + 1;
    constexpr pid_t k_over_next = ROCPROFSYS_MAX_THREADS + 2;
    constexpr pid_t k_late      = ROCPROFSYS_MAX_THREADS + 3;
    const rig_type  rig;
    rig.configure();
    fill_capacity(rig);

    const auto log = captured_log([&rig] {
        rig.service->register_thread(k_over);
        rig.service->register_thread(k_over_next);
        static_cast<void>(rig.service->read_threads());
    });

    EXPECT_EQ(count_of(log, k_capacity_warning), 1U) << log;
    EXPECT_EQ(rig.state.event_sets.size(), std::size_t{ ROCPROFSYS_MAX_THREADS });
    const auto rows = rig.service->read_threads();
    ASSERT_EQ(rows.size(), std::size_t{ ROCPROFSYS_MAX_THREADS } + 2);
    EXPECT_EQ(last_statuses(rows, 2), (std::vector{ cpu::row_status::not_counted,
                                                    cpu::row_status::not_counted }));

    rig.service->unregister_thread(1);
    rig.service->register_thread(k_late);
    EXPECT_EQ(last_statuses(rig.service->read_threads(), 1),
              std::vector{ cpu::row_status::ok })
        << "room again";
}

TEST(papi_counter_papi_service, read_of_exited_thread_reports_final_counts_as_ok)
{
    const rig_type rig;
    rig.configure();
    rig.service->register_thread(k_first_tid);
    rig.state.exited_targets.insert(static_cast<unsigned long>(k_first_tid));

    const auto rows = rig.service->read_threads();

    ASSERT_EQ(rows.size(), 1U);
    EXPECT_EQ(rows[0].status, cpu::row_status::ok);
    EXPECT_EQ(rows[0].values[0], fake_wrapper::final_value_of(0));
}

TEST(papi_counter_papi_service, failed_read_has_zeros_never_stale_counts)
{
    const rig_type rig;
    rig.configure();
    rig.service->register_thread(k_first_tid);
    rig.state.value_bias = k_bias_last_good;
    EXPECT_EQ(rig.service->read_threads().front().values[0],
              fake_wrapper::value_of(0) + k_bias_last_good);
    rig.state.read_result = k_no_event;

    const auto rows = rig.service->read_threads();

    ASSERT_EQ(rows.size(), 1U);
    EXPECT_EQ(rows[0].status, cpu::row_status::read_failed);
    EXPECT_EQ(rows[0].values, papi::counter_values{});
}

TEST(papi_counter_papi_service, probe_lists_countable_events_and_nothing_is_unavailable)
{
    const rig_type rig;

    EXPECT_EQ(rig.service->probe().size(), 2U);
    EXPECT_TRUE(rig.service->unavailable_components().empty());
}

// Index of the last call named name in the fake's log, or -1.
long
last_call(const fake_papi_state& state, const std::string& name)
{
    const auto found = std::ranges::find(state.calls.rbegin(), state.calls.rend(), name);
    return found == state.calls.rend()
               ? -1
               : static_cast<long>(state.calls.rend() - found) - 1;
}

// Registers three threads, tears the service down and returns the fake's state.
fake_papi_state&
tear_down_three_threads()
{
    rig_type rig;
    rig.configure();
    for(const pid_t tid : { 1, 2, 3 })
    {
        rig.service->register_thread(tid);
    }
    static_cast<void>(rig.service->read_threads());
    rig.service.reset();
    return rig.state;
}

TEST(papi_counter_papi_service, teardown_destroys_every_set_and_shuts_down_once)
{
    const auto& state = tear_down_three_threads();
    for(const auto* attach : { "attach(1)", "attach(2)", "attach(3)" })
    {
        EXPECT_GE(last_call(state, attach), 0) << attach;
    }

    EXPECT_TRUE(state.event_sets.empty());
    EXPECT_EQ(state.event_sets_created, state.event_sets_destroyed);
    EXPECT_EQ(state.shutdown_calls, 1);
}

TEST(papi_counter_papi_service, teardown_destroys_every_set_before_shutdown)
{
    const auto& state = tear_down_three_threads();

    EXPECT_LT(last_call(state, "destroy_eventset"), last_call(state, "shutdown"))
        << "every set is destroyed before PAPI_shutdown";
    EXPECT_EQ(state.shutdown_with_live_sets, 0);
}

constexpr int k_cycles        = 150;
constexpr int k_workers       = 4;
constexpr int k_stress_cycles = 300;
// Tids the workers churn: two each.
constexpr auto k_worker_tids = std::size_t{ 2 } * k_workers;

// Registers and unregisters two tids of its own in turn.
void
churn_threads(const rig_type& rig, int worker, int cycles)
{
    for(int cycle = 0; cycle < cycles; ++cycle)
    {
        const pid_t tid = k_first_tid + (2 * worker) + (cycle % 2);
        rig.service->register_thread(tid);
        std::this_thread::yield();
        rig.service->unregister_thread(tid);
    }
}

void
poll_rows(const rig_type& rig)
{
    for(int cycle = 0; cycle < k_cycles; ++cycle)
    {
        EXPECT_LE(rig.service->read_threads().size(), 2 * k_worker_tids);
    }
}

TEST(papi_counter_papi_service,
     concurrent_register_unregister_and_read_never_overlap_in_papi)
{
    const rig_type rig;
    rig.configure();

    std::vector<std::thread> threads;
    threads.reserve(k_workers + 1);
    for(int worker = 0; worker < k_workers; ++worker)
    {
        threads.emplace_back(churn_threads, std::cref(rig), worker, k_cycles);
    }
    threads.emplace_back(poll_rows, std::cref(rig));
    for(auto& thread : threads)
    {
        thread.join();
    }
    static_cast<void>(rig.service->read_threads());

    EXPECT_FALSE(rig.state.calls_overlapped) << "two PAPI calls ran at the same time";
    EXPECT_LE(rig.state.max_live_event_sets, k_worker_tids);
    EXPECT_TRUE(rig.state.event_sets.empty());
}

TEST(papi_counter_papi_service, stress_teardown_balances_creations_and_shuts_down_once)
{
    rig_type rig;
    rig.configure();
    std::thread(churn_threads, std::cref(rig), 0, k_stress_cycles).join();

    rig.service.reset();

    EXPECT_EQ(rig.state.event_sets_created, rig.state.event_sets_destroyed);
    EXPECT_EQ(rig.state.shutdown_calls, 1);
    EXPECT_EQ(rig.state.shutdown_with_live_sets, 0);
}

TEST(papi_counter_papi_service, register_from_the_counted_thread_counts_it)
{
    const rig_type rig;
    rig.configure();
    std::latch registered{ 1 };
    std::latch read_done{ 1 };
    pid_t      counted_tid = 0;

    std::thread counted{ [&] {
        counted_tid = static_cast<pid_t>(syscall(SYS_gettid));
        rig.service->register_thread(counted_tid);
        registered.count_down();
        read_done.wait();
        rig.service->unregister_thread(counted_tid);
    } };
    registered.wait();
    const auto rows = rig.service->read_threads();
    read_done.count_down();
    counted.join();
    static_cast<void>(rig.service->read_threads());

    ASSERT_EQ(rows.size(), 1U);
    EXPECT_EQ(rows[0].tid, counted_tid);
    EXPECT_EQ(rows[0].status, cpu::row_status::ok);
    EXPECT_TRUE(rig.state.event_sets.empty());
}

TEST(papi_counter_papi_service, public_calls_restore_the_thread_state)
{
    const auto     before = rocprofsys::state::thread::get();
    const rig_type rig;
    EXPECT_EQ(rocprofsys::state::thread::get(), before) << "construction";

    rig.configure();
    EXPECT_EQ(rocprofsys::state::thread::get(), before) << "configure";
    rig.service->register_thread(k_first_tid);
    EXPECT_EQ(rocprofsys::state::thread::get(), before) << "register_thread";
    static_cast<void>(rig.service->read_threads());
    EXPECT_EQ(rocprofsys::state::thread::get(), before) << "read";
    static_cast<void>(rig.service->probe());
    EXPECT_EQ(rocprofsys::state::thread::get(), before) << "probe";
    rig.service->unregister_thread(k_first_tid);
    EXPECT_EQ(rocprofsys::state::thread::get(), before) << "unregister_thread";
}

TEST(papi_counter_papi_service, multiplexed_configure_multiplexes_every_attached_set)
{
    const rig_type rig;
    rig.service->configure({ "perf::CYCLES", "perf::INSTRUCTIONS" },
                           papi::multiplexing::on);

    rig.service->register_thread(k_first_tid);
    rig.service->register_thread(k_first_tid + 1);
    static_cast<void>(rig.service->read_threads());

    ASSERT_EQ(rig.state.event_sets.size(), 2U);
    for(const auto& [event_set, names] : rig.state.event_sets)
    {
        EXPECT_TRUE(rig.state.multiplexed.contains(event_set)) << event_set;
    }
}

TEST(papi_counter_papi_service, abandoned_service_destructor_makes_no_wrapper_call)
{
    rig_type rig;
    rig.configure();
    rig.service->register_thread(k_first_tid);
    static_cast<void>(rig.service->read_threads());

    rig.service->abandon();
    const auto calls_before = rig.state.calls.size();
    rig.service.reset();

    EXPECT_EQ(rig.state.calls.size(), calls_before);
    EXPECT_EQ(rig.state.shutdown_calls, 0);
}

TEST(papi_counter_papi_service, abandoned_service_rejects_calls_that_reach_papi)
{
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    const rig_type rig;
    rig.configure();
    rig.service->register_thread(k_first_tid);
    static_cast<void>(rig.service->read_threads());
    rig.service->abandon();
    const auto calls_before = rig.state.calls.size();

    EXPECT_THROW(rig.service->configure({ "perf::CYCLES" }, papi::multiplexing::off),
                 std::logic_error);
    EXPECT_THROW(rig.service->register_thread(k_first_tid + 1), std::logic_error);
    EXPECT_THROW(static_cast<void>(rig.service->read_threads()), std::logic_error);
    EXPECT_THROW(static_cast<void>(rig.service->probe()), std::logic_error);
    EXPECT_THROW(static_cast<void>(rig.service->unavailable_components()),
                 std::logic_error);
    EXPECT_EQ(rig.state.calls.size(), calls_before) << "no wrapper call";
    EXPECT_DEATH(rig.service->unregister_thread(k_first_tid), "abandon");
}

TEST(papi_counter_papi_service, failed_first_read_at_attach_is_not_counted)
{
    const rig_type rig;
    rig.configure();
    rig.state.read_result = k_no_event;

    rig.service->register_thread(k_first_tid);
    const auto rows = rig.service->read_threads();

    EXPECT_TRUE(rig.state.event_sets.empty());
    ASSERT_EQ(rows.size(), 1U);
    EXPECT_EQ(rows[0].status, cpu::row_status::not_counted);
}

TEST(papi_counter_papi_service, add_failure_after_attach_is_not_counted)
{
    const rig_type rig;
    rig.configure();
    rig.state.uncountable.insert("perf::CYCLES");

    rig.service->register_thread(k_first_tid);
    const auto rows = rig.service->read_threads();

    EXPECT_TRUE(rig.state.event_sets.empty());
    EXPECT_EQ(rig.state.event_sets_created, rig.state.event_sets_destroyed)
        << "nothing leaked";
    ASSERT_EQ(rows.size(), 1U);
    EXPECT_EQ(rows[0].status, cpu::row_status::not_counted);
}

TEST(papi_counter_papi_service, each_warning_cause_is_logged_once)
{
    constexpr pid_t k_gone      = ROCPROFSYS_MAX_THREADS + 1;
    constexpr pid_t k_gone_next = ROCPROFSYS_MAX_THREADS + 2;
    constexpr pid_t k_over      = ROCPROFSYS_MAX_THREADS + 3;
    constexpr pid_t k_over_next = ROCPROFSYS_MAX_THREADS + 4;
    const rig_type  rig;
    rig.configure();
    rig.state.attach_results[static_cast<unsigned long>(k_gone)]      = k_system_error;
    rig.state.attach_results[static_cast<unsigned long>(k_gone_next)] = k_no_event;

    const auto log = captured_log([&rig] {
        rig.service->register_thread(k_gone);
        rig.service->register_thread(k_gone_next);
        fill_capacity(rig);
        rig.service->register_thread(k_over);
        rig.service->register_thread(k_over_next);
        static_cast<void>(rig.service->read_threads());
    });

    EXPECT_EQ(count_of(log, k_backend_warning), 1U) << log;
    EXPECT_EQ(count_of(log, k_capacity_warning), 1U) << log;
}

TEST(papi_counter_papi_service, unregister_of_not_counted_tid_releases_nothing)
{
    const rig_type rig;
    rig.configure();
    rig.state.attach_results[static_cast<unsigned long>(k_first_tid)] = k_system_error;
    rig.service->register_thread(k_first_tid);
    static_cast<void>(rig.service->read_threads());
    const int destroyed_before = rig.state.event_sets_destroyed;

    rig.service->unregister_thread(k_first_tid);

    EXPECT_EQ(rig.state.event_sets_destroyed, destroyed_before);
    EXPECT_TRUE(rig.service->read_threads().empty());
}

// The fake with a hook that runs inside PAPI_attach, i.e. in the middle of a read.
struct hooked_wrapper : fake_wrapper
{
    static std::function<void()>& on_attach()
    {
        static std::function<void()> s_hook;
        return s_hook;
    }

    static int attach(int event_set, unsigned long tid) noexcept
    {
        if(on_attach())
        {
            std::exchange(on_attach(), {})();  // once
        }
        return fake_wrapper::attach(event_set, tid);
    }
};

struct hooked_rig_type
{
    hooked_rig_type()
    {
        hooked_wrapper::on_attach() = {};
        service->configure({ "perf::CYCLES" }, papi::multiplexing::off);
    }

    fake_papi_state& state = perf_event_state();
    std::shared_ptr<cpu::papi_service<hooked_wrapper, fake_posix>> service =
        std::make_shared<cpu::papi_service<hooked_wrapper, fake_posix>>();
};

TEST(papi_counter_papi_service, register_and_unregister_make_no_papi_call)
{
    const rig_type rig;
    rig.configure();
    rig.service->register_thread(k_first_tid);
    static_cast<void>(rig.service->read_threads());
    const auto calls_before = rig.state.calls.size();

    rig.service->register_thread(k_first_tid + 1);
    rig.service->unregister_thread(k_first_tid);
    rig.service->unregister_thread(k_first_tid + 1);

    EXPECT_EQ(rig.state.calls.size(), calls_before);
}

TEST(papi_counter_papi_service, register_and_unregister_do_not_wait_for_a_read)
{
    constexpr auto        k_timeout = std::chrono::seconds{ 10 };
    const hooked_rig_type rig;
    std::latch            in_read{ 1 };
    std::latch            resume{ 1 };
    hooked_wrapper::on_attach() = [&] {
        in_read.count_down();
        resume.wait();
    };
    rig.service->register_thread(k_first_tid);
    std::thread reader{ [&rig] { static_cast<void>(rig.service->read_threads()); } };
    in_read.wait();

    auto       done   = std::async(std::launch::async, [&rig] {
        rig.service->register_thread(k_first_tid + 1);
        rig.service->unregister_thread(k_first_tid + 1);
    });
    const auto status = done.wait_for(k_timeout);
    resume.count_down();
    reader.join();

    EXPECT_EQ(status, std::future_status::ready);
}

TEST(papi_counter_papi_service, unregister_of_a_pending_tid_attaches_nothing)
{
    const rig_type rig;
    rig.configure();
    rig.service->register_thread(k_first_tid);

    rig.service->unregister_thread(k_first_tid);

    EXPECT_TRUE(rig.service->read_threads().empty());
    EXPECT_EQ(std::ranges::count(rig.state.calls, "attach(1001)"), 0);
}

TEST(papi_counter_papi_service, unregistered_thread_gets_one_last_row)
{
    const rig_type rig;
    rig.configure();
    rig.service->register_thread(k_first_tid);
    const auto incarnation = rig.service->read_threads().at(0).incarnation;
    rig.state.exited_targets.insert(static_cast<unsigned long>(k_first_tid));
    rig.service->unregister_thread(k_first_tid);

    const auto rows = rig.service->read_threads();

    ASSERT_EQ(rows.size(), 1U);
    EXPECT_EQ(rows[0].tid, k_first_tid);
    EXPECT_EQ(rows[0].incarnation, incarnation);
    EXPECT_EQ(rows[0].status, cpu::row_status::ok);
    EXPECT_EQ(rows[0].values[0], fake_wrapper::final_value_of(0));
    EXPECT_TRUE(rig.state.event_sets.empty());
    EXPECT_TRUE(rig.service->read_threads().empty());
}

TEST(papi_counter_papi_service, tid_reused_between_reads_gives_old_row_then_new_row)
{
    const rig_type rig;
    rig.configure();
    rig.service->register_thread(k_first_tid);
    const auto first = rig.service->read_threads().at(0).incarnation;
    rig.service->unregister_thread(k_first_tid);
    rig.service->register_thread(k_first_tid);

    const auto rows = rig.service->read_threads();

    ASSERT_EQ(rows.size(), 2U);
    EXPECT_EQ(rows[0].incarnation, first);
    EXPECT_GT(rows[1].incarnation, first);
    EXPECT_EQ(rig.state.event_sets.size(), 1U);
}

TEST(papi_counter_papi_service, unregister_during_attach_drops_the_thread_silently)
{
    const hooked_rig_type rig;
    for(const int attach_result : { fake_wrapper::k_ok, k_system_error })
    {
        rig.state.attach_results[static_cast<unsigned long>(k_first_tid)] = attach_result;
        hooked_wrapper::on_attach()                                       = [&rig] {
            rig.service->unregister_thread(k_first_tid);
        };
        rig.service->register_thread(k_first_tid);
        std::vector<cpu::thread_row> rows;

        const auto log = captured_log([&] { rows = rig.service->read_threads(); });

        EXPECT_TRUE(rows.empty());
        EXPECT_EQ(count_of(log, k_backend_warning), 0U) << log;
        EXPECT_TRUE(rig.state.event_sets.empty());
        EXPECT_TRUE(rig.service->read_threads().empty());
    }
}

TEST(papi_counter_papi_service, tid_reused_during_attach_is_attached_by_the_next_read)
{
    const hooked_rig_type rig;
    hooked_wrapper::on_attach() = [&rig] {
        rig.service->unregister_thread(k_first_tid);
        rig.service->register_thread(k_first_tid);
    };
    rig.service->register_thread(k_first_tid);

    EXPECT_TRUE(rig.service->read_threads().empty());
    const auto rows = rig.service->read_threads();

    ASSERT_EQ(rows.size(), 1U);
    EXPECT_EQ(rows[0].status, cpu::row_status::ok);
    EXPECT_EQ(rig.state.event_sets.size(), 1U);
}

// Process-wide side.

constexpr long long k_bias_process = 50;

// Totals of the events of process_rig_type when the fake adds bias: it reports
// value_of(position in the set), and net has two events.
std::vector<long long>
process_totals(long long bias = 0)
{
    return { fake_wrapper::value_of(0) + bias, fake_wrapper::value_of(0) + bias,
             fake_wrapper::value_of(1) + bias, fake_wrapper::value_of(0) + bias };
}

// Adds the three process-wide components to the fake: net (a counter that starts at
// zero), io (an absolute total) and coretemp (a gauge).
void
add_process_components(fake_papi_state& state)
{
    state.components.push_back(
        papi::testing::component("net", { papi::testing::event("net:::lo:rx:byte"),
                                          papi::testing::event("net:::lo:tx:byte") }));
    state.components.push_back(
        papi::testing::component("io", { papi::testing::event("io:::rchar") }));
    state.components.push_back(papi::testing::component(
        "coretemp", { papi::testing::event("coretemp:::temp1") }));
}

// The rig with net, io and coretemp events configured.
struct process_rig_type
{
    process_rig_type()
    {
        add_process_components(rig.state);
        rig.service->configure(
            { "net:::lo:rx:byte", "io:::rchar", "net:::lo:tx:byte", "coretemp:::temp1" },
            papi::multiplexing::off);
    }

    rig_type rig;
};

// Whether read_process() threw std::runtime_error; any other exception propagates.
bool
read_process_throws_runtime_error(const process_rig_type& process)
{
    try
    {
        static_cast<void>(process.rig.service->read_process());
    } catch(const std::runtime_error&)
    {
        return true;
    }
    return false;
}

TEST(papi_counter_papi_service,
     process_events_keep_configure_order_with_their_value_kinds)
{
    const process_rig_type process;

    const auto& events = process.rig.service->process_events();

    EXPECT_EQ(papi::testing::names_of(events),
              (std::vector<std::string>{ "net:::lo:rx:byte", "io:::rchar",
                                         "net:::lo:tx:byte", "coretemp:::temp1" }));
    EXPECT_EQ(events[0].value, papi::value_kind::counter);
    EXPECT_EQ(events[1].value, papi::value_kind::absolute);
    EXPECT_EQ(events[3].value, papi::value_kind::gauge);
    EXPECT_TRUE(process.rig.service->thread_events().empty());
}

TEST(papi_counter_papi_service, configure_rejects_more_events_than_one_process_set_holds)
{
    const rig_type rig;
    rig.state.components.push_back(
        papi::testing::component_with_events("net", papi::k_max_events + 1));

    EXPECT_THROW(rig.service->configure(
                     papi::testing::numbered_events("net:::e", papi::k_max_events + 1),
                     papi::multiplexing::off),
                 std::invalid_argument);
}

TEST(papi_counter_papi_service,
     first_read_creates_one_set_per_component_in_the_reading_thread)
{
    const process_rig_type process;
    EXPECT_TRUE(process.rig.state.event_sets.empty()) << "nothing before the first read";

    const auto values = process.rig.service->read_process();

    EXPECT_EQ(process.rig.state.event_sets.size(), 3U) << "net, io, coretemp";
    EXPECT_EQ(values, process_totals());
}

TEST(papi_counter_papi_service, every_process_read_reports_papi_totals_of_all_kinds)
{
    const process_rig_type process;
    static_cast<void>(process.rig.service->read_process());

    process.rig.state.value_bias = k_bias_process;

    EXPECT_EQ(process.rig.service->read_process(), process_totals(k_bias_process));
}

TEST(papi_counter_papi_service, configure_after_a_process_read_throws_logic_error)
{
    const process_rig_type process;
    static_cast<void>(process.rig.service->read_process());

    EXPECT_THROW(
        process.rig.service->configure({ "io:::rchar" }, papi::multiplexing::off),
        std::logic_error);
}

TEST(papi_counter_papi_service, read_process_without_process_events_is_empty)
{
    const rig_type rig;
    rig.configure();

    EXPECT_TRUE(rig.service->read_process().empty());
    EXPECT_TRUE(rig.state.event_sets.empty());
}

TEST(papi_counter_papi_service, failed_creation_of_a_process_set_leaves_no_set_behind)
{
    const process_rig_type process;
    process.rig.state.uncountable.insert("coretemp:::temp1");  // the last of three sets

    EXPECT_TRUE(read_process_throws_runtime_error(process));

    EXPECT_TRUE(process.rig.state.event_sets.empty());
    process.rig.state.uncountable.clear();
    EXPECT_EQ(process.rig.service->read_process(), process_totals())
        << "a later read recovers";
}

TEST(papi_counter_papi_service,
     failed_read_of_a_process_set_throws_and_keeps_the_set_for_the_next_read)
{
    const process_rig_type process;
    static_cast<void>(process.rig.service->read_process());
    const auto sets_before        = process.rig.state.event_sets;
    process.rig.state.read_result = k_no_event;

    EXPECT_TRUE(read_process_throws_runtime_error(process));

    EXPECT_EQ(process.rig.state.event_sets, sets_before);
    process.rig.state.read_result = fake_wrapper::k_ok;
    EXPECT_EQ(process.rig.service->read_process(), process_totals())
        << "a later read retries";
    EXPECT_EQ(process.rig.state.event_sets, sets_before);
}

TEST(papi_counter_papi_service,
     release_process_counters_destroys_sets_and_next_read_recreates)
{
    const process_rig_type process;
    static_cast<void>(process.rig.service->read_process());

    process.rig.service->release_process_counters();

    const auto& state = process.rig.state;
    EXPECT_TRUE(state.event_sets.empty());

    EXPECT_EQ(process.rig.service->read_process(), process_totals())
        << "the next read creates new counters";
}

TEST(papi_counter_papi_service, release_process_counters_without_a_reader_does_nothing)
{
    const rig_type rig;

    rig.service->release_process_counters();

    EXPECT_TRUE(rig.state.event_sets.empty());
}

TEST(papi_counter_papi_service, teardown_destroys_process_sets_before_shutdown)
{
    process_rig_type process;
    static_cast<void>(process.rig.service->read_process());

    process.rig.service.reset();

    const auto& state = process.rig.state;
    EXPECT_TRUE(state.event_sets.empty());
    EXPECT_EQ(state.event_sets_created, state.event_sets_destroyed);
    EXPECT_EQ(state.shutdown_calls, 1);
    EXPECT_LT(last_call(state, "destroy_eventset"), last_call(state, "shutdown"));
    EXPECT_EQ(state.shutdown_with_live_sets, 0);
}

TEST(papi_counter_papi_service, reader_thread_ends_its_generation_before_the_service_goes)
{
    process_rig_type process;
    std::thread      reader([&process] {
        static_cast<void>(process.rig.service->read_process());
        static_cast<void>(process.rig.service->read_process());
        process.rig.service->release_process_counters();
    });
    reader.join();

    const auto& state = process.rig.state;
    EXPECT_TRUE(state.event_sets.empty()) << "released by the reader, not the destructor";

    process.rig.service.reset();

    EXPECT_EQ(state.event_sets_created, state.event_sets_destroyed);
    EXPECT_EQ(state.shutdown_calls, 1);
}

constexpr int         k_new_generation     = 25;  // reader polls between releases
constexpr std::size_t k_process_components = 2;   // net and io

// The one reading thread: both reads, and a new process-wide generation now and then.
void
stress_read(const rig_type& rig)
{
    for(int cycle = 0; cycle < k_stress_cycles; ++cycle)
    {
        EXPECT_LE(rig.service->read_threads().size(), 2 * k_worker_tids);
        EXPECT_EQ(rig.service->read_process().size(), k_process_components);
        if(cycle % k_new_generation == 0)
        {
            rig.service->release_process_counters();
        }
    }
    rig.service->release_process_counters();
}

// Registering and unregistering threads while a reader polls both parts and renews its
// process generation must never run two PAPI calls at once (so a read never sees PAPI's
// event-set table grow).
TEST(papi_counter_papi_service, service_stress_register_unregister_read)
{
    const rig_type rig;
    add_process_components(rig.state);
    rig.service->configure({ "perf::CYCLES", "net:::lo:rx:byte", "io:::rchar" },
                           papi::multiplexing::off);

    std::vector<std::thread> threads;
    threads.reserve(k_workers + 1);
    for(int worker = 0; worker < k_workers; ++worker)
    {
        threads.emplace_back(churn_threads, std::cref(rig), worker, k_stress_cycles);
    }
    threads.emplace_back(stress_read, std::cref(rig));
    for(auto& thread : threads)
    {
        thread.join();
    }
    static_cast<void>(rig.service->read_threads());

    EXPECT_FALSE(rig.state.calls_overlapped) << "two PAPI calls ran at the same time";
    EXPECT_EQ(rig.state.table_grown_during_call, 0);
    EXPECT_LE(rig.state.max_live_event_sets, k_worker_tids + k_process_components);
    EXPECT_TRUE(rig.state.event_sets.empty());
}

TEST(papi_counter_papi_service, register_with_only_process_events_throws_logic_error)
{
    const rig_type rig;
    add_process_components(rig.state);
    rig.service->configure({ "net:::lo:rx:byte", "io:::rchar" }, papi::multiplexing::off);

    EXPECT_THROW(rig.service->register_thread(k_first_tid), std::logic_error);
}

TEST(papi_counter_papi_service, multiplexed_configure_never_multiplexes_a_process_set)
{
    const rig_type rig;
    add_process_components(rig.state);
    rig.service->configure({ "perf::CYCLES", "net:::lo:rx:byte" },
                           papi::multiplexing::on);
    rig.service->register_thread(k_first_tid);
    static_cast<void>(rig.service->read_threads());

    EXPECT_EQ(rig.service->read_process().size(), 1U);

    ASSERT_EQ(rig.state.event_sets.size(), 2U) << "one attached, one process-wide";
    for(const auto& [event_set, names] : rig.state.event_sets)
    {
        EXPECT_EQ(rig.state.multiplexed.contains(event_set),
                  rig.state.attached.contains(event_set))
            << event_set;
    }
}

TEST(papi_counter_papi_service, abandoned_service_rejects_process_calls)
{
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    const process_rig_type process;
    static_cast<void>(process.rig.service->read_process());
    process.rig.service->abandon();
    const auto calls_before = process.rig.state.calls.size();

    EXPECT_THROW(static_cast<void>(process.rig.service->read_process()),
                 std::logic_error);
    EXPECT_EQ(process.rig.state.calls.size(), calls_before) << "no wrapper call";
    EXPECT_DEATH(process.rig.service->release_process_counters(), "abandon");
}

}  // namespace
