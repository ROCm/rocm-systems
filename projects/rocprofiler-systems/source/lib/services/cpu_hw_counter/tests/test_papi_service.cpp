// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// papi_service<fake_wrapper>: the per-thread side of the service without hardware.

#include "backends/papi/tests/fake_wrapper.hpp"
#include "backends/papi/tests/test_support.hpp"
#include "backends/papi/types.hpp"
#include "core/state.hpp"
#include "logger/logger.hpp"
#include "services/cpu_hw_counter/papi_service.hpp"
#include "services/cpu_hw_counter/types.hpp"

#include <gtest/gtest.h>

#include <sys/syscall.h>
#include <sys/types.h>
#include <unistd.h>

#include <algorithm>
#include <cstddef>
#include <functional>
#include <latch>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace
{
namespace papi = rocprofsys::backends::papi;
namespace cpu  = rocprofsys::services::cpu_hw_counter;

using papi::testing::fake_papi_state;
using papi::testing::fake_wrapper;
using papi::testing::get_state;
using papi::testing::k_no_event;
using papi::testing::k_system_error;
using fake_service = cpu::papi_service<fake_wrapper>;

constexpr pid_t k_first_tid = 1001;
constexpr int   k_paranoid  = 2;  // perf_event usable: nothing unavailable

// Values added to the fake's counts (value_bias) to make them grow between reads.
constexpr long long k_bias_seven     = 7;
constexpr long long k_bias_first     = 100;
constexpr long long k_bias_paused    = 1000;
constexpr long long k_bias_resumed   = 1010;
constexpr long long k_bias_later     = 1060;
constexpr long long k_bias_unstarted = 500;
constexpr long long k_bias_started   = 530;
constexpr long long k_bias_after     = 560;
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
    void configure_and_start() const
    {
        service->configure({ "perf::CYCLES", "perf::INSTRUCTIONS" },
                           papi::multiplexing::off);
        service->start();
    }

    [[nodiscard]] std::vector<cpu::thread_row> read_rows() const
    {
        std::vector<cpu::thread_row> rows;
        EXPECT_TRUE(service->read(rows));
        return rows;
    }

    fake_papi_state&              state   = perf_event_state();
    std::unique_ptr<fake_service> service = std::make_unique<fake_service>();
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

TEST(cpu_hw_counter_papi_service, register_before_configure_throws_logic_error)
{
    const rig_type rig;

    EXPECT_THROW(rig.service->register_thread(k_first_tid), std::logic_error);
}

TEST(cpu_hw_counter_papi_service, configure_after_counting_began_throws_logic_error)
{
    const rig_type rig;
    rig.configure_and_start();

    EXPECT_THROW(rig.service->configure({ "perf::CYCLES" }, papi::multiplexing::off),
                 std::logic_error);
}

TEST(cpu_hw_counter_papi_service, configure_of_uncountable_event_throws_invalid_argument)
{
    const rig_type rig;

    EXPECT_THROW(rig.service->configure({ "perf::NOPE" }, papi::multiplexing::off),
                 std::invalid_argument);
    EXPECT_TRUE(rig.service->events().empty());
}

TEST(cpu_hw_counter_papi_service,
     register_attaches_a_set_in_the_component_of_the_first_event)
{
    const rig_type rig;
    rig.configure_and_start();

    rig.service->register_thread(k_first_tid);

    ASSERT_EQ(rig.state.event_sets.size(), 1U);
    EXPECT_EQ(rig.state.assigned.begin()->second, 0);
    EXPECT_EQ(rig.state.attached.begin()->second,
              static_cast<unsigned long>(k_first_tid));
    EXPECT_EQ(rig.state.register_thread_calls, 0);
}

TEST(cpu_hw_counter_papi_service, register_of_exited_thread_is_not_counted)
{
    const rig_type rig;
    rig.configure_and_start();
    rig.state.attach_results[static_cast<unsigned long>(k_first_tid)] = k_system_error;

    EXPECT_NO_THROW(rig.service->register_thread(k_first_tid));

    EXPECT_TRUE(rig.state.event_sets.empty()) << "nothing leaked";
    const auto rows = rig.read_rows();
    ASSERT_EQ(rows.size(), 1U);
    EXPECT_EQ(rows[0].tid, k_first_tid);
    EXPECT_EQ(rows[0].status, cpu::row_status::not_counted);
    EXPECT_EQ(rows[0].values, papi::counter_values{});
}

TEST(cpu_hw_counter_papi_service, register_attach_failure_is_not_counted)
{
    const rig_type rig;
    rig.configure_and_start();
    rig.state.attach_results[static_cast<unsigned long>(k_first_tid)] = k_no_event;

    EXPECT_NO_THROW(rig.service->register_thread(k_first_tid));

    EXPECT_TRUE(rig.state.event_sets.empty()) << "nothing leaked";
    const auto rows = rig.read_rows();
    ASSERT_EQ(rows.size(), 1U);
    EXPECT_EQ(rows[0].status, cpu::row_status::not_counted);
    EXPECT_EQ(rows[0].values, papi::counter_values{});
}

TEST(cpu_hw_counter_papi_service, duplicate_register_throws_logic_error)
{
    const rig_type rig;
    rig.configure_and_start();
    rig.service->register_thread(k_first_tid);

    EXPECT_THROW(rig.service->register_thread(k_first_tid), std::logic_error);

    EXPECT_EQ(rig.state.event_sets.size(), 1U);
    EXPECT_EQ(rig.read_rows().size(), 1U);
}

TEST(cpu_hw_counter_papi_service, unregister_of_unknown_tid_terminates)
{
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    const rig_type rig;
    rig.configure_and_start();
    rig.service->register_thread(k_first_tid);

    EXPECT_DEATH(rig.service->unregister_thread(k_first_tid + 1), "not registered");
}

TEST(cpu_hw_counter_papi_service,
     unregister_releases_the_set_without_unregistering_from_papi)
{
    const rig_type rig;
    rig.configure_and_start();
    rig.service->register_thread(k_first_tid);

    rig.service->unregister_thread(k_first_tid);

    EXPECT_TRUE(rig.state.event_sets.empty());
    EXPECT_EQ(rig.state.unregister_thread_calls, 0);
    EXPECT_TRUE(rig.read_rows().empty());
}

TEST(cpu_hw_counter_papi_service, rows_are_in_registration_order_and_count_from_zero)
{
    constexpr pid_t          k_third  = 30;
    constexpr pid_t          k_first  = 10;
    constexpr pid_t          k_second = 20;
    const rig_type           rig;
    const std::vector<pid_t> order{ k_third, k_first, k_second };
    rig.configure_and_start();
    for(const pid_t tid : order)
    {
        rig.service->register_thread(tid);
    }
    rig.state.value_bias = k_bias_seven;

    const auto rows = rig.read_rows();

    EXPECT_EQ(tids_of(rows), order);
    for(const auto& row : rows)
    {
        EXPECT_EQ(row.status, cpu::row_status::ok);
        EXPECT_EQ(row.values[0], k_bias_seven);
        EXPECT_EQ(row.values[1], k_bias_seven);
    }
}

TEST(cpu_hw_counter_papi_service, capacity_overflow_is_not_counted_and_warns_once)
{
    constexpr pid_t k_over      = ROCPROFSYS_MAX_THREADS + 1;
    constexpr pid_t k_over_next = ROCPROFSYS_MAX_THREADS + 2;
    constexpr pid_t k_late      = ROCPROFSYS_MAX_THREADS + 3;
    const rig_type  rig;
    rig.configure_and_start();
    fill_capacity(rig);

    const auto log = captured_log([&rig] {
        rig.service->register_thread(k_over);
        rig.service->register_thread(k_over_next);
    });

    EXPECT_EQ(count_of(log, k_capacity_warning), 1U) << log;
    EXPECT_EQ(rig.state.event_sets.size(), std::size_t{ ROCPROFSYS_MAX_THREADS });
    const auto rows = rig.read_rows();
    ASSERT_EQ(rows.size(), std::size_t{ ROCPROFSYS_MAX_THREADS } + 2);
    EXPECT_EQ(last_statuses(rows, 2), (std::vector{ cpu::row_status::not_counted,
                                                    cpu::row_status::not_counted }));

    rig.service->unregister_thread(1);
    rig.service->register_thread(k_late);
    EXPECT_EQ(last_statuses(rig.read_rows(), 1), std::vector{ cpu::row_status::ok })
        << "room again";
}

TEST(cpu_hw_counter_papi_service,
     read_is_false_with_rows_cleared_until_started_and_while_paused)
{
    const rig_type rig;
    rig.service->configure({ "perf::CYCLES" }, papi::multiplexing::off);
    rig.service->register_thread(k_first_tid);
    std::vector<cpu::thread_row> rows(2);

    EXPECT_FALSE(rig.service->read(rows)) << "not started";
    EXPECT_TRUE(rows.empty());

    rig.service->start();
    EXPECT_TRUE(rig.service->read(rows));
    EXPECT_EQ(rows.size(), 1U);

    rig.service->pause();
    EXPECT_FALSE(rig.service->read(rows)) << "paused";
    EXPECT_TRUE(rows.empty());

    rig.service->resume();
    EXPECT_TRUE(rig.service->read(rows));

    rig.service->stop();
    EXPECT_FALSE(rig.service->read(rows)) << "stopped";
}

TEST(cpu_hw_counter_papi_service, pause_leaves_its_interval_out_of_the_counts)
{
    const rig_type rig;
    rig.configure_and_start();
    rig.service->register_thread(k_first_tid);

    rig.state.value_bias = k_bias_first;
    EXPECT_EQ(rig.read_rows().front().values[0], k_bias_first);

    rig.service->pause();
    rig.state.value_bias = k_bias_paused;  // counted while paused, never read
    rig.service->resume();
    rig.state.value_bias = k_bias_resumed;
    EXPECT_EQ(rig.read_rows().front().values[0], k_bias_first)
        << "the paused interval is absent";

    rig.state.value_bias = k_bias_later;
    EXPECT_EQ(rig.read_rows().front().values[0],
              k_bias_first + (k_bias_later - k_bias_resumed));
}

TEST(cpu_hw_counter_papi_service,
     thread_registered_while_stopped_leaves_the_stopped_time_out)
{
    const rig_type rig;
    rig.service->configure({ "perf::CYCLES" }, papi::multiplexing::off);
    rig.service->register_thread(k_first_tid);
    rig.state.value_bias = k_bias_unstarted;  // counted before collection started

    rig.service->start();
    rig.state.value_bias = k_bias_started;
    EXPECT_EQ(rig.read_rows().front().values[0], 0)
        << "first read of the epoch absorbs it";

    rig.state.value_bias = k_bias_after;
    EXPECT_EQ(rig.read_rows().front().values[0], k_bias_after - k_bias_started);
}

TEST(cpu_hw_counter_papi_service, read_of_exited_thread_reports_final_counts_as_ok)
{
    const rig_type rig;
    rig.configure_and_start();
    rig.service->register_thread(k_first_tid);
    rig.state.exited_targets.insert(static_cast<unsigned long>(k_first_tid));

    const auto rows = rig.read_rows();

    ASSERT_EQ(rows.size(), 1U);
    EXPECT_EQ(rows[0].status, cpu::row_status::ok);
    EXPECT_EQ(rows[0].values[0],
              fake_wrapper::final_value_of(0) - fake_wrapper::value_of(0));
}

TEST(cpu_hw_counter_papi_service, failed_read_has_zeros_never_stale_counts)
{
    const rig_type rig;
    rig.configure_and_start();
    rig.service->register_thread(k_first_tid);
    rig.state.value_bias = k_bias_last_good;
    EXPECT_EQ(rig.read_rows().front().values[0], k_bias_last_good);
    rig.state.read_result = k_no_event;

    const auto rows = rig.read_rows();

    ASSERT_EQ(rows.size(), 1U);
    EXPECT_EQ(rows[0].status, cpu::row_status::read_failed);
    EXPECT_EQ(rows[0].values, papi::counter_values{});
}

TEST(cpu_hw_counter_papi_service, probe_lists_countable_events_and_nothing_is_unavailable)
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
    rig.configure_and_start();
    for(const pid_t tid : { 1, 2, 3 })
    {
        rig.service->register_thread(tid);
    }
    rig.service.reset();
    return rig.state;
}

TEST(cpu_hw_counter_papi_service,
     teardown_destroys_every_set_shuts_down_once_and_never_unregisters)
{
    const auto& state = tear_down_three_threads();

    EXPECT_TRUE(state.event_sets.empty());
    EXPECT_EQ(state.event_sets_created, state.event_sets_destroyed);
    EXPECT_EQ(state.unregister_thread_calls, 0);
    EXPECT_EQ(state.shutdown_calls, 1);
}

TEST(cpu_hw_counter_papi_service, teardown_destroys_every_set_before_shutdown)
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
        rig.service->unregister_thread(tid);
    }
}

void
poll_rows(const rig_type& rig)
{
    std::vector<cpu::thread_row> rows;
    for(int cycle = 0; cycle < k_cycles; ++cycle)
    {
        EXPECT_TRUE(rig.service->read(rows));
        EXPECT_LE(rows.size(), k_worker_tids);
    }
}

TEST(cpu_hw_counter_papi_service,
     concurrent_register_unregister_and_read_never_overlap_in_papi)
{
    const rig_type rig;
    rig.configure_and_start();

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

    EXPECT_FALSE(rig.state.calls_overlapped) << "two PAPI calls ran at the same time";
    EXPECT_LE(rig.state.max_live_event_sets, k_worker_tids);
    EXPECT_TRUE(rig.state.event_sets.empty());
}

TEST(cpu_hw_counter_papi_service, stress_teardown_balances_creations_and_shuts_down_once)
{
    rig_type rig;
    rig.configure_and_start();
    std::thread(churn_threads, std::cref(rig), 0, k_stress_cycles).join();

    rig.service.reset();

    EXPECT_EQ(rig.state.event_sets_created, rig.state.event_sets_destroyed);
    EXPECT_EQ(rig.state.shutdown_calls, 1);
    EXPECT_EQ(rig.state.shutdown_with_live_sets, 0);
}

TEST(cpu_hw_counter_papi_service, register_from_the_counted_thread_counts_it)
{
    const rig_type rig;
    rig.configure_and_start();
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
    const auto rows = rig.read_rows();
    read_done.count_down();
    counted.join();

    ASSERT_EQ(rows.size(), 1U);
    EXPECT_EQ(rows[0].tid, counted_tid);
    EXPECT_EQ(rows[0].status, cpu::row_status::ok);
    EXPECT_TRUE(rig.state.event_sets.empty());
}

TEST(cpu_hw_counter_papi_service, public_calls_restore_the_thread_state)
{
    const auto     before = rocprofsys::state::thread::get();
    const rig_type rig;
    EXPECT_EQ(rocprofsys::state::thread::get(), before) << "construction";

    rig.configure_and_start();
    EXPECT_EQ(rocprofsys::state::thread::get(), before) << "configure, start";
    rig.service->register_thread(k_first_tid);
    EXPECT_EQ(rocprofsys::state::thread::get(), before) << "register_thread";
    static_cast<void>(rig.read_rows());
    EXPECT_EQ(rocprofsys::state::thread::get(), before) << "read";
    static_cast<void>(rig.service->probe());
    EXPECT_EQ(rocprofsys::state::thread::get(), before) << "probe";
    rig.service->unregister_thread(k_first_tid);
    EXPECT_EQ(rocprofsys::state::thread::get(), before) << "unregister_thread";
}

TEST(cpu_hw_counter_papi_service, multiplexed_configure_multiplexes_every_attached_set)
{
    const rig_type rig;
    rig.service->configure({ "perf::CYCLES", "perf::INSTRUCTIONS" },
                           papi::multiplexing::on);
    rig.service->start();

    rig.service->register_thread(k_first_tid);
    rig.service->register_thread(k_first_tid + 1);

    ASSERT_EQ(rig.state.event_sets.size(), 2U);
    for(const auto& [event_set, names] : rig.state.event_sets)
    {
        EXPECT_TRUE(rig.state.multiplexed.contains(event_set)) << event_set;
    }
}

TEST(cpu_hw_counter_papi_service, abandoned_service_destructor_makes_no_wrapper_call)
{
    rig_type rig;
    rig.configure_and_start();
    rig.service->register_thread(k_first_tid);

    rig.service->abandon();
    const auto calls_before = rig.state.calls.size();
    rig.service.reset();

    EXPECT_EQ(rig.state.calls.size(), calls_before);
    EXPECT_EQ(rig.state.shutdown_calls, 0);
}

TEST(cpu_hw_counter_papi_service, abandoned_service_rejects_calls_that_reach_papi)
{
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    const rig_type rig;
    rig.configure_and_start();
    rig.service->register_thread(k_first_tid);
    rig.service->abandon();
    const auto                   calls_before = rig.state.calls.size();
    std::vector<cpu::thread_row> rows;

    EXPECT_THROW(rig.service->configure({ "perf::CYCLES" }, papi::multiplexing::off),
                 std::logic_error);
    EXPECT_THROW(rig.service->register_thread(k_first_tid + 1), std::logic_error);
    EXPECT_THROW(static_cast<void>(rig.service->read(rows)), std::logic_error);
    EXPECT_THROW(static_cast<void>(rig.service->probe()), std::logic_error);
    EXPECT_THROW(static_cast<void>(rig.service->unavailable_components()),
                 std::logic_error);
    EXPECT_EQ(rig.state.calls.size(), calls_before) << "no wrapper call";
    EXPECT_DEATH(rig.service->unregister_thread(k_first_tid), "abandon");
}

TEST(cpu_hw_counter_papi_service, stop_pauses_counting_and_keeps_every_set)
{
    rig_type rig;
    rig.configure_and_start();
    rig.service->register_thread(k_first_tid);
    rig.service->register_thread(k_first_tid + 1);
    std::vector<cpu::thread_row> rows;

    rig.service->stop();

    EXPECT_FALSE(rig.service->read(rows));
    EXPECT_EQ(rig.state.event_sets.size(), 2U);
    rig.service.reset();
    EXPECT_TRUE(rig.state.event_sets.empty());
}

TEST(cpu_hw_counter_papi_service, failed_first_read_at_register_is_not_counted)
{
    const rig_type rig;
    rig.configure_and_start();
    rig.state.read_result = k_no_event;

    rig.service->register_thread(k_first_tid);

    EXPECT_TRUE(rig.state.event_sets.empty());
    const auto rows = rig.read_rows();
    ASSERT_EQ(rows.size(), 1U);
    EXPECT_EQ(rows[0].status, cpu::row_status::not_counted);
}

TEST(cpu_hw_counter_papi_service, add_failure_after_attach_is_not_counted)
{
    const rig_type rig;
    rig.configure_and_start();
    rig.state.uncountable.insert("perf::CYCLES");

    rig.service->register_thread(k_first_tid);

    EXPECT_TRUE(rig.state.event_sets.empty());
    EXPECT_EQ(rig.state.event_sets_created, rig.state.event_sets_destroyed)
        << "nothing leaked";
    const auto rows = rig.read_rows();
    ASSERT_EQ(rows.size(), 1U);
    EXPECT_EQ(rows[0].status, cpu::row_status::not_counted);
}

TEST(cpu_hw_counter_papi_service, each_warning_cause_is_logged_once)
{
    constexpr pid_t k_gone      = ROCPROFSYS_MAX_THREADS + 1;
    constexpr pid_t k_gone_next = ROCPROFSYS_MAX_THREADS + 2;
    constexpr pid_t k_over      = ROCPROFSYS_MAX_THREADS + 3;
    constexpr pid_t k_over_next = ROCPROFSYS_MAX_THREADS + 4;
    const rig_type  rig;
    rig.configure_and_start();
    rig.state.attach_results[static_cast<unsigned long>(k_gone)]      = k_system_error;
    rig.state.attach_results[static_cast<unsigned long>(k_gone_next)] = k_no_event;

    const auto log = captured_log([&rig] {
        rig.service->register_thread(k_gone);
        rig.service->register_thread(k_gone_next);
        fill_capacity(rig);
        rig.service->register_thread(k_over);
        rig.service->register_thread(k_over_next);
    });

    EXPECT_EQ(count_of(log, k_backend_warning), 1U) << log;
    EXPECT_EQ(count_of(log, k_capacity_warning), 1U) << log;
}

TEST(cpu_hw_counter_papi_service, unregister_of_not_counted_tid_releases_nothing)
{
    const rig_type rig;
    rig.configure_and_start();
    rig.state.attach_results[static_cast<unsigned long>(k_first_tid)] = k_system_error;
    rig.service->register_thread(k_first_tid);
    const int destroyed_before = rig.state.event_sets_destroyed;

    rig.service->unregister_thread(k_first_tid);

    EXPECT_EQ(rig.state.event_sets_destroyed, destroyed_before);
    EXPECT_TRUE(rig.read_rows().empty());
}

}  // namespace
