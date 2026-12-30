// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "backends/papi/types.hpp"
#include "core/collection/source_options.hpp"
#include "core/collection/tests/fake_sink.hpp"
#include "library/pmc/pollers/cpu_hw_counter.hpp"
#include "rocprofiler-systems/categories.h"
#include "services/papi_counter/service_interface.hpp"
#include "services/papi_counter/types.hpp"

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <sys/types.h>

#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace
{
using rocprofsys::backends::papi::event_info;
using rocprofsys::backends::papi::multiplexing;
using rocprofsys::backends::papi::value_kind;
using rocprofsys::collection::testing::fake_sink;
using rocprofsys::services::papi_counter::row_status;
using rocprofsys::services::papi_counter::service_interface;
using rocprofsys::services::papi_counter::thread_row;
using ::testing::ElementsAre;
using ::testing::Return;
using ::testing::ReturnRef;
using ::testing::StrictMock;
using ::testing::Throw;

struct mock_service : service_interface
{
    MOCK_METHOD(void, configure, (const std::vector<std::string>&, multiplexing),
                (override));
    MOCK_METHOD(const std::vector<event_info>&, thread_events, (), (const, override));
    MOCK_METHOD(const std::vector<event_info>&, process_events, (), (const, override));
    MOCK_METHOD(std::vector<thread_row>, read_threads, (), (override));
    MOCK_METHOD(std::vector<long long>, read_process, (), (override));
    MOCK_METHOD(void, release_process_counters, (), (noexcept, override));
    MOCK_METHOD(void, release_thread_counters, (), (noexcept, override));
    MOCK_METHOD(void, abandon, (), (noexcept, override));
};

constexpr std::uint64_t k_tick       = 10;
constexpr pid_t         k_first_tid  = 100;
constexpr pid_t         k_second_tid = 200;

// Totals as a service reports them; a test expects the differences between them
constexpr long long k_low    = 100;
constexpr long long k_high   = 130;
constexpr long long k_higher = 175;

/** A source of a counter and a gauge process event on a strict mock service. */
struct harness
{
    void connect()
    {
        EXPECT_CALL(*service, thread_events()).WillOnce(ReturnRef(thread_events));
        EXPECT_CALL(*service, process_events()).WillOnce(ReturnRef(events));
        ASSERT_TRUE(source.connect(sink));
    }

    /** The values of every written sample. */
    [[nodiscard]] std::vector<std::vector<double>> written() const
    {
        std::vector<std::vector<double>> result;
        for(const auto& sample : sink.samples())
        {
            result.push_back(sample.values);
        }
        return result;
    }

    std::vector<event_info> thread_events;

    std::vector<event_info> events{
        { .name = "net:::lo:rx:byte", .title = "received bytes", .description = {} },
        { .name        = "sensor:::temp",
          .title       = "temp",
          .description = "temperature",
          .value       = value_kind::gauge }
    };
    std::shared_ptr<StrictMock<mock_service>> service =
        std::make_shared<StrictMock<mock_service>>();
    /** Thread index of each tid; a tid that is not listed has none. */
    std::unordered_map<pid_t, std::int64_t>  indexes{ { k_first_tid, 1 },
                                                      { k_second_tid, 2 } };
    fake_sink                                sink;
    rocprofsys::pmc::pollers::cpu_hw_counter source{
        service, rocprofsys::collection::source_options{},
        [this](pid_t tid) -> std::optional<std::int64_t> {
            const auto found = indexes.find(tid);
            if(found == indexes.end())
            {
                return std::nullopt;
            }
            return found->second;
        }
    };
};

using values_t = std::vector<long long>;

TEST(cpu_hw_counter_test, connect_registers_one_schema_of_process_events)
{
    harness test;
    test.connect();

    const auto schemas = test.sink.schemas();
    ASSERT_EQ(schemas.size(), 1U);
    EXPECT_EQ(schemas[0].event_category, "process_sampling");
    ASSERT_EQ(schemas[0].columns.size(), 2U);
    const auto& bytes = schemas[0].columns[0];
    EXPECT_EQ(bytes.pmc_name, "net:::lo:rx:byte");
    EXPECT_EQ(bytes.description, "received bytes");
    EXPECT_EQ(bytes.unit, "count");
    EXPECT_EQ(bytes.perfetto_track_name, "CPU net:::lo:rx:byte (S)");
    EXPECT_EQ(bytes.category_id, ROCPROFSYS_CATEGORY_PROCESS_SAMPLING);
    EXPECT_EQ(schemas[0].columns[1].description, "temperature");
    EXPECT_EQ(schemas[0].columns[1].unit, "");
}

TEST(cpu_hw_counter_test, connect_without_events_returns_false)
{
    harness test;
    test.events.clear();
    EXPECT_CALL(*test.service, thread_events()).WillOnce(ReturnRef(test.thread_events));
    EXPECT_CALL(*test.service, process_events()).WillOnce(ReturnRef(test.events));

    EXPECT_FALSE(test.source.connect(test.sink));
    EXPECT_TRUE(test.sink.schemas().empty());
}

TEST(cpu_hw_counter_test, process_counter_is_a_delta_and_gauge_is_as_read)
{
    harness test;
    test.connect();
    EXPECT_CALL(*test.service, read_process)
        .WillOnce(Return(values_t{ k_low, k_low }))
        .WillOnce(Return(values_t{ k_high, k_higher }));

    test.source.poll(k_tick);
    test.source.poll(k_tick);

    EXPECT_THAT(test.written(), ElementsAre(ElementsAre(k_high - k_low, k_higher)));
}

TEST(cpu_hw_counter_test, decreasing_total_writes_zero_until_it_passes_the_highest)
{
    harness test;
    test.connect();
    EXPECT_CALL(*test.service, read_process)
        .WillOnce(Return(values_t{ k_high, 0 }))
        .WillOnce(Return(values_t{ k_low, 0 }))
        .WillOnce(Return(values_t{ k_higher, 0 }));

    test.source.poll(k_tick);
    test.source.poll(k_tick);
    test.source.poll(k_tick);

    EXPECT_THAT(test.written(),
                ElementsAre(ElementsAre(0, 0), ElementsAre(k_higher - k_high, 0)));
}

TEST(cpu_hw_counter_test, first_read_after_release_is_only_a_baseline)
{
    harness test;
    test.connect();
    EXPECT_CALL(*test.service, read_process)
        .WillOnce(Return(values_t{ k_higher, 1 }))
        .WillOnce(Return(values_t{ k_low, 2 }))
        .WillOnce(Return(values_t{ k_high, 3 }));
    EXPECT_CALL(*test.service, release_process_counters());
    EXPECT_CALL(*test.service, release_thread_counters());

    test.source.poll(k_tick);
    test.source.stop();
    test.source.poll(k_tick);
    test.source.poll(k_tick);

    EXPECT_THAT(test.written(), ElementsAre(ElementsAre(k_high - k_low, 3)));
}

TEST(cpu_hw_counter_test, first_poll_after_resume_is_only_a_baseline)
{
    harness test;
    test.connect();
    EXPECT_CALL(*test.service, read_process)
        .WillOnce(Return(values_t{ 1, 1 }))
        .WillOnce(Return(values_t{ k_low, 2 }))
        .WillOnce(Return(values_t{ k_high, 3 }));

    test.source.poll(k_tick);
    test.source.pause();
    test.source.resume();
    test.source.poll(k_tick);
    test.source.poll(k_tick);

    EXPECT_THAT(test.written(), ElementsAre(ElementsAre(k_high - k_low, 3)));
}

TEST(cpu_hw_counter_test, resume_during_a_read_makes_that_poll_and_the_next_baselines)
{
    harness test;
    test.connect();
    EXPECT_CALL(*test.service, read_process)
        .WillOnce(Return(values_t{ 1, 0 }))
        .WillOnce([&test] {
            test.source.pause();
            test.source.resume();
            return values_t{ 2, 0 };
        })
        .WillOnce(Return(values_t{ k_low, 0 }))
        .WillOnce(Return(values_t{ k_high, 0 }));

    for(int i = 0; i < 4; ++i)
    {
        test.source.poll(k_tick);
    }

    EXPECT_THAT(test.written(), ElementsAre(ElementsAre(k_high - k_low, 0)));
}

TEST(cpu_hw_counter_test, read_failure_disables_the_process_events)
{
    harness test;
    test.connect();
    EXPECT_CALL(*test.service, read_process)
        .WillOnce(Throw(std::runtime_error{ "PAPI_read failed" }));

    test.source.poll(k_tick);
    test.source.poll(k_tick);

    EXPECT_TRUE(test.sink.samples().empty());
}

/** A connected source of one thread event and no process events. */
struct thread_harness : harness
{
    /** Also runs the first poll, so a test's threads appear after it. */
    void connect_threads()
    {
        connect_without_first_poll();
        EXPECT_CALL(*service, read_threads).WillOnce(Return(std::vector<thread_row>{}));
        source.poll(k_tick);
    }

    void connect_without_first_poll()
    {
        events.clear();
        thread_events = {
            { .name = "PAPI_TOT_INS", .title = "instructions", .description = {} }
        };
        connect();
    }
};

[[nodiscard]] thread_row
row(pid_t tid, std::uint64_t incarnation, long long total,
    row_status status = row_status::ok)
{
    return {
        .tid = tid, .incarnation = incarnation, .status = status, .values = { total }
    };
}

using rows_t = std::vector<thread_row>;

TEST(cpu_hw_counter_test, each_thread_gets_its_own_tracks_and_history)
{
    thread_harness test;
    test.connect_threads();
    EXPECT_TRUE(test.sink.schemas().empty());
    EXPECT_CALL(*test.service, read_threads)
        .WillOnce(
            Return(rows_t{ row(k_first_tid, 1, k_low), row(k_second_tid, 2, k_high) }))
        .WillOnce(
            Return(rows_t{ row(k_first_tid, 1, k_high), row(k_second_tid, 2, k_low) }));

    test.source.poll(k_tick);
    test.source.poll(k_tick);

    const auto schemas = test.sink.schemas();
    ASSERT_EQ(schemas.size(), 2U);
    EXPECT_EQ(schemas[0].event_category, "thread_hardware_counter");
    const auto& column = schemas[0].columns.at(0);
    EXPECT_EQ(column.pmc_name, "PAPI_TOT_INS");
    EXPECT_EQ(column.perfetto_track_name, "Thread PAPI_TOT_INS [1] (S)");
    EXPECT_EQ(column.rocpd_track_name, "PAPI_TOT_INS [1]");
    EXPECT_EQ(column.category_id, ROCPROFSYS_CATEGORY_THREAD_HARDWARE_COUNTER);
    EXPECT_EQ(schemas[0].thread_id, k_first_tid);
    EXPECT_EQ(schemas[1].thread_id, k_second_tid);
    EXPECT_EQ(schemas[1].columns.at(0).rocpd_track_name, "PAPI_TOT_INS [2]");
    // A first delta is measured from zero
    EXPECT_THAT(test.written(), ElementsAre(ElementsAre(k_low), ElementsAre(k_high),
                                            ElementsAre(k_high - k_low), ElementsAre(0)));
}

TEST(cpu_hw_counter_test, first_poll_only_sets_baselines_for_the_threads_it_sees)
{
    thread_harness test;
    test.connect_without_first_poll();
    EXPECT_CALL(*test.service, read_threads)
        .WillOnce(Return(rows_t{ row(k_first_tid, 1, k_low) }))
        .WillOnce(Return(
            rows_t{ row(k_first_tid, 1, k_high), row(k_second_tid, 2, k_higher) }));

    test.source.poll(k_tick);
    EXPECT_TRUE(test.sink.samples().empty());
    test.source.poll(k_tick);

    EXPECT_THAT(test.written(),
                ElementsAre(ElementsAre(k_high - k_low), ElementsAre(k_higher)));
}

TEST(cpu_hw_counter_test, reused_tid_gets_new_tracks_and_history)
{
    thread_harness test;
    test.connect_threads();
    EXPECT_CALL(*test.service, read_threads)
        .WillOnce(Return(rows_t{ row(k_first_tid, 1, k_high) }))
        .WillOnce(Return(rows_t{ row(k_first_tid, 2, k_low) }));

    test.source.poll(k_tick);
    test.source.poll(k_tick);

    const auto schemas = test.sink.schemas();
    ASSERT_EQ(schemas.size(), 2U);
    EXPECT_EQ(schemas[1].columns.at(0).rocpd_track_name, "PAPI_TOT_INS [1 #2]");
    EXPECT_THAT(test.written(), ElementsAre(ElementsAre(k_high), ElementsAre(k_low)));
}

TEST(cpu_hw_counter_test, recycled_thread_index_gets_new_track_names)
{
    thread_harness test;
    test.indexes[k_second_tid] = 1;  // taken over from the first thread
    test.connect_threads();
    EXPECT_CALL(*test.service, read_threads)
        .WillOnce(Return(rows_t{ row(k_first_tid, 1, k_low) }))
        .WillOnce(Return(rows_t{ row(k_second_tid, 2, k_low) }));

    test.source.poll(k_tick);
    test.source.poll(k_tick);

    const auto schemas = test.sink.schemas();
    ASSERT_EQ(schemas.size(), 2U);
    EXPECT_EQ(schemas[1].columns.at(0).rocpd_track_name, "PAPI_TOT_INS [1 #2]");
}

TEST(cpu_hw_counter_test, rows_that_are_not_ok_write_nothing_and_keep_the_history)
{
    thread_harness test;
    test.connect_threads();
    EXPECT_CALL(*test.service, read_threads)
        .WillOnce(Return(rows_t{ row(k_first_tid, 1, k_low),
                                 row(k_second_tid, 2, 0, row_status::not_counted) }))
        .WillOnce(Return(rows_t{ row(k_first_tid, 1, 0, row_status::read_failed) }))
        .WillOnce(Return(rows_t{ row(k_first_tid, 1, k_high) }));

    test.source.poll(k_tick);
    test.source.poll(k_tick);
    test.source.poll(k_tick);

    EXPECT_EQ(test.sink.schemas().size(), 1U);
    EXPECT_THAT(test.written(),
                ElementsAre(ElementsAre(k_low), ElementsAre(k_high - k_low)));
}

TEST(cpu_hw_counter_test, after_resume_new_and_failed_threads_only_set_baselines)
{
    thread_harness test;
    test.connect_threads();
    EXPECT_CALL(*test.service, read_threads)
        .WillOnce(Return(rows_t{ row(k_first_tid, 1, 1) }))
        .WillOnce(Return(rows_t{ row(k_first_tid, 1, 0, row_status::read_failed),
                                 row(k_second_tid, 2, k_low) }))
        .WillOnce(
            Return(rows_t{ row(k_first_tid, 1, k_low), row(k_second_tid, 2, k_high) }))
        .WillOnce(Return(
            rows_t{ row(k_first_tid, 1, k_high), row(k_second_tid, 2, k_higher) }));

    test.source.poll(k_tick);
    test.source.pause();
    test.source.resume();
    test.source.poll(k_tick);
    test.source.poll(k_tick);
    test.source.poll(k_tick);

    EXPECT_THAT(test.written(),
                ElementsAre(ElementsAre(1), ElementsAre(k_high - k_low),
                            ElementsAre(k_high - k_low), ElementsAre(k_higher - k_high)));
}

TEST(cpu_hw_counter_test, thread_without_index_waits_one_poll_then_uses_its_tid)
{
    thread_harness test;
    test.indexes.clear();
    test.connect_threads();
    EXPECT_CALL(*test.service, read_threads)
        .WillOnce(Return(rows_t{ row(k_first_tid, 1, k_low) }))
        .WillOnce(Return(rows_t{ row(k_first_tid, 1, k_high) }));

    test.source.poll(k_tick);
    EXPECT_TRUE(test.sink.schemas().empty());
    test.source.poll(k_tick);

    const auto schemas = test.sink.schemas();
    ASSERT_EQ(schemas.size(), 1U);
    EXPECT_EQ(schemas[0].columns.at(0).rocpd_track_name, "PAPI_TOT_INS [tid 100]");
    EXPECT_THAT(test.written(), ElementsAre(ElementsAre(k_high)))
        << "nothing counted while waiting is lost";
}

TEST(cpu_hw_counter_test, index_that_appears_on_the_second_poll_is_used)
{
    thread_harness test;
    test.indexes.clear();
    test.connect_threads();
    EXPECT_CALL(*test.service, read_threads)
        .WillOnce(Return(rows_t{ row(k_first_tid, 1, k_low) }))
        .WillOnce(Return(rows_t{ row(k_first_tid, 1, k_high) }));

    test.source.poll(k_tick);
    test.indexes[k_first_tid] = 1;
    test.source.poll(k_tick);

    EXPECT_EQ(test.sink.schemas().at(0).columns.at(0).rocpd_track_name,
              "PAPI_TOT_INS [1]");
}

TEST(cpu_hw_counter_test, stop_releases_thread_counters_and_forgets_their_totals)
{
    thread_harness test;
    test.connect_threads();
    EXPECT_CALL(*test.service, read_threads)
        .WillOnce(Return(rows_t{ row(k_first_tid, 1, k_high) }))
        .WillOnce(Return(rows_t{ row(k_first_tid, 1, k_low) }));
    EXPECT_CALL(*test.service, release_process_counters());
    EXPECT_CALL(*test.service, release_thread_counters());

    test.source.poll(k_tick);
    test.source.stop();
    test.source.poll(k_tick);

    EXPECT_THAT(test.written(), ElementsAre(ElementsAre(k_high), ElementsAre(k_low)));
}

TEST(cpu_hw_counter_test, thread_read_failure_disables_thread_polling)
{
    thread_harness test;
    test.connect_threads();
    EXPECT_CALL(*test.service, read_threads)
        .WillOnce(Throw(std::runtime_error{ "PAPI_read failed" }));

    test.source.poll(k_tick);
    test.source.poll(k_tick);

    EXPECT_TRUE(test.sink.samples().empty());
}
}  // namespace
