// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "backends/papi/types.hpp"
#include "core/collection/source_options.hpp"
#include "core/collection/tests/fake_sink.hpp"
#include "library/pmc/pollers/cpu_hw_counter.hpp"
#include "rocprofiler-systems/categories.h"
#include "services/papi_counter/types.hpp"

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <sys/types.h>

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <vector>

namespace
{
using rocprofsys::backends::papi::event_info;
using rocprofsys::backends::papi::value_kind;
using rocprofsys::collection::testing::fake_sink;
using rocprofsys::services::papi_counter::row_status;
using rocprofsys::services::papi_counter::thread_row;
using ::testing::DoAll;
using ::testing::ElementsAre;
using ::testing::InSequence;
using ::testing::Return;
using ::testing::ReturnRef;
using ::testing::SetArgReferee;
using ::testing::StrictMock;
using ::testing::Throw;

struct mock_service
{
    MOCK_METHOD(const std::vector<event_info>&, events, (), (const));
    MOCK_METHOD(const std::vector<event_info>&, process_events, (), (const));
    MOCK_METHOD(bool, read, (std::vector<thread_row>&) );
    MOCK_METHOD(void, start, ());
    MOCK_METHOD(void, stop, (), (noexcept));
    MOCK_METHOD(void, pause, (), (noexcept));
    MOCK_METHOD(void, resume, (), (noexcept));
    MOCK_METHOD(bool, read_process, (std::vector<long long>&) );
    MOCK_METHOD(void, release_process_counters, (), (noexcept));
};

constexpr long long     k_received_bytes = 42;
constexpr long long     k_temperature    = 7;
constexpr std::uint64_t k_first_tick     = 10;
constexpr std::uint64_t k_second_tick    = 20;
constexpr pid_t         k_first_tid      = 100;
constexpr pid_t         k_second_tid     = 200;

/** A source of two process events on a strict mock service and a fake sink. */
struct harness
{
    using source_t = rocprofsys::pmc::pollers::cpu_hw_counter<StrictMock<mock_service>>;

    void connect()
    {
        expect_events();
        ASSERT_TRUE(source.connect(sink));
    }

    void expect_events()
    {
        EXPECT_CALL(*service, events()).WillOnce(ReturnRef(thread_events));
        EXPECT_CALL(*service, process_events()).WillOnce(ReturnRef(events));
    }

    std::vector<event_info> thread_events;

    std::vector<event_info>                   events{ { .name  = "net:::lo:rx:byte",
                                                        .title = "received bytes" },
                                                      { .name        = "sensor:::temp",
                                                        .title       = "temp",
                                                        .description = "temperature",
                                                        .value = value_kind::gauge } };
    std::shared_ptr<StrictMock<mock_service>> service =
        std::make_shared<StrictMock<mock_service>>();
    fake_sink sink;
    source_t  source{ service, rocprofsys::collection::source_options{} };
};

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

TEST(cpu_hw_counter_test, connect_without_process_events_returns_false)
{
    harness test;
    test.events.clear();
    test.expect_events();

    EXPECT_FALSE(test.source.connect(test.sink));
    EXPECT_TRUE(test.sink.schemas().empty());
}

TEST(cpu_hw_counter_test, poll_writes_the_counts)
{
    harness test;
    test.connect();
    EXPECT_CALL(*test.service, read_process)
        .WillOnce(DoAll(
            SetArgReferee<0>(std::vector<long long>{ k_received_bytes, k_temperature }),
            Return(true)))
        .WillOnce(Return(false));

    test.source.poll(k_first_tick);
    test.source.poll(k_second_tick);

    const auto samples = test.sink.samples();
    ASSERT_EQ(samples.size(), 1U);
    EXPECT_EQ(samples[0].timestamp, k_first_tick);
    EXPECT_THAT(samples[0].values, ElementsAre(k_received_bytes, k_temperature));
}

TEST(cpu_hw_counter_test, read_failure_disables_the_source)
{
    harness test;
    test.connect();
    EXPECT_CALL(*test.service, read_process)
        .WillOnce(Throw(std::runtime_error{ "PAPI_read failed" }));

    test.source.poll(k_first_tick);
    test.source.poll(k_second_tick);

    EXPECT_TRUE(test.sink.samples().empty());
}

/** A connected source of one thread event and no process events. */
struct thread_harness : harness
{
    void connect_threads()
    {
        events.clear();
        thread_events = { { .name = "PAPI_TOT_INS", .title = "instructions" } };
        connect();
    }
};

TEST(cpu_hw_counter_test, each_thread_gets_its_own_tracks)
{
    thread_harness test;
    test.connect_threads();
    EXPECT_TRUE(test.sink.schemas().empty());
    EXPECT_CALL(*test.service, read)
        .WillOnce(DoAll(
            SetArgReferee<0>(std::vector<thread_row>{
                { .tid = k_first_tid, .incarnation = 1, .values = { k_received_bytes } },
                { .tid = k_second_tid, .incarnation = 2, .values = { k_temperature } } }),
            Return(true)));

    test.source.poll(k_first_tick);

    const auto schemas = test.sink.schemas();
    ASSERT_EQ(schemas.size(), 2U);
    EXPECT_EQ(schemas[0].event_category, "thread_hardware_counter");
    const auto& column = schemas[0].columns.at(0);
    EXPECT_EQ(column.pmc_name, "PAPI_TOT_INS");
    EXPECT_EQ(column.perfetto_track_name, "Thread PAPI_TOT_INS [100] (S)");
    EXPECT_EQ(column.rocpd_track_name, "PAPI_TOT_INS [100]");
    EXPECT_EQ(column.category_id, ROCPROFSYS_CATEGORY_THREAD_HARDWARE_COUNTER);
    EXPECT_EQ(schemas[1].columns.at(0).rocpd_track_name, "PAPI_TOT_INS [200]");
    const auto samples = test.sink.samples();
    ASSERT_EQ(samples.size(), 2U);
    EXPECT_THAT(samples[0].values, ElementsAre(k_received_bytes));
    EXPECT_THAT(samples[1].values, ElementsAre(k_temperature));
}

TEST(cpu_hw_counter_test, reused_tid_gets_new_tracks)
{
    thread_harness test;
    test.connect_threads();
    EXPECT_CALL(*test.service, read)
        .WillOnce(DoAll(SetArgReferee<0>(std::vector<thread_row>{
                            { .tid = k_first_tid, .incarnation = 1 } }),
                        Return(true)))
        .WillOnce(DoAll(SetArgReferee<0>(std::vector<thread_row>{
                            { .tid = k_first_tid, .incarnation = 2 } }),
                        Return(true)));

    test.source.poll(k_first_tick);
    test.source.poll(k_second_tick);

    const auto schemas = test.sink.schemas();
    ASSERT_EQ(schemas.size(), 2U);
    EXPECT_EQ(schemas[1].columns.at(0).rocpd_track_name, "PAPI_TOT_INS [100 #2]");
    EXPECT_EQ(test.sink.samples_of(1).size(), 1U);
}

TEST(cpu_hw_counter_test, rows_that_are_not_ok_write_nothing)
{
    thread_harness test;
    test.connect_threads();
    EXPECT_CALL(*test.service, read)
        .WillOnce(DoAll(SetArgReferee<0>(std::vector<thread_row>{
                            { .tid         = k_first_tid,
                              .incarnation = 1,
                              .status      = row_status::read_failed },
                            { .tid         = k_second_tid,
                              .incarnation = 2,
                              .status      = row_status::not_counted } }),
                        Return(true)))
        .WillOnce(Return(false));

    test.source.poll(k_first_tick);
    test.source.poll(k_second_tick);

    EXPECT_TRUE(test.sink.schemas().empty());
    EXPECT_TRUE(test.sink.samples().empty());
}

TEST(cpu_hw_counter_test, thread_read_failure_disables_thread_polling)
{
    thread_harness test;
    test.connect_threads();
    EXPECT_CALL(*test.service, read)
        .WillOnce(Throw(std::runtime_error{ "PAPI_read failed" }));

    test.source.poll(k_first_tick);
    test.source.poll(k_second_tick);

    EXPECT_TRUE(test.sink.samples().empty());
}

TEST(cpu_hw_counter_test, pause_resume_and_stop_are_forwarded)
{
    harness          test;
    const InSequence sequence;
    EXPECT_CALL(*test.service, pause());
    EXPECT_CALL(*test.service, resume());
    EXPECT_CALL(*test.service, stop());
    EXPECT_CALL(*test.service, release_process_counters());

    test.source.pause();
    test.source.resume();
    test.source.stop();
}
}  // namespace
