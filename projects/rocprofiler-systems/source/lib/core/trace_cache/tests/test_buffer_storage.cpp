// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "core/trace_cache/buffer_storage.hpp"
#include "core/trace_cache/cacheable.hpp"
#include "mocked_types.hpp"
#include <cstdint>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cstring>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <vector>

namespace
{

template <typename T>
void
verify_buffer_contains(const T& sample, const std::uint8_t* buffer, size_t& buffer_pos)
{
    auto const type_id =
        *reinterpret_cast<const test_type_identifier_t*>(buffer + buffer_pos);
    EXPECT_EQ(type_id, T::type_identifier);
    buffer_pos += sizeof(test_type_identifier_t);

    auto const size = *reinterpret_cast<const size_t*>(buffer + buffer_pos);
    EXPECT_EQ(size, rocprofsys::trace_cache::get_size(sample));
    buffer_pos += sizeof(size_t);

    std::uint8_t* deserialize_ptr = const_cast<std::uint8_t*>(buffer + buffer_pos);
    auto const    deserialized = rocprofsys::trace_cache::deserialize<T>(deserialize_ptr);
    EXPECT_EQ(deserialized, sample);
    buffer_pos += size;
}

// Counts the records of one type in a flushed stream. Returns -1 when the
// stream is not a sequence of whole records.
template <typename T>
int
count_records(const std::string& buffer_data)
{
    constexpr size_t k_frame_size = sizeof(test_type_identifier_t) + sizeof(size_t);

    int    record_count = 0;
    size_t buffer_pos   = 0;
    while(buffer_pos < buffer_data.size())
    {
        if(buffer_data.size() - buffer_pos < k_frame_size)
        {
            return -1;
        }
        test_type_identifier_t type_id{};
        std::memcpy(&type_id, buffer_data.data() + buffer_pos, sizeof(type_id));
        buffer_pos += sizeof(type_id);

        size_t size = 0;
        std::memcpy(&size, buffer_data.data() + buffer_pos, sizeof(size));
        buffer_pos += sizeof(size);

        if(size > buffer_data.size() - buffer_pos)
        {
            return -1;
        }
        buffer_pos += size;

        if(type_id == T::type_identifier)
        {
            ++record_count;
        }
    }
    return record_count;
}

struct mock_worker_t
{
    explicit mock_worker_t(rocprofsys::trace_cache::worker_function_t worker_function,
                           rocprofsys::trace_cache::worker_synchronization_ptr_t sync,
                           std::string                                           filepath)

    : m_worker_function(std::move(worker_function))
    , m_sync(std::move(sync))
    , m_filepath(std::move(filepath))
    {}

    MOCK_METHOD(void, start, (const pid_t&) );
    MOCK_METHOD(void, stop, (const pid_t&) );

    void execute_flush(bool force = false)
    {
        m_worker_function(m_output_string_stream, force);
    }

    std::ostringstream m_output_string_stream;

    rocprofsys::trace_cache::worker_function_t            m_worker_function;
    rocprofsys::trace_cache::worker_synchronization_ptr_t m_sync;
    std::string                                           m_filepath;
};

std::shared_ptr<mock_worker_t> g_mock_worker;

struct mock_worker_factory_t
{
    using worker_t = mock_worker_t;

    mock_worker_factory_t()                                   = delete;
    mock_worker_factory_t(mock_worker_factory_t&)             = delete;
    mock_worker_factory_t& operator=(mock_worker_factory_t&)  = delete;
    mock_worker_factory_t(mock_worker_factory_t&&)            = delete;
    mock_worker_factory_t& operator=(mock_worker_factory_t&&) = delete;

    static std::shared_ptr<worker_t> get_worker(
        rocprofsys::trace_cache::worker_function_t worker_function,
        const rocprofsys::trace_cache::worker_synchronization_ptr_t&
                    worker_synchronization_ptr,
        std::string filepath)
    {
        g_mock_worker = std::make_shared<worker_t>(
            worker_function, worker_synchronization_ptr, std::move(filepath));
        return g_mock_worker;
    }
};

struct mock_scoped_guard_t
{};

struct gmock_thread_state_policy_t
{
    MOCK_METHOD(mock_scoped_guard_t, scoped, (rocprofsys::state::thread::State));
};

std::unique_ptr<::testing::StrictMock<gmock_thread_state_policy_t>>
    g_mock_thread_state_policy;

struct mock_thread_state_policy_t
{
    using State = rocprofsys::state::thread::State;

    static constexpr rocprofsys::state::thread::State Internal =
        rocprofsys::state::thread::Internal;

    static mock_scoped_guard_t scoped(rocprofsys::state::thread::State state_to_set)
    {
        return g_mock_thread_state_policy->scoped(state_to_set);
    }
};

}  // namespace

class buffer_storage_test : public ::testing::Test
{
protected:
    void SetUp() override
    {
        test_file_path = "test_cache_" + std::to_string(test_counter++) + ".bin";
        std::remove(test_file_path.c_str());  // Be sure that file is created by test case
    }

    void TearDown() override
    {
        std::remove(test_file_path.c_str());
        g_mock_worker.reset();
        g_mock_thread_state_policy.reset();
    }

    std::string             test_file_path;
    static std::atomic<int> test_counter;

    void SetUpStartStopOnCall()
    {
        ON_CALL(*g_mock_worker, start).WillByDefault([] {
            g_mock_worker->m_sync->is_running = true;
        });

        ON_CALL(*g_mock_worker, stop).WillByDefault([] {
            g_mock_worker->m_sync->is_running = false;
        });
    }
};

std::atomic<int> buffer_storage_test::test_counter{ 0 };

TEST_F(buffer_storage_test, multiple_start)
{
    rocprofsys::trace_cache::buffer_storage<mock_worker_factory_t, test_type_identifier_t>
        storage(test_file_path);
    EXPECT_CALL(*g_mock_worker, start).Times(1).WillOnce([] {
        g_mock_worker->m_sync->is_running = true;
    });
    EXPECT_CALL(*g_mock_worker, stop).Times(1);

    EXPECT_NO_THROW(storage.start());
    EXPECT_NO_THROW(storage.start());
    EXPECT_EQ(test_file_path, g_mock_worker->m_filepath);
}

TEST_F(buffer_storage_test, start_stop)
{
    rocprofsys::trace_cache::buffer_storage<mock_worker_factory_t, test_type_identifier_t>
        storage(test_file_path);

    EXPECT_CALL(*g_mock_worker, start).Times(1).WillOnce([] {
        g_mock_worker->m_sync->is_running = true;
    });
    EXPECT_CALL(*g_mock_worker, stop).Times(1).WillOnce([] {
        g_mock_worker->m_sync->is_running = false;
    });

    storage.start();
    storage.shutdown();
}

TEST_F(buffer_storage_test, try_store_event_sample_throw)
{
    rocprofsys::trace_cache::buffer_storage<mock_worker_factory_t, test_type_identifier_t>
        storage(test_file_path);

    EXPECT_CALL(*g_mock_worker, start).Times(0);
    EXPECT_CALL(*g_mock_worker, stop).Times(0);

    const test_sample_1 sample{ 10, "test string" };
    EXPECT_THROW(storage.store(sample), std::runtime_error);

    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    EXPECT_NO_THROW(storage.shutdown());
}

TEST_F(buffer_storage_test, store_after_shutdown)
{
    rocprofsys::trace_cache::buffer_storage<mock_worker_factory_t, test_type_identifier_t>
        storage(test_file_path);
    SetUpStartStopOnCall();

    EXPECT_CALL(*g_mock_worker, start).Times(1);
    EXPECT_CALL(*g_mock_worker, stop).Times(1);

    storage.start();
    const test_sample_1 before_shutdown(1, "before");
    EXPECT_NO_THROW(storage.store(before_shutdown));

    EXPECT_NO_THROW(storage.shutdown());

    const test_sample_1 after_shutdown(2, "after");
    EXPECT_THROW(storage.store(after_shutdown), std::runtime_error);
}

TEST_F(buffer_storage_test, store_event_samples)
{
    rocprofsys::trace_cache::buffer_storage<mock_worker_factory_t, test_type_identifier_t>
        storage(test_file_path);
    SetUpStartStopOnCall();

    EXPECT_CALL(*g_mock_worker, start).Times(1);
    EXPECT_CALL(*g_mock_worker, stop).Times(1);

    EXPECT_NO_THROW(storage.start());
    const test_sample_1 sample{ 10, "test string" };
    EXPECT_NO_THROW(storage.store(sample));

    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    EXPECT_NO_THROW(storage.shutdown());
}

TEST_F(buffer_storage_test, store_sets_thread_state_to_internal)
{
    g_mock_thread_state_policy =
        std::make_unique<::testing::StrictMock<gmock_thread_state_policy_t>>();

    rocprofsys::trace_cache::buffer_storage<mock_worker_factory_t, test_type_identifier_t,
                                            mock_thread_state_policy_t>
        storage(test_file_path);
    SetUpStartStopOnCall();

    EXPECT_CALL(*g_mock_worker, start).Times(1);
    EXPECT_CALL(*g_mock_worker, stop).Times(1);
    EXPECT_CALL(*g_mock_thread_state_policy,
                scoped(::testing::Eq(rocprofsys::state::thread::Internal)))
        .Times(1)
        .WillOnce(::testing::Return(mock_scoped_guard_t{}));

    storage.start();
    const test_sample_1 sample{ 10, "test string" };
    EXPECT_NO_THROW(storage.store(sample));

    EXPECT_NO_THROW(storage.shutdown());
}

TEST_F(buffer_storage_test, immediately_flush)
{
    rocprofsys::trace_cache::buffer_storage<mock_worker_factory_t, test_type_identifier_t>
        storage(test_file_path);
    SetUpStartStopOnCall();
    EXPECT_CALL(*g_mock_worker, start).Times(1);
    EXPECT_CALL(*g_mock_worker, stop).Times(1);

    EXPECT_NO_THROW(storage.start());
    EXPECT_NO_THROW(g_mock_worker->execute_flush(true));
    EXPECT_NO_THROW(storage.shutdown());
}

TEST_F(buffer_storage_test, flush_below_threshold)
{
    rocprofsys::trace_cache::buffer_storage<mock_worker_factory_t, test_type_identifier_t>
        storage(test_file_path);
    SetUpStartStopOnCall();
    EXPECT_CALL(*g_mock_worker, start).Times(1);
    EXPECT_CALL(*g_mock_worker, stop).Times(1);

    EXPECT_NO_THROW(storage.start());

    const test_sample_1 sample{ 10, "test string" };
    EXPECT_NO_THROW(storage.store(sample));

    EXPECT_NO_THROW(g_mock_worker->execute_flush());
    EXPECT_EQ(g_mock_worker->m_output_string_stream.str().size(), 0);
    EXPECT_NO_THROW(storage.shutdown());
}

TEST_F(buffer_storage_test, MixedSampleTypes)
{
    rocprofsys::trace_cache::buffer_storage<mock_worker_factory_t, test_type_identifier_t>
        storage(test_file_path);
    SetUpStartStopOnCall();
    EXPECT_CALL(*g_mock_worker, start).Times(1);
    EXPECT_CALL(*g_mock_worker, stop).Times(1);

    storage.start();
    const test_sample_1 sample1(42, "event_data");
    const test_sample_2 sample2(3.14159, 1001);
    const test_sample_3 sample3({ 0xAA, 0xBB, 0xCC, 0xDD });

    // Empty samples
    const test_sample_3 sample4;
    const test_sample_1 sample5;

    EXPECT_NO_THROW(storage.store(sample1));
    EXPECT_NO_THROW(storage.store(sample2));
    EXPECT_NO_THROW(storage.store(sample3));
    EXPECT_NO_THROW(storage.store(sample1));
    EXPECT_NO_THROW(storage.store(sample4));
    EXPECT_NO_THROW(storage.store(sample5));

    g_mock_worker->execute_flush(true);

    EXPECT_NO_THROW(storage.shutdown());

    std::string buffer_data = g_mock_worker->m_output_string_stream.str();
    ASSERT_FALSE(buffer_data.empty());

    const std::uint8_t* buffer =
        reinterpret_cast<const std::uint8_t*>(buffer_data.data());
    size_t buffer_pos = 0;

    verify_buffer_contains(sample1, buffer, buffer_pos);
    verify_buffer_contains(sample2, buffer, buffer_pos);
    verify_buffer_contains(sample3, buffer, buffer_pos);
    verify_buffer_contains(sample1, buffer, buffer_pos);
    verify_buffer_contains(sample4, buffer, buffer_pos);
    verify_buffer_contains(sample5, buffer, buffer_pos);

    EXPECT_EQ(buffer_pos, buffer_data.size());
}

TEST_F(buffer_storage_test, mixed_sample_types_with_optional)
{
    rocprofsys::trace_cache::buffer_storage<mock_worker_factory_t, test_type_identifier_t>
        storage(test_file_path);
    SetUpStartStopOnCall();
    EXPECT_CALL(*g_mock_worker, start).Times(1);
    EXPECT_CALL(*g_mock_worker, stop).Times(1);

    storage.start();
    const test_sample_1 sample1(42, "event_data");
    const test_sample_5 sample5_with_value(std::optional<std::uint32_t>{ 99 });
    const test_sample_5 sample5_nullopt(std::nullopt);
    const test_sample_2 sample2(2.71828, 1002);

    EXPECT_NO_THROW(storage.store(sample1));
    EXPECT_NO_THROW(storage.store(sample5_with_value));
    EXPECT_NO_THROW(storage.store(sample5_nullopt));
    EXPECT_NO_THROW(storage.store(sample2));

    g_mock_worker->execute_flush(true);

    EXPECT_NO_THROW(storage.shutdown());

    std::string buffer_data = g_mock_worker->m_output_string_stream.str();
    ASSERT_FALSE(buffer_data.empty());

    const std::uint8_t* buffer =
        reinterpret_cast<const std::uint8_t*>(buffer_data.data());
    size_t buffer_pos = 0;

    verify_buffer_contains(sample1, buffer, buffer_pos);
    verify_buffer_contains(sample5_with_value, buffer, buffer_pos);
    verify_buffer_contains(sample5_nullopt, buffer, buffer_pos);
    verify_buffer_contains(sample2, buffer, buffer_pos);

    EXPECT_EQ(buffer_pos, buffer_data.size());
}

TEST_F(buffer_storage_test, large_payload_handling)
{
    rocprofsys::trace_cache::buffer_storage<mock_worker_factory_t, test_type_identifier_t>
        storage(test_file_path);
    SetUpStartStopOnCall();
    EXPECT_CALL(*g_mock_worker, start).Times(1);
    EXPECT_CALL(*g_mock_worker, stop).Times(1);

    storage.start();
    const std::vector<std::uint8_t> large_payload(5000, 0xFF);
    const test_sample_3             large_sample(large_payload);

    EXPECT_NO_THROW(storage.store(large_sample));

    for(int i = 0; i < 10; ++i)
    {
        const std::vector<std::uint8_t> payload(1000 + i * 100,
                                                static_cast<std::uint8_t>(i));
        const test_sample_3             sample(payload);
        EXPECT_NO_THROW(storage.store(sample));
    }

    for(int i = 0; i < 5; ++i)
    {
        const std::string   large_string(1000 + i * 200, 'A' + (i % 26));
        const test_sample_1 large_text_sample(i * 1000, large_string);
        EXPECT_NO_THROW(storage.store(large_text_sample));
    }

    EXPECT_NO_THROW(storage.shutdown());
}

TEST_F(buffer_storage_test, concurrent_mixed_type_store)
{
    rocprofsys::trace_cache::buffer_storage<mock_worker_factory_t, test_type_identifier_t>
        storage(test_file_path);
    SetUpStartStopOnCall();
    EXPECT_CALL(*g_mock_worker, start).Times(1);
    EXPECT_CALL(*g_mock_worker, stop).Times(1);

    storage.start();

    const int                num_threads      = 4;
    const int                items_per_thread = 10;
    std::vector<std::thread> threads;

    threads.reserve(num_threads);
    for(int t = 0; t < num_threads; ++t)
    {
        threads.emplace_back([&, t]() {
            for(int i = 0; i < items_per_thread; ++i)
            {
                switch(t % 3)
                {
                    case 0:
                        EXPECT_NO_THROW(
                            storage.store(test_sample_1(t * 100 + i, "data")));
                        break;
                    case 1:
                        EXPECT_NO_THROW(storage.store(test_sample_2(t * 2.5 + i, t + i)));
                        break;
                    case 2:
                        EXPECT_NO_THROW(storage.store(
                            test_sample_3(std::vector<std::uint8_t>(10, t))));
                        break;
                }
            }
        });
    }

    for(auto& thread : threads)
    {
        thread.join();
    }

    g_mock_worker->execute_flush(true);
    EXPECT_NO_THROW(storage.shutdown());

    std::string buffer_data = g_mock_worker->m_output_string_stream.str();
    EXPECT_FALSE(buffer_data.empty());

    size_t actual_samples = 0;
    size_t buffer_pos     = 0;

    while(buffer_pos < buffer_data.size())
    {
        auto const type_id = *reinterpret_cast<const test_type_identifier_t*>(
            buffer_data.data() + buffer_pos);
        buffer_pos += sizeof(test_type_identifier_t);

        auto const size =
            *reinterpret_cast<const size_t*>(buffer_data.data() + buffer_pos);
        buffer_pos += sizeof(size_t) + size;

        if(type_id != test_type_identifier_t::fragmented_space)
        {
            actual_samples++;
        }
    }

    EXPECT_EQ(actual_samples, num_threads * items_per_thread);
}

TEST_F(buffer_storage_test, repeated_fragmentation)
{
    rocprofsys::trace_cache::buffer_storage<mock_worker_factory_t, test_type_identifier_t>
        storage(test_file_path);
    SetUpStartStopOnCall();
    EXPECT_CALL(*g_mock_worker, start).Times(1);
    EXPECT_CALL(*g_mock_worker, stop).Times(1);

    storage.start();

    const size_t fragment_trigger_size = rocprofsys::trace_cache::k_buffer_size / 5;
    const std::vector<std::uint8_t> fragment_payload(fragment_trigger_size, 0xDD);
    const int                       cycle_count = 3;
    const int                       iter_count  = 2;

    for(int cycle = 0; cycle < cycle_count; ++cycle)
    {
        for(int i = 0; i < iter_count; ++i)
        {
            const test_sample_3 sample(fragment_payload);
            EXPECT_NO_THROW(storage.store(sample));
        }

        const test_sample_1 small_sample(cycle, "cycle_" + std::to_string(cycle));
        EXPECT_NO_THROW(storage.store(small_sample));

        g_mock_worker->execute_flush(true);
    }

    EXPECT_NO_THROW(storage.shutdown());

    std::string         buffer_data = g_mock_worker->m_output_string_stream.str();
    const std::uint8_t* buffer =
        reinterpret_cast<const std::uint8_t*>(buffer_data.data());
    size_t buffer_pos             = 0;
    size_t fragmented_space_count = 0;
    size_t sample1_count          = 0;
    size_t sample3_count          = 0;

    while(buffer_pos < buffer_data.size())
    {
        auto const type_id =
            *reinterpret_cast<const test_type_identifier_t*>(buffer + buffer_pos);
        buffer_pos += sizeof(test_type_identifier_t);

        auto const size = *reinterpret_cast<const size_t*>(buffer + buffer_pos);
        buffer_pos += sizeof(size_t) + size;

        switch(type_id)
        {
            case test_type_identifier_t::sample_type_1: sample1_count++; break;
            case test_type_identifier_t::sample_type_3: sample3_count++; break;
            case test_type_identifier_t::fragmented_space:
                fragmented_space_count++;
                break;
            case test_type_identifier_t::sample_type_2:
                FAIL() << "Unexpected sample type";
                break;
        }
    }

    EXPECT_EQ(sample1_count, cycle_count);
    EXPECT_EQ(sample3_count, cycle_count * iter_count);
    EXPECT_GT(fragmented_space_count, 0);
}

TEST_F(buffer_storage_test, record_larger_than_buffer_is_dropped)
{
    rocprofsys::trace_cache::buffer_storage<mock_worker_factory_t, test_type_identifier_t>
        storage(test_file_path);
    SetUpStartStopOnCall();
    EXPECT_CALL(*g_mock_worker, start).Times(1);
    EXPECT_CALL(*g_mock_worker, stop).Times(1);

    storage.start();

    const size_t oversize = rocprofsys::trace_cache::k_buffer_size +
                            rocprofsys::trace_cache::k_buffer_size / 4;
    const test_sample_3 oversized_sample(std::vector<std::uint8_t>(oversize, 0xEE));
    const test_sample_1 small_sample(7, "after oversize");

    EXPECT_NO_THROW(storage.store(oversized_sample));
    EXPECT_NO_THROW(storage.store(small_sample));

    g_mock_worker->execute_flush(true);
    EXPECT_NO_THROW(storage.shutdown());

    const std::string buffer_data = g_mock_worker->m_output_string_stream.str();
    EXPECT_EQ(count_records<test_sample_3>(buffer_data), 0);

    const std::uint8_t* buffer =
        reinterpret_cast<const std::uint8_t*>(buffer_data.data());
    size_t buffer_pos = 0;
    verify_buffer_contains(small_sample, buffer, buffer_pos);
    EXPECT_EQ(buffer_pos, buffer_data.size());
}

TEST_F(buffer_storage_test, full_buffer_drops_new_record_and_keeps_stored_ones)
{
    rocprofsys::trace_cache::buffer_storage<mock_worker_factory_t, test_type_identifier_t>
        storage(test_file_path);
    SetUpStartStopOnCall();
    EXPECT_CALL(*g_mock_worker, start).Times(1);
    EXPECT_CALL(*g_mock_worker, stop).Times(1);

    storage.start();

    // Three records fill the buffer; nothing flushes, so the fourth has no room.
    const size_t        payload_size  = rocprofsys::trace_cache::k_buffer_size / 10 * 3;
    const int           fitting_count = 3;
    const test_sample_3 sample(std::vector<std::uint8_t>(payload_size, 0xAB));

    for(int i = 0; i < fitting_count; ++i)
    {
        EXPECT_NO_THROW(storage.store(sample));
    }
    EXPECT_NO_THROW(storage.store(sample));

    g_mock_worker->execute_flush(true);
    const std::string first_flush = g_mock_worker->m_output_string_stream.str();
    EXPECT_EQ(count_records<test_sample_3>(first_flush), fitting_count);

    // The flush freed the buffer, so the storage takes records again.
    EXPECT_NO_THROW(storage.store(sample));
    g_mock_worker->execute_flush(true);
    EXPECT_NO_THROW(storage.shutdown());

    const std::string buffer_data = g_mock_worker->m_output_string_stream.str();
    EXPECT_EQ(count_records<test_sample_3>(buffer_data), fitting_count + 1);
}

TEST_F(buffer_storage_test, writer_waits_for_flush_when_buffer_is_full)
{
    rocprofsys::trace_cache::buffer_storage<mock_worker_factory_t, test_type_identifier_t>
        storage(test_file_path);
    SetUpStartStopOnCall();
    EXPECT_CALL(*g_mock_worker, start).Times(1);
    EXPECT_CALL(*g_mock_worker, stop).Times(1);

    storage.start();

    const size_t        payload_size  = rocprofsys::trace_cache::k_buffer_size / 10 * 3;
    const int           fitting_count = 3;
    const int           record_count  = 5;
    const test_sample_3 sample(std::vector<std::uint8_t>(payload_size, 0xCD));

    std::atomic<int>  stored_count{ 0 };
    std::atomic<bool> writer_done{ false };
    std::thread       writer([&]() {
        for(int i = 0; i < record_count; ++i)
        {
            EXPECT_NO_THROW(storage.store(sample));
            ++stored_count;
        }
        writer_done = true;
    });

    // Let the writer fill the buffer and run into the full buffer before the
    // first flush, like a writer that is faster than the flush thread.
    while(stored_count < fitting_count)
    {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(50));

    while(!writer_done)
    {
        g_mock_worker->execute_flush();
        std::this_thread::sleep_for(rocprofsys::trace_cache::k_cache_file_flush_timeout);
    }
    writer.join();

    g_mock_worker->execute_flush(true);
    EXPECT_NO_THROW(storage.shutdown());

    const std::string buffer_data = g_mock_worker->m_output_string_stream.str();
    EXPECT_EQ(count_records<test_sample_3>(buffer_data), record_count);
}
