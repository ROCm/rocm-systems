// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "core/state.hpp"
#include "core/trace_cache/archive.hpp"
#include "core/trace_cache/buffer_storage.hpp"
#include "core/trace_cache/cacheable.hpp"
#include "core/trace_cache/record_header.hpp"
#include "mocked_types.hpp"
#include <cstdint>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <future>
#include <ios>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <ostream>
#include <semaphore>
#include <sstream>
#include <stdexcept>
#include <streambuf>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#include <sys/types.h>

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

template <typename T>
size_t
stored_size(const T& sample)
{
    return rocprofsys::trace_cache::k_header_size<test_type_identifier_t> +
           rocprofsys::trace_cache::get_size(sample);
}

std::map<test_type_identifier_t, size_t>
count_records_by_type(const std::string& stream)
{
    std::map<test_type_identifier_t, size_t> counts;
    size_t                                   stream_pos = 0;
    while(stream_pos < stream.size())
    {
        auto type_id = test_type_identifier_t::fragmented_space;
        std::memcpy(&type_id, stream.data() + stream_pos, sizeof(type_id));
        stream_pos += sizeof(type_id);

        size_t size = 0;
        std::memcpy(&size, stream.data() + stream_pos, sizeof(size));
        stream_pos += sizeof(size) + size;

        ++counts[type_id];
    }
    return counts;
}

// Does not count the padding that the ring writes when it wraps.
size_t
count_records(const std::string& stream)
{
    auto counts = count_records_by_type(stream);
    counts.erase(test_type_identifier_t::fragmented_space);
    return std::accumulate(
        counts.begin(), counts.end(), size_t{ 0 },
        [](size_t total, const auto& entry) { return total + entry.second; });
}

template <typename... Samples>
void
expect_stream_holds(const std::string& stream, const Samples&... samples)
{
    ASSERT_EQ(stream.size(), (stored_size(samples) + ...));

    // The cache file is raw bytes, so the stream is read back as such.
    const auto* buffer     = reinterpret_cast<const std::uint8_t*>(stream.data());
    size_t      buffer_pos = 0;
    (verify_buffer_contains(samples, buffer, buffer_pos), ...);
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
        m_test_file_path = "test_cache_" + std::to_string(test_counter++) + ".bin";
        std::remove(
            m_test_file_path.c_str());  // Be sure that file is created by test case
    }

    void TearDown() override
    {
        std::remove(m_test_file_path.c_str());
        g_mock_worker.reset();
        g_mock_thread_state_policy.reset();
    }

    std::string             m_test_file_path;
    static std::atomic<int> test_counter;

    void set_up_start_stop_on_call()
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

namespace
{
constexpr auto k_short_sleep = std::chrono::milliseconds{ 10 };
}  // namespace

TEST_F(buffer_storage_test, multiple_start)
{
    rocprofsys::trace_cache::buffer_storage<mock_worker_factory_t, test_type_identifier_t>
        storage(m_test_file_path);
    EXPECT_CALL(*g_mock_worker, start).Times(1).WillOnce([] {
        g_mock_worker->m_sync->is_running = true;
    });
    EXPECT_CALL(*g_mock_worker, stop).Times(1);

    storage.start();
    storage.start();
    EXPECT_EQ(m_test_file_path, g_mock_worker->m_filepath);
}

TEST_F(buffer_storage_test, start_stop)
{
    rocprofsys::trace_cache::buffer_storage<mock_worker_factory_t, test_type_identifier_t>
        storage(m_test_file_path);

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
        storage(m_test_file_path);

    EXPECT_CALL(*g_mock_worker, start).Times(0);
    EXPECT_CALL(*g_mock_worker, stop).Times(0);

    const test_sample_1 sample{ 10, "test string" };
    EXPECT_THROW(storage.store(sample), std::runtime_error);

    std::this_thread::sleep_for(k_short_sleep);
    storage.shutdown();
}

TEST_F(buffer_storage_test, store_after_shutdown)
{
    rocprofsys::trace_cache::buffer_storage<mock_worker_factory_t, test_type_identifier_t>
        storage(m_test_file_path);
    set_up_start_stop_on_call();

    EXPECT_CALL(*g_mock_worker, start).Times(1);
    EXPECT_CALL(*g_mock_worker, stop).Times(1);

    storage.start();
    const test_sample_1 before_shutdown(1, "before");
    storage.store(before_shutdown);

    storage.shutdown();

    const test_sample_1 after_shutdown(2, "after");
    EXPECT_THROW(storage.store(after_shutdown), std::runtime_error);
}

TEST_F(buffer_storage_test, store_event_samples)
{
    rocprofsys::trace_cache::buffer_storage<mock_worker_factory_t, test_type_identifier_t>
        storage(m_test_file_path);
    set_up_start_stop_on_call();

    EXPECT_CALL(*g_mock_worker, start).Times(1);
    EXPECT_CALL(*g_mock_worker, stop).Times(1);

    storage.start();
    const test_sample_1 sample{ 10, "test string" };
    storage.store(sample);

    std::this_thread::sleep_for(k_short_sleep);
    storage.shutdown();
}

TEST_F(buffer_storage_test, store_sets_thread_state_to_internal)
{
    g_mock_thread_state_policy =
        std::make_unique<::testing::StrictMock<gmock_thread_state_policy_t>>();

    rocprofsys::trace_cache::buffer_storage<mock_worker_factory_t, test_type_identifier_t,
                                            mock_thread_state_policy_t>
        storage(m_test_file_path);
    set_up_start_stop_on_call();

    EXPECT_CALL(*g_mock_worker, start).Times(1);
    EXPECT_CALL(*g_mock_worker, stop).Times(1);
    EXPECT_CALL(*g_mock_thread_state_policy,
                scoped(::testing::Eq(rocprofsys::state::thread::Internal)))
        .Times(1)
        .WillOnce(::testing::Return(mock_scoped_guard_t{}));

    storage.start();
    const test_sample_1 sample{ 10, "test string" };
    storage.store(sample);

    storage.shutdown();
}

TEST_F(buffer_storage_test, immediately_flush)
{
    rocprofsys::trace_cache::buffer_storage<mock_worker_factory_t, test_type_identifier_t>
        storage(m_test_file_path);
    set_up_start_stop_on_call();
    EXPECT_CALL(*g_mock_worker, start).Times(1);
    EXPECT_CALL(*g_mock_worker, stop).Times(1);

    storage.start();
    g_mock_worker->execute_flush(true);
    storage.shutdown();
}

TEST_F(buffer_storage_test, flush_below_threshold)
{
    rocprofsys::trace_cache::buffer_storage<mock_worker_factory_t, test_type_identifier_t>
        storage(m_test_file_path);
    set_up_start_stop_on_call();
    EXPECT_CALL(*g_mock_worker, start).Times(1);
    EXPECT_CALL(*g_mock_worker, stop).Times(1);

    storage.start();

    const test_sample_1 sample{ 10, "test string" };
    storage.store(sample);

    g_mock_worker->execute_flush();
    EXPECT_EQ(g_mock_worker->m_output_string_stream.str().size(), 0);
    storage.shutdown();
}

TEST_F(buffer_storage_test, MixedSampleTypes)
{
    rocprofsys::trace_cache::buffer_storage<mock_worker_factory_t, test_type_identifier_t>
        storage(m_test_file_path);
    set_up_start_stop_on_call();
    EXPECT_CALL(*g_mock_worker, start).Times(1);
    EXPECT_CALL(*g_mock_worker, stop).Times(1);

    storage.start();
    const test_sample_1 sample1(42, "event_data");
    const test_sample_2 sample2(3.14159, 1001);
    const test_sample_3 sample3({ 0xAA, 0xBB, 0xCC, 0xDD });

    // Empty samples
    const test_sample_3 sample4;
    const test_sample_1 sample5;

    storage.store(sample1);
    storage.store(sample2);
    storage.store(sample3);
    storage.store(sample1);
    storage.store(sample4);
    storage.store(sample5);

    g_mock_worker->execute_flush(true);

    storage.shutdown();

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
        storage(m_test_file_path);
    set_up_start_stop_on_call();
    EXPECT_CALL(*g_mock_worker, start).Times(1);
    EXPECT_CALL(*g_mock_worker, stop).Times(1);

    storage.start();
    const test_sample_1 sample1(42, "event_data");
    const test_sample_5 sample5_with_value(std::optional<std::uint32_t>{ 99 });
    const test_sample_5 sample5_nullopt(std::nullopt);
    const test_sample_2 sample2(2.71828, 1002);

    storage.store(sample1);
    storage.store(sample5_with_value);
    storage.store(sample5_nullopt);
    storage.store(sample2);

    g_mock_worker->execute_flush(true);

    storage.shutdown();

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
        storage(m_test_file_path);
    set_up_start_stop_on_call();
    EXPECT_CALL(*g_mock_worker, start).Times(1);
    EXPECT_CALL(*g_mock_worker, stop).Times(1);

    storage.start();
    const std::vector<std::uint8_t> large_payload(5000, 0xFF);
    const test_sample_3             large_sample(large_payload);

    storage.store(large_sample);

    constexpr int k_payload_count = 10;
    constexpr int k_text_count    = 5;
    constexpr int k_base_size     = 1000;
    constexpr int k_payload_step  = 100;
    constexpr int k_text_step     = 200;
    constexpr int k_value_step    = 1000;
    constexpr int k_letter_count  = 26;

    for(int i = 0; i < k_payload_count; ++i)
    {
        const std::vector<std::uint8_t> payload(k_base_size + i * k_payload_step,
                                                static_cast<std::uint8_t>(i));
        const test_sample_3             sample(payload);
        storage.store(sample);
    }

    for(int i = 0; i < k_text_count; ++i)
    {
        const std::string   large_string(k_base_size + i * k_text_step,
                                         static_cast<char>('A' + (i % k_letter_count)));
        const test_sample_1 large_text_sample(i * k_value_step, large_string);
        storage.store(large_text_sample);
    }

    storage.shutdown();
}

namespace
{
// Each thread stores one of three record types, picked by its index.
template <typename Storage>
void
store_mixed_sample(Storage& storage, int thread_index, int item)
{
    constexpr int    k_values_per_thread = 100;
    constexpr double k_data_step         = 2.5;
    constexpr size_t k_payload_size      = 10;

    const int kind = thread_index % 3;
    if(kind == 0)
    {
        storage.store(test_sample_1(thread_index * k_values_per_thread + item, "data"));
        return;
    }
    if(kind == 1)
    {
        storage.store(
            test_sample_2(thread_index * k_data_step + item, thread_index + item));
        return;
    }
    storage.store(test_sample_3(std::vector<std::uint8_t>(
        k_payload_size, static_cast<std::uint8_t>(thread_index))));
}
}  // namespace

TEST_F(buffer_storage_test, concurrent_mixed_type_store)
{
    rocprofsys::trace_cache::buffer_storage<mock_worker_factory_t, test_type_identifier_t>
        storage(m_test_file_path);
    set_up_start_stop_on_call();
    EXPECT_CALL(*g_mock_worker, start).Times(1);
    EXPECT_CALL(*g_mock_worker, stop).Times(1);

    storage.start();

    constexpr int k_thread_count     = 4;
    constexpr int k_items_per_thread = 10;

    const auto store_items = [&](int thread_index) {
        for(int i = 0; i < k_items_per_thread; ++i)
        {
            store_mixed_sample(storage, thread_index, i);
        }
    };

    std::vector<std::jthread> threads;
    threads.reserve(k_thread_count);
    for(int i = 0; i < k_thread_count; ++i)
    {
        threads.emplace_back(store_items, i);
    }

    threads.clear();  // joins the writers

    g_mock_worker->execute_flush(true);
    storage.shutdown();

    const std::string buffer_data = g_mock_worker->m_output_string_stream.str();
    EXPECT_FALSE(buffer_data.empty());

    EXPECT_EQ(count_records(buffer_data), k_thread_count * k_items_per_thread);
}

TEST_F(buffer_storage_test, repeated_fragmentation)
{
    rocprofsys::trace_cache::buffer_storage<mock_worker_factory_t, test_type_identifier_t>
        storage(m_test_file_path);
    set_up_start_stop_on_call();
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
            storage.store(sample);
        }

        const test_sample_1 small_sample(cycle, "cycle_" + std::to_string(cycle));
        storage.store(small_sample);

        g_mock_worker->execute_flush(true);
    }

    storage.shutdown();

    auto counts = count_records_by_type(g_mock_worker->m_output_string_stream.str());

    EXPECT_EQ(counts[test_type_identifier_t::sample_type_1], cycle_count);
    EXPECT_EQ(counts[test_type_identifier_t::sample_type_2], 0);
    EXPECT_EQ(counts[test_type_identifier_t::sample_type_3], cycle_count * iter_count);
    EXPECT_GT(counts[test_type_identifier_t::fragmented_space], 0);
}

namespace
{
// Two such records fit and stay below k_flush_threshold; a third has no room.
constexpr size_t k_two_fit_payload_size = rocprofsys::trace_cache::k_buffer_size / 20 * 7;
constexpr size_t k_two_fit_count        = 2;

constexpr auto k_store_wait = std::chrono::milliseconds{ 200 };
}  // namespace

TEST_F(buffer_storage_test, largest_record_is_stored_and_one_byte_more_is_skipped)
{
    rocprofsys::trace_cache::buffer_storage<mock_worker_factory_t, test_type_identifier_t>
        storage(m_test_file_path);
    set_up_start_stop_on_call();
    EXPECT_CALL(*g_mock_worker, start).Times(1);
    EXPECT_CALL(*g_mock_worker, stop).Times(1);

    storage.start();

    // The ring keeps room for one padding header behind every record.
    const size_t largest_payload_size =
        rocprofsys::trace_cache::k_buffer_size - stored_size(test_sample_3{}) -
        rocprofsys::trace_cache::k_header_size<test_type_identifier_t>;
    const test_sample_3 largest_sample(
        std::vector<std::uint8_t>(largest_payload_size, 0xAA));
    const test_sample_3 too_large_sample(
        std::vector<std::uint8_t>(largest_payload_size + 1, 0xBB));

    storage.store(too_large_sample);
    storage.store(largest_sample);

    g_mock_worker->execute_flush(true);
    storage.shutdown();

    expect_stream_holds(g_mock_worker->m_output_string_stream.str(), largest_sample);
}

TEST_F(buffer_storage_test, store_waiting_for_space_throws_when_storage_stops)
{
    rocprofsys::trace_cache::buffer_storage<mock_worker_factory_t, test_type_identifier_t>
        storage(m_test_file_path);
    set_up_start_stop_on_call();
    EXPECT_CALL(*g_mock_worker, start).Times(1);
    EXPECT_CALL(*g_mock_worker, stop).Times(1);

    storage.start();

    const test_sample_3 sample(std::vector<std::uint8_t>(k_two_fit_payload_size, 0xAB));
    for(size_t i = 0; i < k_two_fit_count; ++i)
    {
        storage.store(sample);
    }

    // The mock worker stops without a flush, so no space ever becomes free.
    auto waiting_store = std::async(std::launch::async, [&]() { storage.store(sample); });
    EXPECT_EQ(waiting_store.wait_for(k_store_wait), std::future_status::timeout);

    storage.shutdown();
    EXPECT_THAT([&]() { waiting_store.get(); }, ::testing::Throws<std::runtime_error>());

    g_mock_worker->execute_flush(true);
    EXPECT_EQ(count_records(g_mock_worker->m_output_string_stream.str()),
              k_two_fit_count);
}

TEST_F(buffer_storage_test, writer_blocked_on_full_buffer_gets_flush_below_threshold)
{
    rocprofsys::trace_cache::buffer_storage<mock_worker_factory_t, test_type_identifier_t>
        storage(m_test_file_path);
    set_up_start_stop_on_call();
    EXPECT_CALL(*g_mock_worker, start).Times(1);
    EXPECT_CALL(*g_mock_worker, stop).Times(1);

    storage.start();

    const size_t        record_count = 5;
    const test_sample_3 sample(std::vector<std::uint8_t>(k_two_fit_payload_size, 0xCD));

    std::atomic<bool> is_writer_done{ false };
    std::thread       writer([&]() {
        for(size_t i = 0; i < record_count; ++i)
        {
            storage.store(sample);
        }
        is_writer_done = true;
    });

    // Below k_flush_threshold, only the blocked writer's request makes these write.
    while(!is_writer_done)
    {
        g_mock_worker->execute_flush();
        std::this_thread::sleep_for(rocprofsys::trace_cache::k_cache_file_flush_timeout);
    }
    writer.join();

    g_mock_worker->execute_flush(true);
    storage.shutdown();

    EXPECT_EQ(count_records(g_mock_worker->m_output_string_stream.str()), record_count);
}

namespace
{
// A slow disk: the first write blocks until release() and reads the bytes only then.
class blocking_streambuf : public std::streambuf
{
public:
    void wait_until_write_started() { m_write_started.acquire(); }
    void release() { m_write_released.release(); }

    [[nodiscard]] const std::string& written() const { return m_written; }

protected:
    std::streamsize xsputn(const char* data, std::streamsize count) override
    {
        if(!m_is_blocking_done)
        {
            m_write_started.release();
            m_write_released.acquire();
            m_is_blocking_done = true;
        }
        m_written.append(data, static_cast<size_t>(count));
        return count;
    }

private:
    std::binary_semaphore m_write_started{ 0 };
    std::binary_semaphore m_write_released{ 0 };
    bool                  m_is_blocking_done = false;
    std::string           m_written;
};
}  // namespace

TEST_F(buffer_storage_test, store_into_free_space_completes_while_flush_is_writing)
{
    rocprofsys::trace_cache::buffer_storage<mock_worker_factory_t, test_type_identifier_t>
        storage(m_test_file_path);
    set_up_start_stop_on_call();
    EXPECT_CALL(*g_mock_worker, start).Times(1);
    EXPECT_CALL(*g_mock_worker, stop).Times(1);

    storage.start();

    const test_sample_1 flushed_sample(1, "being flushed");
    const test_sample_1 concurrent_sample(2, "stored during the flush");
    storage.store(flushed_sample);

    blocking_streambuf slow_disk;
    std::ostream       slow_stream{ &slow_disk };
    std::thread flusher([&]() { g_mock_worker->m_worker_function(slow_stream, true); });
    slow_disk.wait_until_write_started();

    auto concurrent_store =
        std::async(std::launch::async, [&]() { storage.store(concurrent_sample); });
    const auto store_status = concurrent_store.wait_for(k_store_wait);

    slow_disk.release();
    flusher.join();
    concurrent_store.get();
    EXPECT_EQ(store_status, std::future_status::ready);

    g_mock_worker->execute_flush(true);
    storage.shutdown();

    expect_stream_holds(g_mock_worker->m_output_string_stream.str(), concurrent_sample);
}

TEST_F(buffer_storage_test, store_waits_for_slow_flush_and_keeps_every_record)
{
    rocprofsys::trace_cache::buffer_storage<mock_worker_factory_t, test_type_identifier_t>
        storage(m_test_file_path);
    set_up_start_stop_on_call();
    EXPECT_CALL(*g_mock_worker, start).Times(1);
    EXPECT_CALL(*g_mock_worker, stop).Times(1);

    storage.start();

    const test_sample_3 flushed_sample(
        std::vector<std::uint8_t>(k_two_fit_payload_size, 0xAB));
    const test_sample_3 waiting_sample(
        std::vector<std::uint8_t>(k_two_fit_payload_size, 0xCD));
    for(size_t i = 0; i < k_two_fit_count; ++i)
    {
        storage.store(flushed_sample);
    }

    blocking_streambuf slow_disk;
    std::ostream       slow_stream{ &slow_disk };
    std::thread flusher([&]() { g_mock_worker->m_worker_function(slow_stream, true); });
    slow_disk.wait_until_write_started();

    // Fits only into the space that is being written.
    auto waiting_store =
        std::async(std::launch::async, [&]() { storage.store(waiting_sample); });
    const auto store_status = waiting_store.wait_for(k_store_wait);

    slow_disk.release();
    flusher.join();
    waiting_store.get();
    EXPECT_EQ(store_status, std::future_status::timeout);

    expect_stream_holds(slow_disk.written(), flushed_sample, flushed_sample);

    g_mock_worker->execute_flush(true);
    storage.shutdown();
    EXPECT_EQ(count_records(g_mock_worker->m_output_string_stream.str()), 1);
}

namespace
{
struct copy_gate
{
    std::binary_semaphore started{ 0 };
    std::binary_semaphore released{ 0 };
};

// A record whose copy into the buffer blocks until the gate is released.
struct blocking_sample : test_sample_4
{
    blocking_sample() = default;
    blocking_sample(std::uint32_t value, copy_gate* blocked_by)
    : test_sample_4({ value })
    , gate(blocked_by)
    {}

    copy_gate* gate = nullptr;

    template <typename Archive>
    void serialize(Archive& archive)
    {
        if constexpr(std::is_same_v<Archive,
                                    rocprofsys::trace_cache::binary_write_archive>)
        {
            if(gate != nullptr)
            {
                gate->started.release();
                gate->released.acquire();
            }
        }
        test_sample_4::serialize(archive);
    }
};
}  // namespace

TEST_F(buffer_storage_test, flush_waits_for_record_copy_in_flight)
{
    rocprofsys::trace_cache::buffer_storage<mock_worker_factory_t, test_type_identifier_t>
        storage(m_test_file_path);
    set_up_start_stop_on_call();
    EXPECT_CALL(*g_mock_worker, start).Times(1);
    EXPECT_CALL(*g_mock_worker, stop).Times(1);

    storage.start();

    copy_gate             gate;
    const blocking_sample sample{ 42, &gate };
    std::thread           writer([&]() { storage.store(sample); });
    gate.started.acquire();

    auto flush =
        std::async(std::launch::async, [&]() { g_mock_worker->execute_flush(true); });
    const auto flush_status = flush.wait_for(k_store_wait);

    gate.released.release();
    writer.join();
    flush.get();
    EXPECT_EQ(flush_status, std::future_status::timeout);

    storage.shutdown();

    expect_stream_holds(g_mock_worker->m_output_string_stream.str(), sample);
}

TEST_F(buffer_storage_test, store_completes_while_another_record_copy_is_in_flight)
{
    rocprofsys::trace_cache::buffer_storage<mock_worker_factory_t, test_type_identifier_t>
        storage(m_test_file_path);
    set_up_start_stop_on_call();
    EXPECT_CALL(*g_mock_worker, start).Times(1);
    EXPECT_CALL(*g_mock_worker, stop).Times(1);

    storage.start();

    copy_gate             gate;
    const blocking_sample slow_sample{ 7, &gate };
    const test_sample_1   fast_sample(8, "stored meanwhile");
    std::thread           writer([&]() { storage.store(slow_sample); });
    gate.started.acquire();

    auto fast_store =
        std::async(std::launch::async, [&]() { storage.store(fast_sample); });
    const auto store_status = fast_store.wait_for(k_store_wait);

    gate.released.release();
    writer.join();
    fast_store.get();
    EXPECT_EQ(store_status, std::future_status::ready);

    g_mock_worker->execute_flush(true);
    storage.shutdown();

    expect_stream_holds(g_mock_worker->m_output_string_stream.str(), slow_sample,
                        fast_sample);
}
