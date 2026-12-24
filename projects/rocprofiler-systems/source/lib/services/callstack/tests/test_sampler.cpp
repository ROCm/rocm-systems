// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "services/callstack/reader.hpp"
#include "services/callstack/records.hpp"
#include "services/callstack/sampler.hpp"
#include "services/callstack/signal_capture.hpp"
#include "services/callstack/snapshot_codec.hpp"
#include "services/callstack/streaming_pipeline.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <limits>
#include <new>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <pthread.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <sys/types.h>
#include <time.h>
#include <unistd.h>

namespace rocprofsys::services::callstack
{
namespace
{
/// Memory for a thread's stack. Other memory follows it without a gap, as it often
/// does in a process.
class stack_memory
{
public:
    stack_memory()
    : m_data{ ::mmap(nullptr, k_size + k_after, PROT_READ | PROT_WRITE,
                     MAP_PRIVATE | MAP_ANONYMOUS, -1, 0) }
    {
        if(m_data == MAP_FAILED)
        {
            throw std::bad_alloc{};
        }
    }
    stack_memory(const stack_memory&)            = delete;
    stack_memory& operator=(const stack_memory&) = delete;
    stack_memory(stack_memory&&)                 = delete;
    stack_memory& operator=(stack_memory&&)      = delete;
    ~stack_memory() { ::munmap(m_data, k_size + k_after); }

    [[nodiscard]] void*         data() const { return m_data; }
    [[nodiscard]] std::uint64_t end() const
    {
        return reinterpret_cast<std::uint64_t>(m_data) + k_size;
    }

    static constexpr std::size_t k_size = std::size_t{ 512 } * 1024;

private:
    static constexpr std::size_t k_after = 2 * std::size_t{ k_snapshot_stack_bytes };

    void* m_data;
};

/// Address range of each snapshot's stack copy.
struct stack_ranges : record_handler_interface
{
    struct range
    {
        std::uint64_t begin = 0;
        std::uint64_t size  = 0;
    };

    void on_maps_init(const maps_init_record&) override {}
    void on_maps_delta(const maps_delta_record&) override {}
    void on_snapshot(const snapshot_record& record) override
    {
        ranges.push_back({ .begin = record.stack_addr, .size = record.stack.size() });
    }

    std::vector<range> ranges;
};

/// The stack copy of each snapshot in the stream of @p units.
[[nodiscard]] std::vector<stack_ranges::range>
read_stacks(const std::vector<std::vector<std::byte>>& units)
{
    stack_ranges handler;
    reader       stream_reader;
    for(const auto& unit : units)
    {
        stream_reader.feed(unit, handler);
    }
    return handler.ranges;
}

constexpr double      k_freq_hz = 1'000.0;
constexpr std::size_t k_samples = 5;

/// Has @p UsedBytes on its stack until the sampler has some samples.
template <std::size_t UsedBytes>
void
spin_until_sampled(const sampler& recorder)
{
    constexpr auto k_timeout = std::chrono::seconds{ 20 };

    std::array<volatile char, UsedBytes> used;
    used.front()        = 1;
    const auto deadline = std::chrono::steady_clock::now() + k_timeout;
    while(recorder.total_samples() < k_samples &&
          std::chrono::steady_clock::now() < deadline)
    {
        used.front() = static_cast<char>(used.front() + 1);
    }
}

template <std::size_t UsedBytes>
void*
run_sampled(void* argument)
{
    auto&      recorder = *static_cast<sampler*>(argument);
    const auto tid      = static_cast<pid_t>(::syscall(SYS_gettid));
    recorder.register_thread(tid);
    spin_until_sampled<UsedBytes>(recorder);
    recorder.unregister_thread(tid);
    return nullptr;
}

/// Samples a thread that runs on @p stack.
template <std::size_t UsedBytes>
std::vector<stack_ranges::range>
sample_thread(const stack_memory& stack)
{
    std::vector<std::vector<std::byte>> units;
    const auto store = [&units](std::span<const std::byte> unit) {
        units.emplace_back(unit.begin(), unit.end());
    };
    sampler recorder{ sampler::config{ .sample_freq_hz = k_freq_hz, .sink = store } };
    recorder.start();

    pthread_attr_t attributes{};
    ::pthread_attr_init(&attributes);
    ::pthread_attr_setstack(&attributes, stack.data(), stack_memory::k_size);
    pthread_t thread{};
    EXPECT_EQ(::pthread_create(&thread, &attributes, &run_sampled<UsedBytes>, &recorder),
              0);
    ::pthread_join(thread, nullptr);
    ::pthread_attr_destroy(&attributes);
    recorder.stop();

    return read_stacks(units);
}

/// Waits until @p condition holds. False after a timeout.
template <typename Condition>
[[nodiscard]] bool
wait_until(Condition condition)
{
    constexpr auto k_timeout = std::chrono::seconds{ 20 };
    const auto     deadline  = std::chrono::steady_clock::now() + k_timeout;
    while(!condition())
    {
        if(std::chrono::steady_clock::now() >= deadline)
        {
            return false;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds{ 1 });
    }
    return true;
}

/// Changes a stack that is larger than a copy of it, as long as @p keep_on holds.
/// Every sample of the calling thread is then a large record.
template <typename Condition>
void
spin_on_a_changing_stack(Condition keep_on)
{
    constexpr std::size_t k_words =
        2 * std::size_t{ k_snapshot_stack_bytes } / sizeof(std::uint64_t);

    std::array<volatile std::uint64_t, k_words> words{};
    for(std::uint64_t round = 1; keep_on(); ++round)
    {
        for(auto& word : words)
        {
            word = round;
        }
    }
}

/// Threads that have the sampler sample them, each with large records. They end with
/// the object, without telling the sampler.
class busy_threads
{
public:
    busy_threads(sampler& recorder, std::size_t count)
    {
        for(std::size_t i = 0; i < count; ++i)
        {
            m_threads.emplace_back([this, &recorder] { run(recorder); });
        }
    }
    busy_threads(const busy_threads&)            = delete;
    busy_threads& operator=(const busy_threads&) = delete;
    busy_threads(busy_threads&&)                 = delete;
    busy_threads& operator=(busy_threads&&)      = delete;
    ~busy_threads()
    {
        m_done.store(true);
        for(auto& thread : m_threads)
        {
            thread.join();
        }
    }

private:
    void run(sampler& recorder)
    {
        recorder.register_thread(static_cast<pid_t>(::syscall(SYS_gettid)));
        spin_on_a_changing_stack(
            [this] { return !m_done.load(std::memory_order_relaxed); });
    }

    std::atomic<bool>        m_done{ false };
    std::vector<std::thread> m_threads;
};

/// The process's POSIX timers, as the kernel lists them; empty when it has none.
[[nodiscard]] bool
has_timers()
{
    std::ifstream timers{ "/proc/self/timers" };
    std::string   line;
    return static_cast<bool>(std::getline(timers, line));
}

struct sink_error : std::runtime_error
{
    sink_error()
    : std::runtime_error{ "the sink of the test failed" }
    {}
};

/// The sink of a sampler whose stop() is to fail: it throws from the last drain of
/// stop(), which runs on the thread that made this object while the timers still
/// exist. Once failed, it only counts, until it records.
struct failing_stop_sink
{
    void operator()(std::span<const std::byte> unit)
    {
        if(recording)
        {
            units.emplace_back(unit.begin(), unit.end());
        }
        else if(failed.load())
        {
            ++calls_after_failure;
        }
        else if(std::this_thread::get_id() == stopper)
        {
            if(has_timers())
            {
                failed.store(true);
                throw sink_error{};
            }
        }
        else if(hold_worker.exchange(false))
        {
            // A slow sink: meanwhile the rings that the worker has drained fill up
            // again, and stop() finds enough there to fill a unit.
            constexpr auto k_hold = std::chrono::milliseconds{ 150 };
            worker_held.store(true);
            std::this_thread::sleep_for(k_hold);
        }
    }

    std::thread::id                     stopper = std::this_thread::get_id();
    std::atomic<bool>                   hold_worker{ false };
    std::atomic<bool>                   worker_held{ false };
    std::atomic<bool>                   failed{ false };
    int                                 calls_after_failure = 0;
    bool                                recording           = false;
    std::vector<std::vector<std::byte>> units;
};

/// One run of @p recorder with @p sink. True when stop() threw what the sink threw.
[[nodiscard]] bool
run_with_failing_stop(sampler& recorder, failing_stop_sink& sink)
{
    constexpr std::size_t k_threads = 4;

    recorder.start();
    const busy_threads threads{ recorder, k_threads };
    sink.worker_held.store(false);
    sink.hold_worker.store(true);
    EXPECT_TRUE(wait_until([&sink] { return sink.worker_held.load(); }));
    try
    {
        recorder.stop();
    } catch(const sink_error&)
    {
        return true;
    }
    return false;
}

/// Runs @p recorder until a stop() throws what @p sink throws. Whether the last drain
/// has a full unit for the sink depends on where the worker was: a run without one ends
/// normally. False when no run of several failed.
[[nodiscard]] bool
run_until_stop_fails(sampler& recorder, failing_stop_sink& sink)
{
    constexpr int k_attempts = 20;

    for(int i = 0; i < k_attempts; ++i)
    {
        if(run_with_failing_stop(recorder, sink))
        {
            return true;
        }
    }
    return false;
}

/// Snapshots in the stream of @p units; throws what the reader throws.
[[nodiscard]] std::size_t
snapshots_in(const std::vector<std::vector<std::byte>>& units)
{
    return read_stacks(units).size();
}

/// CPU time of the calling thread. A wall-clock timer of a running thread fires at
/// least as often as its period fits into it.
[[nodiscard]] std::chrono::nanoseconds
thread_cpu_time()
{
    timespec now{};
    ::clock_gettime(CLOCK_THREAD_CPUTIME_ID, &now);
    return std::chrono::seconds{ now.tv_sec } + std::chrono::nanoseconds{ now.tv_nsec };
}

// Of a thread's ring in signal_capture: it holds so many samples, and it wakes the
// worker when it holds a quarter of them.
constexpr std::size_t k_ring_capacity   = 64;
constexpr std::size_t k_ring_wake_depth = k_ring_capacity / 4;

/// Runs the calling thread for so many periods of k_freq_hz that its ring overflows.
void
spin_until_the_ring_overflows()
{
    constexpr auto k_run = std::chrono::milliseconds{ 200 };
    const auto     end   = thread_cpu_time() + k_run;
    spin_on_a_changing_stack([end] { return thread_cpu_time() < end; });
}

/// Whether a sampler refuses to be made with @p freq_hz.
[[nodiscard]] bool
is_rejected_frequency(double freq_hz)
{
    try
    {
        const sampler recorder{ sampler::config{ .sample_freq_hz = freq_hz,
                                                 .sink = [](auto /*unit*/) {} } };
    } catch(const std::invalid_argument&)
    {
        return true;
    }
    return false;
}
/// A signal_capture that samples the calling thread, and a pipeline for its samples.
class signal_capture_test_interface : public ::testing::Test
{
protected:
    /// Detaches the thread without a drain before it, and returns the snapshots that
    /// the stream then holds.
    std::size_t detach_and_read()
    {
        m_capture.detach_tid(m_tid, m_pipeline);
        m_pipeline.finalize();
        return snapshots_in(m_units);
    }

    const pid_t                         m_tid = static_cast<pid_t>(::syscall(SYS_gettid));
    std::vector<std::vector<std::byte>> m_units;
    std::atomic<std::size_t>            m_total{ 0 };
    std::atomic<std::size_t>            m_lost{ 0 };
    bool                                m_sink_fails = false;
    signal_capture                      m_capture{ k_freq_hz };
    streaming_pipeline                  m_pipeline{ streaming_pipeline::config{
                         .sink =
            [this](std::span<const std::byte> unit) {
                if(m_sink_fails)
                {
                    throw sink_error{};
                }
                m_units.emplace_back(unit.begin(), unit.end());
            },
        .total_counter = &m_total,
        .lost_counter  = &m_lost } };
};
}  // namespace

TEST_F(signal_capture_test_interface, detach_writes_the_samples_still_in_the_ring)
{
    m_capture.attach_tid(m_tid, 0);
    // The handler wakes wait() when the ring has this many samples.
    ASSERT_TRUE(wait_until([this] { return m_capture.wait(0) == 1; }));
    m_capture.disable_all();

    const auto snapshots = detach_and_read();

    EXPECT_FALSE(m_capture.is_tracked(m_tid));
    EXPECT_GE(snapshots, k_ring_wake_depth);
    EXPECT_EQ(snapshots, m_total.load());
    EXPECT_EQ(m_lost.load(), 0U);
}

TEST_F(signal_capture_test_interface, detach_writes_a_full_ring_and_its_lost_count)
{
    m_capture.attach_tid(m_tid, 0);
    spin_until_the_ring_overflows();
    m_capture.disable_all();

    EXPECT_EQ(detach_and_read(), k_ring_capacity);
    EXPECT_GT(m_lost.load(), 0U);
}

TEST_F(signal_capture_test_interface, sink_error_in_detach_leaves_the_thread_attached)
{
    m_capture.attach_tid(m_tid, 0);
    // Large records: the ring holds more than a unit of the stream takes.
    spin_until_the_ring_overflows();
    m_capture.disable_all();
    m_sink_fails = true;

    EXPECT_THROW(m_capture.detach_tid(m_tid, m_pipeline), sink_error);

    EXPECT_TRUE(m_capture.is_tracked(m_tid));
    EXPECT_TRUE(has_timers());
    m_capture.close_all();
    EXPECT_FALSE(has_timers());
}

TEST(callstack_sampler_test, timer_period_is_rounded_up_to_whole_nanoseconds)
{
    constexpr std::array k_periods{
        std::pair{ 0.3, 3'333'333'334LL },
        std::pair{ 1.5, 666'666'667LL },
        std::pair{ 300.0, 3'333'334LL },
        std::pair{ 2.0e9, 1LL },
        std::pair{ k_min_sample_freq_hz, 1'000'000'000'000'000'000LL },
    };

    for(const auto& [freq_hz, period_ns] : k_periods)
    {
        EXPECT_EQ(timer_period(freq_hz).count(), period_ns) << freq_hz << " Hz";
    }
}

TEST(callstack_sampler_test, frequency_without_a_period_is_rejected)
{
    constexpr std::array k_rejected{
        0.0,
        -1.0,
        1.0e-10,
        std::numeric_limits<double>::infinity(),
        std::numeric_limits<double>::quiet_NaN(),
    };

    for(const double freq_hz : k_rejected)
    {
        EXPECT_TRUE(is_rejected_frequency(freq_hz)) << freq_hz << " Hz";
    }
}

TEST(callstack_sampler_test, short_stack_is_copied_up_to_its_end)
{
    const stack_memory stack;

    const auto ranges = sample_thread<1'000>(stack);

    ASSERT_GE(ranges.size(), k_samples);
    for(const auto& range : ranges)
    {
        EXPECT_LT(range.size, k_snapshot_stack_bytes);
        EXPECT_EQ(range.begin + range.size, stack.end());
    }
}

TEST(callstack_sampler_test, deep_stack_is_copied_up_to_the_limit)
{
    const stack_memory stack;

    const auto ranges = sample_thread<2 * std::size_t{ k_snapshot_stack_bytes }>(stack);

    ASSERT_GE(ranges.size(), k_samples);
    // The first and the last samples may fall outside spin_until_sampled().
    EXPECT_TRUE(std::ranges::any_of(
        ranges, [](const auto& range) { return range.size == k_snapshot_stack_bytes; }));
    for(const auto& range : ranges)
    {
        EXPECT_EQ(range.size, std::min<std::uint64_t>(k_snapshot_stack_bytes,
                                                      stack.end() - range.begin));
    }
}

TEST(callstack_sampler_test, sink_error_in_stop_leaves_it_and_the_next_run_works)
{
    failing_stop_sink sink;
    sampler           recorder{ sampler::config{ .sample_freq_hz = k_freq_hz,
                                                 .sink = [&sink](auto unit) { sink(unit); } } };

    ASSERT_TRUE(run_until_stop_fails(recorder, sink));
    EXPECT_FALSE(has_timers());

    sink.recording = true;
    recorder.start();
    const busy_threads threads{ recorder, 1 };
    EXPECT_TRUE(wait_until([&] { return recorder.total_samples() >= k_samples; }));
    recorder.stop();

    const auto snapshots = snapshots_in(sink.units);
    EXPECT_GE(snapshots, k_samples);
    EXPECT_EQ(snapshots, recorder.total_samples());
    EXPECT_EQ(sink.calls_after_failure, 0);
}
}  // namespace rocprofsys::services::callstack
