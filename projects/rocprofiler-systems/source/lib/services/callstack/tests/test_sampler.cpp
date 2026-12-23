// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "services/callstack/reader.hpp"
#include "services/callstack/records.hpp"
#include "services/callstack/sampler.hpp"
#include "services/callstack/signal_capture.hpp"
#include "services/callstack/snapshot_codec.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <new>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include <pthread.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <sys/types.h>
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

    stack_ranges handler;
    reader       stream_reader;
    for(const auto& unit : units)
    {
        stream_reader.feed(unit, handler);
    }
    return handler.ranges;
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
}  // namespace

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
}  // namespace rocprofsys::services::callstack
