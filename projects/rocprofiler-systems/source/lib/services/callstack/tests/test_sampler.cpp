// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "common/clocks.hpp"
#include "services/callstack/reader.hpp"
#include "services/callstack/records.hpp"
#include "services/callstack/sampler.hpp"
#include "services/callstack/signal_capture.hpp"
#include "services/callstack/snapshot_codec.hpp"
#include "services/callstack/streaming_pipeline.hpp"
#include "services/callstack/tests/sampled_stream.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <limits>
#include <list>
#include <new>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include <cerrno>
#include <pthread.h>
#include <signal.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <sys/types.h>
#include <sys/wait.h>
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
        // The address as a number, as a snapshot holds the address of its stack.
        return reinterpret_cast<std::uint64_t>(m_data) + k_size;
    }

    static constexpr std::size_t k_size = std::size_t{ 512 } * 1024;

private:
    static constexpr std::size_t k_after = 2 * std::size_t{ k_snapshot_stack_bytes };

    void* m_data;
};

constexpr double      k_freq_hz = 1'000.0;
constexpr std::size_t k_samples = 5;

// In so much CPU time a thread gets more samples than a ring holds, also from a kernel
// that checks the timers only every 4 ms (CONFIG_HZ=250).
constexpr auto k_ring_fill_time = std::chrono::milliseconds{ 400 };

/// Has @p UsedBytes on its stack until the sampler has some samples.
template <std::size_t UsedBytes>
void
spin_until_sampled(const sampler& instance)
{
    constexpr auto k_timeout = std::chrono::seconds{ 20 };

    std::array<volatile char, UsedBytes> used;
    used.front()        = 1;
    const auto deadline = std::chrono::steady_clock::now() + k_timeout;
    while(instance.total_samples() < k_samples &&
          std::chrono::steady_clock::now() < deadline)
    {
        used.front() = static_cast<char>(used.front() + 1);
    }
}

enum class registered_by
{
    itself,
    another_thread
};

struct sampled_run
{
    sampler&      instance;
    registered_by registrar;
};

template <std::size_t UsedBytes>
void*
run_sampled(void* argument)
{
    const auto& run      = *static_cast<sampled_run*>(argument);
    auto&       instance = run.instance;
    const auto  tid      = current_tid();
    if(run.registrar == registered_by::itself)
    {
        instance.register_thread(tid);
    }
    else
    {
        std::thread{ [&instance, tid] { instance.register_thread(tid); } }.join();
    }
    spin_until_sampled<UsedBytes>(instance);
    instance.unregister_thread(tid);
    return nullptr;
}

/// Samples a thread that runs on @p stack.
template <std::size_t UsedBytes>
std::vector<sampled_snapshot>
sample_thread(const stack_memory& stack, registered_by registrar = registered_by::itself)
{
    stream_units units;
    const auto   store = [&units](std::span<const std::byte> unit) {
        units.emplace_back(unit.begin(), unit.end());
    };
    sampler instance{ sampler::config{
        .sample_freq_hz = k_freq_hz, .sink = store, .on_attach = [](auto /*tid*/) {} } };
    instance.start();

    pthread_attr_t attributes{};
    ::pthread_attr_init(&attributes);
    ::pthread_attr_setstack(&attributes, stack.data(), stack_memory::k_size);
    auto      run = sampled_run{ .instance = instance, .registrar = registrar };
    pthread_t thread{};
    EXPECT_EQ(::pthread_create(&thread, &attributes, &run_sampled<UsedBytes>, &run), 0);
    ::pthread_join(thread, nullptr);
    ::pthread_attr_destroy(&attributes);
    instance.stop();

    return snapshots_of(units);
}

/// Threads that have the sampler sample them, each with large records. They end with
/// the object, without telling the sampler.
class busy_threads
{
public:
    busy_threads(sampler& instance, std::size_t count)
    {
        for(std::size_t i = 0; i < count; ++i)
        {
            add(instance);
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

    void add(sampler& instance)
    {
        auto& progress = m_progress.emplace_back();
        m_threads.emplace_back([this, &instance, &progress] { run(instance, progress); });
    }

    /// The ids of the threads. All of them must have been attached.
    [[nodiscard]] std::vector<pid_t> tids() const
    {
        std::vector<pid_t> ids;
        for(const auto& progress : m_progress)
        {
            ids.push_back(progress.tid.load());
        }
        return ids;
    }

    /// Waits until every thread has had @p duration more of CPU time.
    [[nodiscard]] bool wait_until_each_has_run(std::chrono::nanoseconds duration) const
    {
        std::vector<std::int64_t> wanted;
        for(const auto& progress : m_progress)
        {
            wanted.push_back(progress.cpu_ns.load() + duration.count());
        }
        return wait_until([this, &wanted] {
            return std::ranges::equal(m_progress, wanted,
                                      [](const auto& progress, std::int64_t target) {
                                          return progress.cpu_ns.load() >= target;
                                      });
        });
    }

private:
    struct thread_progress
    {
        std::atomic<pid_t>        tid{ 0 };
        std::atomic<std::int64_t> cpu_ns{ 0 };
    };

    void run(sampler& instance, thread_progress& progress)
    {
        progress.tid.store(current_tid());
        instance.register_thread(current_tid());
        spin_on_a_changing_stack([this, &progress] {
            progress.cpu_ns.store(thread_cpu_time().count());
            return !m_done.load(std::memory_order_relaxed);
        });
    }

    std::atomic<bool> m_done{ false };
    // A list: a thread keeps a reference to its element.
    std::list<thread_progress> m_progress;
    std::vector<std::thread>   m_threads;
};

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

    std::thread::id   stopper = std::this_thread::get_id();
    std::atomic<bool> hold_worker{ false };
    std::atomic<bool> worker_held{ false };
    std::atomic<bool> failed{ false };
    int               calls_after_failure = 0;
    bool              recording           = false;
    stream_units      units;
};

/// One run of @p instance with @p sink. True when stop() threw what the sink threw.
[[nodiscard]] bool
run_with_failing_stop(sampler& instance, failing_stop_sink& sink)
{
    constexpr std::size_t k_threads = 4;

    instance.start();
    const busy_threads threads{ instance, k_threads };
    sink.worker_held.store(false);
    sink.hold_worker.store(true);
    EXPECT_TRUE(wait_until([&sink] { return sink.worker_held.load(); }));
    // stop() turns the timers off at once: the rings must be full before it.
    EXPECT_TRUE(threads.wait_until_each_has_run(k_ring_fill_time));
    try
    {
        instance.stop();
    } catch(const sink_error&)
    {
        return true;
    }
    return false;
}

/// Runs @p instance until a stop() throws what @p sink throws. Whether the last drain
/// has a full unit for the sink depends on where the worker was: a run without one ends
/// normally. False when no run of several failed.
[[nodiscard]] bool
run_until_stop_fails(sampler& instance, failing_stop_sink& sink)
{
    constexpr int k_attempts = 20;

    for(int i = 0; i < k_attempts; ++i)
    {
        if(run_with_failing_stop(instance, sink))
        {
            return true;
        }
    }
    return false;
}

/// The POSIX timers of the process.
[[nodiscard]] std::size_t
timer_count()
{
    std::ifstream timers{ "/proc/self/timers" };
    std::size_t   count = 0;
    for(std::string line; std::getline(timers, line);)
    {
        count += line.starts_with("ID:") ? 1U : 0U;
    }
    return count;
}

/**
 * @brief The sink of a sampler whose worker is to fail in a detach.
 *
 * With hold_next it stays in one call of the worker until release. After that it throws
 * from a call of the worker that finds fewer than all_timers: the worker has then
 * detached a thread. When it detaches all of them, only a detach can still call the sink.
 */
struct failing_detach_sink
{
    void operator()(std::span<const std::byte> /*unit*/)
    {
        if(failed.load())
        {
            ++calls_after_failure;
        }
        else if(std::this_thread::get_id() == test_thread)
        {
        }
        else if(hold_next.exchange(false))
        {
            held.store(true);
            EXPECT_TRUE(wait_until([this] { return release.load(); }));
        }
        else if(release.load() && timer_count() < all_timers)
        {
            failed.store(true);
            throw sink_error{};
        }
    }

    std::thread::id          test_thread = std::this_thread::get_id();
    std::atomic<std::size_t> all_timers{ 0 };
    std::atomic<bool>        hold_next{ false };
    std::atomic<bool>        held{ false };
    std::atomic<bool>        release{ false };
    std::atomic<bool>        failed{ false };
    std::atomic<int>         calls_after_failure{ 0 };
};

/// Detaches all threads of @p instance in one batch of the worker, with full rings:
/// they fill up while the sink holds the worker.
void
detach_all_with_full_rings(sampler& instance, failing_detach_sink& sink,
                           const busy_threads& threads)
{
    sink.held.store(false);
    sink.release.store(false);
    sink.all_timers.store(timer_count());
    sink.hold_next.store(true);
    EXPECT_TRUE(wait_until([&sink] { return sink.held.load(); }));
    EXPECT_TRUE(threads.wait_until_each_has_run(k_ring_fill_time));
    // First the calling thread: every detach after it finds fewer timers.
    instance.unregister_thread(current_tid());
    for(const pid_t tid : threads.tids())
    {
        instance.unregister_thread(tid);
    }
    sink.release.store(true);
}

/// Waits until the worker has applied the detaches, or has failed in one.
void
expect_a_thrown_error_to_fail_the_worker(const sampler&             instance,
                                         const failing_detach_sink& sink)
{
    EXPECT_TRUE(wait_until([&] { return sink.failed.load() || timer_count() == 0; }));
    if(sink.failed.load())
    {
        EXPECT_TRUE(wait_until([&] { return instance.worker_failed(); }));
    }
}

/// One run of @p instance that detaches all its threads. True when @p sink threw.
[[nodiscard]] bool
run_with_failing_detach(sampler& instance, failing_detach_sink& sink)
{
    constexpr std::size_t k_threads = 4;

    instance.start();
    const busy_threads threads{ instance, k_threads };
    instance.register_thread(current_tid());
    EXPECT_TRUE(wait_until([&] { return instance.attached_threads() == k_threads + 1; }));
    detach_all_with_full_rings(instance, sink, threads);
    expect_a_thrown_error_to_fail_the_worker(instance, sink);
    instance.stop();
    return sink.failed.load();
}

/// Runs @p instance until a detach throws what @p sink throws. Which rings are full
/// depends on where the sink held the worker: in some runs no detach has enough for the
/// sink. False when no run of several failed.
[[nodiscard]] bool
run_until_detach_fails(sampler& instance, failing_detach_sink& sink)
{
    constexpr int k_attempts = 20;

    // A failed expectation ends the attempts: each one could wait for its timeout.
    for(int i = 0; i < k_attempts && !::testing::Test::HasFailure(); ++i)
    {
        if(run_with_failing_detach(instance, sink))
        {
            return true;
        }
    }
    return false;
}

// Of a thread's ring in signal_capture: it holds so many samples, and it wakes the
// worker when it holds a quarter of them.
constexpr std::size_t k_ring_capacity   = 64;
constexpr std::size_t k_ring_wake_depth = k_ring_capacity / 4;

/// Runs the calling thread for so many periods of k_freq_hz that its ring overflows.
void
spin_until_the_ring_overflows()
{
    spin_for_cpu_time(k_ring_fill_time);
}

/// A sink that keeps the units. With fail_next it throws once, instead of keeping, and
/// with hold_next it stays in one call, so that the rings of the sampler overflow.
struct test_sink
{
    void operator()(std::span<const std::byte> unit)
    {
        ++calls;
        if(fail_next.exchange(false))
        {
            throw sink_error{};
        }
        if(hold_next.exchange(false))
        {
            // Long enough for a thread that has a core for itself.
            constexpr auto k_hold = k_ring_fill_time;
            std::this_thread::sleep_for(k_hold);
        }
        units.emplace_back(unit.begin(), unit.end());
    }

    std::atomic<bool> fail_next{ false };
    std::atomic<bool> hold_next{ false };
    std::atomic<int>  calls{ 0 };
    stream_units      units;
};

[[nodiscard]] sampler::config
config_for(test_sink& sink)
{
    return { .sample_freq_hz = k_freq_hz,
             .sink           = [&sink](auto unit) { sink(unit); },
             .on_attach = [](auto /*tid*/) {} };
}

/// The signal that signal_capture uses.
[[nodiscard]] int
capture_signal()
{
    constexpr int k_offset = 4;
    return SIGRTMIN + k_offset;
}

[[nodiscard]] struct sigaction
signal_action()
{
    struct sigaction action
    {};
    ::sigaction(capture_signal(), nullptr, &action);
    return action;
}

void
set_signal_handler(void (*handler)(int))
{
    struct sigaction action
    {};
    action.sa_handler = handler;
    ::sigemptyset(&action.sa_mask);
    ::sigaction(capture_signal(), &action, nullptr);
}

void
application_handler(int /*signal_number*/)
{}

/// The error code of the std::system_error that making a sampler throws, or 0.
[[nodiscard]] int
error_of_making_a_sampler()
{
    test_sink sink;
    try
    {
        const sampler instance{ config_for(sink) };
    } catch(const std::system_error& e)
    {
        return e.code().value();
    }
    return 0;
}

/// Memory to use as a stack, with memory that cannot be read right above it. A stack
/// pointer at no_copy_at() leaves nothing to copy: a copy starts a little below it.
class stack_below_a_guard
{
public:
    stack_below_a_guard()
    : m_data{ ::mmap(nullptr, k_size + k_guard, PROT_READ | PROT_WRITE,
                     MAP_PRIVATE | MAP_ANONYMOUS, -1, 0) }
    {
        if(m_data == MAP_FAILED || ::mprotect(top(), k_guard, PROT_NONE) != 0)
        {
            throw std::bad_alloc{};
        }
    }
    stack_below_a_guard(const stack_below_a_guard&)            = delete;
    stack_below_a_guard& operator=(const stack_below_a_guard&) = delete;
    stack_below_a_guard(stack_below_a_guard&&)                 = delete;
    stack_below_a_guard& operator=(stack_below_a_guard&&)      = delete;
    ~stack_below_a_guard() { ::munmap(m_data, k_size + k_guard); }

    [[nodiscard]] void* top() const { return static_cast<std::byte*>(m_data) + k_size; }
    [[nodiscard]] void* no_copy_at() const
    {
        return static_cast<std::byte*>(top()) + k_snapshot_bytes_below_rsp;
    }

private:
    static constexpr std::size_t k_size  = std::size_t{ 64 } * 1024;
    static constexpr std::size_t k_guard = std::size_t{ 64 } * 1024;

    void* m_data;
};

/**
 * @brief Waits with the stack pointer at @p stack_pointer until errno differs from
 *        @p marker or @p done is set, and stores errno as last read in @p seen.
 *
 * In assembly: the loop uses no stack of its own, so the stack pointer can point at
 * memory that cannot be read.
 */
void
watch_errno(const void* stack_pointer, int marker, const std::atomic<bool>& done,
            int& seen)
{
    static_assert(sizeof(std::atomic<bool>) == 1);
    const int* const error = &errno;
    asm volatile("mov %%rsp, %%r12\n\t"
                 "mov %[top], %%rsp\n\t"
                 "1:\n\t"
                 "movl (%[error]), %%eax\n\t"
                 "cmpl %[marker], %%eax\n\t"
                 "jne 2f\n\t"
                 "cmpb $0, (%[done])\n\t"
                 "je 1b\n\t"
                 "2:\n\t"
                 "mov %%r12, %%rsp\n\t"
                 "movl %%eax, (%[seen])"
                 :
                 : [top] "r"(stack_pointer), [error] "r"(error), [marker] "r"(marker),
                   [done] "r"(&done), [seen] "r"(&seen)
                 : "rax", "r12", "cc", "memory");
}

/// The soft limit on queued signals at 0, as long as the object lives: timer_create()
/// then fails.
class no_new_timers
{
public:
    no_new_timers()
    {
        ::getrlimit(RLIMIT_SIGPENDING, &m_previous);
        const rlimit none{ .rlim_cur = 0, .rlim_max = m_previous.rlim_max };
        ::setrlimit(RLIMIT_SIGPENDING, &none);
    }
    no_new_timers(const no_new_timers&)            = delete;
    no_new_timers& operator=(const no_new_timers&) = delete;
    no_new_timers(no_new_timers&&)                 = delete;
    no_new_timers& operator=(no_new_timers&&)      = delete;
    ~no_new_timers() { ::setrlimit(RLIMIT_SIGPENDING, &m_previous); }

private:
    rlimit m_previous{};
};

/// The id of a thread that has ended and that the kernel no longer lists.
[[nodiscard]] pid_t
ended_thread()
{
    pid_t tid = 0;
    std::thread{ [&tid] { tid = current_tid(); } }.join();
    const auto task = "/proc/self/task/" + std::to_string(tid);
    EXPECT_TRUE(wait_until([&task] { return ::access(task.c_str(), F_OK) != 0; }));
    return tid;
}

/// A thread that is sampled for a few periods of its CPU time, and then ends.
void
run_shortly(sampler& instance)
{
    constexpr auto k_run = std::chrono::milliseconds{ 20 };

    instance.register_thread(current_tid());
    spin_for_cpu_time(k_run);
    instance.unregister_thread(current_tid());
}

/// Waits until @p instance, which has attached threads, has no timer left.
void
expect_every_thread_to_be_detached(const sampler& instance)
{
    EXPECT_TRUE(
        wait_until([&] { return instance.attached_threads() > 0 && !has_timers(); }));
}

/// Snapshots taken from @p from to @p until.
[[nodiscard]] std::size_t
count_between(const std::vector<sampled_snapshot>& snapshots, std::uint64_t from,
              std::uint64_t until)
{
    return static_cast<std::size_t>(
        std::ranges::count_if(snapshots, [from, until](const auto& snapshot) {
            return snapshot.timestamp_ns > from && snapshot.timestamp_ns < until;
        }));
}

/// The threads that have a snapshot taken after @p time.
[[nodiscard]] std::set<std::uint32_t>
threads_sampled_after(const std::vector<sampled_snapshot>& snapshots, std::uint64_t time)
{
    std::set<std::uint32_t> threads;
    for(const auto& snapshot : snapshots)
    {
        if(snapshot.timestamp_ns > time)
        {
            threads.insert(snapshot.tid);
        }
    }
    return threads;
}

/// The time of a pause.
struct pause_window
{
    std::uint64_t from  = 0;
    std::uint64_t until = 0;
};

/// Pauses @p instance, has it attach one more thread, and resumes it.
[[nodiscard]] pause_window
pause_with_a_new_thread(sampler& instance, busy_threads& threads)
{
    constexpr auto k_paused_time = std::chrono::milliseconds{ 30 };
    const auto     attached      = instance.attached_threads() + 1;

    instance.pause();
    pause_window window{ .from = clocks::timeline::now_ns() };
    threads.add(instance);
    EXPECT_TRUE(wait_until([&] { return instance.attached_threads() == attached; }));
    std::this_thread::sleep_for(k_paused_time);
    window.until = clocks::timeline::now_ns();
    instance.resume();
    return window;
}

/// The condition that @p instance has many more samples than now.
[[nodiscard]] auto
more_samples_of(const sampler& instance)
{
    constexpr std::size_t k_more = 100;
    return [&instance, wanted = instance.total_samples() + k_more] {
        return instance.total_samples() >= wanted;
    };
}

/// Waits until @p instance has many more samples, of other threads than this one.
[[nodiscard]] bool
wait_for_more_samples(const sampler& instance)
{
    return wait_until(more_samples_of(instance));
}

/// The samples that the calling thread gets while it stops @p instance, in one run.
[[nodiscard]] std::size_t
samples_in_stop(sampler& instance, test_sink& sink)
{
    sink.units.clear();
    instance.start();
    instance.register_thread(current_tid());
    EXPECT_TRUE(run_until(more_samples_of(instance)));

    const auto called_at = clocks::timeline::now_ns();
    instance.stop();

    return count_between(snapshots_of(sink.units), called_at,
                         std::numeric_limits<std::uint64_t>::max());
}

/// A run of @p instance in which every counter of the run gets above 0.
void
run_with_losses(sampler& instance, test_sink& sink)
{
    instance.start();
    busy_threads threads{ instance, 2 };
    EXPECT_TRUE(wait_until([&] { return instance.attached_threads() == 2; }));
    {
        const no_new_timers limit;
        threads.add(instance);
        EXPECT_TRUE(wait_until([&] { return instance.failed_attaches() == 1; }));
    }
    sink.hold_next.store(true);
    EXPECT_TRUE(wait_until([&] { return instance.lost_samples() > 0; }));
    instance.stop();
}

/// Whether a sampler refuses to be made with @p freq_hz.
[[nodiscard]] bool
is_rejected_frequency(double freq_hz)
{
    try
    {
        const sampler instance{ sampler::config{ .sample_freq_hz = freq_hz,
                                                 .sink           = [](auto /*unit*/) {},
                                                 .on_attach = [](auto /*tid*/) {} } };
    } catch(const std::invalid_argument&)
    {
        return true;
    }
    return false;
}
/// In the forked child: registers and unregisters its only thread.
[[noreturn]] void
register_in_forked_child(sampler& instance)
{
    constexpr unsigned k_limit_s = 10;

    limit_the_time(k_limit_s);
    instance.on_child_fork();
    instance.register_thread(current_tid());
    instance.unregister_thread(current_tid());
    // Not std::exit(): the exit handlers belong to the parent.
    ::_exit(EXIT_SUCCESS);
}

/// Whether a child that is forked now gets through a registration.
[[nodiscard]] bool
forked_child_registers(sampler& instance)
{
    const auto child = ::fork();
    if(child == 0)
    {
        register_in_forked_child(instance);
    }
    int status = 0;
    return child > 0 && ::waitpid(child, &status, 0) == child && WIFEXITED(status) &&
           WEXITSTATUS(status) == EXIT_SUCCESS;
}

/// Threads that queue requests for @p instance all the time, as long as the object lives.
class queueing_threads
{
public:
    explicit queueing_threads(sampler& instance)
    {
        std::ranges::generate(m_threads, [this, &instance] {
            return std::thread{ [this, &instance] { run(instance); } };
        });
    }
    queueing_threads(const queueing_threads&)            = delete;
    queueing_threads& operator=(const queueing_threads&) = delete;
    queueing_threads(queueing_threads&&)                 = delete;
    queueing_threads& operator=(queueing_threads&&)      = delete;
    ~queueing_threads()
    {
        m_done.store(true);
        std::ranges::for_each(m_threads, &std::thread::join);
    }

private:
    void run(sampler& instance) const
    {
        // A detach of an unknown thread: the worker finds nothing to do.
        while(!m_done.load(std::memory_order_relaxed))
        {
            instance.unregister_thread(0);
        }
    }

    static constexpr std::size_t k_count = 8;

    std::atomic<bool>                m_done{ false };
    std::array<std::thread, k_count> m_threads;
};

/// The forks, up to @p wanted, whose child got through before the first one that did not.
[[nodiscard]] int
count_forked_children_that_register(sampler& instance, int wanted)
{
    const queueing_threads threads{ instance };
    int                    forks = 0;
    while(forks < wanted && forked_child_registers(instance))
    {
        ++forks;
    }
    return forks;
}

/// Forks while other threads queue requests all the time, and ends the process: with 0
/// when every child got through.
[[noreturn]] void
fork_while_threads_queue_requests()
{
    constexpr int k_forks = 200;

    limit_the_time();
    test_sink sink;
    sampler   instance{ config_for(sink) };
    instance.start();

    EXPECT_EQ(count_forked_children_that_register(instance, k_forks), k_forks);
    instance.stop();

    std::exit(::testing::Test::HasFailure() ? EXIT_FAILURE : EXIT_SUCCESS);
}

/// The calls of on_attach, by the sampler's worker thread; read them after stop().
struct attach_log
{
    void operator()(pid_t tid)
    {
        // Long enough for many samples, had the timer been armed before this call.
        constexpr auto k_slow = std::chrono::milliseconds{ 20 };

        std::this_thread::sleep_for(k_slow);
        calls.push_back({ .tid = tid, .returned_ns = clocks::timeline::now_ns() });
    }

    struct call
    {
        pid_t         tid         = 0;
        std::uint64_t returned_ns = 0;
    };

    std::vector<call> calls;
};

/// Checks that @p thread was in one call of @p log, and that its samples are later.
void
expect_one_attach_before_the_samples(const attach_log&                    log,
                                     const std::vector<sampled_snapshot>& snapshots,
                                     pid_t                                thread)
{
    const auto of_thread = [thread](const auto& call) { return call.tid == thread; };
    ASSERT_EQ(std::ranges::count_if(log.calls, of_thread), 1);
    const auto attach = std::ranges::find_if(log.calls, of_thread);

    const auto is_sample = [thread](const auto& snapshot) {
        return snapshot.tid == static_cast<std::uint32_t>(thread);
    };
    EXPECT_TRUE(std::ranges::any_of(snapshots, is_sample));
    EXPECT_TRUE(std::ranges::all_of(snapshots, [&](const auto& snapshot) {
        return !is_sample(snapshot) || snapshot.timestamp_ns > attach->returned_ns;
    }));
}

void
throw_once(std::atomic<bool>& armed)
{
    if(armed.exchange(false))
    {
        throw std::runtime_error{ "the on_attach of the test failed" };
    }
}

/// Waits until the only attach of @p instance has failed; it then has no timer.
void
expect_the_attach_to_fail(const sampler& instance)
{
    EXPECT_TRUE(wait_until([&] { return instance.failed_attaches() == 1; }));
    EXPECT_FALSE(has_timers());
    EXPECT_EQ(instance.attached_threads(), 0U);
}

[[nodiscard]] bool
has_samples_of(const std::vector<sampled_snapshot>& snapshots, pid_t thread)
{
    return std::ranges::any_of(snapshots, [thread](const auto& snapshot) {
        return snapshot.tid == static_cast<std::uint32_t>(thread);
    });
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
        return snapshots_of(m_units).size();
    }

    const pid_t              m_tid = static_cast<pid_t>(::syscall(SYS_gettid));
    stream_units             m_units;
    std::atomic<std::size_t> m_total{ 0 };
    std::atomic<std::size_t> m_lost{ 0 };
    bool                     m_sink_fails = false;
    signal_capture           m_capture{ k_freq_hz };
    streaming_pipeline       m_pipeline{ streaming_pipeline::config{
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
    ASSERT_TRUE(run_until([this] { return m_capture.wait(0) == 1; }));
    m_capture.disable_all();

    const auto snapshots = detach_and_read();

    EXPECT_FALSE(m_capture.is_tracked(m_tid));
    EXPECT_FALSE(has_timers());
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

TEST_F(signal_capture_test_interface, detach_after_a_drain_counts_no_lost_sample_twice)
{
    m_capture.attach_tid(m_tid, 0);
    spin_until_the_ring_overflows();
    m_capture.disable_all();
    m_capture.drain_into(m_pipeline);
    const auto lost = m_lost.load();
    EXPECT_GT(lost, 0U);

    m_capture.detach_tid(m_tid, m_pipeline);

    EXPECT_EQ(m_lost.load(), lost);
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
    EXPECT_FALSE(is_rejected_frequency(k_min_sample_freq_hz));
}

TEST(callstack_sampler_test, short_stack_is_copied_up_to_its_end)
{
    const stack_memory stack;

    const auto ranges = sample_thread<1'000>(stack);

    ASSERT_GE(ranges.size(), k_samples);
    for(const auto& range : ranges)
    {
        EXPECT_LT(range.stack_size, k_snapshot_stack_bytes);
        EXPECT_EQ(range.stack_begin + range.stack_size, stack.end());
    }
}

TEST(callstack_sampler_test, deep_stack_is_copied_up_to_the_limit)
{
    const stack_memory stack;

    const auto ranges = sample_thread<2 * std::size_t{ k_snapshot_stack_bytes }>(stack);

    ASSERT_GE(ranges.size(), k_samples);
    // The first and the last samples may fall outside spin_until_sampled().
    EXPECT_TRUE(std::ranges::any_of(ranges, [](const auto& range) {
        return range.stack_size == k_snapshot_stack_bytes;
    }));
    for(const auto& range : ranges)
    {
        EXPECT_EQ(range.stack_size,
                  std::min<std::uint64_t>(k_snapshot_stack_bytes,
                                          stack.end() - range.stack_begin));
    }
}

TEST(callstack_sampler_test, stack_of_a_thread_registered_by_another_one_is_not_cut)
{
    const stack_memory stack;

    const auto ranges = sample_thread<1'000>(stack, registered_by::another_thread);

    ASSERT_GE(ranges.size(), k_samples);
    for(const auto& range : ranges)
    {
        EXPECT_GE(range.stack_begin + range.stack_size, stack.end());
    }
}

TEST(callstack_sampler_test, sink_error_in_stop_leaves_it_and_the_next_run_works)
{
    failing_stop_sink sink;
    sampler           instance{ sampler::config{ .sample_freq_hz = k_freq_hz,
                                                 .sink = [&sink](auto unit) { sink(unit); },
                                       .on_attach = [](auto /*tid*/) {} } };

    ASSERT_TRUE(run_until_stop_fails(instance, sink));
    EXPECT_FALSE(has_timers());
    // The failed run has ended its stream too.
    EXPECT_GT(instance.final_stream_stats().full_snapshots, 0U);

    sink.recording = true;
    instance.start();
    const busy_threads threads{ instance, 1 };
    EXPECT_TRUE(wait_until([&] { return instance.total_samples() >= k_samples; }));
    instance.stop();

    const auto snapshots = snapshots_of(sink.units).size();
    EXPECT_GE(snapshots, k_samples);
    EXPECT_EQ(snapshots, instance.total_samples());
    EXPECT_EQ(sink.calls_after_failure, 0);
}

TEST(callstack_sampler_test, second_sampler_is_rejected_while_one_exists)
{
    test_sink sink;
    {
        sampler instance{ config_for(sink) };
        instance.start();

        EXPECT_THROW(const sampler second{ config_for(sink) }, std::logic_error);

        const busy_threads threads{ instance, 1 };
        EXPECT_TRUE(wait_for_more_samples(instance));
    }
    EXPECT_NO_THROW(const sampler next{ config_for(sink) });
}

TEST(callstack_sampler_test, application_handler_for_the_signal_is_left_alone)
{
    const auto previous = signal_action();

    for(auto* const handler : { &application_handler, SIG_IGN })
    {
        set_signal_handler(handler);

        EXPECT_EQ(error_of_making_a_sampler(), EBUSY);
        EXPECT_EQ(signal_action().sa_handler, handler);
    }

    set_signal_handler(SIG_DFL);
    {
        test_sink     sink;
        const sampler instance{ config_for(sink) };
        EXPECT_NE(signal_action().sa_handler, SIG_DFL);
    }
    EXPECT_EQ(signal_action().sa_handler, SIG_DFL);
    ::sigaction(capture_signal(), &previous, nullptr);
}

TEST(callstack_sampler_test, paused_sampler_takes_no_samples_and_a_resumed_one_does)
{
    test_sink sink;
    sampler   instance{ config_for(sink) };
    // Without effect: it does not run yet.
    instance.pause();
    instance.start();
    busy_threads threads{ instance, 1 };
    EXPECT_TRUE(wait_for_more_samples(instance));

    const auto first = pause_with_a_new_thread(instance, threads);
    EXPECT_TRUE(wait_for_more_samples(instance));
    const auto second = pause_with_a_new_thread(instance, threads);
    // Each thread, not only their sum: one of them may not run for a while.
    constexpr auto k_cpu_time = std::chrono::milliseconds{ 20 };
    EXPECT_TRUE(threads.wait_until_each_has_run(k_cpu_time));
    instance.stop();

    // A signal that was on its way at the pause may still arrive: one for each thread
    // whose timer ran then.
    const auto snapshots = snapshots_of(sink.units);
    EXPECT_LE(count_between(snapshots, first.from, first.until), 1U);
    EXPECT_LE(count_between(snapshots, second.from, second.until), 2U);
    EXPECT_EQ(threads_sampled_after(snapshots, second.until).size(), 3U);
}

TEST(callstack_sampler_test, sampler_stopped_while_paused_samples_and_pauses_again)
{
    test_sink sink;
    sampler   instance{ config_for(sink) };
    instance.start();
    {
        const busy_threads threads{ instance, 1 };
        EXPECT_TRUE(wait_for_more_samples(instance));
        instance.pause();
        instance.stop();
    }
    sink.units.clear();

    instance.start();
    busy_threads threads{ instance, 1 };
    EXPECT_TRUE(wait_for_more_samples(instance));
    const auto window = pause_with_a_new_thread(instance, threads);
    EXPECT_TRUE(wait_for_more_samples(instance));
    instance.stop();

    EXPECT_LE(count_between(snapshots_of(sink.units), window.from, window.until), 1U);
}

TEST(callstack_sampler_test, thread_that_calls_stop_is_not_sampled_while_it_waits)
{
    constexpr double k_high_freq_hz = 10'000.0;
    constexpr int    k_runs         = 20;
    // One signal may be on its way at the call, and one more tick may come before the
    // timers are off.
    constexpr std::size_t k_allowed_per_run = 2;

    test_sink sink;
    auto      cfg      = config_for(sink);
    cfg.sample_freq_hz = k_high_freq_hz;
    sampler     instance{ std::move(cfg) };
    std::size_t samples = 0;
    for(int run = 0; run < k_runs; ++run)
    {
        samples += samples_in_stop(instance, sink);
    }

    EXPECT_LE(samples, k_runs * k_allowed_per_run);
}

TEST(callstack_sampler_test, errno_of_the_sampled_thread_is_unchanged)
{
    constexpr int         k_marker = 1234;
    constexpr std::size_t k_wanted = 20;

    test_sink                 sink;
    sampler                   instance{ config_for(sink) };
    const stack_below_a_guard stack;
    std::atomic<bool>         done{ false };
    int                       seen = 0;
    instance.start();

    std::thread thread{ [&] {
        instance.register_thread(current_tid());
        errno = k_marker;
        watch_errno(stack.no_copy_at(), k_marker, done, seen);
    } };
    EXPECT_TRUE(wait_until([&] { return instance.total_samples() >= k_wanted; }));
    done.store(true);
    thread.join();
    instance.stop();

    EXPECT_EQ(seen, k_marker);
    // The copy of the stack failed in these samples, which sets errno in the handler.
    const auto snapshots = snapshots_of(sink.units);
    EXPECT_GE(
        std::ranges::count_if(
            snapshots, [](const auto& snapshot) { return snapshot.stack_size == 0; }),
        static_cast<std::ptrdiff_t>(k_wanted));
}

TEST(callstack_sampler_test, thread_that_ended_before_its_attach_is_no_failure)
{
    test_sink sink;
    sampler   instance{ config_for(sink) };
    instance.start();

    instance.register_thread(ended_thread());
    const busy_threads threads{ instance, 1 };
    EXPECT_TRUE(wait_for_more_samples(instance));
    instance.stop();

    EXPECT_EQ(instance.attached_threads(), 1U);
    EXPECT_EQ(instance.failed_attaches(), 0U);
    EXPECT_FALSE(instance.worker_failed());
}

TEST(callstack_sampler_test, ended_threads_are_detached_and_drained_samples_are_written)
{
    constexpr int         k_rounds  = 10;
    constexpr std::size_t k_at_once = 10;

    test_sink sink;
    sampler   instance{ config_for(sink) };
    instance.start();

    for(int round = 0; round < k_rounds; ++round)
    {
        std::array<std::thread, k_at_once> threads;
        std::ranges::generate(
            threads, [&] { return std::thread{ run_shortly, std::ref(instance) }; });
        std::ranges::for_each(threads, &std::thread::join);
    }
    // Before stop(), which deletes every timer that is left.
    expect_every_thread_to_be_detached(instance);
    instance.stop();

    EXPECT_GT(instance.total_samples(), 0U);
    EXPECT_EQ(snapshots_of(sink.units).size(), instance.total_samples());
    EXPECT_GT(instance.attached_threads(), 0U);
    EXPECT_LE(instance.attached_threads(), k_rounds * k_at_once);
    EXPECT_EQ(instance.failed_attaches(), 0U);
    EXPECT_FALSE(instance.worker_failed());
}

TEST(callstack_sampler_test, sink_error_on_the_worker_ends_the_run)
{
    test_sink sink;
    sampler   instance{ config_for(sink) };
    sink.fail_next.store(true);
    instance.start();
    {
        const busy_threads threads{ instance, 2 };
        EXPECT_TRUE(wait_until([&] { return instance.worker_failed(); }));

        EXPECT_NO_THROW(instance.stop());
    }
    EXPECT_EQ(sink.calls.load(), 1);
    EXPECT_FALSE(has_timers());

    instance.start();
    EXPECT_FALSE(instance.worker_failed());
    const busy_threads threads{ instance, 1 };
    EXPECT_TRUE(wait_for_more_samples(instance));
    instance.stop();
    EXPECT_EQ(snapshots_of(sink.units).size(), instance.total_samples());
}

TEST(callstack_sampler_test, sink_error_in_a_detach_on_the_worker_ends_the_run)
{
    failing_detach_sink sink;
    sampler             instance{ sampler::config{ .sample_freq_hz = k_freq_hz,
                                                   .sink = [&sink](auto unit) { sink(unit); },
                                       .on_attach = [](auto /*tid*/) {} } };

    ASSERT_TRUE(run_until_detach_fails(instance, sink));

    EXPECT_TRUE(instance.worker_failed());
    EXPECT_FALSE(has_timers());
    EXPECT_EQ(sink.calls_after_failure.load(), 0);
}

TEST(callstack_sampler_test, forked_child_registers_while_other_threads_queue_requests)
{
    // The test binary has threads when the test starts: a child that is only forked
    // could wait forever for a lock of one of them.
    GTEST_FLAG_SET(death_test_style, "threadsafe");

    EXPECT_EXIT(fork_while_threads_queue_requests(),
                ::testing::ExitedWithCode(EXIT_SUCCESS), "");
}

TEST(callstack_sampler_test, each_attached_thread_is_reported_once_before_its_samples)
{
    constexpr std::size_t k_threads = 3;

    test_sink  sink;
    attach_log log;
    auto       cfg = config_for(sink);
    cfg.on_attach  = std::ref(log);
    sampler instance{ std::move(cfg) };
    instance.start();
    std::vector<pid_t> tids;
    {
        const busy_threads threads{ instance, k_threads };
        EXPECT_TRUE(wait_until([&] { return instance.attached_threads() == k_threads; }));
        EXPECT_TRUE(wait_for_more_samples(instance));
        tids = threads.tids();
        instance.stop();
    }

    EXPECT_EQ(log.calls.size(), k_threads);
    const auto snapshots = snapshots_of(sink.units);
    for(const pid_t tid : tids)
    {
        expect_one_attach_before_the_samples(log, snapshots, tid);
    }
}

TEST(callstack_sampler_test, thread_whose_on_attach_throws_is_not_sampled)
{
    test_sink         sink;
    std::atomic<bool> fails{ true };
    auto              cfg = config_for(sink);
    cfg.on_attach         = [&fails](auto /*tid*/) { throw_once(fails); };
    sampler instance{ std::move(cfg) };
    instance.start();

    busy_threads threads{ instance, 1 };
    expect_the_attach_to_fail(instance);
    threads.add(instance);
    EXPECT_TRUE(wait_for_more_samples(instance));
    const auto tids = threads.tids();
    instance.stop();

    EXPECT_EQ(instance.attached_threads(), 1U);
    EXPECT_EQ(instance.failed_attaches(), 1U);
    EXPECT_FALSE(instance.worker_failed());
    EXPECT_FALSE(has_samples_of(snapshots_of(sink.units), tids.front()));
}

TEST(callstack_sampler_test, second_run_counts_from_zero_with_a_new_stream)
{
    test_sink sink;
    sampler   instance{ config_for(sink) };
    run_with_losses(instance, sink);
    EXPECT_GT(instance.total_samples(), 0U);
    EXPECT_GT(instance.lost_samples(), 0U);
    EXPECT_GT(instance.attached_threads(), 0U);
    EXPECT_GT(instance.failed_attaches(), 0U);
    EXPECT_GT(instance.final_stream_stats().full_snapshots, 0U);
    sink.units.clear();

    instance.start();
    EXPECT_EQ(instance.total_samples(), 0U);
    EXPECT_EQ(instance.lost_samples(), 0U);
    EXPECT_EQ(instance.attached_threads(), 0U);
    EXPECT_EQ(instance.failed_attaches(), 0U);
    EXPECT_EQ(instance.final_stream_stats().full_snapshots, 0U);

    const busy_threads threads{ instance, 1 };
    EXPECT_TRUE(wait_for_more_samples(instance));
    instance.stop();
    EXPECT_EQ(instance.attached_threads(), 1U);
    EXPECT_EQ(instance.failed_attaches(), 0U);
    EXPECT_EQ(snapshots_of(sink.units).size(), instance.total_samples());
}
}  // namespace rocprofsys::services::callstack
