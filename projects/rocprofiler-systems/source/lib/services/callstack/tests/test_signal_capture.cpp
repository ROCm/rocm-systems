// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "services/callstack/dl_module_watcher.hpp"
#include "services/callstack/dwarf_unwinder.hpp"
#include "services/callstack/module_map.hpp"
#include "services/callstack/reader.hpp"
#include "services/callstack/records.hpp"
#include "services/callstack/sampler.hpp"
#include "services/callstack/signal_capture.hpp"
#include "services/callstack/snapshot_codec.hpp"
#include "services/callstack/snapshot_regs.hpp"
#include "services/callstack/streaming_pipeline.hpp"
#include "services/callstack/tests/captured_stack.hpp"
#include "services/callstack/tests/sampled_stream.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <memory>
#include <new>
#include <span>
#include <system_error>
#include <vector>

#include <linux/bpf_common.h>
#include <linux/filter.h>
#include <linux/prctl.h>
#include <linux/seccomp.h>
#include <setjmp.h>
#include <signal.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/resource.h>
#include <sys/select.h>
#include <sys/syscall.h>
#include <sys/time.h>
#include <sys/types.h>
#include <sys/ucontext.h>
#include <unistd.h>

// Functions that count %rdi down to 0 and are sampled meanwhile. The labels around each
// loop tell the samples that were taken in it.
asm(R"(
    .macro callstack_test_function name
    .globl callstack_test_\name
    .hidden callstack_test_\name
    .type callstack_test_\name, @function
callstack_test_\name:
    .cfi_startproc
    .endm

    .macro callstack_test_count_down name, counter
    .globl k_callstack_test_\name\()_loop
    .hidden k_callstack_test_\name\()_loop
k_callstack_test_\name\()_loop:
    decq \counter
    jnz k_callstack_test_\name\()_loop
    .globl k_callstack_test_\name\()_loop_end
    .hidden k_callstack_test_\name\()_loop_end
k_callstack_test_\name\()_loop_end:
    .endm

    .macro callstack_test_function_end name
    .cfi_endproc
    .size callstack_test_\name, . - callstack_test_\name
    .endm

    .pushsection .text
    // Between `pop %rbp` and `ret`. As compilers write it: the CFI still says that rbp is
    // saved at CFA-16, now 8 bytes below the stack pointer.
    callstack_test_function after_pop
    pushq %rbp
    .cfi_def_cfa_offset 16
    .cfi_offset %rbp, -16
    movq %rsp, %rbp
    .cfi_def_cfa_register %rbp
    popq %rbp
    .cfi_def_cfa %rsp, 8
    callstack_test_count_down after_pop, %rdi
    ret
    callstack_test_function_end after_pop

    // A leaf function that saves rbp below the stack pointer and uses it as its counter.
    callstack_test_function rbp_below_rsp
    movq %rbp, -8(%rsp)
    .cfi_offset %rbp, -16
    movq %rdi, %rbp
    callstack_test_count_down rbp_below_rsp, %rbp
    movq -8(%rsp), %rbp
    .cfi_restore %rbp
    ret
    callstack_test_function_end rbp_below_rsp

    // With %rsi as the stack pointer.
    callstack_test_function other_stack
    movq %rsp, %rax
    movq %rsi, %rsp
    callstack_test_count_down other_stack, %rdi
    movq %rax, %rsp
    ret
    callstack_test_function_end other_stack
    .popsection

    .purgem callstack_test_function
    .purgem callstack_test_count_down
    .purgem callstack_test_function_end
)");

extern "C" void
callstack_test_after_pop(std::uint64_t rounds);
extern "C" void
callstack_test_rbp_below_rsp(std::uint64_t rounds);
extern "C" void
callstack_test_other_stack(std::uint64_t rounds, void* stack_pointer);
extern "C" const char k_callstack_test_after_pop_loop[];
extern "C" const char k_callstack_test_after_pop_loop_end[];
extern "C" const char k_callstack_test_rbp_below_rsp_loop[];
extern "C" const char k_callstack_test_rbp_below_rsp_loop_end[];
extern "C" const char k_callstack_test_other_stack_loop[];
extern "C" const char k_callstack_test_other_stack_loop_end[];

namespace rocprofsys::services::callstack
{
namespace
{
constexpr double k_freq_hz = 1'000.0;

// So many rounds take some 10 ms or more: a round takes at least one cycle.
constexpr std::uint64_t k_rounds = 100'000'000;

[[nodiscard]] std::uint64_t
address_of(const void* pointer)
{
    // The address as a number, as a sample and the unwinder hold it.
    return reinterpret_cast<std::uint64_t>(pointer);
}

/// The samples of the calling thread while it does @p run, those with an instruction
/// pointer from @p begin to @p end. They are copied by the signal handler and rebuilt by
/// the reader. @p before, if given, runs first and is sampled too: the slots of the ring
/// then hold old data when @p run starts. Its samples are returned as well.
template <typename Run>
[[nodiscard]] std::vector<captured_stack>
samples_between(const char* begin, const char* end, Run run,
                const std::function<void()>& before = nullptr)
{
    struct collector : record_handler_interface
    {
        void on_maps_init(const maps_init_record&) override {}
        void on_maps_delta(const maps_delta_record&) override {}
        void on_snapshot(const snapshot_record& record) override
        {
            samples.push_back({ .regs       = record.regs,
                                .stack_addr = record.stack_addr,
                                .stack = { record.stack.begin(), record.stack.end() } });
        }

        std::vector<captured_stack> samples;
    };

    stream_units   units;
    signal_capture capture{ k_freq_hz };
    // On the heap: it holds a large buffer.
    const auto pipeline = std::make_unique<streaming_pipeline>(
        streaming_pipeline::config{ .sink = [&units](std::span<const std::byte> unit) {
            units.emplace_back(unit.begin(), unit.end());
        } });
    capture.attach_tid(current_tid(), 0);
    if(before)
    {
        before();
        // Frees the slots that it filled.
        capture.disable_all();
        capture.drain_into(*pipeline);
        capture.enable_all();
    }
    run();
    capture.disable_all();
    capture.detach_tid(current_tid(), *pipeline);
    pipeline->finalize();

    collector handler;
    reader    stream_reader;
    for(const auto& unit : units)
    {
        stream_reader.feed(unit, handler);
    }
    std::erase_if(handler.samples, [begin, end](const auto& sample) {
        const auto instruction = sample.regs[k_slot_rip];
        return instruction < address_of(begin) || instruction >= address_of(end);
    });
    EXPECT_FALSE(handler.samples.empty());
    return handler.samples;
}

/// Where the calls to call_with_frame_pointer() and to its caller return to.
struct return_addresses
{
    std::uint64_t inner = 0;
    std::uint64_t outer = 0;
    // The frame pointer of call_with_frame_pointer().
    std::uint64_t frame = 0;
};

// The asm statement after each call keeps it from becoming a tail call.
__attribute__((noinline)) void
call_with_frame_pointer(void (*function)(std::uint64_t), return_addresses& returns)
{
    returns.inner = address_of(__builtin_return_address(0));
    // Asking for the frame address makes the compiler keep a frame pointer here, also in
    // an optimized build: this function cannot be unwound without the right rbp.
    returns.frame = address_of(__builtin_frame_address(0));
    function(k_rounds);
    asm volatile("" ::: "memory");
}

__attribute__((noinline)) void
call_through_two(void (*function)(std::uint64_t), return_addresses& returns)
{
    returns.outer = address_of(__builtin_return_address(0));
    call_with_frame_pointer(function, returns);
    asm volatile("" ::: "memory");
}

/// Checks that each of @p samples, all of a function that call_through_two() has called,
/// gives the callers of that function.
void
expect_the_callers(const std::vector<captured_stack>& samples,
                   const return_addresses&            returns)
{
    const auto list = dl_module_watcher{}.snapshot();
    module_map modules;
    modules.apply(list);
    dwarf_unwinder unwinder{ modules };
    unwinder.set_time(list.timestamp_ns);

    for(const auto& sample : samples)
    {
        // The function, the call in call_with_frame_pointer(), and the two calls above.
        std::array<std::uint64_t, 4> frames{};
        ASSERT_EQ(unwinder.unwind(sample.view(), frames), frames.size());
        EXPECT_EQ(frames[2], returns.inner - 1);
        EXPECT_EQ(frames[3], returns.outer - 1);
    }
}

/// An alternate signal stack for the calling thread, as long as the object lives.
class alternate_signal_stack
{
public:
    alternate_signal_stack()
    {
        const stack_t used{ .ss_sp    = m_memory.data(),
                            .ss_flags = 0,
                            .ss_size  = m_memory.size() };
        EXPECT_EQ(::sigaltstack(&used, &m_previous), 0);
    }
    alternate_signal_stack(const alternate_signal_stack&)            = delete;
    alternate_signal_stack& operator=(const alternate_signal_stack&) = delete;
    alternate_signal_stack(alternate_signal_stack&&)                 = delete;
    alternate_signal_stack& operator=(alternate_signal_stack&&)      = delete;
    ~alternate_signal_stack() { ::sigaltstack(&m_previous, nullptr); }

private:
    static constexpr std::size_t k_size = std::size_t{ 64 } * 1024;

    std::vector<std::byte> m_memory = std::vector<std::byte>(k_size);
    stack_t                m_previous{};
};

/// Memory to use as a stack, between two pages that cannot be read.
class memory_between_guards
{
public:
    /// @param size  Whole pages.
    explicit memory_between_guards(std::size_t size)
    : m_guard_size{ static_cast<std::size_t>(::sysconf(_SC_PAGESIZE)) }
    , m_size{ size }
    , m_data{ ::mmap(nullptr, m_size + (2 * m_guard_size), PROT_NONE,
                     MAP_PRIVATE | MAP_ANONYMOUS, -1, 0) }
    {
        if(m_data == MAP_FAILED ||
           ::mprotect(bytes().data(), m_size, PROT_READ | PROT_WRITE) != 0)
        {
            throw std::bad_alloc{};
        }
    }
    memory_between_guards(const memory_between_guards&)            = delete;
    memory_between_guards& operator=(const memory_between_guards&) = delete;
    memory_between_guards(memory_between_guards&&)                 = delete;
    memory_between_guards& operator=(memory_between_guards&&)      = delete;
    ~memory_between_guards() { ::munmap(m_data, m_size + (2 * m_guard_size)); }

    [[nodiscard]] std::span<std::byte> bytes() const
    {
        return { static_cast<std::byte*>(m_data) + m_guard_size, m_size };
    }

private:
    std::size_t m_guard_size;
    std::size_t m_size;
    void*       m_data;
};

/// Samples the calling thread while its stack pointer is so close to the start of a stack
/// of @p size bytes that not all of the bytes below it can be read. Checks that each copy
/// has zeros for those, then the stack up to its end or up to the largest copy.
void
expect_zeros_below_rsp(std::size_t size)
{
    constexpr std::size_t k_above_the_guard = k_snapshot_bytes_below_rsp / 2;
    constexpr std::byte   k_filler{ 0x5a };

    const alternate_signal_stack handler_stack;
    const memory_between_guards  stack{ size };
    std::ranges::fill(stack.bytes(), k_filler);
    const auto used = stack.bytes().subspan(k_above_the_guard);
    // Here all of the bytes below RSP can be read: the slots then hold the filler there.
    const auto readable = stack.bytes().subspan(k_snapshot_bytes_below_rsp);

    auto samples = samples_between(
        k_callstack_test_other_stack_loop, k_callstack_test_other_stack_loop_end,
        [used] { callstack_test_other_stack(k_rounds, used.data()); },
        [readable] { callstack_test_other_stack(k_rounds, readable.data()); });
    std::erase_if(samples, [readable](const auto& sample) {
        return sample.regs[k_slot_rsp] == address_of(readable.data());
    });
    EXPECT_FALSE(samples.empty());

    constexpr std::size_t k_most_above =
        k_snapshot_stack_bytes - k_snapshot_bytes_below_rsp;
    const auto             copied = used.first(std::min(used.size(), k_most_above));
    std::vector<std::byte> expected(k_snapshot_bytes_below_rsp);
    expected.insert(expected.end(), copied.begin(), copied.end());
    for(const auto& sample : samples)
    {
        EXPECT_EQ(sample.regs[k_slot_rsp], address_of(used.data()));
        EXPECT_EQ(sample.stack_addr + k_snapshot_bytes_below_rsp,
                  sample.regs[k_slot_rsp]);
        EXPECT_TRUE(sample.stack == expected) << sample.stack.size();
    }
}

/// Has more on its stack than a copy holds.
__attribute__((noinline)) void
count_down_on_a_deep_stack()
{
    std::array<volatile char, 2 * std::size_t{ k_snapshot_stack_bytes }> used;
    used.front() = 1;
    callstack_test_after_pop(k_rounds);
    used.back() = used.front();
}

/// Holds every descriptor number that fits into an fd_set, as long as the object lives:
/// the next descriptor opened gets a higher one.
class no_low_descriptors
{
public:
    /// The limit that it needs: more than the ones held here and the few that a test
    /// opens.
    static constexpr rlim_t k_wanted = 2 * rlim_t{ FD_SETSIZE };

    /// Whether the process may raise its limit so far.
    [[nodiscard]] static bool is_allowed()
    {
        rlimit limit{};
        return ::getrlimit(RLIMIT_NOFILE, &limit) == 0 && limit.rlim_max >= k_wanted;
    }

    no_low_descriptors()
    {
        EXPECT_EQ(::getrlimit(RLIMIT_NOFILE, &m_previous), 0);
        const rlimit raised{ .rlim_cur = std::max(m_previous.rlim_cur, k_wanted),
                             .rlim_max = m_previous.rlim_max };
        EXPECT_EQ(::setrlimit(RLIMIT_NOFILE, &raised), 0);
        do
        {
            m_held.push_back(::dup(STDERR_FILENO));
        } while(m_held.back() >= 0 && m_held.back() < FD_SETSIZE);
    }
    no_low_descriptors(const no_low_descriptors&)            = delete;
    no_low_descriptors& operator=(const no_low_descriptors&) = delete;
    no_low_descriptors(no_low_descriptors&&)                 = delete;
    no_low_descriptors& operator=(no_low_descriptors&&)      = delete;
    ~no_low_descriptors()
    {
        std::ranges::for_each(m_held, [](int descriptor) { ::close(descriptor); });
        ::setrlimit(RLIMIT_NOFILE, &m_previous);
    }

    [[nodiscard]] int last() const { return m_held.back(); }

private:
    rlimit           m_previous{};
    std::vector<int> m_held;
};

// Where jump_out() goes, and the thread that it may take there.
sigjmp_buf         g_jump_place;
std::atomic<pid_t> g_jumping_thread{ 0 };

/// The application's handler for SIGALRM: it does not return to what it interrupted.
void
jump_out(int /*signal_number*/)
{
    if(current_tid() == g_jumping_thread.load())
    {
        ::siglongjmp(g_jump_place, 1);
    }
}

/// Runs the calling thread, with large samples, while SIGALRM takes it out of whatever
/// it is in, many times.
void
run_and_jump_out()
{
    constexpr int k_jumps = 2'000;
    // Not a multiple of the sampler's period: the signals then meet in every phase.
    constexpr itimerval k_every_130_us{ .it_interval = { .tv_sec = 0, .tv_usec = 130 },
                                        .it_value    = { .tv_sec = 0, .tv_usec = 130 } };

    struct sigaction action
    {};
    struct sigaction previous
    {};
    action.sa_handler = &jump_out;
    ::sigemptyset(&action.sa_mask);
    ::sigaction(SIGALRM, &action, &previous);

    volatile int jumps = 0;
    if(::sigsetjmp(g_jump_place, 1) == 0)
    {
        g_jumping_thread.store(current_tid());
        ::setitimer(ITIMER_REAL, &k_every_130_us, nullptr);
    }
    else
    {
        jumps = jumps + 1;
    }
    if(jumps < k_jumps)
    {
        spin_on_a_changing_stack([] { return true; });
    }

    g_jumping_thread.store(0);
    constexpr itimerval k_never{};
    ::setitimer(ITIMER_REAL, &k_never, nullptr);
    ::sigaction(SIGALRM, &previous, nullptr);
}

std::atomic<int> g_refused_calls{ 0 };

/// The application's handler for SIGSYS: the system call that raised it fails with EPERM.
void
refuse_system_call(int /*signal_number*/, siginfo_t* /*info*/, void* context)
{
    g_refused_calls.fetch_add(1);
    static_cast<ucontext_t*>(context)->uc_mcontext.gregs[REG_RAX] = -EPERM;
}

/// Makes the kernel answer process_vm_readv() of the calling thread with SIGSYS, until
/// the thread ends. False when the system refuses the filter.
[[nodiscard]] bool
trap_process_vm_readv()
{
    std::array<sock_filter, 4> program{ {
        { .code = BPF_LD | BPF_W | BPF_ABS,
          .jt   = 0,
          .jf   = 0,
          .k    = offsetof(seccomp_data, nr) },
        // Another system call skips the next instruction.
        { .code = BPF_JMP | BPF_JEQ | BPF_K,
          .jt   = 0,
          .jf   = 1,
          .k    = SYS_process_vm_readv },
        { .code = BPF_RET | BPF_K, .jt = 0, .jf = 0, .k = SECCOMP_RET_TRAP },
        { .code = BPF_RET | BPF_K, .jt = 0, .jf = 0, .k = SECCOMP_RET_ALLOW },
    } };
    const sock_fprog           filter{ .len = program.size(), .filter = program.data() };
    // Without new privileges a filter needs no capability.
    return ::prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) == 0 &&
           ::prctl(PR_SET_SECCOMP, SECCOMP_MODE_FILTER, &filter) == 0;
}

/// The exit code of a child process that got no filter.
constexpr int k_exit_no_filter = 77;

/// Samples the calling thread while each stack copy of the signal handler raises SIGSYS,
/// then ends the process.
[[noreturn]] void
sample_with_trapped_copies()
{
    limit_the_time();
    struct sigaction action
    {};
    action.sa_sigaction = &refuse_system_call;
    action.sa_flags     = SA_SIGINFO;
    ::sigemptyset(&action.sa_mask);
    ::sigaction(SIGSYS, &action, nullptr);

    sampler instance{ sampler::config{ .sample_freq_hz = k_freq_hz,
                                       .sink           = [](auto /*unit*/) {},
                                       .on_attach      = [](auto /*tid*/) {} } };
    instance.start();
    // Before the thread is registered: each of its samples then meets the filter.
    if(!trap_process_vm_readv())
    {
        std::exit(k_exit_no_filter);
    }
    instance.register_thread(current_tid());
    const bool is_sampled = wait_until([&instance] {
        return instance.total_samples() > 0 && g_refused_calls.load() > 0;
    });
    instance.stop();

    std::exit(is_sampled && !instance.worker_failed() ? EXIT_SUCCESS : EXIT_FAILURE);
}

/// Accepts the end of a process of sample_with_trapped_copies(): a success, or no filter,
/// which it notes in has_filter.
struct success_or_no_filter
{
    bool& has_filter;

    bool operator()(int status) const
    {
        has_filter = !::testing::ExitedWithCode(k_exit_no_filter)(status);
        return !has_filter || ::testing::ExitedWithCode(EXIT_SUCCESS)(status);
    }
};

/// The eventfds of the process.
[[nodiscard]] std::ptrdiff_t
eventfd_count()
{
    return std::ranges::count_if(
        std::filesystem::directory_iterator{ "/proc/self/fd" }, [](const auto& entry) {
            std::error_code error;
            return std::filesystem::read_symlink(entry, error) == "anon_inode:[eventfd]";
        });
}
}  // namespace

TEST(callstack_signal_capture_test, wakes_through_a_descriptor_that_no_fd_set_holds)
{
    if(!no_low_descriptors::is_allowed())
    {
        GTEST_SKIP() << "the process may not have " << no_low_descriptors::k_wanted
                     << " descriptors";
    }
    const no_low_descriptors descriptors;
    ASSERT_GE(descriptors.last(), FD_SETSIZE);
    signal_capture capture{ k_freq_hz };

    capture.wake();
    EXPECT_EQ(capture.wait(0), 1);
    EXPECT_EQ(capture.wait(0), 0);

    // From here on only the signal handler wakes it, when the thread's ring has enough
    // samples.
    capture.attach_tid(current_tid(), 0);
    EXPECT_TRUE(wait_until([&capture] { return capture.wait(0) == 1; }));
}

TEST(callstack_signal_capture_test, handler_that_jumps_away_leaves_no_ring_in_use)
{
    constexpr double k_high_freq_hz = 10'000.0;

    const auto eventfds = eventfd_count();
    {
        sampler instance{ sampler::config{ .sample_freq_hz = k_high_freq_hz,
                                           .sink           = [](auto /*unit*/) {},
                                           .on_attach      = [](auto /*tid*/) {} } };
        instance.start();
        instance.register_thread(current_tid());
        EXPECT_TRUE(wait_until([&instance] { return instance.total_samples() > 0; }));

        run_and_jump_out();

        instance.stop();
        EXPECT_FALSE(instance.worker_failed());
    }

    // The capture keeps its eventfd open for ever when a slot of the ring table is still
    // in use at the end: when the signal handler entered it and never left.
    EXPECT_EQ(eventfd_count(), eventfds);
}

TEST(callstack_signal_capture_test, stack_copy_that_raises_sigsys_reaches_the_application)
{
    // The test binary has threads when the test starts: a child that is only forked
    // could wait forever for a lock of one of them.
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    bool has_filter = true;

    // In a process of its own: a filter of system calls cannot be removed.
    EXPECT_EXIT(sample_with_trapped_copies(), success_or_no_filter{ has_filter }, "");

    if(!has_filter)
    {
        GTEST_SKIP() << "the system refuses a filter of system calls";
    }
}

TEST(callstack_signal_capture_test, sample_between_pop_rbp_and_ret_keeps_the_callers)
{
    return_addresses returns;

    const auto samples = samples_between(
        k_callstack_test_after_pop_loop, k_callstack_test_after_pop_loop_end,
        [&returns] { call_through_two(&callstack_test_after_pop, returns); });

    expect_the_callers(samples, returns);
}

TEST(callstack_signal_capture_test, sample_with_rbp_saved_below_rsp_keeps_the_callers)
{
    return_addresses returns;

    const auto samples = samples_between(
        k_callstack_test_rbp_below_rsp_loop, k_callstack_test_rbp_below_rsp_loop_end,
        [&returns] { call_through_two(&callstack_test_rbp_below_rsp, returns); });

    expect_the_callers(samples, returns);
}

TEST(callstack_signal_capture_test, copy_near_an_unmapped_page_has_zeros_below_rsp)
{
    // The copy ends with the stack.
    expect_zeros_below_rsp(k_snapshot_window_bytes / 2);
}

TEST(callstack_signal_capture_test, copy_near_an_unmapped_page_keeps_to_the_largest_size)
{
    // The stack goes on where the largest copy ends.
    expect_zeros_below_rsp(2 * std::size_t{ k_snapshot_window_bytes });
}

TEST(callstack_signal_capture_test, copy_of_a_deep_stack_reaches_65280_bytes_above_rsp)
{
    constexpr std::uint64_t k_reach = 65'280;

    const auto samples =
        samples_between(k_callstack_test_after_pop_loop,
                        k_callstack_test_after_pop_loop_end, &count_down_on_a_deep_stack);

    for(const auto& sample : samples)
    {
        EXPECT_EQ(sample.stack.size(), k_snapshot_stack_bytes);
        EXPECT_EQ(sample.stack_addr + sample.stack.size(),
                  sample.regs[k_slot_rsp] + k_reach);
    }
}
}  // namespace rocprofsys::services::callstack
