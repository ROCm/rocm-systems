// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Out-of-line bodies of signal_capture, including the async-signal-safety-critical
// signal handler. REG_RIP, SIGEV_THREAD_ID, sigev._sigev_un._tid and the ucontext
// gregs need _GNU_SOURCE, which g++ and clang++ define for C++.
//
// =========================== ASYNC-SIGNAL-SAFETY ===========================
// signal_handler() and everything it calls must use ONLY async-signal-safe
// operations. The audited handler does exactly:
//   * clocks::timeline::now_ns(): clock_gettime -- AS-safe (vDSO/syscall)
//   * plain reads of siginfo_t and ucontext_t                         -- AS-safe
//   * atomic operations on the ring table + relaxed/acquire/release
//     atomics on the per-thread ring                                  -- AS-safe
//   * process_vm_readv() of the user stack into a PREALLOCATED ring slot
//     (syscall, AS-safe; short-reads on EFAULT instead of faulting)   -- AS-safe
//   * write()/eventfd write of a u64 (once per ring fill-up) -- AS-safe
//   * errno is saved on entry and restored on every exit path
// It performs NO malloc/new, NO locks, NO std::vector growth, NO std::function,
// NO libdw, NO stdio, and never throws. All such work is deferred to the worker
// (drain_into) or to attach_tid (ring allocation).
//
// The handler finds the thread's ring by the ticket that the thread's timer carries in
// the signal (ring_table). The worker publishes and retires the rings, off-handler.
//
// Stack: SA_ONSTACK runs the handler on the thread's alternate signal stack if the
// thread registered one. Otherwise it runs on the interrupted thread's own stack: a
// thread with only a few KiB of stack left overflows it. The capture does not register
// alternate stacks itself: the application's own SA_ONSTACK handlers would run on them.

#include "services/callstack/signal_capture.hpp"
#include "common/clocks.hpp"
#include "services/callstack/frame_limits.hpp"
#include "services/callstack/perf_regs.hpp"
#include "services/callstack/ring_table.hpp"
#include "services/callstack/snapshot_codec.hpp"
#include "services/callstack/snapshot_ring.hpp"
#include "services/callstack/streaming_pipeline.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include <poll.h>
#include <signal.h>
#include <sys/eventfd.h>
#include <sys/syscall.h>
#include <sys/ucontext.h>
#include <sys/uio.h>
#include <time.h>
#include <ucontext.h>
#include <unistd.h>

namespace rocprofsys::services::callstack
{

namespace
{

constexpr int           k_signal_rt_offset     = 4;  // capture signal SIGRTMIN + 4
constexpr std::uint32_t k_callchain_depth      = k_default_callchain_depth;
constexpr std::uint32_t k_stack_snapshot_bytes = k_snapshot_stack_bytes;
// Whole pages, so that a slot shares none with the next one.
constexpr std::uint32_t k_slot_stack_bytes = k_snapshot_window_bytes;
constexpr std::size_t   k_ring_capacity    = 256;

// SIGRTMIN is a function call: glibc keeps the first realtime signals for itself.
int
capture_signal() noexcept
{
    return SIGRTMIN + k_signal_rt_offset;
}

constexpr std::uint64_t k_ns_per_sec = 1'000'000'000ULL;

// File-scope handler state.
// NOLINTBEGIN(cppcoreguidelines-avoid-non-const-global-variables)
constinit ring_table g_ring_table;
std::atomic<int>     g_wake_fd{ -1 };
// Our own process id, for process_vm_readv(); getpid() is a system call.
std::atomic<pid_t> g_own_pid{ 0 };
// NOLINTEND(cppcoreguidelines-avoid-non-const-global-variables)

// NO THREAD_LOCALS ON THE SIGNAL PATH. This code is linked statically into
// libraries that are dlopen()ed (librocprof-sys.so). There a general-dynamic
// thread_local read goes through __tls_get_addr, which can malloc (first touch,
// DTV growth after a later dlopen) and self-deadlock if the signal interrupted
// malloc. An initial-exec one marks the whole host library STATIC_TLS, and
// dlopen fails once the host's TLS block exceeds glibc's static-TLS spare.
// Per-thread state is reached through g_ring_table instead, by the signal's ticket.
// The ring is looked up on every delivery, never cached: a thread can outlive the
// signal_capture that sampled it, and a cached ring* would dangle.

// glibc greg indices in the PERF_REG_X86_* output-slot order every
// regs_and_stack unwinder (dwarf_unwinder) consumes
// (output slot i <- gregs[k_greg_order[i]]). RSP lands at output slot 7, RIP
// at slot 8.
constexpr std::array<int, k_perf_dwarf_n_regs_x86_64> k_greg_order = {
    REG_RAX, REG_RBX, REG_RCX, REG_RDX, REG_RSI, REG_RDI, REG_RBP, REG_RSP, REG_RIP,
    REG_EFL, REG_R8,  REG_R9,  REG_R10, REG_R11, REG_R12, REG_R13, REG_R14, REG_R15,
};

// Output-slot index of RSP within the packed reg array (k_greg_order).
constexpr std::size_t k_rsp_slot = 7;

// Pack glibc ucontext gregs into the output-slot order above. Plain memory
// reads of a fixed table -- async-signal-safe.
void
pack_regs(const ucontext_t*                                      uc,
          std::array<std::uint64_t, k_perf_dwarf_n_regs_x86_64>& out) noexcept
{
    const auto& gregs = uc->uc_mcontext.gregs;
    for(std::size_t i = 0; i < k_greg_order.size(); ++i)
    {
        out[i] = static_cast<std::uint64_t>(gregs[k_greg_order[i]]);
    }
}

// The handler interrupts arbitrary host code, possibly between a failing
// syscall and its errno check, so errno must be restored on every exit path.
class errno_guard
{
public:
    errno_guard() noexcept
    : m_saved{ errno }
    {}
    ~errno_guard() { errno = m_saved; }

    errno_guard(const errno_guard&)            = delete;
    errno_guard& operator=(const errno_guard&) = delete;

private:
    int m_saved;
};

// Fills one ring slot from the interrupted context. Runs inside signal_handler
// with the ring's table slot entered; see the audit at the top of this file.
void
capture_sample(snapshot_ring& ring, std::uint64_t stack_end,
               const void* ucontext) noexcept
{
    snapshot* slot = ring.acquire();
    if(slot == nullptr)
    {
        // Ring full -- acquire() already bumped the lost counter.
        return;
    }

    slot->ts_ns = clocks::timeline::now_ns();

    const auto* uc = static_cast<const ucontext_t*>(ucontext);
    pack_regs(uc, slot->regs);
    const std::uint64_t rsp = slot->regs[k_rsp_slot];
    slot->stack_base_addr   = rsp;

    // Copy of the user stack from the interrupted RSP up to the end of the stack,
    // bounded, into the preallocated slot buffer. Often other memory follows the stack
    // without a gap, for example another thread's ring: the copy must not go on into it.
    const std::uint64_t left = stack_end > rsp ? stack_end - rsp : k_stack_snapshot_bytes;
    const std::uint64_t wanted = std::min<std::uint64_t>(left, k_stack_snapshot_bytes);
    // Copy via process_vm_readv rather than a raw memcpy: the thread may run on a stack
    // that we do not know (a coroutine, an alternate signal stack), which can end before
    // the bound, and a memcpy would SIGSEGV inside the handler. process_vm_readv is a
    // plain syscall (async-signal-safe) and returns a SHORT read on EFAULT instead of
    // faulting, so we record exactly the bytes that were actually readable.
    iovec local{};
    local.iov_base = slot->stack;
    local.iov_len  = wanted;
    iovec remote{};
    // NOLINTNEXTLINE(performance-no-int-to-ptr): rsp is a sampled VA by nature
    remote.iov_base   = reinterpret_cast<void*>(rsp);
    remote.iov_len    = wanted;
    const ssize_t got = ::process_vm_readv(g_own_pid.load(std::memory_order_relaxed),
                                           &local, 1, &remote, 1, 0);
    slot->stack_size  = (got > 0) ? static_cast<std::uint32_t>(got) : 0;

    const std::size_t depth = ring.commit();

    // Wake the worker only as the ring crosses its wake depth; below that the
    // worker's poll timeout collects the samples. eventfd write of 1 is
    // async-signal-safe.
    if(depth != ring.wake_depth())
    {
        return;
    }
    const int fd = g_wake_fd.load(std::memory_order_acquire);
    if(fd >= 0)
    {
        const std::uint64_t one = 1;
        // Best-effort; EAGAIN on a saturated counter is fine (worker will drain).
        const ssize_t wr = ::write(fd, &one, sizeof(one));
        (void) wr;
    }
}

// =========================== THE SIGNAL HANDLER ===========================
// SA_SIGINFO | SA_RESTART | SA_ONSTACK. See the async-signal-safety audit at
// the top of this file. NOLINT: this function is the documented AS-safe path.
void
signal_handler(int /*signo*/, siginfo_t* info, void* ucontext) noexcept
{
    const errno_guard preserve_errno;

    // Only a timer carries a ticket; kill() and sigqueue() do not. info is null only if
    // the application replaced this handler and calls it by hand.
    if(info == nullptr || info->si_code != SI_TIMER)
    {
        return;
    }
    // No ring: the thread is already detached, or the timer is not ours. While the slot
    // is entered the worker will not free the ring or close the wake fd.
    const auto     ticket = ring_table::from_signal_value(info->si_value.sival_ptr);
    snapshot_ring* ring   = g_ring_table.enter(ticket);
    if(ring == nullptr)
    {
        return;
    }
    capture_sample(*ring, g_ring_table.stack_end(ticket), ucontext);
    g_ring_table.leave(ticket);
}

// Disposition the host had for the capture signal before we claimed it; restored
// by release_signal(). Only meaningful while the capture handler is installed.
// NOLINTNEXTLINE(cppcoreguidelines-avoid-non-const-global-variables)
struct sigaction g_prev_action
{};

struct sigaction
make_capture_action() noexcept
{
    struct sigaction sa
    {};
    sa.sa_sigaction = &signal_handler;
    sa.sa_flags     = SA_SIGINFO | SA_RESTART | SA_ONSTACK;
    ::sigemptyset(&sa.sa_mask);
    return sa;
}

bool
is_capture_action(const struct sigaction& sa) noexcept
{
    return (sa.sa_flags & SA_SIGINFO) != 0 && sa.sa_sigaction == &signal_handler;
}

bool
is_default_action(const struct sigaction& sa) noexcept
{
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-cstyle-cast): SIG_DFL is a libc macro
    return (sa.sa_flags & SA_SIGINFO) == 0 && sa.sa_handler == SIG_DFL;
}

// Install the capture handler for @p signal_no and remember the previous
// disposition. Returns EBUSY if the host already owns the signal.
int
claim_signal(int signal_no) noexcept
{
    struct sigaction current
    {};
    if(::sigaction(signal_no, nullptr, &current) != 0)
    {
        return errno;
    }
    if(is_capture_action(current))
    {
        return 0;
    }
    if(!is_default_action(current))
    {
        return EBUSY;
    }
    g_prev_action      = current;
    const auto capture = make_capture_action();
    return (::sigaction(signal_no, &capture, nullptr) != 0) ? errno : 0;
}

void
release_signal(int signal_no) noexcept
{
    (void) ::sigaction(signal_no, &g_prev_action, nullptr);
}

// Flush every still-pending instance of @p signal_no out of the process.
//
// A thread may block the capture signal. The expiration of its timer then stays in
// the thread's private pending set, and timer_delete() may leave it there
// (timer_delete(2): "unspecified"). It would survive an exec(): that resets our
// handler, and when the new program unblocks the signal, the default action kills
// the process.
//
// Setting the disposition to SIG_IGN is the one cross-thread lever that clears
// them: signal disposition is a per-process attribute, so the kernel discards
// matching pending signals from the shared queue AND from every thread's
// private pending set (POSIX: setting SIG_IGN on a pending signal discards it,
// blocked or not). We then restore the capture handler. This runs only at
// teardown, after every timer is deleted and the worker is joined, so no
// expiration is in flight and no sample is lost by the brief ignore window.
void
flush_pending_signal(int signal_no) noexcept
{
    struct sigaction ign
    {};
    ign.sa_handler = SIG_IGN;  // NOLINT(cppcoreguidelines-pro-type-cstyle-cast): SIG_IGN
                               // is a libc macro
    ign.sa_flags = 0;
    ::sigemptyset(&ign.sa_mask);
    if(::sigaction(signal_no, &ign, nullptr) != 0)
    {
        return;
    }
    const auto capture = make_capture_action();
    (void) ::sigaction(signal_no, &capture, nullptr);
}

bool
thread_has_exited(pid_t tid) noexcept
{
    return ::syscall(SYS_tgkill, ::getpid(), tid, 0) == -1 && errno == ESRCH;
}

// Single-active guard: the process-wide handler routes into the rings of one
// signal_capture at a time (via the global ring table). Concurrent ones would
// alias the table.
// NOLINTNEXTLINE(cppcoreguidelines-avoid-non-const-global-variables)
std::atomic<bool> g_capture_active{ false };

}  // namespace

signal_capture::signal_capture(std::uint32_t freq_hz)
: m_freq_hz{ freq_hz }
, m_frame_buf(k_callchain_depth)
{
    bool expected = false;
    if(!g_capture_active.compare_exchange_strong(expected, true,
                                                 std::memory_order_acq_rel))
    {
        throw std::logic_error("signal_capture: another one is already active");
    }

    m_wake_fd = ::eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
    if(m_wake_fd < 0)
    {
        const int err = errno;
        g_capture_active.store(false, std::memory_order_release);
        throw std::system_error(err, std::generic_category(), "signal_capture: eventfd");
    }

    if(const int err = claim_signal(capture_signal()); err != 0)
    {
        ::close(m_wake_fd);
        m_wake_fd = -1;
        g_capture_active.store(false, std::memory_order_release);
        throw std::system_error(
            err, std::generic_category(),
            err == EBUSY
                ? "signal_capture: the realtime signal already has a host handler"
                : "signal_capture: sigaction");
    }

    g_own_pid.store(::getpid(), std::memory_order_relaxed);
    g_wake_fd.store(m_wake_fd, std::memory_order_release);
}

signal_capture::~signal_capture()
{
    close_all();
    release_signal(capture_signal());
    g_wake_fd.store(-1, std::memory_order_release);
    // A handler that never left a retired slot may still touch its ring and the
    // wake fd: leak both rather than risk a use-after-free or a write to a
    // recycled descriptor.
    const bool handlers_stuck = !m_retired.empty();
    for(auto& retired : m_retired)
    {
        (void) retired.ring.release();
    }
    if(m_wake_fd >= 0 && !handlers_stuck)
    {
        ::close(m_wake_fd);
        m_wake_fd = -1;
    }
    g_capture_active.store(false, std::memory_order_release);
}

void
signal_capture::arm_timer(timer_t timer) const noexcept
{
    const std::uint64_t period_ns = k_ns_per_sec / m_freq_hz;

    itimerspec its{};
    its.it_interval.tv_sec  = static_cast<time_t>(period_ns / k_ns_per_sec);
    its.it_interval.tv_nsec = static_cast<long>(period_ns % k_ns_per_sec);
    its.it_value            = its.it_interval;

    (void) ::timer_settime(timer, 0, &its, nullptr);
}

void
signal_capture::attach_tid(pid_t tid, std::uint64_t stack_end)
{
    if(m_timers.contains(tid))
    {
        return;
    }

    reclaim_retired();

    // Reserve the map node first: nothing that can throw may run after the ring
    // is published or the timer is armed, or the handler would outlive its ring.
    const auto    it = m_timers.try_emplace(tid).first;
    thread_state& st = it->second;
    try
    {
        // Allocate the per-thread ring OFF the signal path, then publish it before
        // arming the timer so the first tick already has a ring to fill.
        st.ring = std::make_unique<snapshot_ring>(k_ring_capacity, k_slot_stack_bytes);
        const auto ticket = g_ring_table.publish(*st.ring, stack_end);
        if(!ticket.has_value())
        {
            throw std::runtime_error("signal_capture: ring table full");
        }
        st.ticket = *ticket;

        sigevent sev{};
        sev.sigev_notify          = SIGEV_THREAD_ID;
        sev.sigev_signo           = capture_signal();
        sev._sigev_un._tid        = tid;  // deliver to this specific kernel tid
        sev.sigev_value.sival_ptr = ring_table::to_signal_value(st.ticket);

        if(::timer_create(CLOCK_MONOTONIC, &sev, &st.timer) != 0)
        {
            const int err = errno;
            retire_ring(st.ticket, std::move(st.ring));
            // The thread ended before its timer was armed -- silent. The kernel rejects
            // a SIGEV_THREAD_ID target that vanished with EINVAL; an EINVAL for a live
            // thread (bad signal) still throws.
            if(err == ESRCH || (err == EINVAL && thread_has_exited(tid)))
            {
                m_timers.erase(it);
                return;
            }
            throw std::system_error(err, std::generic_category(),
                                    "signal_capture: timer_create");
        }
    } catch(...)
    {
        m_timers.erase(it);
        throw;
    }

    if(m_armed)
    {
        arm_timer(st.timer);
    }
}

void
signal_capture::detach_tid(pid_t tid) noexcept
{
    auto it = m_timers.find(tid);
    if(it == m_timers.end())
    {
        return;
    }
    (void) ::timer_delete(it->second.timer);
    retire_ring(it->second.ticket, std::move(it->second.ring));
    m_timers.erase(it);
    reclaim_retired();
}

void
signal_capture::retire_ring(ring_table::ticket             ticket,
                            std::unique_ptr<snapshot_ring> ring) noexcept
{
    g_ring_table.retire(ticket);
    try
    {
        m_retired.emplace_back(std::move(ring), ticket);
    }
    // NOLINTNEXTLINE(bugprone-empty-catch): out of memory only; leaking beats a
    // use-after-free
    catch(...)
    {
        (void) ring.release();
    }
}

void
signal_capture::reclaim_retired() noexcept
{
    std::erase_if(m_retired, [](const retired_ring& retired) {
        return g_ring_table.try_release(retired.ticket);
    });
}

int
signal_capture::wait(int timeout_ms) noexcept
{
    pollfd pfd{};
    pfd.fd          = m_wake_fd;
    pfd.events      = POLLIN;
    const int ready = ::poll(&pfd, 1, timeout_ms);
    if(ready < 0)
    {
        return (errno == EINTR) ? 0 : -1;
    }
    if(ready == 0)
    {
        return 0;
    }
    // Drain the eventfd counter so the next poll blocks until the next tick.
    std::uint64_t drain_val = 0;
    const ssize_t rd        = ::read(m_wake_fd, &drain_val, sizeof(drain_val));
    (void) rd;
    return 1;
}

void
signal_capture::wake() noexcept
{
    const std::uint64_t one = 1;
    // Non-blocking; EAGAIN only on a saturated counter, when a wake is pending anyway.
    const ssize_t wr = ::write(m_wake_fd, &one, sizeof(one));
    (void) wr;
}

void
signal_capture::unwind_into(streaming_pipeline& pipeline, dwarf_unwinder& unwinder,
                            pid_t tid, const snapshot& snap)
{
    const std::uint64_t leaf = snap.regs[k_perf_slot_rip];

    // The regs are already packed in PERF_REG_X86_* slot order (RSP at slot 7,
    // RIP at slot 8), and stack_base_addr is the interrupted RSP that the stack
    // copy starts at -- so no repacking is needed.
    const machine_snapshot ms{
        .ready_frames = {},
        .regs         = snap.regs.data(),
        .stack_addr   = snap.stack_base_addr,
        .stack =
            std::span<const std::byte>{ reinterpret_cast<const std::byte*>(snap.stack),
                                        snap.stack_size },
    };
    const std::size_t n_frames =
        unwinder.unwind(ms, std::span<std::uint64_t>{ m_frame_buf });

    if(n_frames > 0)
    {
        pipeline.on_sample(
            tid, snap.ts_ns,
            std::span<const std::uint64_t>{ m_frame_buf.data(), n_frames });
    }
    else
    {
        // Unwind produced nothing (e.g. truncated / short stack copy): fall back
        // to the single leaf IP so the sample is not lost.
        pipeline.on_sample(tid, snap.ts_ns, std::span<const std::uint64_t>{ &leaf, 1 });
    }
}

void
signal_capture::drain_into(streaming_pipeline& pipeline, dwarf_unwinder* unwinder,
                           unwind_mode mode)
{
    std::uint64_t modules_known_at = 0;
    for(auto& [tid, st] : m_timers)
    {
        snapshot_ring& ring = *st.ring;
        if(mode != unwind_mode::runtime && st.window == nullptr)
        {
            st.window = std::make_unique<snapshot_window>();
        }
        for(const snapshot* snap = ring.pop(); snap != nullptr; snap = ring.pop())
        {
            if(mode != unwind_mode::runtime && snap->ts_ns > modules_known_at)
            {
                // The reader unwinds this snapshot with the modules it has read so far.
                modules_known_at = pipeline.poll_modules();
            }
            if(mode != unwind_mode::snapshot)
            {
                unwind_into(pipeline, *unwinder, tid, *snap);
            }
            if(mode != unwind_mode::runtime)
            {
                pipeline.on_snapshot(tid, *st.window, *snap);
            }
            ring.consume();
        }

        // Surface ring overflow as lost. Only the delta since the last drain is
        // forwarded.
        const std::uint64_t total_lost = ring.lost();
        if(total_lost > st.forwarded_lost)
        {
            pipeline.on_lost(total_lost - st.forwarded_lost);
            st.forwarded_lost = total_lost;
        }
    }
}

void
signal_capture::disable_all() noexcept
{
    m_armed = false;
    const itimerspec disarm{};  // all-zero it_value disarms the timer
    for(auto& [tid, st] : m_timers)
    {
        (void) ::timer_settime(st.timer, 0, &disarm, nullptr);
    }
}

void
signal_capture::enable_all() noexcept
{
    m_armed = true;
    for(auto& [tid, st] : m_timers)
    {
        arm_timer(st.timer);
    }
}

void
signal_capture::close_all() noexcept
{
    for(auto& [tid, st] : m_timers)
    {
        (void) ::timer_delete(st.timer);
        retire_ring(st.ticket, std::move(st.ring));
    }
    m_timers.clear();

    // After the last timer is gone, so that nothing is queued behind it.
    flush_pending_signal(capture_signal());

    // Handlers already inside a retired slot finish within microseconds; wait
    // for them so the rings can be freed. A thread stopped mid-handler keeps its
    // ring parked until a later reclaim.
    constexpr auto k_quiesce_timeout = std::chrono::milliseconds{ 200 };
    constexpr auto k_quiesce_poll    = std::chrono::microseconds{ 100 };
    const auto     deadline = std::chrono::steady_clock::now() + k_quiesce_timeout;
    reclaim_retired();
    while(!m_retired.empty() && std::chrono::steady_clock::now() < deadline)
    {
        std::this_thread::sleep_for(k_quiesce_poll);
        reclaim_retired();
    }

    // Ready for a later attach_tid (the sampler restarts after stop()).
    m_armed = true;
}

void
signal_capture::on_child_fork() noexcept
{
    // The child has one thread and none of the parent's POSIX timers, so no handler is
    // inside a ring. timer_delete() must not run: an id here can only be a timer that
    // the application created in the child.
    g_ring_table.clear();
    m_timers.clear();
    m_retired.clear();
}

}  // namespace rocprofsys::services::callstack
