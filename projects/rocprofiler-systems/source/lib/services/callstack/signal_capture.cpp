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
//   * memset() of 64 bytes of the ring slot                           -- AS-safe
//   * process_vm_readv() of the user stack into a PREALLOCATED ring slot
//     (syscall; a short or a failed read instead of a fault)          -- AS-safe
//   * the write system call of a u64 to the eventfd, at the ring's wake
//     depth; made with syscall(), see post_wake()                     -- AS-safe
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
#include "logger/debug.hpp"
#include "services/callstack/display_name.hpp"
#include "services/callstack/ring_table.hpp"
#include "services/callstack/snapshot_codec.hpp"
#include "services/callstack/snapshot_regs.hpp"
#include "services/callstack/snapshot_ring.hpp"
#include "services/callstack/streaming_pipeline.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include <signal.h>
#include <sys/eventfd.h>
#include <sys/poll.h>
#include <sys/syscall.h>
#include <sys/types.h>
#include <sys/ucontext.h>
#include <sys/uio.h>
#include <time.h>
#include <unistd.h>

namespace rocprofsys::services::callstack
{

namespace
{

constexpr int           k_signal_rt_offset     = 4;  // capture signal SIGRTMIN + 4
constexpr std::uint32_t k_stack_snapshot_bytes = k_snapshot_stack_bytes;
// Whole pages, so that a slot shares none with the next one.
constexpr std::uint32_t k_slot_stack_bytes = k_snapshot_window_bytes;
constexpr std::size_t   k_ring_capacity    = 64;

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
// malloc. An initial-exec one marks the whole library that links this code
// STATIC_TLS, and its dlopen fails once its TLS block exceeds glibc's static-TLS spare.
// Per-thread state is reached through g_ring_table instead, by the signal's ticket.
// The ring is looked up on every delivery, never cached: a thread can outlive the
// signal_capture that sampled it, and a cached ring* would dangle.

// glibc greg indices in the PERF_REG_X86_* output-slot order that
// dwarf_unwinder consumes
// (output slot i <- gregs[k_greg_order[i]]). RSP lands at output slot 7, RIP
// at slot 8.
constexpr std::array<int, k_snapshot_reg_count> k_greg_order = {
    REG_RAX, REG_RBX, REG_RCX, REG_RDX, REG_RSI, REG_RDI, REG_RBP, REG_RSP, REG_RIP,
    REG_EFL, REG_R8,  REG_R9,  REG_R10, REG_R11, REG_R12, REG_R13, REG_R14, REG_R15,
};

// Output-slot index of RSP within the packed reg array (k_greg_order).
constexpr std::size_t k_rsp_slot = 7;

// Pack glibc ucontext gregs into the output-slot order above. Plain memory
// reads of a fixed table -- async-signal-safe.
void
pack_regs(const ucontext_t*                                context,
          std::array<std::uint64_t, k_snapshot_reg_count>& out) noexcept
{
    const auto& gregs = context->uc_mcontext.gregs;
    for(std::size_t i = 0; i < k_greg_order.size(); ++i)
    {
        out[i] = static_cast<std::uint64_t>(gregs[k_greg_order[i]]);
    }
}

// Adds 1 to the eventfd @p wake_fd. It fails only on a saturated counter (EAGAIN), when
// a wake is pending anyway.
//
// syscall(), not write(): a build with PAPI links PAPI's component appio into the same
// library, and that defines a write() of its own, to which the linker binds our calls.
// That one uses a thread_local and select(), and aborts for a descriptor of FD_SETSIZE
// or more. The write() of libc is a cancellation point: with a pthread_cancel() pending,
// the thread would unwind out of the noexcept handler, which calls std::terminate().
void
post_wake(int wake_fd) noexcept
{
    const std::uint64_t one = 1;
    (void) ::syscall(SYS_write, wake_fd, &one, sizeof(one));
}

// The handler interrupts arbitrary application code, possibly between a failing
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

// Copies @p size bytes of our own memory at @p addr. Runs inside signal_handler.
ssize_t
copy_own_memory(std::uint64_t addr, void* target, std::size_t size) noexcept
{
    iovec local{};
    local.iov_base = target;
    local.iov_len  = size;
    iovec remote{};
    // The address is a number, mostly from a register. Only the kernel reads there, and
    // the call fails for an address that it cannot read.
    // NOLINTNEXTLINE(performance-no-int-to-ptr): an iovec takes an address as a pointer
    remote.iov_base = reinterpret_cast<void*>(addr);
    remote.iov_len  = size;
    return ::process_vm_readv(g_own_pid.load(std::memory_order_relaxed), &local, 1,
                              &remote, 1, 0);
}

// Reads our own memory once, as the handler will do, and warns when that is not possible:
// a filter of system calls (seccomp) can forbid it, and the handler cannot report it.
// This call also makes the dynamic linker bind the function here and not in the handler.
void
check_stack_copy()
{
    const std::uint64_t source = 0;
    std::uint64_t       target = 0;
    // The address as a number, as copy_own_memory() takes it.
    if(copy_own_memory(reinterpret_cast<std::uint64_t>(&source), &target,
                       sizeof(target)) < 0)
    {
        const int err = errno;
        LOG_WARNING("{}: the stacks cannot be copied, process_vm_readv() fails: {}; each "
                    "sample has only its innermost frame",
                    k_display_name, std::generic_category().message(err));
    }
}

// Copies @p size bytes of the stack from stack_copy_begin(@p rsp) on to @p target.
// Returns how many it got. Runs inside signal_handler.
std::uint32_t
copy_stack(std::uint64_t rsp, std::uint8_t* target, std::size_t size) noexcept
{
    const ssize_t got = copy_own_memory(stack_copy_begin(rsp), target, size);
    if(got >= 0)
    {
        return static_cast<std::uint32_t>(got);
    }
    // The bytes below RSP cannot be read, for example near the end of a stack while the
    // handler runs on an alternate one. Zeros take their place: an unwind that needs a
    // register from there ends early.
    std::memset(target, 0, k_snapshot_bytes_below_rsp);
    const ssize_t above = copy_own_memory(rsp, target + k_snapshot_bytes_below_rsp,
                                          size - k_snapshot_bytes_below_rsp);
    return above > 0 ? static_cast<std::uint32_t>(above) + k_snapshot_bytes_below_rsp : 0;
}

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

    slot->timestamp_ns = clocks::timeline::now_ns();

    const auto* context = static_cast<const ucontext_t*>(ucontext);
    pack_regs(context, slot->regs);
    const std::uint64_t rsp   = slot->regs[k_rsp_slot];
    const std::uint64_t begin = stack_copy_begin(rsp);
    slot->stack_base_addr     = begin;

    // Copy of the user stack from below the interrupted RSP up to the end of the stack,
    // bounded, into the preallocated slot buffer. Often other memory follows the stack
    // without a gap, for example another thread's ring: the copy must not go on into it.
    const std::uint64_t left =
        stack_end > rsp ? stack_end - begin : k_stack_snapshot_bytes;
    const std::uint64_t wanted = std::min<std::uint64_t>(left, k_stack_snapshot_bytes);
    // Copy via process_vm_readv rather than a raw memcpy: the thread may run on a stack
    // that we do not know (a coroutine, an alternate signal stack), which can end before
    // the bound, and a memcpy would SIGSEGV inside the handler. process_vm_readv is a
    // plain syscall (async-signal-safe) and does not fault. We rely on the kernel for a
    // SHORT read, up to the first page that cannot be read: the manual page does not
    // promise one inside a single iovec.
    slot->stack_size = copy_stack(rsp, slot->stack, wanted);

    const std::size_t depth = ring.commit();

    // Wake the worker only as the ring crosses its wake depth; below that the
    // worker's poll timeout collects the samples.
    if(depth != ring.wake_depth())
    {
        return;
    }
    const int wake_fd = g_wake_fd.load(std::memory_order_acquire);
    if(wake_fd >= 0)
    {
        post_wake(wake_fd);
    }
}

// =========================== THE SIGNAL HANDLER ===========================
// SA_SIGINFO | SA_RESTART | SA_ONSTACK. See the async-signal-safety audit at
// the top of this file.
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

// Disposition the application had for the capture signal before we claimed it; restored
// by release_signal(). Only meaningful while the capture handler is installed.
// NOLINTNEXTLINE(cppcoreguidelines-avoid-non-const-global-variables)
struct sigaction g_prev_action
{};

struct sigaction
make_capture_action() noexcept
{
    struct sigaction action
    {};
    action.sa_sigaction = &signal_handler;
    action.sa_flags     = SA_SIGINFO | SA_RESTART | SA_ONSTACK;
    // No handler of the application may interrupt ours: it could leave with siglongjmp()
    // and the ring would stay in use for ever, or call fork() with the ring half written.
    // The signals of a fault stay deliverable: the kernel ends the process when a fault
    // raises a blocked one, and the application's handler for it would not run. SIGSYS is
    // one of them: a seccomp filter can answer our own system calls with it.
    ::sigfillset(&action.sa_mask);
    for(const int fault : { SIGSEGV, SIGBUS, SIGFPE, SIGILL, SIGTRAP, SIGSYS })
    {
        ::sigdelset(&action.sa_mask, fault);
    }
    return action;
}

bool
is_capture_action(const struct sigaction& action) noexcept
{
    return (action.sa_flags & SA_SIGINFO) != 0 && action.sa_sigaction == &signal_handler;
}

bool
is_default_action(const struct sigaction& action) noexcept
{
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-cstyle-cast): SIG_DFL is a libc macro
    return (action.sa_flags & SA_SIGINFO) == 0 && action.sa_handler == SIG_DFL;
}

// Install the capture handler for @p signal_no and remember the previous
// disposition. Returns EBUSY if the application already owns the signal.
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
// (timer_delete(2): "unspecified"). The destructor restores the disposition that the
// signal had before, normally the default action: if the thread unblocks the signal
// after that and it is still delivered, it kills the process.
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

signal_capture::signal_capture(double freq_hz)
: m_period{ timer_period(freq_hz) }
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
                ? "signal_capture: the application already handles the realtime signal"
                : "signal_capture: sigaction");
    }

    g_own_pid.store(::getpid(), std::memory_order_relaxed);
    check_stack_copy();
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
    const auto period_ns = static_cast<std::uint64_t>(m_period.count());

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

    // Reserve the map node first, as that can throw: a ring must not be destroyed while
    // the handler can reach it. So what throws after publish_ring() has published the
    // ring retires it first, as create_timer() does. The ring is published before the
    // timer is armed, so that the first tick already has a ring to fill.
    const auto    entry  = m_timers.try_emplace(tid).first;
    thread_state& thread = entry->second;
    try
    {
        publish_ring(thread, stack_end);
        if(!create_timer(tid, thread))
        {
            m_timers.erase(entry);
            return;
        }
    } catch(...)
    {
        m_timers.erase(entry);
        throw;
    }

    if(m_armed)
    {
        arm_timer(thread.timer);
    }
}

void
signal_capture::publish_ring(thread_state& thread, std::uint64_t stack_end)
{
    // Allocate the per-thread ring here, off the signal path: the handler must not.
    thread.ring = std::make_unique<snapshot_ring>(k_ring_capacity, k_slot_stack_bytes);
    const auto ticket = g_ring_table.publish(*thread.ring, stack_end);
    if(!ticket.has_value())
    {
        throw std::runtime_error("signal_capture: ring table full");
    }
    thread.ticket = *ticket;
}

bool
signal_capture::create_timer(pid_t tid, thread_state& thread)
{
    sigevent sev{};
    sev.sigev_notify          = SIGEV_THREAD_ID;
    sev.sigev_signo           = capture_signal();
    sev._sigev_un._tid        = tid;  // deliver to this specific kernel tid
    sev.sigev_value.sival_ptr = ring_table::to_signal_value(thread.ticket);

    if(::timer_create(CLOCK_MONOTONIC, &sev, &thread.timer) == 0)
    {
        return true;
    }
    const int err = errno;
    retire_ring(thread.ticket, std::move(thread.ring));
    // The thread ended before its timer was armed -- silent. The kernel rejects
    // a SIGEV_THREAD_ID target that vanished with EINVAL; an EINVAL for a live
    // thread (bad signal) still throws.
    if(err == ESRCH || (err == EINVAL && thread_has_exited(tid)))
    {
        return false;
    }
    throw std::system_error(err, std::generic_category(), "signal_capture: timer_create");
}

void
signal_capture::detach_tid(pid_t tid, streaming_pipeline& pipeline)
{
    const auto entry = m_timers.find(tid);
    if(entry == m_timers.end())
    {
        return;
    }
    // Before the timer goes: when the sink throws, the thread stays attached and
    // close_all() releases it.
    std::uint64_t modules_known_at = 0;
    drain_ring(tid, entry->second, pipeline, modules_known_at);
    forward_lost(entry->second, pipeline);
    (void) ::timer_delete(entry->second.timer);
    retire_ring(entry->second.ticket, std::move(entry->second.ring));
    m_timers.erase(entry);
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
    // Drain the eventfd counter so the next poll blocks until the next tick. syscall()
    // for the reason given at post_wake(): appio defines a read() too.
    std::uint64_t drain_val = 0;
    (void) ::syscall(SYS_read, m_wake_fd, &drain_val, sizeof(drain_val));
    return 1;
}

void
signal_capture::wake() noexcept
{
    post_wake(m_wake_fd);
}

void
signal_capture::drain_into(streaming_pipeline& pipeline)
{
    std::uint64_t modules_known_at = 0;
    for(auto& [tid, thread] : m_timers)
    {
        drain_ring(tid, thread, pipeline, modules_known_at);
        forward_lost(thread, pipeline);
    }
}

void
signal_capture::drain_ring(pid_t tid, thread_state& thread, streaming_pipeline& pipeline,
                           std::uint64_t& modules_known_at)
{
    snapshot_ring& ring = *thread.ring;
    if(thread.window == nullptr)
    {
        thread.window = std::make_unique<snapshot_window>();
    }
    for(const snapshot* snap = ring.pop(); snap != nullptr; snap = ring.pop())
    {
        if(snap->timestamp_ns > modules_known_at)
        {
            // The reader unwinds this snapshot with the modules it has read so far.
            modules_known_at = pipeline.poll_modules();
        }
        pipeline.on_snapshot(tid, *thread.window, *snap);
        ring.consume();
    }
}

void
signal_capture::forward_lost(thread_state& thread, streaming_pipeline& pipeline) noexcept
{
    // Surface ring overflow as lost. Only the delta since the last drain is
    // forwarded.
    const std::uint64_t total_lost = thread.ring->lost();
    if(total_lost > thread.forwarded_lost)
    {
        pipeline.on_lost(total_lost - thread.forwarded_lost);
        thread.forwarded_lost = total_lost;
    }
}

void
signal_capture::disable_all() noexcept
{
    m_armed = false;
    const itimerspec disarm{};  // all-zero it_value disarms the timer
    for(auto& [tid, thread] : m_timers)
    {
        (void) ::timer_settime(thread.timer, 0, &disarm, nullptr);
    }
}

void
signal_capture::enable_all() noexcept
{
    m_armed = true;
    for(auto& [tid, thread] : m_timers)
    {
        arm_timer(thread.timer);
    }
}

void
signal_capture::close_all() noexcept
{
    for(auto& [tid, thread] : m_timers)
    {
        (void) ::timer_delete(thread.timer);
        retire_ring(thread.ticket, std::move(thread.ring));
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
    // The child has one thread and none of the parent's POSIX timers, so no handler
    // starts. That thread was in our handler at the fork() only if the application calls
    // fork() in its handler for a fault, see make_capture_action(). If it goes on there,
    // it has no memory for the stack copy (snapshot_ring) and may crash. timer_delete()
    // must not run: an id here can only be a timer that the application created in the
    // child.
    g_ring_table.clear();
    // The handler copies the stack with process_vm_readv() of this process id.
    g_own_pid.store(::getpid(), std::memory_order_relaxed);
    // The worker may have been changing them. The old ones are leaked, their state is not
    // known. That is the bookkeeping and the last snapshot of each thread: the child does
    // not get the stack copies in the rings.
    std::construct_at(&m_timers);
    std::construct_at(&m_retired);
    // False when the parent was paused: the child would then arm no timer.
    m_armed = true;
}

}  // namespace rocprofsys::services::callstack
