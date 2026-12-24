// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rocjitsu/kmd/linux/libc_passthrough.h"
#include "rocjitsu/kmd/linux/syscall_compat.h"
#include <csignal>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <linux/futex.h>
#include <linux/magic.h>
#include <mutex>
#include <new>
#include <optional>
#include <poll.h>
#include <pthread.h>
#include <sched.h>
#include <string>
#include <string_view>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/sysmacros.h>
#include <type_traits>
#include <utility>

namespace rocjitsu {

// Without C++ exceptions glibc can use setjmp for native cleanup.
// Keep mutable state in the caller. Locals changed in the frame with
// setjmp may revert to their initial values on forced thread exit.
template <typename Finish, typename Use> void with_exit_cleanup(Finish &finish, const Use &use) {
  pthread_cleanup_push(+[](void *arg) { (*static_cast<Finish *>(arg))(); }, &finish);
  use();
  pthread_cleanup_pop(0);
}

template <typename Finish, typename Use> void with_native_cleanup(Finish &finish, const Use &use) {
  with_exit_cleanup(finish, [&] {
    use();
    // Cleanup itself may wait. Keep the handler armed until it returns.
    finish();
  });
}

// Keep a signal-driven thread exit out of a transaction that must
// publish a kernel result or update live driver state. The caller
// arms native cleanup before a pending signal can run on restoration.
class DeferredSignals {
public:
  void block(bool native = false) {
    if (masked_) {
      return;
    }
    sigset_t blocked;
    sigfillset(&blocked);
    // Linux terminates a handled seccomp trap if SIGSYS is blocked.
    // SIG_BLOCK preserves a caller that already blocked it.
    if (native) {
      sigdelset(&blocked, SIGSYS);
    }
    masked_ = pthread_sigmask(SIG_BLOCK, &blocked, &previous_) == 0;
  }

  // A redirect needs the full mask around publication. Keep the
  // caller's SIGSYS disposition during the forwarded syscall itself.
  template <typename F> auto forward(const F &invoke) {
    if (!masked_ || sigismember(&previous_, SIGSYS)) {
      return invoke();
    }
    sigset_t trap;
    sigemptyset(&trap);
    sigaddset(&trap, SIGSYS);
    pthread_sigmask(SIG_UNBLOCK, &trap, nullptr);
    const auto result = invoke();
    const int saved = errno;
    pthread_sigmask(SIG_BLOCK, &trap, nullptr);
    errno = saved;
    return result;
  }

  // Restoring can immediately run a signal handler that exits the
  // thread. Do this explicitly, after transferring any syscall result.
  void restore() {
    if (std::exchange(masked_, false)) {
      const int saved = errno;
      pthread_sigmask(SIG_SETMASK, &previous_, nullptr);
      errno = saved;
    }
  }

private:
  sigset_t previous_;
  bool masked_ = false;
};

template <typename F> void with_deferred_signals(F &&use) {
  DeferredSignals signals;
  signals.block();
  use();
  signals.restore();
}

/// Native cancellation can bypass C++ destructors in a -fno-exceptions
/// build. Mask it while a descriptor transaction owns locks or references.
class DeferCancellation {
public:
  DeferCancellation() { pthread_setcancelstate(PTHREAD_CANCEL_DISABLE, &saved_); }
  DeferCancellation(const DeferCancellation &) = delete;
  DeferCancellation &operator=(const DeferCancellation &) = delete;
  ~DeferCancellation() { restore(); }

  void restore() const { pthread_setcancelstate(saved_, nullptr); }

  /// Restore the caller's cancellation state only for a wait with explicit
  /// cleanup. Mask it again before resuming the descriptor transaction.
  template <typename Wait, typename Cleanup> int allow(Wait wait, Cleanup cleanup) const {
    int result;
    pthread_cleanup_push(
        +[](void *arg) {
          pthread_setcancelstate(PTHREAD_CANCEL_DISABLE, nullptr);
          (*static_cast<Cleanup *>(arg))();
        },
        &cleanup);
    restore();
    result = wait();
    pthread_setcancelstate(PTHREAD_CANCEL_DISABLE, nullptr);
    pthread_cleanup_pop(0);
    return result;
  }

  // Enter and leave with signals deferred. Deliver pending signals
  // only after the cancellation and thread-exit cleanup is armed.
  template <typename Use, typename Cleanup>
  int allow(DeferredSignals &signals, Use use, Cleanup cleanup) const {
    return allow(
        [&] {
          signals.restore();
          const int result = use();
          signals.block();
          return result;
        },
        [&] {
          signals.block();
          cleanup();
        });
  }

private:
  int saved_;
};

struct FileIdentity {
  dev_t device;
  uint64_t inode;
  bool operator==(const FileIdentity &) const = default;
};

// Ask only for cached attributes while holding a descriptor lock.
inline std::optional<FileIdentity> file_identity(int fd) {
  if (fd < 0) {
    errno = EBADF;
    return std::nullopt;
  }
  struct statx info {};
  if (statx(fd, "", AT_EMPTY_PATH | AT_STATX_DONT_SYNC, STATX_INO, &info) == 0) {
    if (info.stx_mask & STATX_INO) {
      return FileIdentity{makedev(info.stx_dev_major, info.stx_dev_minor), info.stx_ino};
    }
    errno = EOPNOTSUPP;
  }
  return std::nullopt;
}

// Do not probe F_GETFD under a transaction's signal mask. A caller
// may handle seccomp traps for that command. Only EBADF proves vacancy.
inline bool descriptor_absent(int fd) { return !file_identity(fd) && errno == EBADF; }

// A trapped fixed redirect can exit while a relocation owns several
// locks. Complete every layer with the same observed result on unwind.
inline thread_local int interrupted_redirect = -1;

template <typename Invoke, typename Finish>
int finish_redirect(const Invoke &invoke, const Finish &finish) {
  int result = -1;
  auto abandon = [&] { finish(interrupted_redirect); };
  with_exit_cleanup(abandon, [&] { result = invoke(); });
  finish(result);
  return result;
}

/// A driver-owned descriptor. A successful fixed dup disarms the actual
/// owner even before VM publication or during deferred close.
class PrivateKfdFd {
  using Clock = std::chrono::steady_clock;

public:
  enum class Mode { Disarm, Relocate, Busy, Managed };
  static bool observes_replacements() {
    std::lock_guard lock(mutex_);
    return observes_replacements_;
  }
  static void observe_replacements() {
    std::lock_guard lock(mutex_);
    observes_replacements_ = true;
  }
  // libc retains standard FILEs and may flush them even after close(1).
  static constexpr int kFirstPrivate = STDERR_FILENO + 1;
  PrivateKfdFd() = default;
  explicit PrivateKfdFd(Mode mode) : mode_(mode) {}
  /// Adopt a live file while the caller excludes replacement of this slot.
  explicit PrivateKfdFd(int fd, Mode mode = Mode::Disarm) : mode_(mode) {
    std::lock_guard lock(mutex_);
    if (fd >= 0) {
      attach(fd);
    }
  }
  PrivateKfdFd(const PrivateKfdFd &) = delete;
  PrivateKfdFd &operator=(const PrivateKfdFd &) = delete;
  PrivateKfdFd(PrivateKfdFd &&other) noexcept { take(other); }
  PrivateKfdFd &operator=(PrivateKfdFd &&other) noexcept {
    if (this != &other) {
      reset();
      take(other);
    }
    return *this;
  }
  ~PrivateKfdFd() { reset(); }

  explicit operator bool() const { return get() >= 0; }
  int get() const { return fd_.load(std::memory_order_acquire); }

  // A backing may move until an operation borrows its numeric fd.
  // A racing dup onto a borrowed slot sees EBUSY, as with a native open.
  int set_mode(Mode mode) {
    std::lock_guard lock(mutex_);
    mode_ = mode;
    return get();
  }

  // Poll the monitor's snapshot without the registry lock. A redirect
  // may have recycled that number, even for a pipe already at EOF.
  bool poll_disconnect(int snapshot) const {
    if (snapshot < 0) {
      return true;
    }
    constexpr short lost = POLLRDHUP | POLLHUP | POLLERR | POLLNVAL;
    pollfd peer{snapshot, POLLRDHUP, 0};
    const int rc = ::poll(&peer, 1, 1000);
    if (rc < 0 ? errno == EINTR : !(peer.revents & lost)) {
      return false;
    }

    // A lowered RLIMIT_NOFILE can reject even poll(nfds=1).
    // Back off outside the registry on persistent local failures.
    if (rc < 0) {
      ::usleep(10000);
    }

    // Confirm a hangup on the current socket, even if the descriptor
    // moved away and back. This poll never sleeps or cancels under lock.
    DeferCancellation guard;
    std::lock_guard lock(mutex_);
    pollfd current{get(), POLLRDHUP, 0};
    if (current.fd < 0) {
      return true;
    }
    if (::poll(&current, 1, 0) < 0) {
      if (errno == EINTR) {
        return false;
      }
      char byte;
      const auto n = ::recv(current.fd, &byte, 1, MSG_PEEK | MSG_DONTWAIT);
      return n == 0 || (n < 0 && (errno == ECONNRESET || errno == ENOTCONN || errno == EBADF));
    }
    return (current.revents & lost) != 0;
  }

  // A zero-time pidfd poll must observe the current alias, even if
  // a fixed redirect raced the debugger's liveness check.
  int poll_now(short events) const {
    DeferCancellation guard;
    std::lock_guard lock(mutex_);
    pollfd current{get(), events, 0};
    if (current.fd < 0) {
      return -EBADF;
    }
    if (::poll(&current, 1, 0) < 0) {
      return -errno;
    }
    return current.revents;
  }

  void shutdown_socket() {
    std::lock_guard lock(mutex_);
    if (get() >= 0) {
      syscall(SYS_shutdown, get(), SHUT_RDWR);
    }
  }

  // Take the source number and acquire the alias in the same critical
  // section as displacement. No registry lock spans the blocking call.
  int pin(const PrivateKfdFd &source, int first = 0) {
    DeferCancellation guard;
    std::lock_guard lock(mutex_);
    return pin(source.get(), first);
  }

  // The caller has armed cleanup for the private alias.
  // Carry its mask across allocation and publication or close.
  template <typename Use>
  static int change_private_pin(DeferredSignals &signals, const Use &use, bool &retry) {
    std::unique_lock registry(mutex_, std::defer_lock);
    if (!lock_for_change(registry, signals, &retry)) {
      return -1;
    }
    return use();
  }

  int pin(int source, int first = 0) {
    DeferCancellation guard;
    std::lock_guard lock(mutex_);
    if (get() >= 0) {
      return get();
    }
    if (first < kFirstPrivate) {
      first = kFirstPrivate;
    }
    const int fd = duplicate_locked(source, first);
    if (fd >= 0) {
      attach(fd);
      return fd;
    }
    // A pending target near the soft limit can exclude every slot
    // above it. Protect any holes before trying the original minimum.
    if (pending_ && (errno == EINVAL || errno == EMFILE)) {
      auto low = [&] {
        return host_call(libc_passthrough().fcntl, ::fcntl, source, F_DUPFD_CLOEXEC, first);
      };
      const int retry = allocate_locked(low, Allocation::Single);
      if (retry >= 0) {
        attach(retry);
        return retry;
      }
    }
    // F_DUPFD_CLOEXEC returns EINVAL when our minimum reaches
    // RLIMIT_NOFILE. The caller supplied no invalid minimum.
    if (errno == EINVAL) {
      errno = EMFILE;
    }
    return -1;
  }

  static bool managed(int fd) {
    std::lock_guard lock(mutex_);
    const auto *owner = *find(fd);
    return owner && owner->mode_ == Mode::Managed;
  }

  static bool keeps_alias(int fd) {
    std::lock_guard lock(mutex_);
    const auto *owner = *find(fd);
    return owner && (owner->mode_ == Mode::Managed || owner->mode_ == Mode::Relocate);
  }

  // The caller excludes numeric users and updates its indexes before
  // allowing another use. Keep the mode change private to this transaction.
  static int replace_managed(int target, const auto &invoke) {
    std::unique_lock lock(mutex_);
    auto *owner = *find(target);
    if (!owner || owner->mode_ != Mode::Managed) {
      errno = EBUSY;
      return -1;
    }
    owner->mode_ = Mode::Relocate;
    return finish_redirect([&] { return replace(target, invoke); },
                           [&](int) {
                             owner->mode_ = Mode::Managed;
                             lock.unlock();
                           });
  }

  // Sample outside a factory's temporary standard-slot guards.
  // Release the registry before waiting for a FILE or libc list lock.
  static bool vacant(int fd) {
    std::lock_guard lock(mutex_);
    const int saved = errno;
    const bool missing = descriptor_absent(fd);
    errno = saved;
    return missing;
  }

  static std::optional<Mode> mode_of(int fd, bool *retry = nullptr) {
    std::unique_lock lock(mutex_, std::defer_lock);
    if (!retry) {
      lock.lock();
    } else if (!lock.try_lock() &&
               !lock_registry_until(lock, Clock::now() + std::chrono::milliseconds(10))) {
      *retry = true;
      return std::nullopt;
    }
    if (const auto *owner = *find(fd)) {
      return owner->mode_;
    }
    return std::nullopt;
  }

  static bool busy(int fd) {
    DeferredSignals signals;
    std::unique_lock registry(mutex_, std::defer_lock);
    lock_for_change(registry, signals);
    const auto *owner = *find(fd);
    const bool busy = owner && owner->mode_ == Mode::Busy;
    registry.unlock();
    signals.restore();
    return busy;
  }

  int release() {
    std::lock_guard lock(mutex_);
    return detach();
  }

  // Some private descriptors belong to a libc object that also needs
  // disposal. Keep replacement excluded until its native close returns.
  template <typename F> int close_with(F invoke) {
    DeferCancellation guard;
    std::lock_guard lock(mutex_);
    detach();
    return invoke();
  }

  // An allocation into a free standard slot proves that a single
  // earlier live close already detached it. The close (e.g. pclose)
  // may remain registered across any number of later opens and closes.
  // Never use a fixed redirect as proof or retire a newer close.
  static uint64_t before_open() { return close_serial_.load(); }
  static void retire_detached(int fd, uint64_t before) {
    if (!before || fd < 0) {
      return;
    }
    if (fd >= kFirstPrivate) {
      // A signal handler may interrupt stream registration or removal.
      // Readers never take a lock. Unlink before draining readers so
      // that none can retain this stack entry after close_stream returns.
      if (streams_.load()) {
        ++readers_;
        for (auto *s = streams_.load(); s; s = s->next.load()) {
          if (s->original == fd && s->high_close && s->high_close <= before) {
            s->retired.store(true);
          }
        }
        --readers_;
      }
      return;
    }
    // F_GETFD and recvmsg can run in signal handlers. Publish a
    // monotone observation without entering the stream registry.
    static_assert(std::atomic<uint64_t>::is_always_lock_free);
    auto &through = detached_through_[fd];
    auto previous = through.load();
    while (previous < before && !through.compare_exchange_weak(previous, before)) {
    }
  }

  // A blocking acquisition can have entered before pclose started.
  // Its return alone cannot retire a newer close. Remember delivery
  // to the application separately, until a caller disposes the new
  // owner. This relies on callers not disposing the same file twice.
  static void delivered(int fd, uint64_t before) {
    // A caller cannot dispose of a new high file it has not received
    // yet. A closing live FILE at this number predates the delivery,
    // even if a blocking receive began before the close. Standard
    // streams may close a known number independently of delivery.
    retire_detached(fd, fd >= kFirstPrivate ? before_open() : before);
    if (fd < 0 || fd >= kFirstPrivate) {
      return;
    }
    const auto after = before_open();
    auto &through = delivered_through_[fd];
    auto old = through.load();
    while (old < after && !through.compare_exchange_weak(old, after)) {
    }
  }

  // A native open may block on a FIFO. Count it only around the
  // kernel or libc operation. Never hold a registry lock across it.
  // A table copy refuses to start until all earlier opens finish.
  // The counter and its exit handler change together. Forward an
  // ordinary allocation with the caller's signal mask, without
  // taking ownership of the descriptor returned by libc.
  template <typename Open> static auto install(const Open &open) {
    DeferredSignals signals;
    signals.block();
    static_assert(std::atomic<int>::is_always_lock_free);
    auto n = installs_.load();
    for (;;) {
      if (n < 0) {
        signals.restore();
        syscall(SYS_sched_yield);
        signals.block();
        n = installs_.load();
      } else if (installs_.compare_exchange_weak(n, n + 1)) {
        break;
      }
    }
    decltype(open()) result;
    pthread_cleanup_push(+[](void *) { --installs_; }, nullptr);
    signals.restore();
    result = open();
    signals.block();
    pthread_cleanup_pop(1);
    signals.restore();
    return result;
  }

  class Replacement;
  template <typename F> static int close_stream(int fd, F invoke, bool libc_stream = false);

  template <typename F> static int allocate(F &&create) {
    DeferCancellation guard;
    std::lock_guard lock(mutex_);
    return allocate_locked(create);
  }

  /// The caller holds the lifecycle lock until publication. After
  /// the native syscall returns, a public open can reuse the target.
  template <typename F> static int allocate_public(F &&create) {
    DeferCancellation guard;
    std::lock_guard lock(mutex_);
    const auto before = before_open();
    const int fd = allocate_locked(create, Allocation::Public);
    delivered(fd, before);
    return fd;
  }

  // A public export is delivered directly to the application. Still
  // exclude pending targets and own the right until acceptance.
  template <typename F> int receive_public(F &&create) {
    DeferCancellation guard;
    std::lock_guard lock(mutex_);
    const int fd = allocate_public(create);
    if (fd >= 0) {
      attach(fd);
    }
    return fd;
  }

  // A sandbox can deny statx while still providing fstat for the
  // opened file. Use the same evidence for adoption and abandonment.
  static std::optional<FileIdentity> snapshot_identity(int fd) {
    if (auto identity = file_identity(fd)) {
      return identity;
    }
    struct stat info {};
    if (syscall(SYS_fstat, fd, &info) == 0) {
      return FileIdentity{info.st_dev, info.st_ino};
    }
    return std::nullopt;
  }

  // The caller holds lifecycle and has waited out numeric closes and
  // redirects. A libc stream can close the same number without taking
  // lifecycle. Leave an in-flight close to its owner and exclude new
  // stream closes through the identity check and native file detach.
  static void discard_if(int fd, const auto &owned) {
    std::lock_guard lock(stream_mutex_);
    for (auto *s = streams_.load(); s; s = s->next) {
      s->retire_observed();
      if (s->fd == fd && s->inside_libc) {
        return;
      }
    }
    if (owned()) {
      syscall(SYS_close, fd);
    }
  }

  int create_snapshot(bool *low_slot = nullptr) {
    if (low_slot) {
      *low_slot = false;
    }
    return write_snapshot([&] {
      if (get() < 0) {
        auto create = [] {
          bool discarded;
          const int fd = create_scratch_fd("rocjitsu_proc_maps", &discarded);
          // If fchmod failed, the temporary file could have crossed the
          // fork. Its close prevents acquire_one from undoing the open.
          if (discarded) {
            changing_files();
          }
          return fd;
        };
        const int fd = allocate_locked(create, Allocation::Single);
        if (fd >= 0) {
          attach(fd);
        } else if (errno == EMFILE && low_slot) {
          // Sample the fallback slots under the same lock.
          for (int slot = 0; slot < kFirstPrivate && !*low_slot; ++slot) {
            *low_slot = vacant(slot);
          }
        }
      }
      return get();
    });
  }

  // Publish a completed proc snapshot into an available standard
  // slot as a read-only file. Keep the writable owner out of stdio.
  int reopen_snapshot() {
    return write_snapshot([&] {
      const auto &host = libc_passthrough();
      for (int slot = 0; slot < kFirstPrivate; ++slot) {
        if (!descriptor_absent(slot)) {
          continue;
        }
        char path[48];
        std::snprintf(path, sizeof(path), "/proc/self/fd/%d", get());
        const int fresh = allocate_public([&] {
          return host_call(host.openat, ::openat, AT_FDCWD, path, O_RDONLY | O_CLOEXEC, 0);
        });
        if (fresh >= 0) {
          host_close_fd(detach());
          attach(fresh);
        }
        break;
      }
      return get();
    });
  }

  /// F_DUPFD lets us exclude pending targets before allocation. This is
  /// essential for socket pins: even a temporary collision can defer EOF.
  static int duplicate(int fd, int first) {
    std::lock_guard lock(mutex_);
    return duplicate_locked(fd, first);
  }

  // libc and other fork handlers may wait on a thread doing a dup,
  // mapping a file or reading procfs. Only the revision and absence
  // of private owners decide safety. Neither side may wait indefinitely.
  static void prepare_fork() {
    const auto deadline = Clock::now() + std::chrono::milliseconds(100);
    fork_deadline_.store(deadline);
    // Transfer the count to the parent only after the bounded wait.
    // In particular, unmask a pending thread exit with cleanup armed.
    DeferredSignals signals;
    signals.block();
    // Another library's atfork callback can exit this thread after
    // prepare returns. Retire any outstanding count on thread exit.
    struct ForkCleanup {
      ~ForkCleanup() { parent_after_fork(); }
    };
    static thread_local ForkCleanup cleanup;
    (void)cleanup;
    ++forks_;
    auto abandon = [] {
      if (fork_revision_) {
        parent_after_fork();
      } else if (!--forks_) {
        wake_waiters(forks_);
      }
    };
    with_exit_cleanup(abandon, [&] {
      drain_before_fork(deadline);
      signals.restore();
    });
  }

private:
  static void drain_before_fork(std::chrono::steady_clock::time_point deadline) {
    bool retry = true;
    for (;;) {
      uint32_t active;
      {
        // An observer can be in a blocking openat, waiting for a
        // writer that will only run once this fork returns.
        std::unique_lock lock(mutex_, std::defer_lock);
        lock_registry_until(lock, deadline);
        active = shared_pins_.load();
        if (!lock || !active || !retry) {
          // A mapping can have detached its owner but still be in
          // native close. An empty registry alone cannot clear it.
          // Save a nonzero revision even on timeout so the parent
          // retires this fork. The child must then require exec.
          ++prepared_forks_;
          fork_drained_ = lock.owns_lock() && !active;
          fork_revision_ = revision_.load();
          return;
        }
      }
      retry = wait_for_change(shared_pins_, active, deadline);
    }
  }

public:
  static bool fork_pending() { return !fork_revision_ && forks_.load(); }

  // After the admission deadline another fork handler may own the
  // allocator and thread registry until this caller drains a pipe.
  // Count prepared forks separately. A later fork can publish a new
  // deadline while an earlier one is still in libc.
  static bool fork_in_runtime() { return !fork_revision_ && prepared_forks_.load(); }

  class ForkPin {
  public:
    ForkPin() = default;
    explicit ForkPin(bool fresh, bool can_wait = true) {
      if (fresh) {
        acquire(can_wait);
      }
    }
    ~ForkPin() { reset(); }

    void acquire(bool can_wait = true) {
      acquire([](auto wait) { return wait(); }, can_wait);
    }

    // Count the outer operation only. A caller that holds a lifecycle
    // lock must release it and recheck the route around any wait.
    template <typename Yield> void acquire(Yield yield, bool can_wait = true) {
      if (admitted_) {
        return;
      }
      // Deliver a pending exit only after cleanup can see the count.
      // This also covers acquire() called from a constructor.
      auto abandon = [&] { reset(); };
      with_exit_cleanup(abandon, [&] {
        claim(Clock::time_point::max());
        if (can_wait && fork_pending()) {
          // A later fork must not extend this operation's deadline.
          const auto deadline = fork_deadline_.load();
          reader_deadline_ = deadline;
          while (const auto active = forks_.load()) {
            reset();
            const bool retry = yield([&] { return wait_for_change(forks_, active, deadline); });
            claim(deadline);
            if (!retry) {
              break;
            }
          }
        }
      });
    }

    void reset() {
      if (shared_) {
        with_deferred_signals([&] {
          admitted_ = shared_ = false;
          reader_deadline_ = Clock::time_point::max();
          if (--shared_pins_ == 0 && forks_.load()) {
            wake_waiters(shared_pins_);
          }
        });
      }
    }

    // Cover admission through retirement, including a signal-driven
    // exit between the two procfs queries of a remap.
    template <typename Use> void run(bool fresh, Use use) {
      if (!fresh) {
        use();
        return;
      }
      auto finish = [&] { reset(); };
      with_native_cleanup(finish, [&] {
        acquire();
        use();
      });
    }
    ForkPin(const ForkPin &) = delete;
    ForkPin &operator=(const ForkPin &) = delete;

  private:
    void claim(Clock::time_point deadline) {
      with_deferred_signals([&] {
        ++shared_pins_;
        reader_deadline_ = deadline;
        admitted_ = shared_ = true;
      });
    }
    static inline thread_local bool admitted_ = false;
    bool shared_ = false;
  };

  static void parent_after_fork() {
    if (!fork_revision_) {
      return;
    }
    with_deferred_signals([] {
      --prepared_forks_;
      fork_revision_ = 0;
      if (!--forks_) {
        wake_waiters(forks_);
      }
    });
  }

  static bool stable_after_fork() {
    prepared_forks_.store(0);
    forks_.store(0);
    shared_pins_.store(0);
    const auto revision = fork_revision_;
    fork_revision_ = 0;
    if (!revision || !fork_drained_ || revision != revision_.load()) {
      return false;
    }
    // An earlier child callback can reuse a number or take a POSIX
    // record lock on the same inode. Never retire an inherited alias
    // by number. Even closing the original file can drop the lock.
    if (markers_) {
      return false;
    }
    for (auto *first : owners_) {
      if (first) {
        return false;
      }
    }
    return true;
  }

  static void reset_lock_after_fork() {
    new (&mutex_) std::recursive_timed_mutex();
    new (&stream_mutex_) std::timed_mutex();
    installs_.store(0);
    streams_ = nullptr;
    readers_.store(0);
    for (auto &swap : stream_swaps_) {
      swap = {};
    }
    creating_ = nullptr;
    checking_sources_ = public_source_ = false;
    pending_ = nullptr;
  }

  /// create and replace invoke only native descriptor operations under mutex_.
  template <typename F> int ensure(F &&create, PrivateKfdFd *capacity = nullptr) {
    DeferCancellation guard;
    std::lock_guard lock(mutex_);
    if (get() < 0) {
      if (capacity) {
        capacity->reset();
      }
      const int fd = allocate_locked(create);
      if (fd < 0) {
        return -1;
      }
      attach(fd);
    }
    return get();
  }

  // A numeric close can itself wait for a GPU copy. A read-only
  // observer may retry a disappearing standard slot, just as for a
  // libc close. It must never wait for the close to finish.
  template <typename Open, typename Read>
  static std::optional<int> observe(const Open &open, const Read &read, bool can_wait) {
    DeferCancellation guard;
    ForkPin pin;
    PrivateKfdFd source(Mode::Busy);
    std::optional<int> result;
    // Native cleanup must also cover the open and retirement waits.
    // Forced thread exit can bypass C++ destructors at either lock.
    std::unique_lock registry(mutex_, std::defer_lock);
    DeferredSignals signals;
    int guards = 0;
    bool outer = false;
    auto finish = [&] {
      if (registry.owns_lock()) {
        signals.block();
        if (guards > 0) {
          release_stdio(guards, -1);
        }
        if (outer && creating_) {
          finish_creation();
        }
        registry.unlock();
      }
      signals.restore();
      source.reset();
      pin.reset();
    };
    with_native_cleanup(finish, [&] {
      pin.acquire(can_wait);
      if (!lock_for_reader(registry, signals)) {
        result = EAGAIN;
        return;
      }
      outer = !creating_;
      // Do not unmask until the kernel result belongs to source.
      const int fd = allocate_locked(open, Allocation::Observer, &guards);
      if (fd >= 0) {
        source.attach(fd);
      } else if (errno != EMFILE && errno != EBUSY) {
        result = errno;
      }
      release_stdio(guards, -1);
      registry.unlock();
      signals.restore();
      if (source) {
        result = read(source.get());
      }
    });
    return result;
  }

  // A factory with an external effect (e.g. clone creating a writer)
  // cannot be replayed when a reserved slot consumes its descriptor.
  template <typename F> int ensure_once(F &&create) {
    bool called = false;
    return ensure([&] {
      if (called) {
        errno = EBUSY;
        return -1;
      }
      called = true;
      return create();
    });
  }

  static bool owns(int fd) {
    std::lock_guard lock(mutex_);
    return *find(fd) != nullptr;
  }

  template <typename F> static int replace(int target, F &&invoke, int source = -1) {
    std::unique_lock lock(mutex_);
    auto **link = find(target);
    auto *owner = *link;
    if (owner && (owner->mode_ == Mode::Busy || owner->mode_ == Mode::Managed)) {
      errno = EBUSY;
      return -1;
    }
    if (owner) {
      changing_files();
    }
    int moved = -1;
    if (owner && owner->mode_ == Mode::Relocate) {
      const int saved = errno;
      moved = duplicate_locked(target, target);
      if (moved < 0 && (errno == EMFILE || errno == EINVAL)) {
        auto low = [&] {
          return host_call(libc_passthrough().fcntl, ::fcntl, target, F_DUPFD_CLOEXEC,
                           kFirstPrivate);
        };
        moved = allocate_locked(low);
      }
      if (moved < 0) {
        return -1;
      }
      errno = saved;
    }
    before_redirect(target, source);
    // Give the swap access to the original file through publication,
    // even if the calling thread exits without reporting its result.
    auto swap = [&] { return invoke(moved); };
    return finish_redirect(swap, [&](int result) {
      after_redirect(target, result >= 0);
      if (result >= 0 && owner) {
        *link = owner->next_;
        if (moved >= 0) {
          owner->insert(moved);
        }
        owner->fd_.store(moved, std::memory_order_release);
      } else if (moved >= 0) {
        const int error = errno;
        host_close_fd(moved);
        errno = error;
      }
      lock.unlock();
    });
  }

private:
  // Intrusive buckets need no allocation or static destruction. A
  // close only visits owners whose descriptor hashes to its bucket.
  static_assert(std::is_trivially_destructible_v<std::mutex>);
  // A file factory may borrow a keeper reply pair. Register its nested
  // owners under the same lock and keep the outer vacancy guard intact.
  static_assert(std::is_trivially_destructible_v<std::recursive_timed_mutex>);
  static inline constinit std::recursive_timed_mutex mutex_;
  // Advance under mutex_ before a private syscall or list edit. The
  // prepare handler samples between transactions, so a mismatch also
  // catches a transaction whose native syscall has not returned yet.
  static inline constinit std::atomic<uint64_t> revision_{1};
  static inline thread_local uint64_t fork_revision_ = 0;
  static inline thread_local bool fork_drained_ = false;
  static inline constinit std::atomic<uint32_t> forks_{0};
  static inline constinit std::atomic<uint32_t> prepared_forks_{0};
  static inline constinit std::atomic<uint32_t> shared_pins_{0};

  static inline constinit std::atomic<Clock::time_point> fork_deadline_{};
  static inline thread_local Clock::time_point reader_deadline_ = Clock::time_point::max();
  static_assert(decltype(fork_deadline_)::is_always_lock_free);
  template <typename Mutex>
  static bool lock_registry_until(std::unique_lock<Mutex> &registry, Clock::time_point deadline) {
#if defined(_GLIBCXX_USE_PTHREAD_MUTEX_CLOCKLOCK) && _GLIBCXX_USE_PTHREAD_MUTEX_CLOCKLOCK
    return registry.try_lock_until(deadline);
#else
    // Older libstdc++ converts steady deadlines to wall time for
    // pthread_mutex_timedlock. Relative futex waits stay monotonic.
    while (!registry.try_lock()) {
      const auto now = Clock::now();
      if (now >= deadline) {
        return false;
      }
      wait_for_change(forks_, forks_.load(),
                      std::min(deadline, now + std::chrono::milliseconds(1)));
    }
    return true;
#endif
  }

  // A mandatory transaction cannot time out, but it can deliver a
  // pending exit between attempts. On success the caller holds the
  // mask through the index edit and handoff to the next owner.
  template <typename Mutex>
  static bool lock_for_change(std::unique_lock<Mutex> &lock, DeferredSignals &signals,
                              bool *retry = nullptr) {
    signals.block();
    while (!lock.try_lock() &&
           !lock_registry_until(lock, Clock::now() + std::chrono::milliseconds(10))) {
      if (retry) {
        *retry = true;
        return false;
      }
      signals.restore();
      signals.block();
    }
    return true;
  }

  // A reader can instead decline a busy registry on fork. Never
  // start a second grace period for the registry.
  // If a worker is already running, leave time to retire it before
  // the runtime's fork handlers take the thread and allocator locks.
  static bool lock_for_reader(std::unique_lock<std::recursive_timed_mutex> &registry,
                              DeferredSignals &signals, bool worker = false) {
    signals.block();
    while (!registry.try_lock()) {
      // An earlier prepare callback can run on the forking thread
      // after ours timed out. Only it can now make the child run.
      if (fork_revision_) {
        return false;
      }
      if (fork_pending()) {
        return !worker && !fork_in_runtime() &&
               lock_registry_until(registry, std::min(reader_deadline_, fork_deadline_.load()));
      }
      if (lock_registry_until(registry, Clock::now() + std::chrono::milliseconds(10))) {
        return true;
      }
      signals.restore();
      signals.block();
    }
    return true;
  }

  // Only native scratch creation and reopening run here. Defer exit
  // until the stdio guards are gone, the output owns the file and
  // the registry is unlocked. A busy registry remains interruptible.
  template <typename Write> static int write_snapshot(const Write &write, bool worker = false) {
    DeferCancellation guard;
    DeferredSignals signals;
    std::unique_lock registry(mutex_, std::defer_lock);
    int result = -1;
    if (lock_for_reader(registry, signals, worker)) {
      result = write();
      registry.unlock();
    } else {
      errno = EAGAIN;
    }
    signals.restore();
    return result;
  }

  static bool wait_for_change(std::atomic<uint32_t> &count, uint32_t active,
                              std::chrono::steady_clock::time_point deadline) {
    using namespace std::chrono;
    const auto left = duration_cast<nanoseconds>(deadline - steady_clock::now()).count();
    if (left <= 0) {
      return false;
    }
    const timespec timeout{0, static_cast<long>(left)};
    const int saved = errno;
    const bool retry =
        syscall(SYS_futex, &count, FUTEX_WAIT_PRIVATE, active, &timeout, nullptr, 0) == 0 ||
        errno == EAGAIN || errno == EINTR;
    errno = saved;
    return retry;
  }
  template <typename Word> static void wake_waiters(std::atomic<Word> &count) {
    static_assert(sizeof(count) == sizeof(uint32_t));
    const int saved = errno;
    syscall(SYS_futex, &count, FUTEX_WAKE_PRIVATE, INT_MAX, nullptr, nullptr, 0);
    errno = saved;
  }

  static uint64_t changing_files() {
    const auto previous = revision_++;
    // Earlier prepare callbacks on this thread finish before the kernel
    // copies either table. Never hide a change made by another thread.
    if (fork_revision_ == previous) {
      ++fork_revision_;
    }
    return previous;
  }

  // Stamp each single-file syscall before it can change the table. On
  // failure it installed nothing. Under mutex_ we can withdraw just that
  // stamp, preserving earlier scratch files and any nested mutation.
  template <typename Open> static int acquire_one(const Open &open) {
    const auto before = changing_files();
    const int fd = open();
    if (fd < 0) {
      auto expected = before + 1;
      if (revision_.compare_exchange_strong(expected, before) && fork_revision_ == expected) {
        fork_revision_ = before;
      }
    }
    return fd;
  }

  static constexpr unsigned kBuckets = 1024;
  static inline constinit PrivateKfdFd *owners_[kBuckets]{};
  static PrivateKfdFd *&bucket(int fd) { return owners_[static_cast<unsigned>(fd) % kBuckets]; }
  static inline constinit Replacement *pending_ = nullptr;
  // Pending placeholders have no bucket entry. Count them under mutex_
  // so the child need not follow pointers into other threads' stacks.
  static inline constinit unsigned markers_ = 0;
  friend class IsolatedFileTable;
  static inline constinit std::atomic<int> installs_{0};
  static int check_redirects(unsigned last, bool (*can_copy)(unsigned));

  struct StreamClose {
    int fd;
    pthread_t thread = pthread_self();
    uint64_t closing_live_stdio = 0;
    const int original = fd;
    uint64_t high_close = 0;
    std::atomic<bool> retired{false};
    std::optional<FileIdentity> identity{};

    bool inside_libc = false;

    // Some libc allocations, such as popen's pipe, bypass open.
    // An inode change alone proves detachment only if the slot
    // started live and no other close or fixed swap intervened.
    void retire_observed() {
      if (retired.load()) {
        fd = -1;
      }
      if (closing_live_stdio && fd >= 0 && closing_live_stdio <= detached_through_[fd].load()) {
        fd = -1;
      }
    }
    void check_detached() {
      retire_observed();
      if (!closing_live_stdio || fd < 0) {
        return;
      }
      const int saved = errno;
      const auto current = file_identity(fd);
      if (!current && errno == EBADF) {
        fd = -1;
      } else {
        const auto &swap = stream_swaps_[fd];
        if (identity) {
          if (current && current != identity) {
            fd = -1;
          }
        } else if (swap.closing && swap.original && current != swap.original &&
                   swap.differs_from_source(current)) {
          // Even before the syscall returns, the swap itself can
          // install only its source. Neither possible file remains.
          fd = -1;
        }
      }
      errno = saved;
    }

    std::atomic<StreamClose *> next{nullptr};
  };
  // Only the short registration and removal use this lock. Never hold
  // it through a native stream flush, a keeper request or an RPC.
  static inline constinit std::timed_mutex stream_mutex_;
  static_assert(std::atomic<StreamClose *>::is_always_lock_free &&
                std::atomic<bool>::is_always_lock_free &&
                std::atomic<unsigned>::is_always_lock_free);
  static inline constinit std::atomic<StreamClose *> streams_{nullptr};
  static inline constinit std::atomic<unsigned> readers_{0};

  // Fixed replacements of each standard slot are serialized. Track
  // source evidence for the whole swap: a libc close can begin on
  // either side of the reservation. Two target closes, even disjoint
  // ones, could concern different files.
  struct StreamSwap {
    int source;
    std::optional<FileIdentity> incoming;
    std::optional<FileIdentity> original;
    bool closing;

    bool differs_from_source(const std::optional<FileIdentity> &current) const {
      return incoming && current && current != incoming && file_identity(source) == incoming;
    }

    void observe(int target, int fd) {
      if (!incoming || fd < 0) {
        return;
      }
      if (fd == source || (fd == target && closing)) {
        incoming.reset();
      }
      if (fd == target) {
        closing = true;
      }
    }
  };
  static inline constinit StreamSwap stream_swaps_[kFirstPrivate]{};
  static inline constinit std::atomic<uint64_t> close_serial_{0};
  // Keep evidence even after the stream record retires. A bare pipe
  // can reuse a standard slot before a native opener first samples it.
  static inline constinit std::atomic<uint64_t> detached_through_[kFirstPrivate]{};
  static inline constinit std::atomic<uint64_t> delivered_through_[kFirstPrivate]{};
  static inline constinit Replacement *creating_ = nullptr;
  static inline constinit bool observes_replacements_ = false;
  static inline constinit bool checking_sources_ = false;
  static inline constinit bool public_source_ = false;
  PrivateKfdFd *next_ = nullptr;
  Mode mode_ = Mode::Disarm;
  std::atomic<int> fd_{-1};

  // Called under mutex_ both when reserving an unlocked swap and
  // before a locked one. A swap can change the file without freeing
  // the slot. Do not infer detachment from that change.
  static void before_redirect(int fd, int source) {
    if ((fd < 0 || fd >= kFirstPrivate) && !streams_.load()) {
      return;
    }
    std::lock_guard lock(stream_mutex_);
    before_redirect_locked(fd, source);
  }

  static void before_redirect_locked(int fd, int source) {
    const int saved = errno;
    // Uninstrumented allocations such as pipe2 and socketpair can
    // reuse a detached high number. Compare the live file before a
    // swap and invalidate that evidence when changing the target.
    for (auto *s = streams_.load(); s; s = s->next) {
      if (s->fd >= kFirstPrivate && (s->fd == fd || s->fd == source) && s->identity) {
        const auto current = file_identity(s->fd);
        if (current && current != s->identity) {
          s->fd = -1;
        }
        if (s->fd == fd) {
          s->identity.reset();
        }
      }
    }
    errno = saved;
    if (fd < 0 || fd >= kFirstPrivate) {
      return;
    }
    auto &swap = stream_swaps_[fd];
    swap = {source, source >= 0 ? file_identity(source) : std::nullopt, file_identity(fd), false};
    for (auto *s = streams_.load(); s; s = s->next) {
      if (s->fd == fd) {
        s->check_detached();
        s->identity.reset();
      }
      swap.observe(fd, s->fd);
    }
    errno = saved;
  }

  // While libc flushes, it may still detach the newly installed
  // file. Compare later allocations with that file, never with the
  // one displaced by the swap. The same rule handles a failed swap.
  static void after_redirect(int fd, bool installed) {
    if ((fd < 0 || fd >= kFirstPrivate) && !streams_.load()) {
      return;
    }
    std::lock_guard lock(stream_mutex_);
    after_redirect_locked(fd, installed);
  }

  static void after_redirect_locked(int fd, bool installed) {
    if (fd >= kFirstPrivate && streams_.load()) {
      const int saved = errno;
      for (auto *s = streams_.load(); s; s = s->next) {
        if (s->fd == fd && s->high_close) {
          s->identity = file_identity(fd);
        }
      }
      errno = saved;
    }
    if (fd < 0 || fd >= kFirstPrivate || reservation(fd)) {
      return;
    }
    const int saved = errno;
    auto &swap = stream_swaps_[fd];
    for (auto *s = streams_.load(); s; s = s->next) {
      if (s->fd == fd && s->closing_live_stdio) {
        s->identity = file_identity(fd);
        if (!s->identity) {
          s->check_detached();
        } else if (installed && swap.differs_from_source(s->identity)) {
          // The installed file already detached before publication.
          s->fd = -1;
        }
      }
    }
    swap = {};
    errno = saved;
  }

  static int duplicate_locked(int fd, int first);
  static Replacement *reservation(int fd);
  static bool guard_holes(bool public_fd, bool observer);

  // A temporary standard-slot guard needs the same source and
  // target exclusion as the private factory. Disjoint swaps can proceed.
  template <typename F> static int with_pending_slots(F create, bool public_fd, bool observer) {
    const int result = guard_holes(public_fd, observer) ? create() : -1;
    finish_creation();
    return result;
  }
  static void finish_creation() {
    std::lock_guard lock(stream_mutex_);
    creating_ = nullptr;
    checking_sources_ = public_source_ = false;
  }
  static bool can_guard_stdio(bool &unstable, bool observer);
  static int guard_slots(int &guards, bool &reserved, bool observer);
  static constexpr const char *kGuard = "/proc/thread-self";
  static int release_stdio(int &guards, int fd);
  static int guard_released_slot(int fd);
  enum class Allocation { Private, Public, Observer, Single };
  template <typename F>
  static int allocate_locked(F &create, Allocation kind = Allocation::Private, int *held = nullptr);

  void attach(int fd) {
    changing_files();
    fd_.store(fd, std::memory_order_release);
    insert(fd);
  }

  void insert(int fd) {
    auto &head = bucket(fd);
    next_ = head;
    head = this;
  }

  int detach() {
    const int fd = get();
    if (fd >= 0) {
      changing_files();
      *find(fd) = next_;
      fd_.store(-1, std::memory_order_release);
    }
    return fd;
  }

  static PrivateKfdFd **find(int fd) {
    auto **link = &bucket(fd);
    while (*link && (*link)->get() != fd) {
      link = &(*link)->next_;
    }
    return link;
  }

  void take(PrivateKfdFd &other) {
    std::lock_guard lock(mutex_);
    mode_ = other.mode_;
    if (const int fd = other.get(); fd >= 0) {
      changing_files();
      *find(fd) = this;
      next_ = other.next_;
      fd_.store(fd, std::memory_order_release);
      other.fd_.store(-1, std::memory_order_release);
    }
  }

public:
  /// Retire the current file without adopting a new owner or mode.
  void reset() {
    if (get() < 0) {
      return;
    }
    DeferCancellation guard;
    // Repeated observer cleanup must never see a half-unlinked bucket
    // or close a reused number. Retire under the mask through unlock.
    with_deferred_signals([&] {
      std::lock_guard lock(mutex_);
      if (const int fd = detach(); fd >= 0) {
        const int saved = errno;
        host_close_fd(fd);
        errno = saved;
      }
    });
  }
};

/// During an unlocked fixed dup, libc can close the target without going
/// through the interposer. Keep private allocations out of that slot even
/// while Linux is flushing the displaced file after a successful swap.
class PrivateKfdFd::Replacement {
public:
  enum class Source { Tracked, Stable };
  explicit Replacement(Source source = Source::Tracked) : policy_(source) {}
  Replacement(const Replacement &) = delete;
  Replacement &operator=(const Replacement &) = delete;

  bool reserve(int source, int target, DeferredSignals *handoff = nullptr, bool *retry = nullptr) {
    return update(
        [&] {
          // Check ownership under the same lock that excludes new private
          // acquisitions. A stale FILE can free even a previously valid source.
          if (source < 0 || *find(source)) {
            errno = EBADF;
            return false;
          }
          // Mapping extent and installation must use the same file. A
          // stream inside libc may already be about to detach its number.
          if (policy_ != Source::Tracked) {
            for (auto *s = streams_.load(); s; s = s->next) {
              // pclose can still be waiting after its file detached.
              s->retire_observed();
              if (s->fd == source) {
                errno = EAGAIN;
                return false;
              }
            }
          }
          // Reserve vacant and occupied public targets alike. Both must
          // forward the syscall without locks held across a seccomp trap.
          if (target >= 0 && *find(target)) {
            target = -1;
          }
          before_redirect_locked(target, source);
          if (target >= 0) {
            const int saved = errno;
            original_ = file_identity(target);
            incoming_ = file_identity(source);
            for (auto *s = streams_.load(); s; s = s->next) {
              if (s->fd == target) {
                original_.reset();
              }
            }
            errno = saved;
          }
          source_ = source;
          target_ = target;
          next_ = pending_;
          pending_ = this;
          return true;
        },
        handoff, retry);
  }

  bool linked() const { return source_ >= 0; }

  bool unlocked() const { return target_ >= 0; }

  void returned() { returned_.store(true, std::memory_order_release); }

  // The syscall has returned. Retire only a placeholder identified
  // independently of the slot. Sampling the file after allocation could
  // capture the application's duplicate, even before dup3 returns.
  bool complete() {
    if (target_ < 0) {
      return false;
    }
    std::lock_guard lock(mutex_);
    kernel_done_ = true;
    if (!marker_[0]) {
      return false;
    }
    char path[64], name[96];
    std::snprintf(path, sizeof(path), "/proc/self/fd/%d", target_);
    const auto n = host_call(libc_passthrough().readlink_fn, ::readlink, path, name, sizeof(name));
    if (n < 0 || static_cast<size_t>(n) != std::strlen(marker_) ||
        std::memcmp(name, marker_, n) != 0) {
      return false;
    }
    host_close_fd(target_);
    return true;
  }

  bool finish(bool installed = false) {
    if (!linked()) {
      return false;
    }
    return update([&] {
      auto **link = &pending_;
      while (*link != this) {
        link = &(*link)->next_;
      }
      *link = next_;
      source_ = -1;
      if (marker_[0]) {
        // Linux may have copied the placeholder before retirement and
        // copied this count afterward. Invalidate any such sample.
        changing_files();
        --markers_;
      }
      after_redirect_locked(target_, installed);
      if (policy_ == Source::Stable || waiter_) {
        ++released_;
        wake_waiters(released_);
      }
      return true;
    });
  }

  // List updates hold both the interposer lifecycle and registry locks.
  // Route readers hold the former, allocators the latter.
  static bool blocks(int target, int source, bool caller_only = false) {
    for (auto *p = pending_; p; p = p->next_) {
      if (p->conflicts(target, source) &&
          (!caller_only || pthread_equal(p->caller_, pthread_self()))) {
        return true;
      }
    }
    return false;
  }

  // The caller has checked for a conflict under lifecycle. Publish
  // interest before unlocking so every conflicting redirect wakes us.
  static void await_change(int target, int source, bool closing,
                           std::unique_lock<std::mutex> &lifecycle, DeferredSignals &signals,
                           const DeferCancellation *guard = nullptr) {
    for (auto *p = pending_; p; p = p->next_) {
      if (p->conflicts(target, source)) {
        p->waiter_ = true;
      }
    }
    const auto before = released_.load();
    lifecycle.unlock();
    if (guard) {
      // Numeric close is cancellable. Bound the raw futex wait so a
      // pending cancellation is noticed even without another publication.
      guard->allow(
          [&] {
            wait_for_change(before, signals, true);
            pthread_testcancel();
            return 0;
          },
          [] {});
    } else {
      wait_for_change(before, signals, closing);
    }
    lifecycle.lock();
  }

private:
  bool conflicts(int target, int source) const {
    return target == source_ || (target_ >= 0 && (target == target_ || source == target_));
  }

  // The futex rejects a wake that raced the unlock. A handler can
  // return or exit without unwinding through a noexcept atomic wait.
  static void wait_for_change(uint32_t before, DeferredSignals &signals, bool closing = false) {
    signals.restore();
    const timespec retry{0, 1'000'000};
    syscall(SYS_futex, &released_, FUTEX_WAIT_PRIVATE, before, closing ? &retry : nullptr, nullptr,
            0);
    signals.block();
  }

  // Stream registration and list membership must change together.
  // The stream wait may deliver a signal while the registry is ours.
  template <typename Change>
  static bool update(const Change &change, DeferredSignals *handoff = nullptr,
                     bool *retry = nullptr) {
    DeferredSignals local;
    auto &signals = handoff ? *handoff : local;
    std::unique_lock registry(mutex_, std::defer_lock);
    if (!lock_for_change(registry, signals, retry)) {
      local.restore();
      return false;
    }
    auto unlock = [&] { registry.unlock(); };
    bool result;
    with_native_cleanup(unlock, [&] {
      std::unique_lock streams(stream_mutex_, std::defer_lock);
      result = lock_for_change(streams, signals, retry) && change();
    });
    local.restore();
    return result;
  }

  friend class PrivateKfdFd;
  const pthread_t caller_ = pthread_self();
  const Source policy_;
  static inline constinit std::atomic<uint32_t> released_{0};
  int source_ = -1;
  int target_ = -1;
  bool kernel_done_ = false;
  bool waiter_ = false; // under lifecycle
  std::atomic<bool> returned_{false};
  // Under stream_mutex_. A target that never detached and now
  // matches a distinct source proves Linux installed the swap.
  std::optional<FileIdentity> original_, incoming_;
  bool returned_before_create_ = false;
  char marker_[96]{};
  Replacement *next_ = nullptr;
};

// capture_table excludes further swaps. Earlier unlocked swaps can
// still install one of these sources. Check them before checking the
// targets. A close can only remove a file while new opens are excluded.
inline int PrivateKfdFd::check_redirects(unsigned last, bool (*can_copy)(unsigned)) {
  for (auto *p = pending_; p; p = p->next_) {
    if (p->target_ >= 0 && static_cast<unsigned>(p->target_) <= last &&
        !p->returned_.load(std::memory_order_acquire) && !can_copy(p->source_)) {
      return EBUSY;
    }
  }
  return 0;
}

inline int PrivateKfdFd::duplicate_locked(int fd, int first) {
  if (first < kFirstPrivate) {
    first = kFirstPrivate;
  }
  for (auto *p = pending_; p; p = p->next_) {
    const int last = p->returned_.load(std::memory_order_acquire)
                         ? p->target_
                         : std::max(p->target_, p->source_);
    if (last == INT_MAX) {
      errno = EMFILE;
      return -1;
    }
    if (last >= first) {
      first = last + 1;
    }
  }
  return acquire_one(
      [&] { return host_call(libc_passthrough().fcntl, ::fcntl, fd, F_DUPFD_CLOEXEC, first); });
}

inline PrivateKfdFd::Replacement *PrivateKfdFd::reservation(int fd) {
  for (auto *p = pending_; p; p = p->next_) {
    if (fd >= 0 && p->target_ == fd && !p->kernel_done_) {
      return p;
    }
  }
  return nullptr;
}

template <typename F> int PrivateKfdFd::close_stream(int fd, F invoke, bool libc_stream) {
  DeferCancellation guard;
  StreamClose stream{fd};
  DeferredSignals signals;
  signals.block();
  for (;;) {
    // Do not let libc remove a standard-slot guard during a private
    // factory. Release the registry before any FILE lock or flush.
    std::unique_lock stdio(mutex_, std::defer_lock);
    if (fd >= 0 && fd < kFirstPrivate) {
      stdio.lock();
      const int saved = errno;
      const auto current = file_identity(fd);
      stream.closing_live_stdio = !current && errno == EBADF ? 0 : ++close_serial_;
      if (stream.closing_live_stdio && !reservation(fd)) {
        stream.identity = current;
      }
      errno = saved;
    }
    std::unique_lock lock(stream_mutex_);
    if (libc_stream) {
      bool reserved = false;
      for (auto *slot = pending_; slot; slot = slot->next_) {
        if (slot->policy_ == Replacement::Source::Tracked || slot->source_ != fd) {
          continue;
        }
        if (pthread_equal(slot->caller_, pthread_self())) {
          lock.unlock();
          if (stdio.owns_lock()) {
            stdio.unlock();
          }
          signals.restore();
          errno = EBUSY;
          return -1;
        }
        reserved = true;
      }
      if (reserved) {
        const auto before = Replacement::released_.load();
        lock.unlock();
        if (stdio.owns_lock()) {
          stdio.unlock();
        }
        Replacement::wait_for_change(before, signals);
        continue;
      }
    }
    auto *p = creating_;
    while (p && (checking_sources_ || p->target_ != fd) && p->source_ != fd) {
      p = p->next_;
    }
    if (!p) {
      // A pclose still waiting on its child may have already
      // detached. Respect evidence of reuse before invalidating
      // the observations of two truly overlapping closes.
      if (fd >= 0 && fd < kFirstPrivate) {
        for (auto *s = streams_.load(); s; s = s->next) {
          if (s->fd == fd) {
            s->check_detached();
          }
          const auto delivered = delivered_through_[fd].load();
          if (s->fd == fd && s->inside_libc && s->closing_live_stdio &&
              s->closing_live_stdio <= delivered && delivered < stream.closing_live_stdio) {
            s->fd = -1;
          }
          if (s->fd == fd) {
            s->closing_live_stdio = stream.closing_live_stdio = 0;
          }
        }
      }
      for (int target = 0; target < kFirstPrivate; ++target) {
        stream_swaps_[target].observe(target, fd);
      }
      for (auto *slot = pending_; slot; slot = slot->next_) {
        if (slot->target_ == fd) {
          slot->original_.reset();
        }
      }
      if (fd >= kFirstPrivate && libc_stream) {
        const int saved = errno;
        // The identity sample already tells us if the slot is
        // vacant. Do not issue an extra fcntl under the mask.
        stream.identity = file_identity(fd);
        if (stream.identity || errno != EBADF) {
          stream.high_close = ++close_serial_;
        }
        errno = saved;
      }
      stream.inside_libc = libc_stream;
      stream.next = streams_.load();
      streams_ = &stream;
      break;
    }
    // The factory holds mutex_ from the final hole check to adoption.
    // Wait only for a matching slot, without holding the stream lock.
    lock.unlock();
    std::lock_guard wait(mutex_);
  }
  auto remove = [&] {
    std::lock_guard lock(stream_mutex_);
    auto *link = &streams_;
    while (link->load() != &stream) {
      link = &link->load()->next;
    }
    link->store(stream.next.load());
    while (readers_.load()) {
      syscall(SYS_sched_yield);
    }
  };
  const int result = guard.allow(signals, invoke, remove);
  remove();
  signals.restore();
  return result;
}

inline bool PrivateKfdFd::guard_holes(bool public_fd, bool observer) {
  const auto &host = libc_passthrough();
  bool required = false;
  bool targets = false;
  for (auto *p = pending_; p; p = p->next_) {
    p->returned_before_create_ = p->returned_.load(std::memory_order_acquire);
    if (!p->kernel_done_ && (!p->returned_before_create_ || !public_fd)) {
      required = true;
      targets |= p->target_ >= 0;
    }
  }
  if (!required) {
    return true;
  }

  // A private file (even a temporary marker) in a vacated source
  // slot could escape through the kernel swap. Exclude new stream
  // closes before checking the sources and before creating scratch.
  {
    std::lock_guard lock(stream_mutex_);
    bool exposed_source = false;
    bool exposed_target = false;
    for (auto *p = pending_; p; p = p->next_) {
      if (p->returned_before_create_) {
        continue;
      }
      bool source_may_detach = false;
      for (auto *s = streams_.load(); s; s = s->next) {
        s->retire_observed();
        source_may_detach |= s->fd == p->source_;
        exposed_target |= s->fd >= 0 && s->fd == p->target_;
      }
      if (!file_identity(p->source_)) {
        if (errno != EBADF) {
          return false;
        }
        source_may_detach = true;
      }
      // Only the source exclusion can end early. Route publication
      // and the reservation on the target still wait for the caller.
      if (source_may_detach && !(p->original_ && p->incoming_ && p->original_ != p->incoming_ &&
                                 file_identity(p->target_) == p->incoming_)) {
        exposed_source = true;
      }
      if (p->target_ >= 0) {
        exposed_target |= !file_identity(p->target_);
      }
    }
    if (exposed_source && (!public_fd || exposed_target)) {
      errno = EBUSY;
      return false;
    }
    creating_ = pending_;
    // A public file can be a genuine new source. All targets are
    // occupied and fenced here, so no private marker is needed.
    public_source_ = exposed_source;
    if (exposed_source || !targets) {
      return true;
    }
    // A target close may still complete during scratch creation.
    // Only the source is fenced until the final target check.
    checking_sources_ = true;
  }

  // Even if a target looks occupied, Linux can already have swapped it
  // and libc can free it next. Establish capacity outside the reservations
  // before issuing an untagged allocation. At EMFILE only an independently
  // identifiable file can ever take the last slot.
  // Even a temporary marker must not race libc closing a standard
  // stream. A flush onto a marker in a vacant slot must still fail.
  bool readonly = false;
  if (!can_guard_stdio(readonly, observer)) {
    return false;
  }
  for (int fd = 0; fd < kFirstPrivate; ++fd) {
    readonly |= reservation(fd) || !file_identity(fd);
  }
  unsigned long long nonce[2];
  const auto n = host_call(host.getrandom, ::getrandom, nonce, sizeof(nonce), 0u);
  if (n != sizeof(nonce)) {
    if (n >= 0) {
      errno = EIO;
    }
    return false;
  }
  char label[64];
  std::snprintf(label, sizeof(label), "rocjitsu-pending-%016llx%016llx", nonce[0], nonce[1]);
  const char *prefix = "/memfd:";
  const auto remember = [&](int fd) {
    auto *p = reservation(fd);
    if (!p || (public_fd && p->returned_before_create_)) {
      return false;
    }
    if (!p->marker_[0]) {
      ++markers_;
    }
    std::snprintf(p->marker_, sizeof(p->marker_), "%s%s (deleted)", prefix, label);
    return true;
  };
  int scratch;
  do {
    scratch = readonly ? -1 : acquire_one([&] {
      return host_call(host.memfd_create, ::memfd_create, label, MFD_CLOEXEC);
    });
    if (readonly || (scratch < 0 && errno == ENOSYS)) {
      // Keep the tag independent of the returned number on hosts
      // without memfd_create. O_EXCL prevents replacing an existing file.
      prefix = "/dev/shm/";
      char path[96];
      std::snprintf(path, sizeof(path), "%s%s", prefix, label);
      scratch = acquire_one([&] {
        return host_call(host.openat, ::openat, AT_FDCWD, path,
                         O_CREAT | O_EXCL | O_RDONLY | O_CLOEXEC, 0600);
      });
      if (scratch >= 0) {
        syscall(SYS_unlinkat, AT_FDCWD, path, 0);
      }
    }
    if (scratch < 0) {
      return false;
    }
  } while (remember(scratch));

  {
    std::lock_guard lock(stream_mutex_);
    for (auto *s = streams_.load(); s; s = s->next) {
      s->retire_observed();
      auto *p = reservation(s->fd);
      if (p && !p->returned_before_create_ && !descriptor_absent(s->fd)) {
        // A close still in libc can detach this number at any time.
        host_close_fd(scratch);
        errno = EBUSY;
        return false;
      }
    }
    checking_sources_ = false;
  }

  // A factory can allocate several fds, such as a keeper socket and
  // the backing it delivers. Protect higher holes as well as the first.
  for (auto *p = pending_; p; p = p->next_) {
    if (p->target_ < 0 || p->kernel_done_ || (public_fd && p->returned_before_create_) ||
        !descriptor_absent(p->target_)) {
      continue;
    }
    const int fd = host_call(host.fcntl, ::fcntl, scratch, F_DUPFD_CLOEXEC, p->target_);
    if (fd >= 0 && !remember(fd)) {
      host_close_fd(fd);
    }
  }
  host_close_fd(scratch);
  return true;
}

// A simple close can complete independently. A libc stream can
// wait for other threads both before and after detachment. Keep a
// single live stream registered, but treat the slot like an open
// reservation that can disappear between the scan and acquisition.
// A factory returning that slot proves that the stream detached.
inline bool PrivateKfdFd::can_guard_stdio(bool &unstable, bool observer) {
  for (;;) {
    std::unique_lock lock(stream_mutex_);
    bool closing = false;
    for (auto *s = streams_.load(); s; s = s->next) {
      if (s->fd < 0 || s->fd >= kFirstPrivate) {
        continue;
      }
      s->check_detached();
      if (s->fd < 0) {
        continue;
      }
      // A recursive or ambiguous close has no independent detachment
      // we can observe. In particular, pclose may be waiting for a
      // child after two overlapping closes invalidated its stamp.
      if (!s->closing_live_stdio || (!observer && pthread_equal(s->thread, pthread_self()))) {
        errno = EBUSY;
        return false;
      }
      if (s->inside_libc || observer) {
        unstable = true;
      } else {
        closing = true;
      }
    }
    if (!closing) {
      return true;
    }
    // A numeric close can enter the kernel and unregister without
    // acquiring the file registry.
    lock.unlock();
    usleep(100);
  }
}

// Unbounded factories (notably SCM_RIGHTS) use the first vacancy.
// Fill vacancies with non-writable files. A native embedding host
// serializes changes to vacant slots with operations that acquire files.
inline int PrivateKfdFd::guard_slots(int &guards, bool &reserved, bool observer) {
  if (!can_guard_stdio(reserved, observer)) {
    return -1;
  }
  const auto &host = libc_passthrough();
  // A keeper reply needs guarded stdio even when statx is unavailable.
  // In that case the file status flags suffice to show occupancy. Avoid
  // F_GETFD here too, since the caller may handle traps on that command.
  auto occupied = [&](int fd) {
    if (file_identity(fd)) {
      return true;
    }
    return errno != EBADF && host_call(host.fcntl, ::fcntl, fd, F_GETFL) >= 0;
  };
  for (int i = 0; i < kFirstPrivate; ++i) {
    if (occupied(i)) {
      continue;
    }
    if (errno != EBADF) {
      return release_stdio(guards, -1);
    }
    int slot;
    with_deferred_signals([&] {
      slot = acquire_one([&] {
        return host_call(host.openat, ::openat, AT_FDCWD, kGuard, O_PATH | O_CLOEXEC, 0);
      });
      if (slot >= 0) {
        if (slot == i || (slot < i && reserved)) {
          guards |= 1 << slot;
        } else {
          host_close_fd(slot);
        }
      }
    });
    if (slot < 0) {
      return release_stdio(guards, -1);
    }
    if (slot < i && reserved) {
      --i;
      continue;
    }
    if (slot != i) {
      // A kernel open can reserve a number before installing its file.
      // If it fails later the slot becomes vacant without a close.
      if (!occupied(i)) {
        // The lowest-free-slot open skipped this number. Linux can
        // reserve it throughout a FIFO wait. Don't prevent unrelated
        // GPU operations. Recheck the factory result before publishing.
        if (slot > i && errno == EBADF) {
          reserved = true;
          continue;
        }
        errno = EBUSY;
        return release_stdio(guards, -1);
      }
    } else {
      // mutex_ excludes new standard closes through this exact-slot
      // open. A later factory may see the guard instead of a vacancy.
      retire_detached(slot, before_open());
    }
  }
  return 0;
}

inline int PrivateKfdFd::release_stdio(int &guards, int fd) {
  // A stream already inside libc may have detached a number while
  // the factory ran. Move that file before publishing any owner.
  if (fd >= 0 && fd < kFirstPrivate) {
    const int low = fd;
    fd = host_call(libc_passthrough().fcntl, ::fcntl, low, F_DUPFD_CLOEXEC, kFirstPrivate);
    const int error = errno;
    host_close_fd(low);
    errno = error;
  }
  const int error = errno;
  for (int i = 0; i < kFirstPrivate; ++i) {
    if (guards & (1 << i)) {
      // A native range close can release the guard even in an
      // interposed process. Require the creating thread's O_PATH
      // directory, not just a reused number or another O_PATH.
      const int flags = host_call(libc_passthrough().fcntl, ::fcntl, i, F_GETFL);
      struct stat current {
      }, expected{};
      if (flags < 0 || !(flags & O_PATH) || syscall(SYS_fstat, i, &current) != 0 ||
          syscall(SYS_newfstatat, AT_FDCWD, kGuard, &expected, 0) != 0 ||
          current.st_dev != expected.st_dev || current.st_ino != expected.st_ino) {
        guards &= ~(1 << i);
        continue;
      }
      with_deferred_signals([&] {
        guards &= ~(1 << i);
        host_close_fd(i);
      });
    }
  }
  errno = error;
  return fd;
}

// A native open or closing stream released a slot during acquisition.
// Atomically replace the unpublished file with a non-writable guard.
// Closing it first would race the next open for the same hole.
inline int PrivateKfdFd::guard_released_slot(int fd) {
  const auto &host = libc_passthrough();
  const int guard = host_call(host.openat, ::openat, AT_FDCWD, kGuard, O_PATH | O_CLOEXEC, 0);
  const int result = guard < 0 ? -1 : host_call(host.dup3, ::dup3, guard, fd, O_CLOEXEC);
  const int error = errno;
  if (guard >= 0) {
    host_close_fd(guard);
  }
  if (result < 0) {
    host_close_fd(fd);
  }
  errno = error;
  return result;
}

template <typename F> int PrivateKfdFd::allocate_locked(F &factory, Allocation kind, int *held) {
  const bool public_fd = kind == Allocation::Public;
  const bool observer = kind == Allocation::Observer;
  // General factories may install multiple files even on failure.
  const bool single = observer || kind == Allocation::Single;
  if (!single) {
    changing_files();
  }
  const auto create = [&] {
    if (public_fd) {
      return factory();
    }
    bool reserved = false;
    int local = 0;
    int &guards = held ? *held : local;
    if (guard_slots(guards, reserved, observer) < 0) {
      return -1;
    }
    for (;;) {
      const int fd = single ? acquire_one(factory) : factory();
      if (!observes_replacements_ && !reserved && fd >= 0 && fd < kFirstPrivate) {
        // An unobserved close raced the factory. The host may already
        // have redirected this number. Release only the known guards.
        errno = EBUSY;
        return release_stdio(guards, -1);
      }
      if (reserved && fd >= 0 && fd < kFirstPrivate) {
        retire_detached(fd, before_open());
        // Publish each successful substitution to the observer's cleanup.
        int slot;
        with_deferred_signals([&] {
          slot = guard_released_slot(fd);
          if (slot >= 0) {
            guards |= 1 << fd;
          }
        });
        if (slot < 0) {
          return release_stdio(guards, -1);
        }
        continue;
      }
      // The observer must publish the high descriptor before removing
      // any guards, even if a racing close required relocation.
      if (held && fd >= 0) {
        int none = 0;
        return release_stdio(none, fd);
      }
      return release_stdio(guards, fd);
    }
  };
  if (creating_) {
    // A public token factory can first need a private keeper pair.
    // Only the public file itself may become a new source.
    if (public_source_ && !public_fd) {
      errno = EBUSY;
      return -1;
    }
    return create();
  }
  while (pending_) {
    const int fd = with_pending_slots(create, public_fd, observer);
    auto *slot = reservation(fd);
    if (!slot || (public_fd && slot->returned_before_create_)) {
      return fd;
    }
    // A libc close raced the vacancy check. Undo the allocation only
    // when the fixed dup could no longer install a file over it.
    if (slot->returned_before_create_) {
      host_close_fd(fd);
    }
  }
  return create();
}

// Callers serialize borrowing and removal. An idle allocation can move, but a
// numeric fd passed to a host operation must stay put until it returns.
class BorrowBacking {
public:
  explicit BorrowBacking(PrivateKfdFd &fd) : owner_(fd) {
    owner_.set_mode(PrivateKfdFd::Mode::Busy);
  }
  BorrowBacking(const BorrowBacking &) = delete;
  BorrowBacking &operator=(const BorrowBacking &) = delete;
  ~BorrowBacking() { reset(); }
  void reset() {
    if (active_) {
      owner_.set_mode(PrivateKfdFd::Mode::Relocate);
      active_ = false;
    }
  }
  int get() const { return owner_.get(); }

private:
  PrivateKfdFd &owner_;
  bool active_ = true;
};

// At EMFILE use the same address space with a private file table.
// Preserve at most one source and never enter the process descriptor
// registry from the callback. Return an errno value to the caller.
class IsolatedFileTable {
  friend class PrivateKfdFd;

public:
  explicit IsolatedFileTable(uintptr_t avoid = 0, size_t length = 0)
      : avoid_(avoid), length_(length) {}
  enum class Purpose { VmQuery };
  explicit IsolatedFileTable(Purpose) : avoid_(0), length_(0), vm_query_(true) {}
  bool active() const { return saved_cancel_state_ >= 0; }

  bool overlaps(uintptr_t start, size_t size) const {
    if (stack_ == MAP_FAILED || !size) {
      return false;
    }
    const auto base = reinterpret_cast<uintptr_t>(stack_);
    return base < start ? start - base < kBytes : base - start < size;
  }

  // Wrap borrowed stack frames as well as the outer owner. Native
  // exit must finish the request before either frame disappears.
  template <typename Use> auto protect(const Use &use) -> decltype(use()) {
    decltype(use()) result;
    auto abandon = [&] { reset(); };
    with_exit_cleanup(abandon, [&] { result = use(); });
    return result;
  }

  // The owning scope must retire the worker while cleanup is still
  // armed. Borrowers use protect() so later rechecks can reuse it.
  template <typename Use> auto run(const Use &use) -> decltype(use()) {
    return protect([&] {
      auto result = use();
      reset();
      return result;
    });
  }

  // The caller owns the worker until destruction. Start it before
  // acquiring the host mapping lock. Later calls only wake it.
  int start(int keep) {
    int saved;
    pthread_setcancelstate(PTHREAD_CANCEL_DISABLE, &saved);
    pthread_attr_t attr;
    int error = pthread_attr_init(&attr);
    if (error) {
      pthread_setcancelstate(saved, nullptr);
      return error;
    }
    // Keep the slot claim, stack setup and creation or rollback
    // together. A worker inherits this mask from its caller.
    sigset_t blocked, previous;
    sigfillset(&blocked);
    error = pthread_sigmask(SIG_SETMASK, &blocked, &previous);
    const bool masked = !error;
    if (masked) {
      error = prepare_stack(attr, previous, blocked);
    }
    if (!error && keep < 0) {
      error = pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_DETACHED);
    }
    if (!error) {
      auto &w = workers_[slot_];
      w.work_.store(Idle);
      error = pthread_create(
          &w.thread_, &attr,
          [](void *arg) -> void * {
            auto &self = *static_cast<Worker *>(arg);
            while (self.wait_while(Idle) == Requested) {
              self.result_ = self.task_(self.arg_);
              self.arg_ = nullptr;
              self.post(Idle);
            }
            if (self.work_.load() == Retire) {
              self.retired_tid_.store(static_cast<pid_t>(syscall(SYS_gettid)));
            }
            return nullptr;
          },
          &w);
    }
    pthread_attr_destroy(&attr);
    if (error) {
      release_stack();
      if (masked) {
        pthread_sigmask(SIG_SETMASK, &previous, nullptr);
      }
      pthread_setcancelstate(saved, nullptr);
      return error;
    }
    reader_ = keep < 0;
    saved_cancel_state_ = saved;
    // Unmasking can immediately deliver a signal that exits this
    // thread. Establish ownership and arm cleanup before that call.
    return protect([&] {
      pthread_sigmask(SIG_SETMASK, &previous, nullptr);
      const int status = capture_table(keep);
      if (status) {
        reset();
      }
      return status;
    });
  }

  template <typename Use> int call(const Use &use) {
    return protect([&] {
      auto &w = workers_[slot_];
      w.arg_ = &use;
      w.task_ = [](const void *arg) { return (*static_cast<const Use *>(arg))(); };
      w.post(Requested);
      w.wait_while(Requested);
      return w.result_;
    });
  }

  int deliver_snapshot(PrivateKfdFd &output, const char *path) {
    return protect([&] {
      return PrivateKfdFd::write_snapshot(
          [&] {
            return output.receive_public([&] {
              return static_cast<int>(syscall(SYS_openat, AT_FDCWD, path, O_RDONLY | O_CLOEXEC, 0));
            });
          },
          true);
    });
  }

  ~IsolatedFileTable() { reset(); }

  void reset() {
    if (!active()) {
      return;
    }
    const int saved = errno;
    // Don't interrupt the join or deliver signals between releasing
    // the thread and retiring its storage.
    sigset_t blocked, previous;
    sigfillset(&blocked);
    const bool masked = pthread_sigmask(SIG_SETMASK, &blocked, &previous) == 0;
    auto &w = workers_[slot_];
    if (w.work_.load() == Requested) {
      // Exit may interrupt post before it wakes the worker. Finish
      // the request while its arguments and result still exist.
      PrivateKfdFd::wake_waiters(w.work_);
      w.wait_while(Requested);
    }
    if (reader_) {
      // Even after the kernel task exits, an instrumented pthread_join
      // can wait for a fork that needs this caller to drain a pipe.
      // Detach at creation. Keep exclusive ownership while the worker
      // stops, but stop waiting as soon as a fork needs this reader.
      w.retired_tid_.store(0);
      w.post(Retire);
      const auto process = getpid();
      const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(100);
      while (!PrivateKfdFd::forks_.load() && std::chrono::steady_clock::now() < deadline) {
        const int error = exit_status(slot_, process);
        if (error == ESRCH) {
          release_stack();
          break;
        }
        if (error && error != EINTR) {
          break;
        }
        syscall(SYS_sched_yield);
      }
      if (stack_ != MAP_FAILED) {
        // LeakSanitizer scans the image, including the guard page.
        syscall(SYS_mprotect, stack_, static_cast<size_t>(getpagesize()), PROT_READ);
        stack_ = MAP_FAILED;
        owners_[slot_].store(-process);
        if (vm_query_) {
          PrivateKfdFd::wake_waiters(owners_[slot_]);
        }
      }
    } else {
      w.post(Stop);
      pthread_join(w.thread_, nullptr);
      release_stack();
    }
    const int state = saved_cancel_state_;
    saved_cancel_state_ = -1;
    if (masked) {
      pthread_sigmask(SIG_SETMASK, &previous, nullptr);
    }
    pthread_setcancelstate(state, nullptr);
    errno = saved;
  }

private:
  // A single caller submits at most one request. Publishing Idle
  // means the worker no longer refers to the callable. Wait directly
  // because libstdc++ can terminate on forced unwind from a semaphore.
  enum : uint32_t { Idle, Requested, Stop, Retire };

  // Only a Requested worker borrows application storage. Idle and
  // stopped workers touch only this persistent command slot.
  class Worker {
  public:
    void post(uint32_t state) {
      work_.store(state);
      PrivateKfdFd::wake_waiters(work_);
    }

    uint32_t wait_while(uint32_t expected) {
      uint32_t state;
      while ((state = work_.load()) == expected) {
        syscall(SYS_futex, &work_, FUTEX_WAIT_PRIVATE, expected, nullptr, nullptr, 0);
      }
      return state;
    }

    pthread_t thread_{};
    std::atomic<pid_t> retired_tid_{0};
    std::atomic<uint32_t> work_{Idle};
    const void *arg_ = nullptr;
    int (*task_)(const void *) = nullptr;
    int result_ = 0;
  };

  int capture_table(int keep) {
    DeferredSignals signals;
    std::unique_lock registry(PrivateKfdFd::mutex_, std::defer_lock);
    if (keep < 0) {
      if (!PrivateKfdFd::lock_for_reader(registry, signals, true)) {
        signals.restore();
        return EAGAIN;
      }
    } else {
      signals.block();
      registry.lock();
    }
    int result;
    auto unlock = [&] { registry.unlock(); };
    with_exit_cleanup(unlock, [&] {
      signals.restore();
      result = call([&] { return isolate(keep); });
      signals.block();
    });
    registry.unlock();
    signals.restore();
    return result;
  }

  // A different thread can fill any existing hole during a fixed
  // replacement. Reserve virtual stack space in the loaded image,
  // before the application creates such holes. Only active workers
  // touch it. Mapping and keeper operations never wait for a slot.
  // Reserve one for VM queries. They only read procfs and can wait
  // for each other without waiting for a mapping or keeper request.
  static constexpr size_t kSlots = 16;
  static constexpr size_t kBytes = 2U << 20;
  alignas(65536) static inline unsigned char stacks_[kSlots][kBytes];
  static Worker workers_[kSlots];
  // Positive PID while in use, negative PID until the retired task exits.
  static inline constinit std::atomic<pid_t> owners_[kSlots]{};

  int prepare_stack(pthread_attr_t &attr, const sigset_t &previous, const sigset_t &blocked) {
    const auto process = getpid();
    const size_t page = static_cast<size_t>(getpagesize());
    constexpr size_t reader = kSlots - 1;
    for (size_t i = vm_query_ ? reader : 0; i < (vm_query_ ? kSlots : reader);) {
      // An unused-context fork can inherit leases held by threads
      // that do not exist in the child.
      auto owner = owners_[i].load();
      if (owner == -process) {
        if (!PrivateKfdFd::forks_.load() && reclaim_retired(i, process)) {
          continue;
        }
        if (vm_query_) {
          return EAGAIN;
        }
        ++i;
        continue;
      }
      if (owner == process || !owners_[i].compare_exchange_strong(owner, process)) {
        if (vm_query_) {
          // No claim yet. Keep exit possible while a different
          // query owns the slot, outside a noexcept atomic wait.
          pthread_sigmask(SIG_SETMASK, &previous, nullptr);
          syscall(SYS_futex, &owners_[i], FUTEX_WAIT_PRIVATE, process, nullptr, nullptr, 0);
          if (int error = pthread_sigmask(SIG_SETMASK, &blocked, nullptr)) {
            return error;
          }
        } else {
          ++i;
        }
        continue;
      }
      slot_ = i;
      stack_ = stacks_[i];
      if (overlaps(avoid_, length_)) {
        release_stack();
        return ENOMEM;
      }
      syscall(SYS_madvise, stack_, kBytes, MADV_NOHUGEPAGE);
      if (syscall(SYS_mprotect, stack_, page, PROT_NONE) != 0) {
        return errno;
      }
      return pthread_attr_setstack(&attr, stacks_[i] + page, kBytes - page);
    }
    return EAGAIN;
  }

  static int exit_status(size_t slot, pid_t process) {
    const auto tid = workers_[slot].retired_tid_.load();
    return tid > 0 && syscall(SYS_tgkill, process, tid, 0) < 0 ? errno : 0;
  }

  static bool reclaim_retired(size_t slot, pid_t process) {
    // The detached worker still uses the supplied stack in libc and
    // sanitizer thread teardown. Only ESRCH proves it has left the
    // thread group. A reused TID or a denied probe delays reclamation.
    bool reclaimed = false;
    with_deferred_signals([&] {
      auto retired = -process;
      if (!owners_[slot].compare_exchange_strong(retired, process)) {
        reclaimed = true; // Recheck the new owner.
        return;
      }
      if (exit_status(slot, process) == ESRCH) {
        release_slot(slot);
        reclaimed = true;
      } else {
        owners_[slot].store(-process);
        if (slot == kSlots - 1) {
          PrivateKfdFd::wake_waiters(owners_[slot]);
        }
      }
    });
    return reclaimed;
  }

  static void release_slot(size_t slot) {
    const size_t page = static_cast<size_t>(getpagesize());
    syscall(SYS_mprotect, stacks_[slot], page, PROT_READ | PROT_WRITE);
    syscall(SYS_madvise, stacks_[slot], kBytes, MADV_DONTNEED);
    owners_[slot].store(0);
    if (slot == kSlots - 1) {
      PrivateKfdFd::wake_waiters(owners_[slot]);
    }
  }

  void release_stack() {
    if (stack_ != MAP_FAILED) {
      stack_ = MAP_FAILED;
      release_slot(slot_);
    }
  }

  const uintptr_t avoid_;
  const size_t length_;
  const bool vm_query_ = false;
  void *stack_ = MAP_FAILED;
  size_t slot_ = 0;

  // Linux may copy whole words of the descriptor bitmap, including
  // the first word even for an empty range. Dropping a copy calls
  // ->flush. Do not make an unrelated FUSE or network file wait for
  // writeback. The slow path is optional on unfamiliar filesystems.
  static bool can_copy(unsigned fd) {
    // O_PATH has no filesystem flush operation, even on a mount
    // whose ordinary files the worker must leave alone.
    const long flags = syscall(SYS_fcntl, fd, F_GETFL);
    if (flags >= 0 && (flags & O_PATH)) {
      return true;
    }
    // The statmount ABI uses a 32-byte request and a 512-byte
    // reply. Use it even when the build headers predate BY_FD.
    struct {
      uint32_t size, fd;
      uint64_t id, mask, ns;
    } req{32, fd, 0, 1 /* STATMOUNT_SB_BASIC */, 0};
    uint64_t mount[64]{};
    if (syscall(SYS_statmount, &req, mount, sizeof(mount), 1U /* STATMOUNT_BY_FD */) == 0) {
      return (mount[1] & 1) && local_filesystem(static_cast<unsigned>(mount[3])) &&
             safe_file_type(fd, false, static_cast<unsigned>(mount[3]) == DEVPTS_SUPER_MAGIC);
    }
    if (errno == EBADF) {
      return true;
    }

    // Anonymous mounts have no mount ID. Avoid fstatfs even on
    // older kernels: it can contact a blocked filesystem server.
    char path[64], name[64]{};
    std::snprintf(path, sizeof(path), "/proc/thread-self/fd/%u", fd);
    if (syscall(SYS_readlinkat, AT_FDCWD, path, name, sizeof(name) - 1) < 0) {
      return descriptor_absent(static_cast<int>(fd));
    }
    // Without F_DUPFD_QUERY the private eventfd probe keeps two
    // references to /proc/self/fdinfo/<slot>. The calling thread
    // holds the registry lock across this check and the table copy.
    if (std::strncmp(name, "/proc/", 6) == 0 && *PrivateKfdFd::find(static_cast<int>(fd))) {
      char pid[16]{};
      if (syscall(SYS_readlinkat, AT_FDCWD, "/proc/self", pid, sizeof(pid) - 1) <= 0) {
        return false;
      }
      std::snprintf(path, sizeof(path), "/proc/%s/fdinfo/", pid);
      const size_t prefix = std::strlen(path);
      if (std::strncmp(name, path, prefix) != 0) {
        return false;
      }
      const size_t digits = std::strspn(name + prefix, "0123456789");
      return digits > 0 && digits <= 10 && name[prefix + digits] == '\0';
    }
    return std::strncmp(name, "pipe:[", 6) == 0 || std::strncmp(name, "socket:[", 8) == 0 ||
           std::strncmp(name, "anon_inode:", 11) == 0 || std::strncmp(name, "/memfd:", 7) == 0 ||
           ((std::strcmp(name, "/dev/null") == 0 || std::strcmp(name, "/dev/zero") == 0) &&
            safe_file_type(fd, true));
  }

  // A local filesystem can carry device nodes with arbitrary flush
  // operations. Only accept the known memory devices and Unix98 PTYs.
  static bool safe_file_type(unsigned fd, bool memory_device_only = false, bool devpts = false) {
    struct stat info {};
    if (syscall(SYS_fstat, fd, &info) != 0) {
      return false;
    }
    if (!S_ISCHR(info.st_mode)) {
      return !memory_device_only && !S_ISBLK(info.st_mode);
    }
    const auto device = major(info.st_rdev);
    if (device == 1 && (minor(info.st_rdev) == 3 || minor(info.st_rdev) == 5)) {
      return true;
    }
    return !memory_device_only && ((device >= 136 && device <= 143) ||
                                   (devpts && device == 5 && minor(info.st_rdev) == 2));
  }

  static bool local_filesystem(unsigned type) {
    switch (type) {
    case ANON_INODE_FS_MAGIC:
    case PIPEFS_MAGIC:
    case SOCKFS_MAGIC:
    case TMPFS_MAGIC:
    case HUGETLBFS_MAGIC:
    case PROC_SUPER_MAGIC:
    case SYSFS_MAGIC:
    case DEVPTS_SUPER_MAGIC:
    case EXT4_SUPER_MAGIC:
    case BTRFS_SUPER_MAGIC:
    case XFS_SUPER_MAGIC:
    case 0x50494446: // pidfs
      return true;
    default:
      return false;
    }
  }

  static constexpr unsigned last_copied(int keep) {
    constexpr unsigned word = 8 * sizeof(unsigned long);
    return (keep < 0 ? 0U : static_cast<unsigned>(keep)) | (word - 1U);
  }

  static int isolate(int keep) {
    // Only this signal-masked worker excludes new opens. It never
    // calls interposed operations while the count is negative.
    int idle = 0;
    if (!PrivateKfdFd::installs_.compare_exchange_strong(idle, -1)) {
      return EBUSY;
    }
    const int status = copy_files(keep);
    PrivateKfdFd::installs_.store(0);
    return status;
  }

  static int copy_files(int keep) {
    // CLOSE_RANGE_UNSHARE is available since Linux 5.9. Do not
    // fall back to a close on the application's shared table.
    constexpr unsigned unshare_files = 1U << 1;
    const unsigned first = keep < 0 ? 0U : static_cast<unsigned>(keep) + 1U;
    const unsigned last = last_copied(keep);
    if (const int error = PrivateKfdFd::check_redirects(last, can_copy)) {
      return error;
    }
    for (unsigned i = 0; i <= last; ++i) {
      if (!can_copy(i)) {
        return EMFILE;
      }
    }
    if (syscall(SYS_close_range, first, ~0U, unshare_files) != 0) {
      return EMFILE;
    }
    if (keep > 0 && syscall(SYS_close_range, 0U, first - 2U, unshare_files) != 0) {
      return EMFILE;
    }
    return 0;
  }

  int saved_cancel_state_ = -1;
  bool reader_ = false;
};

inline constinit IsolatedFileTable::Worker IsolatedFileTable::workers_[kSlots];

template <typename Use> int isolated_file_table(int keep, const Use &use) {
  IsolatedFileTable table;
  return table.run([&] {
    const int error = table.start(keep);
    return error ? error : table.call(use);
  });
}

// Keep parsing, buffers and other C++ allocation on the calling
// thread. A short-lived reader must never create a malloc arena in
// a hole that an application may later fill with a fixed mapping.
class ProcReader {
public:
  explicit ProcReader(int fd, IsolatedFileTable *table = nullptr) : fd_(fd), table_(table) {}
  int fd() const { return fd_; }

  // Shared opens avoid waiting under the registry. Restore blocking
  // reads on a stream and wait for data or the first writer's hangup.
  // Isolated opens already used the requested flags.
  int await_input(int flags) const {
    if (table_ || (flags & O_NONBLOCK)) {
      return 0;
    }
    struct stat info {};
    if (syscall(SYS_fstat, fd_, &info) != 0) {
      return errno;
    }
    if (!S_ISFIFO(info.st_mode)) {
      return 0;
    }
    if (syscall(SYS_fcntl, fd_, F_SETFL, flags) < 0) {
      return errno;
    }
    pollfd input{fd_, POLLIN, 0};
    // The application can interrupt an open before any writer
    // appears. Propagate EINTR instead of restarting this wait.
    return syscall(SYS_ppoll, &input, 1, nullptr, nullptr, 0) < 0 ? errno : 0;
  }

  template <typename... Args> long invoke(long operation, Args... args) const {
    if (!table_) {
      return syscall(operation, fd_, args...);
    }
    long result = -1;
    const int error = table_->call([&] {
      result = syscall(operation, fd_, args...);
      return result < 0 ? errno : 0;
    });
    if (error) {
      errno = error;
    }
    return result;
  }

private:
  int fd_;
  IsolatedFileTable *table_;
};

// A worker has its own descriptor table. Name any task links on the
// caller, including links reached through root or another fd. Keep the
// intervening path intact so Linux resolves magic links and .. in order.
// Linux follows at most 40 symbolic links. Each task substitution
// below adds less than 64 bytes to the original pathname.
using ProcTaskPath = char[PATH_MAX + 40 * 64];

inline int name_proc_task_links(std::string_view path, ProcTaskPath &named) {
  if (path.size() >= PATH_MAX) {
    return ENAMETOOLONG;
  }
  const auto original = path;
  size_t size = 0;
  auto append = [&](std::string_view part) {
    if (part.size() >= sizeof(named) - size) {
      return false;
    }
    part.copy(named + size, part.size());
    size += part.size();
    named[size] = '\0';
    return true;
  };
  constexpr std::string_view link = "/thread-self/";
  for (;;) {
    const auto pos = path.find(link);
    if (pos == path.npos) {
      return !size || append(path) ? 0 : ENAMETOOLONG;
    }
    const auto end = pos + link.size() - 1;
    if (!append(path.substr(0, end))) {
      return ENAMETOOLONG;
    }
    path.remove_prefix(end);
    char target[64];
    // Query the original spelling on the caller. Even a prefix of
    // the expanded spelling might already exceed the syscall limit.
    char prefix[PATH_MAX];
    const size_t length = original.size() - path.size();
    original.copy(prefix, length);
    prefix[length] = '\0';
    const auto n = syscall(SYS_readlinkat, AT_FDCWD, prefix, target, sizeof(target));
    if (n < 0) {
      if (errno == EINVAL) {
        continue; // An ordinary directory with this name.
      }
      return errno;
    }
    // A procfs task link is relative and has the form PID/task/TID.
    // Leave unrelated links to the kernel.
    const std::string_view task(target, static_cast<size_t>(n));
    const auto split = task.find("/task/");
    if (split == task.npos || !split || split + 6 == task.size() || task.size() == sizeof(target) ||
        task.find_first_not_of("0123456789") != split ||
        task.find_first_not_of("0123456789", split + 6) != task.npos) {
      continue;
    }
    size -= link.size() - 2;
    if (!append(task)) {
      return ENAMETOOLONG;
    }
  }
}

// Split an expanded path at a directory boundary in the isolated
// table. Preserve .. and magic-link ordering across the two lookups.
inline int open_named_proc_path(ProcTaskPath &named, int flags) {
  auto size = std::strlen(named);
  if (size >= PATH_MAX) {
    // Collapse redundant separators and interior dot components. Avoid the
    // extra directory descriptor if the compact spelling fits.
    size_t used = 0;
    for (size_t pos = 0; pos < size; ++pos) {
      if (used && named[used - 1] == '/') {
        if (named[pos] == '/') {
          continue;
        }
        if (named[pos] == '.' && named[pos + 1] == '/') {
          continue;
        }
      }
      named[used++] = named[pos];
    }
    size = used;
    named[size] = '\0';
  }
  if (size < PATH_MAX) {
    return static_cast<int>(syscall(SYS_openat, AT_FDCWD, named, flags | O_CLOEXEC, 0));
  }
  char *split = std::strchr(named + size / 2, '/');
  if (!split || split - named >= PATH_MAX) {
    errno = ENAMETOOLONG;
    return -1;
  }
  *split = '\0';
  const long dir = syscall(SYS_openat, AT_FDCWD, named, O_PATH | O_DIRECTORY | O_CLOEXEC, 0);
  if (dir < 0) {
    return -1;
  }
  do {
    ++split;
  } while (*split == '/');
  const int fd = static_cast<int>(syscall(SYS_openat, dir, split, flags | O_CLOEXEC, 0));
  const int saved = errno;
  // With only one slot, hold the resolved directory as this worker's
  // private cwd while opening the suffix. Never change a shared cwd.
  const bool retry = fd < 0 && saved == EMFILE && syscall(SYS_unshare, CLONE_FS) == 0 &&
                     syscall(SYS_fchdir, dir) == 0;
  syscall(SYS_close, dir);
  if (retry) {
    return static_cast<int>(syscall(SYS_openat, AT_FDCWD, split, flags | O_CLOEXEC, 0));
  }
  errno = saved;
  return fd;
}

// Keep the large pathname buffer off the stack during the read callback.
// A fork handler may own the allocator, so do not put it on the heap.
[[gnu::noinline]] inline int open_isolated_proc_file(IsolatedFileTable &worker, const char *path,
                                                     int flags, int &fd) {
  ProcTaskPath named;
  named[0] = '\0';
  if (const int error = name_proc_task_links(path, named)) {
    return error;
  }
  if (named[0]) {
    // Substitution shortens Linux's symlink walk. Validate the original
    // spelling on the caller without borrowing a descriptor.
    struct stat info {};
    if (syscall(SYS_newfstatat, AT_FDCWD, path, &info, 0) < 0 && errno == ELOOP) {
      return ELOOP;
    }
  }
  return worker.call([&] {
    fd = named[0] ? open_named_proc_path(named, flags)
                  : static_cast<int>(syscall(SYS_openat, AT_FDCWD, path, flags | O_CLOEXEC, 0));
    return fd < 0 ? errno : 0;
  });
}

// Hold a procfs descriptor only for the duration of one query.
template <typename Read>
int read_proc_file(const char *path, const Read &read, int flags = O_RDONLY | O_CLOEXEC,
                   IsolatedFileTable *worker = nullptr, bool recheck = false) {
  // A procfs link can lead to a FIFO. Move its wait past ownership
  // publication so exit on syscall return cannot orphan the input.
  auto open = [&] {
    return static_cast<int>(syscall(SYS_openat, AT_FDCWD, path, flags | O_CLOEXEC | O_NONBLOCK, 0));
  };
  // Fork handlers can hold runtime thread locks. Only try isolation if
  // the caller actually needs it to obtain a slot.
  if (const auto observed =
          PrivateKfdFd::observe(open, [&](int fd) { return read(ProcReader(fd)); }, !recheck)) {
    return *observed;
  }

  if (PrivateKfdFd::fork_in_runtime()) {
    return EAGAIN;
  }
  IsolatedFileTable temporary;
  if (!worker) {
    worker = &temporary;
  }
  const auto isolated = [&] {
    if (!worker->active()) {
      // Capacity changed after preflight. Do not start a new thread
      // under the host mapping lock.
      if (recheck) {
        return EAGAIN;
      }
      if (const int error = worker->start(-1)) {
        return error;
      }
    }
    int fd = -1;
    if (const int error = open_isolated_proc_file(*worker, path, flags, fd)) {
      return error;
    }
    const ProcReader reader(fd, worker);
    const int error = read(reader);
    reader.invoke(SYS_close);
    return error;
  };
  return worker == &temporary ? worker->run(isolated) : worker->protect(isolated);
}

template <typename Read> int read_vm_maps(const Read &read) {
  IsolatedFileTable worker(IsolatedFileTable::Purpose::VmQuery);
  return worker.run(
      [&] { return read_proc_file("/proc/self/maps", read, O_RDONLY | O_CLOEXEC, &worker); });
}

} // namespace rocjitsu
