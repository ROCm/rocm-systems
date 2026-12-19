// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rocjitsu/kmd/linux/libc_passthrough.h"
#include "rocjitsu/kmd/linux/syscall_compat.h"
#include <csignal>

#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <linux/magic.h>
#include <mutex>
#include <new>
#include <optional>
#include <poll.h>
#include <pthread.h>
#include <semaphore>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/sysmacros.h>
#include <type_traits>

#if defined(__GLIBC__) && __has_include(<sys/single_threaded.h>)
#include <sys/single_threaded.h>
extern "C" void _IO_list_lock();
extern "C" void _IO_list_unlock();
#endif

#if defined(__SANITIZE_THREAD__)
#define RJ_PRIVATE_FD_TSAN 1
#elif defined(__has_feature)
#if __has_feature(thread_sanitizer)
#define RJ_PRIVATE_FD_TSAN 1
#endif
#endif
#ifdef RJ_PRIVATE_FD_TSAN
#include <sanitizer/tsan_interface.h>
#endif

namespace rocjitsu {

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
  struct statx info {};
  if (statx(fd, "", AT_EMPTY_PATH | AT_STATX_DONT_SYNC, STATX_INO, &info) == 0) {
    if (info.stx_mask & STATX_INO)
      return FileIdentity{makedev(info.stx_dev_major, info.stx_dev_minor), info.stx_ino};
    errno = EOPNOTSUPP;
  }
  return std::nullopt;
}

/// A driver-owned descriptor. A successful fixed dup disarms the actual
/// owner even before VM publication or during deferred close.
class PrivateKfdFd {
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
  explicit PrivateKfdFd(int fd) {
    std::lock_guard lock(mutex_);
    if (fd >= 0)
      attach(fd);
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
    if (snapshot < 0)
      return true;
    constexpr short lost = POLLRDHUP | POLLHUP | POLLERR | POLLNVAL;
    pollfd peer{snapshot, POLLRDHUP, 0};
    const int rc = ::poll(&peer, 1, 1000);
    if (rc < 0 ? errno == EINTR : !(peer.revents & lost))
      return false;

    // A lowered RLIMIT_NOFILE can reject even poll(nfds=1).
    // Back off outside the registry on persistent local failures.
    if (rc < 0)
      ::usleep(10000);

    // Confirm a hangup on the current socket, even if the descriptor
    // moved away and back. This poll never sleeps or cancels under lock.
    DeferCancellation guard;
    std::lock_guard lock(mutex_);
    pollfd current{get(), POLLRDHUP, 0};
    if (current.fd < 0)
      return true;
    if (::poll(&current, 1, 0) < 0) {
      if (errno == EINTR)
        return false;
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
    if (current.fd < 0)
      return -EBADF;
    if (::poll(&current, 1, 0) < 0)
      return -errno;
    return current.revents;
  }

  /// Signal the current eventfd while a fixed dup is excluded from relocating it.
  void notify_eventfd() const {
    std::lock_guard lock(mutex_);
    const uint64_t one = 1;
    (void)host_call(libc_passthrough().write, ::write, get(), &one, sizeof(one));
  }

  void shutdown_socket() {
    std::lock_guard lock(mutex_);
    if (get() >= 0)
      ::shutdown(get(), SHUT_RDWR);
  }

  // Take the source number and acquire the alias in the same critical
  // section as displacement. No registry lock spans the blocking call.
  int pin(const PrivateKfdFd &source, int first = 0) {
    DeferCancellation guard;
    std::lock_guard lock(mutex_);
    return pin(source.get(), first);
  }

  int pin(int source, int first = 0) {
    DeferCancellation guard;
    std::lock_guard lock(mutex_);
    if (get() >= 0)
      return get();
    if (first < kFirstPrivate)
      first = kFirstPrivate;
    const int fd = duplicate_locked(source, first);
    if (fd >= 0) {
      attach(fd);
      return fd;
    }
    // A pending target near the soft limit can exclude every slot
    // above it. Protect any holes before trying the original minimum.
    if (pending_ && (errno == EINVAL || errno == EMFILE)) {
      const int retry = ensure([&] {
        return host_call(libc_passthrough().fcntl, ::fcntl, source, F_DUPFD_CLOEXEC, first);
      });
      if (retry >= 0)
        return retry;
    }
    // F_DUPFD_CLOEXEC returns EINVAL when our minimum reaches
    // RLIMIT_NOFILE. The caller supplied no invalid minimum.
    if (errno == EINVAL)
      errno = EMFILE;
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
    std::lock_guard lock(mutex_);
    auto *owner = *find(target);
    if (!owner || owner->mode_ != Mode::Managed) {
      errno = EBUSY;
      return -1;
    }
    owner->mode_ = Mode::Relocate;
    const int result = replace(target, invoke);
    owner->mode_ = Mode::Managed;
    return result;
  }

  // Sample outside a factory's temporary standard-slot guards.
  // Release the registry before waiting for a FILE or libc list lock.
  static bool vacant(int fd) {
    std::lock_guard lock(mutex_);
    const int saved = errno;
    const bool missing =
        host_call(libc_passthrough().fcntl, ::fcntl, fd, F_GETFD) < 0 && errno == EBADF;
    errno = saved;
    return missing;
  }

  static bool busy(int fd) {
    std::lock_guard lock(mutex_);
    const auto *owner = *find(fd);
    return owner && owner->mode_ == Mode::Busy;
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
    if (!before || fd < 0)
      return;
    if (fd >= kFirstPrivate) {
      // A signal handler may interrupt stream registration or removal.
      // Readers never take a lock. Unlink before draining readers so
      // that none can retain this stack entry after close_stream returns.
      if (streams_.load()) {
        ++readers_;
        for (auto *s = streams_.load(); s; s = s->next.load())
          if (s->original == fd && s->high_close && s->high_close <= before)
            s->retired.store(true);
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
    if (fd < 0 || fd >= kFirstPrivate)
      return;
    const auto after = before_open();
    auto &through = delivered_through_[fd];
    auto old = through.load();
    while (old < after && !through.compare_exchange_weak(old, after)) {
    }
  }

  // A native open may block on a FIFO. Count it only around the
  // kernel or libc operation. Never hold a registry lock across it.
  // A table copy refuses to start until all earlier opens finish.
  template <typename Open> static auto install(const Open &open) {
    static_assert(std::atomic<int>::is_always_lock_free);
    auto n = installs_.load();
    for (;;) {
      if (n < 0) {
        ::sched_yield();
        n = installs_.load();
      } else if (installs_.compare_exchange_weak(n, n + 1)) {
        break;
      }
    }
    decltype(open()) result;
    pthread_cleanup_push(+[](void *) { --installs_; }, nullptr);
    result = open();
    pthread_cleanup_pop(1);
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
    const int fd = allocate_locked(create, true);
    delivered(fd, before);
    return fd;
  }

  // A public export is delivered directly to the application. Still
  // exclude pending targets and own the right until acceptance.
  template <typename F> int receive_public(F &&create) {
    DeferCancellation guard;
    std::lock_guard lock(mutex_);
    const int fd = allocate_public(create);
    if (fd >= 0)
      attach(fd);
    return fd;
  }

  // Publish a completed proc snapshot into an available standard
  // slot as a read-only file. Keep the writable owner out of stdio.
  int reopen_snapshot() {
    std::lock_guard lock(mutex_);
    const auto &host = libc_passthrough();
    for (int slot = 0; slot < kFirstPrivate; ++slot) {
      if (host_call(host.fcntl, ::fcntl, slot, F_GETFD) >= 0 || errno != EBADF)
        continue;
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
  }

  /// F_DUPFD lets us exclude pending targets before allocation. This is
  /// essential for socket pins: even a temporary collision can defer EOF.
  static int duplicate(int fd, int first) {
    std::lock_guard lock(mutex_);
    return duplicate_locked(fd, first);
  }

  // Ordinary closes and fixed dups can take this lock even before GPU use.
  static void prepare_fork() {
#if defined(__GLIBC__) && __has_include(<sys/single_threaded.h>)
    // Multithreaded glibc fork takes the recursive stream list lock
    // after prepare handlers and resets it in the child. A global
    // flush may need another thread to duplicate a pipe and drain it.
    // Never wait on either lock while holding the other.
    if (!__libc_single_threaded) {
      for (;;) {
        _IO_list_lock();
        if (mutex_.try_lock()) {
          prepared_fork_ = fork_stream_lock_ = true;
          return;
        }
        _IO_list_unlock();
        std::lock_guard wait(mutex_);
      }
    }
#endif
    mutex_.lock();
    prepared_fork_ = true;
  }
  static void parent_after_fork() {
    if (prepared_fork_) {
      prepared_fork_ = false;
      mutex_.unlock();
#if defined(__GLIBC__) && __has_include(<sys/single_threaded.h>)
      if (fork_stream_lock_) {
        fork_stream_lock_ = false;
        _IO_list_unlock();
      }
#endif
    }
  }
  static void reset_lock_after_fork() {
    // Pre-startup files belong to transient operations whose threads do not survive.
    while (first_) {
      auto *owner = first_;
      first_ = owner->next_;
      const int fd = owner->get();
      host_close_fd(fd);
      owner->fd_.store(-1, std::memory_order_release);
    }
#ifdef RJ_PRIVATE_FD_TSAN
    // The child discards the lock acquired by prepare_fork(). Placement
    // new alone leaves TSan tracking it as held across subsequent dups.
    if (prepared_fork_) {
      __tsan_mutex_pre_unlock(mutex_.native_handle(), __tsan_mutex_recursive_unlock);
      __tsan_mutex_post_unlock(mutex_.native_handle(), 0);
    }
#endif
    prepared_fork_ = fork_stream_lock_ = false;
    new (&mutex_) std::recursive_mutex();
    new (&stream_mutex_) std::mutex();
    installs_.store(0);
    streams_ = nullptr;
    readers_.store(0);
    for (auto &swap : stream_swaps_)
      swap = {};
    creating_ = nullptr;
    checking_sources_ = public_source_ = false;
    pending_ = nullptr;
  }

  /// create and replace invoke only native descriptor operations under mutex_.
  template <typename F> int ensure(F &&create, PrivateKfdFd *capacity = nullptr) {
    DeferCancellation guard;
    std::lock_guard lock(mutex_);
    if (get() < 0) {
      if (capacity)
        capacity->reset();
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
  template <typename Open> void open_observer(const Open &open) {
    DeferCancellation guard;
    std::lock_guard lock(mutex_);
    if (get() < 0) {
      const int fd = allocate_locked(open, false, true);
      if (fd >= 0)
        attach(fd);
    }
  }

  template <typename Copy> static int capture_table(const Copy &copy) {
    std::lock_guard lock(mutex_);
    return copy();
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
    std::lock_guard lock(mutex_);
    auto **link = find(target);
    auto *owner = *link;
    if (owner && (owner->mode_ == Mode::Busy || owner->mode_ == Mode::Managed)) {
      errno = EBUSY;
      return -1;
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
      if (moved < 0)
        return -1;
      errno = saved;
    }
    before_redirect(target, source);
    const int result = invoke();
    after_redirect(target, result >= 0);
    if (result >= 0 && owner) {
      if (moved < 0)
        *link = owner->next_;
      owner->fd_.store(moved, std::memory_order_release);
    } else if (moved >= 0) {
      const int error = errno;
      host_close_fd(moved);
      errno = error;
    }
    return result;
  }

private:
  // Usually one or two live entries. The list and its lock need no heap or
  // static destructor, so late interposed closes and repeated dlclose are safe.
  static_assert(std::is_trivially_destructible_v<std::mutex>);
  // A file factory may borrow a keeper reply pair. Register its nested
  // owners under the same lock and keep the outer vacancy guard intact.
  static_assert(std::is_trivially_destructible_v<std::recursive_mutex>);
  static inline constinit std::recursive_mutex mutex_;
  static inline thread_local bool prepared_fork_ = false;
  static inline thread_local bool fork_stream_lock_ = false;
  static inline constinit PrivateKfdFd *first_ = nullptr;
  static inline constinit Replacement *pending_ = nullptr;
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
      if (retired.load())
        fd = -1;
      if (closing_live_stdio && fd >= 0 && closing_live_stdio <= detached_through_[fd].load())
        fd = -1;
    }
    void check_detached() {
      retire_observed();
      if (!closing_live_stdio || fd < 0)
        return;
      const int saved = errno;
      if (host_call(libc_passthrough().fcntl, ::fcntl, fd, F_GETFD) < 0 && errno == EBADF)
        fd = -1;
      else {
        const auto &swap = stream_swaps_[fd];
        const auto current = file_identity(fd);
        if (identity) {
          if (current && current != identity)
            fd = -1;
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
  static inline constinit std::mutex stream_mutex_;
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
      if (!incoming || fd < 0)
        return;
      if (fd == source || (fd == target && closing))
        incoming.reset();
      if (fd == target)
        closing = true;
    }
  };
  static inline constinit StreamSwap stream_swaps_[kFirstPrivate]{};
  static inline constinit std::atomic<uint64_t> close_serial_{0};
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
    if ((fd < 0 || fd >= kFirstPrivate) && !streams_.load())
      return;
    std::lock_guard lock(stream_mutex_);
    const int saved = errno;
    // Uninstrumented allocations such as pipe2 and socketpair can
    // reuse a detached high number. Compare the live file before a
    // swap and invalidate that evidence when changing the target.
    for (auto *s = streams_.load(); s; s = s->next)
      if (s->fd >= kFirstPrivate && (s->fd == fd || s->fd == source) && s->identity) {
        const auto current = file_identity(s->fd);
        if (current && current != s->identity)
          s->fd = -1;
        if (s->fd == fd)
          s->identity.reset();
      }
    errno = saved;
    if (fd < 0 || fd >= kFirstPrivate)
      return;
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
    if (fd >= kFirstPrivate && streams_.load()) {
      std::lock_guard lock(stream_mutex_);
      const int saved = errno;
      for (auto *s = streams_.load(); s; s = s->next)
        if (s->fd == fd && s->high_close)
          s->identity = file_identity(fd);
      errno = saved;
    }
    if (fd < 0 || fd >= kFirstPrivate || reservation(fd))
      return;
    const int saved = errno;
    std::lock_guard lock(stream_mutex_);
    auto &swap = stream_swaps_[fd];
    for (auto *s = streams_.load(); s; s = s->next)
      if (s->fd == fd && s->closing_live_stdio) {
        s->identity = file_identity(fd);
        if (!s->identity)
          s->check_detached();
        else if (installed && swap.differs_from_source(s->identity))
          // The installed file already detached before publication.
          s->fd = -1;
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
    std::lock_guard lock(stream_mutex_);
    creating_ = nullptr;
    checking_sources_ = public_source_ = false;
    return result;
  }
  static bool can_guard_stdio(bool &unstable, bool observer);
  static int guard_slots(bool &reserved, bool observer);
  static constexpr const char *kGuard = "/proc/thread-self";
  static int release_stdio(int guards, int fd);
  static int guard_released_slot(int fd);
  template <typename F>
  static int allocate_locked(F &create, bool public_fd = false, bool observer = false);

  void attach(int fd) {
    fd_.store(fd, std::memory_order_release);
    next_ = first_;
    first_ = this;
  }

  int detach() {
    const int fd = get();
    if (fd >= 0) {
      *find(fd) = next_;
      fd_.store(-1, std::memory_order_release);
    }
    return fd;
  }

  static PrivateKfdFd **find(int fd) {
    auto **link = &first_;
    while (*link && (*link)->get() != fd) {
      link = &(*link)->next_;
    }
    return link;
  }

  void take(PrivateKfdFd &other) {
    std::lock_guard lock(mutex_);
    mode_ = other.mode_;
    if (const int fd = other.get(); fd >= 0) {
      *find(fd) = this;
      next_ = other.next_;
      fd_.store(fd, std::memory_order_release);
      other.fd_.store(-1, std::memory_order_release);
    }
  }

  void reset() {
    if (get() < 0)
      return;
    DeferCancellation guard;
    std::lock_guard lock(mutex_);
    if (const int fd = detach(); fd >= 0) {
      const int saved = errno;
      host_close_fd(fd);
      errno = saved;
    }
  }
};

/// During an unlocked fixed dup, libc can close the target without going
/// through the interposer. Keep private allocations out of that slot even
/// while Linux is flushing the displaced file after a successful swap.
class PrivateKfdFd::Replacement {
public:
  Replacement() = default;
  Replacement(const Replacement &) = delete;
  Replacement &operator=(const Replacement &) = delete;

  bool reserve(int source, int target) {
    std::lock_guard lock(mutex_);
    // Check ownership under the same lock that excludes new private
    // acquisitions. A stale FILE can free even a previously valid source.
    if (source < 0 || *find(source)) {
      errno = EBADF;
      return false;
    }
    if (target >= 0 &&
        (*find(target) || host_call(libc_passthrough().fcntl, ::fcntl, target, F_GETFD) < 0))
      target = -1;
    before_redirect(target, source);
    source_ = source;
    target_ = target;
    std::lock_guard streams(stream_mutex_);
    if (target >= 0) {
      const int saved = errno;
      original_ = file_identity(target);
      incoming_ = file_identity(source);
      for (auto *s = streams_.load(); s; s = s->next)
        if (s->fd == target)
          original_.reset();
      errno = saved;
    }
    next_ = pending_;
    pending_ = this;
    return true;
  }

  bool unlocked() const { return target_ >= 0; }

  void returned() { returned_.store(true, std::memory_order_release); }

  // The syscall has returned. Retire only a placeholder identified
  // independently of the slot. Sampling the file after allocation could
  // capture the application's duplicate, even before dup3 returns.
  bool complete() {
    if (target_ < 0)
      return false;
    std::lock_guard lock(mutex_);
    kernel_done_ = true;
    if (!marker_[0])
      return false;
    char path[64], name[96];
    std::snprintf(path, sizeof(path), "/proc/self/fd/%d", target_);
    const auto n = host_call(libc_passthrough().readlink_fn, ::readlink, path, name, sizeof(name));
    if (n < 0 || static_cast<size_t>(n) != std::strlen(marker_) ||
        std::memcmp(name, marker_, n) != 0)
      return false;
    host_close_fd(target_);
    return true;
  }

  bool finish(bool installed = false) {
    if (source_ < 0)
      return false;
    std::lock_guard lock(mutex_);
    {
      std::lock_guard streams(stream_mutex_);
      auto **link = &pending_;
      while (*link != this)
        link = &(*link)->next_;
      *link = next_;
    }
    after_redirect(target_, installed);
    return true;
  }

  // List updates hold both the interposer lifecycle and registry locks.
  // Route readers hold the former, allocators the latter.
  static bool blocks(int target, int source) {
    for (auto *p = pending_; p; p = p->next_)
      if (target == p->source_ ||
          (p->target_ >= 0 && (target == p->target_ || source == p->target_)))
        return true;
    return false;
  }

private:
  friend class PrivateKfdFd;
  int source_ = -1;
  int target_ = -1;
  bool kernel_done_ = false;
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
  for (auto *p = pending_; p; p = p->next_)
    if (p->target_ >= 0 && static_cast<unsigned>(p->target_) <= last &&
        !p->returned_.load(std::memory_order_acquire) && !can_copy(p->source_))
      return EBUSY;
  return 0;
}

inline int PrivateKfdFd::duplicate_locked(int fd, int first) {
  if (first < kFirstPrivate)
    first = kFirstPrivate;
  for (auto *p = pending_; p; p = p->next_) {
    if (p->target_ >= first)
      first = p->target_ + 1;
    if (p->source_ >= first && !p->returned_.load(std::memory_order_acquire))
      first = p->source_ + 1;
  }
  return host_call(libc_passthrough().fcntl, ::fcntl, fd, F_DUPFD_CLOEXEC, first);
}

inline PrivateKfdFd::Replacement *PrivateKfdFd::reservation(int fd) {
  for (auto *p = pending_; p; p = p->next_)
    if (fd >= 0 && p->target_ == fd && !p->kernel_done_)
      return p;
  return nullptr;
}

template <typename F> int PrivateKfdFd::close_stream(int fd, F invoke, bool libc_stream) {
  DeferCancellation guard;
  StreamClose stream{fd};
  for (;;) {
    // Do not let libc remove a standard-slot guard during a private
    // factory. Release the registry before any FILE lock or flush.
    std::unique_lock stdio(mutex_, std::defer_lock);
    if (fd >= 0 && fd < kFirstPrivate) {
      stdio.lock();
      const int saved = errno;
      stream.closing_live_stdio =
          host_call(libc_passthrough().fcntl, ::fcntl, fd, F_GETFD) >= 0 ? ++close_serial_ : 0;
      if (stream.closing_live_stdio && !reservation(fd))
        stream.identity = file_identity(fd);
      errno = saved;
    }
    std::unique_lock lock(stream_mutex_);
    auto *p = creating_;
    while (p && (checking_sources_ || p->target_ != fd) && p->source_ != fd)
      p = p->next_;
    if (!p) {
      // A pclose still waiting on its child may have already
      // detached. Respect evidence of reuse before invalidating
      // the observations of two truly overlapping closes.
      if (fd >= 0 && fd < kFirstPrivate)
        for (auto *s = streams_.load(); s; s = s->next) {
          if (s->fd == fd)
            s->check_detached();
          const auto delivered = delivered_through_[fd].load();
          if (s->fd == fd && s->inside_libc && s->closing_live_stdio &&
              s->closing_live_stdio <= delivered && delivered < stream.closing_live_stdio)
            s->fd = -1;
          if (s->fd == fd)
            s->closing_live_stdio = stream.closing_live_stdio = 0;
        }
      for (int target = 0; target < kFirstPrivate; ++target)
        stream_swaps_[target].observe(target, fd);
      for (auto *slot = pending_; slot; slot = slot->next_)
        if (slot->target_ == fd)
          slot->original_.reset();
      if (fd >= kFirstPrivate && libc_stream) {
        const int saved = errno;
        if (host_call(libc_passthrough().fcntl, ::fcntl, fd, F_GETFD) >= 0) {
          stream.high_close = ++close_serial_;
          stream.identity = file_identity(fd);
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
    while (link->load() != &stream)
      link = &link->load()->next;
    link->store(stream.next.load());
    while (readers_.load())
      ::sched_yield();
  };
  const int result = guard.allow(invoke, remove);
  remove();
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
  if (!required)
    return true;

  // A private file (even a temporary marker) in a vacated source
  // slot could escape through the kernel swap. Exclude new stream
  // closes before checking the sources and before creating scratch.
  {
    std::lock_guard lock(stream_mutex_);
    bool exposed_source = false;
    bool exposed_target = false;
    for (auto *p = pending_; p; p = p->next_) {
      if (p->returned_before_create_)
        continue;
      bool source_may_detach = false;
      for (auto *s = streams_.load(); s; s = s->next) {
        s->retire_observed();
        source_may_detach |= s->fd == p->source_;
        exposed_target |= s->fd >= 0 && s->fd == p->target_;
      }
      if (host_call(host.fcntl, ::fcntl, p->source_, F_GETFD) < 0) {
        if (errno != EBADF)
          return false;
        source_may_detach = true;
      }
      // Only the source exclusion can end early. Route publication
      // and the reservation on the target still wait for the caller.
      if (source_may_detach && !(p->original_ && p->incoming_ && p->original_ != p->incoming_ &&
                                 file_identity(p->target_) == p->incoming_))
        exposed_source = true;
      if (p->target_ >= 0)
        exposed_target |= host_call(host.fcntl, ::fcntl, p->target_, F_GETFD) < 0;
    }
    if (exposed_source && (!public_fd || exposed_target)) {
      errno = EBUSY;
      return false;
    }
    creating_ = pending_;
    // A public file can be a genuine new source. All targets are
    // occupied and fenced here, so no private marker is needed.
    public_source_ = exposed_source;
    if (exposed_source || !targets)
      return true;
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
  if (!can_guard_stdio(readonly, observer))
    return false;
  for (int fd = 0; fd < kFirstPrivate; ++fd)
    readonly |= reservation(fd) || host_call(host.fcntl, ::fcntl, fd, F_GETFD) < 0;
  unsigned long long nonce[2];
  const auto n = host_call(host.getrandom, ::getrandom, nonce, sizeof(nonce), 0u);
  if (n != sizeof(nonce)) {
    if (n >= 0)
      errno = EIO;
    return false;
  }
  char label[64];
  std::snprintf(label, sizeof(label), "rocjitsu-pending-%016llx%016llx", nonce[0], nonce[1]);
  const char *prefix = "/memfd:";
  const auto remember = [&](int fd) {
    auto *p = reservation(fd);
    if (!p || (public_fd && p->returned_before_create_))
      return false;
    std::snprintf(p->marker_, sizeof(p->marker_), "%s%s (deleted)", prefix, label);
    return true;
  };
  int scratch;
  do {
    scratch = readonly ? -1 : host_call(host.memfd_create, ::memfd_create, label, MFD_CLOEXEC);
    if (readonly || (scratch < 0 && errno == ENOSYS)) {
      // Keep the tag independent of the returned number on hosts
      // without memfd_create. O_EXCL prevents replacing an existing file.
      prefix = "/dev/shm/";
      char path[96];
      std::snprintf(path, sizeof(path), "%s%s", prefix, label);
      scratch = host_call(host.openat, ::openat, AT_FDCWD, path,
                          O_CREAT | O_EXCL | O_RDONLY | O_CLOEXEC, 0600);
      if (scratch >= 0)
        ::unlinkat(AT_FDCWD, path, 0);
    }
    if (scratch < 0)
      return false;
  } while (remember(scratch));

  {
    std::lock_guard lock(stream_mutex_);
    for (auto *s = streams_.load(); s; s = s->next) {
      s->retire_observed();
      auto *p = reservation(s->fd);
      if (p && !p->returned_before_create_ && host_call(host.fcntl, ::fcntl, s->fd, F_GETFD) >= 0) {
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
        host_call(host.fcntl, ::fcntl, p->target_, F_GETFD) >= 0 || errno != EBADF)
      continue;
    const int fd = host_call(host.fcntl, ::fcntl, scratch, F_DUPFD_CLOEXEC, p->target_);
    if (fd >= 0 && !remember(fd))
      host_close_fd(fd);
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
      if (s->fd < 0 || s->fd >= kFirstPrivate)
        continue;
      s->check_detached();
      if (s->fd < 0)
        continue;
      // A recursive or ambiguous close has no independent detachment
      // we can observe. In particular, pclose may be waiting for a
      // child after two overlapping closes invalidated its stamp.
      if (!s->closing_live_stdio || (!observer && pthread_equal(s->thread, pthread_self()))) {
        errno = EBUSY;
        return false;
      }
      if (s->inside_libc || observer)
        unstable = true;
      else
        closing = true;
    }
    if (!closing)
      return true;
    // A numeric close can enter the kernel and unregister without
    // acquiring the file registry.
    lock.unlock();
    usleep(100);
  }
}

// Unbounded factories (notably SCM_RIGHTS) use the first vacancy.
// Fill vacancies with non-writable files. A native embedding host
// serializes changes to vacant slots with operations that acquire files.
inline int PrivateKfdFd::guard_slots(bool &reserved, bool observer) {
  if (!can_guard_stdio(reserved, observer))
    return -1;
  const auto &host = libc_passthrough();
  int guards = 0;
  for (int i = 0; i < kFirstPrivate; ++i) {
    if (host_call(host.fcntl, ::fcntl, i, F_GETFD) >= 0)
      continue;
    if (errno != EBADF)
      return release_stdio(guards, -1);
    const int slot = host_call(host.openat, ::openat, AT_FDCWD, kGuard, O_PATH | O_CLOEXEC, 0);
    if (slot < 0)
      return release_stdio(guards, -1);
    if (slot < i && reserved) {
      guards |= 1 << slot;
      --i;
      continue;
    }
    if (slot != i) {
      // A kernel open can reserve a number before installing its file.
      // If it fails later the slot becomes vacant without a close.
      host_close_fd(slot);
      if (host_call(host.fcntl, ::fcntl, i, F_GETFD) < 0) {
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
      guards |= 1 << slot;
    }
  }
  return guards;
}

inline int PrivateKfdFd::release_stdio(int guards, int fd) {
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
  for (int i = 0; i < kFirstPrivate; ++i)
    if (guards & (1 << i)) {
      // A native range close can release the guard even in an
      // interposed process. Require the creating thread's O_PATH
      // directory, not just a reused number or another O_PATH.
      const int flags = host_call(libc_passthrough().fcntl, ::fcntl, i, F_GETFL);
      struct stat current {
      }, expected{};
      if (flags < 0 || !(flags & O_PATH) || ::fstatat(i, "", &current, AT_EMPTY_PATH) != 0 ||
          ::fstatat(AT_FDCWD, kGuard, &expected, 0) != 0 || current.st_dev != expected.st_dev ||
          current.st_ino != expected.st_ino)
        continue;
      host_close_fd(i);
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
  if (guard >= 0)
    host_close_fd(guard);
  if (result < 0)
    host_close_fd(fd);
  errno = error;
  return result;
}

template <typename F> int PrivateKfdFd::allocate_locked(F &factory, bool public_fd, bool observer) {
  const auto create = [&] {
    if (public_fd)
      return factory();
    bool reserved = false;
    int guards = guard_slots(reserved, observer);
    if (guards < 0)
      return -1;
    for (;;) {
      const int fd = factory();
      if (!observes_replacements_ && !reserved && fd >= 0 && fd < kFirstPrivate) {
        // An unobserved close raced the factory. The host may already
        // have redirected this number. Release only the known guards.
        errno = EBUSY;
        return release_stdio(guards, -1);
      }
      if (reserved && fd >= 0 && fd < kFirstPrivate) {
        retire_detached(fd, before_open());
        if (guard_released_slot(fd) < 0)
          return release_stdio(guards, -1);
        // Each retry fills a distinct standard slot. A one-shot
        // factory refuses a second call without repeating its effect.
        guards |= 1 << fd;
        continue;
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
    if (!slot || (public_fd && slot->returned_before_create_))
      return fd;
    // A libc close raced the vacancy check. Undo the allocation only
    // when the fixed dup could no longer install a file over it.
    if (slot->returned_before_create_)
      host_close_fd(fd);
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
public:
  explicit IsolatedFileTable(uintptr_t avoid = 0, size_t length = 0)
      : avoid_(avoid), length_(length) {}
  enum class Purpose { VmQuery };
  explicit IsolatedFileTable(Purpose) : avoid_(0), length_(0), vm_query_(true) {}
  bool active() const { return saved_cancel_state_ >= 0; }

  bool overlaps(uintptr_t start, size_t size) const {
    if (stack_ == MAP_FAILED || !size)
      return false;
    const auto base = reinterpret_cast<uintptr_t>(stack_);
    return base < start ? start - base < kBytes : base - start < size;
  }

  // The caller owns the worker until destruction. Start it before
  // acquiring the host mapping lock. Later calls only wake it.
  int start(int keep) {
    pthread_setcancelstate(PTHREAD_CANCEL_DISABLE, &saved_cancel_state_);
    pthread_attr_t attr;
    int error = pthread_attr_init(&attr);
    if (error) {
      restore_cancellation();
      return error;
    }
    error = prepare_stack(attr);
    if (!error)
      error = pthread_create(
          &thread_, &attr,
          [](void *arg) -> void * {
            auto &self = *static_cast<IsolatedFileTable *>(arg);
            for (;;) {
              self.request_.acquire();
              if (!self.task_)
                return nullptr;
              self.result_ = self.task_(self.arg_);
              self.reply_.release();
            }
          },
          this);
    pthread_attr_destroy(&attr);
    if (error) {
      release_stack();
      restore_cancellation();
      return error;
    }
    error = PrivateKfdFd::capture_table([&] { return call([&] { return isolate(keep); }); });
    if (error)
      stop();
    return error;
  }

  template <typename Use> int call(const Use &use) {
    arg_ = &use;
    task_ = [](const void *arg) { return (*static_cast<const Use *>(arg))(); };
    request_.release();
    reply_.acquire();
    return result_;
  }

  ~IsolatedFileTable() {
    if (active())
      stop();
  }

private:
  void restore_cancellation() {
    const int saved = saved_cancel_state_;
    saved_cancel_state_ = -1;
    pthread_setcancelstate(saved, nullptr);
  }

  void stop() {
    const int saved = errno;
    task_ = nullptr;
    request_.release();
    pthread_join(thread_, nullptr);
    release_stack();
    restore_cancellation();
    errno = saved;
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
  static inline constinit std::atomic<pid_t> owners_[kSlots]{};

  int prepare_stack(pthread_attr_t &attr) {
    const auto process = getpid();
    const size_t page = static_cast<size_t>(getpagesize());
    constexpr size_t reader = kSlots - 1;
    for (size_t i = vm_query_ ? reader : 0; i < (vm_query_ ? kSlots : reader);) {
      // An unused-context fork can inherit leases held by threads
      // that do not exist in the child.
      auto owner = owners_[i].load();
      if (owner == process || !owners_[i].compare_exchange_strong(owner, process)) {
        if (vm_query_)
          owners_[i].wait(process);
        else
          ++i;
        continue;
      }
      slot_ = i;
      stack_ = stacks_[i];
      if (overlaps(avoid_, length_)) {
        release_stack();
        return ENOMEM;
      }
      host_call(libc_passthrough().madvise, ::madvise, stack_, kBytes, MADV_NOHUGEPAGE);
      if (host_call(libc_passthrough().mprotect, ::mprotect, stack_, page, PROT_NONE) != 0)
        return errno;
      return pthread_attr_setstack(&attr, stacks_[i] + page, kBytes - page);
    }
    return EAGAIN;
  }

  void release_stack() {
    if (stack_ == MAP_FAILED)
      return;
    const size_t page = static_cast<size_t>(getpagesize());
    host_call(libc_passthrough().mprotect, ::mprotect, stack_, page, PROT_READ | PROT_WRITE);
    host_call(libc_passthrough().madvise, ::madvise, stack_, kBytes, MADV_DONTNEED);
    stack_ = MAP_FAILED;
    owners_[slot_].store(0);
    if (vm_query_)
      owners_[slot_].notify_one();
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
    // The statmount ABI uses a 32-byte request and a 512-byte
    // reply. Use it even when the build headers predate BY_FD.
    struct {
      uint32_t size, fd;
      uint64_t id, mask, ns;
    } req{32, fd, 0, 1 /* STATMOUNT_SB_BASIC */, 0};
    uint64_t mount[64]{};
    if (syscall(SYS_statmount, &req, mount, sizeof(mount), 1U /* STATMOUNT_BY_FD */) == 0)
      return (mount[1] & 1) && local_filesystem(static_cast<unsigned>(mount[3]));
    if (errno == EBADF)
      return true;

    // Anonymous mounts have no mount ID. Avoid fstatfs even on
    // older kernels: it can contact a blocked filesystem server.
    char path[64], name[64]{};
    std::snprintf(path, sizeof(path), "/proc/thread-self/fd/%u", fd);
    if (::readlinkat(AT_FDCWD, path, name, sizeof(name) - 1) < 0)
      return host_call(libc_passthrough().fcntl, ::fcntl, fd, F_GETFD) < 0 && errno == EBADF;
    // Without F_DUPFD_QUERY the private eventfd probe keeps two
    // references to /proc/self/fdinfo/<slot>. The calling thread
    // holds the registry lock across this check and the table copy.
    if (std::strncmp(name, "/proc/", 6) == 0 && *PrivateKfdFd::find(static_cast<int>(fd))) {
      char pid[16]{};
      if (::readlinkat(AT_FDCWD, "/proc/self", pid, sizeof(pid) - 1) <= 0)
        return false;
      std::snprintf(path, sizeof(path), "/proc/%s/fdinfo/", pid);
      const size_t prefix = std::strlen(path);
      if (std::strncmp(name, path, prefix) != 0)
        return false;
      const size_t digits = std::strspn(name + prefix, "0123456789");
      return digits > 0 && digits <= 10 && name[prefix + digits] == '\0';
    }
    return std::strncmp(name, "pipe:[", 6) == 0 || std::strncmp(name, "socket:[", 8) == 0 ||
           std::strncmp(name, "anon_inode:", 11) == 0 || std::strncmp(name, "/memfd:", 7) == 0 ||
           std::strcmp(name, "/dev/null") == 0 || std::strcmp(name, "/dev/zero") == 0;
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
    case OVERLAYFS_SUPER_MAGIC:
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
    sigset_t blocked;
    sigfillset(&blocked);
    if (pthread_sigmask(SIG_SETMASK, &blocked, nullptr))
      return EMFILE;
    // Only this signal-masked worker excludes new opens. It never
    // calls interposed operations while the count is negative.
    int idle = 0;
    if (!PrivateKfdFd::installs_.compare_exchange_strong(idle, -1))
      return EBUSY;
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
    if (const int error = PrivateKfdFd::check_redirects(last, can_copy))
      return error;
    for (unsigned i = 0; i <= last; ++i)
      if (!can_copy(i))
        return EMFILE;
    // Copy only the bounded prefix, even on older libc. A separate unshare
    // duplicates the rest of the table and can flush unrelated files.
    auto unshare_range = [](unsigned low, unsigned high) {
      if (auto close_range = libc_passthrough().close_range)
        return close_range(low, high, unshare_files);
      return static_cast<int>(::syscall(SYS_close_range, low, high, unshare_files));
    };
    if (unshare_range(first, ~0U) != 0)
      return EMFILE;
    if (keep > 0 && unshare_range(0U, first - 2U) != 0)
      return EMFILE;
    return 0;
  }

  int saved_cancel_state_ = -1;
  pthread_t thread_{};
  std::binary_semaphore request_{0}, reply_{0};
  const void *arg_ = nullptr;
  int (*task_)(const void *) = nullptr;
  int result_ = 0;
};

template <typename Use> int isolated_file_table(int keep, const Use &use) {
  IsolatedFileTable table;
  const int error = table.start(keep);
  return error ? error : table.call(use);
}

// Keep parsing, buffers and other C++ allocation on the calling
// thread. A short-lived reader must never create a malloc arena in
// a hole that an application may later fill with a fixed mapping.
class ProcReader {
public:
  explicit ProcReader(int fd, IsolatedFileTable *table = nullptr) : fd_(fd), table_(table) {}
  int fd() const { return fd_; }

  ssize_t read(void *buffer, size_t count) const {
    return invoke(
        [&](int fd) { return host_call(libc_passthrough().read, ::read, fd, buffer, count); });
  }

  ssize_t pread(void *buffer, size_t count, off_t offset) const {
    return invoke([&](int fd) { return ::pread(fd, buffer, count, offset); });
  }

  int ioctl(unsigned long request, void *data) const {
    return invoke(
        [&](int fd) { return host_call(libc_passthrough().ioctl, ::ioctl, fd, request, data); });
  }

  void close() const {
    invoke([](int fd) {
      host_close_fd(fd);
      return 0;
    });
  }

private:
  template <typename Operation> long invoke(Operation operation) const {
    if (!table_)
      return operation(fd_);
    long result = -1;
    const int error = table_->call([&] {
      result = operation(fd_);
      return result < 0 ? errno : 0;
    });
    if (error)
      errno = error;
    return result;
  }

  int fd_;
  IsolatedFileTable *table_;
};

// Hold a procfs descriptor only for the duration of one query.
template <typename Read>
int read_proc_file(const char *path, const Read &read, int flags = O_RDONLY | O_CLOEXEC,
                   IsolatedFileTable *worker = nullptr, bool recheck = false) {
  DeferCancellation guard;
  PrivateKfdFd source(PrivateKfdFd::Mode::Busy);
  auto open = [&] {
    return static_cast<int>(
        host_call(libc_passthrough().openat, ::openat, AT_FDCWD, path, flags | O_CLOEXEC, 0));
  };
  source.open_observer(open);
  if (source)
    return read(ProcReader(source.get()));
  if (errno != EMFILE && errno != EBUSY)
    return errno;

  IsolatedFileTable temporary;
  if (!worker)
    worker = &temporary;
  if (!worker->active()) {
    // Capacity changed after preflight. Do not start a new thread
    // under the host mapping lock.
    if (recheck)
      return EAGAIN;
    if (const int error = worker->start(-1))
      return error;
  }
  int fd = -1;
  const int status = worker->call([&] {
    fd = open();
    return fd < 0 ? errno : 0;
  });
  if (status)
    return status;
  const ProcReader reader(fd, worker);
  const int error = read(reader);
  reader.close();
  return error;
}

template <typename Read> int read_vm_maps(const Read &read) {
  IsolatedFileTable worker(IsolatedFileTable::Purpose::VmQuery);
  return read_proc_file("/proc/self/maps", read, O_RDONLY | O_CLOEXEC, &worker);
}

} // namespace rocjitsu
