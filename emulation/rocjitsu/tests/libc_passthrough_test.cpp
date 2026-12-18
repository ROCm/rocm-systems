// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/kmd/linux/host_process.h"
#include "rocjitsu/kmd/linux/host_word_wait.h"
#include "rocjitsu/kmd/linux/libc_passthrough.h"

#include <gtest/gtest.h>

#include <array>
#include <atomic>
#include <barrier>
#include <cerrno>
#include <climits>
#include <csignal>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fcntl.h>
#include <poll.h>
#include <sys/wait.h>
#include <thread>

namespace {
bool hide_optional_symbols = false;
std::atomic<unsigned> openat_resolutions{0};

struct WaitExit {
  bool during_setup;
  bool destroyed = false;
  bool returned = false;
  std::atomic<uint32_t> word{0};
};
thread_local WaitExit *wait_exit = nullptr;
thread_local bool interrupt_poll = false;
thread_local rocjitsu::HostWaitGeneration *notify_without_fd = nullptr;
thread_local bool *observed_poll = nullptr;
thread_local bool *signal_pending_at_post = nullptr;
volatile std::sig_atomic_t wake_signal_delivered = 0;
} // namespace

extern "C" void *__real_dlsym(void *, const char *);
extern "C" int __real_sem_init(sem_t *, int, unsigned);
extern "C" int __real_sem_destroy(sem_t *);
extern "C" int __real_sem_post(sem_t *);

namespace {
void before_poll(nfds_t count, const timespec *timeout) {
  if (notify_without_fd) {
    EXPECT_EQ(count, 0u);
    EXPECT_NE(timeout, nullptr);
    if (timeout) {
      EXPECT_EQ(timeout->tv_sec, 0);
      EXPECT_LE(timeout->tv_nsec, 2'000'000L);
    }
    notify_without_fd->notify();
    notify_without_fd = nullptr;
  }
  if (observed_poll) {
    *observed_poll = true;
  }
  if (interrupt_poll) {
    interrupt_poll = false;
    pthread_kill(pthread_self(), SIGUSR1);
  }
}
} // namespace

extern "C" int __real_ppoll(pollfd *, nfds_t, const timespec *, const sigset_t *);
extern "C" int __wrap_ppoll(pollfd *fds, nfds_t count, const timespec *timeout,
                            const sigset_t *mask) {
  before_poll(count, timeout);
  return __real_ppoll(fds, count, timeout, mask);
}

#if defined(__GLIBC__)
// Fortified callers can reach glibc's checked entry point directly.
extern "C" int __real___ppoll_chk(pollfd *, nfds_t, const timespec *, const sigset_t *, size_t);
extern "C" int __wrap___ppoll_chk(pollfd *fds, nfds_t count, const timespec *timeout,
                                  const sigset_t *mask, size_t fds_size) {
  before_poll(count, timeout);
  return __real___ppoll_chk(fds, count, timeout, mask, fds_size);
}
#endif

extern "C" int __wrap_sem_init(sem_t *event, int shared, unsigned value) {
  const int result = __real_sem_init(event, shared, value);
  if (result == 0 && wait_exit && wait_exit->during_setup) {
    pthread_kill(pthread_self(), SIGSYS);
  }
  return result;
}

extern "C" int __wrap_sem_destroy(sem_t *event) {
  if (wait_exit && !wait_exit->during_setup) {
    pthread_kill(pthread_self(), SIGSYS);
  }
  const int result = __real_sem_destroy(event);
  if (wait_exit) {
    wait_exit->destroyed = result == 0;
  }
  return result;
}

extern "C" int __wrap_sem_post(sem_t *event) {
  if (signal_pending_at_post) {
    sigset_t pending{};
    *signal_pending_at_post = pthread_kill(pthread_self(), SIGUSR1) == 0 &&
                              sigpending(&pending) == 0 && sigismember(&pending, SIGUSR1) == 1;
  }
  return __real_sem_post(event);
}

// Exercise the real legacy libc entry points on modern hosts too.
extern "C" void *__wrap_dlsym(void *handle, const char *name) {
  if (handle == RTLD_NEXT && std::strcmp(name, "openat") == 0) {
    openat_resolutions.fetch_add(1, std::memory_order_relaxed);
  }
  if (hide_optional_symbols) {
    for (const char *symbol : {"pidfd_open", "close_range", "getdents64", "sem_clockwait"}) {
      if (std::strcmp(name, symbol) == 0) {
        return nullptr;
      }
    }
  }
  if (std::getenv("RJ_TEST_LEGACY_STAT")) {
#if defined(__GLIBC__) && defined(__x86_64__)
    if (std::strcmp(name, "realpath") == 0) {
      if (auto *legacy = dlvsym(handle, name, "GLIBC_2.2.5")) {
        return legacy;
      }
    }
#endif
    for (const char *symbol : {"stat", "lstat", "fstat", "stat64", "lstat64", "fstat64"}) {
      if (std::strcmp(name, symbol) == 0) {
        return nullptr;
      }
    }
  }
  return __real_dlsym(handle, name);
}

TEST(LibcPassthroughTest, OptionalFunctionsPreserveDescriptorDiscoveryAndDeadlines) {
  auto &host = rocjitsu::libc_passthrough();
  host.resolve();
  ASSERT_TRUE(host.ready());
  if (hide_optional_symbols) {
    EXPECT_EQ(host.pidfd_open, nullptr);
    EXPECT_EQ(host.close_range, nullptr);
    EXPECT_EQ(host.getdents64, nullptr);
    EXPECT_EQ(host.sem_clockwait, nullptr);
    EXPECT_EQ(rocjitsu::host_pidfd_open(getpid(), 0), -1);
    EXPECT_EQ(errno, ENOSYS);
  }

  const rocjitsu::UniqueDriverFd descriptor(::open("/dev/null", O_RDONLY | O_CLOEXEC));
  ASSERT_TRUE(descriptor);
  static int selected;
  selected = descriptor.get();
  EXPECT_TRUE(rocjitsu::visit_open_descriptors([](int fd) {
    if (fd == selected) {
      selected = -1;
    }
    return true;
  }));
  EXPECT_EQ(selected, -1);

  rocjitsu::HostWaitGeneration word;
  word.notify();
  timespec now{};
  ASSERT_EQ(clock_gettime(CLOCK_MONOTONIC, &now), 0);
  EXPECT_EQ(rocjitsu::HostWaitGeneration::Waiter{}.wait_until(word, 0, &now), 0);
  EXPECT_EQ(rocjitsu::HostWaitGeneration::Waiter{}.wait_until(word, 1, &now), ETIMEDOUT);
}

TEST(LibcPassthroughTest, PrivateFileTableUnsharesWithoutTheOptionalCloseRangeSymbol) {
  auto &host = rocjitsu::libc_passthrough();
  host.resolve();
  if (hide_optional_symbols) {
    ASSERT_EQ(host.close_range, nullptr);
  }
  const pid_t child = fork();
  ASSERT_GE(child, 0);
  if (child == 0) {
    // Copy only known local files into the private table, regardless of the
    // test runner's redirections. These changes are confined to this child.
    const int local = ::open("/dev/null", O_RDWR | O_CLOEXEC);
    if (local < 0)
      _exit(1);
    for (int fd = 0; fd < 3; ++fd)
      if (::dup2(local, fd) < 0)
        _exit(2);
    for (int fd = 3; fd < static_cast<int>(sizeof(unsigned long) * CHAR_BIT); ++fd)
      ::close(fd);
    const int error = rocjitsu::isolated_file_table(
        -1, [] { return ::fcntl(STDOUT_FILENO, F_GETFD) < 0 && errno == EBADF ? 0 : EIO; });
    _exit(error == 0 && ::fcntl(STDOUT_FILENO, F_GETFD) >= 0 ? 0 : 3);
  }
  int status = 0;
  ASSERT_EQ(waitpid(child, &status, 0), child);
  ASSERT_TRUE(WIFEXITED(status));
  EXPECT_EQ(WEXITSTATUS(status), 0);
}

TEST(LibcPassthroughTest, PinnedProcessReportsExitBeforeAndAfterReaping) {
  auto &host = rocjitsu::libc_passthrough();
  host.resolve();
  int pipe[2];
  ASSERT_EQ(pipe2(pipe, O_CLOEXEC), 0);
  const pid_t child = fork();
  ASSERT_GE(child, 0);
  if (child == 0) {
    close(pipe[1]);
    char byte;
    _exit(read(pipe[0], &byte, 1) == 0 ? 0 : 1);
  }
  close(pipe[0]);
  rocjitsu::HostProcessMonitor monitor;
  rocjitsu::PrivateKfdFd directory;
  EXPECT_EQ(monitor.pin(child, &directory), 0);
  EXPECT_TRUE(directory);
  if (hide_optional_symbols) {
    EXPECT_EQ(monitor.pidfd(), -1);
  }
  EXPECT_EQ(monitor.is_exited(), 0);
  close(pipe[1]);
  siginfo_t info{};
  EXPECT_EQ(waitid(P_PID, child, &info, WEXITED | WNOWAIT), 0);
  EXPECT_EQ(info.si_status, 0);
  EXPECT_EQ(monitor.is_exited(), 1);
  EXPECT_EQ(waitpid(child, nullptr, 0), child);
  EXPECT_EQ(monitor.is_exited(), 1);
}

TEST(LibcPassthroughTest, ProcessPinRejectsIndividualThreadIds) {
  rocjitsu::libc_passthrough().resolve();
  std::thread worker([] {
    char path[64]{};
    ASSERT_GT(readlink("/proc/thread-self", path, sizeof(path) - 1), 0);
    const char *slash = std::strrchr(path, '/');
    ASSERT_NE(slash, nullptr);
    const auto tid = static_cast<pid_t>(std::strtol(slash + 1, nullptr, 10));
    ASSERT_GT(tid, 0);
    ASSERT_NE(tid, getpid());
    rocjitsu::HostProcessMonitor monitor;
    EXPECT_LT(monitor.pin(tid), 0);
  });
  worker.join();
}

TEST(LibcPassthroughTest, FailedProcessPinPreservesIdentityAndError) {
  auto &host = rocjitsu::libc_passthrough();
  host.resolve();
  rocjitsu::HostProcessMonitor monitor;
  rocjitsu::PrivateKfdFd directory;
  ASSERT_EQ(monitor.pin(getpid(), &directory), 0);
  const int original = directory.get();
  const auto saved = host.pidfd_open;
  host.pidfd_open = [](pid_t, unsigned) {
    errno = EPERM;
    return -1;
  };
  const int result = monitor.pin(getpid(), &directory);
  host.pidfd_open = saved;
  EXPECT_EQ(result, -EPERM);
  EXPECT_EQ(directory.get(), original);
  EXPECT_EQ(monitor.is_exited(), 0);
}

TEST(LibcPassthroughTest, NotificationAfterRegistrationSurvivesUntilTheWait) {
  auto &host = rocjitsu::libc_passthrough();
  host.resolve();
  ASSERT_TRUE(host.ready());
  static std::atomic<uint32_t> word{1};
  const auto saved = host.sem_clockwait;
  host.sem_clockwait = [](sem_t *event, clockid_t clock, const timespec *) {
    EXPECT_EQ(clock, CLOCK_MONOTONIC);
    // Include unrelated words sharing a bucket. Only the matching word
    // may post, and a post before the thread blocks must remain available.
    std::array<std::atomic<uint32_t>, 1024> unrelated{};
    for (const auto &other : unrelated) {
      rocjitsu::HostWordWait::wake(other);
    }
    EXPECT_EQ(sem_trywait(event), -1);
    EXPECT_EQ(errno, EAGAIN);
    rocjitsu::HostWordWait::wake(word);
    const int result = sem_trywait(event);
    EXPECT_EQ(result, 0);
    return result;
  };
  rocjitsu::HostWordWait::wait(word, 1, 1000000L);
  host.sem_clockwait = saved;
}

TEST(LibcPassthroughTest, BackingLockWakeDefersSignalsUntilAfterUnlock) {
  auto &host = rocjitsu::libc_passthrough();
  host.resolve();
  ASSERT_TRUE(host.ready());
  struct sigaction action {
  }, previous{};
  action.sa_handler = +[](int) { wake_signal_delivered = 1; };
  sigemptyset(&action.sa_mask);
  ASSERT_EQ(sigaction(SIGUSR1, &action, &previous), 0);

  static std::atomic<uint32_t> word{0};
  const auto saved = host.sem_clockwait;
  host.sem_clockwait = +[](sem_t *event, clockid_t, const timespec *) {
    rocjitsu::HostWordWait::wake(word);
    const int result = sem_trywait(event);
    EXPECT_EQ(result, 0);
    return result;
  };
  bool pending = false;
  wake_signal_delivered = 0;
  signal_pending_at_post = &pending;
  rocjitsu::HostWordWait::wait(word, 0, 1000000L);
  signal_pending_at_post = nullptr;
  host.sem_clockwait = saved;
  EXPECT_EQ(sigaction(SIGUSR1, &previous, nullptr), 0);
  EXPECT_TRUE(pending);
  EXPECT_EQ(wake_signal_delivered, 1);
}

TEST(LibcPassthroughTest, OneSignalDuringInterruptibleWaitSetupReturnsEintr) {
  struct sigaction action {
  }, previous{};
  action.sa_handler = +[](int) {};
  sigemptyset(&action.sa_mask);
  ASSERT_EQ(sigaction(SIGUSR1, &action, &previous), 0);
  rocjitsu::HostWaitGeneration word;
  timespec deadline{};
  ASSERT_EQ(clock_gettime(CLOCK_MONOTONIC, &deadline), 0);
  ++deadline.tv_sec;
  interrupt_poll = true;
  EXPECT_EQ(rocjitsu::HostWaitGeneration::Waiter{}.wait_until(word, 0, &deadline), EINTR);
  EXPECT_FALSE(interrupt_poll);
  EXPECT_EQ(sigaction(SIGUSR1, &previous, nullptr), 0);
}

TEST(LibcPassthroughTest, BlockedSignalRemainsPendingAcrossInterruptibleWait) {
  struct sigaction action {
  }, saved{};
  action.sa_handler = +[](int) {};
  sigemptyset(&action.sa_mask);
  ASSERT_EQ(sigaction(SIGUSR1, &action, &saved), 0);
  sigset_t blocked, previous, pending, current;
  sigemptyset(&blocked);
  sigaddset(&blocked, SIGUSR1);
  ASSERT_EQ(pthread_sigmask(SIG_BLOCK, &blocked, &previous), 0);
  rocjitsu::HostWaitGeneration word;
  timespec deadline{};
  EXPECT_EQ(clock_gettime(CLOCK_MONOTONIC, &deadline), 0);
  deadline.tv_nsec += 20'000'000;
  deadline.tv_sec += deadline.tv_nsec / 1'000'000'000;
  deadline.tv_nsec %= 1'000'000'000;
  interrupt_poll = true;
  EXPECT_EQ(rocjitsu::HostWaitGeneration::Waiter{}.wait_until(word, 0, &deadline), ETIMEDOUT);
  EXPECT_FALSE(interrupt_poll);
  EXPECT_EQ(pthread_sigmask(SIG_SETMASK, nullptr, &current), 0);
  EXPECT_EQ(sigismember(&current, SIGUSR1), 1);
  EXPECT_EQ(sigpending(&pending), 0);
  EXPECT_EQ(sigismember(&pending, SIGUSR1), 1);
  const timespec zero{};
  EXPECT_EQ(sigtimedwait(&blocked, nullptr, &zero), SIGUSR1);
  EXPECT_EQ(pthread_sigmask(SIG_SETMASK, &previous, nullptr), 0);
  EXPECT_EQ(sigaction(SIGUSR1, &saved, nullptr), 0);
}

TEST(LibcPassthroughTest, ExhaustedDescriptorsStillObserveGenerationChanges) {
  auto &host = rocjitsu::libc_passthrough();
  host.resolve();
  const auto saved = host.eventfd;
  host.eventfd = [](unsigned, int) noexcept {
    errno = EMFILE;
    return -1;
  };
  rocjitsu::HostWaitGeneration word;
  timespec deadline{};
  EXPECT_EQ(clock_gettime(CLOCK_MONOTONIC, &deadline), 0);
  ++deadline.tv_sec;
  notify_without_fd = &word;
  EXPECT_EQ(rocjitsu::HostWaitGeneration::Waiter{}.wait_until(word, 0, &deadline), 0);
  EXPECT_EQ(notify_without_fd, nullptr);
  notify_without_fd = nullptr;
  host.eventfd = saved;
}

TEST(LibcPassthroughTest, InternalWaitAndClosePreserveDeferredCancellation) {
  rocjitsu::libc_passthrough().resolve();
  struct State {
    int fd;
    rocjitsu::HostWaitGeneration word{};
    bool returned = false;
    bool polled = false;
  } state{::open("/dev/null", O_RDONLY | O_CLOEXEC)};
  ASSERT_GE(state.fd, 0);
  pthread_t thread;
  const auto wait_and_close = +[](void *argument) -> void * {
    auto &owner = *static_cast<State *>(argument);
    timespec deadline{};
    if (clock_gettime(CLOCK_MONOTONIC, &deadline) != 0 || pthread_cancel(pthread_self()) != 0) {
      return nullptr;
    }
    // Cancellation is pending on entry. Only the explicit test at the end
    // may consume it, after releasing the driver's internal resources.
    ++deadline.tv_sec;
    observed_poll = &owner.polled;
    (void)rocjitsu::HostWaitGeneration::Waiter{}.wait_until(owner.word, 0, &deadline);
    observed_poll = nullptr;
    rocjitsu::host_close_fd(owner.fd);
    owner.returned = true;
    pthread_testcancel();
    return nullptr;
  };
  ASSERT_EQ(pthread_create(&thread, nullptr, wait_and_close, &state), 0);
  void *result = nullptr;
  ASSERT_EQ(pthread_join(thread, &result), 0);
  EXPECT_EQ(result, PTHREAD_CANCELED);
  EXPECT_TRUE(state.returned);
  EXPECT_TRUE(state.polled);
  if (!state.returned) {
    ::close(state.fd);
  }
}

TEST(LibcPassthroughTest, NativeExitDuringWaitSetupOrRemovalReleasesTheWaiter) {
  auto &host = rocjitsu::libc_passthrough();
  host.resolve();
  // glibc can load the unwinder on the first native exit. Do that outside
  // the signal handler even when this test runs alone.
  pthread_t first;
  const auto exit_thread = +[](void *) -> void * { pthread_exit(nullptr); };
  ASSERT_EQ(pthread_create(&first, nullptr, exit_thread, nullptr), 0);
  ASSERT_EQ(pthread_join(first, nullptr), 0);
  struct sigaction action {
  }, previous{};
  action.sa_handler = +[](int) { pthread_exit(nullptr); };
  sigemptyset(&action.sa_mask);
  ASSERT_EQ(sigaction(SIGSYS, &action, &previous), 0);

  // Exercise both transitions even on a libc without sem_clockwait.
  const auto saved = host.sem_clockwait;
  host.sem_clockwait = [](sem_t *, clockid_t, const timespec *) { return 0; };
  // A native thread avoids freeing a std::thread closure during signal exit.
  const auto run_wait = +[](void *argument) -> void * {
    wait_exit = static_cast<WaitExit *>(argument);
    rocjitsu::HostWordWait::wait(wait_exit->word, 0, 1000000L);
    wait_exit->returned = true;
    return nullptr;
  };
  for (bool during_setup : {true, false}) {
    SCOPED_TRACE(during_setup);
    WaitExit observation{during_setup};
    pthread_t worker;
    const int started = pthread_create(&worker, nullptr, run_wait, &observation);
    EXPECT_EQ(started, 0);
    if (started != 0) {
      break;
    }
    EXPECT_EQ(pthread_join(worker, nullptr), 0);
    EXPECT_FALSE(observation.returned);
    EXPECT_TRUE(observation.destroyed);
    if (observation.destroyed) {
      rocjitsu::HostWordWait::wake(observation.word);
    }
  }
  host.sem_clockwait = saved;
  EXPECT_EQ(sigaction(SIGSYS, &previous, nullptr), 0);
}

TEST(LibcPassthroughTest, StatEntryPointsPreserveMetadataAndErrors) {
  auto &real = rocjitsu::libc_passthrough();
  real.resolve();
  ASSERT_TRUE(real.ready());
  ASSERT_NE(real.stat, nullptr);
  ASSERT_NE(real.lstat, nullptr);
  ASSERT_NE(real.fstat_fn, nullptr);
  ASSERT_NE(real.stat64_fn, nullptr);
  ASSERT_NE(real.lstat64_fn, nullptr);
  ASSERT_NE(real.fstat64_fn, nullptr);

  // /proc/self is a symlink; stat must follow it while lstat must not.
  struct stat path {
  }, descriptor{}, link{};
  ASSERT_EQ(real.stat("/proc/self", &path), 0);
  EXPECT_TRUE(S_ISDIR(path.st_mode));
  ASSERT_EQ(real.lstat("/proc/self", &link), 0);
  EXPECT_TRUE(S_ISLNK(link.st_mode));
  int fd = ::open("/proc/self", O_RDONLY | O_DIRECTORY | O_CLOEXEC);
  ASSERT_GE(fd, 0);
  rocjitsu::UniqueDriverFd owned(fd);
  ASSERT_EQ(real.fstat_fn(fd, &descriptor), 0);
  EXPECT_EQ(descriptor.st_ino, path.st_ino);
  EXPECT_EQ(descriptor.st_dev, path.st_dev);
  EXPECT_EQ(descriptor.st_mode, path.st_mode);

  struct stat64 large_path {
  }, large_descriptor{}, large_link{};
  ASSERT_EQ(real.stat64_fn("/proc/self", &large_path), 0);
  ASSERT_EQ(real.lstat64_fn("/proc/self", &large_link), 0);
  ASSERT_EQ(real.fstat64_fn(fd, &large_descriptor), 0);
  EXPECT_EQ(large_path.st_ino, path.st_ino);
  EXPECT_EQ(large_descriptor.st_ino, descriptor.st_ino);
  EXPECT_EQ(large_link.st_ino, link.st_ino);
  EXPECT_TRUE(S_ISDIR(large_path.st_mode));
  EXPECT_TRUE(S_ISLNK(large_link.st_mode));

  for (auto fn : {real.stat, real.lstat}) {
    errno = 0;
    EXPECT_EQ(fn("/proc/self/rocjitsu-nonexistent", &path), -1);
    EXPECT_EQ(errno, ENOENT);
  }
  for (auto fn : {real.stat64_fn, real.lstat64_fn}) {
    errno = 0;
    EXPECT_EQ(fn("/proc/self/rocjitsu-nonexistent", &large_path), -1);
    EXPECT_EQ(errno, ENOENT);
  }
  errno = 0;
  EXPECT_EQ(real.fstat_fn(-1, &descriptor), -1);
  EXPECT_EQ(errno, EBADF);
  errno = 0;
  EXPECT_EQ(real.fstat64_fn(-1, &large_descriptor), -1);
  EXPECT_EQ(errno, EBADF);
}

TEST(LibcPassthroughTest, RealpathAllocatesAndAcceptsCallerBuffer) {
  auto &real = rocjitsu::libc_passthrough();
  real.resolve();
  ASSERT_TRUE(real.ready());
  char buffer[PATH_MAX];
  ASSERT_EQ(real.realpath_fn("/proc/self", buffer), buffer);
  char *allocated = real.realpath_fn("/proc/self", nullptr);
  ASSERT_NE(allocated, nullptr);
  EXPECT_STREQ(allocated, buffer);
  std::free(allocated);
  EXPECT_EQ(real.realpath_fn("/proc/self/rocjitsu-nonexistent", nullptr), nullptr);
  EXPECT_EQ(errno, ENOENT);
}

TEST(LibcPassthroughTest, ConcurrentFirstUseResolvesOneCompleteTable) {
  rocjitsu::LibcPassthrough table;
  const auto before = openat_resolutions.load();
  std::array<std::jthread, 8> workers;
  std::barrier start(static_cast<std::ptrdiff_t>(workers.size()));
  for (auto &worker : workers) {
    worker = std::jthread([&] {
      start.arrive_and_wait();
      table.resolve();
      EXPECT_TRUE(table.ready());
      EXPECT_NE(table.openat, nullptr);
      EXPECT_NE(table.exit_immediately, nullptr);
    });
  }
  for (auto &worker : workers) {
    worker.join();
  }
  EXPECT_EQ(openat_resolutions.load(), before + 1);
}

int main(int argc, char **argv) {
  if (argc > 1 && std::strcmp(argv[1], "--missing-optional-symbols") == 0) {
    hide_optional_symbols = true;
    --argc;
    ++argv;
  }
  testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
