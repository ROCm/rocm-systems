/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

/**
 * Helper for Unit_hipMemGetInfo_ConsistentAcrossConcurrentInit (ROCM-35934).
 *
 * Four processes per device, started together, each bringing HIP up and reading hipMemGetInfo.
 * Readers on one device must report the same free memory.
 *
 * Each reader is a fresh exec: a child forked after HIP init cannot call hipMemGetInfo at all.
 * They meet at two gates, the first so none gets a whole spawn's head start, the second so no
 * reader's teardown frees memory while another is still querying. What lies between, HIP init
 * and the query, is deliberately ungated: that is the race. A round catches the regression about
 * nine times in ten, so it runs five and blames the runtime when two of them disagree.
 */

#include <fcntl.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <hip/hip_runtime.h>

namespace {
constexpr int kReadersPerDevice = 4;

// One round is the ticket's probe. It is a race, and hides when every reader happens to finish
// reserving before any of them reads, so a round catches the regression about nine times in ten.
// Two rounds must disagree before the runtime is blamed, so that a round disturbed from outside
// cannot fail the test on its own; five rounds hold detection above 99.9%.
constexpr int kRounds = 5;
constexpr int kRoundsToFail = 2;

// Readers share one pipe. A record this size is written atomically, so they arrive whole and
// need no parsing; each carries its own identity, so they need not arrive in order.
struct Reading {
  int device;
  int index;
  size_t freeMiB;
};

// Readers on a device agree to the MiB in almost every round, but one has been seen a few MiB
// off. The regression is two orders of magnitude larger: measured per round on gfx1250, a sound
// runtime spreads 0 MiB and the regression 140 to 426.
constexpr size_t kToleranceMiB = 16;

// A write this small lands in one piece, so only an interrupted call needs retrying; reads carry
// no such guarantee. (hip::readAll and hip::writeAll do this, but reaching them would put a
// Catch2 dependency on a helper that has no other use for one.)
bool WriteRecord(int fd, const Reading& record) {
  ssize_t written = 0;
  do {
    written = write(fd, &record, sizeof(record));
  } while (written < 0 && errno == EINTR);
  return written == static_cast<ssize_t>(sizeof(record));
}

bool ReadRecord(int fd, Reading& record) {
  char* at = reinterpret_cast<char*>(&record);
  for (size_t done = 0; done < sizeof(record);) {
    const ssize_t got = read(fd, at + done, sizeof(record) - done);
    if (got <= 0) {
      if (got < 0 && errno == EINTR) continue;
      return false;
    }
    done += static_cast<size_t>(got);
  }
  return true;
}

// False unless the parent closed the gate. Only an interrupted read is worth retrying.
bool WaitAtGate(int fd) {
  char ignored = 0;
  ssize_t got = 0;
  do {
    got = read(fd, &ignored, 1);
  } while (got < 0 && errno == EINTR);
  return got == 0;
}

int Reader(int device, int index, int startFd, int holdFd) {
  if (!WaitAtGate(startFd)) return 2;
  if (hipSetDevice(device) != hipSuccess) return 2;
  (void)hipFree(nullptr);
  size_t freeBytes = 0, totalBytes = 0;
  if (hipMemGetInfo(&freeBytes, &totalBytes) != hipSuccess) return 2;
  const Reading reading{device, index, freeBytes / (1024 * 1024)};
  if (!WriteRecord(STDOUT_FILENO, reading)) return 2;
  // Give up the last writer before waiting, so that a reader which died before reporting shows
  // up as an end of stream rather than leaving the parent waiting on a record never to come.
  close(STDOUT_FILENO);
  return WaitAtGate(holdFd) ? 0 : 2;
}

// Agreed and Disagreed are verdicts on the runtime; Failed means the round could not be run.
enum class Round { Agreed, Disagreed, Failed };

Round RunRound(int devices, const char* self) {
  // A gate's writer must not survive exec, or a reader holds its own gate open forever.
  int fds[6] = {-1, -1, -1, -1, -1, -1};
  int* start = fds;
  int* hold = fds + 2;
  int* out = fds + 4;
  bool ok = pipe(start) == 0 && pipe(hold) == 0 && pipe(out) == 0 &&
            fcntl(start[1], F_SETFD, FD_CLOEXEC) == 0 && fcntl(hold[1], F_SETFD, FD_CLOEXEC) == 0;
  if (!ok) printf("pipe setup failed\n");

  std::vector<pid_t> readers;
  for (int device = 0; ok && device < devices; ++device) {
    for (int i = 0; i < kReadersPerDevice; ++i) {
      const pid_t pid = fork();
      if (pid < 0) {
        printf("fork failed\n");
        ok = false;
        break;
      }
      if (pid == 0) {
        char args[4][16];
        snprintf(args[0], sizeof(args[0]), "%d", device);
        snprintf(args[1], sizeof(args[1]), "%d", static_cast<int>(readers.size()));
        snprintf(args[2], sizeof(args[2]), "%d", start[0]);
        snprintf(args[3], sizeof(args[3]), "%d", hold[0]);
        if (dup2(out[1], STDOUT_FILENO) >= 0) {
          close(out[1]);  // the dup is the only writer a reader should carry
          execl("/proc/self/exe", self, "--reader", args[0], args[1], args[2], args[3],
                static_cast<char*>(nullptr));
        }
        _exit(127);
      }
      readers.push_back(pid);
    }
  }

  close(start[0]);
  close(hold[0]);
  close(out[1]);
  close(start[1]);  // starting gun

  std::vector<Reading> readings(readers.size());
  for (size_t i = 0; ok && i < readings.size(); ++i) {
    if (!ReadRecord(out[0], readings[i])) {
      printf("only %zu of %zu readers reported\n", i, readings.size());
      ok = false;
    }
  }
  close(out[0]);
  close(hold[1]);  // the readers may leave

  for (const pid_t pid : readers) {
    int status = 0;
    pid_t waited = -1;
    do {
      waited = waitpid(pid, &status, 0);
    } while (waited < 0 && errno == EINTR);
    // A waitpid that never reached this reader would leave status reading as a clean exit.
    if (waited != pid || !WIFEXITED(status) || WEXITSTATUS(status) != 0) {
      printf("a reader did not exit cleanly\n");
      ok = false;
    }
  }
  if (!ok) return Round::Failed;

  for (const Reading& reading : readings) {
    printf("  reader %d dev=%d free_MiB=%zu\n", reading.index, reading.device, reading.freeMiB);
  }
  for (int device = 0; device < devices; ++device) {
    size_t lowest = SIZE_MAX, highest = 0;
    for (const Reading& reading : readings) {
      if (reading.device != device) continue;
      lowest = (reading.freeMiB < lowest) ? reading.freeMiB : lowest;
      highest = (reading.freeMiB > highest) ? reading.freeMiB : highest;
    }
    if (lowest <= highest && highest - lowest > kToleranceMiB) {
      printf("dev=%d readers disagree by %zu MiB (tolerance %zu)\n", device, highest - lowest,
             kToleranceMiB);
      ok = false;
    }
  }
  return ok ? Round::Agreed : Round::Disagreed;
}
}  // namespace

int main(int argc, char** argv) {
  if (argc > 5 && strcmp(argv[1], "--reader") == 0) {
    return Reader(std::atoi(argv[2]), std::atoi(argv[3]), std::atoi(argv[4]), std::atoi(argv[5]));
  }

  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices < 1) {
    printf("no HIP devices\n");
    return 2;
  }

  // hipMemGetInfo reports a device-wide figure, so another process allocating or freeing between
  // two readers moves it and spoils whichever round it lands in. Requiring two rounds to disagree
  // keeps one such round from failing the test, while detection stays above 99.9%.
  int disagreed = 0;
  for (int round = 0; round < kRounds; ++round) {
    printf("round %d of %d\n", round + 1, kRounds);
    switch (RunRound(devices, argv[0])) {
      case Round::Failed:
        return 2;
      case Round::Disagreed:
        ++disagreed;
        break;
      case Round::Agreed:
        break;
    }
  }
  printf("%d of %d rounds disagreed (%d needed)\n", disagreed, kRounds, kRoundsToFail);
  return (disagreed >= kRoundsToFail) ? 1 : 0;
}
