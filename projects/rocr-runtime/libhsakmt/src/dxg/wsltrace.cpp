/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#include "wsltrace.h"

#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdio.h>
#include <string.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <mutex>
#include <thread>
#include <vector>

namespace wsl {
namespace trace {

namespace {

int trace_fd = -1;
uint64_t stall_threshold_ms = 2000;
std::atomic<bool> enabled{false};

std::mutex mu;  // guards watched queues and serializes writes

struct WatchedQueue {
  const void* queue;
  const char* name;
  const volatile uint64_t* sync_addr;
  uint64_t last_submitted_fence = 0;
  uint64_t last_seen_completed = 0;
  uint64_t submit_mono_ms = 0;   // when last_submitted_fence was submitted
  uint64_t stall_logged_ms = 0;  // last time a STALL record was emitted
};

std::vector<WatchedQueue> watched;
std::thread* watcher = nullptr;
std::condition_variable watcher_cv;
bool watcher_stop = false;

uint64_t MonoMs() {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000u + (uint64_t)(ts.tv_nsec / 1000000);
}

// Writes one preformatted line and syncs it to disk. Caller holds `mu`.
void WriteLocked(const char* buf, size_t len) {
  ssize_t unused = write(trace_fd, buf, len);
  (void)unused;
  fdatasync(trace_fd);
}

void VRecord(const char* fmt, va_list ap) {
  char body[768];
  vsnprintf(body, sizeof(body), fmt, ap);

  struct timespec rt;
  clock_gettime(CLOCK_REALTIME, &rt);
  struct tm tm;
  localtime_r(&rt.tv_sec, &tm);

  char line[1024];
  int len = snprintf(line, sizeof(line), "%02d:%02d:%02d.%03ld m=%llu tid=%ld | %s\n",
                     tm.tm_hour, tm.tm_min, tm.tm_sec, rt.tv_nsec / 1000000,
                     (unsigned long long)MonoMs(), (long)syscall(SYS_gettid), body);
  if (len < 0) return;
  if ((size_t)len >= sizeof(line)) len = sizeof(line) - 1;

  std::lock_guard<std::mutex> lock(mu);
  WriteLocked(line, (size_t)len);
}

void RecordInternal(const char* fmt, ...) __attribute__((format(printf, 1, 2)));
void RecordInternal(const char* fmt, ...) {
  va_list ap;
  va_start(ap, fmt);
  VRecord(fmt, ap);
  va_end(ap);
}

// Polls every watched queue's monitored fence. A fence that advances clears
// the stall clock; one that sits below the newest submitted id past the
// threshold produces a STALL record each further second. The poll stays at
// 100 ms so the final pre-crash record brackets the wedge within ~100 ms.
void WatcherLoop() {
  std::unique_lock<std::mutex> lock(mu);
  while (!watcher_stop) {
    watcher_cv.wait_for(lock, std::chrono::milliseconds(100));
    if (watcher_stop) break;
    const uint64_t now = MonoMs();
    for (auto& w : watched) {
      const uint64_t completed = *w.sync_addr;
      if (completed != w.last_seen_completed) {
        w.last_seen_completed = completed;
        w.stall_logged_ms = 0;
        if (completed >= w.last_submitted_fence) continue;
        w.submit_mono_ms = now;  // partial progress: restart the clock
        continue;
      }
      if (w.last_submitted_fence <= completed) continue;  // idle
      const uint64_t waited = now - w.submit_mono_ms;
      if (waited < stall_threshold_ms) continue;
      if (w.stall_logged_ms && now - w.stall_logged_ms < 1000) continue;
      w.stall_logged_ms = now;
      char line[512];
      int len = snprintf(line, sizeof(line),
                         "m=%llu | STALL %s queue=%p submitted_fence=%llu completed=%llu "
                         "stuck_for_ms=%llu\n",
                         (unsigned long long)now, w.name, w.queue,
                         (unsigned long long)w.last_submitted_fence,
                         (unsigned long long)completed, (unsigned long long)waited);
      if (len > 0) WriteLocked(line, (size_t)len);
    }
  }
}

void Init() {
  const char* path = getenv("WSL_HANG_TRACE");
  if (!path || !*path) return;

  trace_fd = open(path, O_WRONLY | O_CREAT | O_APPEND, 0644);
  if (trace_fd < 0) {
    fprintf(stderr, "wsltrace: cannot open %s: %s\n", path, strerror(errno));
    return;
  }

  if (const char* ms = getenv("WSL_HANG_TRACE_STALL_MS")) {
    const uint64_t v = strtoull(ms, nullptr, 10);
    if (v) stall_threshold_ms = v;
  }

  enabled.store(true, std::memory_order_release);
  RecordInternal("TRACE_START pid=%d stall_threshold_ms=%llu", getpid(),
                 (unsigned long long)stall_threshold_ms);

  watcher = new std::thread(WatcherLoop);
  // The host can die at any moment; never join, just let the OS reap it.
  watcher->detach();
}

std::once_flag init_once;

}  // namespace

bool Enabled() {
  std::call_once(init_once, Init);
  return enabled.load(std::memory_order_acquire);
}

void Record(const char* fmt, ...) {
  if (!Enabled()) return;
  va_list ap;
  va_start(ap, fmt);
  VRecord(fmt, ap);
  va_end(ap);
}

void WatchQueue(const void* queue, const char* name, const volatile uint64_t* sync_addr) {
  if (!Enabled() || !sync_addr) return;
  Record("QUEUE_WATCH %s queue=%p sync_addr=%p initial_completed=%llu", name, queue,
         (const void*)sync_addr, (unsigned long long)*sync_addr);
  std::lock_guard<std::mutex> lock(mu);
  watched.push_back({queue, name, sync_addr});
}

void UnwatchQueue(const void* queue) {
  if (!Enabled()) return;
  std::lock_guard<std::mutex> lock(mu);
  for (auto it = watched.begin(); it != watched.end(); ++it) {
    if (it->queue == queue) {
      watched.erase(it);
      break;
    }
  }
}

void NoteSubmit(const void* queue, uint64_t fence_id) {
  if (!Enabled()) return;
  std::lock_guard<std::mutex> lock(mu);
  for (auto& w : watched) {
    if (w.queue != queue) continue;
    w.last_submitted_fence = fence_id;
    w.submit_mono_ms = MonoMs();
    w.stall_logged_ms = 0;
    return;
  }
}

}  // namespace trace
}  // namespace wsl
