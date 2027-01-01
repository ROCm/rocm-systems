/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

// Child of Unit_hipMallocAsync_EventSynchronize_NoDeadlock. Races the first hipMallocAsync from
// the default pool, which maps VM heap memory on the null stream, against hipEventSynchronize on
// other threads, which releases freed pool memory. The null stream must not exist before the race,
// so this process uses only non-blocking streams. Exits 0 on success, 2 on a HIP error and 3 if
// the threads have not finished after the timeout (a deadlock).

#include <hip/hip_runtime.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

#define CHECK(x)                                                                                   \
  do {                                                                                             \
    hipError_t err_ = (x);                                                                         \
    if (err_ != hipSuccess) {                                                                      \
      std::fprintf(stderr, "%s:%d: %s: %s\n", __FILE__, __LINE__, #x, hipGetErrorString(err_));    \
      std::_Exit(2);                                                                               \
    }                                                                                              \
  } while (0)

int main(int argc, char** argv) {
  const int sync_threads = argc > 1 ? std::atoi(argv[1]) : 4;
  const size_t size = static_cast<size_t>(argc > 2 ? std::atoll(argv[2]) : 324) << 20;
  const int timeout_s = argc > 3 ? std::atoi(argv[3]) : 60;

  CHECK(hipSetDevice(0));

  std::vector<hipStream_t> streams(sync_threads + 1);
  std::vector<hipEvent_t> events(sync_threads);
  for (auto& s : streams) CHECK(hipStreamCreateWithFlags(&s, hipStreamNonBlocking));
  for (auto& e : events) CHECK(hipEventCreateWithFlags(&e, hipEventDisableTiming));

  std::atomic<int> ready{0};
  std::atomic<bool> go{false};
  std::atomic<bool> done{false};
  std::atomic<bool> finished{false};

  std::thread watchdog([&] {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(timeout_s);
    while (!finished.load()) {
      if (std::chrono::steady_clock::now() > deadline) {
        std::fprintf(stderr, "deadlock: threads did not finish within %d s\n", timeout_s);
        std::_Exit(3);
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
  });

  std::vector<std::thread> threads;
  for (int i = 0; i < sync_threads; ++i) {
    threads.emplace_back([&, i] {
      ready++;
      while (!go.load()) {
      }
      while (!done.load()) {
        CHECK(hipEventRecord(events[i], streams[i]));
        CHECK(hipEventSynchronize(events[i]));
      }
    });
  }

  void* ptr = nullptr;
  threads.emplace_back([&] {
    ready++;
    while (!go.load()) {
    }
    CHECK(hipMallocAsync(&ptr, size, streams[sync_threads]));
    done = true;
  });

  while (ready.load() < sync_threads + 1) {
  }
  go = true;
  for (auto& t : threads) t.join();
  finished = true;
  watchdog.join();

  CHECK(hipFreeAsync(ptr, streams[sync_threads]));
  CHECK(hipStreamSynchronize(streams[sync_threads]));
  for (auto& e : events) CHECK(hipEventDestroy(e));
  for (auto& s : streams) CHECK(hipStreamDestroy(s));
  return 0;
}
