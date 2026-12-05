// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file cpu_dispatch_pool.h
/// @brief Host CPU worker pool that drives CU wavefront execution in parallel.

#ifndef ROCJITSU_VM_AMDGPU_CPU_DISPATCH_POOL_H_
#define ROCJITSU_VM_AMDGPU_CPU_DISPATCH_POOL_H_

#include "rocjitsu/vm/amdgpu/compute_unit.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cassert>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <span>
#include <thread>
#include <vector>

namespace rocjitsu {
namespace amdgpu {

class CpuDispatchPoolTestAccess;

/// @brief Pool of host threads executing one functional quantum per active CU.
///
/// @details This is host acceleration, not a modeled GPU resource. Changing the
/// width must preserve the observable result of a race-free workload.
/// For a pool constructed with N threads, run() uses its caller and up to N-1
/// shared workers, capped by that call's requested thread count.
/// Concurrent submissions must own disjoint CUs and result storage. Each CU runs
/// exactly once per submission; results belong to that submission.
/// The caller keeps its spans alive until run() returns, and the pool must outlive
/// all run() calls. CU execution and observer callbacks must return normally;
/// expected guest failures remain in the CU's checked execution path.
///
/// Workers take submission assignments under a short shared lock, then claim CUs
/// with a submission-local atomic counter. Callers always drain their own work.
/// The first caller or worker to exhaust the task index cancels pending worker
/// assignments. Each submission joins only its assigned workers, so an unrelated
/// slow batch cannot hold up its completion. The pool retains N-1 workers total,
/// independent of the number of callers; no additional worker pool is created per XCD.
class CpuDispatchPool {
public:
  // Delegation ensures the destructor joins existing workers if creating a
  // subsequent thread fails.
  explicit CpuDispatchPool(uint32_t threads) : CpuDispatchPool() {
    const uint32_t worker_count = std::max(threads, 1u) - 1;
    workers_.reserve(worker_count);
    parked_ = std::vector<std::atomic<unsigned>>(worker_count);
    for (uint32_t i = 0; i < worker_count; ++i) {
      workers_.emplace_back([this, i] { worker_loop(i); });
    }
    workers_started_.fetch_add(worker_count, std::memory_order_relaxed);
  }

  ~CpuDispatchPool() {
    {
      std::lock_guard lock(mutex_);
      stopping_ = true;
    }
    wake_workers(parked_.size());
    for (auto &worker : workers_) {
      worker.join();
    }
  }

  uint32_t thread_count() const { return static_cast<uint32_t>(workers_.size() + 1); }

  /// @returns How many workers every pool in this process has started so far,
  ///          including those of pools since destroyed.
  static uint64_t workers_started() { return workers_started_.load(std::memory_order_relaxed); }

  FunctionalQuantumResult run(std::span<ComputeUnitCore *> tasks, uint32_t threads) {
    std::vector<FunctionalQuantumResult> results(tasks.size());
    return run(tasks, threads, results);
  }

  /// For nonempty tasks, results.size() must equal tasks.size().
  FunctionalQuantumResult run(std::span<ComputeUnitCore *> tasks, uint32_t threads,
                              std::span<FunctionalQuantumResult> results) {
    if (tasks.empty()) {
      return {};
    }
    assert(results.size() == tasks.size() && "dispatch result count must match task count");
    std::ranges::fill(results, FunctionalQuantumResult{});
    threads = std::clamp<uint32_t>(threads, 1, static_cast<uint32_t>(tasks.size()));
    const uint32_t worker_goal =
        std::min<uint32_t>(threads - 1, static_cast<uint32_t>(workers_.size()));
    Submission submission(tasks, results, worker_goal);
    run_submission(submission, worker_goal);
    FunctionalQuantumResult result;
    for (const auto &task_result : results) {
      result.merge(task_result);
    }
    return result;
  }

  /// Run independent raster jobs. All borrowed captures remain live until workers join.
  void run_indexed(size_t count, uint32_t threads, const std::function<void(size_t)> &job) {
    if (!count)
      return;
    const auto workers =
        static_cast<uint32_t>(std::min<size_t>(std::clamp(threads, 1u, thread_count()), count) - 1);
    Submission submission({}, {}, workers);
    submission.job = &job;
    submission.count = count;
    run_submission(submission, workers);
  }

private:
  friend class CpuDispatchPoolTestAccess;

  CpuDispatchPool() = default;

  struct Submission {
    static constexpr uint32_t kMaxLocalGroups = 4;

    Submission(std::span<ComputeUnitCore *> tasks, std::span<FunctionalQuantumResult> results,
               uint32_t tickets)
        : tasks(tasks), results(results),
          local_width(tickets && tickets < 64 && tasks.size() <= kMaxLocalGroups * (tickets + 1)
                          ? tickets + 1
                          : 0),
          worker_tickets(tickets) {
      if (local_width) {
        for (size_t first = 0, group = 0; first < tasks.size(); first += local_width, ++group) {
          const size_t width = std::min<size_t>(local_width, tasks.size() - first);
          available[group].store(UINT64_MAX >> (64 - width), std::memory_order_relaxed);
        }
      }
    }

    const std::span<ComputeUnitCore *> tasks;
    const std::span<FunctionalQuantumResult> results;
    size_t count = tasks.size();
    const std::function<void(size_t)> *job = nullptr;
    const uint32_t local_width;
    std::array<std::atomic<uint64_t>, kMaxLocalGroups> available;
    std::atomic<size_t> next_task{0};
    // Remaining fields are protected by the pool mutex.
    std::condition_variable done_cv;
    uint32_t worker_tickets;
    uint32_t active_workers = 0;
    Submission *previous = nullptr;
    Submission *next = nullptr;
    bool queued = false;
  };

  void run_submission(Submission &submission, uint32_t worker_goal) {
    if (!worker_goal) {
      drain_tasks(submission, 0);
      return;
    }
    {
      std::lock_guard lock(mutex_);
      enqueue(submission);
    }
    wake_workers(worker_goal);

    drain_tasks(submission, 0);

    std::unique_lock lock(mutex_);
    // The caller has exhausted the task index, so every CU has been claimed.
    // Cancel unused worker assignments and join only workers holding this batch.
    // The final worker notifies while holding mutex_, before this stack object
    // can be destroyed by its caller.
    cancel_pending_assignments(submission);
    submission.done_cv.wait(lock, [&] { return submission.active_workers == 0; });
    lock.unlock();
  }

  // Intrusive links keep publication and cancellation allocation-free. The
  // queue contains only submissions with unclaimed worker assignments.
  void enqueue(Submission &submission) {
    assert(!submission.queued && submission.worker_tickets != 0);
    submission.previous = ready_tail_;
    submission.next = nullptr;
    if (ready_tail_) {
      ready_tail_->next = &submission;
    } else {
      ready_head_ = &submission;
    }
    ready_tail_ = &submission;
    submission.queued = true;
  }

  void unlink(Submission &submission) {
    assert(submission.queued);
    if (submission.previous) {
      submission.previous->next = submission.next;
    } else {
      ready_head_ = submission.next;
    }
    if (submission.next) {
      submission.next->previous = submission.previous;
    } else {
      ready_tail_ = submission.previous;
    }
    submission.previous = submission.next = nullptr;
    submission.queued = false;
  }

  // Called under mutex_ after a drain has claimed every CU. Active workers
  // retain their assignments and must still finish before the caller returns.
  void cancel_pending_assignments(Submission &submission) {
    assert(submission.next_task.load(std::memory_order_relaxed) >= submission.count);
    if (submission.queued) {
      unlink(submission);
    }
    submission.worker_tickets = 0;
  }

  // Within each pool-width group, prefer the same CU position across
  // batches and steal the next available position when work is uneven.
  // Each ticket belongs to exactly one group. Its mask has as many bits
  // as tickets, including in a partial final group, so a bit remains.
  static unsigned claim_local(Submission &submission, size_t ticket, unsigned preferred) noexcept {
    const unsigned group = ticket / submission.local_width;
    auto &mask = submission.available[group];
    uint64_t available = mask.load(std::memory_order_relaxed);
    for (;;) {
      assert(available);
      const uint64_t candidate = available & (UINT64_MAX << preferred);
      const unsigned i = std::countr_zero(candidate ? candidate : available);
      const uint64_t desired = uint64_t{1} << i;
      available = mask.fetch_and(~desired, std::memory_order_relaxed);
      if (available & desired) {
        return group * submission.local_width + i;
      }
    }
  }

  void drain_tasks(Submission &submission, unsigned preferred) noexcept {
    while (true) {
      size_t i = submission.next_task.fetch_add(1, std::memory_order_relaxed);
      if (i >= submission.count) {
        return;
      }
      if (submission.job) {
        (*submission.job)(i);
        continue;
      }
      if (submission.local_width) {
        i = claim_local(submission, i, preferred);
      }
      submission.results[i] = submission.tasks[i]->run_quantum();
    }
  }

  // Signal after releasing mutex_ so early workers can claim tickets
  // while the caller wakes the others. Workers check the queue and
  // set their park flag under the same mutex used to publish work.
  // Only the worker rearms its flag, after seeing it cleared.
  void wake_workers(size_t count) {
    for (auto &parked : parked_) {
      // As in L2MaintenanceMutex, order the reset before the library
      // checks for waiters, even with libstdc++ affected by GCC PR127757.
      if (parked.load(std::memory_order_relaxed) && parked.exchange(0)) {
        parked.notify_one();
        if (--count == 0) {
          break;
        }
      }
    }
  }

  void worker_loop(uint32_t worker) {
    auto &parked = parked_[worker];
    const unsigned preferred = worker < 63 ? worker + 1 : 1;
    std::unique_lock lock(mutex_);
    while (!stopping_) {
      if (!ready_head_) {
        parked.store(1, std::memory_order_relaxed);
        lock.unlock();
        parked.wait(1, std::memory_order_relaxed);
        lock.lock();
        // Another worker or the caller may exhaust the queue by the
        // time we reacquire the lock. Park again if the queue is empty.
        continue;
      }
      Submission &submission = *ready_head_;
      unlink(submission);
      --submission.worker_tickets;
      ++submission.active_workers;
      // Rotate pending assignments so arrivals can share free workers.
      if (submission.worker_tickets != 0) {
        enqueue(submission);
      }
      lock.unlock();
      drain_tasks(submission, preferred);
      lock.lock();
      // Draining exhausted the task index. Cancel tickets before another worker
      // claims an empty assignment while other CUs are still running.
      cancel_pending_assignments(submission);
      if (--submission.active_workers == 0) {
        submission.done_cv.notify_one();
      }
    }
  }

  std::mutex mutex_;
  std::vector<std::atomic<unsigned>> parked_;
  Submission *ready_head_ = nullptr;
  Submission *ready_tail_ = nullptr;
  bool stopping_ = false;
  std::vector<std::thread> workers_;
  static inline std::atomic<uint64_t> workers_started_{0};
};

} // namespace amdgpu
} // namespace rocjitsu

#endif // ROCJITSU_VM_AMDGPU_CPU_DISPATCH_POOL_H_
