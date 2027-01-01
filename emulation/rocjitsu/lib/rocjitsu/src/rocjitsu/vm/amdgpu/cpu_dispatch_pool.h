// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file cpu_dispatch_pool.h
/// @brief Host CPU worker pool that drives CU wavefront execution in parallel.

#ifndef ROCJITSU_VM_AMDGPU_CPU_DISPATCH_POOL_H_
#define ROCJITSU_VM_AMDGPU_CPU_DISPATCH_POOL_H_

#include "rocjitsu/isa/operand.h"
#include "rocjitsu/vm/amdgpu/cu/compute_unit.h"
#include "rocjitsu/vm/amdgpu/gpu_vm_access.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cassert>
#include <condition_variable>
#include <cstdint>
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
/// one logical quantum per submission. A worker may resume another worker's
/// unfinished synchronous quantum. Results belong to the submission.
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
    preferred_.resize(worker_count);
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

  /// For nonempty tasks, results.size() must equal tasks.size(). The partition
  /// count estimates contention for the shared workers without limiting tickets.
  /// An optional partition index also hints which workers should claim its CUs.
  FunctionalQuantumResult run(std::span<ComputeUnitCore *> tasks, uint32_t threads,
                              std::span<FunctionalQuantumResult> results, uint32_t partitions = 1,
                              uint32_t partition = UINT32_MAX) {
    if (tasks.empty()) {
      return {};
    }
    assert(results.size() == tasks.size() && "dispatch result count must match task count");
    std::ranges::fill(results, FunctionalQuantumResult{});
    threads = std::clamp<uint32_t>(threads, 1, static_cast<uint32_t>(tasks.size()));
    const uint32_t worker_goal =
        std::min<uint32_t>(threads - 1, static_cast<uint32_t>(workers_.size()));
    // A handoff shares one waiting CU. Skip it if an even split of the
    // workers would leave a larger backlog on this partition.
    const bool allow_handoff =
        worker_goal <= 1 || partitions <= 1 || worker_goal <= workers_.size() / partitions + 1;
    Submission submission(tasks, results, worker_goal, allow_handoff);
    if (worker_goal != 0) {
      if (submission.prefer_local) {
        submission.group = worker_group(static_cast<uint32_t>(workers_.size()), partition,
                                        partitions, worker_goal);
      }
      {
        std::lock_guard lock(mutex_);
        enqueue(submission);
        register_group(submission);
      }
      wake_workers(worker_goal, submission.group.first);
    }

    drain_tasks(submission, 0);

    std::unique_lock lock(mutex_);
    // The caller has exhausted the task index, so every CU has been claimed.
    // Cancel unused worker assignments and join only workers holding this batch.
    // The final worker notifies while holding mutex_, before this stack object
    // can be destroyed by its caller.
    cancel_pending_assignments(submission);
    submission.done_cv.wait(lock, [&] { return submission.active_workers == 0; });
    lock.unlock();
    FunctionalQuantumResult result;
    for (const auto &task_result : results) {
      result.merge(task_result);
    }
    return result;
  }

private:
  friend class CpuDispatchPoolTestAccess;

  CpuDispatchPool() = default;

  struct WorkerGroup {
    uint32_t first = 0;
    uint32_t size = 0;

    bool contains(uint32_t worker) const { return worker >= first && worker - first < size; }
  };

  // Spread concurrent submitters across the pool. A group is only a
  // preference. Any worker can claim a pending ticket through the queue.
  static WorkerGroup worker_group(uint32_t workers, uint32_t partition, uint32_t partitions,
                                  uint32_t tickets) {
    if (partitions <= 1 || partitions > workers || partition >= partitions) {
      return {};
    }
    const auto first = static_cast<uint32_t>(uint64_t{partition} * workers / partitions);
    const auto last = static_cast<uint32_t>(uint64_t{partition + 1} * workers / partitions);
    return {first, std::min(last - first, tickets)};
  }

  struct Submission {
    Submission(std::span<ComputeUnitCore *> tasks, std::span<FunctionalQuantumResult> results,
               uint32_t tickets, bool allow_handoff = true)
        : tasks(tasks), results(results),
          prefer_local(tickets != 0 && tasks.size() == tickets + 1 && tasks.size() <= 64),
          shareable(allow_handoff && prefer_local && !GpuVmAccessBatchGuard::active() &&
                    !ScopedOperandDelegate::active()),
          available(prefer_local ? UINT64_MAX >> (64 - tasks.size()) : 0), worker_tickets(tickets) {
      if (shareable) {
        std::fill_n(progress.begin(), tasks.size(), ComputeUnitCore::PoolProgress{});
      }
    }

    const std::span<ComputeUnitCore *> tasks;
    const std::span<FunctionalQuantumResult> results;
    const bool prefer_local;
    const bool shareable;
    WorkerGroup group;
    std::atomic<uint64_t> available;
    std::atomic<size_t> next_task{0};
    // A shareable submission initializes just its active slots. Each entry
    // belongs to the participant that claimed its CU.
    std::array<ComputeUnitCore::PoolProgress, 64> progress;
    // Remaining fields are protected by the pool mutex.
    std::condition_variable done_cv;
    uint32_t worker_tickets;
    uint32_t active_workers = 0;
    Submission *previous = nullptr;
    Submission *next = nullptr;
    bool queued = false;
  };

  // These hints exist only while a submission is queued. Every access
  // holds mutex_. Overlapping groups leave the older preference intact.
  void register_group(Submission &submission) {
    for (uint32_t i = 0; i < submission.group.size; ++i) {
      auto &slot = preferred_[submission.group.first + i];
      if (!slot) {
        slot = &submission;
      }
    }
  }

  void forget_group(Submission &submission) {
    for (uint32_t i = 0; i < submission.group.size; ++i) {
      auto &slot = preferred_[submission.group.first + i];
      if (slot == &submission) {
        slot = nullptr;
      }
    }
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
    assert(submission.next_task.load(std::memory_order_relaxed) >= submission.tasks.size());
    if (submission.queued) {
      unlink(submission);
      forget_group(submission);
    }
    submission.worker_tickets = 0;
  }

  // On batches with one CU per thread, a worker usually runs one task.
  // An acquired ticket guarantees an available bit even when the preferred
  // position has been taken. Prefer the next index, leaving slot 0 to the
  // submitting thread when possible.
  static unsigned claim_local(Submission &submission, unsigned preferred) noexcept {
    uint64_t available = submission.available.load(std::memory_order_relaxed);
    for (;;) {
      assert(available);
      const uint64_t candidate = available & (UINT64_MAX << preferred);
      const unsigned i = std::countr_zero(candidate ? candidate : available);
      const uint64_t desired = uint64_t{1} << i;
      available = submission.available.fetch_and(~desired, std::memory_order_acquire);
      if (available & desired) {
        return i;
      }
    }
  }

  // Share the last unclaimed CU when a shard is one worker short. Publish
  // our unfinished task only if we acquire another in the same operation.
  // The ready count never grows, so every reserved claim still has a slot,
  // and once empty the submission can cancel unused tickets as usual.
  static unsigned exchange_task(Submission &submission, unsigned slot) {
    auto ready = submission.available.load(std::memory_order_relaxed);
    const auto owned = uint64_t{1} << slot;
    while (std::has_single_bit(ready)) {
      assert(!(ready & owned));
      if (submission.available.compare_exchange_weak(ready, owned, std::memory_order_acq_rel,
                                                     std::memory_order_relaxed)) {
        return std::countr_zero(ready);
      }
    }
    return slot;
  }

  static bool advance_task(Submission &submission, unsigned slot, unsigned rank, unsigned workers) {
    auto &progress = submission.progress[slot];
    auto *cu = submission.tasks[slot];
    // Once every task has an owner, no other task can become ready.
    if (!progress.remaining &&
        (rank >= workers || submission.available.load(std::memory_order_relaxed) == 0)) {
      submission.results[slot] = cu->run_quantum();
      return true;
    }
    submission.results[slot] =
        cu->run_pool_quantum({progress, submission.available, rank, workers});
    return progress.remaining == 0;
  }

  void drain_tasks(Submission &submission, unsigned participant) noexcept {
    unsigned preferred = participant < 64 ? participant : 1;
    const bool local = participant && submission.group.contains(participant - 1);
    const bool stripe = submission.group.size && (local || !participant);
    if (local) {
      preferred = participant - submission.group.first;
    }
    while (true) {
      size_t i = submission.next_task.fetch_add(1, std::memory_order_relaxed);
      if (i >= submission.tasks.size()) {
        return;
      }
      if (submission.prefer_local) {
        unsigned slot = claim_local(submission, preferred);
        if (stripe) {
          // The next CU in our share is one group width away, counting
          // the caller. Contended or already claimed slots still fall back.
          preferred += submission.group.size + 1;
          if (preferred >= submission.tasks.size()) {
            preferred = 0;
          }
        }
        if (submission.shareable) {
          // Every assignment has a distinct claim rank. Exchange at most
          // once, then finish the incoming CU or resume ours in place.
          const auto workers = static_cast<unsigned>(submission.tasks.size()) - 1;
          if (!advance_task(submission, slot, static_cast<unsigned>(i) + 1, workers)) {
            slot = exchange_task(submission, slot);
            [[maybe_unused]] const bool done = advance_task(submission, slot, workers, workers);
            assert(done);
          }
          continue;
        }
        i = slot;
      }
      submission.results[i] = submission.tasks[i]->run_quantum();
    }
  }

  // Signal after releasing mutex_ so early workers can claim tickets
  // while the caller wakes the others. Workers check the queue and
  // set their park flag under the same mutex used to publish work.
  // Only the worker rearms its flag, after seeing it cleared.
  void wake_workers(size_t count, uint32_t first = 0) {
    std::span<std::atomic<unsigned>> workers = parked_;
    for (auto group : {workers.subspan(first), workers.first(first)}) {
      for (auto &parked : group) {
        // As in L2MaintenanceMutex, order the reset before the library
        // checks for waiters, even with libstdc++ affected by GCC PR127757.
        if (parked.load(std::memory_order_relaxed) && parked.exchange(0)) {
          parked.notify_one();
          if (--count == 0) {
            return;
          }
        }
      }
    }
  }

  // Claim one ticket from the nonempty queue under mutex_.
  Submission &claim_submission(uint32_t worker) {
    // Limit out-of-order claims to the hint's share. All remaining
    // tickets compete in the rotating queue.
    auto *local = preferred_[worker];
    Submission &submission =
        local && local->active_workers < local->group.size ? *local : *ready_head_;
    unlink(submission);
    --submission.worker_tickets;
    ++submission.active_workers;
    // Rotate pending assignments so arrivals can share free workers.
    if (submission.worker_tickets != 0) {
      enqueue(submission);
    } else {
      forget_group(submission);
    }
    return submission;
  }

  void worker_loop(uint32_t worker) {
    WorkerDecodeCacheScope decode_cache;
    auto &parked = parked_[worker];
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
      Submission &submission = claim_submission(worker);
      lock.unlock();
      drain_tasks(submission, worker + 1);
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
  std::vector<Submission *> preferred_;
  Submission *ready_head_ = nullptr;
  Submission *ready_tail_ = nullptr;
  bool stopping_ = false;
  std::vector<std::thread> workers_;
  static inline std::atomic<uint64_t> workers_started_{0};
};

} // namespace amdgpu
} // namespace rocjitsu

#endif // ROCJITSU_VM_AMDGPU_CPU_DISPATCH_POOL_H_
