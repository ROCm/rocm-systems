// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "compute_unit_test_util.h"
#include "instruction_failure_test_util.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna5/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna5/opcodes.h"
#include "rocjitsu/isa/isa_family.h"
#include "rocjitsu/vm/amdgpu/cpu_dispatch_pool.h"
#include "rocjitsu/vm/amdgpu/cu/decoded_instruction_cache.h"
#include "rocjitsu/vm/amdgpu/cu/wavefront.h"
#include "rocjitsu/vm/amdgpu/gpu_memory.h"
#include "rocjitsu/vm/amdgpu/gpu_memory_access.h"
#include "rocjitsu/vm/amdgpu/gpu_vm.h"
#include "rocjitsu/vm/amdgpu/l2_cache.h"

#include <gtest/gtest.h>

#include <array>
#include <barrier>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <future>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <thread>
#include <vector>

namespace rocjitsu::amdgpu {

class CpuDispatchPoolTestAccess {
public:
  // The test keeps the submitting caller gated for the lifetime of this view.
  static CpuDispatchPool::Submission *pending_submission(CpuDispatchPool &pool,
                                                         std::span<ComputeUnitCore *> tasks) {
    std::lock_guard lock(pool.mutex_);
    for (auto *submission = pool.ready_head_; submission; submission = submission->next) {
      if (submission->tasks.data() == tasks.data()) {
        return submission;
      }
    }
    return static_cast<CpuDispatchPool::Submission *>(nullptr);
  }

  // Force a transfer before the second worker takes the only pending slot.
  template <typename Checkpoint>
  static void run_interleaved(std::span<ComputeUnitCore *> tasks,
                              std::span<FunctionalQuantumResult> results, Checkpoint checkpoint) {
    CpuDispatchPool::Submission batch(tasks, results, 1);
    ASSERT_TRUE(batch.shareable);
    ASSERT_EQ(CpuDispatchPool::claim_local(batch, 0), 0u);
    // Start the peer before writing progress. Only claim_local's acquire
    // should synchronize those writes with the peer's resumed quantum.
    auto peer = std::async(std::launch::async, [&] {
      const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
      while ((batch.available.load(std::memory_order_relaxed) & 1u) == 0) {
        if (std::chrono::steady_clock::now() >= deadline) {
          FAIL() << "Timed out waiting for the suspended CU";
        }
        std::this_thread::yield();
      }
      ASSERT_EQ(CpuDispatchPool::claim_local(batch, 1), 0u);
      EXPECT_TRUE(CpuDispatchPool::advance_task(batch, 0, 1, 8));
    });
    ASSERT_FALSE(CpuDispatchPool::advance_task(batch, 0, 1, 8));
    ASSERT_GT(results[0].iterations, 0u);
    EXPECT_FALSE(results[0].yielded);
    ASSERT_NO_FATAL_FAILURE(checkpoint());
    ASSERT_EQ(CpuDispatchPool::exchange_task(batch, 0), 1u);
    peer.get();
    EXPECT_TRUE(CpuDispatchPool::advance_task(batch, 1, 1, 8));
  }

  static void finish_after_lost_exchange(std::span<ComputeUnitCore *> tasks) {
    std::array<FunctionalQuantumResult, 2> results;
    CpuDispatchPool::Submission batch(tasks, results, 1);
    ASSERT_TRUE(batch.shareable);
    ASSERT_EQ(CpuDispatchPool::claim_local(batch, 0), 0u);
    ASSERT_FALSE(CpuDispatchPool::advance_task(batch, 0, 1, 8));
    ASSERT_EQ(CpuDispatchPool::claim_local(batch, 1), 1u);
    EXPECT_EQ(CpuDispatchPool::exchange_task(batch, 0), 0u);
    EXPECT_TRUE(CpuDispatchPool::advance_task(batch, 0, 1, 8));
    EXPECT_TRUE(CpuDispatchPool::advance_task(batch, 1, 1, 8));
    EXPECT_EQ(results[0].iterations, results[1].iterations);
  }

  static void run_staggered(std::span<ComputeUnitCore *> tasks,
                            std::span<FunctionalQuantumResult> results) {
    ASSERT_EQ(tasks.size(), 5u);
    CpuDispatchPool::Submission batch(tasks, results, 4);
    ASSERT_TRUE(batch.shareable);
    for (unsigned i = 0; i < 4; ++i) {
      ASSERT_EQ(CpuDispatchPool::claim_local(batch, i), i);
    }
    for (unsigned i = 0; i < 3; ++i) {
      ASSERT_FALSE(CpuDispatchPool::advance_task(batch, i, i + 1, 4));
      EXPECT_EQ(results[i].iterations, 32u * (i + 1));
      const unsigned next = CpuDispatchPool::exchange_task(batch, i);
      ASSERT_EQ(next, i == 0 ? 4u : i - 1);
      ASSERT_TRUE(CpuDispatchPool::advance_task(batch, next, 4, 4));
    }
    EXPECT_TRUE(CpuDispatchPool::advance_task(batch, 3, 4, 4));
    ASSERT_EQ(CpuDispatchPool::claim_local(batch, 0), 2u);
    EXPECT_TRUE(CpuDispatchPool::advance_task(batch, 2, 5, 4));
  }

  static bool can_finish_without_exchange(std::span<ComputeUnitCore *> tasks) {
    std::array<FunctionalQuantumResult, 2> results;
    CpuDispatchPool::Submission batch(tasks, results, 1);
    const auto slot = CpuDispatchPool::claim_local(batch, 0);
    return CpuDispatchPool::advance_task(batch, slot, 1, 8);
  }

  static void check_worker_preference() {
    CpuDispatchPool pool;
    pool.preferred_.resize(2);
    CpuDispatchPool::Submission first({}, {}, 2);
    CpuDispatchPool::Submission second({}, {}, 2);
    first.group = CpuDispatchPool::worker_group(2, 0, 2, 2);
    second.group = CpuDispatchPool::worker_group(2, 1, 2, 2);
    std::lock_guard lock(pool.mutex_);
    pool.enqueue(first);
    pool.register_group(first);
    pool.enqueue(second);
    pool.register_group(second);
    // Worker 1 can bypass the older ticket. Once the second submission
    // has its share of workers, its remaining ticket competes in FIFO order.
    EXPECT_EQ(&pool.claim_submission(1), &second);
    EXPECT_EQ(&pool.claim_submission(1), &first);
    pool.cancel_pending_assignments(first);
    pool.cancel_pending_assignments(second);
  }

  static void check_group_lifetime() {
    CpuDispatchPool pool;
    pool.preferred_.resize(7);
    CpuDispatchPool::Submission first({}, {}, 2);
    CpuDispatchPool::Submission second({}, {}, 4);
    first.group = CpuDispatchPool::worker_group(7, 1, 2, 2);
    second.group = CpuDispatchPool::worker_group(7, 1, 2, 4);
    std::lock_guard lock(pool.mutex_);
    pool.enqueue(first);
    pool.register_group(first);
    pool.enqueue(second);
    pool.register_group(second);
    EXPECT_EQ(pool.preferred_[3], &first);
    EXPECT_EQ(pool.preferred_[6], &second);
    pool.cancel_pending_assignments(second);
    EXPECT_EQ(pool.preferred_[4], &first);
    EXPECT_EQ(pool.preferred_[5], nullptr);
    pool.cancel_pending_assignments(first);
    for (const auto *slot : pool.preferred_) {
      EXPECT_EQ(slot, nullptr);
    }
  }

  struct Progress {
    size_t next_task;
    uint32_t active_workers;
  };
  static Progress progress(CpuDispatchPool &pool, const CpuDispatchPool::Submission *submission) {
    std::lock_guard lock(pool.mutex_);
    return {submission->next_task.load(std::memory_order_relaxed), submission->active_workers};
  }
};

} // namespace rocjitsu::amdgpu

namespace {

using namespace rocjitsu;

constexpr uint32_t kSNop = 0xBF800000u;
constexpr uint32_t kSMovB32 = 0xBE800000u; // s_mov_b32 s0, s0
constexpr uint64_t kProgramBase = 0x100000;

struct DispatchPoolFixture {
  void initialize(uint32_t cu_count, uint32_t functional_quantum = 1,
                  IsaFamily arch = IsaFamily::Cdna4) {
    amdgpu::ComputeUnitCore::Config cfg{};
    cfg.arch = arch;
    cfg.num_wf_slots = 1;
    cfg.sgprs_per_wf = 104;
    cfg.vgprs_per_wf = 256;
    cfg.lds_size_kb = 64;
    cfg.functional_quantum = functional_quantum;

    for (uint32_t i = 0; i < 256; ++i) {
      memory.write32(kProgramBase + i * sizeof(uint32_t), kSNop);
    }

    cus.reserve(cu_count);
    tasks.reserve(cu_count);
    wfs.reserve(cu_count);
    for (uint32_t i = 0; i < cu_count; ++i) {
      std::unique_ptr<amdgpu::ComputeUnitCore> cu;
      ASSERT_NO_FATAL_FAILURE(rocjitsu::test::initialize_compute_unit(
          cu, "pool_cu" + std::to_string(i), cfg, &memory, &l2));
      auto *wf = cu->dispatch_wf(/*wg_id=*/i, kProgramBase, cfg.sgprs_per_wf, cfg.vgprs_per_wf);
      ASSERT_NE(wf, nullptr);
      tasks.push_back(cu.get());
      wfs.push_back(wf);
      cus.push_back(std::move(cu));
    }
  }

  amdgpu::GpuMemory memory{"pool_memory"};
  amdgpu::L2Cache l2{"pool_l2"};
  std::vector<std::unique_ptr<amdgpu::ComputeUnitCore>> cus;
  std::vector<amdgpu::ComputeUnitCore *> tasks;
  std::vector<amdgpu::Wavefront *> wfs;
};

// Hold CUs at an observable instruction callback so tests can count overlapping
// execution and keep submissions open until every waiter is explicitly released.
class GatedInstructionPlugin final : public ExecutionPlugin {
public:
  GatedInstructionPlugin() : ExecutionPlugin("gated_instruction") {}

  void onAmdgpuReadSgpr(const amdgpu::Wavefront *, uint32_t) override {
    std::unique_lock lock(mutex_);
    ++entered_;
    changed_.notify_all();
    changed_.wait(lock, [this] { return released_; });
  }

  // Checks after launching gated work must stay nonfatal: even a timeout must
  // be followed by release() before a future is destroyed and joins its task.
  bool wait_for_entries(size_t count, std::chrono::milliseconds timeout = std::chrono::seconds(2)) {
    std::unique_lock lock(mutex_);
    return changed_.wait_for(lock, timeout, [&] { return entered_ >= count; });
  }

  void release() {
    std::lock_guard lock(mutex_);
    released_ = true;
    changed_.notify_all();
  }

private:
  std::mutex mutex_;
  std::condition_variable changed_;
  size_t entered_ = 0;
  bool released_ = false;
};

GatedInstructionPlugin *gate_fixture(DispatchPoolFixture &fixture) {
  fixture.memory.write32(kProgramBase, kSMovB32);
  auto group = std::make_shared<ExecutionPluginGroup>(PluginSinkConfig{});
  auto plugin = std::make_unique<GatedInstructionPlugin>();
  auto *gate = plugin.get();
  if (!group->add(std::move(plugin))) {
    return nullptr;
  }
  for (auto &cu : fixture.cus) {
    cu->set_plugin_group(group);
  }
  return gate;
}

// Hold the caller and one assigned worker while the other worker drains all
// remaining CUs. The caller identity is published before run() queues work.
class DrainingWorkerGate final : public ExecutionPlugin {
public:
  DrainingWorkerGate() : ExecutionPlugin("draining_worker_gate") {}
  void set_caller() {
    std::lock_guard lock(mutex_);
    caller_ = std::this_thread::get_id();
  }
  void onAmdgpuReadSgpr(const amdgpu::Wavefront *, uint32_t) override {
    std::unique_lock lock(mutex_);
    const auto id = std::this_thread::get_id();
    if (id == caller_) {
      caller_entered_ = true;
      changed_.notify_all();
      changed_.wait(lock, [&] { return caller_released_; });
      return;
    }
    changed_.wait(lock, [&] { return caller_entered_ || all_released_; });
    if (worker_ == std::thread::id{}) {
      worker_ = id;
    }
    if (id == worker_) {
      worker_entered_ = true;
      changed_.notify_all();
      changed_.wait(lock, [&] { return worker_released_; });
    } else {
      draining_entered_ = true;
      changed_.notify_all();
      changed_.wait(lock, [&] { return draining_released_; });
    }
  }
  bool wait_for_all_roles() {
    std::unique_lock lock(mutex_);
    return changed_.wait_for(lock, std::chrono::seconds(2), [&] {
      return caller_entered_ && worker_entered_ && draining_entered_;
    });
  }
  void release_draining() { release(draining_released_); }
  void release_caller() { release(caller_released_); }
  void release_worker() { release(worker_released_); }
  void release_all() {
    std::lock_guard lock(mutex_);
    caller_released_ = worker_released_ = draining_released_ = all_released_ = true;
    changed_.notify_all();
  }

private:
  void release(bool &flag) {
    std::lock_guard lock(mutex_);
    flag = true;
    changed_.notify_all();
  }
  std::mutex mutex_;
  std::condition_variable changed_;
  std::thread::id caller_;
  std::thread::id worker_;
  bool caller_entered_ = false;
  bool worker_entered_ = false;
  bool draining_entered_ = false;
  bool caller_released_ = false;
  bool worker_released_ = false;
  bool draining_released_ = false;
  bool all_released_ = false;
};

void check_gated_submission(uint32_t partitions, bool expect_handoff) {
  using Access = amdgpu::CpuDispatchPoolTestAccess;
  amdgpu::CpuDispatchPool pool(/*threads=*/5);
  DispatchPoolFixture foreign, target, probe;
  ASSERT_NO_FATAL_FAILURE(foreign.initialize(/*cu_count=*/3));
  ASSERT_NO_FATAL_FAILURE(target.initialize(/*cu_count=*/4));
  ASSERT_NO_FATAL_FAILURE(probe.initialize(/*cu_count=*/2));
  auto *foreign_gate = gate_fixture(foreign);
  ASSERT_NE(foreign_gate, nullptr);
  auto *probe_gate = gate_fixture(probe);
  ASSERT_NE(probe_gate, nullptr);
  auto group = std::make_shared<ExecutionPluginGroup>(PluginSinkConfig{});
  auto plugin = std::make_unique<DrainingWorkerGate>();
  auto *target_gate = plugin.get();
  ASSERT_TRUE(group->add(std::move(plugin)));
  target.memory.write32(kProgramBase, kSMovB32);
  for (auto &cu : target.cus) {
    cu->set_plugin_group(group);
  }

  // Occupy two of the four workers, leaving fewer free workers than the target
  // batch's three tickets. Its caller and two workers each enter a known gate.
  auto foreign_run = std::async(std::launch::async, [&] { pool.run(foreign.tasks, 3); });
  const bool occupied = foreign_gate->wait_for_entries(3);
  EXPECT_TRUE(occupied);
  if (!occupied) {
    foreign_gate->release();
    foreign_run.get();
    return;
  }
  auto target_run = std::async(std::launch::async, [&] {
    target_gate->set_caller();
    std::array<amdgpu::FunctionalQuantumResult, 4> results;
    pool.run(target.tasks, 4, results, partitions);
  });
  const bool held = target_gate->wait_for_all_roles();
  EXPECT_TRUE(held);
  auto *submission = held ? Access::pending_submission(pool, target.tasks) : nullptr;
  EXPECT_NE(submission, nullptr);
  if (submission) {
    EXPECT_EQ(submission->shareable, expect_handoff);
    target_gate->release_draining();
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (Access::progress(pool, submission).active_workers != 1 &&
           std::chrono::steady_clock::now() < deadline) {
      std::this_thread::yield();
    }
    EXPECT_EQ(Access::progress(pool, submission).active_workers, 1u);

    // The only available worker must reach this later submission. Without
    // worker-side cancellation it first claims the target's leftover ticket,
    // advancing next_task again despite having no CU left to execute.
    auto probe_run = std::async(std::launch::async, [&] { pool.run(probe.tasks, 2); });
    EXPECT_TRUE(probe_gate->wait_for_entries(2));
    EXPECT_EQ(Access::progress(pool, submission).next_task, target.tasks.size() + 1);
    target_gate->release_caller();
    EXPECT_EQ(target_run.wait_for(std::chrono::milliseconds(20)), std::future_status::timeout);
    target_gate->release_worker();
    EXPECT_EQ(target_run.wait_for(std::chrono::seconds(2)), std::future_status::ready);
    probe_gate->release();
    probe_run.get();
    for (const auto *wf : probe.wfs) {
      EXPECT_EQ(wf->pc, kProgramBase + sizeof(uint32_t));
    }
  }
  target_gate->release_all();
  foreign_gate->release();
  target_run.get();
  foreign_run.get();
  for (const auto *fixture : {&foreign, &target}) {
    for (const auto *wf : fixture->wfs) {
      EXPECT_EQ(wf->pc, kProgramBase + sizeof(uint32_t));
    }
  }
}

TEST(CpuDispatchPoolTest, WorkerCancelsUnusedTicketsWhileCallerAndPeerAreGated) {
  check_gated_submission(1, true);
}

TEST(CpuDispatchPoolTest, HandoffStopsBeyondOneWorkerShortWithoutReducingTickets) {
  // The target requests three of four workers. An even share gives it
  // two workers across two partitions and only one across three.
  check_gated_submission(2, true);
  check_gated_submission(3, false);
}

TEST(CpuDispatchPoolTest, ConcurrentSubmissionsUseWorkersAndCompleteIndependently) {
  DispatchPoolFixture first, second;
  ASSERT_NO_FATAL_FAILURE(first.initialize(/*cu_count=*/2));
  ASSERT_NO_FATAL_FAILURE(second.initialize(/*cu_count=*/2));
  auto *first_gate = gate_fixture(first);
  ASSERT_NE(first_gate, nullptr);
  auto *second_gate = gate_fixture(second);
  ASSERT_NE(second_gate, nullptr);
  amdgpu::CpuDispatchPool pool(/*threads=*/4);
  std::array<amdgpu::FunctionalQuantumResult, 2> first_results{}, second_results{};
  auto first_run = std::async(std::launch::async,
                              [&] { return pool.run(first.tasks, /*threads=*/2, first_results); });
  // One CU blocks its caller and one blocks a worker, leaving other pool workers free.
  EXPECT_TRUE(first_gate->wait_for_entries(2));
  auto second_run = std::async(
      std::launch::async, [&] { return pool.run(second.tasks, /*threads=*/2, second_results); });
  EXPECT_TRUE(second_gate->wait_for_entries(2));
  second_gate->release();
  const auto second_status = second_run.wait_for(std::chrono::seconds(2));
  first_gate->release();
  EXPECT_EQ(second_status, std::future_status::ready);
  EXPECT_TRUE(first_run.get().ran);
  EXPECT_TRUE(second_run.get().ran);
  for (const auto &result : first_results) {
    EXPECT_EQ(result.iterations, 1u);
  }
  for (const auto &result : second_results) {
    EXPECT_EQ(result.iterations, 1u);
  }
}

TEST(CpuDispatchPoolTest, SubmissionsRespectRequestedWidthWithIdleWorkers) {
  amdgpu::CpuDispatchPool pool(/*threads=*/4);
  for (uint32_t width : {1u, 2u}) {
    DispatchPoolFixture fixture;
    ASSERT_NO_FATAL_FAILURE(fixture.initialize(/*cu_count=*/8));
    auto *gate = gate_fixture(fixture);
    ASSERT_NE(gate, nullptr);
    auto run = std::async(std::launch::async, [&] { pool.run(fixture.tasks, /*threads=*/width); });
    EXPECT_TRUE(gate->wait_for_entries(width));
    // All entered CUs remain blocked. Extra entries would require exceeding the
    // requested width, even though the pool has more idle workers available.
    const bool exceeded_width = gate->wait_for_entries(width + 1, std::chrono::milliseconds(100));
    gate->release();
    EXPECT_FALSE(exceeded_width) << "requested width " << width;
    run.get();
    for (auto *wf : fixture.wfs) {
      EXPECT_EQ(wf->pc, kProgramBase + sizeof(uint32_t));
    }
  }
}

TEST(CpuDispatchPoolTest, ConcurrentReusedSubmissionsRunEveryCuOnce) {
  constexpr size_t kSubmitters = 8;
  constexpr uint32_t kRounds = 32;
  std::array<std::unique_ptr<DispatchPoolFixture>, kSubmitters> fixtures;
  for (auto &fixture : fixtures) {
    fixture = std::make_unique<DispatchPoolFixture>();
    ASSERT_NO_FATAL_FAILURE(fixture->initialize(/*cu_count=*/8));
  }
  amdgpu::CpuDispatchPool pool(/*threads=*/4);
  std::barrier start(static_cast<std::ptrdiff_t>(kSubmitters));
  std::vector<std::future<void>> runs;
  for (size_t i = 0; i < kSubmitters; ++i) {
    runs.push_back(std::async(std::launch::async, [&, i] {
      start.arrive_and_wait();
      for (uint32_t round = 0; round < kRounds; ++round) {
        pool.run(fixtures[i]->tasks, /*threads=*/1 + (round + i) % 4);
      }
    }));
  }
  for (auto &run : runs) {
    run.get();
  }
  for (const auto &fixture : fixtures) {
    for (auto *wf : fixture->wfs) {
      EXPECT_EQ(wf->trace_inst_count_, kRounds);
      EXPECT_EQ(wf->pc, kProgramBase + kRounds * sizeof(uint32_t));
    }
  }
}

TEST(CpuDispatchPoolTest, PreferredTicketBypassesOlderWorkOnlyWithinItsShare) {
  amdgpu::CpuDispatchPoolTestAccess::check_worker_preference();
}

TEST(CpuDispatchPoolTest, CancellingOverlappingHintsKeepsEarlierWorkers) {
  amdgpu::CpuDispatchPoolTestAccess::check_group_lifetime();
}

TEST(CpuDispatchPoolTest, PartitionHintsPreserveConcurrentResults) {
  DispatchPoolFixture first;
  DispatchPoolFixture second;
  ASSERT_NO_FATAL_FAILURE(first.initialize(8));
  ASSERT_NO_FATAL_FAILURE(second.initialize(8));
  amdgpu::CpuDispatchPool pool(8);
  std::barrier start(2);
  auto run = [&](DispatchPoolFixture &fixture, uint32_t id) {
    std::array<amdgpu::FunctionalQuantumResult, 8> results;
    uint32_t rounds = 0;
    // Include unequal shares, overlapping hints and more partitions than workers.
    for (uint32_t partitions : {1u, 2u, 3u, 7u, 8u, UINT32_MAX}) {
      for (uint32_t partition : {id, 0u, UINT32_MAX}) {
        start.arrive_and_wait();
        auto result = pool.run(fixture.tasks, 8, results, partitions, partition);
        EXPECT_TRUE(result.ran);
        ++rounds;
        for (size_t i = 0; i < results.size(); ++i) {
          EXPECT_TRUE(results[i].ran);
          EXPECT_EQ(results[i].iterations, 1u);
          EXPECT_EQ(fixture.wfs[i]->trace_inst_count_, rounds);
        }
      }
    }
    // Seven workers share eight tickets. Both hinted submissions can
    // hand off work after a full batch of synchronous steps.
    auto tasks = std::span(fixture.tasks).first(5);
    for (auto *cu : tasks) {
      cu->set_functional_quantum(128);
    }
    start.arrive_and_wait();
    auto batch = std::span(results).first(tasks.size());
    EXPECT_TRUE(pool.run(tasks, 5, batch, 2, id).ran);
    for (size_t i = 0; i < batch.size(); ++i) {
      EXPECT_EQ(batch[i].iterations, 128u);
      EXPECT_EQ(fixture.wfs[i]->trace_inst_count_, rounds + 128);
    }
  };
  auto peer = std::async(std::launch::async, [&] { run(second, 1); });
  run(first, 0);
  peer.get();
}

TEST(CpuDispatchPoolTest, ReusedBatchesRunEachCuOnceAtRequestedThreadCounts) {
  DispatchPoolFixture fixture;
  ASSERT_NO_FATAL_FAILURE(fixture.initialize(/*cu_count=*/8));
  amdgpu::CpuDispatchPool pool(/*threads=*/8);

  constexpr std::array<uint32_t, 6> kThreadCounts = {1, 2, 8, 3, 8, 1};
  uint32_t expected_quanta = 0;
  for (uint32_t repeat = 0; repeat < 8; ++repeat) {
    for (uint32_t thread_count : kThreadCounts) {
      pool.run(std::span<amdgpu::ComputeUnitCore *>(fixture.tasks), thread_count);
      ++expected_quanta;

      for (auto *wf : fixture.wfs) {
        EXPECT_EQ(wf->trace_inst_count_, expected_quanta);
        EXPECT_EQ(wf->pc, kProgramBase + expected_quanta * sizeof(uint32_t));
      }
    }
  }
}

TEST(CpuDispatchPoolTest, ChangingBatchSizeRunsExactlyTheRequestedPrefix) {
  DispatchPoolFixture fixture;
  ASSERT_NO_FATAL_FAILURE(fixture.initialize(/*cu_count=*/65));
  amdgpu::CpuDispatchPool pool(/*threads=*/65);
  std::array<unsigned, 65> expected{};
  // Exercise the highest task bit, preferences past the end of a shorter
  // batch, and the counter fallback when the batch exceeds the bitmap.
  for (unsigned count : {64u, 8u, 8u, 2u, 1u, 0u, 17u, 63u, 65u}) {
    pool.run(std::span(fixture.tasks).first(count), pool.thread_count());
    for (unsigned i = 0; i < expected.size(); ++i) {
      expected[i] += i < count;
      EXPECT_EQ(fixture.wfs[i]->trace_inst_count_, expected[i]) << "CU " << i;
    }
  }
}

TEST(CpuDispatchPoolTest, ZeroThreadsFallsBackToCallingThread) {
  DispatchPoolFixture fixture;
  ASSERT_NO_FATAL_FAILURE(fixture.initialize(/*cu_count=*/1));
  amdgpu::CpuDispatchPool pool(/*threads=*/0);

  EXPECT_EQ(pool.thread_count(), 1u);
  pool.run(std::span<amdgpu::ComputeUnitCore *>(fixture.tasks), /*threads=*/0);
  EXPECT_EQ(fixture.wfs.front()->trace_inst_count_, 1u);
}

TEST(CpuDispatchPoolTest, ResumedQuantumMatchesNormalCompletionYieldAndHalt) {
  constexpr uint32_t kSSleep = 0xBF8E0001u;
  constexpr uint32_t kSEndpgm = 0xBF810000u;
  for (uint32_t op : {kSNop, kSSleep, kSEndpgm}) {
    SCOPED_TRACE(op);
    DispatchPoolFixture normal, migrated;
    ASSERT_NO_FATAL_FAILURE(normal.initialize(1, 128));
    ASSERT_NO_FATAL_FAILURE(migrated.initialize(2, 128));
    for (auto *fixture : {&normal, &migrated}) {
      fixture->memory.write32(kProgramBase + 64 * sizeof(uint32_t), op);
    }
    const auto expected = normal.cus[0]->run_quantum();
    std::array<amdgpu::FunctionalQuantumResult, 2> results;
    ASSERT_NO_FATAL_FAILURE(
        amdgpu::CpuDispatchPoolTestAccess::run_interleaved(migrated.tasks, results, [&] {
          if (op == kSNop) {
            migrated.tasks[0]->set_debug_active(true);
          }
        }));
    for (size_t i = 0; i < results.size(); ++i) {
      EXPECT_EQ(results[i].ran, expected.ran);
      EXPECT_EQ(results[i].yielded, expected.yielded);
      EXPECT_EQ(results[i].iterations, expected.iterations);
      EXPECT_EQ(results[i].retry_delay, expected.retry_delay);
      EXPECT_EQ(migrated.wfs[i]->pc, normal.wfs[0]->pc);
      EXPECT_EQ(migrated.wfs[i]->trace_inst_count_, normal.wfs[0]->trace_inst_count_);
      EXPECT_EQ(migrated.wfs[i]->state(), normal.wfs[0]->state());
    }
  }
}

TEST(CpuDispatchPoolTest, StaggeredHandoffsPreserveEveryCUsBudget) {
  for (uint32_t quantum : {127u, 128u}) {
    SCOPED_TRACE(quantum);
    DispatchPoolFixture fixture;
    ASSERT_NO_FATAL_FAILURE(fixture.initialize(5, quantum));
    std::array<amdgpu::FunctionalQuantumResult, 5> results;
    ASSERT_NO_FATAL_FAILURE(
        amdgpu::CpuDispatchPoolTestAccess::run_staggered(fixture.tasks, results));
    for (size_t i = 0; i < results.size(); ++i) {
      EXPECT_TRUE(results[i].ran);
      EXPECT_FALSE(results[i].yielded);
      EXPECT_EQ(results[i].iterations, quantum);
      EXPECT_EQ(fixture.wfs[i]->trace_inst_count_, quantum);
    }
  }
}

TEST(CpuDispatchPoolTest, ResumeInPlaceWhenAnotherWorkerClaimsTheLastCu) {
  DispatchPoolFixture fixture;
  ASSERT_NO_FATAL_FAILURE(fixture.initialize(2, 128));
  ASSERT_NO_FATAL_FAILURE(
      amdgpu::CpuDispatchPoolTestAccess::finish_after_lost_exchange(fixture.tasks));
  for (const auto *wave : fixture.wfs) {
    EXPECT_EQ(wave->trace_inst_count_, 128u);
  }
}

void check_resume_lds_wait(bool wait_first) {
  DispatchPoolFixture fixture;
  ASSERT_NO_FATAL_FAILURE(fixture.initialize(2, 128, IsaFamily::Cdna5));
  const auto load = cdna5::build_vds(cdna5::kDsLoadB32Vds, {.addr = 0, .vdst = 1});
  const auto wait = cdna5::build_sopp(cdna5::kSWaitDscntSopp);
  const auto read = cdna5::build_vop1(cdna5::kVMovB32Vop1, {.src0 = 256 + 1, .vdst = 2});
  const uint64_t pc = kProgramBase + 15 * sizeof(uint32_t);
  fixture.memory.write32(pc, load[0]);
  fixture.memory.write32(pc + 4, load[1]);
  fixture.memory.write32(pc + 8, wait_first ? wait[0] : read[0]);
  fixture.memory.write32(pc + 12, wait_first ? read[0] : wait[0]);
  for (auto *wave : fixture.wfs) {
    wave->ensure_memory_wait_scoreboard();
    wave->set_lds_size(256);
    wave->set_exec(UINT64_MAX);
    wave->lds().write32(0, 42);
  }
  std::array<amdgpu::FunctionalQuantumResult, 2> results;
  ASSERT_NO_FATAL_FAILURE(
      amdgpu::CpuDispatchPoolTestAccess::run_interleaved(fixture.tasks, results, [&] {
        auto &wave = *fixture.wfs[0];
        EXPECT_EQ(wave.pc, pc + 8);
        EXPECT_EQ(wave.memory_wait_scoreboard()->outstanding(amdgpu::WaitCounterKind::Ds), 1u);
      }));
  for (size_t i = 0; i < results.size(); ++i) {
    auto &wave = *fixture.wfs[i];
    EXPECT_EQ(results[i].iterations, 128u);
    EXPECT_EQ(wave.memory_wait_scoreboard()->outstanding(amdgpu::WaitCounterKind::Ds), 0u);
    EXPECT_EQ(fixture.cus[i]->memory_wait_diagnostic_count(), wait_first ? 0u : 1u);
    for (uint32_t lane = 0; lane < wave.kernel_wave_size(); ++lane) {
      EXPECT_EQ(fixture.cus[i]->read_vgpr_storage(wave.vgpr_alloc().base + 2, lane), 42u);
    }
  }
}

TEST(CpuDispatchPoolTest, ResumePreservesPendingLdsWait) { check_resume_lds_wait(true); }

TEST(CpuDispatchPoolTest, ResumeDiagnosesReadBeforePendingLdsWait) { check_resume_lds_wait(false); }

TEST(CpuDispatchPoolTest, RevocationBetweenWorkersYieldsBeforeIssuingAnotherInstruction) {
  amdgpu::GpuVm vm;
  DispatchPoolFixture fixture;
  ASSERT_NO_FATAL_FAILURE(fixture.initialize(2, 128));
  const auto handle =
      vm.register_translated(7, std::make_shared<amdgpu::IdentityAddressSpaceTranslator>(),
                             std::make_shared<amdgpu::GpuMemoryPhysicalAccess>(fixture.memory));
  ASSERT_TRUE(handle);
  auto pin = vm.snapshot_pinned(handle);
  ASSERT_TRUE(pin);
  fixture.cus[0]->set_gpu_vm(&vm);
  auto &wave = *fixture.wfs[0];
  wave.set_process_id(7);
  wave.set_address_space(handle);
  wave.set_vm_access(util::IntrusiveSharedPtr<amdgpu::GpuVmAccessSnapshot>::make(*pin));
  std::array<amdgpu::FunctionalQuantumResult, 2> results;
  ASSERT_NO_FATAL_FAILURE(amdgpu::CpuDispatchPoolTestAccess::run_interleaved(
      fixture.tasks, results, [&] { ASSERT_TRUE(vm.invalidate(handle)); }));
  EXPECT_TRUE(results[0].yielded);
  EXPECT_EQ(wave.pc, kProgramBase + 16 * sizeof(uint32_t));
  EXPECT_EQ(wave.trace_inst_count_, 16u);
  EXPECT_EQ(wave.vm_access(), nullptr);
  // A fresh fetch snapshot belongs to the scope that opened it.
  EXPECT_TRUE(amdgpu::CpuDispatchPoolTestAccess::can_finish_without_exchange(fixture.tasks));
  EXPECT_EQ(wave.trace_inst_count_, 16u + 128u);
}

TEST(CpuDispatchPoolTest, ObserverKeepsTheQuantumOnItsOriginalWorker) {
  DispatchPoolFixture fixture;
  ASSERT_NO_FATAL_FAILURE(fixture.initialize(2, 128));
  auto *gate = gate_fixture(fixture);
  ASSERT_NE(gate, nullptr);
  gate->release();
  EXPECT_TRUE(amdgpu::CpuDispatchPoolTestAccess::can_finish_without_exchange(fixture.tasks));
  EXPECT_EQ(fixture.wfs[0]->trace_inst_count_, 128u);
}

TEST(CpuDispatchPoolTest, CallerCompletesBothQuantaWhileWorkerIsBusyElsewhere) {
  amdgpu::CpuDispatchPool pool(2);
  DispatchPoolFixture busy, own;
  ASSERT_NO_FATAL_FAILURE(busy.initialize(2));
  ASSERT_NO_FATAL_FAILURE(own.initialize(2, 128));
  auto *gate = gate_fixture(busy);
  ASSERT_NE(gate, nullptr);
  auto other = std::async(std::launch::async, [&] { pool.run(busy.tasks, 2); });
  EXPECT_TRUE(gate->wait_for_entries(2));
  auto result = std::async(std::launch::async, [&] { return pool.run(own.tasks, 2); });
  EXPECT_EQ(result.wait_for(std::chrono::seconds(2)), std::future_status::ready);
  gate->release();
  other.get();
  EXPECT_EQ(result.get().iterations, 128u);
  for (const auto *wave : own.wfs) {
    EXPECT_EQ(wave->trace_inst_count_, 128u);
  }
}

TEST(CpuDispatchPoolTest, ZeroFunctionalQuantumRunsUntilWavefrontHalts) {
  constexpr uint32_t kSEndpgm = 0xBF810000u;
  constexpr uint64_t kSecondProgramBase = kProgramBase + 128 * sizeof(uint32_t);
  DispatchPoolFixture fixture;
  ASSERT_NO_FATAL_FAILURE(fixture.initialize(/*cu_count=*/2, /*functional_quantum=*/0));
  fixture.memory.write32(kProgramBase + 2 * sizeof(uint32_t), kSEndpgm);
  fixture.memory.write32(kSecondProgramBase + 3 * sizeof(uint32_t), kSEndpgm);
  fixture.wfs[1]->pc = kSecondProgramBase;

  amdgpu::CpuDispatchPool pool(/*threads=*/2);
  std::array<amdgpu::FunctionalQuantumResult, 2> per_cu{};
  auto result = pool.run(std::span<amdgpu::ComputeUnitCore *>(fixture.tasks), /*threads=*/2,
                         std::span<amdgpu::FunctionalQuantumResult>(per_cu));

  EXPECT_TRUE(result.ran);
  EXPECT_FALSE(result.yielded);
  EXPECT_EQ(result.iterations, 3u);
  EXPECT_TRUE(per_cu[0].ran);
  EXPECT_FALSE(per_cu[0].yielded);
  EXPECT_EQ(per_cu[0].iterations, 2u);
  EXPECT_TRUE(per_cu[1].ran);
  EXPECT_FALSE(per_cu[1].yielded);
  EXPECT_EQ(per_cu[1].iterations, 3u);
  EXPECT_TRUE(fixture.cus[0]->is_idle());
  EXPECT_TRUE(fixture.cus[1]->is_idle());
}

#ifndef NDEBUG
TEST(CpuDispatchPoolDeathTest, AssertsMismatchedResultCount) {
  DispatchPoolFixture fixture;
  ASSERT_NO_FATAL_FAILURE(fixture.initialize(/*cu_count=*/2));
  amdgpu::CpuDispatchPool pool(/*threads=*/1);
  std::array<amdgpu::FunctionalQuantumResult, 1> wrong_size{};
  EXPECT_DEATH(pool.run(std::span<amdgpu::ComputeUnitCore *>(fixture.tasks), /*threads=*/1,
                        std::span<amdgpu::FunctionalQuantumResult>(wrong_size)),
               "dispatch result count must match task count");
}
#endif

TEST(CpuDispatchPoolTest, UnimplementedInstructionsHaltWithoutThrowing) {
  DispatchPoolFixture fixture;
  ASSERT_NO_FATAL_FAILURE(fixture.initialize(/*cu_count=*/8));
  amdgpu::CpuDispatchPool pool(/*threads=*/4);
  for (size_t i = 0; i < test::kUnimplementedInstruction.size(); ++i) {
    fixture.memory.write32(kProgramBase + i * sizeof(uint32_t), test::kUnimplementedInstruction[i]);
  }

  pool.run(std::span<amdgpu::ComputeUnitCore *>(fixture.tasks), /*threads=*/4);
  for (const auto &cu : fixture.cus) {
    EXPECT_TRUE(cu->is_idle());
  }
}

TEST(CpuDispatchPoolTest, DestroyJoinsParkedWorkers) {
  for (uint32_t i = 0; i < 100; ++i) {
    amdgpu::CpuDispatchPool pool(/*threads=*/8);
    EXPECT_EQ(pool.thread_count(), 8u);
  }
}

// A caller must not steal pending work from another submission: that work can
// be waiting for the caller's own submission to complete.
TEST(CpuDispatchPoolTest, SubmittingThreadRunsOnlyItsOwnSubmission) {
  DispatchPoolFixture foreign, own;
  ASSERT_NO_FATAL_FAILURE(foreign.initialize(/*cu_count=*/3));
  ASSERT_NO_FATAL_FAILURE(own.initialize(/*cu_count=*/1));
  auto *gate = gate_fixture(foreign);
  ASSERT_NE(gate, nullptr);
  amdgpu::CpuDispatchPool pool(/*threads=*/2);
  auto foreign_run = std::async(std::launch::async, [&] { pool.run(foreign.tasks, 2); });
  // Occupy the worker and foreign caller while one foreign CU remains pending.
  EXPECT_TRUE(gate->wait_for_entries(2));
  auto own_run = std::async(std::launch::async, [&] { pool.run(own.tasks, 1); });
  const auto own_status = own_run.wait_for(std::chrono::seconds(2));
  gate->release();
  EXPECT_EQ(own_status, std::future_status::ready);
  own_run.get();
  foreign_run.get();
  EXPECT_EQ(own.wfs.front()->trace_inst_count_, 1u);
  for (const auto *wf : foreign.wfs) {
    EXPECT_EQ(wf->trace_inst_count_, 1u);
  }
}

// Measures the sparse-XCD shape that motivated concurrent submissions: eight
// command processors share one SoC pool, but each has only a few runnable CUs.
// This is deliberately excluded from the default CTest run with the other
// *Benchmark* tests. Invoke it directly and compare identical builds/configs.
TEST(CpuDispatchPoolBenchmark, SparseConcurrentSubmissions) {
  constexpr uint32_t kSubmissions = 8;
  constexpr uint32_t kPoolThreads = 32;
  constexpr uint32_t kFunctionalQuantum = 100000;
  constexpr uint32_t kWarmupRounds = 1;
  constexpr uint32_t kMeasuredRounds = 3;
  constexpr uint32_t kSBranchSelf = 0xBF82FFFFu; // s_branch -1

  // With 31 workers and eight partitions, five CUs are the last size where
  // the pool allows a handoff. Measure both sides of that cutoff.
  // Alternating counts keep the same total work as the balanced 4- and
  // 5-CU cases while changing how many callers can hand off a quantum.
  struct Load {
    uint32_t even;
    uint32_t odd;
  };
  for (auto [even, odd] :
       {Load{1, 1}, {2, 2}, {4, 4}, {3, 5}, {5, 5}, {4, 6}, {6, 6}, {8, 8}, {16, 16}, {32, 32}}) {
    amdgpu::CpuDispatchPool pool(kPoolThreads);
    std::vector<std::unique_ptr<DispatchPoolFixture>> fixtures;
    fixtures.reserve(kSubmissions);
    for (uint32_t i = 0; i < kSubmissions; ++i) {
      auto fixture = std::make_unique<DispatchPoolFixture>();
      ASSERT_NO_FATAL_FAILURE(fixture->initialize(i % 2 == 0 ? even : odd, kFunctionalQuantum));
      fixture->memory.write32(kProgramBase, kSBranchSelf);
      fixtures.push_back(std::move(fixture));
    }

    std::barrier start_round(static_cast<std::ptrdiff_t>(kSubmissions + 1));
    std::barrier finish_round(static_cast<std::ptrdiff_t>(kSubmissions + 1));
    std::vector<std::jthread> submitters;
    submitters.reserve(kSubmissions);
    for (uint32_t i = 0; i < kSubmissions; ++i) {
      submitters.emplace_back([&, i]() {
        amdgpu::WorkerDecodeCacheScope decode_cache;
        std::array<amdgpu::FunctionalQuantumResult, kPoolThreads> results;
        const auto batch = std::span(results).first(fixtures[i]->tasks.size());
        for (uint32_t round = 0; round < kWarmupRounds + kMeasuredRounds; ++round) {
          start_round.arrive_and_wait();
          pool.run(fixtures[i]->tasks, kPoolThreads, batch, kSubmissions, i);
          finish_round.arrive_and_wait();
        }
      });
    }

    start_round.arrive_and_wait();
    finish_round.arrive_and_wait();
    const auto begin = std::chrono::steady_clock::now();
    for (uint32_t round = 0; round < kMeasuredRounds; ++round) {
      start_round.arrive_and_wait();
      finish_round.arrive_and_wait();
    }
    const auto elapsed = std::chrono::steady_clock::now() - begin;
    const double elapsed_ms = std::chrono::duration<double, std::milli>(elapsed).count();
    const uint64_t instructions = static_cast<uint64_t>(kSubmissions / 2) * (even + odd) *
                                  kFunctionalQuantum * kMeasuredRounds;
    std::printf("  submissions=%u cus_even=%u cus_odd=%u pool_threads=%u elapsed_ms=%.3f "
                "throughput_minst_s=%.3f\n",
                kSubmissions, even, odd, kPoolThreads, elapsed_ms,
                static_cast<double>(instructions) / (elapsed_ms * 1000.0));

    const uint64_t expected_instructions =
        static_cast<uint64_t>(kFunctionalQuantum) * (kWarmupRounds + kMeasuredRounds);
    for (const auto &fixture : fixtures) {
      for (const auto *wf : fixture->wfs) {
        EXPECT_EQ(wf->trace_inst_count_, expected_instructions);
      }
    }
  }
}

} // namespace
