/*
 * =============================================================================
 *   ROC Runtime Conformance Release License
 * =============================================================================
 * The University of Illinois/NCSA
 * Open Source License (NCSA)
 *
 * Copyright (c) 2018, Advanced Micro Devices, Inc.
 * All rights reserved.
 *
 * Developed by:
 *
 *                 AMD Research and AMD ROC Software Development
 *
 *                 Advanced Micro Devices, Inc.
 *
 *                 www.amd.com
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to
 * deal with the Software without restriction, including without limitation
 * the rights to use, copy, modify, merge, publish, distribute, sublicense,
 * and/or sell copies of the Software, and to permit persons to whom the
 * Software is furnished to do so, subject to the following conditions:
 *
 *  - Redistributions of source code must retain the above copyright notice,
 *    this list of conditions and the following disclaimers.
 *  - Redistributions in binary form must reproduce the above copyright
 *    notice, this list of conditions and the following disclaimers in
 *    the documentation and/or other materials provided with the distribution.
 *  - Neither the names of <Name of Development Group, Name of Institution>,
 *    nor the names of its contributors may be used to endorse or promote
 *    products derived from this Software without specific prior written
 *    permission.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
 * THE CONTRIBUTORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR
 * OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE,
 * ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
 * DEALINGS WITH THE SOFTWARE.
 *
 */


#include <fcntl.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <iostream>
#include <random>
#include <thread>
#include <vector>
#include <memory>
#include <string>

#include "suites/stress/memory_concurrent_tests.h"
#include "common/base_rocr_utils.h"
#include "common/common.h"
#include "common/helper_funcs.h"
#include "common/hsatimer.h"
#include "common/concurrent_utils.h"
#include "gtest/gtest.h"
#include "hsa/hsa.h"


static const uint32_t kNumThreads = 1024;
static const uint32_t kMaxAllocSize = 1024 * 1024;

struct soak_control_t {
    std::atomic<bool> stop{false};
};

// Number of live allocations each soak worker holds simultaneously.
// A larger window increases the chance of catching overlapping ranges.
static const uint32_t kSoakAllocWindow = 4;

typedef struct control_block {
    hsa_amd_memory_pool_t* pool;
    size_t alloc_size;
    void* alloc_pointer;
    soak_control_t* soak;
    uint32_t thread_id;
    bool cpu_accessible;
    // Soak mode: each thread's live allocation window, exposed so the
    // main thread can check for overlaps after the round stops.
    void* window[kSoakAllocWindow];
    uint32_t alloc_count;
} cb_t;


static void CallbackHSAMemoryAllocateFunc(void *data) {
  hsa_status_t err;
  cb_t *cb = static_cast<cb_t*>(data);

  if (cb->soak) {
    // Fill the per-thread window with live allocations. The main thread
    // will check for overlaps and free them after the round stops.
    uint32_t count = 0;
    for (uint32_t i = 0; i < kSoakAllocWindow; ++i)
      cb->window[i] = nullptr;

    while (!cb->soak->stop.load(std::memory_order_relaxed)) {
      uint32_t slot = count % kSoakAllocWindow;

      // Free the oldest if window is full
      if (cb->window[slot]) {
        err = hsa_amd_memory_pool_free(cb->window[slot]);
        EXPECT_EQ(err, HSA_STATUS_SUCCESS);
        cb->window[slot] = nullptr;
      }

      err = hsa_amd_memory_pool_allocate(*(cb->pool),
                                   cb->alloc_size, 0, &cb->window[slot]);
      if (err != HSA_STATUS_SUCCESS) {
        cb->window[slot] = nullptr;
        continue;
      }
      ++count;
    }
    cb->alloc_count = count;
  } else {
    err = hsa_amd_memory_pool_allocate(*(cb->pool),
                                 cb->alloc_size, 0,
                                 reinterpret_cast<void**>(&(cb->alloc_pointer)));
    ASSERT_EQ(err, HSA_STATUS_SUCCESS);
  }
}

static void CallbackHSAMemoryFreeFunc(void *data) {
  hsa_status_t err;
  cb_t *cb = static_cast<cb_t*>(data);

  if (cb->soak) {
    // In soak mode, the main thread pre-allocates cb->alloc_pointer each
    // round. The worker just frees it — this exercises concurrent free,
    // not alloc+free (which is what CallbackHSAMemoryAllocateFunc tests).
    if (cb->alloc_pointer) {
      err = hsa_amd_memory_pool_free(cb->alloc_pointer);
      EXPECT_EQ(err, HSA_STATUS_SUCCESS);
      cb->alloc_pointer = nullptr;
    }
  } else {
    err = hsa_amd_memory_pool_free(cb->alloc_pointer);
    ASSERT_EQ(err, HSA_STATUS_SUCCESS);
  }
}

typedef struct thread_data_get_pool_info_s {
    hsa_amd_memory_pool_t pool;
    rocrtst::pool_info_t* info;
    int consistency;
    soak_control_t* soak;
} thread_data_get_pool_info_t;

static void CallbackGetPoolInfo(void* data) {
  hsa_status_t err;

  thread_data_get_pool_info_t* thread_data =
              static_cast<thread_data_get_pool_info_t*>(data);

  if (thread_data->soak) {
    while (!thread_data->soak->stop.load(std::memory_order_relaxed)) {
      rocrtst::pool_info_t info;
      memset(&info, 0, sizeof(rocrtst::pool_info_t));
      err = rocrtst::AcquirePoolInfo(thread_data->pool, &info);
      ASSERT_EQ(HSA_STATUS_SUCCESS, err);
      if (!(*(thread_data->info) == info)) {
        thread_data->consistency = 0;
        return;
      }
    }
    thread_data->consistency = 1;
  } else {
    rocrtst::pool_info_t info;
    memset(&info, 0, sizeof(rocrtst::pool_info_t));
    err = rocrtst::AcquirePoolInfo(thread_data->pool, &info);
    ASSERT_EQ(HSA_STATUS_SUCCESS, err);

    if (*(thread_data->info) == info) {
      thread_data->consistency = 1;
    } else {
      thread_data->consistency = 0;
    }
  }
}

MemoryConcurrentTest::MemoryConcurrentTest(bool launch_Concurrent_Allocate_,
                      bool launch_Concurrent_Free_ ,
                      bool launch_Concurrent_PoolGetInfo_) :TestBase() {
  set_num_iteration(10);  // Number of iterations to execute of the main test;
                          // This is a default value which can be overridden
                          // on the command line.

  std::string name;
  std::string desc;

  name = "RocR Memory Concurrent";
  desc = "These series of tests are Stress tests which contains different subtests ";

  if (launch_Concurrent_Allocate_) {
    name += " Allocate";
    desc += " This test Verify that memory can be concurrently allocated from pool"
            " and thread safety while allocating memory from different threads"
            " on ROCR agents";
  } else if (launch_Concurrent_Free_) {
    name += " Free";
    desc += " This test thet memory Verify can be concurrently freed from pool"
            " and thread safety while memory free from different threads"
            " on ROCR agents";
  } else if (launch_Concurrent_PoolGetInfo_) {
    name += " PoolGetInfo";
    desc += " This test Verify that memory pool info can be concurrently "
            " get from different threads on ROCR agents";
  }
  set_title(name);
  set_description(desc);
}

MemoryConcurrentTest::~MemoryConcurrentTest(void) {
}

// Any 1-time setup involving member variables used in the rest of the test
// should be done here.
void MemoryConcurrentTest::SetUp(void) {
  hsa_status_t err;

  TestBase::SetUp();
  if (test_skipped_) return;

  err = rocrtst::SetDefaultAgents(this);
  ASSERT_EQ(HSA_STATUS_SUCCESS, err);

  err = rocrtst::SetPoolsTypical(this);
  ASSERT_EQ(err, HSA_STATUS_SUCCESS);
  return;
}

void MemoryConcurrentTest::Run(void) {
  // Compare required profile for this test case with what we're actually
  // running on
  if (!rocrtst::CheckProfile(this)) {
    return;
  }

  TestBase::Run();
}

void MemoryConcurrentTest::DisplayTestInfo(void) {
  TestBase::DisplayTestInfo();
}

void MemoryConcurrentTest::DisplayResults(void) const {
  // Compare required profile for this test case with what we're actually
  // running on
  if (!rocrtst::CheckProfile(this)) {
    return;
  }

  return;
}

void MemoryConcurrentTest::Close() {
  // This will close handles opened within rocrtst utility calls and call
  // hsa_shut_down(), so it should be done after other hsa cleanup
  TestBase::Close();
}




static const char kSubTestSeparator[] = "  **************************";

static void PrintMemorySubtestHeader(const char *header) {
  std::cout << "  *** Memory Stress Subtest: " << header << " ***" << std::endl;
}

static void PrintAgentNameAndType(hsa_agent_t agent) {
  hsa_status_t err;

  char ag_name[64];
  hsa_device_type_t ag_type;

  err = hsa_agent_get_info(agent, HSA_AGENT_INFO_NAME, ag_name);
  ASSERT_EQ(err, HSA_STATUS_SUCCESS);

  err = hsa_agent_get_info(agent, HSA_AGENT_INFO_DEVICE, &ag_type);
  ASSERT_EQ(err, HSA_STATUS_SUCCESS);

  std::cout << "  Agent: " << ag_name << " (";
  switch (ag_type) {
    case HSA_DEVICE_TYPE_CPU:
      std::cout << "CPU)";
      break;
    case HSA_DEVICE_TYPE_GPU:
      std::cout << "GPU)";
      break;
    case HSA_DEVICE_TYPE_DSP:
      std::cout << "DSP)";
      break;
    case HSA_DEVICE_TYPE_AIE:
      std::cout << "AIE)";
      break;
    }
  std::cout << std::endl;
  return;
}

static uint64_t ResolveSeed(uint64_t configured_seed) {
  if (configured_seed != 0) return configured_seed;
  return static_cast<uint64_t>(
      std::chrono::steady_clock::now().time_since_epoch().count());
}

// Compute the maximum per-thread allocation size that keeps the total live
// memory within safe bounds.  live_buffers is the number of buffers each
// thread holds simultaneously (1 for the iteration path, kSoakAllocWindow
// for the soak path).
static size_t ComputeMaxAllocSize(hsa_agent_t agent,
                                  hsa_amd_memory_pool_t pool,
                                  uint32_t live_buffers = 1) {
  hsa_status_t err;
  size_t total_vram_size;
  hsa_device_type_t ag_type;

  err = hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_ALLOC_MAX_SIZE,
                                    &total_vram_size);
  if (err != HSA_STATUS_SUCCESS) return 0;

  err = hsa_agent_get_info(agent, HSA_AGENT_INFO_DEVICE, &ag_type);
  if (err != HSA_STATUS_SUCCESS) return 0;

  // Total live allocations = kNumThreads * live_buffers
  size_t total_live = (size_t)kNumThreads * live_buffers;

  size_t alloc_size;
  // If VRAM size <= 512MB, it should be an APU whose VRAM is carved from
  // system memory and much smaller than dGPU. Use only 1/4 of available
  // memory to avoid OOM. For dGPUs, use up to 3/4 of the pool.
  if (total_vram_size <= 536870912 && ag_type == HSA_DEVICE_TYPE_GPU) {
    // APU: use 1/4 of available (not max) VRAM, capped at kMaxAllocSize per thread
    err = hsa_agent_get_info(agent, (hsa_agent_info_t)HSA_AMD_AGENT_INFO_MEMORY_AVAIL,
                              &total_vram_size);
    if (err != HSA_STATUS_SUCCESS) return 0;
    alloc_size = (total_vram_size/4 <= kMaxAllocSize*total_live)
        ? total_vram_size/(4*total_live) : kMaxAllocSize;
  } else {
    // dGPU: use 3/4 of pool max size, capped at kMaxAllocSize per thread
    alloc_size = (total_vram_size*3/4 <= kMaxAllocSize*total_live)
        ? total_vram_size*3/(4*total_live) : kMaxAllocSize;
  }

  // Page-align the allocation size
  alloc_size = alloc_size - (alloc_size & ((1 << 12) - 1));
  return alloc_size;
}

void MemoryConcurrentTest::MemoryConcurrentAllocate(hsa_agent_t agent,
                                               hsa_amd_memory_pool_t pool,
                                               soak_deadline_t deadline) {
  hsa_status_t err;

  rocrtst::pool_info_t pool_i;
  err = rocrtst::AcquirePoolInfo(pool, &pool_i);
  ASSERT_EQ(HSA_STATUS_SUCCESS, err);

  if (verbosity() > 0) {
    PrintAgentNameAndType(agent);
  }

  bool alloc = false;
  err = hsa_amd_memory_pool_get_info(pool,
                   HSA_AMD_MEMORY_POOL_INFO_RUNTIME_ALLOC_ALLOWED, &alloc);

  if (!alloc) return;

  // Only stamp/verify from the CPU when the pool is host-accessible by
  // default. DISALLOWED_BY_DEFAULT pools (coarse-grained GPU VRAM) would
  // require hsa_amd_agents_allow_access per buffer, and even then small-BAR
  // systems may not map it. NEVER_ALLOWED pools are never host-visible.
  std::vector<hsa_agent_t> cpu_agents;
  hsa_iterate_agents(rocrtst::IterateCPUAgents, &cpu_agents);
  bool cpu_accessible = false;
  if (!cpu_agents.empty()) {
    hsa_amd_memory_pool_access_t access = HSA_AMD_MEMORY_POOL_ACCESS_NEVER_ALLOWED;
    hsa_status_t acc_err = hsa_amd_agent_memory_pool_get_info(cpu_agents[0], pool,
        HSA_AMD_AGENT_MEMORY_POOL_INFO_ACCESS, &access);
    cpu_accessible = (acc_err == HSA_STATUS_SUCCESS &&
                      access == HSA_AMD_MEMORY_POOL_ACCESS_ALLOWED_BY_DEFAULT);
  }

  bool soak_mode = (deadline != soak_deadline_t{});
  size_t max_alloc_size = ComputeMaxAllocSize(agent, pool,
      soak_mode ? kSoakAllocWindow : 1);
  ASSERT_GT(max_alloc_size, (size_t)0);

  if (soak_mode) {
    uint64_t actual_seed = ResolveSeed(seed());
    std::mt19937_64 rng(actual_seed);
    size_t min_alloc = 4096;
    std::uniform_int_distribution<size_t> size_dist(min_alloc, max_alloc_size);

    if (verbosity() > 0) {
      std::cout << "  Soak mode: seed=" << actual_seed << std::endl;
    }

    while (std::chrono::steady_clock::now() < deadline) {
      size_t alloc_size = size_dist(rng);
      alloc_size = alloc_size - (alloc_size & ((1 << 12) - 1));
      if (alloc_size < min_alloc) alloc_size = min_alloc;

      soak_control_t soak;
      rocrtst::test_group* tg = rocrtst::TestGroupCreate(kNumThreads);
      cb_t cb[kNumThreads];
      for (uint32_t kk = 0; kk < kNumThreads; kk++) {
        cb[kk].pool = &pool;
        cb[kk].alloc_size = alloc_size;
        cb[kk].alloc_pointer = nullptr;
        cb[kk].soak = &soak;
        cb[kk].thread_id = kk;
        cb[kk].cpu_accessible = cpu_accessible;
        cb[kk].alloc_count = 0;
        memset(cb[kk].window, 0, sizeof(cb[kk].window));
        rocrtst::TestGroupAdd(tg, &CallbackHSAMemoryAllocateFunc, &cb[kk], 1);
      }

      rocrtst::TestGroupThreadCreate(tg);
      rocrtst::TestGroupStart(tg);

      auto round_end = std::chrono::steady_clock::now() + std::chrono::seconds(5);
      if (round_end > deadline) round_end = deadline;
      std::this_thread::sleep_until(round_end);
      soak.stop.store(true, std::memory_order_relaxed);

      rocrtst::TestGroupWait(tg);
      rocrtst::TestGroupExit(tg);
      rocrtst::TestGroupDestroy(tg);

      // Verify: at least some allocations succeeded
      uint32_t total_allocs = 0;
      for (uint32_t kk = 0; kk < kNumThreads; kk++)
        total_allocs += cb[kk].alloc_count;
      EXPECT_GT(total_allocs, 0u) << "No allocations succeeded in soak round";

      // Collect all live pointers, sort by address, check for overlaps.
      // This works on every pool — no CPU memory access needed.
      struct range_t { char* start; size_t size; uint32_t tid; };
      std::vector<range_t> live;
      for (uint32_t kk = 0; kk < kNumThreads; kk++) {
        for (uint32_t s = 0; s < kSoakAllocWindow; s++) {
          if (cb[kk].window[s])
            live.push_back({reinterpret_cast<char*>(cb[kk].window[s]),
                            alloc_size, kk});
        }
      }
      std::sort(live.begin(), live.end(),
                [](const range_t& a, const range_t& b) {
                  return a.start < b.start;
                });
      for (size_t j = 1; j < live.size(); ++j) {
        EXPECT_GE(live[j].start, live[j-1].start + live[j-1].size)
            << "Overlapping ranges: thread " << live[j-1].tid
            << " [" << (void*)live[j-1].start << ", +"
            << live[j-1].size << ") vs thread " << live[j].tid
            << " [" << (void*)live[j].start << ")";
      }

      // Free all live allocations
      for (uint32_t kk = 0; kk < kNumThreads; kk++) {
        for (uint32_t s = 0; s < kSoakAllocWindow; s++) {
          if (cb[kk].window[s]) {
            err = hsa_amd_memory_pool_free(cb[kk].window[s]);
            EXPECT_EQ(err, HSA_STATUS_SUCCESS);
            cb[kk].window[s] = nullptr;
          }
        }
      }
    }

    if (verbosity() > 0) {
      std::cout << "  Soak completed" << std::endl;
    }
  } else {
    size_t alloc_size = max_alloc_size;

    rocrtst::test_group* tg_concurrent = rocrtst::TestGroupCreate(kNumThreads);

    uint32_t kk;
    cb_t cb[kNumThreads];
    for (kk = 0; kk < kNumThreads; kk++) {
      cb[kk].pool = &pool;
      cb[kk].alloc_size = alloc_size;
      cb[kk].soak = nullptr;
      cb[kk].thread_id = kk;
      cb[kk].cpu_accessible = cpu_accessible;
      rocrtst::TestGroupAdd(tg_concurrent, &CallbackHSAMemoryAllocateFunc, &cb[kk], 1);
    }

    rocrtst::TestGroupThreadCreate(tg_concurrent);
    rocrtst::TestGroupStart(tg_concurrent);
    rocrtst::TestGroupWait(tg_concurrent);
    rocrtst::TestGroupExit(tg_concurrent);
    rocrtst::TestGroupDestroy(tg_concurrent);

    char *addr1, *addr2;
    for (kk = 0; kk < kNumThreads; ++kk) {
      addr1 = reinterpret_cast<char *>(cb[kk].alloc_pointer);
      addr2 = addr1+alloc_size;
      ASSERT_NE(reinterpret_cast<void *>(addr1), nullptr);
      uint32_t ll;
      for (ll = kk+1; ll < kNumThreads; ++ll) {
        if (addr1 < reinterpret_cast<char *>(cb[ll].alloc_pointer)) {
          ASSERT_LE(addr2, reinterpret_cast<char *>(cb[ll].alloc_pointer));
        }
        if (addr2 > reinterpret_cast<char *>(cb[ll].alloc_pointer)+alloc_size) {
          ASSERT_GE(addr1, reinterpret_cast<char *>(cb[ll].alloc_pointer)+alloc_size);
        }
      }
    }

    for (uint32_t ii = 0; ii < kNumThreads; ii++) {
      err = hsa_amd_memory_pool_free(cb[ii].alloc_pointer);
      ASSERT_EQ(err, HSA_STATUS_SUCCESS);
    }
  }
}




void MemoryConcurrentTest::MemoryConcurrentFree(hsa_agent_t agent,
                                                hsa_amd_memory_pool_t pool,
                                                soak_deadline_t deadline) {
  hsa_status_t err;

  rocrtst::pool_info_t pool_i;
  err = rocrtst::AcquirePoolInfo(pool, &pool_i);
  ASSERT_EQ(HSA_STATUS_SUCCESS, err);

  if (verbosity() > 0) {
    PrintAgentNameAndType(agent);
  }

  bool alloc = false;
  err = hsa_amd_memory_pool_get_info(pool,
                   HSA_AMD_MEMORY_POOL_INFO_RUNTIME_ALLOC_ALLOWED, &alloc);
  ASSERT_EQ(err, HSA_STATUS_SUCCESS);

  if (!alloc) return;

  // Free callback does not stamp/verify memory, so no CPU access check needed.
  bool soak_mode = (deadline != soak_deadline_t{});
  size_t max_alloc_size = ComputeMaxAllocSize(agent, pool, 1);
  ASSERT_GT(max_alloc_size, (size_t)0);

  if (soak_mode) {
    uint64_t actual_seed = ResolveSeed(seed());
    std::mt19937_64 rng(actual_seed);
    size_t min_alloc = 4096;
    std::uniform_int_distribution<size_t> size_dist(min_alloc, max_alloc_size);

    if (verbosity() > 0) {
      std::cout << "  Soak mode: seed=" << actual_seed << std::endl;
    }

    while (std::chrono::steady_clock::now() < deadline) {
      size_t alloc_size = size_dist(rng);
      alloc_size = alloc_size - (alloc_size & ((1 << 12) - 1));
      if (alloc_size < min_alloc) alloc_size = min_alloc;

      // Pre-allocate one buffer per thread, then let workers free
      // concurrently. This exercises concurrent free specifically,
      // unlike the alloc test which exercises concurrent alloc.
      soak_control_t soak;
      cb_t cb[kNumThreads];
      uint32_t alloc_count = 0;
      bool alloc_failed = false;
      for (uint32_t kk = 0; kk < kNumThreads; kk++) {
        cb[kk].pool = &pool;
        cb[kk].alloc_size = alloc_size;
        cb[kk].soak = &soak;
        cb[kk].thread_id = kk;
        cb[kk].cpu_accessible = false;
        cb[kk].alloc_pointer = nullptr;
        err = hsa_amd_memory_pool_allocate(pool, alloc_size, 0,
                                           &cb[kk].alloc_pointer);
        if (err != HSA_STATUS_SUCCESS) {
          alloc_failed = true;
          break;
        }
        alloc_count = kk + 1;
      }
      // If pre-allocation failed, free what we got and skip this round.
      if (alloc_failed) {
        for (uint32_t kk = 0; kk < alloc_count; kk++)
          hsa_amd_memory_pool_free(cb[kk].alloc_pointer);
        continue;
      }

      rocrtst::test_group* tg = rocrtst::TestGroupCreate(kNumThreads);
      for (uint32_t kk = 0; kk < kNumThreads; kk++) {
        rocrtst::TestGroupAdd(tg, &CallbackHSAMemoryFreeFunc, &cb[kk], 1);
      }

      rocrtst::TestGroupThreadCreate(tg);
      rocrtst::TestGroupStart(tg);
      rocrtst::TestGroupWait(tg);
      rocrtst::TestGroupExit(tg);
      rocrtst::TestGroupDestroy(tg);
    }

    if (verbosity() > 0) {
      std::cout << "  Soak completed" << std::endl;
    }
  } else {
    size_t alloc_size = max_alloc_size;

    rocrtst::test_group* tg_concurrent = rocrtst::TestGroupCreate(kNumThreads);

    uint32_t kk;
    cb_t cb[kNumThreads];
    for (kk = 0; kk < kNumThreads; kk++) {
      cb[kk].pool = &pool;
      cb[kk].alloc_size = alloc_size;
      cb[kk].soak = nullptr;
      cb[kk].thread_id = kk;
      cb[kk].cpu_accessible = false;
      err = hsa_amd_memory_pool_allocate(*(cb[kk].pool), cb[kk].alloc_size, 0, &(cb[kk].alloc_pointer));
      ASSERT_EQ(err, HSA_STATUS_SUCCESS);

      rocrtst::TestGroupAdd(tg_concurrent, &CallbackHSAMemoryFreeFunc, &cb[kk], 1);
    }

    rocrtst::TestGroupThreadCreate(tg_concurrent);
    rocrtst::TestGroupStart(tg_concurrent);
    rocrtst::TestGroupWait(tg_concurrent);
    rocrtst::TestGroupExit(tg_concurrent);
    rocrtst::TestGroupDestroy(tg_concurrent);
  }
}


void MemoryConcurrentTest::MemoryConcurrentPoolGetInfo(hsa_agent_t agent,
                                                hsa_amd_memory_pool_t pool,
                                                soak_deadline_t deadline) {
  hsa_status_t err;

  rocrtst::pool_info_t pool_i;
  err = rocrtst::AcquirePoolInfo(pool, &pool_i);
  ASSERT_EQ(HSA_STATUS_SUCCESS, err);

  if (verbosity() > 0) {
    PrintAgentNameAndType(agent);
  }

  if (deadline != soak_deadline_t{}) {
    uint64_t actual_seed = ResolveSeed(seed());

    if (verbosity() > 0) {
      std::cout << "  Soak mode: seed=" << actual_seed << std::endl;
    }

    while (std::chrono::steady_clock::now() < deadline) {
      soak_control_t soak;
      thread_data_get_pool_info_t thread_data[kNumThreads];
      rocrtst::test_group* tg = rocrtst::TestGroupCreate(kNumThreads);

      for (uint32_t kk = 0; kk < kNumThreads; kk++) {
        thread_data[kk].pool = pool;
        thread_data[kk].info = &pool_i;
        thread_data[kk].consistency = 0;
        thread_data[kk].soak = &soak;
        rocrtst::TestGroupAdd(tg, &CallbackGetPoolInfo, thread_data + kk, 1);
      }

      rocrtst::TestGroupThreadCreate(tg);
      rocrtst::TestGroupStart(tg);

      auto round_end = std::chrono::steady_clock::now() + std::chrono::seconds(5);
      if (round_end > deadline) round_end = deadline;
      std::this_thread::sleep_until(round_end);
      soak.stop.store(true, std::memory_order_relaxed);

      rocrtst::TestGroupWait(tg);
      rocrtst::TestGroupExit(tg);
      rocrtst::TestGroupDestroy(tg);

      for (uint32_t kk = 0; kk < kNumThreads; kk++) {
        ASSERT_EQ(thread_data[kk].consistency, 1);
      }
    }

    if (verbosity() > 0) {
      std::cout << "  Soak completed" << std::endl;
    }
  } else {
    uint32_t kk;
    thread_data_get_pool_info_t thread_data[kNumThreads];
    rocrtst::test_group* tg_concurrent = rocrtst::TestGroupCreate(kNumThreads);

    for (kk = 0; kk < kNumThreads; kk++) {
      thread_data[kk].pool = pool;
      thread_data[kk].info = &pool_i;
      thread_data[kk].consistency = 0;
      thread_data[kk].soak = nullptr;
      rocrtst::TestGroupAdd(tg_concurrent, &CallbackGetPoolInfo, thread_data + kk, 1);
    }

    rocrtst::TestGroupThreadCreate(tg_concurrent);
    rocrtst::TestGroupStart(tg_concurrent);
    rocrtst::TestGroupWait(tg_concurrent);
    rocrtst::TestGroupExit(tg_concurrent);
    rocrtst::TestGroupDestroy(tg_concurrent);

    for (kk = 0; kk < kNumThreads; kk++) {
      ASSERT_EQ(thread_data[kk].consistency, 1);
    }
  }
}



// Count total allocatable pools across all agents for budget division.
static size_t CountAllocatablePools(
    std::vector<std::shared_ptr<rocrtst::agent_pools_t>>& agent_pools) {
  size_t count = 0;
  for (auto& a : agent_pools) {
    for (auto& p : a->pools) {
      bool alloc_ok = false;
      hsa_amd_memory_pool_get_info(p,
          HSA_AMD_MEMORY_POOL_INFO_RUNTIME_ALLOC_ALLOWED, &alloc_ok);
      if (alloc_ok) ++count;
    }
  }
  return count;
}

void MemoryConcurrentTest::MemoryConcurrentAllocate(void) {
  hsa_status_t err;
  std::vector<std::shared_ptr<rocrtst::agent_pools_t>> agent_pools;

  if (verbosity() > 0) {
    PrintMemorySubtestHeader("MemoryConcurrentAllocate in Stress Test");
  }
  err = rocrtst::GetAgentPools(&agent_pools);
  ASSERT_EQ(err, HSA_STATUS_SUCCESS);

  // Divide the soak budget evenly across eligible pools so each one
  // gets a fair share of the duration instead of the first pool
  // consuming the entire budget.
  size_t num_pools = CountAllocatablePools(agent_pools);
  uint32_t per_pool_seconds = (duration_seconds() > 0 && num_pools > 0)
      ? std::max(1u, duration_seconds() / (uint32_t)num_pools) : 0;

  auto pool_idx = 0;
  for (auto a : agent_pools) {
    for (auto p : a->pools) {
      if (verbosity() > 0) {
        std::cout << "  Pool " << pool_idx++ << ":" << std::endl;
      }
      soak_deadline_t deadline = (per_pool_seconds > 0)
          ? std::chrono::steady_clock::now() + std::chrono::seconds(per_pool_seconds)
          : soak_deadline_t{};
      MemoryConcurrentAllocate(a->agent, p, deadline);
    }
  }

  if (verbosity() > 0) {
    std::cout << "subtest Passed" << std::endl;
    std::cout << kSubTestSeparator << std::endl;
  }
}

void MemoryConcurrentTest::MemoryConcurrentFree(void) {
  hsa_status_t err;
  std::vector<std::shared_ptr<rocrtst::agent_pools_t>> agent_pools;

  if (verbosity() > 0) {
    PrintMemorySubtestHeader("MemoryConcurrentFree in Stress Test");
  }

  err = rocrtst::GetAgentPools(&agent_pools);
  ASSERT_EQ(err, HSA_STATUS_SUCCESS);

  size_t num_pools = CountAllocatablePools(agent_pools);
  uint32_t per_pool_seconds = (duration_seconds() > 0 && num_pools > 0)
      ? std::max(1u, duration_seconds() / (uint32_t)num_pools) : 0;

  auto pool_idx = 0;
  for (auto a : agent_pools) {
    for (auto p : a->pools) {
      if (verbosity() > 0) {
        std::cout << "  Pool " << pool_idx++ << ":" << std::endl;
      }
      soak_deadline_t deadline = (per_pool_seconds > 0)
          ? std::chrono::steady_clock::now() + std::chrono::seconds(per_pool_seconds)
          : soak_deadline_t{};
      MemoryConcurrentFree(a->agent, p, deadline);
    }
  }

  if (verbosity() > 0) {
    std::cout << "subtest Passed" << std::endl;
    std::cout << kSubTestSeparator << std::endl;
  }
}

void MemoryConcurrentTest::MemoryConcurrentPoolGetInfo(void) {
  hsa_status_t err;
  std::vector<std::shared_ptr<rocrtst::agent_pools_t>> agent_pools;

  if (verbosity() > 0) {
    PrintMemorySubtestHeader("MemoryConcurrentPoolGetInfo in Stress Test");
  }
  err = rocrtst::GetAgentPools(&agent_pools);
  ASSERT_EQ(err, HSA_STATUS_SUCCESS);

  // Count all pools (PoolGetInfo runs on every pool, not just allocatable ones)
  size_t num_pools = 0;
  for (auto& a : agent_pools)
    num_pools += a->pools.size();
  uint32_t per_pool_seconds = (duration_seconds() > 0 && num_pools > 0)
      ? std::max(1u, duration_seconds() / (uint32_t)num_pools) : 0;

  auto pool_idx = 0;
  for (auto a : agent_pools) {
    for (auto p : a->pools) {
      if (verbosity() > 0) {
        std::cout << "  Pool " << pool_idx++ << ":" << std::endl;
      }
      soak_deadline_t deadline = (per_pool_seconds > 0)
          ? std::chrono::steady_clock::now() + std::chrono::seconds(per_pool_seconds)
          : soak_deadline_t{};
      MemoryConcurrentPoolGetInfo(a->agent, p, deadline);
    }
  }

  if (verbosity() > 0) {
    std::cout << "subtest Passed" << std::endl;
    std::cout << kSubTestSeparator << std::endl;
  }
}
