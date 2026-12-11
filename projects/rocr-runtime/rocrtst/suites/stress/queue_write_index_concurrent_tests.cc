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

#include "suites/stress/queue_write_index_concurrent_tests.h"
#include "common/base_rocr_utils.h"
#include "common/common.h"
#include "common/helper_funcs.h"
#include "common/hsatimer.h"
#include "common/concurrent_utils.h"
#include "gtest/gtest.h"
#include "hsa/hsa.h"

enum memoryOrdering {
  SCACQ_SCREL,
  SCACQUIRE,
  RELAXED,
  SCRELEASE,
  MEM_ORDERING_END};

static const uint32_t kNumThreadsForAdd = 10;

static const uint32_t kNumOfAddAtomic = 1*1024*1024;

struct soak_control_t {
    std::atomic<bool> stop{false};
};

typedef struct write_index_add_atomic_data_s {
    hsa_queue_t* queue;
    int memory_ordering_type;
    soak_control_t* soak;
    uint64_t ops_count;
} write_index_add_atomic_data_t;

static void DoAddWriteIndex(hsa_queue_t* queue, int ordering) {
  switch (ordering) {
    case SCACQ_SCREL:
      hsa_queue_add_write_index_scacq_screl(queue, 1);
      break;
    case SCACQUIRE:
      hsa_queue_add_write_index_scacquire(queue, 1);
      break;
    case RELAXED:
      hsa_queue_add_write_index_relaxed(queue, 1);
      break;
    case SCRELEASE:
      hsa_queue_add_write_index_screlease(queue, 1);
      break;
    default:
      break;
  }
}

static void thread_proc_write_index_add_atomic(void* data) {
  write_index_add_atomic_data_t* thread_data = reinterpret_cast<write_index_add_atomic_data_t*> (data);

  if (thread_data->soak) {
    uint64_t count = 0;
    while (!thread_data->soak->stop.load(std::memory_order_relaxed)) {
      DoAddWriteIndex(thread_data->queue, thread_data->memory_ordering_type);
      ++count;
    }
    thread_data->ops_count = count;
  } else {
    for (uint64_t ii = 0; ii < kNumOfAddAtomic; ++ii) {
      DoAddWriteIndex(thread_data->queue, thread_data->memory_ordering_type);
    }
    thread_data->ops_count = kNumOfAddAtomic;
  }
}

static const uint32_t kNumThreadsForCas = 4;
static const uint32_t kNumOfCasAtomic = 1*1024*1024;
typedef struct write_index_cas_thread_data_s {
    hsa_queue_t* queue;
    int thread_index;
    int num_threads;
    uint64_t termination_value;
    int memory_ordering_type;
    soak_control_t* soak;
    uint64_t ops_count;
} write_index_cas_thread_data_t;

static void thread_proc_write_index_cas_atomic(void* data) {
  write_index_cas_thread_data_t* thread_data = reinterpret_cast<write_index_cas_thread_data_t*>(data);

  if (thread_data->soak) {
    uint64_t count = 0;
    uint64_t expected = hsa_queue_load_write_index_relaxed(thread_data->queue);
    while (!thread_data->soak->stop.load(std::memory_order_relaxed)) {
      bool success = false;
      switch (thread_data->memory_ordering_type) {
        case SCACQ_SCREL:
          success = (expected == hsa_queue_cas_write_index_scacq_screl(
              thread_data->queue, expected, expected + 1));
          break;
        case SCACQUIRE:
          success = (expected == hsa_queue_cas_write_index_scacquire(
              thread_data->queue, expected, expected + 1));
          break;
        case RELAXED:
          success = (expected == hsa_queue_cas_write_index_relaxed(
              thread_data->queue, expected, expected + 1));
          break;
        case SCRELEASE:
          success = (expected == hsa_queue_cas_write_index_screlease(
              thread_data->queue, expected, expected + 1));
          break;
      }
      if (success) {
        ++expected;
        ++count;
      } else {
        expected = hsa_queue_load_write_index_relaxed(thread_data->queue);
      }
    }
    thread_data->ops_count = count;
  } else {
    for (uint64_t ii = thread_data->thread_index;
         ii < thread_data->termination_value;
         ii += thread_data->num_threads) {
      switch (thread_data->memory_ordering_type) {
        case SCACQ_SCREL:
          while ((uint64_t)ii !=
            hsa_queue_cas_write_index_scacq_screl(thread_data->queue, ii, ii + 1)) {}
            break;
       case SCACQUIRE:
          while ((uint64_t)ii !=
            hsa_queue_cas_write_index_scacquire(thread_data->queue, ii, ii + 1)) {}
            break;
       case RELAXED:
          while ((uint64_t)ii !=
            hsa_queue_cas_write_index_relaxed(thread_data->queue, ii, ii + 1)) {}
            break;
       case SCRELEASE:
          while ((uint64_t)ii !=
            hsa_queue_cas_write_index_screlease(thread_data->queue, ii, ii + 1)) {}
            break;
      }
    }
  }
}

static const uint32_t kNumOfLoadStoreAtomic = 1*1024*1024;
// Use a 64-bit value to test the atomicity
static uint64_t kStoreValue = UINT64_MAX;

typedef struct write_index_load_atomic_thread_data_s {
  hsa_queue_t* queue;
  uint64_t num_iterations;
  int memory_ordering_type;
  soak_control_t* soak;
} write_index_load_atomic_thread_data_t;

typedef struct write_index_store_atomic_thread_data_s {
  hsa_queue_t* queue;
  uint64_t kStoreValue;
  uint64_t num_iterations;
  int memory_ordering_type;
  soak_control_t* soak;
} write_index_store_atomic_thread_data_t;

static uint64_t const WRITE_INDEX_FAILURE = 2;
void thread_proc_write_index_load_atomic(void* data) {
  write_index_load_atomic_thread_data_t* thread_data =
              reinterpret_cast<write_index_load_atomic_thread_data_t*>(data);

  auto do_load = [&]() {
    uint64_t write_index = WRITE_INDEX_FAILURE;
    if (SCRELEASE == thread_data->memory_ordering_type) {
      write_index = hsa_queue_load_write_index_scacquire(thread_data->queue);
    } else if (RELAXED == thread_data->memory_ordering_type) {
      write_index = hsa_queue_load_write_index_relaxed(thread_data->queue);
    }
    EXPECT_TRUE(0 == write_index || kStoreValue == write_index);
  };

  if (thread_data->soak) {
    while (!thread_data->soak->stop.load(std::memory_order_relaxed)) {
      do_load();
    }
  } else {
    for (uint32_t ii = 0; ii < thread_data->num_iterations; ++ii) {
      do_load();
    }
  }
}

void thread_proc_write_index_store_atomic(void* data) {
  write_index_store_atomic_thread_data_t* thread_data =
              reinterpret_cast<write_index_store_atomic_thread_data_t*>(data);

  auto do_store = [&]() {
    if (SCRELEASE == thread_data->memory_ordering_type) {
      hsa_queue_store_write_index_screlease(thread_data->queue, thread_data->kStoreValue);
    } else if (RELAXED == thread_data->memory_ordering_type) {
      hsa_queue_store_write_index_relaxed(thread_data->queue, thread_data->kStoreValue);
    }
  };

  if (thread_data->soak) {
    while (!thread_data->soak->stop.load(std::memory_order_relaxed)) {
      do_store();
    }
  } else {
    for (uint32_t ii = 0; ii < thread_data->num_iterations; ++ii) {
      do_store();
    }
  }
}



static uint64_t ResolveSeed(uint64_t configured_seed) {
  if (configured_seed != 0) return configured_seed;
  return static_cast<uint64_t>(
      std::chrono::steady_clock::now().time_since_epoch().count());
}

QueueWriteIndexConcurrentTest::QueueWriteIndexConcurrentTest(bool launch_Concurrent_AddWriteIndex,
                      bool launch_Concurrent_CasWriteIndex ,
                      bool launch_Concurrent_LoadStoreWriteIndex) :TestBase() {
  set_num_iteration(10);  // Number of iterations to execute of the main test;
                          // This is a default value which can be overridden
                          // on the command line.

  std::string name;
  std::string desc;

  name = "RocR Queue write Index Tests";
  desc = "These series of tests are Stress tests which contains different subtests ";

  if (launch_Concurrent_AddWriteIndex) {
    name += " AddWriteIndex";
    desc += " This test Verifies that the hsa_queue_write_index_add operations is atomic"
            " and 'torn' adds do not occur when this API is executed concurrently.";
  } else if (launch_Concurrent_CasWriteIndex) {
    name += " CasWriteIndex";
    desc += " This test Verifies that the hsa_queue_cas_write_index operations is atomic,"
            " and 'torn' compare and swaps do not occur when this API is executed"
            " concurrently.";
  } else if (launch_Concurrent_LoadStoreWriteIndex) {
    name += " LoadStoreWriteIndex";
    desc += " This test Verifies that the hsa_queue_write_index_load and store operations"
            " are atomic, and 'torn' loads or stores do not occur when these APIs are executed"
            " concurrently.";
  }
  set_title(name);
  set_description(desc);
}

QueueWriteIndexConcurrentTest::~QueueWriteIndexConcurrentTest(void) {
}

// Any 1-time setup involving member variables used in the rest of the test
// should be done here.
void QueueWriteIndexConcurrentTest::SetUp(void) {
  hsa_status_t err;

  TestBase::SetUp();
  if (test_skipped_) return;

  err = rocrtst::SetDefaultAgents(this);
  ASSERT_EQ(HSA_STATUS_SUCCESS, err);

  err = rocrtst::SetPoolsTypical(this);
  ASSERT_EQ(err, HSA_STATUS_SUCCESS);
  return;
}

void QueueWriteIndexConcurrentTest::Run(void) {
  // Compare required profile for this test case with what we're actually
  // running on
  if (!rocrtst::CheckProfile(this)) {
    return;
  }

  TestBase::Run();
}

void QueueWriteIndexConcurrentTest::DisplayTestInfo(void) {
  TestBase::DisplayTestInfo();
}

void QueueWriteIndexConcurrentTest::DisplayResults(void) const {
  // Compare required profile for this test case with what we're actually
  // running on
  if (!rocrtst::CheckProfile(this)) {
    return;
  }

  return;
}

void QueueWriteIndexConcurrentTest::Close() {
  // This will close handles opened within rocrtst utility calls and call
  // hsa_shut_down(), so it should be done after other hsa cleanup
  TestBase::Close();
}




static const char kSubTestSeparator[] = "  **************************";

static void PrintDebugSubtestHeader(const char *header) {
  std::cout << "  *** QueueWriteIndexConcurrent Subtest: " << header << " ***" << std::endl;
}



void QueueWriteIndexConcurrentTest::QueueAddWriteIndexAtomic(hsa_agent_t cpuAgent,
                                    hsa_agent_t gpuAgent,
                                    queue_soak_deadline_t deadline) {
  hsa_status_t err;

  uint32_t features = 0;
  err = hsa_agent_get_info(gpuAgent, HSA_AGENT_INFO_FEATURE, &features);
  ASSERT_EQ(err, HSA_STATUS_SUCCESS);
  if (0 == (features & HSA_AGENT_FEATURE_KERNEL_DISPATCH)) {
    return;
  }

  uint32_t queue_size;
  err = hsa_agent_get_info(gpuAgent, HSA_AGENT_INFO_QUEUE_MAX_SIZE, &queue_size);
  ASSERT_EQ(err, HSA_STATUS_SUCCESS);

  hsa_queue_t* queue;
  err = hsa_queue_create(gpuAgent, queue_size, HSA_QUEUE_TYPE_SINGLE, NULL, NULL, UINT32_MAX, UINT32_MAX, &queue);
  ASSERT_EQ(err, HSA_STATUS_SUCCESS);

  if (deadline != queue_soak_deadline_t{}) {
    uint64_t actual_seed = ResolveSeed(seed());
    std::mt19937_64 rng(actual_seed);
    std::uniform_int_distribution<int> ordering_dist(SCACQ_SCREL, SCRELEASE);

    if (verbosity() > 0) {
      std::cout << "  Soak mode: seed=" << actual_seed << std::endl;
    }

    while (std::chrono::steady_clock::now() < deadline) {
      int ordering = ordering_dist(rng);
      soak_control_t soak;
      write_index_add_atomic_data_t thread_data[kNumThreadsForAdd];

      rocrtst::test_group* tg = rocrtst::TestGroupCreate(kNumThreadsForAdd);
      for (uint32_t kk = 0; kk < kNumThreadsForAdd; kk++) {
        thread_data[kk].queue = queue;
        thread_data[kk].memory_ordering_type = ordering;
        thread_data[kk].soak = &soak;
        thread_data[kk].ops_count = 0;
        rocrtst::TestGroupAdd(tg, &thread_proc_write_index_add_atomic,
                              &thread_data[kk], 1);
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

      // Verify: write_index must equal sum of all threads' add counts.
      // A lost or duplicated atomic add would cause a mismatch.
      uint64_t expected = 0;
      for (uint32_t kk = 0; kk < kNumThreadsForAdd; kk++) {
        expected += thread_data[kk].ops_count;
      }
      uint64_t actual = hsa_queue_load_write_index_relaxed(queue);
      EXPECT_EQ(actual, expected)
          << "Atomic add count mismatch: lost or duplicated adds detected";

      hsa_queue_store_write_index_screlease(queue, 0);
    }

    if (verbosity() > 0) {
      std::cout << "  Soak completed" << std::endl;
    }
  } else {
    int memory_ordering_type;
    for (memory_ordering_type = SCACQ_SCREL; memory_ordering_type < MEM_ORDERING_END; ++memory_ordering_type) {
      write_index_add_atomic_data_t thread_data;
      thread_data.queue = queue;
      thread_data.memory_ordering_type = memory_ordering_type;
      thread_data.soak = nullptr;

      rocrtst::test_group* tg_concurrent = rocrtst::TestGroupCreate(kNumThreadsForAdd);

      for (uint32_t kk = 0; kk < kNumThreadsForAdd; kk++) {
        rocrtst::TestGroupAdd(tg_concurrent, &thread_proc_write_index_add_atomic, &thread_data, 1);
      }

      rocrtst::TestGroupThreadCreate(tg_concurrent);
      rocrtst::TestGroupStart(tg_concurrent);
      rocrtst::TestGroupWait(tg_concurrent);
      rocrtst::TestGroupExit(tg_concurrent);
      rocrtst::TestGroupDestroy(tg_concurrent);

      uint64_t write_index = hsa_queue_load_write_index_relaxed(queue);
      uint64_t expected = (uint64_t)(kNumOfAddAtomic * kNumThreadsForAdd);
      ASSERT_EQ(write_index, expected);

      hsa_queue_store_write_index_screlease(queue, 0);
    }
  }

  err = hsa_queue_destroy(queue);
  ASSERT_EQ(err, HSA_STATUS_SUCCESS);
}




void QueueWriteIndexConcurrentTest::QueueCasWriteIndexAtomic(hsa_agent_t cpuAgent, hsa_agent_t gpuAgent,
                                                             queue_soak_deadline_t deadline) {
  hsa_status_t err;

  uint32_t features = 0;
  err = hsa_agent_get_info(gpuAgent, HSA_AGENT_INFO_FEATURE, &features);
  ASSERT_EQ(err, HSA_STATUS_SUCCESS);
  if (0 == (features & HSA_AGENT_FEATURE_KERNEL_DISPATCH)) {
    return;
  }

  uint32_t queue_size;
  err = hsa_agent_get_info(gpuAgent, HSA_AGENT_INFO_QUEUE_MAX_SIZE, &queue_size);
  ASSERT_EQ(err, HSA_STATUS_SUCCESS);

  hsa_queue_t* queue;
  err = hsa_queue_create(gpuAgent, queue_size, HSA_QUEUE_TYPE_SINGLE, NULL, NULL, UINT32_MAX, UINT32_MAX, &queue);
  ASSERT_EQ(err, HSA_STATUS_SUCCESS);

  if (deadline != queue_soak_deadline_t{}) {
    uint64_t actual_seed = ResolveSeed(seed());
    std::mt19937_64 rng(actual_seed);
    std::uniform_int_distribution<int> ordering_dist(SCACQ_SCREL, SCRELEASE);

    if (verbosity() > 0) {
      std::cout << "  Soak mode: seed=" << actual_seed << std::endl;
    }

    while (std::chrono::steady_clock::now() < deadline) {
      int ordering = ordering_dist(rng);
      soak_control_t soak;
      write_index_cas_thread_data_t thread_data[kNumThreadsForCas];

      rocrtst::test_group* tg = rocrtst::TestGroupCreate(kNumThreadsForCas);

      for (uint32_t kk = 0; kk < kNumThreadsForCas; ++kk) {
        thread_data[kk].queue = queue;
        thread_data[kk].thread_index = kk;
        thread_data[kk].num_threads = kNumThreadsForCas;
        thread_data[kk].memory_ordering_type = ordering;
        thread_data[kk].termination_value = kNumOfCasAtomic;
        thread_data[kk].soak = &soak;
        thread_data[kk].ops_count = 0;
        rocrtst::TestGroupAdd(tg, &thread_proc_write_index_cas_atomic, thread_data + kk, 1);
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

      // Verify: write_index must equal sum of successful CAS operations.
      // A torn or lost CAS would cause a mismatch.
      uint64_t expected = 0;
      for (uint32_t kk = 0; kk < kNumThreadsForCas; ++kk) {
        expected += thread_data[kk].ops_count;
      }
      uint64_t actual = hsa_queue_load_write_index_relaxed(queue);
      EXPECT_EQ(actual, expected)
          << "CAS count mismatch: lost or duplicated CAS detected";

      hsa_queue_store_write_index_screlease(queue, 0);
    }

    if (verbosity() > 0) {
      std::cout << "  Soak completed" << std::endl;
    }
  } else {
    int memory_ordering_type;
    for (memory_ordering_type = SCACQ_SCREL; memory_ordering_type < MEM_ORDERING_END; ++memory_ordering_type) {
      write_index_cas_thread_data_t thread_data[kNumThreadsForCas];

      rocrtst::test_group* tg_concurrent = rocrtst::TestGroupCreate(kNumThreadsForCas);

      for (uint32_t kk = 0; kk < kNumThreadsForCas; ++kk) {
        thread_data[kk].queue = queue;
        thread_data[kk].thread_index = kk;
        thread_data[kk].num_threads = kNumThreadsForCas;
        thread_data[kk].memory_ordering_type = memory_ordering_type;
        thread_data[kk].termination_value = kNumOfCasAtomic;
        thread_data[kk].soak = nullptr;
        rocrtst::TestGroupAdd(tg_concurrent, &thread_proc_write_index_cas_atomic, thread_data + kk, 1);
      }

      rocrtst::TestGroupThreadCreate(tg_concurrent);
      rocrtst::TestGroupStart(tg_concurrent);
      rocrtst::TestGroupWait(tg_concurrent);
      rocrtst::TestGroupExit(tg_concurrent);
      rocrtst::TestGroupDestroy(tg_concurrent);

      uint64_t write_index = hsa_queue_load_write_index_relaxed(queue);
      uint64_t expected = (uint64_t)(kNumOfCasAtomic);
      ASSERT_EQ(write_index, expected);

      hsa_queue_store_write_index_screlease(queue, 0);
    }
  }

  err = hsa_queue_destroy(queue);
  ASSERT_EQ(err, HSA_STATUS_SUCCESS);
}


void QueueWriteIndexConcurrentTest::QueueLoadStoreWriteIndexAtomic(hsa_agent_t cpuAgent, hsa_agent_t gpuAgent,
                                                                   queue_soak_deadline_t deadline) {
  hsa_status_t err;

  uint32_t features = 0;
  err = hsa_agent_get_info(gpuAgent, HSA_AGENT_INFO_FEATURE, &features);
  ASSERT_EQ(err, HSA_STATUS_SUCCESS);
  if (0 == (features & HSA_AGENT_FEATURE_KERNEL_DISPATCH)) {
    return;
  }

  uint32_t queue_size;
  err = hsa_agent_get_info(gpuAgent, HSA_AGENT_INFO_QUEUE_MAX_SIZE, &queue_size);
  ASSERT_EQ(err, HSA_STATUS_SUCCESS);

  hsa_queue_t* queue;
  err = hsa_queue_create(gpuAgent, queue_size, HSA_QUEUE_TYPE_SINGLE, NULL, NULL, UINT32_MAX, UINT32_MAX, &queue);
  ASSERT_EQ(err, HSA_STATUS_SUCCESS);

  kStoreValue = UINT64_MAX;

  if (deadline != queue_soak_deadline_t{}) {
    uint64_t actual_seed = ResolveSeed(seed());
    std::mt19937_64 rng(actual_seed);
    std::uniform_int_distribution<int> ordering_dist(RELAXED, SCRELEASE);

    if (verbosity() > 0) {
      std::cout << "  Soak mode: seed=" << actual_seed << std::endl;
    }

    while (std::chrono::steady_clock::now() < deadline) {
      int ordering = ordering_dist(rng);
      soak_control_t soak;
      write_index_load_atomic_thread_data_t  load_thread_data[2];
      write_index_store_atomic_thread_data_t store_thread_data[2];

      for (int i = 0; i < 2; i++) {
        load_thread_data[i].queue = queue;
        load_thread_data[i].num_iterations = kNumOfLoadStoreAtomic;
        load_thread_data[i].memory_ordering_type = ordering;
        load_thread_data[i].soak = &soak;
      }
      store_thread_data[0].queue = queue;
      store_thread_data[0].kStoreValue = 0;
      store_thread_data[0].num_iterations = kNumOfLoadStoreAtomic;
      store_thread_data[0].memory_ordering_type = ordering;
      store_thread_data[0].soak = &soak;
      store_thread_data[1].queue = queue;
      store_thread_data[1].kStoreValue = kStoreValue;
      store_thread_data[1].num_iterations = kNumOfLoadStoreAtomic;
      store_thread_data[1].memory_ordering_type = ordering;
      store_thread_data[1].soak = &soak;

      rocrtst::test_group* tg = rocrtst::TestGroupCreate(4);
      rocrtst::TestGroupAdd(tg, &thread_proc_write_index_load_atomic, load_thread_data, 1);
      rocrtst::TestGroupAdd(tg, &thread_proc_write_index_load_atomic, load_thread_data + 1, 1);
      rocrtst::TestGroupAdd(tg, &thread_proc_write_index_store_atomic, store_thread_data, 1);
      rocrtst::TestGroupAdd(tg, &thread_proc_write_index_store_atomic, store_thread_data + 1, 1);

      rocrtst::TestGroupThreadCreate(tg);
      rocrtst::TestGroupStart(tg);

      auto round_end = std::chrono::steady_clock::now() + std::chrono::seconds(5);
      if (round_end > deadline) round_end = deadline;
      std::this_thread::sleep_until(round_end);
      soak.stop.store(true, std::memory_order_relaxed);

      rocrtst::TestGroupWait(tg);
      rocrtst::TestGroupExit(tg);
      rocrtst::TestGroupDestroy(tg);
    }

    if (verbosity() > 0) {
      std::cout << "  Soak completed" << std::endl;
    }
  } else {
    for (int memory_ordering_type = RELAXED;
         memory_ordering_type < MEM_ORDERING_END;
         ++memory_ordering_type) {
      write_index_load_atomic_thread_data_t  load_thread_data[2];
      write_index_store_atomic_thread_data_t store_thread_data[2];

      for (int i = 0; i < 2; i++) {
        load_thread_data[i].queue = queue;
        load_thread_data[i].num_iterations = kNumOfLoadStoreAtomic;
        load_thread_data[i].memory_ordering_type = memory_ordering_type;
        load_thread_data[i].soak = nullptr;
      }
      store_thread_data[0].queue = queue;
      store_thread_data[0].kStoreValue = 0;
      store_thread_data[0].num_iterations = kNumOfLoadStoreAtomic;
      store_thread_data[0].memory_ordering_type = memory_ordering_type;
      store_thread_data[0].soak = nullptr;
      store_thread_data[1].queue = queue;
      store_thread_data[1].kStoreValue = kStoreValue;
      store_thread_data[1].num_iterations = kNumOfLoadStoreAtomic;
      store_thread_data[1].memory_ordering_type = memory_ordering_type;
      store_thread_data[1].soak = nullptr;

      rocrtst::test_group* tg = rocrtst::TestGroupCreate(4);
      rocrtst::TestGroupAdd(tg, &thread_proc_write_index_load_atomic, load_thread_data, 1);
      rocrtst::TestGroupAdd(tg, &thread_proc_write_index_load_atomic, load_thread_data + 1, 1);
      rocrtst::TestGroupAdd(tg, &thread_proc_write_index_store_atomic, store_thread_data, 1);
      rocrtst::TestGroupAdd(tg, &thread_proc_write_index_store_atomic, store_thread_data + 1, 1);

      rocrtst::TestGroupThreadCreate(tg);
      rocrtst::TestGroupStart(tg);
      rocrtst::TestGroupWait(tg);
      rocrtst::TestGroupExit(tg);
      rocrtst::TestGroupDestroy(tg);
    }
  }

  err = hsa_queue_destroy(queue);
  ASSERT_EQ(err, HSA_STATUS_SUCCESS);
}


void QueueWriteIndexConcurrentTest::QueueAddWriteIndexAtomic(void) {
  hsa_status_t err;

  if (verbosity() > 0) {
    PrintDebugSubtestHeader("QueueAddWriteIndexAtomic");
  }

  std::vector<hsa_agent_t> cpus;
  err = hsa_iterate_agents(rocrtst::IterateCPUAgents, &cpus);
  ASSERT_EQ(err, HSA_STATUS_SUCCESS);

  std::vector<hsa_agent_t> gpus;
  err = hsa_iterate_agents(rocrtst::IterateGPUAgents, &gpus);
  ASSERT_EQ(err, HSA_STATUS_SUCCESS);

  // Divide the soak budget evenly across GPUs.
  uint32_t per_gpu_seconds = (duration_seconds() > 0 && !gpus.empty())
      ? std::max(1u, duration_seconds() / (uint32_t)gpus.size()) : 0;

  for (unsigned int i = 0 ; i< gpus.size(); ++i) {
    queue_soak_deadline_t deadline = (per_gpu_seconds > 0)
        ? std::chrono::steady_clock::now() + std::chrono::seconds(per_gpu_seconds)
        : queue_soak_deadline_t{};
    QueueAddWriteIndexAtomic(cpus[0], gpus[i], deadline);
  }

  if (verbosity() > 0) {
    std::cout << "subtest Passed" << std::endl;
    std::cout << kSubTestSeparator << std::endl;
  }
}

void QueueWriteIndexConcurrentTest::QueueCasWriteIndexAtomic(void) {
  hsa_status_t err;

  if (verbosity() > 0) {
    PrintDebugSubtestHeader("QueueCasWriteIndexAtomic");
  }

  std::vector<hsa_agent_t> cpus;
  err = hsa_iterate_agents(rocrtst::IterateCPUAgents, &cpus);
  ASSERT_EQ(err, HSA_STATUS_SUCCESS);

  std::vector<hsa_agent_t> gpus;
  err = hsa_iterate_agents(rocrtst::IterateGPUAgents, &gpus);
  ASSERT_EQ(err, HSA_STATUS_SUCCESS);

  uint32_t per_gpu_seconds = (duration_seconds() > 0 && !gpus.empty())
      ? std::max(1u, duration_seconds() / (uint32_t)gpus.size()) : 0;

  for (unsigned int i = 0 ; i< gpus.size(); ++i) {
    queue_soak_deadline_t deadline = (per_gpu_seconds > 0)
        ? std::chrono::steady_clock::now() + std::chrono::seconds(per_gpu_seconds)
        : queue_soak_deadline_t{};
    QueueCasWriteIndexAtomic(cpus[0], gpus[i], deadline);
  }

  if (verbosity() > 0) {
    std::cout << "subtest Passed" << std::endl;
    std::cout << kSubTestSeparator << std::endl;
  }
}

void QueueWriteIndexConcurrentTest::QueueLoadStoreWriteIndexAtomic(void) {
  hsa_status_t err;

  if (verbosity() > 0) {
    PrintDebugSubtestHeader("QueueLoadStoreWriteIndexAtomic");
  }

  std::vector<hsa_agent_t> cpus;
  err = hsa_iterate_agents(rocrtst::IterateCPUAgents, &cpus);
  ASSERT_EQ(err, HSA_STATUS_SUCCESS);

  std::vector<hsa_agent_t> gpus;
  err = hsa_iterate_agents(rocrtst::IterateGPUAgents, &gpus);
  ASSERT_EQ(err, HSA_STATUS_SUCCESS);

  uint32_t per_gpu_seconds = (duration_seconds() > 0 && !gpus.empty())
      ? std::max(1u, duration_seconds() / (uint32_t)gpus.size()) : 0;

  for (unsigned int i = 0 ; i< gpus.size(); ++i) {
    queue_soak_deadline_t deadline = (per_gpu_seconds > 0)
        ? std::chrono::steady_clock::now() + std::chrono::seconds(per_gpu_seconds)
        : queue_soak_deadline_t{};
    QueueLoadStoreWriteIndexAtomic(cpus[0], gpus[i], deadline);
  }

  if (verbosity() > 0) {
    std::cout << "subtest Passed" << std::endl;
    std::cout << kSubTestSeparator << std::endl;
  }
}

