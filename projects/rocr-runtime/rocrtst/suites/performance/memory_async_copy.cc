/*
 * =============================================================================
 *   ROC Runtime Conformance Release License
 * =============================================================================
 * The University of Illinois/NCSA
 * Open Source License (NCSA)
 *
 * Copyright (c) 2017, Advanced Micro Devices, Inc.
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
#include <unistd.h>
#include <pthread.h>

#include <cstdio>
#include <vector>
#include <algorithm>
#include <atomic>

#include "common/base_rocr.h"
#include "suites/test_common/test_base.h"
#include "hsa/hsa.h"
#include "hsa/hsa_ext_amd.h"
#include "suites/performance/memory_async_copy.h"
#include "common/base_rocr_utils.h"
#include "common/helper_funcs.h"
#include "gtest/gtest.h"

#define RET_IF_HSA_ERR(err)                                                                        \
  {                                                                                                \
    if ((err) != HSA_STATUS_SUCCESS) {                                                             \
      const char* msg = 0;                                                                         \
      hsa_status_string(err, &msg);                                                                \
      EXPECT_EQ(HSA_STATUS_SUCCESS, err) << msg;                                                   \
      return (err);                                                                                \
    }                                                                                              \
  }

/* PCIE BDF ID: 0xC81407 is specific to DTIF platform */
static const uint32_t kDtifBdfId = 0xC81407;

std::vector<MemoryAsyncCopy::Granularity> MemoryAsyncCopy::initGranularities() {
  if (rocrtst::isEmuModeEnabled()) {
    return {{"1k", 1024},
            {"4K", 4 * 1024},
            {"8K", 8 * 1024},
            {"128K", 128 * 1024},
            {"1M", 1024 * 1024}};
  } else {
    return {{"1k", 1024},
            {"2K", 2 * 1024},
            {"4K", 4 * 1024},
            {"8K", 8 * 1024},
            {"16K", 16 * 1024},
            {"32K", 32 * 1024},
            {"64K", 64 * 1024},
            {"128K", 128 * 1024},
            {"256K", 256 * 1024},
            {"512K", 512 * 1024},
            {"1M", 1024 * 1024},
            {"2M", 2048 * 1024},
            {"4M", 4096 * 1024},
            {"8M", 8 * 1024 * 1024},
            {"16M", 16 * 1024 * 1024},
            {"32M", 32 * 1024 * 1024},
            {"64M", 64 * 1024 * 1024},
            {"128M", 128 * 1024 * 1024},
            {"256M", 256 * 1024 * 1024},
            {"512M", 512 * 1024 * 1024},
            // Some asics cap one linear-copy packet at 0x3fffffff. "1G-1"
            // is that size and fits the results-table column.
            {"1G-1", (1ull << 30) - 1},
            // One largest-size packet plus another packet.
            {"1G", 1024ull * 1024ull * 1024ull},
            {"2G", 2ull * 1024ull * 1024ull * 1024ull}};
  }
}

const std::vector<MemoryAsyncCopy::Granularity> MemoryAsyncCopy::Granularities = MemoryAsyncCopy::initGranularities();
const size_t MemoryAsyncCopy::kMaxCopySize = MemoryAsyncCopy::Granularities.back().Size;

MemoryAsyncCopy::MemoryAsyncCopy(void) : TestBase() {
  cpu_agent_.handle = 0;  // Ignore any previous initialization
  gpu_local_agent1_.handle = 0;
  gpu_local_agent2_.handle = 0;
  gpu_remote_agent_.handle = 0;
  cpu_numa_node_id_ = kUnknownNumaNode;
  agent_index_ = 0;
  pool_index_ = 0;
  tran_.clear();
  agent_info()->clear();
  pool_info()->clear();
  node_info()->clear();
  verified_ = true;
  do_p2p_ = true;
  src_pool_id_ = -1;
  dst_pool_id_ = -1;
  set_num_iteration(10);  // Default value
  set_title("Asynchronous Memory Copy Bandwidth");
  set_description("This test measures bandwidth to/from Host from/to GPU "
      "and Peer to Peer using hsa_amd_memory_async_copy() to copy buffers "
      "of various length from memory pool to another.");
}

MemoryAsyncCopy::~MemoryAsyncCopy(void) {
  for (PoolInfo *p : pool_info_) {
    delete p;
  }

  for (AgentInfo *a : agent_info_) {
    delete a;
  }
}

void MemoryAsyncCopy::SetUp(void) {
  TestBase::SetUp();
  if (test_skipped_) return;

  FindTopology();

  if (verbosity() >= VERBOSE_STANDARD) {
    PrintTopology();
  }
  ConstructTransactionList();
  return;
}

void MemoryAsyncCopy::Run(void) {
  TestBase::Run();

  if (skip_benchmark_run_) {
    return;
  }

  for (Transaction t : tran_) {
    this->RunBenchmarkWithVerification(&t);
  }
}

void MemoryAsyncCopy::FindSystemPool(void) {
  hsa_status_t err;

  //  err = hsa_iterate_agents(rocrtst::FindCPUDevice, &cpu_agent_);
  //  ASSERT_EQ(HSA_STATUS_INFO_BREAK, err);

  err = hsa_amd_agent_iterate_memory_pools(cpu_agent_, rocrtst::FindGlobalPool,
        &sys_pool_);
  ASSERT_EQ(HSA_STATUS_INFO_BREAK, err);
}

hsa_status_t AcquireAccess(hsa_agent_t agent,
                                    hsa_amd_memory_pool_t pool, void* ptr) {
  hsa_status_t err;

  hsa_amd_memory_pool_access_t access;
  err = hsa_amd_agent_memory_pool_get_info(agent, pool,
                              HSA_AMD_AGENT_MEMORY_POOL_INFO_ACCESS, &access);

  RET_IF_HSA_ERR(err);

  if (access == HSA_AMD_MEMORY_POOL_ACCESS_NEVER_ALLOWED) {
    return HSA_STATUS_ERROR;
  }

  if (access == HSA_AMD_MEMORY_POOL_ACCESS_DISALLOWED_BY_DEFAULT) {
    err = hsa_amd_agents_allow_access(1, &agent, NULL, ptr);
    RET_IF_HSA_ERR(err);
  }

  return err;
}

// Provided a destination pointer, pool and agent, and a source ptr, pool,
// and agent, get access for one of the 2 agents to the other agent's pool.
// Return the selected agent. This function will first attempt to gain access
// for the first agent to the second pool. If that succeeds, it will return a
// pointer to the first agent. Otherwise, the function will attempt to again
// access to the first pool by the second agent. If that succeeds a pointer to
// the second agent will be returned. If it fails, nullptr will be returned.
// We prefer to use GPU agents over CPU agents to avoid poor copy performance
// due to reading of uncached device memory by CPU.
hsa_agent_t *
MemoryAsyncCopy::AcquireAsyncCopyAccess(
         void *dst_ptr, hsa_amd_memory_pool_t dst_pool, hsa_agent_t *dst_ag,
         void *src_ptr, hsa_amd_memory_pool_t src_pool, hsa_agent_t *src_ag) {
  hsa_status_t err;
  bool can_use_src_agent = false;
  hsa_device_type_t type = HSA_DEVICE_TYPE_CPU;

  err = AcquireAccess(*src_ag, dst_pool, dst_ptr);
  if (err == HSA_STATUS_SUCCESS) {
    can_use_src_agent = true;

    if (hsa_agent_get_info(*src_ag, HSA_AGENT_INFO_DEVICE, &type) != HSA_STATUS_SUCCESS)
      return NULL;

    // We prefer GPU agents over CPU agents, so if this is not a GPU agent,
    // try using the destination agent
    if (type == HSA_DEVICE_TYPE_GPU) return src_ag;
  }

  err = AcquireAccess(*dst_ag, src_pool, src_ptr);
  if (err == HSA_STATUS_SUCCESS) return dst_ag;

  if (can_use_src_agent) return src_ag;
  return NULL;
}

void MemoryAsyncCopy::PrintTransactionType(Transaction *t) {
  if (verbosity() >= VERBOSE_STANDARD) {
    printf("Executing Copy Path: From Pool %d To Pool %d ", t->src, t->dst);
    switch (t->type) {
      case H2D:
        printf("(Host-To-Device)\n");
        break;

      case D2H:
        printf("(Device-To-Host)\n");
        break;

      case P2P:
        printf("(Peer-To-Peer)\n");
        break;

      case H2DRemote:
        printf("(Host To Remote Device)\n");
        break;

      case D2HRemote:
        printf("(Remote Device To Host)\n");
        break;

      case P2PRemote:
        printf("(Peer To Remote Peer)\n");
        break;

      default:
        printf("**Unexpected path**\n");
        return;
    }
  }
}

hsa_status_t MemoryAsyncCopy::BenchmarkAllocLimit(const Transaction* t,
                                                  size_t* size) const {
  // Pools at or below 512 MiB report a usable size through MEMORY_AVAIL.
  constexpr size_t kSmallGpuAlloc = 536870912;

  hsa_amd_memory_pool_t src_pool = pool_info_[t->src]->pool_;
  hsa_amd_memory_pool_t dst_pool = pool_info_[t->dst]->pool_;
  hsa_agent_t src_agent = pool_info_[t->src]->owner_agent_info()->agent();
  hsa_agent_t dst_agent = pool_info_[t->dst]->owner_agent_info()->agent();

  size_t src_alloc_size = 0;
  size_t dst_alloc_size = 0;
  hsa_device_type_t src_type;
  hsa_device_type_t dst_type;

  hsa_status_t err = hsa_amd_memory_pool_get_info(
      src_pool, HSA_AMD_MEMORY_POOL_INFO_ALLOC_MAX_SIZE, &src_alloc_size);
  if (err != HSA_STATUS_SUCCESS) return err;
  err = hsa_agent_get_info(src_agent, HSA_AGENT_INFO_DEVICE, &src_type);
  if (err != HSA_STATUS_SUCCESS) return err;
  if (src_alloc_size <= kSmallGpuAlloc && src_type == HSA_DEVICE_TYPE_GPU) {
    err = hsa_agent_get_info(src_agent,
                             (hsa_agent_info_t)HSA_AMD_AGENT_INFO_MEMORY_AVAIL,
                             &src_alloc_size);
    if (err != HSA_STATUS_SUCCESS) return err;
  }

  err = hsa_amd_memory_pool_get_info(
      dst_pool, HSA_AMD_MEMORY_POOL_INFO_ALLOC_MAX_SIZE, &dst_alloc_size);
  if (err != HSA_STATUS_SUCCESS) return err;
  err = hsa_agent_get_info(dst_agent, HSA_AGENT_INFO_DEVICE, &dst_type);
  if (err != HSA_STATUS_SUCCESS) return err;
  if (dst_alloc_size <= kSmallGpuAlloc && dst_type == HSA_DEVICE_TYPE_GPU) {
    err = hsa_agent_get_info(dst_agent,
                             (hsa_agent_info_t)HSA_AMD_AGENT_INFO_MEMORY_AVAIL,
                             &dst_alloc_size);
    if (err != HSA_STATUS_SUCCESS) return err;
  }

  const size_t max_alloc_size =
      (src_alloc_size < dst_alloc_size) ? src_alloc_size : dst_alloc_size;
  const size_t max_trans_size = t->max_size * 1024;
  size_t limit =
      (dst_alloc_size <= kSmallGpuAlloc && dst_type == HSA_DEVICE_TYPE_GPU)
          ? std::min(max_alloc_size / 3, max_trans_size)
          : std::min(max_alloc_size / 2, max_trans_size);

  // ALLOC_MAX_SIZE on the system pool is a per-request ceiling: one allocate
  // larger than it fails, and outstanding allocations are not subtracted.
  // This transaction still owns every host buffer together, so divide by
  // that count (two staging buffers, plus the CPU-pool buffer on H2D/D2H).
  size_t sys_alloc_size = 0;
  err = hsa_amd_memory_pool_get_info(
      sys_pool_, HSA_AMD_MEMORY_POOL_INFO_ALLOC_MAX_SIZE, &sys_alloc_size);
  if (err != HSA_STATUS_SUCCESS) return err;
  size_t host_buffers = 2;
  if (src_type == HSA_DEVICE_TYPE_CPU) ++host_buffers;
  if (dst_type == HSA_DEVICE_TYPE_CPU) ++host_buffers;
  *size = std::min(limit, sys_alloc_size / host_buffers);
  return HSA_STATUS_SUCCESS;
}

void MemoryAsyncCopy::RunBenchmarkWithVerification(Transaction *t) {
  hsa_status_t err;
  void* ptr_src = nullptr;
  void* ptr_dst = nullptr;
  size_t size = 0;

  hsa_amd_memory_pool_t src_pool =  pool_info_[t->src]->pool_;
  hsa_agent_t dst_agent = pool_info_[t->dst]->owner_agent_info()->agent();
  hsa_amd_memory_pool_t dst_pool = pool_info_[t->dst]->pool_;
  hsa_agent_t src_agent = pool_info_[t->src]->owner_agent_info()->agent();

  PrintTransactionType(t);

  err = BenchmarkAllocLimit(t, &size);
  ASSERT_EQ(err, HSA_STATUS_SUCCESS);
  if (size == 0) {
    std::cout << "Skipping: host pool cannot hold this copy." << std::endl;
    return;
  }

  const bool src_is_cpu =
      pool_info_[t->src]->owner_agent_info()->device_type() == HSA_DEVICE_TYPE_CPU;
  const bool dst_is_cpu =
      pool_info_[t->dst]->owner_agent_info()->device_type() == HSA_DEVICE_TYPE_CPU;

  void* allocated = nullptr;
  err = hsa_amd_memory_pool_allocate(src_pool, size, 0, &allocated);
  if (src_is_cpu && HostPoolShort(err)) {
    std::cout << "Skipping: host pool cannot allocate " << size
              << " bytes." << std::endl;
    return;
  }
  ASSERT_EQ(HSA_STATUS_SUCCESS, err);
  ptr_src = allocated;

  allocated = nullptr;
  err = hsa_amd_memory_pool_allocate(dst_pool, size, 0, &allocated);
  if (dst_is_cpu && HostPoolShort(err)) {
    std::cout << "Skipping: host pool cannot allocate " << size
              << " bytes." << std::endl;
    ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_amd_memory_pool_free(ptr_src));
    return;
  }
  ASSERT_EQ(HSA_STATUS_SUCCESS, err);
  ptr_dst = allocated;

  // rocrtst::CommonCleanUp data
  void* host_ptr_src = nullptr;
  void* host_ptr_dst = nullptr;
  allocated = nullptr;
  err = hsa_amd_memory_pool_allocate(sys_pool_, size, 0, &allocated);
  if (HostPoolShort(err)) {
    std::cout << "Skipping: host pool cannot allocate " << size
              << " bytes." << std::endl;
    ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_amd_memory_pool_free(ptr_src));
    ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_amd_memory_pool_free(ptr_dst));
    return;
  }
  ASSERT_EQ(HSA_STATUS_SUCCESS, err);
  host_ptr_src = allocated;

  allocated = nullptr;
  err = hsa_amd_memory_pool_allocate(sys_pool_, size, 0, &allocated);
  if (HostPoolShort(err)) {
    std::cout << "Skipping: host pool cannot allocate " << size
              << " bytes." << std::endl;
    ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_amd_memory_pool_free(ptr_src));
    ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_amd_memory_pool_free(ptr_dst));
    ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_amd_memory_pool_free(host_ptr_src));
    return;
  }
  ASSERT_EQ(HSA_STATUS_SUCCESS, err);
  host_ptr_dst = allocated;

  err = hsa_amd_memory_fill(host_ptr_src, 1, size/sizeof(uint32_t));
  ASSERT_EQ(HSA_STATUS_SUCCESS, err);

  err = hsa_amd_memory_fill(host_ptr_dst, 0, size/sizeof(uint32_t));
  ASSERT_EQ(HSA_STATUS_SUCCESS, err);

  hsa_signal_t s;
  err = hsa_signal_create(1, 0, NULL, &s);
  ASSERT_EQ(HSA_STATUS_SUCCESS, err);


  // Deallocate resources...
  MAKE_SCOPE_GUARD([&]() {
    err = hsa_amd_memory_pool_free(ptr_src);
    ASSERT_EQ(HSA_STATUS_SUCCESS, err);
    err = hsa_amd_memory_pool_free(ptr_dst);
    ASSERT_EQ(HSA_STATUS_SUCCESS, err);

    err = hsa_amd_memory_pool_free(host_ptr_src);
    ASSERT_EQ(HSA_STATUS_SUCCESS, err);
    err = hsa_amd_memory_pool_free(host_ptr_dst);
    ASSERT_EQ(HSA_STATUS_SUCCESS, err);

    err = hsa_signal_destroy(s);
    ASSERT_EQ(HSA_STATUS_SUCCESS, err);
  });

  // **** First copy from the system buffer source to the test source pool
  // Acquire the appropriate access; prefer GPU agent over CPU where there
  // is a choice.
  hsa_agent_t *cpy_ag = nullptr;
  cpy_ag = AcquireAsyncCopyAccess(ptr_src, src_pool, &src_agent, host_ptr_src,
                                                     sys_pool_, &cpu_agent_);
  if (cpy_ag == nullptr) {
    std::cout << "Agents " << t->src << " and " << t->dst <<
                              "cannot access each other's pool." << std::endl;
    std::cout << "Skipping..." << std::endl;
    return;
  }

  err = hsa_amd_memory_async_copy(ptr_src, src_agent, host_ptr_src, cpu_agent_,
                                                            size, 0, NULL, s);
  ASSERT_EQ(HSA_STATUS_SUCCESS, err);

  while (hsa_signal_wait_scacquire(s, HSA_SIGNAL_CONDITION_LT, 1, uint64_t(-1),
                                   HSA_WAIT_STATE_ACTIVE))
  {}

  int iterations = RealIterationNum();

  // **** Next, copy from the test source pool to the test destination pool
  // Prefer a gpu agent to a cpu agent

  cpy_ag = AcquireAsyncCopyAccess(ptr_dst, dst_pool, &dst_agent, ptr_src,
                                                        src_pool, &src_agent);
  if (cpy_ag == nullptr) {
    std::cout << "Owner agents for pools" << t->src << " and " <<
                   t->dst << " cannot access each other's pool." << std::endl;
    std::cout << "Skipping..." << std::endl;
    return;
  }

  for (int i = 0; i < Granularities.size(); i++) {
    if (Granularities[i].Size > size) {
      printf("Skip test with block size %s\n", Granularities[i].Str);
      break;
    }
    printf("Start test with block size %s\n", Granularities[i].Str);

    std::vector<double> time;

    for (int it = 0; it < iterations; it++) {
      if (verbosity() >= VERBOSE_PROGRESS) {
        std::cout << ".";
        std::cout.flush();
      }

      hsa_signal_store_relaxed(t->signal, 1);

      rocrtst::PerfTimer copy_timer;
      int index = copy_timer.CreateTimer();

      copy_timer.StartTimer(index);
      err = hsa_amd_memory_async_copy(ptr_dst, dst_agent, ptr_src, src_agent,
                                                Granularities[i].Size, 0, NULL, t->signal);
      ASSERT_EQ(HSA_STATUS_SUCCESS, err);

      while (hsa_signal_wait_scacquire(t->signal, HSA_SIGNAL_CONDITION_LT, 1,
                                         uint64_t(-1), HSA_WAIT_STATE_ACTIVE))
      {}

      copy_timer.StopTimer(index);

      hsa_signal_store_relaxed(s, 1);

      err = AcquireAccess(dst_agent, sys_pool_,
                    host_ptr_dst);
      ASSERT_EQ(HSA_STATUS_SUCCESS, err);


      err = hsa_amd_memory_async_copy(host_ptr_dst, cpu_agent_, ptr_dst, dst_agent, Granularities[i].Size, 0,
                                      NULL, s);
      ASSERT_EQ(HSA_STATUS_SUCCESS, err);

      while (hsa_signal_wait_scacquire(s, HSA_SIGNAL_CONDITION_LT, 1,
                                       uint64_t(-1), HSA_WAIT_STATE_ACTIVE))
      {}

      err = AcquireAccess(cpu_agent_, sys_pool_, host_ptr_dst);
      ASSERT_EQ(HSA_STATUS_SUCCESS, err);

      if (memcmp(host_ptr_src, host_ptr_dst, Granularities[i].Size)) {
        verified_ = false;
      }
      // Push the result back to vector time

      time.push_back(copy_timer.ReadTimer(index));
    }

    if (verbosity() >= VERBOSE_PROGRESS) {
      std::cout << std::endl;
    }

    // Get Min copy time
    t->min_time->push_back(*std::min_element(time.begin(), time.end()));
    // Get mean copy time and store to the array
    t->benchmark_copy_time->push_back(GetMeanTime(&time));
  }
}

size_t MemoryAsyncCopy::RealIterationNum(void) {
  return num_iteration() * 1.2 + 1;
}

double MemoryAsyncCopy::GetMeanTime(std::vector<double> *vec) {
  std::sort(vec->begin(), vec->end());

  vec->erase(vec->begin());
  vec->erase(vec->begin(), vec->begin() + num_iteration() * 0.1);
  vec->erase(vec->begin() + num_iteration(), vec->end());

  double mean = 0.0;
  int num = vec->size();

  for (int it = 0; it < num; it++) {
    mean += (*vec)[it];
  }

  mean /= num;
  return mean;
}

void MemoryAsyncCopy::DisplayResults(void) const {
  if (!rocrtst::CheckProfile(this)) {
    return;
  }

  TestBase::DisplayResults();
  hsa_status_t err;
  for (Transaction t : tran_) {
    // skip_benchmark_run_ means Run() never populated benchmark_copy_time,
    // so printing it here would read as "Skipped" rather than reflecting
    // that this test does not run the benchmark loop at all.
    if (!skip_benchmark_run_) {
      DisplayBenchmark(&t);
    }
    err = hsa_signal_destroy(t.signal);
    ASSERT_EQ(HSA_STATUS_SUCCESS, err);

    delete t.benchmark_copy_time;
    delete t.min_time;
  }

  return;
}

void MemoryAsyncCopy::DisplayBenchmark(Transaction *t) const {
  hsa_status_t err;
  size_t size = 0;

  err = BenchmarkAllocLimit(t, &size);
  ASSERT_EQ(err, HSA_STATUS_SUCCESS);

  printf("=========================== PATH: From Pool %d To Pool %d (",
                                                              t->src, t->dst);

  switch (t->type) {
    case H2D:
      printf("Host-To-Device) ===========================\n");
      break;

    case D2H:
      printf("Device-To-Host) ===========================\n");
      break;

    case P2P:
      printf("Peer-To-Peer) =============================\n");
      break;

    case P2PRemote:
      printf("(Peer-To-Remote-Peer) =====================\n");
      break;

    case H2DRemote:
      printf("(Host-To-Remote-Device) ===================\n");
      break;

    case D2HRemote:
      printf("(Device-To-Remote-Host) ===================\n");
      break;

    default:
      ASSERT_TRUE(false) << "Unexpected Transaction value:" << t->type <<
                                                                    std::endl;
  }

  if ((*t->benchmark_copy_time).size() == 0) {
    printf("Skipped...\n");
    return;
  }

  if (verified_) {
    std::cout << "Verification: Pass" << std::endl;
  } else {
    std::cout << "Verification: Fail" << std::endl;
    FAIL();
  }

  if (verbosity() < VERBOSE_STANDARD) {
    return;
  }

  printf("Data Size             Avg Time(us)         Avg BW(GB/s)"
      "          Min Time(us)          Peak BW(GB/s)\n");

  for (int i = 0; i < Granularities.size(); i++) {
    if (static_cast<size_t>(i) >= t->benchmark_copy_time->size() ||
        Granularities[i].Size > size) {
      printf("Notice: Data Size >= %s is skipped due to the allocation limit\n\n",
             Granularities[i].Str);
      break;
    }

    double band_width =
        static_cast<double>(Granularities[i].Size / (*(t->benchmark_copy_time))[i] / 1024 / 1024 / 1024);
    double peak_band_width =
        static_cast<double>(Granularities[i].Size / (*(t->min_time))[i] / 1024 / 1024 / 1024);
    printf("  %4s            %14lf        %14lf         %14lf         %14lf\n", Granularities[i].Str,
           (*(t->benchmark_copy_time))[i] * 1e6, band_width, (*(t->min_time))[i] * 1e6,
           peak_band_width);
  }

  return;
}

void MemoryAsyncCopy::Close() {
  TestBase::Close();
}

static hsa_status_t GetPoolInfo(hsa_amd_memory_pool_t pool, void* data) {
  hsa_status_t err;
  MemoryAsyncCopy* ptr = reinterpret_cast<MemoryAsyncCopy*>(data);
  // Query pool segment, only report global one
  hsa_amd_segment_t region_segment;
  err = hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_SEGMENT,
                                     &region_segment);
  RET_IF_HSA_ERR(err);

  if (region_segment != HSA_AMD_SEGMENT_GLOBAL) {
    return HSA_STATUS_SUCCESS;
  }

  // Check if the pool is alloc allowed, if not, discard this pool
  bool alloc_allowed = false;
  err = hsa_amd_memory_pool_get_info(pool,
              HSA_AMD_MEMORY_POOL_INFO_RUNTIME_ALLOC_ALLOWED, &alloc_allowed);
  RET_IF_HSA_ERR(err);

  if (alloc_allowed != true) {
    return HSA_STATUS_SUCCESS;
  }

  // Query the pool size
  size_t size = 0;
  err = hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_SIZE,
                                     &size);
  RET_IF_HSA_ERR(err);

  // Query the max allocable size
  size_t alloc_max_size = 0;
  err = hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_ALLOC_MAX_SIZE,
                                     &alloc_max_size);
  RET_IF_HSA_ERR(err);

  // Check if the pool is fine-grained or coarse-grained
  uint32_t global_flag = 0;
  err = hsa_amd_memory_pool_get_info(pool,
                        HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS, &global_flag);
  RET_IF_HSA_ERR(err);

  bool is_fine_grained = HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_FINE_GRAINED
                         & global_flag;

  int pool_i = ptr->pool_index();
  int ag_ind = ptr->agent_index();
  ptr->pool_info()->push_back(
    new PoolInfo(pool, pool_i, region_segment, is_fine_grained, size,
                                           alloc_max_size, ptr->agent_info()->back()));

  // Construct node_info and push back to agent_info_
  (*ptr->node_info())[ag_ind].pool.push_back(*ptr->pool_info()->back());
  ptr->set_pool_index(pool_i + 1);

  return HSA_STATUS_SUCCESS;
}

// Return the OS NUMA node that a PCI device is attached to, as reported by
// sysfs (/sys/bus/pci/devices/<domain:bus:device.function>/numa_node). Returns
// -1 when the affinity is unknown, matching the kernel convention on systems
// without NUMA information. This replaces the hwloc PCI-ancestor NUMA lookup.
static int ReadPciDeviceNumaNode(uint32_t domain, uint8_t bus, uint8_t device,
                                 uint8_t function) {
  char path[64];
  snprintf(path, sizeof(path),
           "/sys/bus/pci/devices/%04x:%02x:%02x.%x/numa_node",
           domain, bus, device, function);

  FILE* f = fopen(path, "r");
  if (f == nullptr) {
    return -1;
  }

  int node = -1;
  if (fscanf(f, "%d", &node) != 1) {
    node = -1;
  }
  fclose(f);
  return node;
}

static hsa_status_t GetGPUAgents(hsa_agent_t agent, void* data) {
  hsa_status_t err;
  MemoryAsyncCopy* ptr = reinterpret_cast<MemoryAsyncCopy*>(data);

  hsa_device_type_t device_type;
  err = hsa_agent_get_info(agent, HSA_AGENT_INFO_DEVICE, &device_type);
  RET_IF_HSA_ERR(err);

  if (device_type != HSA_DEVICE_TYPE_GPU) {
    return HSA_STATUS_SUCCESS;
  }

  uint32_t agent_bdf_id;
  err = hsa_agent_get_info(agent,
                (hsa_agent_info_t)HSA_AMD_AGENT_INFO_BDFID, &agent_bdf_id);
  RET_IF_HSA_ERR(err);

  uint8_t bus = (agent_bdf_id & (0xFF << 8)) >> 8;
  uint8_t device = (agent_bdf_id & (0x1F << 3)) >> 3;

  // The function part of the location_id hasn't been used yet
  // and may not contain a valid function number.
  uint8_t function = 0; //(agent_bdf_id & 0x07);

  if (ptr->verbosity() >  MemoryAsyncCopy::VERBOSE_STANDARD) {
    char name[64];
    err = hsa_agent_get_info(agent, HSA_AGENT_INFO_NAME, name);
    RET_IF_HSA_ERR(err);

    const char* name2 = (HSA_DEVICE_TYPE_GPU == device_type) ? "GPU" : "CPU";

    printf("The %s agent name located at PCIe Bus %x, Device %x, "
        "Function %x, is %s.\n",
        name2, bus, device, function, name);
  }

  bool is_dxg = false;
  int fd = open("/dev/dxg", O_RDWR);
  if (fd >= 0) {
    close(fd);
    is_dxg = true;
  }

  // Determine the GPU's OS NUMA node from the NUMA node its PCI device is
  // attached to. HSA_AGENT_INFO_NODE returns the KFD topology node id, which is
  // unique per agent, so a CPU and a GPU never share it and it cannot be used
  // to test locality. The GPU's PCI numa_node, compared against the CPU agent's
  // NUMA node below, is a real local-vs-remote test.
  uint32_t gpu_numa_node_id = MemoryAsyncCopy::kUnknownNumaNode;
  if ((agent_bdf_id != kDtifBdfId) && !is_dxg) {
    uint32_t pci_domain_id = 0;
    err = hsa_agent_get_info(agent,
                (hsa_agent_info_t)HSA_AMD_AGENT_INFO_DOMAIN, &pci_domain_id);
    RET_IF_HSA_ERR(err);

    int gpu_os_numa =
        ReadPciDeviceNumaNode(pci_domain_id, bus, device, function);
    if (gpu_os_numa >= 0) {
      gpu_numa_node_id = static_cast<uint32_t>(gpu_os_numa);
    }
  }

  if (gpu_numa_node_id != MemoryAsyncCopy::kUnknownNumaNode) {
    if (ptr->verbosity() >= MemoryAsyncCopy::VERBOSE_STANDARD) {
      printf("gpu numa node: %u\n", gpu_numa_node_id);
      printf("cpu numa node: %u\n", ptr->cpu_numa_node_id());
    }
    if (gpu_numa_node_id != ptr->cpu_numa_node_id()) {
      if (ptr->gpu_remote_agent().handle == 0) {
        ptr->set_gpu_remote_agent(agent);
      }

      if (ptr->gpu_local_agent1().handle != 0 &&
                                          ptr->gpu_local_agent2().handle != 0) {
        return HSA_STATUS_INFO_BREAK;
      } else {
        return HSA_STATUS_SUCCESS;
      }
    } else {
      if (ptr->gpu_local_agent1().handle == 0) {
        ptr->set_gpu_local_agent1(agent);
      } else if (ptr->gpu_local_agent2().handle == 0) {
        ptr->set_gpu_local_agent2(agent);
      }
      if (ptr->gpu_local_agent1().handle != 0 &&
                                     ptr->gpu_local_agent2().handle != 0 &&
          ptr->gpu_remote_agent().handle != 0) {
        return HSA_STATUS_INFO_BREAK;
      } else {
        return HSA_STATUS_SUCCESS;
      }
    }
  } else if (ptr->verbosity() >= MemoryAsyncCopy::VERBOSE_STANDARD) {
    std::cout << "Only 1 NUMA node found.\n" << std::endl;
  }

  if (ptr->gpu_local_agent1().handle != 0) {
    if (ptr->gpu_local_agent2().handle != 0) {
      if (gpu_numa_node_id == MemoryAsyncCopy::kUnknownNumaNode) {
        return HSA_STATUS_INFO_BREAK;
      } else if (ptr->gpu_remote_agent().handle == 0) {
        return HSA_STATUS_SUCCESS;
      } else {
        return HSA_STATUS_INFO_BREAK;
      }
    } else {
      ptr->set_gpu_local_agent2(agent);
      if (ptr->gpu_remote_agent().handle == 0) {
        return (gpu_numa_node_id == MemoryAsyncCopy::kUnknownNumaNode ?
                  HSA_STATUS_INFO_BREAK : HSA_STATUS_SUCCESS);
      } else {
        return HSA_STATUS_INFO_BREAK;
      }
    }
  } else {
    ptr->set_gpu_local_agent1(agent);
  }

  return HSA_STATUS_SUCCESS;
}

static hsa_status_t GetSimpleGPUAgents(hsa_agent_t agent, void* data) {
  hsa_status_t err;
  MemoryAsyncCopy* ptr = reinterpret_cast<MemoryAsyncCopy*>(data);

  hsa_device_type_t device_type;
  err = hsa_agent_get_info(agent, HSA_AGENT_INFO_DEVICE, &device_type);
  RET_IF_HSA_ERR(err);

  if (device_type != HSA_DEVICE_TYPE_GPU) {
    return HSA_STATUS_SUCCESS;
  }

  if (ptr->gpu_local_agent1().handle == 0) {
    ptr->set_gpu_local_agent1(agent);
    return HSA_STATUS_SUCCESS;
  }

  if (ptr->gpu_local_agent2().handle == 0) {
    ptr->set_gpu_local_agent2(agent);
    return HSA_STATUS_SUCCESS;
  }

  if (ptr->gpu_remote_agent().handle == 0) {
    ptr->set_gpu_remote_agent(agent);
  }

  return HSA_STATUS_INFO_BREAK;
}

static hsa_status_t FinalizeAgentTopology(MemoryAsyncCopy* ptr, void* data) {
  hsa_status_t err;

  auto add_agent = [&](hsa_agent_t ag, hsa_device_type_t dev_type, bool remote) {
    if (ag.handle == 0) {
      return;
    }
    ptr->agent_info()->push_back(
        new AgentInfo(ag, ptr->agent_index(), dev_type, remote));

    NodeInfo node;
    node.agent = *ptr->agent_info()->back();
    ptr->node_info()->push_back(node);

    err = hsa_amd_agent_iterate_memory_pools(ag, GetPoolInfo, data);
    ptr->set_agent_index(ptr->agent_index() + 1);
  };

  add_agent(ptr->cpu_agent(), HSA_DEVICE_TYPE_CPU, false);
  add_agent(ptr->gpu_local_agent1(), HSA_DEVICE_TYPE_GPU, false);
  add_agent(ptr->gpu_local_agent2(), HSA_DEVICE_TYPE_GPU, false);
  add_agent(ptr->gpu_remote_agent(), HSA_DEVICE_TYPE_GPU, true);

  return HSA_STATUS_INFO_BREAK;
}

static hsa_status_t GetSimpleAgentInfo(hsa_agent_t agent, void* data) {
  MemoryAsyncCopy* ptr = reinterpret_cast<MemoryAsyncCopy*>(data);
  hsa_status_t err;

  if (ptr->cpu_agent().handle != 0) {
    return HSA_STATUS_ERROR;
  }

  hsa_device_type_t device_type;
  err = hsa_agent_get_info(agent, HSA_AGENT_INFO_DEVICE, &device_type);
  RET_IF_HSA_ERR(err);

  if (device_type != HSA_DEVICE_TYPE_CPU) {
    return HSA_STATUS_SUCCESS;
  }

  ptr->set_cpu_agent(agent);

  uint32_t cpu_numa_node_id;
  err = hsa_agent_get_info(ptr->cpu_agent(), HSA_AGENT_INFO_NODE,
                           &cpu_numa_node_id);
  RET_IF_HSA_ERR(err);
  ptr->set_cpu_numa_node_id(cpu_numa_node_id);

  err = hsa_iterate_agents(GetSimpleGPUAgents, data);
  if (err != HSA_STATUS_INFO_BREAK && err != HSA_STATUS_SUCCESS) {
    return err;
  }

  if (ptr->gpu_local_agent1().handle == 0) {
    return HSA_STATUS_SUCCESS;
  }

  return FinalizeAgentTopology(ptr, data);
}

static hsa_status_t GetAgentInfo(hsa_agent_t agent, void* data) {
  MemoryAsyncCopy* ptr = reinterpret_cast<MemoryAsyncCopy*>(data);

  hsa_status_t err;

  if (ptr->cpu_agent().handle != 0) {
    return HSA_STATUS_SUCCESS;  // Already found CPU agent, skip remaining agents
  }


  // Get device type
  hsa_device_type_t device_type;
  err = hsa_agent_get_info(agent, HSA_AGENT_INFO_DEVICE, &device_type);
  RET_IF_HSA_ERR(err);

  // First thing is to find CPU agent
  if (device_type != HSA_DEVICE_TYPE_CPU) {
    return HSA_STATUS_SUCCESS;
  }

  ptr->set_cpu_agent(agent);
  // For a CPU agent the KFD topology node id returned by HSA_AGENT_INFO_NODE
  // corresponds to its OS NUMA node (KFD enumerates CPU NUMA nodes first, with
  // matching indices), so it is comparable against a GPU's PCI numa_node in
  // GetGPUAgents. This mirrors the assumption the previous hwloc code made.
  uint32_t cpu_numa_node_id;

  err = hsa_agent_get_info(ptr->cpu_agent(), HSA_AGENT_INFO_NODE,
                                                           &cpu_numa_node_id);
  RET_IF_HSA_ERR(err);

  ptr->set_cpu_numa_node_id(cpu_numa_node_id);

  err = hsa_iterate_agents(GetGPUAgents, data);

  if (err != HSA_STATUS_INFO_BREAK && err != HSA_STATUS_SUCCESS) {
    return err;
  }

  if (ptr->gpu_local_agent1().handle == 0) {
    ptr->set_cpu_numa_node_id(MemoryAsyncCopy::kUnknownNumaNode);

    if (ptr->gpu_local_agent2().handle != 0) {
      std::cout << "Unexpected value set for gpu_local_agent2" << std::endl;
      return HSA_STATUS_ERROR;
    }
    // In this case, the CPU and at least 1 GPU are not on the same NUMA node;
    // try another CPU
    hsa_agent_t t;
    t.handle = 0;
    ptr->set_gpu_local_agent1(t);
    ptr->set_cpu_agent(t);
    ptr->set_gpu_remote_agent(t);
    return HSA_STATUS_SUCCESS;
  }
  return FinalizeAgentTopology(ptr, data);
}

void MemoryAsyncCopy::FindTopology() {
  hsa_status_t err;

  err = hsa_iterate_agents(GetAgentInfo, this);

  if (gpu_local_agent1_.handle == 0) {
    if (verbosity() >= VERBOSE_STANDARD) {
      std::cout << "**** No GPU found in same NUMA node as a CPU; "
                   "falling back to simple topology ****" << std::endl;
    }

    cpu_agent_.handle = 0;
    gpu_local_agent1_.handle = 0;
    gpu_local_agent2_.handle = 0;
    gpu_remote_agent_.handle = 0;
    cpu_numa_node_id_ = kUnknownNumaNode;
    agent_index_ = 0;
    pool_index_ = 0;

    for (PoolInfo* p : pool_info_) {
      delete p;
    }
    pool_info_.clear();
    for (AgentInfo* a : agent_info_) {
      delete a;
    }
    agent_info_.clear();
    node_info_.clear();

    err = hsa_iterate_agents(GetSimpleAgentInfo, this);
  }

  ASSERT_EQ(HSA_STATUS_INFO_BREAK, err);

  FindSystemPool();
}

void MemoryAsyncCopy::DisplayTestInfo(void) {
  TestBase::DisplayTestInfo();
}

void MemoryAsyncCopy::ConstructTransactionList(void) {
  hsa_status_t err;

  tran_.clear();

  int cpu_pool_indx = -1;
  int gpu_local1_pool_indx = -1;
  int gpu_local2_pool_indx = -1;
  int gpu_remote_pool_indx = -1;

  auto push_trans = [&](int from_indx, int to_indx, TransType type) {
    Transaction t;
    t.src = from_indx;
    t.dst = to_indx;
    t.max_size = kMaxCopySize/1024;
    t.type = type;
    t.benchmark_copy_time = new  std::vector<double>;
    t.min_time = new std::vector<double>;
    err = hsa_signal_create(1, 0, NULL, &t.signal);
    ASSERT_EQ(HSA_STATUS_SUCCESS, err);

    tran_.push_back(t);
  };

  // Find the CPU Node and pool
  for (NodeInfo n : *node_info()) {
    if (cpu_pool_indx == -1 && n.agent.device_type() == HSA_DEVICE_TYPE_CPU) {
      cpu_pool_indx = n.pool[0].index_;
      continue;
    }

    if (n.agent.device_type() == HSA_DEVICE_TYPE_GPU) {
      if (!n.agent.is_remote()) {
        if (gpu_local1_pool_indx == -1) {
          gpu_local1_pool_indx = n.pool[0].index_;
          continue;
        }
        if (gpu_local2_pool_indx == -1) {
          gpu_local2_pool_indx = n.pool[0].index_;
        }
      } else if (gpu_remote_pool_indx == -1) {
        gpu_remote_pool_indx = n.pool[0].index_;
      }
    }
  }

  ASSERT_NE(cpu_pool_indx, -1);
  ASSERT_NE(gpu_local1_pool_indx, -1);

  push_trans(cpu_pool_indx, gpu_local1_pool_indx, H2D);
  push_trans(gpu_local1_pool_indx, cpu_pool_indx, D2H);

  if (do_p2p_ && gpu_local2_pool_indx != -1) {
    push_trans(gpu_local1_pool_indx, gpu_local2_pool_indx, P2P);
    push_trans(gpu_local2_pool_indx, gpu_local1_pool_indx, P2P);
  }

  if (gpu_remote_pool_indx != -1) {
    push_trans(cpu_pool_indx, gpu_remote_pool_indx, H2DRemote);
    push_trans(gpu_remote_pool_indx, cpu_pool_indx, D2HRemote);
    if (do_p2p_) {
      push_trans(gpu_local1_pool_indx, gpu_remote_pool_indx, P2PRemote);
      push_trans(gpu_remote_pool_indx, gpu_local1_pool_indx, P2PRemote);
    }
  }
}

void MemoryAsyncCopy::PrintTopology(void) {
  size_t node_num = node_info()->size();

  for (uint32_t i = 0; i < node_num; i++) {
    NodeInfo node = node_info()->at(i);
    // Print agent info
    std::cout << std::endl;
    std::cout << "Agent #" << node.agent.index_ << ":" << std::endl;
    if (HSA_DEVICE_TYPE_CPU == node.agent.device_type())
      std::cout << "Agent Device Type:                             CPU"
                << std::endl;
    else if (HSA_DEVICE_TYPE_GPU == node.agent.device_type())
      std::cout << "Agent Device Type:                             GPU"
                << std::endl;

    // Print pool info
    size_t pool_num = node.pool.size();

    for (uint32_t j = 0; j < pool_num; j++) {
      std::cout << "    Memory Pool#" << node.pool.at(j).index_ << ":"
                << std::endl;
      std::cout << "        max allocable size in KB: \t\t"
                << node.pool.at(j).allocable_size_ / 1024 << std::endl;
      std::cout << "        is fine-grained: \t\t\t"
                << node.pool.at(j).is_fine_grained_ << std::endl;
    }
  }
}

// =============================================================================
// Concurrent/Multi-threaded Async Copy Tests
// =============================================================================

// Performs async copy iterations on a transaction
// This is designed to be called from multiple threads concurrently
hsa_status_t PerformAsyncCopyIterations(
    MemoryAsyncCopy* test,
    Transaction* trans,
    void* src_buffer,
    void* dst_buffer,
    size_t copy_size,
    int iterations) {

  hsa_status_t status;
  hsa_signal_t signal;

  status = hsa_signal_create(1, 0, nullptr, &signal);
  if (status != HSA_STATUS_SUCCESS) return status;

  // Get pools and agents from transaction
  hsa_amd_memory_pool_t src_pool = test->pool_info()->at(trans->src)->pool_;
  hsa_amd_memory_pool_t dst_pool = test->pool_info()->at(trans->dst)->pool_;
  hsa_agent_t src_agent = test->pool_info()->at(trans->src)->owner_agent_info()->agent();
  hsa_agent_t dst_agent = test->pool_info()->at(trans->dst)->owner_agent_info()->agent();

  // Acquire access - prefer GPU agent
  hsa_agent_t* copy_agent = test->AcquireAsyncCopyAccess(
      dst_buffer, dst_pool, &dst_agent,
      src_buffer, src_pool, &src_agent);

  if (copy_agent == nullptr) {
    hsa_signal_destroy(signal);
    return HSA_STATUS_ERROR;
  }

  // Perform the copy iterations
  for (int i = 0; i < iterations; i++) {
    hsa_signal_store_screlease(signal, 1);

    status = hsa_amd_memory_async_copy(
        dst_buffer,
        *copy_agent,
        src_buffer,
        *copy_agent,
        copy_size,
        0,
        nullptr,
        signal);

    if (status != HSA_STATUS_SUCCESS) {
      hsa_signal_destroy(signal);
      return status;
    }

    hsa_signal_wait_scacquire(signal, HSA_SIGNAL_CONDITION_LT, 1,
                               UINT64_MAX, HSA_WAIT_STATE_BLOCKED);
  }

  hsa_signal_destroy(signal);
  return HSA_STATUS_SUCCESS;
}

void MemoryAsyncCopy::TestConcurrentAsyncCopy() {
  static const int kNumThreads = 100;
  static const int kCopiesPerThread = 1000;
  static const size_t kCopySizes[] = {
    4 * 1024,     // 4 KB
    8 * 1024,     // 8 KB
    16 * 1024,    // 16 KB
    32 * 1024,    // 32 KB
    64 * 1024,    // 64 KB
    128 * 1024,   // 128 KB
    256 * 1024    // 256 KB
  };
  static const int kNumCopySizes = sizeof(kCopySizes) / sizeof(kCopySizes[0]);

  std::cout << "\n*** Concurrent Async Copy Test (TSAN) ***\n";
  std::cout << "Spawning " << kNumThreads << " threads performing concurrent async copies\n";
  std::cout << "to stress-test SDMA engine allocation and doorbell contention.\n\n";

  // Ensure we have transactions set up
  if (tran_.empty()) {
    std::cout << "No transactions available. Run SetUp() first.\n";
    return;
  }

  // Find H2D and D2H transactions to test
  Transaction* h2d_trans = nullptr;
  Transaction* d2h_trans = nullptr;

  for (auto& t : tran_) {
    if (t.type == H2D && h2d_trans == nullptr) {
      h2d_trans = &t;
      std::cout << "Found H2D path: Pool " << t.src << " -> Pool " << t.dst << "\n";
    } else if (t.type == D2H && d2h_trans == nullptr) {
      d2h_trans = &t;
      std::cout << "Found D2H path: Pool " << t.src << " -> Pool " << t.dst << "\n";
    }
  }

  if (h2d_trans == nullptr && d2h_trans == nullptr) {
    std::cout << "No H2D or D2H transactions found. Skipping test.\n";
    return;
  }

  // Thread context structure
  struct ThreadContext {
    MemoryAsyncCopy* test;
    int thread_id;
    Transaction* transaction;
    void* src_buffer;
    void* dst_buffer;
    size_t copy_size;
    int iterations;
    std::atomic<int>* error_count;
  };

  std::atomic<int> error_count(0);
  std::vector<pthread_t> threads(kNumThreads);
  std::vector<ThreadContext> contexts(kNumThreads);

  // Worker lambda - calls PerformAsyncCopyIterations
  auto worker = [](void* arg) -> void* {
    ThreadContext* ctx = reinterpret_cast<ThreadContext*>(arg);

    hsa_status_t status = PerformAsyncCopyIterations(
        ctx->test,
        ctx->transaction,
        ctx->src_buffer,
        ctx->dst_buffer,
        ctx->copy_size,
        ctx->iterations);

    if (status != HSA_STATUS_SUCCESS) {
      ctx->error_count->fetch_add(1, std::memory_order_relaxed);
    }
    return nullptr;
  };

  // Allocate buffers for each thread
  size_t max_size = kCopySizes[kNumCopySizes - 1];
  for (int i = 0; i < kNumThreads; i++) {
    contexts[i].test = this;
    contexts[i].thread_id = i;
    // Alternate between H2D and D2H transactions
    contexts[i].transaction = (i % 2 == 0 && h2d_trans) ? h2d_trans : d2h_trans;
    if (contexts[i].transaction == nullptr) {
      contexts[i].transaction = h2d_trans ? h2d_trans : d2h_trans;
    }
    contexts[i].iterations = kCopiesPerThread;
    contexts[i].error_count = &error_count;
    // Vary copy size across threads
    contexts[i].copy_size = kCopySizes[(i * kCopiesPerThread) % kNumCopySizes];

    hsa_amd_memory_pool_t src_pool = pool_info_[contexts[i].transaction->src]->pool_;
    hsa_amd_memory_pool_t dst_pool = pool_info_[contexts[i].transaction->dst]->pool_;

    hsa_status_t err = hsa_amd_memory_pool_allocate(src_pool, max_size, 0,
                                                     &contexts[i].src_buffer);
    ASSERT_EQ(HSA_STATUS_SUCCESS, err);

    err = hsa_amd_memory_pool_allocate(dst_pool, max_size, 0,
                                        &contexts[i].dst_buffer);
    ASSERT_EQ(HSA_STATUS_SUCCESS, err);

    // Grant access if needed
    hsa_agent_t src_agent = pool_info_[contexts[i].transaction->src]->owner_agent_info()->agent();
    hsa_agent_t dst_agent = pool_info_[contexts[i].transaction->dst]->owner_agent_info()->agent();

    AcquireAccess(src_agent, dst_pool, contexts[i].dst_buffer);
    AcquireAccess(dst_agent, src_pool, contexts[i].src_buffer);
  }

  std::cout << "Launching " << kNumThreads << " threads with "
            << kCopiesPerThread << " copies each...\n";
  std::cout << "Total async copy operations: " << (kNumThreads * kCopiesPerThread) << "\n";
  std::cout << "Copy sizes vary from 4KB to 256KB\n";

  // Create threads - this is where TSAN races occur
  int created_count = 0;
  for (int i = 0; i < kNumThreads; i++) {
    int rc = pthread_create(&threads[i], nullptr, worker, &contexts[i]);
    if (rc != 0) {
      EXPECT_EQ(0, rc);
      break;
    }
    created_count++;
  }

  // Wait for only the threads that were actually created
  for (int i = 0; i < created_count; i++) {
    pthread_join(threads[i], nullptr);
  }

  std::cout << "All threads completed.\n";

  // Cleanup before the fatal assertion, so a failure does not leak the buffers.
  for (int i = 0; i < kNumThreads; i++) {
    hsa_amd_memory_pool_free(contexts[i].src_buffer);
    hsa_amd_memory_pool_free(contexts[i].dst_buffer);
  }

  ASSERT_EQ(0, error_count.load()) << "Errors occurred during concurrent copies";

  std::cout << "Concurrent async copy test: PASSED\n";
  std::cout << "\nExpected TSAN findings (before runtime fix):\n";
  std::cout << "  - Race on sdma_blit_used_mask_ (amd_gpu_agent.cpp:2292)\n";
  std::cout << "  - Race on *queue_wptr_ (blit_sdma.cpp:1300)\n";
}

void MemoryAsyncCopy::TestMultiGpuP2P() {
  static const int kNumThreads = 20;
  static const int kCopiesPerThread = 500;
  static const size_t kCopySize = 4 * 1024;  // 4KB

  std::cout << "\n*** Multi-GPU P2P Concurrent Test (TSAN) ***\n";
  std::cout << "Spawning " << kNumThreads << " threads performing concurrent P2P copies\n";
  std::cout << "to test PCIe P2P bandwidth and SDMA engine sharing between GPUs.\n\n";

  // Find P2P transaction
  Transaction* p2p_trans = nullptr;
  for (auto& t : tran_) {
    if (t.type == P2P) {
      p2p_trans = &t;
      std::cout << "Found P2P path: Pool " << t.src << " -> Pool " << t.dst << "\n";
      break;
    }
  }

  if (p2p_trans == nullptr) {
    std::cout << "P2P transaction not found (requires 2+ GPUs in same NUMA node).\n";
    std::cout << "Skipping test.\n";
    return;
  }

  // Thread context structure
  struct ThreadContext {
    MemoryAsyncCopy* test;
    int thread_id;
    Transaction* transaction;
    void* src_buffer;
    void* dst_buffer;
    size_t copy_size;
    int iterations;
    std::atomic<int>* error_count;
  };

  std::atomic<int> error_count(0);
  std::vector<pthread_t> threads(kNumThreads);
  std::vector<ThreadContext> contexts(kNumThreads);

  // Worker lambda - calls PerformAsyncCopyIterations
  auto worker = [](void* arg) -> void* {
    ThreadContext* ctx = reinterpret_cast<ThreadContext*>(arg);

    hsa_status_t status = PerformAsyncCopyIterations(
        ctx->test,
        ctx->transaction,
        ctx->src_buffer,
        ctx->dst_buffer,
        ctx->copy_size,
        ctx->iterations);

    if (status != HSA_STATUS_SUCCESS) {
      ctx->error_count->fetch_add(1, std::memory_order_relaxed);
    }
    return nullptr;
  };

  // Allocate buffers for each thread
  for (int i = 0; i < kNumThreads; i++) {
    contexts[i].test = this;
    contexts[i].thread_id = i;
    contexts[i].transaction = p2p_trans;
    contexts[i].iterations = kCopiesPerThread;
    contexts[i].error_count = &error_count;
    contexts[i].copy_size = kCopySize;

    hsa_amd_memory_pool_t src_pool = pool_info_[p2p_trans->src]->pool_;
    hsa_amd_memory_pool_t dst_pool = pool_info_[p2p_trans->dst]->pool_;

    hsa_status_t err = hsa_amd_memory_pool_allocate(src_pool, kCopySize, 0,
                                                     &contexts[i].src_buffer);
    ASSERT_EQ(HSA_STATUS_SUCCESS, err);

    err = hsa_amd_memory_pool_allocate(dst_pool, kCopySize, 0,
                                        &contexts[i].dst_buffer);
    ASSERT_EQ(HSA_STATUS_SUCCESS, err);

    // Grant P2P access between both GPUs
    hsa_agent_t src_agent = pool_info_[p2p_trans->src]->owner_agent_info()->agent();
    hsa_agent_t dst_agent = pool_info_[p2p_trans->dst]->owner_agent_info()->agent();
    hsa_agent_t agents[] = {src_agent, dst_agent};

    err = hsa_amd_agents_allow_access(2, agents, nullptr, contexts[i].src_buffer);
    ASSERT_EQ(HSA_STATUS_SUCCESS, err);

    err = hsa_amd_agents_allow_access(2, agents, nullptr, contexts[i].dst_buffer);
    ASSERT_EQ(HSA_STATUS_SUCCESS, err);
  }

  std::cout << "Launching " << kNumThreads << " threads with "
            << kCopiesPerThread << " P2P copies each...\n";
  std::cout << "Total P2P operations: " << (kNumThreads * kCopiesPerThread) << "\n";
  std::cout << "Copy size: " << (kCopySize / 1024) << " KB\n";

  // Create threads - this is where TSAN races occur
  int created_count = 0;
  for (int i = 0; i < kNumThreads; i++) {
    int rc = pthread_create(&threads[i], nullptr, worker, &contexts[i]);
    if (rc != 0) {
      EXPECT_EQ(0, rc);
      break;
    }
    created_count++;
  }

  // Wait for only the threads that were actually created
  for (int i = 0; i < created_count; i++) {
    pthread_join(threads[i], nullptr);
  }

  std::cout << "All P2P threads completed.\n";

  // Cleanup before the fatal assertion, so a failure does not leak the buffers.
  for (int i = 0; i < kNumThreads; i++) {
    hsa_amd_memory_pool_free(contexts[i].src_buffer);
    hsa_amd_memory_pool_free(contexts[i].dst_buffer);
  }

  ASSERT_EQ(0, error_count.load()) << "Errors occurred during P2P copies";

  std::cout << "Multi-GPU P2P test: PASSED\n";
  std::cout << "\nThis tests:\n";
  std::cout << "  - PCIe P2P bandwidth under contention\n";
  std::cout << "  - SDMA engine sharing between GPUs\n";
  std::cout << "  - Cross-GPU SDMA bitmask isolation\n";
  std::cout << "  - P2P memory access race conditions\n";
}

#undef RET_IF_HSA_ERR
