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

#include <algorithm>
#include <iostream>
#include <vector>
#include <memory>
#include <sys/sysinfo.h>

#include "suites/functional/memory_basic.h"
#include "common/base_rocr_utils.h"
#include "common/common.h"
#include "common/helper_funcs.h"
#include "common/hsatimer.h"
#include "gtest/gtest.h"
#include "hsa/hsa.h"

#ifdef ROCRTST_ASAN
// ASAN defers the real free via its quarantine; drain it so freed VRAM is
// returned before we query available memory.
extern "C" void __sanitizer_purge_allocator(void);
static inline void DrainAsanQuarantine() { __sanitizer_purge_allocator(); }
#else
static inline void DrainAsanQuarantine() {}
#endif

static const uint32_t kNumBufferElements = 256;

#define RET_IF_HSA_ERR(err) { \
  if ((err) != HSA_STATUS_SUCCESS) { \
    const char* msg = 0; \
    hsa_status_string(err, &msg); \
    std::cout << "hsa api call failure at line " << __LINE__ << ", file: " << \
                          __FILE__ << ". Call returned " << err << std::endl; \
    std::cout << msg << std::endl; \
    return (err); \
  } \
}


MemoryTest::MemoryTest(void) :
    TestBase() {
  set_num_iteration(10);  // Number of iterations to execute of the main test;
                          // This is a default value which can be overridden
                          // on the command line.
  set_title("RocR Memory Tests");
  set_description("This series of tests check memory allocation limits, extent"
    " of GPU access to system memory and other memory related functionality.");
}

MemoryTest::~MemoryTest(void) {
}

// Any 1-time setup involving member variables used in the rest of the test
// should be done here.
void MemoryTest::SetUp(void) {
  hsa_status_t err;

  TestBase::SetUp();
  if (test_skipped_) return;

  err = rocrtst::SetDefaultAgents(this);
  ASSERT_EQ(HSA_STATUS_SUCCESS, err);

  err = rocrtst::SetPoolsTypical(this);
  ASSERT_EQ(err, HSA_STATUS_SUCCESS);

  return;
}

void MemoryTest::Run(void) {
  // Compare required profile for this test case with what we're actually
  // running on
  if (!rocrtst::CheckProfile(this)) {
    return;
  }

  TestBase::Run();
}

void MemoryTest::DisplayTestInfo(void) {
  TestBase::DisplayTestInfo();
}

void MemoryTest::DisplayResults(void) const {
  // Compare required profile for this test case with what we're actually
  // running on
  if (!rocrtst::CheckProfile(this)) {
    return;
  }

  return;
}

void MemoryTest::Close() {
  // This will close handles opened within rocrtst utility calls and call
  // hsa_shut_down(), so it should be done after other hsa cleanup
  TestBase::Close();
}

hsa_status_t MemoryTest::TestAllocate(hsa_amd_memory_pool_t pool, size_t sz) {
  void *ptr;
  hsa_status_t err;

  err = hsa_amd_memory_pool_allocate(pool, sz, 0, &ptr);

  if (err == HSA_STATUS_SUCCESS) {
    // Free the exact pointer returned by hsa_amd_memory_pool_allocate.
    err = hsa_amd_memory_pool_free(ptr);
  }

  return err;
}

static const char kSubTestSeparator[] = "  **************************";

static void PrintMemorySubtestHeader(const char *header) {
  std::cout << "  *** Memory Subtest: " << header << " ***" << std::endl;
}

// Test Fixtures
void MemoryTest::MaxSingleAllocationTest(hsa_agent_t ag,
                                                 hsa_amd_memory_pool_t pool) {
  hsa_status_t err;
  struct sysinfo info;

  rocrtst::pool_info_t pool_i;
  char ag_name[64];
  hsa_device_type_t ag_type;

  err = hsa_agent_get_info(ag, HSA_AGENT_INFO_NAME, ag_name);
  ASSERT_EQ(err, HSA_STATUS_SUCCESS);

  err = hsa_agent_get_info(ag, HSA_AGENT_INFO_DEVICE, &ag_type);
  ASSERT_EQ(err, HSA_STATUS_SUCCESS);

  uint32_t node_id;
  err = hsa_agent_get_info(ag, HSA_AGENT_INFO_NODE, &node_id);
  ASSERT_EQ(err, HSA_STATUS_SUCCESS);

  sysinfo(&info);
  if (verbosity() > 0) {
    time_t t = time(&t);

    std::cout << "  Current date and time: " << ctime(&t);
    std::cout << "  Agent: " << ag_name << " (";
    switch (ag_type) {
      case HSA_DEVICE_TYPE_CPU:
        std::cout << "CPU)" << std::endl;
        std::cout << "  System Total Memory:        "
                  << info.totalram / 1024 << " KB" << std::endl;
        std::cout << "  System Free Memory:         "
                  << info.freeram / 1024 << " KB";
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
  }

  err = rocrtst::AcquirePoolInfo(pool, &pool_i);
  ASSERT_EQ(HSA_STATUS_SUCCESS, err);

  if (verbosity() > 0) {
      rocrtst::DumpMemoryPoolInfo(&pool_i, 2);
  }

  // A GPU's extended-scope fine-grained and kernarg pools are further views of
  // the VRAM its coarse-grained pool already covers, so searching them only
  // repeats that search on the same memory.
  const bool duplicate_vram_view =
      (pool_i.global_flag & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_EXTENDED_SCOPE_FINE_GRAINED) ||
      (ag_type == HSA_DEVICE_TYPE_GPU &&
       (pool_i.global_flag & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_KERNARG_INIT));

  if (!pool_i.alloc_allowed || pool_i.alloc_granule == 0 || pool_i.alloc_alignment == 0 ||
      duplicate_vram_view) {
    if (verbosity() > 0) {
      std::cout << "  Test not applicable. Skipping." << std::endl;
      std::cout << kSubTestSeparator << std::endl;
    }
    return;
  }

  // To speed-up test, test all pools on CPU-0, only test coare-grained on remaining CPU agents
  if (ag_type == HSA_DEVICE_TYPE_CPU && node_id > 0 &&
      !(pool_i.global_flag & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_COARSE_GRAINED)) {

    if (verbosity() > 0) {
      std::cout << "  Test not applicable. Skipping." << std::endl;
      std::cout << kSubTestSeparator << std::endl;
    }
    return;
  }

  // Do everything in "granule" units
  auto gran_sz = pool_i.alloc_granule;
  auto pool_sz = pool_i.aggregate_alloc_max / gran_sz;

  // AIE agent's dev heap is advertised as HSA_HEAPTYPE_DEVICE_SVM, but
  // is limited to the actual pool size.
  // Also use pool size when ROCRTST_LIMIT_POOL_SIZE is set to cap the search range.
  if ((ag_type == HSA_DEVICE_TYPE_AIE && pool_i.alloc_rec_granule == 0) ||
      rocrtst::pool_size_limit) {
    pool_sz = pool_i.size / gran_sz;
  }

  // Skip if ROCRTST_LIMIT_POOL_SIZE is set below one allocation granule.
  if (rocrtst::pool_size_limit && pool_sz == 0) {
    if (verbosity() > 0) {
      std::cout << "  Skipping: ROCRTST_LIMIT_POOL_SIZE < allocation granule" << std::endl;
      std::cout << kSubTestSeparator << std::endl;
    }
    return;
  }

  // Neg. test: Try to allocate more than the pool size
  // Skip when ROCRTST_LIMIT_POOL_SIZE is set, since the artificial limit only affects
  // the test's view of the pool, not the runtime's actual pool size.
#ifdef ROCRTST_ASAN
  // Under ASAN, hsa_amd_memory_pool_allocate is intercepted by the ASAN runtime.
  // Requesting (max_size + granule) from ASANs heap allocator triggers
  // allocation-size-too-big and calls abort(), killing the process.
  if (verbosity() > 0) {
    std::cout << "  Skipping over-max negative alloc under ASAN (abort risk)" << std::endl;
  }
#else
  if (rocrtst::pool_size_limit) {
    if (verbosity() > 0) {
      std::cout << "  Skipping over-max negative alloc under pool size limit (false positive)" << std::endl;
    }
  } else {
    err = TestAllocate(pool, pool_sz*gran_sz + gran_sz);
    EXPECT_EQ(HSA_STATUS_ERROR_INVALID_ALLOCATION, err);
  }
#endif

  const bool is_system_ram = (ag_type == HSA_DEVICE_TYPE_CPU) || (ag_type == HSA_DEVICE_TYPE_AIE);
  pool_sz = is_system_ram ? std::min(pool_sz, info.totalram / gran_sz) : pool_sz;

  // Neg. test for system RAM: Try to allocate an impossibly large amount (2x total system RAM)
  // to ensure the runtime fails gracefully without causing system hangs.
#ifdef ROCRTST_ASAN
  // Under ASAN, hsa_amd_memory_pool_allocate is intercepted and ASAN aborts
  // on oversized allocations instead of letting the runtime return an error.
  if (is_system_ram && !rocrtst::pool_size_limit && verbosity() > 0) {
    std::cout << "  Skipping impossible-size negative alloc under ASAN (abort risk)" << std::endl;
  }
#else
  if (is_system_ram && !rocrtst::pool_size_limit) {
    uint64_t impossible_size = 2 * info.totalram;
    err = TestAllocate(pool, impossible_size);
    EXPECT_TRUE(err == HSA_STATUS_ERROR_OUT_OF_RESOURCES ||
                err == HSA_STATUS_ERROR_INVALID_ALLOCATION);
    if (verbosity() > 0) {
      std::cout << "  Verified impossibly large allocation ("
                << impossible_size / (1024*1024) << " MB) fails gracefully" << std::endl;
    }
  }
#endif

  // Reduce upper_bound by 30% or 10% for system-RAM, depending on pool size limit. Otherwise
  // Linux OOM-Killer app can be triggered if system has allocated all available physical
  // memory and swap space, and so killing this process.
  float pool_size_limit_ratio = 1.0;
  if (is_system_ram) {
    pool_size_limit_ratio = rocrtst::pool_size_limit ? 0.9 : 0.7;
  }

  uint64_t upper_bound = pool_size_limit_ratio * pool_sz;

  // For system RAM, cap the maximum allocation attempt to prevent soft hangs
  // on large-memory systems. 64GB is a reasonable upper limit for testing.
  if (is_system_ram && !rocrtst::pool_size_limit) {
    const uint64_t max_system_ram_test = (64ULL * 1024 * 1024 * 1024) / gran_sz;  // 64 GB
    upper_bound = std::min(upper_bound, max_system_ram_test);
  }

#ifdef ROCRTST_ASAN
  // Under ASAN, on large-VRAM GPUs, cap the search range to kMaxTestAllocAsan to avoid
  // shadow-memory OOM errors.
  upper_bound = std::min(upper_bound, rocrtst::kMaxTestAllocAsan / gran_sz);
#endif
  uint64_t lower_bound = 0;
  auto max_alloc_size = upper_bound;

  while (true) {
    err = TestAllocate(pool, max_alloc_size * gran_sz);
    ASSERT_TRUE(err == HSA_STATUS_SUCCESS ||
                err == HSA_STATUS_ERROR_OUT_OF_RESOURCES ||
                err == HSA_STATUS_ERROR_INVALID_ALLOCATION);
    if (err == HSA_STATUS_SUCCESS) {
      break;
    } else if (err == HSA_STATUS_ERROR_OUT_OF_RESOURCES ||
               err == HSA_STATUS_ERROR_INVALID_ALLOCATION) {
      upper_bound = max_alloc_size;
      max_alloc_size =
          static_cast<uint64_t>(max_alloc_size * 0.99);  // Reduce by 1% in each iteration
    }

    ASSERT_GT(upper_bound, lower_bound);
  }

  if (verbosity() > 0) {
    std::cout << "  Biggest single allocation size for this pool is " <<
                        (max_alloc_size * gran_sz)/1024 << "KB." << std::endl;
    std::cout << "  This is " <<
                  static_cast<float>(max_alloc_size)/pool_sz*100 <<
                                               "% of the total." << std::endl;
  }

#ifndef ROCRTST_ASAN
  // Under ASAN the search range is capped to kMaxTestAllocAsan so the result
  // is not comparable to the full pool size.
  if (ag_type == HSA_DEVICE_TYPE_GPU) {
    if (pool_sz <= 536870912) {
      EXPECT_GE((float)max_alloc_size/pool_sz, (float)6/10);
    } else {
      EXPECT_GE((float)max_alloc_size/pool_sz, (float)3/4);
    }
  }
#endif
  if (verbosity() > 0) {
    std::cout << kSubTestSeparator << std::endl;
  }
}

void MemoryTest::MaxSingleAllocationTest(void) {
  hsa_status_t err;
  std::vector<std::shared_ptr<rocrtst::agent_pools_t>> agent_pools;

  PrintMemorySubtestHeader("Maximum Single Allocation in Memory Pools");

  err = rocrtst::GetAgentPools(&agent_pools);
  ASSERT_EQ(err, HSA_STATUS_SUCCESS);

  auto pool_idx = 0;
  for (auto a : agent_pools) {
    for (auto p : a->pools) {
      std::cout << "  Pool " << pool_idx++ << ":" << std::endl;
      MaxSingleAllocationTest(a->agent, p);
    }
  }
}

// Latched per test by the caller below, so an unreadable counter is reported
// once rather than once for every agent pool.
static bool vram_skip_reported = false;

void MemoryTest::MemAvailableTest(hsa_agent_t ag, hsa_amd_memory_pool_t pool) {
  hsa_status_t err;
  void *memPtr1, *memPtr2;
  rocrtst::pool_info_t pool_i;
  char ag_name[64];
  hsa_device_type_t ag_type;
  uint64_t allocate_sz2, ag_avail_memory_before, ag_avail_memory_after;

  err = hsa_agent_get_info(ag, HSA_AGENT_INFO_NAME, ag_name);
  ASSERT_EQ(err, HSA_STATUS_SUCCESS);

  err = hsa_agent_get_info(ag, HSA_AGENT_INFO_DEVICE, &ag_type);
  ASSERT_EQ(err, HSA_STATUS_SUCCESS);

  if (verbosity() > 0) {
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
  }

  err = rocrtst::AcquirePoolInfo(pool, &pool_i);
  ASSERT_EQ(HSA_STATUS_SUCCESS, err);

  if (ag_type != HSA_DEVICE_TYPE_GPU ||
      !pool_i.alloc_allowed || !pool_i.alloc_granule || !pool_i.alloc_alignment) {
    if (verbosity() > 0) {
      std::cout << "  Test not applicable. Skipping." << std::endl;
      std::cout << kSubTestSeparator << std::endl;
    }
    return;
  }

  // Do everything in "granule" units
  auto gran_sz = pool_i.alloc_granule;
  auto pool_sz = pool_i.aggregate_alloc_max / gran_sz;

  err = hsa_agent_get_info(ag, (hsa_agent_info_t)HSA_AMD_AGENT_INFO_MEMORY_AVAIL,
                            &ag_avail_memory_before);
  ASSERT_EQ(err, HSA_STATUS_SUCCESS);

  // MEMORY_AVAIL is device-wide, so it is only sound to size an allocation from
  // it. What this process was charged is judged on KFD's per-process counter.
  uint64_t vram_before = 0;
  const bool vram_accounted = rocrtst::GetProcessVramUsage(ag, &vram_before);
  // Report the drop rather than passing silently with nothing asserted, once
  // per test: this runs per pool, and one skip per pool inflates the summary.
  if (!vram_accounted && !vram_skip_reported) {
    vram_skip_reported = true;
    rocrtst::SkipCurrentTest("KFD per-process VRAM counter not readable");
  }

  // Try to allocate half of what is available. aggregate_alloc_max is static
  // capacity, so sizing from it alone can ask for more memory than exists.
  uint64_t avail_sz = std::min<uint64_t>(pool_sz, ag_avail_memory_before / gran_sz);
  uint64_t allocate_sz1 = (avail_sz / 2) * gran_sz;
#ifdef ROCRTST_ASAN
  // ASAN's intercepted allocator cannot handle huge allocations.  Cap each
  // allocation to kMaxTestAllocAsan.
  if (allocate_sz1 > rocrtst::kMaxTestAllocAsan)
    allocate_sz1 = (rocrtst::kMaxTestAllocAsan / gran_sz) * gran_sz;
#endif

  // A zero-byte request is rejected as an invalid argument, and a small pool
  // reaches this on an idle machine, so skip rather than fail.
  if (allocate_sz1 == 0) {
    rocrtst::SkipCurrentTest(
        "no allocation can be sized: availability or pool capacity is below "
        "two allocation granules");
    return;
  }

  err = hsa_amd_memory_pool_allocate(pool, allocate_sz1, 0, &memPtr1);
  ASSERT_EQ(err, HSA_STATUS_SUCCESS);

  // The checks below are fatal assertions, so without this guard a failure
  // part way through holds half the device's free memory for the whole run.
  MAKE_NAMED_SCOPE_GUARD(memPtr1Guard, [&]() {
    EXPECT_SUCCESS(hsa_amd_memory_pool_free(memPtr1)) << "Cleanup of memPtr1 failed";
  });

  hsa_amd_pointer_info_t info = {};
  info.size = sizeof(info);

  // Check pointer info for valid pointer
  ASSERT_SUCCESS(hsa_amd_pointer_info(memPtr1, &info, NULL, 0, NULL));

  ASSERT_EQ(info.type, HSA_EXT_POINTER_TYPE_HSA);
#ifdef ROCRTST_ASAN
  // ASAN adds overhead to the underlying allocation, and hsa_amd_pointer_info
  // reports that full backing size rather than the user-requested size.
  ASSERT_GE(info.sizeInBytes, allocate_sz1);
#else
  ASSERT_EQ(info.sizeInBytes, allocate_sz1);
#endif
  ASSERT_EQ(info.agentOwner.handle, ag.handle);
  // ROCR may return a smaller size of info if it is an older version of ROCr and ROCr's
  // internal definition hsa_amd_pointer_info_t is smaller than the users. But ROCr cannot
  // return a bigger size
  ASSERT_LE(info.size, sizeof(info));

  // Check pointer info for invalid pointer
  hsa_amd_pointer_info_t info2 = {};
  info2.size = sizeof(info2);
  ASSERT_SUCCESS(hsa_amd_pointer_info((reinterpret_cast<uint8_t *>(memPtr1) + allocate_sz1 + 1), &info2, NULL, 0, NULL));
#ifndef ROCRTST_ASAN
  // Under ASAN, heap allocations are padded with red zones so the byte one past
  // the user-visible end of |memPtr1| still falls within the ASAN-extended
  // backing block. hsa_amd_pointer_info therefore reports it as
  // HSA_EXT_POINTER_TYPE_HSA rather than HSA_EXT_POINTER_TYPE_UNKNOWN.
  // Skip this check under ASAN to avoid a false-positive failure.
  ASSERT_EQ(info2.type, HSA_EXT_POINTER_TYPE_UNKNOWN);
#endif

  // Simulate case where ROCr has added extra parameters to hsa_amd_pointer_info.
  // i.e ROCr's hsa_amd_pointer_info is bigger than user's hsa_amd_pointer_info
  // ROCr should still return info.size same as user's size
  hsa_amd_pointer_info_t info3 = {};
  info3.size = sizeof(info3) - 2;
  ASSERT_SUCCESS(hsa_amd_pointer_info(memPtr1, &info3, NULL, 0, NULL));
  ASSERT_EQ(info.type, HSA_EXT_POINTER_TYPE_HSA);
  ASSERT_EQ(info3.size, sizeof(info3) - 2);

  err = hsa_agent_get_info(ag, (hsa_agent_info_t)HSA_AMD_AGENT_INFO_MEMORY_AVAIL,
                            &ag_avail_memory_after);
  ASSERT_EQ(err, HSA_STATUS_SUCCESS);

  // The charge covers at least what was asked for; ROCr may back it with more.
  uint64_t vram_after_alloc1 = 0;
  if (vram_accounted) {
    ASSERT_TRUE(rocrtst::GetProcessVramUsage(ag, &vram_after_alloc1));
    ASSERT_GE(vram_after_alloc1, vram_before + allocate_sz1);
  }

  // Try to allocate 30%/80% of remaining, in granule units like the first
  // allocation. The previous form cancelled gran_sz out and never rounded.
  uint64_t avail_sz2 = std::min<uint64_t>(pool_sz, ag_avail_memory_after / gran_sz);
  if (pool_i.aggregate_alloc_max <= 536870912)
    allocate_sz2 = (avail_sz2 * 3 / 10) * gran_sz;
  else
    allocate_sz2 = (avail_sz2 * 8 / 10) * gran_sz;
#ifdef ROCRTST_ASAN
  // ASAN's intercepted allocator cannot handle huge allocations.  Cap each
  // allocation to kMaxTestAllocAsan.
  if (allocate_sz2 > rocrtst::kMaxTestAllocAsan)
    allocate_sz2 = (rocrtst::kMaxTestAllocAsan / gran_sz) * gran_sz;
#endif

  // Same zero-size case as the first allocation; memPtr1's guard frees it.
  if (allocate_sz2 == 0) {
    rocrtst::SkipCurrentTest(
        "no second allocation can be sized from the remaining availability");
    return;
  }

  // memPtr1 is released by its scope guard if this allocation fails.
  err = hsa_amd_memory_pool_allocate(pool, allocate_sz2, 0, &memPtr2);
  ASSERT_EQ(err, HSA_STATUS_SUCCESS);

  MAKE_NAMED_SCOPE_GUARD(memPtr2Guard, [&]() {
    EXPECT_SUCCESS(hsa_amd_memory_pool_free(memPtr2)) << "Cleanup of memPtr2 failed";
  });

  err = hsa_agent_get_info(ag, (hsa_agent_info_t)HSA_AMD_AGENT_INFO_MEMORY_AVAIL,
                            &ag_avail_memory_after);
  ASSERT_EQ(err, HSA_STATUS_SUCCESS);

  if (vram_accounted) {
    uint64_t vram_after_alloc2 = 0;
    ASSERT_TRUE(rocrtst::GetProcessVramUsage(ag, &vram_after_alloc2));
    ASSERT_GE(vram_after_alloc2, vram_after_alloc1 + allocate_sz2);
  }

  if (verbosity() > 0) {
    std::cout << "  Available memory before: " << ag_avail_memory_before << std::endl;
    std::cout << "         Memory allocated: " << allocate_sz1 << " + " << allocate_sz2
              << std::endl;
    std::cout << "   Available memory after: " << ag_avail_memory_after << std::endl;
  }

  // Dismiss each guard as soon as its free has been attempted, whatever the
  // status: the memory must not be handed to hsa_amd_memory_pool_free twice.
  err = hsa_amd_memory_pool_free(memPtr1);
  memPtr1Guard.Dismiss();
  ASSERT_EQ(err, HSA_STATUS_SUCCESS);

  err = hsa_amd_memory_pool_free(memPtr2);
  memPtr2Guard.Dismiss();
  ASSERT_EQ(err, HSA_STATUS_SUCCESS);

  DrainAsanQuarantine();

  err = hsa_agent_get_info(ag, (hsa_agent_info_t)HSA_AMD_AGENT_INFO_MEMORY_AVAIL,
                            &ag_avail_memory_after);
  ASSERT_EQ(err, HSA_STATUS_SUCCESS);

  // Everything this test allocated is released, so every byte KFD charged it
  // must have been refunded. Exact: the charge and the refund are the same
  // page-aligned figure, and no other process can move this counter.
  if (vram_accounted) {
    uint64_t vram_end = 0;
    ASSERT_TRUE(rocrtst::GetProcessVramUsage(ag, &vram_end));
    ASSERT_EQ(vram_end, vram_before)
        << "VRAM charged to this process before the test " << vram_before
        << ", after releasing everything " << vram_end << ".";
  }

  if (verbosity() > 0) {
    std::cout << "     Available memory end: " << ag_avail_memory_after << std::endl;
    std::cout << kSubTestSeparator << std::endl;
  }
}

void MemoryTest::MemAvailableTest(void) {
  hsa_status_t err;
  std::vector<std::shared_ptr<rocrtst::agent_pools_t>> agent_pools;

  PrintMemorySubtestHeader("Memory Available Allocation in Memory Pools");

  vram_skip_reported = false;
  err = rocrtst::GetAgentPools(&agent_pools);
  ASSERT_EQ(err, HSA_STATUS_SUCCESS);

  auto pool_idx = 0;
  for (auto a : agent_pools) {
    for (auto p : a->pools) {
      std::cout << "  Pool " << pool_idx++ << ":" << std::endl;
      MemAvailableTest(a->agent, p);
    }
  }
}

void MemoryTest::PointerInfoUserDataTest(void) {
  std::vector<std::shared_ptr<rocrtst::agent_pools_t>> agent_pools;

  PrintMemorySubtestHeader("Pointer info user data in Memory Pools");

  ASSERT_SUCCESS(rocrtst::GetAgentPools(&agent_pools));

  int tested = 0;
  for (auto a : agent_pools) {
    for (auto p : a->pools) {
      rocrtst::pool_info_t pool_i;
      ASSERT_SUCCESS(rocrtst::AcquirePoolInfo(p, &pool_i));
      if (!pool_i.alloc_allowed || !pool_i.alloc_granule) continue;

      void* ptr = nullptr;
      ASSERT_SUCCESS(hsa_amd_memory_pool_allocate(p, pool_i.alloc_granule, 0, &ptr));
      ASSERT_NE(ptr, nullptr);

      int first = 1;
      int second = 2;
      hsa_amd_pointer_info_t info = {};
      info.size = sizeof(info);

      // Freshly allocated memory carries no user data.
      ASSERT_SUCCESS(hsa_amd_pointer_info(ptr, &info, nullptr, nullptr, nullptr));
      EXPECT_EQ(info.type, HSA_EXT_POINTER_TYPE_HSA);
      EXPECT_EQ(info.userData, nullptr);

      ASSERT_SUCCESS(hsa_amd_pointer_info_set_userdata(ptr, &first));
      info = {};
      info.size = sizeof(info);
      ASSERT_SUCCESS(hsa_amd_pointer_info(ptr, &info, nullptr, nullptr, nullptr));
      EXPECT_EQ(info.userData, &first);

      // The last value written wins, and NULL clears it.
      ASSERT_SUCCESS(hsa_amd_pointer_info_set_userdata(ptr, &second));
      info = {};
      info.size = sizeof(info);
      ASSERT_SUCCESS(hsa_amd_pointer_info(ptr, &info, nullptr, nullptr, nullptr));
      EXPECT_EQ(info.userData, &second);

      ASSERT_SUCCESS(hsa_amd_pointer_info_set_userdata(ptr, nullptr));
      info = {};
      info.size = sizeof(info);
      ASSERT_SUCCESS(hsa_amd_pointer_info(ptr, &info, nullptr, nullptr, nullptr));
      EXPECT_EQ(info.userData, nullptr);

      // The accessible agent list is returned through the caller's allocator.
      uint32_t num_accessible = 0;
      hsa_agent_t* accessible = nullptr;
      info = {};
      info.size = sizeof(info);
      ASSERT_SUCCESS(hsa_amd_pointer_info(ptr, &info, malloc, &num_accessible, &accessible));
      if (num_accessible > 0) {
        EXPECT_NE(accessible, nullptr);
      }
      free(accessible);

      ASSERT_SUCCESS(hsa_amd_memory_pool_free(ptr));
      ++tested;
    }
  }
  ASSERT_GT(tested, 0);

  // Argument checks.
  EXPECT_EQ(hsa_amd_pointer_info_set_userdata(nullptr, &tested), HSA_STATUS_ERROR_INVALID_ARGUMENT);
  int stack_value = 0;
  EXPECT_EQ(hsa_amd_pointer_info_set_userdata(&stack_value, &tested),
            HSA_STATUS_ERROR_INVALID_ARGUMENT);
}

static hsa_amd_pointer_type_t PointerType(void* ptr) {
  hsa_amd_pointer_info_t info = {};
  info.size = sizeof(info);
  EXPECT_SUCCESS(hsa_amd_pointer_info(ptr, &info, nullptr, nullptr, nullptr));
  return info.type;
}

// Mirrors two CLR staging pins of different sizes at the same host pointer. As
// on the SVM path, unlock by host pointer counts the locks down and releases
// them together with the last one.
void MemoryTest::LockOverlapUnlockTest(void) {
  PrintMemorySubtestHeader("Overlapping locks of the same host pointer");

  const size_t page = sysconf(_SC_PAGESIZE);
  void* host = aligned_alloc(page, 2 * page);
  ASSERT_NE(host, nullptr);
  MAKE_SCOPE_GUARD([&]() { free(host); });

  hsa_agent_t gpu = *gpu_device1();
  void* big = nullptr;
  void* small = nullptr;
  ASSERT_SUCCESS(hsa_amd_memory_lock_to_pool(host, 2 * page, &gpu, 1, cpu_pool(), 0, &big));
  ASSERT_SUCCESS(hsa_amd_memory_lock_to_pool(host, page, &gpu, 1, cpu_pool(), 0, &small));
  const bool userptr = (big != host);
  if (userptr) EXPECT_NE(big, small);

  ASSERT_SUCCESS(hsa_amd_memory_unlock(host));
  if (userptr) {
    EXPECT_EQ(PointerType(small), HSA_EXT_POINTER_TYPE_LOCKED);
    EXPECT_EQ(PointerType(big), HSA_EXT_POINTER_TYPE_LOCKED);
    EXPECT_EQ(PointerType(host), HSA_EXT_POINTER_TYPE_LOCKED);
  }

  ASSERT_SUCCESS(hsa_amd_memory_unlock(host));
  EXPECT_EQ(PointerType(host), HSA_EXT_POINTER_TYPE_UNKNOWN);
  EXPECT_EQ(PointerType(big), HSA_EXT_POINTER_TYPE_UNKNOWN);
  EXPECT_EQ(PointerType(small), HSA_EXT_POINTER_TYPE_UNKNOWN);
}

#undef RET_IF_HSA_ERR
