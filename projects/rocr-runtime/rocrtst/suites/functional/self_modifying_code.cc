/*
 * Copyright © Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

/**
 * @file self_modifying_code.cc
 * @brief Rewrites a loaded kernel from the host and dispatches it again
 *
 * See self_modifying_code.h for what the test covers.
 */

#include "suites/functional/self_modifying_code.h"

#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif

#include <algorithm>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

#include "common/base_rocr_utils.h"
#include "common/common.h"
#include "common/helper_funcs.h"
#include "gtest/gtest.h"
#include "hsa/hsa.h"
#include "hsa/hsa_ext_amd.h"

namespace {

// Initial literal of the s_mov_b32 that the host rewrites. Keep in sync with
// self_modifying_code_kernels.cl.
const uint32_t kSmcMarker = 0x5ca1ab1e;

// Literal written by rewrite N is kRewriteBase + N.
const uint32_t kRewriteBase = 0xc0de0000;

// Byte offset of kernel_code_entry_byte_offset (int64_t) in the 64-byte
// kernel descriptor that kernel_object points to.
const size_t kKdCodeEntryOffset = 16;

// The rewritten literal is within the first instructions of the kernel.
const size_t kMaxScanWords = 64;

const uint32_t kWorkgroupSize = 64;

// The kernel is built for the targets where ROCr invalidates the code caches
// by address range. See self_modifying_code in the rocrtst CMakeLists.txt.
bool IsSupportedTarget(const std::string& gpu_name) {
  return gpu_name.compare(0, 6, "gfx125") == 0;
}

// Completes the host stores to device memory before the next dispatch.
void FlushHostStores() {
#if defined(__x86_64__) || defined(__i386__)
  _mm_sfence();
#endif
}

struct KernArgs {
  uint32_t* out;
  uint32_t invalidate;
};

struct Resources {
  hsa_queue_t* queue = nullptr;
  hsa_signal_t signal = {0};
  uint32_t* out = nullptr;
  void* kernargs = nullptr;

  ~Resources() {
    // Destroy the queue first so nothing is in flight when the buffers go.
    if (queue != nullptr) hsa_queue_destroy(queue);
    if (signal.handle != 0) hsa_signal_destroy(signal);
    if (kernargs != nullptr) hsa_amd_memory_pool_free(kernargs);
    if (out != nullptr) hsa_amd_memory_pool_free(out);
  }
};

// Host range of the allocation that holds addr, or false if the host cannot
// access it.
bool HostRange(const void* addr, const uint8_t** begin, const uint8_t** end) {
  hsa_amd_pointer_info_t info;
  memset(&info, 0, sizeof(info));
  info.size = sizeof(info);
  hsa_status_t err =
      hsa_amd_pointer_info(const_cast<void*>(addr), &info, nullptr, nullptr, nullptr);
  // hostBaseAddress is set for every allocation, so also require the allocation's own
  // host-access flag. A HostAccess=0 buffer is mapped PROT_NONE at that address.
  if (err != HSA_STATUS_SUCCESS || info.hostBaseAddress == nullptr ||
      (info.alloc_flags & HSA_AMD_POINTER_INFO_ALLOC_FLAG_HOST_ACCESS) == 0)
    return false;
  *begin = static_cast<const uint8_t*>(info.hostBaseAddress);
  *end = *begin + info.sizeInBytes;
  return *begin <= addr && addr < *end;
}

}  // namespace

SelfModifyingCodeTest::SelfModifyingCodeTest() : TestBase() {
  set_num_iteration(1);
  set_title("ROCr Self-Modifying Kernel Code Test");
  set_description(
      "Rewrites one instruction of a loaded kernel from the host between "
      "dispatches and checks that every work item runs the new instruction. "
      "The kernel invalidates the instruction cache with s_icache_inv, unless "
      "the test variant turns that off.");
  set_kernel_file_name("self_modifying_code_kernels.hsaco");
}

SelfModifyingCodeTest::~SelfModifyingCodeTest() {}

void SelfModifyingCodeTest::SetUp() {
  hsa_status_t err;

  TestBase::SetUp();
  if (test_skipped_) return;

  err = rocrtst::SetDefaultAgents(this);
  ASSERT_EQ(HSA_STATUS_SUCCESS, err);

  err = rocrtst::SetPoolsTypical(this);
  ASSERT_EQ(HSA_STATUS_SUCCESS, err);
}

void SelfModifyingCodeTest::Run() {
  if (!rocrtst::CheckProfile(this)) {
    return;
  }
  TestBase::Run();
}

void SelfModifyingCodeTest::DisplayTestInfo() { TestBase::DisplayTestInfo(); }

void SelfModifyingCodeTest::DisplayResults() const {
  if (!rocrtst::CheckProfile(this)) {
    return;
  }
  TestBase::DisplayResults();
}

void SelfModifyingCodeTest::Close() { TestBase::Close(); }

bool SelfModifyingCodeTest::RunOnAgent(hsa_agent_t cpu_agent, hsa_agent_t gpu_agent,
                                       bool invalidate, bool* skipped) {
  hsa_status_t err;
  Resources res;

  const bool emu = rocrtst::isEmuModeEnabled();
  const uint32_t num_work_items = kWorkgroupSize * (emu ? 16 : 1024);
  const uint32_t num_rewrites = emu ? 4 : 32;
  const uint64_t timeout_ns = (emu ? 600ULL : 60ULL) * 1000000000ULL;

  char gpu_name[64] = {0};
  hsa_agent_get_info(gpu_agent, HSA_AGENT_INFO_NAME, gpu_name);
  std::cout << "  Rewriting self_modifying_code on " << gpu_name
            << " (s_icache_inv: " << (invalidate ? "yes" : "no") << ")... ";

  auto fail = [](const std::string& why) {
    std::cout << "FAILED (" << why << ")" << std::endl;
    return false;
  };
  // Without a host mapping of device memory the host cannot rewrite the code.
  auto skip = [&](const std::string& why) {
    std::cout << "SKIPPED (" << why << ")" << std::endl;
    *skipped = true;
    return true;
  };

  uint32_t queue_size = 0;
  err = hsa_agent_get_info(gpu_agent, HSA_AGENT_INFO_QUEUE_MAX_SIZE, &queue_size);
  if (err != HSA_STATUS_SUCCESS) return fail("cannot get queue size");

  err = hsa_queue_create(gpu_agent, queue_size, HSA_QUEUE_TYPE_SINGLE, nullptr, nullptr, 0, 0,
                         &res.queue);
  if (err != HSA_STATUS_SUCCESS) return fail("cannot create queue");

  err = hsa_signal_create(1, 0, nullptr, &res.signal);
  if (err != HSA_STATUS_SUCCESS) return fail("cannot create signal");

  // Both callbacks leave the pool untouched when nothing matches.
  hsa_amd_memory_pool_t kernarg_pool = {0};
  err = hsa_amd_agent_iterate_memory_pools(cpu_agent, rocrtst::GetKernArgMemoryPool, &kernarg_pool);
  if (err != HSA_STATUS_SUCCESS || kernarg_pool.handle == 0) return fail("no kernarg pool");

  hsa_amd_memory_pool_t global_pool = {0};
  err = hsa_amd_agent_iterate_memory_pools(cpu_agent, rocrtst::GetGlobalMemoryPool, &global_pool);
  if (err != HSA_STATUS_SUCCESS || global_pool.handle == 0) return fail("no global pool");

  const size_t out_size = num_work_items * sizeof(uint32_t);
  err = hsa_amd_memory_pool_allocate(global_pool, out_size, 0, reinterpret_cast<void**>(&res.out));
  if (err != HSA_STATUS_SUCCESS) return fail("cannot allocate output buffer");
  err = hsa_amd_agents_allow_access(1, &gpu_agent, nullptr, res.out);
  if (err != HSA_STATUS_SUCCESS) return fail("cannot allow GPU access to output buffer");

  set_kernel_name("self_modifying_code");
  err = rocrtst::LoadKernelFromObjFile(this, &gpu_agent);
  if (err != HSA_STATUS_SUCCESS) return fail("cannot load kernel");

  // The kernel takes hidden arguments after the declared ones.
  const size_t kernarg_bytes = std::max<size_t>(kernarg_size(), sizeof(KernArgs));
  err = hsa_amd_memory_pool_allocate(kernarg_pool, kernarg_bytes, 0, &res.kernargs);
  if (err != HSA_STATUS_SUCCESS) return fail("cannot allocate kernargs");
  err = hsa_amd_agents_allow_access(1, &gpu_agent, nullptr, res.kernargs);
  if (err != HSA_STATUS_SUCCESS) return fail("cannot allow GPU access to kernargs");
  memset(res.kernargs, 0, kernarg_bytes);
  KernArgs* args = static_cast<KernArgs*>(res.kernargs);
  args->out = res.out;
  args->invalidate = invalidate ? 1 : 0;

  // Find the literal in the loaded kernel. The loader places code in device
  // memory, which the host reaches only when that memory is host mapped.
  const uint8_t* kd = reinterpret_cast<const uint8_t*>(kernel_object());
  const uint8_t* begin = nullptr;
  const uint8_t* end = nullptr;
  if (!HostRange(kd, &begin, &end) || kd + kKdCodeEntryOffset + sizeof(int64_t) > end)
    return skip("kernel descriptor is not host accessible");
  int64_t entry_offset;
  memcpy(&entry_offset, kd + kKdCodeEntryOffset, sizeof(entry_offset));
  const uint8_t* entry = kd + entry_offset;
  if (!HostRange(entry, &begin, &end)) return skip("kernel code is not host accessible");

  volatile uint32_t* site = nullptr;
  for (size_t i = 0; i < kMaxScanWords && entry + (i + 1) * sizeof(uint32_t) <= end; ++i) {
    uint32_t word;
    memcpy(&word, entry + i * sizeof(uint32_t), sizeof(word));
    if (word == kSmcMarker) {
      site = reinterpret_cast<volatile uint32_t*>(const_cast<uint8_t*>(entry)) + i;
      break;
    }
  }
  if (site == nullptr) return fail("rewritable literal not found in the kernel");

  // Dispatch 0 runs the kernel as loaded. Each later dispatch follows a rewrite.
  for (uint32_t pass = 0; pass <= num_rewrites; ++pass) {
    const uint32_t expected = (pass == 0) ? kSmcMarker : kRewriteBase + pass;
    if (pass != 0) {
      *site = expected;
      FlushHostStores();
      if (*site != expected) return fail("host store to kernel code did not read back");
    }
    memset(res.out, 0, out_size);
    hsa_signal_store_relaxed(res.signal, 1);

    hsa_kernel_dispatch_packet_t aql;
    memset(&aql, 0, sizeof(aql));
    aql.setup = 1;
    aql.workgroup_size_x = kWorkgroupSize;
    aql.workgroup_size_y = 1;
    aql.workgroup_size_z = 1;
    aql.grid_size_x = num_work_items;
    aql.grid_size_y = 1;
    aql.grid_size_z = 1;
    aql.private_segment_size = private_segment_size();
    aql.group_segment_size = group_segment_size();
    aql.kernel_object = kernel_object();
    aql.kernarg_address = res.kernargs;
    aql.completion_signal = res.signal;

    const uint32_t queue_mask = res.queue->size - 1;
    const uint64_t index = hsa_queue_load_write_index_relaxed(res.queue);
    hsa_queue_store_write_index_relaxed(res.queue, index + 1);
    hsa_kernel_dispatch_packet_t* packet =
        static_cast<hsa_kernel_dispatch_packet_t*>(res.queue->base_address) + (index & queue_mask);
    // Everything but the header first, then the header to make the packet valid.
    memcpy(reinterpret_cast<char*>(packet) + 4, reinterpret_cast<char*>(&aql) + 4, sizeof(aql) - 4);
    uint32_t header = HSA_PACKET_TYPE_KERNEL_DISPATCH;
    header |= HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_ACQUIRE_FENCE_SCOPE;
    header |= HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_RELEASE_FENCE_SCOPE;
    __atomic_store_n(reinterpret_cast<uint32_t*>(packet), header | (aql.setup << 16),
                     __ATOMIC_RELEASE);
    hsa_signal_store_relaxed(res.queue->doorbell_signal, index);

    if (hsa_signal_wait_scacquire(res.signal, HSA_SIGNAL_CONDITION_LT, 1, timeout_ns,
                                  HSA_WAIT_STATE_BLOCKED) != 0)
      return fail("dispatch " + std::to_string(pass) + " did not complete");

    uint32_t wrong = 0;
    uint32_t first_wrong = 0;
    for (uint32_t i = 0; i < num_work_items; ++i) {
      if (res.out[i] != expected) {
        if (wrong == 0) first_wrong = res.out[i];
        ++wrong;
      }
    }
    if (wrong != 0) {
      std::cout << "FAILED (dispatch " << pass << ": " << wrong << " of " << num_work_items
                << " work items reported a literal other than 0x" << std::hex << expected
                << ", first 0x" << first_wrong << std::dec << ")" << std::endl;
      return false;
    }
  }

  std::cout << "PASSED (" << num_rewrites << " rewrites, " << num_work_items << " work items each)"
            << std::endl;
  return true;
}

void SelfModifyingCodeTest::RunOnAllGPUs(bool invalidate) {
  hsa_status_t err;

  std::vector<hsa_agent_t> cpus;
  err = hsa_iterate_agents(rocrtst::IterateCPUAgents, &cpus);
  ASSERT_EQ(err, HSA_STATUS_SUCCESS);
  ASSERT_GT(cpus.size(), 0u);

  std::vector<hsa_agent_t> gpus;
  err = hsa_iterate_agents(rocrtst::IterateGPUAgents, &gpus);
  ASSERT_EQ(err, HSA_STATUS_SUCCESS);
  ASSERT_GT(gpus.size(), 0u);

  size_t gpus_tested = 0;
  size_t gpus_failed = 0;
  for (size_t i = 0; i < gpus.size(); ++i) {
    char gpu_name[64] = {0};
    hsa_agent_get_info(gpus[i], HSA_AGENT_INFO_NAME, gpu_name);
    if (!IsSupportedTarget(gpu_name)) continue;
    bool skipped = false;
    if (!RunOnAgent(cpus[0], gpus[i], invalidate, &skipped)) ++gpus_failed;
    if (!skipped) ++gpus_tested;
  }

  if (gpus_tested == 0) {
    rocrtst::SkipCurrentTest("no gfx125x GPU with host-accessible kernel code");
    return;
  }

  EXPECT_EQ(0u, gpus_failed) << "Rewritten kernel code was not executed on one or more GPUs";
}

void SelfModifyingCodeTest::TestRewriteWithICacheInv() { RunOnAllGPUs(true); }

void SelfModifyingCodeTest::TestRewriteWithoutICacheInv() { RunOnAllGPUs(false); }
