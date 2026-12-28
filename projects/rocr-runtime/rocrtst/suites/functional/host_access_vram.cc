/*
 * Copyright © Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>

#include "suites/functional/host_access_vram.h"
#include "common/base_rocr_utils.h"
#include "common/common.h"
#include "gtest/gtest.h"
#include "hsa/hsa.h"
#include "hsa/hsa_ext_amd.h"

namespace {

constexpr size_t kAllocSize = 64 * 1024;
constexpr int kNumElements = 64;    // One workgroup.
constexpr int kNumDispatches = 8;
constexpr std::chrono::seconds kDispatchTimeout(5);

// Arguments of vector_copy(a, b, c): b[i] = a[i].
struct CopyArgs {
  const int* a;
  int* b;
  int* c;
};

// The general coarse-grained device pool of a GPU agent: the pool CLR
// allocates kernel argument buffers from. The device kernarg pool reports no
// grain flag, so it is not selected here.
hsa_status_t FindCoarseDevicePool(hsa_amd_memory_pool_t pool, void* data) {
  hsa_amd_segment_t segment;
  hsa_status_t err = hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_SEGMENT, &segment);
  if (err != HSA_STATUS_SUCCESS) return err;
  if (segment != HSA_AMD_SEGMENT_GLOBAL) return HSA_STATUS_SUCCESS;

  bool alloc_allowed = false;
  err = hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_RUNTIME_ALLOC_ALLOWED,
                                     &alloc_allowed);
  if (err != HSA_STATUS_SUCCESS) return err;
  if (!alloc_allowed) return HSA_STATUS_SUCCESS;

  uint32_t flags = 0;
  err = hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS, &flags);
  if (err != HSA_STATUS_SUCCESS) return err;
  if ((flags & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_COARSE_GRAINED) == 0) return HSA_STATUS_SUCCESS;

  *static_cast<hsa_amd_memory_pool_t*>(data) = pool;
  return HSA_STATUS_INFO_BREAK;
}

bool GetCoarseDevicePool(hsa_agent_t gpu, hsa_amd_memory_pool_t* pool) {
  pool->handle = 0;
  return hsa_amd_agent_iterate_memory_pools(gpu, FindCoarseDevicePool, pool) ==
             HSA_STATUS_INFO_BREAK &&
         pool->handle != 0;
}

bool HostAccessSupported(hsa_amd_memory_pool_t pool) {
  bool supported = false;
  hsa_status_t err = hsa_amd_memory_pool_get_info(
      pool, HSA_AMD_MEMORY_POOL_INFO_HOST_ACCESS_ALLOC_SUPPORTED, &supported);
  EXPECT_EQ(err, HSA_STATUS_SUCCESS);
  return err == HSA_STATUS_SUCCESS && supported;
}

// The allocation lives in device memory: ROCr reports the GPU as its owner.
void ExpectOwnedByGpu(void* ptr, hsa_agent_t gpu, const char* what) {
  hsa_amd_pointer_info_t info = {};
  info.size = sizeof(info);
  ASSERT_EQ(hsa_amd_pointer_info(ptr, &info, nullptr, nullptr, nullptr), HSA_STATUS_SUCCESS);
  EXPECT_EQ(info.type, HSA_EXT_POINTER_TYPE_HSA) << what;
  EXPECT_EQ(info.agentOwner.handle, gpu.handle) << what << " is not owned by the GPU";
  EXPECT_NE(info.global_flags & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_COARSE_GRAINED, 0u) << what;
}

}  // namespace

HostAccessVram::HostAccessVram() : TestBase() {
  set_num_iteration(1);
  set_title("RocR Host-Access VRAM Test");
  set_description(
      "Validates HSA_AMD_MEMORY_POOL_HOST_ACCESS_FLAG: allocations land in device memory, "
      "are directly accessible by the CPU, and work as kernel argument buffers.");
}

HostAccessVram::~HostAccessVram() {}

void HostAccessVram::SetUp(void) {
  TestBase::SetUp();  // Applies platform filtering; must be called.
  if (test_skipped_) return;

  hsa_status_t err = rocrtst::SetDefaultAgents(this);
  ASSERT_EQ(HSA_STATUS_SUCCESS, err);
  err = rocrtst::SetPoolsTypical(this);
  ASSERT_EQ(HSA_STATUS_SUCCESS, err);
}

void HostAccessVram::Run(void) {
  if (!rocrtst::CheckProfile(this)) return;
  TestBase::Run();
}

void HostAccessVram::DisplayTestInfo(void) { TestBase::DisplayTestInfo(); }

void HostAccessVram::DisplayResults(void) const {
  if (!rocrtst::CheckProfile(this)) return;
}

void HostAccessVram::Close(void) { TestBase::Close(); }

void HostAccessVram::AllocTest(void) {
  std::vector<hsa_agent_t> cpus;
  ASSERT_EQ(hsa_iterate_agents(rocrtst::IterateCPUAgents, &cpus), HSA_STATUS_SUCCESS);
  ASSERT_GT(cpus.size(), 0u);

  std::vector<hsa_agent_t> gpus;
  ASSERT_EQ(hsa_iterate_agents(rocrtst::IterateGPUAgents, &gpus), HSA_STATUS_SUCCESS);
  if (gpus.empty()) {
    rocrtst::SkipCurrentTest("No GPU agents");
    return;
  }

  // On system memory the flag is a no-op: it is host accessible already.
  hsa_amd_memory_pool_t sys_pool;
  ASSERT_EQ(hsa_amd_agent_iterate_memory_pools(cpus[0], rocrtst::GetGlobalMemoryPool, &sys_pool),
            HSA_STATUS_SUCCESS);
  void* sys_ptr = nullptr;
  EXPECT_EQ(hsa_amd_memory_pool_allocate(sys_pool, kAllocSize,
                                         HSA_AMD_MEMORY_POOL_HOST_ACCESS_FLAG, &sys_ptr),
            HSA_STATUS_SUCCESS);
  if (sys_ptr != nullptr) {
    ASSERT_EQ(hsa_amd_memory_pool_free(sys_ptr), HSA_STATUS_SUCCESS);
  }

  size_t exercised = 0;
  for (size_t g = 0; g < gpus.size(); ++g) {
    hsa_amd_memory_pool_t pool;
    if (!GetCoarseDevicePool(gpus[g], &pool)) {
      if (verbosity() > 0)
        std::cout << "  GPU " << g << ": no coarse-grained device pool, not tested" << std::endl;
      continue;
    }
    ++exercised;

    const bool supported = HostAccessSupported(pool);
    void* ptr = nullptr;
    const hsa_status_t err =
        hsa_amd_memory_pool_allocate(pool, kAllocSize, HSA_AMD_MEMORY_POOL_HOST_ACCESS_FLAG, &ptr);

    if (!supported) {
      EXPECT_EQ(err, HSA_STATUS_ERROR_INVALID_ARGUMENT)
          << "GPU " << g << ": the flag must be rejected where it is not supported";
      if (ptr != nullptr) hsa_amd_memory_pool_free(ptr);
      if (verbosity() > 0)
        std::cout << "  GPU " << g << ": host-access VRAM not supported, rejection checked"
                  << std::endl;
      continue;
    }

    // Supported pools can still run out of CPU-visible VRAM, but a single
    // small allocation at test start is expected to fit.
    ASSERT_EQ(err, HSA_STATUS_SUCCESS) << "GPU " << g;
    ASSERT_NE(ptr, nullptr);
    ExpectOwnedByGpu(ptr, gpus[g], "host-access allocation");

    // Direct CPU access, with no hsa_amd_agents_allow_access for the CPU.
    volatile uint32_t* words = static_cast<volatile uint32_t*>(ptr);
    const size_t n = kAllocSize / sizeof(uint32_t);
    for (size_t i = 0; i < n; ++i) words[i] = static_cast<uint32_t>(i * 2654435761u) ^ 0x5A5A5A5Au;
    size_t mismatches = 0;
    for (size_t i = 0; i < n; ++i)
      mismatches += words[i] != (static_cast<uint32_t>(i * 2654435761u) ^ 0x5A5A5A5Au);
    EXPECT_EQ(mismatches, 0u) << "GPU " << g << ": CPU read back differs from what it wrote";

    if (verbosity() > 0) {
      std::cout << "  GPU " << g << ": host-access allocation at " << ptr << " owned by the GPU"
                << std::endl;
    }
    ASSERT_EQ(hsa_amd_memory_pool_free(ptr), HSA_STATUS_SUCCESS);
  }
  if (exercised == 0) rocrtst::SkipCurrentTest("No GPU has a coarse-grained device pool");
}

void HostAccessVram::KernargDispatchTest(void) {
  std::vector<hsa_agent_t> cpus;
  ASSERT_EQ(hsa_iterate_agents(rocrtst::IterateCPUAgents, &cpus), HSA_STATUS_SUCCESS);
  ASSERT_GT(cpus.size(), 0u);

  std::vector<hsa_agent_t> gpus;
  ASSERT_EQ(hsa_iterate_agents(rocrtst::IterateGPUAgents, &gpus), HSA_STATUS_SUCCESS);
  if (gpus.empty()) {
    rocrtst::SkipCurrentTest("No GPU agents");
    return;
  }

  // A GPU without host-access VRAM has nothing to dispatch; if none has it, record a skip so the
  // run shows in the end-of-run summary instead of passing with nothing tested.
  size_t exercised = 0;
  for (size_t g = 0; g < gpus.size(); ++g) {
    hsa_amd_memory_pool_t pool;
    if (!GetCoarseDevicePool(gpus[g], &pool) || !HostAccessSupported(pool)) {
      if (verbosity() > 0)
        std::cout << "  GPU " << g << ": host-access VRAM not supported, not tested" << std::endl;
      continue;
    }
    KernargDispatch(cpus[0], gpus[g], pool);
    ++exercised;
  }
  if (exercised == 0) rocrtst::SkipCurrentTest("No GPU supports host-access VRAM");
}

void HostAccessVram::KernargDispatch(hsa_agent_t cpu, hsa_agent_t gpu,
                                     hsa_amd_memory_pool_t device_pool) {
  hsa_status_t err;

  set_kernel_file_name("vector_copy_kernels.hsaco");
  set_kernel_name("vector_copy");
  ASSERT_EQ(rocrtst::LoadKernelFromObjFile(this, &gpu), HSA_STATUS_SUCCESS);

  // Kernel arguments in host-access device memory. Executable, as CLR requests
  // for kernel argument buffers (the CP enforces execute permission on newer
  // hardware). Sized from the kernel so the hidden arguments after CopyArgs
  // are covered and can be zeroed.
  const size_t kernarg_bytes = std::max<size_t>(kernarg_size(), sizeof(CopyArgs));
  void* kernargs = nullptr;
  err = hsa_amd_memory_pool_allocate(
      device_pool, kernarg_bytes,
      HSA_AMD_MEMORY_POOL_HOST_ACCESS_FLAG | HSA_AMD_MEMORY_POOL_EXECUTABLE_FLAG, &kernargs);
  ASSERT_EQ(err, HSA_STATUS_SUCCESS);
  ExpectOwnedByGpu(kernargs, gpu, "kernel argument buffer");

  // Sources and destination in system memory, verified by the CPU.
  hsa_amd_memory_pool_t sys_pool;
  ASSERT_EQ(hsa_amd_agent_iterate_memory_pools(cpu, rocrtst::GetGlobalMemoryPool, &sys_pool),
            HSA_STATUS_SUCCESS);
  const size_t buf_bytes = kNumElements * sizeof(int);
  std::vector<int*> srcs(kNumDispatches, nullptr);
  for (int k = 0; k < kNumDispatches; ++k) {
    ASSERT_EQ(hsa_amd_memory_pool_allocate(sys_pool, buf_bytes, 0,
                                           reinterpret_cast<void**>(&srcs[k])),
              HSA_STATUS_SUCCESS);
    ASSERT_EQ(hsa_amd_agents_allow_access(1, &gpu, nullptr, srcs[k]), HSA_STATUS_SUCCESS);
    for (int i = 0; i < kNumElements; ++i) srcs[k][i] = (k + 1) * 1000 + i;
  }
  int* dst = nullptr;
  ASSERT_EQ(hsa_amd_memory_pool_allocate(sys_pool, buf_bytes, 0, reinterpret_cast<void**>(&dst)),
            HSA_STATUS_SUCCESS);
  ASSERT_EQ(hsa_amd_agents_allow_access(1, &gpu, nullptr, dst), HSA_STATUS_SUCCESS);

  hsa_queue_t* queue = nullptr;
  ASSERT_EQ(hsa_queue_create(gpu, 64, HSA_QUEUE_TYPE_SINGLE, nullptr, nullptr, 0, 0, &queue),
            HSA_STATUS_SUCCESS);
  hsa_signal_t done;
  ASSERT_EQ(hsa_signal_create(1, 0, nullptr, &done), HSA_STATUS_SUCCESS);

  uint64_t timestamp_freq = 0;
  ASSERT_EQ(hsa_system_get_info(HSA_SYSTEM_INFO_TIMESTAMP_FREQUENCY, &timestamp_freq),
            HSA_STATUS_SUCCESS);
  const uint64_t wait_hint = timestamp_freq * kDispatchTimeout.count();

  memset(kernargs, 0, kernarg_bytes);
  CopyArgs* args = static_cast<CopyArgs*>(kernargs);

  for (int k = 0; k < kNumDispatches; ++k) {
    memset(dst, 0, buf_bytes);

    // Rewrite the same device buffer for every dispatch.
    args->a = srcs[k];
    args->b = dst;
    args->c = nullptr;
    // The CPU writes reach VRAM as posted PCIe writes, while the packet is in
    // system memory. Reading back flushes the writes ahead of the dispatch.
    std::atomic_thread_fence(std::memory_order_seq_cst);
    const int* read_back = *reinterpret_cast<const int* const volatile*>(&args->a);
    ASSERT_EQ(read_back, srcs[k]);

    hsa_kernel_dispatch_packet_t pkt;
    memset(&pkt, 0, sizeof(pkt));
    pkt.workgroup_size_x = kNumElements;
    pkt.workgroup_size_y = 1;
    pkt.workgroup_size_z = 1;
    pkt.grid_size_x = kNumElements;
    pkt.grid_size_y = 1;
    pkt.grid_size_z = 1;
    pkt.private_segment_size = private_segment_size();
    pkt.group_segment_size = group_segment_size();
    pkt.kernel_object = kernel_object();
    pkt.kernarg_address = kernargs;
    pkt.completion_signal = done;
    hsa_signal_store_relaxed(done, 1);

    const uint64_t index = hsa_queue_add_write_index_relaxed(queue, 1);
    rocrtst::WriteAQLToQueueLoc(queue, index, &pkt);
    hsa_kernel_dispatch_packet_t* slot =
        &reinterpret_cast<hsa_kernel_dispatch_packet_t*>(queue->base_address)[index &
                                                                              (queue->size - 1)];
    rocrtst::AtomicSetPacketHeader(
        (HSA_PACKET_TYPE_KERNEL_DISPATCH << HSA_PACKET_HEADER_TYPE) |
            (HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_ACQUIRE_FENCE_SCOPE) |
            (HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_RELEASE_FENCE_SCOPE),
        1 << HSA_KERNEL_DISPATCH_PACKET_SETUP_DIMENSIONS, slot);
    hsa_signal_store_screlease(queue->doorbell_signal, index);

    // Bounded wait: a dispatch that reads bad kernel arguments may never
    // retire, and that must fail the test rather than hang it. The timeout is
    // only a hint, so loop until the deadline.
    const auto deadline = std::chrono::steady_clock::now() + kDispatchTimeout;
    hsa_signal_value_t value = 1;
    while (value != 0 && std::chrono::steady_clock::now() < deadline) {
      value = hsa_signal_wait_scacquire(done, HSA_SIGNAL_CONDITION_LT, 1, wait_hint,
                                        HSA_WAIT_STATE_BLOCKED);
    }
    if (value != 0) {
      ADD_FAILURE() << "dispatch " << k << " did not complete within "
                    << kDispatchTimeout.count() << " s";
      break;
    }

    int wrong = 0;
    for (int i = 0; i < kNumElements; ++i) wrong += dst[i] != srcs[k][i];
    EXPECT_EQ(wrong, 0) << "dispatch " << k << " did not see its own kernel arguments";
  }

  if (verbosity() > 0) {
    std::cout << "  " << kNumDispatches << " dispatches with kernel arguments in host-access "
              << "VRAM at " << kernargs << std::endl;
  }

  // After a timeout the dispatch may still be running: it writes `done` and reads the buffers.
  // Destroy the queue first so nothing on the GPU still references them when they are released.
  ASSERT_EQ(hsa_queue_destroy(queue), HSA_STATUS_SUCCESS);
  ASSERT_EQ(hsa_signal_destroy(done), HSA_STATUS_SUCCESS);
  for (int* s : srcs) ASSERT_EQ(hsa_amd_memory_pool_free(s), HSA_STATUS_SUCCESS);
  ASSERT_EQ(hsa_amd_memory_pool_free(dst), HSA_STATUS_SUCCESS);
  ASSERT_EQ(hsa_amd_memory_pool_free(kernargs), HSA_STATUS_SUCCESS);
}
