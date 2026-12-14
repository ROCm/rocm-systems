/*
 * =============================================================================
 *   ROC Runtime Conformance Release License
 * =============================================================================
 * The University of Illinois/NCSA
 * Open Source License (NCSA)
 *
 * Copyright (c) 2025, Advanced Micro Devices, Inc.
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


#include <sys/mman.h>
#include <fcntl.h>
#include <algorithm>
#include <iostream>
#include <vector>
#include <memory>
#include <sys/socket.h>
#include <chrono>
#include <thread>

#include "suites/functional/svm_memory.h"
#include "common/base_rocr_utils.h"
#include "common/common.h"
#include "common/helper_funcs.h"
#include "common/hsatimer.h"
//#include "common/concurrent_utils.h"
#include "gtest/gtest.h"
#include "hsa/hsa.h"

namespace {
// Upper bound on how long these tests wait for one asynchronous SVM operation
// to signal completion.
constexpr uint64_t kSvmWaitTimeoutSeconds = 120;

// Hint passed to hsa_signal_wait_scacquire. The HSA timeout argument is only a
// hint, so the real deadline is enforced against steady_clock below; this just
// bounds how long any single call may block before the deadline is rechecked.
constexpr uint64_t kSvmWaitHintTicks = 1000000;

// Wait for `signal` to drop below 1. Returns false if that has not happened
// within kSvmWaitTimeoutSeconds.
//
// These waits previously passed a timeout of (uint64_t)-1 together with
// HSA_WAIT_STATE_ACTIVE, which never gives up and never sleeps in the kernel.
// An operation that never completed therefore turned into an unbounded
// busy-spin instead of a test failure: the process stays in state R at close
// to 100 percent of one core, where neither a D-state check nor the kernel
// hung-task detector can see it. HSA_WAIT_STATE_ACTIVE is kept because some of
// these tests measure latency and must not sleep.
bool WaitForSvmCompletion(hsa_signal_t signal) {
  const auto deadline = std::chrono::steady_clock::now() +
                        std::chrono::seconds(kSvmWaitTimeoutSeconds);
  while (hsa_signal_wait_scacquire(signal, HSA_SIGNAL_CONDITION_LT, 1,
                                   kSvmWaitHintTicks, HSA_WAIT_STATE_ACTIVE)) {
    if (std::chrono::steady_clock::now() >= deadline) {
      return false;
    }
  }
  return true;
}
}  // namespace

// Wrap printf to add first or second process indicator
#define PROCESS_LOG(format, ...)                                                                   \
  {                                                                                                \
    if (verbosity() >= VERBOSE_STANDARD || !parentProcess_) {                                      \
      fprintf(stdout, "line:%d P%u: " format, __LINE__, static_cast<int>(!parentProcess_),         \
              ##__VA_ARGS__);                                                                      \
    }                                                                                              \
  }

// Fork safe ASSERT_EQ.
#define MSG(y, msg, ...) msg
#define Y(y, ...) y

#define FORK_ASSERT_EQ(x, ...)                                                                     \
  if ((x) != (Y(__VA_ARGS__))) {                                                                   \
    if ((x) != (Y(__VA_ARGS__))) {                                                                 \
      std::cout << MSG(__VA_ARGS__, "");                                                           \
      if (parentProcess_) {                                                                        \
        shared_->parent_status = -1;                                                               \
      } else {                                                                                     \
        shared_->child_status = -1;                                                                \
      }                                                                                            \
      ASSERT_EQ(x, Y(__VA_ARGS__));                                                                \
    }                                                                                              \
  }

static const char kSubTestSeparator[] = "  **************************";

static void PrintMemorySubtestHeader(const char* header) {
  std::cout << "  *** Virtual Memory Functional Subtest: " << header << " ***" << std::endl;
}

SvmMemoryTestBasic::SvmMemoryTestBasic(void) : TestBase() {
  set_title("ROCr SVM Memory Basic Tests");
  set_description(" Tests SVM memory API functions");
}

SvmMemoryTestBasic::~SvmMemoryTestBasic(void) {}

// Test to check that GPU can read and write to SVM memory.
void SvmMemoryTestBasic::TestCreateDestroy(hsa_agent_t agent, hsa_amd_memory_pool_t pool) {
  hsa_agent_t* agents_accessible;
  hsa_amd_pointer_info_t ptrInfo = {};
  uint32_t num_agents_accessible = 0;
  std::vector<hsa_agent_t> gpus;
  rocrtst::pool_info_t pool_i;
  hsa_device_type_t ag_type;
  char ag_name[64];
  void* addressRange;
  hsa_status_t err;
  hsa_agent_t cpu_agent;

  typedef struct __attribute__((aligned(16))) args_t {
    int* a;
    int* b;
    int* c;
  } args;
  args* kernArgs = NULL;

  static const int kMemoryAllocSize = 1024;

  ASSERT_SUCCESS(hsa_agent_get_info(agent, HSA_AGENT_INFO_DEVICE, &ag_type));
  ASSERT_SUCCESS(hsa_agent_get_info(agent, (hsa_agent_info_t)HSA_AMD_AGENT_INFO_NEAREST_CPU, &cpu_agent));

  ASSERT_SUCCESS(rocrtst::AcquirePoolInfo(pool, &pool_i));

  if (ag_type != HSA_DEVICE_TYPE_GPU || !pool_i.alloc_allowed) return;

  hsa_queue_t* queue = NULL;  // command queue
  hsa_signal_t signal = {0};  // completion signal

  /* Create a queue to enqueue kernel */
  // get queue size
  uint32_t queue_size = 0;
  ASSERT_SUCCESS(hsa_agent_get_info(agent, HSA_AGENT_INFO_QUEUE_MAX_SIZE, &queue_size));

  // create queue
  ASSERT_SUCCESS(
      hsa_queue_create(agent, queue_size, HSA_QUEUE_TYPE_MULTI, NULL, NULL, 0, 0, &queue));

  // Find a memory pool that supports kernel arguments.
  hsa_amd_memory_pool_t kernarg_pool;
  ASSERT_SUCCESS(
      hsa_amd_agent_iterate_memory_pools(cpu_agent, rocrtst::GetKernArgMemoryPool, &kernarg_pool));

  struct host_data_t {
    int data[kMemoryAllocSize * 4];
    int dup_data[kMemoryAllocSize * 4];
    int result[kMemoryAllocSize * 4];
  };

  struct dev_data_t {
    int result[kMemoryAllocSize * 4];
  };

  struct host_data_t* host_data = NULL;
  struct dev_data_t* dev_data = NULL;

  /* Set up host_data */
  ASSERT_SUCCESS(hsa_amd_vmem_address_reserve((void**)&host_data, sizeof(host_data_t), 0, HSA_AMD_VMEM_ADDRESS_NO_REGISTER));
  ASSERT_NE(host_data, nullptr);

  /* Verify that pointer info for unmapped VA's return expected values */
  ptrInfo.size = sizeof(ptrInfo);
  ASSERT_SUCCESS(hsa_amd_pointer_info(host_data, &ptrInfo, nullptr, nullptr, nullptr));
  ASSERT_EQ(ptrInfo.type, HSA_EXT_POINTER_TYPE_RESERVED_ADDR);
  ASSERT_EQ(ptrInfo.hostBaseAddress, host_data);
  /* For unmapped VA, then size is equal to size of address reservation */
  ASSERT_EQ(ptrInfo.sizeInBytes, sizeof(host_data_t));
  ASSERT_EQ(num_agents_accessible, 0);

  ptrInfo.size = sizeof(ptrInfo);
  ASSERT_SUCCESS(hsa_amd_pointer_info(&host_data->result, &ptrInfo, nullptr, nullptr, nullptr));
  ASSERT_EQ(ptrInfo.type, HSA_EXT_POINTER_TYPE_RESERVED_ADDR);
  ASSERT_EQ(ptrInfo.hostBaseAddress, host_data);
  /* For unmapped VA, then size is equal to size of address reservation */
  ASSERT_EQ(ptrInfo.sizeInBytes, sizeof(host_data_t));
  ASSERT_EQ(num_agents_accessible, 0);
   if (verbosity() > 0) {
    std::cout << "    Pointer info on reserved address OK" << std::endl;
  }

  std::vector<hsa_amd_svm_attribute_pair_t> host_attrs;
  host_attrs.push_back({HSA_AMD_SVM_ATTRIB_PREFERRED_LOCATION, cpu_agent.handle});
  host_attrs.push_back({HSA_AMD_SVM_ATTRIB_AGENT_ACCESSIBLE, agent.handle});
  ASSERT_SUCCESS(hsa_amd_svm_attributes_set(host_data, sizeof(host_data_t), host_attrs.data(), host_attrs.size()));

  /* Set up dev_data */
  ASSERT_SUCCESS(hsa_amd_vmem_address_reserve((void**)&dev_data, sizeof(dev_data_t), 0, HSA_AMD_VMEM_ADDRESS_NO_REGISTER));
  ASSERT_NE(dev_data, nullptr);

  std::vector<hsa_amd_svm_attribute_pair_t> dev_attrs;
  dev_attrs.push_back({HSA_AMD_SVM_ATTRIB_PREFERRED_LOCATION, agent.handle});
  dev_attrs.push_back({HSA_AMD_SVM_ATTRIB_AGENT_ACCESSIBLE, agent.handle});

  ASSERT_SUCCESS(hsa_amd_svm_attributes_set(dev_data, sizeof(dev_data_t), dev_attrs.data(), dev_attrs.size()));

  // initialize the host buffers
  for (int i = 0; i < kMemoryAllocSize; ++i) {
    unsigned int seed = time(NULL);
    host_data->data[i] = 1 + rand_r(&seed) % 1;
    host_data->dup_data[i] = host_data->data[i];
  }

  memset(host_data->result, 0, sizeof(host_data->result));
  memset(dev_data->result, 0, sizeof(dev_data->result));

  // Allocate the kernel argument buffer from the kernarg_pool.
  ASSERT_SUCCESS(hsa_amd_memory_pool_allocate(kernarg_pool, sizeof(args_t), 0,
                                              reinterpret_cast<void**>(&kernArgs)));

  ASSERT_SUCCESS(hsa_amd_agents_allow_access(1, &agent, NULL, kernArgs));
  kernArgs->a = host_data->data;
  kernArgs->b = host_data->result;  // system memory passed to gpu for write
  kernArgs->c = dev_data->result;   // gpu memory to verify that gpu read system data

  // Create the executable, get symbol by name and load the code object
  set_kernel_file_name("gpuReadWrite_kernels.hsaco");
  set_kernel_name("gpuReadWrite");
  ASSERT_SUCCESS(rocrtst::LoadKernelFromObjFile(this, &agent));

  ASSERT_SUCCESS(hsa_signal_create(1, 0, NULL, &signal));

  // create aql packet
  hsa_kernel_dispatch_packet_t aql;
  memset(&aql, 0, sizeof(aql));

  // initialize aql packet
  aql.workgroup_size_x = 256;
  aql.workgroup_size_y = 1;
  aql.workgroup_size_z = 1;
  aql.grid_size_x = kMemoryAllocSize;
  aql.grid_size_y = 1;
  aql.grid_size_z = 1;
  aql.private_segment_size = 0;
  aql.group_segment_size = 0;
  aql.kernel_object = kernel_object();  // kernel_code;
  aql.kernarg_address = kernArgs;
  aql.completion_signal = signal;

  const uint32_t queue_mask = queue->size - 1;

  // write to command queue
  uint64_t index = hsa_queue_load_write_index_relaxed(queue);
  hsa_queue_store_write_index_relaxed(queue, index + 1);

  rocrtst::WriteAQLToQueueLoc(queue, index, &aql);

  hsa_kernel_dispatch_packet_t* q_base_addr =
      reinterpret_cast<hsa_kernel_dispatch_packet_t*>(queue->base_address);
  rocrtst::AtomicSetPacketHeader(
      (HSA_PACKET_TYPE_KERNEL_DISPATCH << HSA_PACKET_HEADER_TYPE) |
          (1 << HSA_PACKET_HEADER_BARRIER) |
          (HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_ACQUIRE_FENCE_SCOPE) |
          (HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_RELEASE_FENCE_SCOPE),
      (1 << HSA_KERNEL_DISPATCH_PACKET_SETUP_DIMENSIONS),
      reinterpret_cast<hsa_kernel_dispatch_packet_t*>(&q_base_addr[index & queue_mask]));

  // ringdoor bell
  hsa_signal_store_relaxed(queue->doorbell_signal, index);
  // wait for the signal and reset it for future use
  const bool completed = WaitForSvmCompletion(signal);
  if (!completed) {
    hsa_queue_inactivate(queue);
    hsa_queue_destroy(queue);
    hsa_signal_destroy(signal);
    hsa_amd_memory_pool_free(kernArgs);
  }
  ASSERT_TRUE(completed)
      << "timed out waiting for SVM operation to complete";

  // compare device and host side results
  if (verbosity() > 0) {
    std::cout << "    Check GPU has read the host memory" << std::endl;
  }
  for (int i = 0; i < kMemoryAllocSize; ++i) {
    // printf("Verifying data at index[%d]\n", i);
    ASSERT_EQ(dev_data->result[i], host_data->dup_data[i]);
  }

  if (verbosity() > 0) {
    std::cout << "    GPU has read the host memory successfully" << std::endl;
    std::cout << "    Check GPU has written to host memory" << std::endl;
  }
  for (int i = 0; i < kMemoryAllocSize; ++i) {
    ASSERT_EQ(host_data->result[i], i);
  }

  if (verbosity() > 0) {
    std::cout << "    GPU has written to host memory successfully" << std::endl;
  }

  if (kernArgs) {
    hsa_amd_memory_pool_free(kernArgs);
  }

  if (signal.handle) {
    hsa_signal_destroy(signal);
  }
  if (queue) {
    hsa_queue_destroy(queue);
  }
}

void SvmMemoryTestBasic::TestCreateDestroy(void) {
  hsa_status_t err;

  // Check if SVM is supported by the ROCr runtime
  bool svm_supported = false;
  err = hsa_system_get_info(HSA_AMD_SYSTEM_INFO_SVM_SUPPORTED, &svm_supported);
  
  if (err != HSA_STATUS_SUCCESS || !svm_supported) {
    std::cout << "  *** SVM is not supported - skipping CreateDestroy test ***" << std::endl;
    return;
  }

  std::vector<std::shared_ptr<rocrtst::agent_pools_t>> agent_pools;

  if (verbosity() > 0) {
    PrintMemorySubtestHeader("CreateDestroy Test");
  }

  ASSERT_SUCCESS(rocrtst::GetAgentPools(&agent_pools));

  auto pool_idx = 0;
  for (auto a : agent_pools) {
    for (auto p : a->pools) {
      TestCreateDestroy(a->agent, p);
    }
  }

  if (verbosity() > 0) {
    std::cout << "    Subtest finished" << std::endl;
    std::cout << kSubTestSeparator << std::endl;
  }
}

void SvmMemoryTestBasic::TestSVMPrefetch(void) {
  hsa_status_t err;

  // Check if SVM is supported by the ROCr runtime
  bool svm_supported = false;
  err = hsa_system_get_info(HSA_AMD_SYSTEM_INFO_SVM_SUPPORTED, &svm_supported);
  
  if (err != HSA_STATUS_SUCCESS || !svm_supported) {
    std::cout << "  *** SVM is not supported - skipping SVMPrefetch test ***" << std::endl;
    return;
  }

  std::vector<std::shared_ptr<rocrtst::agent_pools_t>> agent_pools;

  if (verbosity() > 0) {
    PrintMemorySubtestHeader("SVMPrefetch Test");
  }

  ASSERT_SUCCESS(rocrtst::GetAgentPools(&agent_pools));

  auto pool_idx = 0;
  for (auto a : agent_pools) {
    for (auto p : a->pools) {
      TestSVMPrefetch(a->agent, p);
    }
  }

  if (verbosity() > 0) {
    std::cout << "    Subtest finished" << std::endl;
    std::cout << kSubTestSeparator << std::endl;
  }
}

void SvmMemoryTestBasic::TestSVMBatchDiscard(void) {
  // Check if SVM is supported by the ROCr runtime
  bool svm_supported = false;
  hsa_status_t err = hsa_system_get_info(HSA_AMD_SYSTEM_INFO_SVM_SUPPORTED, &svm_supported);
  
  if (err != HSA_STATUS_SUCCESS || !svm_supported) {
    std::cout << "  *** SVM is not supported - skipping SVMBatchDiscard test ***" << std::endl;
    return;
  }

  // Check if XNACK is enabled
  bool xnack_enabled = false;
  err = hsa_system_get_info(HSA_AMD_SYSTEM_INFO_XNACK_ENABLED, &xnack_enabled);
  if (err != HSA_STATUS_SUCCESS || !xnack_enabled) {
    std::cout << "  *** XNACK not enabled - skipping SVMBatchDiscard test ***" << std::endl;
    return;
  }

  std::vector<std::shared_ptr<rocrtst::agent_pools_t>> agent_pools;

  if (verbosity() > 0) {
    PrintMemorySubtestHeader("SVMBatchDiscard Test");
  }

  ASSERT_SUCCESS(rocrtst::GetAgentPools(&agent_pools));
  for (auto a : agent_pools) {
    for (auto p : a->pools) {
      TestSVMBatchDiscard(a->agent, p);
    }
  }

  if (verbosity() > 0) {
    std::cout << "    Subtest finished" << std::endl;
    std::cout << kSubTestSeparator << std::endl;
  }
}

void SvmMemoryTestBasic::TestSVMDiscardNegative() {
  // Check if SVM is supported by the runtime
  bool svm_supported = false;
  hsa_status_t err = hsa_system_get_info(HSA_AMD_SYSTEM_INFO_SVM_SUPPORTED, &svm_supported);
  
  if (err != HSA_STATUS_SUCCESS || !svm_supported) {
    std::cout << "  *** SVM is not supported - skipping TestSVMDiscardNegative test ***" << std::endl;
    return;
  }

  // Check if XNACK is enabled
  bool xnack_enabled = false;
  err = hsa_system_get_info(HSA_AMD_SYSTEM_INFO_XNACK_ENABLED, &xnack_enabled);
  if (err != HSA_STATUS_SUCCESS || !xnack_enabled) {
    std::cout << "  *** XNACK not enabled - skipping TestSVMDiscardNegative test ***" << std::endl;
    return;
  }

  std::vector<std::shared_ptr<rocrtst::agent_pools_t>> agent_pools;

  if (verbosity() > 0) {
    PrintMemorySubtestHeader("TestSVMDiscardNegative Test");
  }

  ASSERT_SUCCESS(rocrtst::GetAgentPools(&agent_pools));
  for (auto a : agent_pools) {
    TestSVMDiscardNegative(a->agent);
  }

  if (verbosity() > 0) {
    std::cout << "    Subtest finished" << std::endl;
    std::cout << kSubTestSeparator << std::endl;
  }
}

void SvmMemoryTestBasic::SetUp(void) {
  hsa_status_t err;

  TestBase::SetUp();
  if (test_skipped_) return;

  ASSERT_SUCCESS(rocrtst::SetDefaultAgents(this));
  ASSERT_SUCCESS(rocrtst::SetPoolsTypical(this));

  return;
}

void SvmMemoryTestBasic::Run(void) {
  // Compare required profile for this test case with what we're actually
  // running on
  if (!rocrtst::CheckProfile(this)) {
    return;
  }

  TestBase::Run();
}

void SvmMemoryTestBasic::DisplayTestInfo(void) { TestBase::DisplayTestInfo(); }

void SvmMemoryTestBasic::DisplayResults(void) const {
  // Compare required profile for this test case with what we're actually
  // running on
  if (!rocrtst::CheckProfile(this)) {
    return;
  }

  return;
}

void SvmMemoryTestBasic::Close() {
  // This will close handles opened within rocrtst utility calls and call
  // hsa_shut_down(), so it should be done after other hsa cleanup
  TestBase::Close();
}


// Test to check that GPU can prefetch SVM memory from specific agent.
void SvmMemoryTestBasic::TestSVMPrefetch(hsa_agent_t agent, hsa_amd_memory_pool_t pool) {
  hsa_amd_pointer_info_t ptrInfo = {};
  rocrtst::pool_info_t pool_i;
  hsa_device_type_t ag_type;
  hsa_agent_t cpu_agent;

  static const int kMemoryAllocSize = 1024;

  ASSERT_SUCCESS(hsa_agent_get_info(agent, HSA_AGENT_INFO_DEVICE, &ag_type));
  if (ag_type != HSA_DEVICE_TYPE_GPU) return;

  ASSERT_SUCCESS(hsa_agent_get_info(agent, (hsa_agent_info_t)HSA_AMD_AGENT_INFO_NEAREST_CPU, &cpu_agent));

  ASSERT_SUCCESS(rocrtst::AcquirePoolInfo(pool, &pool_i));

  if(!pool_i.alloc_allowed) return;

  hsa_queue_t* queue = NULL;  // command queue
  hsa_signal_t signal = {0};  // completion signal

  /* Create a queue to enqueue kernel */
  // get queue size
  uint32_t queue_size = 0;
  ASSERT_SUCCESS(hsa_agent_get_info(agent, HSA_AGENT_INFO_QUEUE_MAX_SIZE, &queue_size));

  // create queue
  ASSERT_SUCCESS(
      hsa_queue_create(agent, queue_size, HSA_QUEUE_TYPE_MULTI, NULL, NULL, 0, 0, &queue));

  struct host_data_t {
    int data[kMemoryAllocSize * 4];
    int dup_data[kMemoryAllocSize * 4];
    int result[kMemoryAllocSize * 4];
  };

  struct dev_data_t {
    int result[kMemoryAllocSize * 4];
  };

  struct host_data_t* host_data = NULL;
  struct dev_data_t* dev_data = NULL;

  /* Set up host_data */
  ASSERT_SUCCESS(hsa_amd_vmem_address_reserve((void**)&host_data, sizeof(host_data_t), 0, HSA_AMD_VMEM_ADDRESS_NO_REGISTER));
  ASSERT_NE(host_data, nullptr);

  /* Verify that pointer info for unmapped VA's return expected values */
  ptrInfo.size = sizeof(ptrInfo);
  ASSERT_SUCCESS(hsa_amd_pointer_info(host_data, &ptrInfo, nullptr, nullptr, nullptr));
  ASSERT_EQ(ptrInfo.type, HSA_EXT_POINTER_TYPE_RESERVED_ADDR);
  ASSERT_EQ(ptrInfo.hostBaseAddress, host_data);
  /* For unmapped VA, then size is equal to size of address reservation */
  ASSERT_EQ(ptrInfo.sizeInBytes, sizeof(host_data_t));

  if (verbosity() > 0) {
    std::cout << "    Pointer info on reserved address OK" << std::endl;
  }

  std::vector<hsa_amd_svm_attribute_pair_t> host_attrs;
  host_attrs.push_back({HSA_AMD_SVM_ATTRIB_PREFERRED_LOCATION, cpu_agent.handle});
  host_attrs.push_back({HSA_AMD_SVM_ATTRIB_AGENT_ACCESSIBLE, agent.handle});
  ASSERT_SUCCESS(hsa_amd_svm_attributes_set(host_data, sizeof(host_data_t), host_attrs.data(), host_attrs.size()));

  /* Set up dev_data */
  ASSERT_SUCCESS(hsa_amd_vmem_address_reserve((void**)&dev_data, sizeof(dev_data_t), 0, HSA_AMD_VMEM_ADDRESS_NO_REGISTER));
  ASSERT_NE(dev_data, nullptr);

  std::vector<hsa_amd_svm_attribute_pair_t> dev_attrs;
  dev_attrs.push_back({HSA_AMD_SVM_ATTRIB_PREFERRED_LOCATION, agent.handle});
  dev_attrs.push_back({HSA_AMD_SVM_ATTRIB_AGENT_ACCESSIBLE, agent.handle});

  ASSERT_SUCCESS(hsa_amd_svm_attributes_set(dev_data, sizeof(dev_data_t), dev_attrs.data(), dev_attrs.size()));
  ASSERT_SUCCESS(hsa_signal_create(1, 0, NULL, &signal));

  ASSERT_SUCCESS(hsa_amd_svm_prefetch_async(dev_data, sizeof(dev_data_t), agent, 0, nullptr, signal));

  // wait for the signal and reset it for future use
  ASSERT_TRUE(WaitForSvmCompletion(signal))
      << "timed out waiting for SVM operation to complete";

  hsa_amd_svm_attributes_get(dev_data, sizeof(dev_data_t), dev_attrs.data() , dev_attrs.size());

  // Check if mem location is sourced from the expected agent
  ASSERT_EQ(dev_attrs[0].value, agent.handle);

  //verify the agent owner
  if (verbosity() > 0) {
    std::cout << "    GPU has prefetched the preferred agent memory successfully" << std::endl;
  }
  if (signal.handle) {
    hsa_signal_destroy(signal);
  }
  if (queue) {
    hsa_queue_destroy(queue);
  }

}

void SvmMemoryTestBasic::TestSVMBatchDiscard(hsa_agent_t agent, hsa_amd_memory_pool_t pool) {
  hsa_device_type_t ag_type;
  hsa_agent_t cpu_agent;
  rocrtst::pool_info_t pool_i;

  ASSERT_SUCCESS(hsa_agent_get_info(agent, HSA_AGENT_INFO_DEVICE, &ag_type));
  if (ag_type != HSA_DEVICE_TYPE_GPU) return;

  ASSERT_SUCCESS(rocrtst::AcquirePoolInfo(pool, &pool_i));
  if(!pool_i.alloc_allowed) return;

  ASSERT_SUCCESS(hsa_agent_get_info(agent, (hsa_agent_info_t)HSA_AMD_AGENT_INFO_NEAREST_CPU, &cpu_agent));

  static const int kNumRegions = 4;
  static const size_t kRegionSize = 1024;

  struct Region {
    void* ptr;
    size_t size;
  };
  std::vector<Region> regions;
  std::vector<void*> ptrs(kNumRegions);
  std::vector<size_t> sizes(kNumRegions);

  // reserve memory for all regions
  for (int i = 0; i < kNumRegions; i++) {
    void* addr = nullptr;
    ASSERT_SUCCESS(hsa_amd_vmem_address_reserve(&addr, kRegionSize, 0, HSA_AMD_VMEM_ADDRESS_NO_REGISTER));
    ASSERT_NE(addr, nullptr);

    regions.push_back({addr, kRegionSize});
    ptrs[i] = addr;
    sizes[i] = kRegionSize;

    if (verbosity() > 0) {
      std::cout << "Reserved SVM region " << i << " at " << addr << std::endl;
    }

    std::vector<hsa_amd_svm_attribute_pair_t> dev_attrs;
    dev_attrs.push_back({HSA_AMD_SVM_ATTRIB_PREFERRED_LOCATION, agent.handle});
    dev_attrs.push_back({HSA_AMD_SVM_ATTRIB_AGENT_ACCESSIBLE, agent.handle});

    ASSERT_SUCCESS(hsa_amd_svm_attributes_set(ptrs[i], sizes[i], dev_attrs.data(), dev_attrs.size()));
  }

  /* Launch a kernel to write to the 4 svm memory regions which 
  would trigger migration from host memory to device memory */
  hsa_queue_t* queue = nullptr;  // command queue
  uint32_t queue_size = 0;

  ASSERT_SUCCESS(hsa_agent_get_info(agent, HSA_AGENT_INFO_QUEUE_MAX_SIZE, &queue_size));
  ASSERT_SUCCESS(hsa_queue_create(agent, queue_size, HSA_QUEUE_TYPE_MULTI, NULL, NULL, 0, 0, &queue));

  // Find kernarg pool
  hsa_amd_memory_pool_t kernarg_pool;
  ASSERT_SUCCESS(hsa_amd_agent_iterate_memory_pools(cpu_agent, rocrtst::GetKernArgMemoryPool, &kernarg_pool));

  // Load kernel for writing
  set_kernel_file_name("gpuReadWrite_kernels.hsaco");
  set_kernel_name("gpuReadWrite");
  ASSERT_SUCCESS(rocrtst::LoadKernelFromObjFile(this, &agent));

  // completion signal for kernel dispatch
  hsa_signal_t completion = {0};
  ASSERT_SUCCESS(hsa_signal_create(1, 0, NULL, &completion));

  typedef struct __attribute__((aligned(16))) args_t {
    int* a;
    int* b;
    int* c;
  } args;

  for (int i = 0; i < kNumRegions; i++) {
    // allocate kernel arguments
    args* kernArgs = nullptr;
    ASSERT_SUCCESS(hsa_amd_memory_pool_allocate(kernarg_pool, sizeof(args), 0,
                                                reinterpret_cast<void**>(&kernArgs)));
    ASSERT_SUCCESS(hsa_amd_agents_allow_access(1, &agent, NULL, kernArgs));

    // setup kernel args to write to this region
    int* pRegion = static_cast<int*>(regions[i].ptr);
    // store the same region pointer in all of these
    kernArgs->a = pRegion; 
    kernArgs->b = pRegion; 
    kernArgs->c = pRegion;
    
    // Create and initialize AQL packet
    hsa_kernel_dispatch_packet_t aql;
    memset(&aql, 0, sizeof(aql));

    aql.workgroup_size_x = 256;
    aql.workgroup_size_y = 1;
    aql.workgroup_size_z = 1;
    aql.grid_size_x = kRegionSize / sizeof(int); // number of elements in the region
    aql.grid_size_y = 1;
    aql.grid_size_z = 1;
    aql.private_segment_size = 0;
    aql.group_segment_size = 0;
    aql.kernel_object = kernel_object();
    aql.kernarg_address = kernArgs;
    aql.completion_signal = completion;
    
    const uint32_t queue_mask = queue->size - 1;

    // write to command queue
    uint64_t index = hsa_queue_load_write_index_relaxed(queue);
    hsa_queue_store_write_index_relaxed(queue, index + 1);
    rocrtst::WriteAQLToQueueLoc(queue, index, &aql);

    hsa_kernel_dispatch_packet_t* q_base_addr =
      reinterpret_cast<hsa_kernel_dispatch_packet_t*>(queue->base_address);
    rocrtst::AtomicSetPacketHeader(
        (HSA_PACKET_TYPE_KERNEL_DISPATCH << HSA_PACKET_HEADER_TYPE) |
            (1 << HSA_PACKET_HEADER_BARRIER) |
            (HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_ACQUIRE_FENCE_SCOPE) |
            (HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_RELEASE_FENCE_SCOPE),
        (1 << HSA_KERNEL_DISPATCH_PACKET_SETUP_DIMENSIONS),
        reinterpret_cast<hsa_kernel_dispatch_packet_t*>(&q_base_addr[index & queue_mask]));

    // Ring doorbell
    hsa_signal_store_relaxed(queue->doorbell_signal, index);

    // wait for kernel execution to finish
    const bool region_completed = WaitForSvmCompletion(completion);
    if (!region_completed) {
      hsa_queue_inactivate(queue);
      hsa_queue_destroy(queue);
      hsa_signal_destroy(completion);
      hsa_amd_memory_pool_free(kernArgs);
    }
    ASSERT_TRUE(region_completed)
        << "timed out waiting for SVM operation to complete";

    // reset completion signal for next iteration
    hsa_signal_store_relaxed(completion, 1);

    if (verbosity() > 0) {
      std::cout << "Kernel executed for SVM region " << i << ", memory allocation completed." << std::endl;
    }

    // free kernel args
    hsa_amd_memory_pool_free(kernArgs);
  }

  // Create multiple dependency signals
  static const int kNumDepSignals = 3;
  hsa_signal_t dep_signals[kNumDepSignals];
  for (int i = 0; i < kNumDepSignals; i++) {
    ASSERT_SUCCESS(hsa_signal_create(1, 0, NULL, &dep_signals[i]));
  }

  // Check if this memory is on gpu
  for (int i = 0; i < kNumRegions; ++i) {    
    hsa_amd_svm_attribute_pair_t attr;
    attr.attribute = HSA_AMD_SVM_ATTRIB_PREFERRED_LOCATION;
    attr.value = 0;
    ASSERT_SUCCESS(hsa_amd_svm_attributes_get(regions[i].ptr, kRegionSize, &attr, 1));
    ASSERT_EQ(attr.value, agent.handle);
  }

  // reset completion signal for discard
  hsa_signal_store_relaxed(completion, 1);
  
  // Discard all of the above 4 regions
  ASSERT_SUCCESS(hsa_amd_svm_discard_batch_async(ptrs.data(), sizes.data(), ptrs.size(), kNumDepSignals, dep_signals, completion));

  /* Confirm that memory is still on GPU until discard completes, which is 
  supposed to only execute once all dependency signals are 0. */
  std::this_thread::sleep_for(std::chrono::milliseconds(10));
  for (int i = 0; i < kNumRegions; ++i) {    
    hsa_amd_svm_attribute_pair_t attr;
    attr.attribute = HSA_AMD_SVM_ATTRIB_PREFERRED_LOCATION;
    attr.value = 0;
    ASSERT_SUCCESS(hsa_amd_svm_attributes_get(regions[i].ptr, kRegionSize, &attr, 1));
    ASSERT_EQ(attr.value, agent.handle);
  }

  // Resolve all dependency signals with 1ms delay
  for (int i = 0; i < kNumDepSignals; i++) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
    hsa_signal_store_screlease(dep_signals[i], 0);
  }

  ASSERT_TRUE(WaitForSvmCompletion(completion))
      << "timed out waiting for SVM operation to complete";

  for (int i = 0; i < kNumRegions; ++i) {
    // After discard, memory should have been prefetched to a CPU agent.
    // The exact CPU agent handle is not guaranteed, only the device type.
    hsa_amd_svm_attribute_pair_t attr;
    attr.attribute = HSA_AMD_SVM_ATTRIB_PREFETCH_LOCATION;
    attr.value = 0;
    ASSERT_SUCCESS(hsa_amd_svm_attributes_get(regions[i].ptr, kRegionSize, &attr, 1));
    hsa_agent_t prefetch_agent = {attr.value};
    hsa_device_type_t prefetch_agent_type;
    ASSERT_SUCCESS(hsa_agent_get_info(prefetch_agent, HSA_AGENT_INFO_DEVICE, &prefetch_agent_type));
    ASSERT_EQ(prefetch_agent_type, HSA_DEVICE_TYPE_CPU) << "region " << i;

    // Verify pointer is valid after discard operation 
    hsa_amd_pointer_info_t ptrInfo = {};
    ptrInfo.size = sizeof(ptrInfo);
    ASSERT_SUCCESS(hsa_amd_pointer_info(regions[i].ptr, &ptrInfo, nullptr, nullptr, nullptr));
    ASSERT_EQ(ptrInfo.type, HSA_EXT_POINTER_TYPE_SVM);
  }

  // Cleanup
  if (completion.handle) {
    hsa_signal_destroy(completion);
  }
  
  for (int i = 0; i < kNumDepSignals; i++) {
    hsa_signal_destroy(dep_signals[i]);
  }

  // Free reserved SVM regions
  for (int i = 0; i < kNumRegions; i++) {
    hsa_amd_vmem_address_free(regions[i].ptr, regions[i].size);
  }

  if (queue) {
    hsa_queue_destroy(queue);
  }

  if (verbosity() > 0) {
    std::cout << "    Batch discard test completed successfully" << std::endl;
  }
}

void SvmMemoryTestBasic::TestSVMDiscardNegative(hsa_agent_t agent) {
  hsa_device_type_t ag_type;
  ASSERT_SUCCESS(hsa_agent_get_info(agent, HSA_AGENT_INFO_DEVICE, &ag_type));
  if (ag_type != HSA_DEVICE_TYPE_GPU) return;

  hsa_status_t err;

  // Stack memory pointers passed to svm discard api should return error
  {
    char buf[4096];
    void* ptrs[1] = {buf};
    size_t sizes[1] = {sizeof(buf)};
    hsa_signal_t null_signal = {0};

    err = hsa_amd_svm_discard_batch_async(ptrs, sizes, 1, 0, nullptr, null_signal);
    ASSERT_EQ(err, HSA_STATUS_ERROR_INVALID_ARGUMENT);

    if (verbosity() > 0) {
      std::cout << "    Stack memory discard rejected as expected" << std::endl;
    }
  }
}

// Test to verify that HSA_AMD_SVM_ATTRIB_ACCESS_QUERY correctly returns access
// status for all devices including the CPU agent.
// This test mirrors the HIP test Unit_hipMemAdvise_AccessedBy_All_Devices
// which validates that hipMemAdvise(hipMemAdviseSetAccessedBy, device) works
// correctly for all devices (including hipCpuDeviceId) and can be queried back.
void SvmMemoryTestBasic::TestAccessedByAllDevices(void) {
  hsa_status_t err;

  // Check if SVM is supported by the ROCr runtime
  bool svm_supported = false;
  err = hsa_system_get_info(HSA_AMD_SYSTEM_INFO_SVM_SUPPORTED, &svm_supported);

  if (err != HSA_STATUS_SUCCESS || !svm_supported) {
    std::cout << "  *** SVM is not supported - skipping AccessedByAllDevices test ***" << std::endl;
    return;
  }

  if (verbosity() > 0) {
    PrintMemorySubtestHeader("AccessedByAllDevices Test");
  }

  // Collect all agents (CPU and GPU)
  std::vector<hsa_agent_t> all_agents;
  hsa_agent_t cpu_agent = {0};

  auto get_agents_callback = [](hsa_agent_t agent, void* data) -> hsa_status_t {
    auto* agents = static_cast<std::vector<hsa_agent_t>*>(data);
    agents->push_back(agent);
    return HSA_STATUS_SUCCESS;
  };

  ASSERT_SUCCESS(hsa_iterate_agents(get_agents_callback, &all_agents));

  if (all_agents.empty()) {
    std::cout << "  *** No agents found - skipping test ***" << std::endl;
    return;
  }

  // Find the CPU agent and separate GPU agents
  // Note: Use first CPU agent found (handles multi-NUMA systems)
  std::vector<hsa_agent_t> gpu_agents;
  for (const auto& agent : all_agents) {
    hsa_device_type_t device_type;
    ASSERT_SUCCESS(hsa_agent_get_info(agent, HSA_AGENT_INFO_DEVICE, &device_type));
    if (device_type == HSA_DEVICE_TYPE_CPU) {
      if (cpu_agent.handle == 0) {
        cpu_agent = agent;
      }
    } else if (device_type == HSA_DEVICE_TYPE_GPU) {
      gpu_agents.push_back(agent);
    }
  }

  if (cpu_agent.handle == 0) {
    std::cout << "  *** No CPU agent found - skipping test ***" << std::endl;
    return;
  }

  if (gpu_agents.empty()) {
    std::cout << "  *** No GPU agents found - skipping test ***" << std::endl;
    return;
  }

  // Reserve SVM-managed virtual address range for attribute testing
  static const size_t kPageSize = 4096;
  void* svm_ptr = nullptr;
  ASSERT_SUCCESS(
      hsa_amd_vmem_address_reserve(&svm_ptr, kPageSize, 0, HSA_AMD_VMEM_ADDRESS_NO_REGISTER));
  ASSERT_NE(svm_ptr, nullptr);

  // Ensure cleanup on test exit (normal or via ASSERT failure)
  auto cleanup_svm = [&]() {
    if (svm_ptr) {
      hsa_amd_vmem_address_free(svm_ptr, kPageSize);
      svm_ptr = nullptr;
    }
  };
  // Use a simple destructor-based guard for cleanup (avoids std::function overhead)
  struct ScopeGuard {
    decltype(cleanup_svm)& func;
    ~ScopeGuard() { func(); }
  } guard{cleanup_svm};

  if (verbosity() > 0) {
    std::cout << "    Reserved SVM address range at " << svm_ptr << std::endl;
    std::cout << "    Testing with " << gpu_agents.size() << " GPU(s) and 1 CPU" << std::endl;
  }

  // Set AccessedBy for all agents (CPU + all GPUs)
  // First set for CPU agent
  {
    std::vector<hsa_amd_svm_attribute_pair_t> cpu_attrs;
    cpu_attrs.push_back({HSA_AMD_SVM_ATTRIB_AGENT_ACCESSIBLE, cpu_agent.handle});
    ASSERT_SUCCESS(
        hsa_amd_svm_attributes_set(svm_ptr, kPageSize, cpu_attrs.data(), cpu_attrs.size()));
    if (verbosity() > 0) {
      std::cout << "    Set AGENT_ACCESSIBLE for CPU agent" << std::endl;
    }
  }

  // Set for all GPU agents
  for (const auto& gpu : gpu_agents) {
    std::vector<hsa_amd_svm_attribute_pair_t> gpu_attrs;
    gpu_attrs.push_back({HSA_AMD_SVM_ATTRIB_AGENT_ACCESSIBLE, gpu.handle});
    ASSERT_SUCCESS(
        hsa_amd_svm_attributes_set(svm_ptr, kPageSize, gpu_attrs.data(), gpu_attrs.size()));
    if (verbosity() > 0) {
      std::cout << "    Set AGENT_ACCESSIBLE for GPU agent handle=" << gpu.handle << std::endl;
    }
  }

  // Query and verify AccessedBy for all agents
  // First verify CPU agent access
  {
    std::vector<hsa_amd_svm_attribute_pair_t> query_attrs;
    query_attrs.push_back({HSA_AMD_SVM_ATTRIB_ACCESS_QUERY, cpu_agent.handle});
    ASSERT_SUCCESS(
        hsa_amd_svm_attributes_get(svm_ptr, kPageSize, query_attrs.data(), query_attrs.size()));

    // The attribute field should be changed to indicate the access type
    ASSERT_EQ(query_attrs[0].attribute, HSA_AMD_SVM_ATTRIB_AGENT_ACCESSIBLE)
        << "CPU agent access query did not return AGENT_ACCESSIBLE (got attribute="
        << query_attrs[0].attribute << ")";

    if (verbosity() > 0) {
      std::cout << "    Verified CPU agent has AGENT_ACCESSIBLE set" << std::endl;
    }
  }

  // Verify all GPU agents
  for (const auto& gpu : gpu_agents) {
    std::vector<hsa_amd_svm_attribute_pair_t> query_attrs;
    query_attrs.push_back({HSA_AMD_SVM_ATTRIB_ACCESS_QUERY, gpu.handle});
    ASSERT_SUCCESS(
        hsa_amd_svm_attributes_get(svm_ptr, kPageSize, query_attrs.data(), query_attrs.size()));

    ASSERT_EQ(query_attrs[0].attribute, HSA_AMD_SVM_ATTRIB_AGENT_ACCESSIBLE)
        << "GPU agent (handle=" << gpu.handle << ") access query did not return AGENT_ACCESSIBLE";

    if (verbosity() > 0) {
      std::cout << "    Verified GPU agent handle=" << gpu.handle << " has AGENT_ACCESSIBLE set"
                << std::endl;
    }
  }

  // Test clearing CPU access and verify it returns NO_ACCESS
  {
    std::vector<hsa_amd_svm_attribute_pair_t> clear_attrs;
    clear_attrs.push_back({HSA_AMD_SVM_ATTRIB_AGENT_NO_ACCESS, cpu_agent.handle});
    ASSERT_SUCCESS(
        hsa_amd_svm_attributes_set(svm_ptr, kPageSize, clear_attrs.data(), clear_attrs.size()));

    std::vector<hsa_amd_svm_attribute_pair_t> query_attrs;
    query_attrs.push_back({HSA_AMD_SVM_ATTRIB_ACCESS_QUERY, cpu_agent.handle});
    ASSERT_SUCCESS(
        hsa_amd_svm_attributes_get(svm_ptr, kPageSize, query_attrs.data(), query_attrs.size()));

    ASSERT_EQ(query_attrs[0].attribute, HSA_AMD_SVM_ATTRIB_AGENT_NO_ACCESS)
        << "CPU agent access query after NO_ACCESS should return AGENT_NO_ACCESS";

    if (verbosity() > 0) {
      std::cout << "    Verified CPU agent correctly returns NO_ACCESS after clearing" << std::endl;
    }
  }

  // Re-enable CPU access for completeness
  {
    std::vector<hsa_amd_svm_attribute_pair_t> set_attrs;
    set_attrs.push_back({HSA_AMD_SVM_ATTRIB_AGENT_ACCESSIBLE, cpu_agent.handle});
    ASSERT_SUCCESS(
        hsa_amd_svm_attributes_set(svm_ptr, kPageSize, set_attrs.data(), set_attrs.size()));

    std::vector<hsa_amd_svm_attribute_pair_t> query_attrs;
    query_attrs.push_back({HSA_AMD_SVM_ATTRIB_ACCESS_QUERY, cpu_agent.handle});
    ASSERT_SUCCESS(
        hsa_amd_svm_attributes_get(svm_ptr, kPageSize, query_attrs.data(), query_attrs.size()));

    ASSERT_EQ(query_attrs[0].attribute, HSA_AMD_SVM_ATTRIB_AGENT_ACCESSIBLE)
        << "CPU agent access query after re-enabling should return AGENT_ACCESSIBLE";

    if (verbosity() > 0) {
      std::cout << "    Verified CPU agent correctly returns ACCESSIBLE after re-enabling"
                << std::endl;
    }
  }

  if (verbosity() > 0) {
    std::cout << "    Subtest finished successfully" << std::endl;
    std::cout << kSubTestSeparator << std::endl;
  }

  // Note: cleanup_svm() is automatically called by ScopeGuard destructor
}

void SvmMemoryTestBasic::TestSVMDiscardAndPrefetchBatch(hsa_agent_t agent,
                                                        hsa_amd_memory_pool_t pool) {
  hsa_device_type_t ag_type;
  rocrtst::pool_info_t pool_i;

  ASSERT_SUCCESS(hsa_agent_get_info(agent, HSA_AGENT_INFO_DEVICE, &ag_type));
  if (ag_type != HSA_DEVICE_TYPE_GPU) return;

  ASSERT_SUCCESS(rocrtst::AcquirePoolInfo(pool, &pool_i));
  if (!pool_i.alloc_allowed) return;

  static const uint32_t kNumRegions = 4;
  static const size_t kRegionSize = 1024 * 1024;

  std::vector<void*> ptrs(kNumRegions);
  std::vector<size_t> sizes(kNumRegions, kRegionSize);
  std::vector<hsa_agent_t> dst_agents(kNumRegions, agent);

  // reserve svm memory ranges
  for (uint32_t i = 0; i < kNumRegions; i++) {
    ASSERT_SUCCESS(hsa_amd_vmem_address_reserve(&ptrs[i], kRegionSize, 0, HSA_AMD_VMEM_ADDRESS_NO_REGISTER));
    ASSERT_NE(ptrs[i], nullptr);

    std::vector<hsa_amd_svm_attribute_pair_t> dev_attrs;
    dev_attrs.push_back({HSA_AMD_SVM_ATTRIB_PREFERRED_LOCATION, agent.handle});
    dev_attrs.push_back({HSA_AMD_SVM_ATTRIB_AGENT_ACCESSIBLE, agent.handle});
    ASSERT_SUCCESS(hsa_amd_svm_attributes_set(ptrs[i], sizes[i], dev_attrs.data(), dev_attrs.size()));

    if (verbosity() > 0) {
      std::cout << "Reserved SVM region " << i << " at " << ptrs[i] << std::endl;
    }
  }

  hsa_signal_t completion = {0};
  ASSERT_SUCCESS(hsa_signal_create(1, 0, NULL, &completion));

  for (uint32_t i = 0; i < kNumRegions; i++) {
    hsa_signal_store_relaxed(completion, 1);
    ASSERT_SUCCESS(hsa_amd_svm_prefetch_async(ptrs[i], sizes[i], agent, 0, nullptr, completion));
    ASSERT_TRUE(WaitForSvmCompletion(completion))
        << "timed out waiting for SVM operation to complete";
  }

  // set up dependency signals
  static const uint32_t kNumDepSignals = 3;
  hsa_signal_t dep_signals[kNumDepSignals];
  for (uint32_t i = 0; i < kNumDepSignals; i++) {
    ASSERT_SUCCESS(hsa_signal_create(1, 0, NULL, &dep_signals[i]));
  }
  hsa_signal_store_relaxed(completion, 1);
  
  ASSERT_SUCCESS(hsa_amd_svm_discard_and_prefetch_batch_async(
      ptrs.data(), sizes.data(), kNumRegions, dst_agents.data(), kNumRegions, kNumDepSignals,
      dep_signals, completion));

  /* The operation must only run after every dep signal has reached 0, so 
  the completion signal should still be pending */
  ASSERT_EQ(hsa_signal_load_scacquire(completion), 1);

  // resolve all dep signals one by one
  for (uint32_t i = 0; i < kNumDepSignals; i++) {
    hsa_signal_store_screlease(dep_signals[i], 0);
  }

  // wait for submitted discard-and-prefetch op to actually complete 
  ASSERT_TRUE(WaitForSvmCompletion(completion))
      << "timed out waiting for SVM operation to complete";

  // The final prefetch of the combined operation targets the requested gpu
  for (uint32_t i = 0; i < kNumRegions; i++) {
    hsa_amd_svm_attribute_pair_t attr;
    attr.attribute = HSA_AMD_SVM_ATTRIB_PREFETCH_LOCATION;
    attr.value = 0;
    ASSERT_SUCCESS(hsa_amd_svm_attributes_get(ptrs[i], sizes[i], &attr, 1));
    ASSERT_EQ(attr.value, agent.handle) << "region " << i << " was not prefetched to the destination GPU";

    hsa_amd_pointer_info_t ptrInfo = {};
    ptrInfo.size = sizeof(ptrInfo);
    ASSERT_SUCCESS(hsa_amd_pointer_info(ptrs[i], &ptrInfo, nullptr, nullptr, nullptr));
    ASSERT_EQ(ptrInfo.type, HSA_EXT_POINTER_TYPE_SVM);
  }

  // cleanup
  hsa_signal_destroy(completion);
  for (uint32_t i = 0; i < kNumDepSignals; i++) {
    hsa_signal_destroy(dep_signals[i]);
  }
  for (uint32_t i = 0; i < kNumRegions; i++) {
    hsa_amd_vmem_address_free(ptrs[i], sizes[i]);
  }

  if (verbosity() > 0) {
    std::cout << "    Batch discard-and-prefetch test completed successfully" << std::endl;
  }
}

void SvmMemoryTestBasic::TestSVMDiscardAndPrefetchBatchPerf(hsa_agent_t agent,
                                                            hsa_amd_memory_pool_t pool) {
  hsa_device_type_t ag_type;
  rocrtst::pool_info_t pool_i;

  ASSERT_SUCCESS(hsa_agent_get_info(agent, HSA_AGENT_INFO_DEVICE, &ag_type));
  if (ag_type != HSA_DEVICE_TYPE_GPU) return;

  ASSERT_SUCCESS(rocrtst::AcquirePoolInfo(pool, &pool_i));
  if (!pool_i.alloc_allowed) return;

  hsa_agent_t cpu_agent;
  ASSERT_SUCCESS(hsa_agent_get_info(agent, (hsa_agent_info_t)HSA_AMD_AGENT_INFO_NEAREST_CPU, &cpu_agent));

  static const size_t kRegionSize = 64 * 1024 * 1024;
  static const uint32_t kNumIters = 20;

  void* ptr = nullptr;
  ASSERT_SUCCESS(hsa_amd_vmem_address_reserve(&ptr, kRegionSize, 0, HSA_AMD_VMEM_ADDRESS_NO_REGISTER));
  ASSERT_NE(ptr, nullptr);

  std::vector<hsa_amd_svm_attribute_pair_t> dev_attrs;
  dev_attrs.push_back({HSA_AMD_SVM_ATTRIB_PREFERRED_LOCATION, agent.handle});
  dev_attrs.push_back({HSA_AMD_SVM_ATTRIB_AGENT_ACCESSIBLE, agent.handle});
  ASSERT_SUCCESS(hsa_amd_svm_attributes_set(ptr, kRegionSize, dev_attrs.data(), dev_attrs.size()));

  hsa_signal_t signal = {0};
  ASSERT_SUCCESS(hsa_signal_create(1, 0, NULL, &signal));

  // prefetch the range to the gpu so pages are resident
  auto populate_on_gpu = [&]() {
    hsa_signal_store_relaxed(signal, 1);
    ASSERT_SUCCESS(hsa_amd_svm_prefetch_async(ptr, kRegionSize, agent, 0, nullptr, signal));
    ASSERT_TRUE(WaitForSvmCompletion(signal))
        << "timed out waiting for SVM operation to complete";
  };

  void* ptrs_arr[1] = {ptr};
  size_t sizes_arr[1] = {kRegionSize};
  hsa_agent_t dst_arr[1] = {agent};

  // Record timing for prefetch only operation 
  double prefetch_only_us = 0.0;
  for (uint32_t i = 0; i < kNumIters; i++) {
    // Prefetch to pages to cpu first
    hsa_signal_store_relaxed(signal, 1);
    ASSERT_SUCCESS(hsa_amd_svm_prefetch_async(ptr, kRegionSize, cpu_agent, 0, nullptr, signal));
    ASSERT_TRUE(WaitForSvmCompletion(signal))
        << "timed out waiting for SVM operation to complete";
    hsa_signal_store_relaxed(signal, 1);

    auto t0 = std::chrono::steady_clock::now();
    ASSERT_SUCCESS(hsa_amd_svm_prefetch_async(ptr, kRegionSize, agent, 0, nullptr, signal));
    ASSERT_TRUE(WaitForSvmCompletion(signal))
        << "timed out waiting for SVM operation to complete";
    auto t1 = std::chrono::steady_clock::now();

    prefetch_only_us += std::chrono::duration<double, std::micro>(t1 - t0).count();
  }

  // Combined API discard_and_prefetch_batch_async
  double fused_us = 0.0;
  for (uint32_t i = 0; i < kNumIters; i++) {
    populate_on_gpu();
    hsa_signal_store_relaxed(signal, 1);
    auto t0 = std::chrono::steady_clock::now();
    ASSERT_SUCCESS(hsa_amd_svm_discard_and_prefetch_batch_async(ptrs_arr, sizes_arr, 1, dst_arr,
                                                                1, 0, nullptr, signal));
    ASSERT_TRUE(WaitForSvmCompletion(signal))
        << "timed out waiting for SVM operation to complete";
    auto t1 = std::chrono::steady_clock::now();
    fused_us += std::chrono::duration<double, std::micro>(t1 - t0).count();
  }

  // discard_batch_async + prefetch_async
  double split_us = 0.0;
  for (uint32_t i = 0; i < kNumIters; i++) {
    populate_on_gpu();
    hsa_signal_store_relaxed(signal, 1);
    auto t0 = std::chrono::steady_clock::now();
    ASSERT_SUCCESS(hsa_amd_svm_discard_batch_async(ptrs_arr, sizes_arr, 1, 0, nullptr, signal));
    ASSERT_TRUE(WaitForSvmCompletion(signal))
        << "timed out waiting for SVM operation to complete";
    hsa_signal_store_relaxed(signal, 1);
    ASSERT_SUCCESS(hsa_amd_svm_prefetch_async(ptr, kRegionSize, agent, 0, nullptr, signal));
    ASSERT_TRUE(WaitForSvmCompletion(signal))
        << "timed out waiting for SVM operation to complete";
    auto t1 = std::chrono::steady_clock::now();
    split_us += std::chrono::duration<double, std::micro>(t1 - t0).count();
  }

  const double fused_avg_ms = fused_us / kNumIters / 1000.0;
  const double split_avg_ms = split_us / kNumIters / 1000.0;
  const double prefetch_avg_ms = prefetch_only_us / kNumIters / 1000.0;

  std::cout << "    discard_and_prefetch_batch_async : " << fused_avg_ms << " ms/iter" << std::endl;
  std::cout << "    discard_batch_async + prefetch   : " << split_avg_ms << " ms/iter" << std::endl;
  std::cout << "    prefetch only                    : " << prefetch_avg_ms << " ms/iter" << std::endl;

  hsa_signal_destroy(signal);
  hsa_amd_vmem_address_free(ptr, kRegionSize);
}

void SvmMemoryTestBasic::TestSVMDiscardAndPrefetchBatch(void) {
  bool svm_supported = false;
  hsa_status_t err = hsa_system_get_info(HSA_AMD_SYSTEM_INFO_SVM_SUPPORTED, &svm_supported);

  if (err != HSA_STATUS_SUCCESS || !svm_supported) {
    std::cout << "  *** SVM is not supported - skipping SVMDiscardAndPrefetchBatch test ***"
              << std::endl;
    return;
  }

  bool xnack_enabled = false;
  err = hsa_system_get_info(HSA_AMD_SYSTEM_INFO_XNACK_ENABLED, &xnack_enabled);
  if (err != HSA_STATUS_SUCCESS || !xnack_enabled) {
    std::cout << "  *** XNACK not enabled - skipping SVMDiscardAndPrefetchBatch test ***"
              << std::endl;
    return;
  }

  std::vector<std::shared_ptr<rocrtst::agent_pools_t>> agent_pools;

  if (verbosity() > 0) {
    PrintMemorySubtestHeader("SVMDiscardAndPrefetchBatch Test");
  }

  ASSERT_SUCCESS(rocrtst::GetAgentPools(&agent_pools));
  for (auto a : agent_pools) {
    for (auto p : a->pools) {
      TestSVMDiscardAndPrefetchBatch(a->agent, p);
    }
  }

  if (verbosity() > 0) {
    std::cout << "    Subtest finished" << std::endl;
    std::cout << kSubTestSeparator << std::endl;
  }
}

void SvmMemoryTestBasic::TestSVMDiscardAndPrefetchBatchPerf(void) {
  bool svm_supported = false;
  hsa_status_t err = hsa_system_get_info(HSA_AMD_SYSTEM_INFO_SVM_SUPPORTED, &svm_supported);

  if (err != HSA_STATUS_SUCCESS || !svm_supported) {
    std::cout << "  *** SVM is not supported - skipping SVMDiscardAndPrefetchBatchPerf test ***"
              << std::endl;
    return;
  }

  bool xnack_enabled = false;
  err = hsa_system_get_info(HSA_AMD_SYSTEM_INFO_XNACK_ENABLED, &xnack_enabled);
  if (err != HSA_STATUS_SUCCESS || !xnack_enabled) {
    std::cout << "  *** XNACK not enabled - skipping SVMDiscardAndPrefetchBatchPerf test ***"
              << std::endl;
    return;
  }

  std::vector<std::shared_ptr<rocrtst::agent_pools_t>> agent_pools;

  if (verbosity() > 0) {
    PrintMemorySubtestHeader("SVMDiscardAndPrefetchBatchPerf Test");
  }

  ASSERT_SUCCESS(rocrtst::GetAgentPools(&agent_pools));
  for (auto a : agent_pools) {
    for (auto p : a->pools) {
      TestSVMDiscardAndPrefetchBatchPerf(a->agent, p);
    }
  }

  if (verbosity() > 0) {
    std::cout << "    Subtest finished" << std::endl;
    std::cout << kSubTestSeparator << std::endl;
  }
}
