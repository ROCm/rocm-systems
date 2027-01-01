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


#include <sys/mman.h>
#include <sys/ioctl.h>
#include "kfd_ioctl.h"
#include <fcntl.h>
#include <unistd.h>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>
#include <memory>
#include <sys/socket.h>
#include <sys/wait.h>
#include <csignal>
#include <setjmp.h>
#include <ctime>

#include "suites/functional/virtual_memory.h"
#include "common/base_rocr_utils.h"
#include "common/common.h"
#include "common/helper_funcs.h"
#include "common/hsatimer.h"
#include "common/concurrent_utils.h"
#include "common/platform_filter.h"
#include "gtest/gtest.h"
#include "hsa/hsa.h"

// HSA_AMD_SYSTEM_INFO_HOST_ALLOC_DMA_BUF_SUPPORTED is an HSA enum constant (in
// hsa.h) first available at hsa_ext_amd.h interface 1.31.
static hsa_status_t QueryHostAllocDmaBufSupported(bool* supported) {
#if HSA_AMD_INTERFACE_VERSION_MINOR >= 31
  return hsa_system_get_info(HSA_AMD_SYSTEM_INFO_HOST_ALLOC_DMA_BUF_SUPPORTED, supported);
#else
  *supported = false;
  return HSA_STATUS_SUCCESS;
#endif
}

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

VirtMemoryTestBasic::VirtMemoryTestBasic(void) : TestBase() {
  set_title("ROCr Virtual Memory Basic Tests");
  set_description(" Tests virtual memory API functions");
}

VirtMemoryTestBasic::~VirtMemoryTestBasic(void) {}

void VirtMemoryTestBasic::TestCreateDestroy(hsa_agent_t agent, hsa_amd_memory_pool_t pool) {
  hsa_agent_t* agents_accessible = nullptr;
  hsa_amd_pointer_info_t ptrInfo = {};
  uint32_t num_agents_accessible = 0;
  std::vector<hsa_agent_t> gpus;
  std::vector<hsa_agent_t> aies;
  rocrtst::pool_info_t pool_i;
  hsa_device_type_t ag_type;
  char ag_name[64];
  void* addrRangeUnmapped;
  hsa_status_t err;
  void* addrRange;

  ASSERT_SUCCESS(hsa_agent_get_info(agent, HSA_AGENT_INFO_DEVICE, &ag_type));

  ASSERT_SUCCESS(rocrtst::AcquirePoolInfo(pool, &pool_i));

  if ((ag_type != HSA_DEVICE_TYPE_GPU && ag_type != HSA_DEVICE_TYPE_CPU) ||
      !pool_i.alloc_allowed) return;

  if (ag_type == HSA_DEVICE_TYPE_CPU && pool_i.segment != HSA_AMD_SEGMENT_GLOBAL) return;

  // Query whether the system supports host memory DMA-BUF allocation via vmem APIs
  const bool is_cpu_pool = (ag_type == HSA_DEVICE_TYPE_CPU);
  bool vmem_host_supported = false;
  ASSERT_SUCCESS(QueryHostAllocDmaBufSupported(&vmem_host_supported));

  // Skip test for CPU pools if host memory DMA-BUF is not supported
  if (is_cpu_pool && !vmem_host_supported) {
    if (verbosity() > 0) {
      std::cout << "    Host memory allocation not supported on this CPU agent - Skipping test." << std::endl;
      std::cout << kSubTestSeparator << std::endl;
    }
    return;
  }

  size_t granule_size = pool_i.alloc_granule;
  const size_t sizeof_addrRangeUnmapped = 10 * granule_size;
  const size_t sizeof_addrRange = 20 * granule_size;

  ASSERT_SUCCESS(hsa_iterate_agents(rocrtst::IterateGPUAgents, &gpus));
  ASSERT_SUCCESS(hsa_iterate_agents(rocrtst::IterateAIEAgents, &aies));
  ASSERT_SUCCESS(hsa_amd_vmem_address_reserve(&addrRange, sizeof_addrRange, 0, 0));
  ASSERT_SUCCESS(hsa_amd_vmem_address_reserve(&addrRangeUnmapped, sizeof_addrRangeUnmapped, 0, 0));

  /* Verify that pointer info for unmapped VA's return expected values */
  ptrInfo.size = sizeof(ptrInfo);
  ASSERT_SUCCESS(hsa_amd_pointer_info(addrRangeUnmapped, &ptrInfo, &malloc, &num_agents_accessible,
                                      &agents_accessible));
  ASSERT_EQ(ptrInfo.type, HSA_EXT_POINTER_TYPE_RESERVED_ADDR);
  ASSERT_EQ(ptrInfo.hostBaseAddress, addrRangeUnmapped);
  /* For unmapped VA, then size is equal to size of address reservation */
  ASSERT_EQ(ptrInfo.sizeInBytes, sizeof_addrRangeUnmapped);
  ASSERT_EQ(num_agents_accessible, 0);
  free(agents_accessible);
  agents_accessible = nullptr;

  /* Verify that pointer info for unmapped VA offset return expected values */
  ptrInfo.size = sizeof(ptrInfo);
  num_agents_accessible = 0;
  agents_accessible = nullptr;
  ASSERT_SUCCESS(hsa_amd_pointer_info(reinterpret_cast<uint8_t*>(addrRangeUnmapped) + 10, &ptrInfo, &malloc,
                                      &num_agents_accessible, &agents_accessible));
  ASSERT_EQ(ptrInfo.type, HSA_EXT_POINTER_TYPE_RESERVED_ADDR);
  ASSERT_EQ(ptrInfo.hostBaseAddress,
            addrRangeUnmapped);  // hostBaseAddress is address of reservation instead of offset.
  /* For unmapped VA, then size is equal to size of address reservation */
  ASSERT_EQ(ptrInfo.sizeInBytes, sizeof_addrRangeUnmapped);
  ASSERT_EQ(num_agents_accessible, 0);
  free(agents_accessible);
  agents_accessible = nullptr;

  hsa_amd_vmem_alloc_handle_t mem_handle;
  const size_t sizeof_mem_handle = 10 * granule_size;
  ASSERT_SUCCESS(
      hsa_amd_vmem_handle_create(pool, sizeof_mem_handle, MEMORY_TYPE_NONE, 0, &mem_handle));

  /* Test alloc properties returns correct memory type and pool handle */
  hsa_amd_memory_pool_t poolRet;
  hsa_amd_memory_type_t memTypeRet;
  ASSERT_SUCCESS(hsa_amd_vmem_get_alloc_properties_from_handle(mem_handle, &poolRet, &memTypeRet));

  ASSERT_EQ(poolRet.handle, pool.handle);
  ASSERT_EQ(memTypeRet, MEMORY_TYPE_NONE);

  hsa_amd_vmem_alloc_handle_t mem_handleTypePinned;
  ASSERT_SUCCESS(hsa_amd_vmem_handle_create(pool, sizeof_mem_handle, MEMORY_TYPE_PINNED, 0,
                                            &mem_handleTypePinned));

  ASSERT_SUCCESS(
      hsa_amd_vmem_get_alloc_properties_from_handle(mem_handleTypePinned, &poolRet, &memTypeRet));
  ASSERT_EQ(poolRet.handle, pool.handle);
  ASSERT_EQ(memTypeRet, MEMORY_TYPE_PINNED);


  ASSERT_SUCCESS(hsa_amd_vmem_map(addrRange, sizeof_mem_handle, 0, mem_handle, 0));

  /* Verity pointer info on mapped addresses */
  ptrInfo.size = sizeof(ptrInfo);
  ASSERT_SUCCESS(hsa_amd_pointer_info(addrRange, &ptrInfo, &malloc, &num_agents_accessible,
                                      &agents_accessible));
  ASSERT_EQ(ptrInfo.type, HSA_EXT_POINTER_TYPE_HSA_VMEM);
  ASSERT_EQ(ptrInfo.sizeInBytes, sizeof_mem_handle);  // size matches memory handle
  ASSERT_EQ(num_agents_accessible, 0);
  free(agents_accessible);
  agents_accessible = nullptr;

  /* An interior address must report the mapping, not the queried pointer.
   * Callers pair the base with sizeInBytes. */
  ptrInfo = {};
  ptrInfo.size = sizeof(ptrInfo);
  num_agents_accessible = 0;
  void* interior = reinterpret_cast<uint8_t*>(addrRange) + granule_size;
  ASSERT_SUCCESS(hsa_amd_pointer_info(interior, &ptrInfo, &malloc, &num_agents_accessible,
                                      &agents_accessible));
  ASSERT_EQ(ptrInfo.type, HSA_EXT_POINTER_TYPE_HSA_VMEM);
  ASSERT_EQ(ptrInfo.hostBaseAddress, addrRange);
  ASSERT_EQ(ptrInfo.agentBaseAddress, addrRange);
  ASSERT_EQ(ptrInfo.sizeInBytes, sizeof_mem_handle);
  ASSERT_EQ(num_agents_accessible, 0);
  free(agents_accessible);
  agents_accessible = nullptr;

  // Access to each GPU should be None
  for (auto gpuIt = gpus.begin(); gpuIt != gpus.end(); ++gpuIt) {
    hsa_access_permission_t perm = HSA_ACCESS_PERMISSION_RW;

    ASSERT_SUCCESS(hsa_amd_vmem_get_access(addrRange, &perm, *gpuIt));
    ASSERT_EQ(perm, HSA_ACCESS_PERMISSION_NONE);
  }

  // For CPU pools, the owning CPU agent itself should also start with no access
  if (is_cpu_pool) {
    hsa_access_permission_t perm = HSA_ACCESS_PERMISSION_RW;
    ASSERT_SUCCESS(hsa_amd_vmem_get_access(addrRange, &perm, agent));
    ASSERT_EQ(perm, HSA_ACCESS_PERMISSION_NONE);
  }

  // Access to each AIE should be None (GPU pools only)
  if (!is_cpu_pool) {
    for (auto aieIt = aies.begin(); aieIt != aies.end(); ++aieIt) {
      hsa_access_permission_t perm = HSA_ACCESS_PERMISSION_RW;

      ASSERT_SUCCESS(hsa_amd_vmem_get_access(addrRange, &perm, *aieIt));
      ASSERT_EQ(perm, HSA_ACCESS_PERMISSION_NONE);
    }
  }

  /* Set RO Access to all GPUs */
  {
    int descIndex = 0;
    hsa_amd_memory_access_desc_t desc[gpus.size()];
    for (auto gpuIt = gpus.begin(); gpuIt != gpus.end(); ++gpuIt) {
      desc[descIndex++] = {HSA_ACCESS_PERMISSION_RO, *gpuIt};
    }
    ASSERT_SUCCESS(hsa_amd_vmem_set_access(addrRange, 10 * granule_size, desc, gpus.size()));
  }

  /* Set RO Access to all AIEs (GPU pools only) */
  if (!is_cpu_pool && !aies.empty()) {
    int descIndex = 0;
    hsa_amd_memory_access_desc_t desc[aies.size()];
    for (auto aieIt = aies.begin(); aieIt != aies.end(); ++aieIt) {
      desc[descIndex++] = {HSA_ACCESS_PERMISSION_RO, *aieIt};
    }
    ASSERT_SUCCESS(hsa_amd_vmem_set_access(addrRange, 10 * granule_size, desc, aies.size()));
  }

  /* Verity pointer info accessible agents on mapped addresses */
  ptrInfo.size = sizeof(ptrInfo);
  ASSERT_SUCCESS(hsa_amd_pointer_info(addrRange, &ptrInfo, &malloc, &num_agents_accessible,
                                      &agents_accessible));
  ASSERT_EQ(ptrInfo.type, HSA_EXT_POINTER_TYPE_HSA_VMEM);
  ASSERT_EQ(ptrInfo.sizeInBytes, sizeof_mem_handle);  // size matches memory handle
  ASSERT_EQ(num_agents_accessible, gpus.size() + (is_cpu_pool ? 0 : aies.size()));
  ASSERT_NE(agents_accessible, nullptr);

  /* Verify agents_accessible is valid */
  for (auto gpuIt = gpus.begin(); gpuIt != gpus.end(); ++gpuIt) {
    bool found = false;
    for (auto i = 0; i < num_agents_accessible; i++) {
      if (agents_accessible[i].handle == (*gpuIt).handle) {
        found = true;
        break;
      }
    }
    ASSERT_EQ(found, true);
  }

  if (!is_cpu_pool) {
    for (auto aieIt = aies.begin(); aieIt != aies.end(); ++aieIt) {
      bool found = false;
      for (auto i = 0; i < num_agents_accessible; i++) {
        if (agents_accessible[i].handle == (*aieIt).handle) {
          found = true;
          break;
        }
      }
      ASSERT_EQ(found, true);
    }
  }

  free(agents_accessible);

  for (auto gpuIt = gpus.begin(); gpuIt != gpus.end(); ++gpuIt) {
    hsa_access_permission_t perm = HSA_ACCESS_PERMISSION_NONE;

    ASSERT_SUCCESS(hsa_amd_vmem_get_access(addrRange, &perm, *gpuIt));
    ASSERT_EQ(perm, HSA_ACCESS_PERMISSION_RO);

    /* addrRangeUnmapped was never mapped, so this is an invalid mapping */
    err = hsa_amd_vmem_get_access(addrRangeUnmapped, &perm, *gpuIt);
    ASSERT_EQ(err, HSA_STATUS_ERROR_INVALID_ALLOCATION);
  }

  if (!is_cpu_pool) {
    for (auto aieIt = aies.begin(); aieIt != aies.end(); ++aieIt) {
      hsa_access_permission_t perm = HSA_ACCESS_PERMISSION_NONE;

      ASSERT_SUCCESS(hsa_amd_vmem_get_access(addrRange, &perm, *aieIt));
      ASSERT_EQ(perm, HSA_ACCESS_PERMISSION_RO);

      /* addrRangeUnmapped was never mapped, so this is an invalid mapping */
      err = hsa_amd_vmem_get_access(addrRangeUnmapped, &perm, *aieIt);
      ASSERT_EQ(err, HSA_STATUS_ERROR_INVALID_ALLOCATION);
    }
  }

  if (!is_cpu_pool && gpus.size() > 1) {
    /* Call set_access with a smaller list of agents, this should leave access to
     * the other GPUs unchanged */
    hsa_amd_memory_access_desc_t desc = {HSA_ACCESS_PERMISSION_RW, gpus[1]};
    ASSERT_SUCCESS(hsa_amd_vmem_set_access(addrRange, 10 * granule_size, &desc, 1));

    size_t i = 0;
    for (i = 0; i < gpus.size(); i++) {
      hsa_access_permission_t perm = HSA_ACCESS_PERMISSION_NONE;

      /* Only 2nd GPU should have RW access */
      ASSERT_SUCCESS(hsa_amd_vmem_get_access(addrRange, &perm, gpus[i]));
      if (i == 1) {
        ASSERT_EQ(perm, HSA_ACCESS_PERMISSION_RW);
      } else {
        ASSERT_EQ(perm, HSA_ACCESS_PERMISSION_RO);
      }
    }
  }

  ASSERT_SUCCESS(hsa_amd_vmem_unmap(addrRange, sizeof_mem_handle));
  ASSERT_SUCCESS(hsa_amd_vmem_handle_release(mem_handle));
  ASSERT_SUCCESS(hsa_amd_vmem_handle_release(mem_handleTypePinned));
  ASSERT_SUCCESS(hsa_amd_vmem_address_free(addrRange, sizeof_addrRange));
  ASSERT_SUCCESS(hsa_amd_vmem_address_free(addrRangeUnmapped, sizeof_addrRangeUnmapped));
}

void VirtMemoryTestBasic::TestCreateDestroy(void) {
  hsa_status_t err;
  std::vector<std::shared_ptr<rocrtst::agent_pools_t>> agent_pools;

  if (verbosity() > 0) {
    PrintMemorySubtestHeader("CreateDestroy Test");
  }
  bool supp = false;
  ASSERT_SUCCESS(hsa_system_get_info(HSA_AMD_SYSTEM_INFO_VIRTUAL_MEM_API_SUPPORTED, (void*)&supp));
  if (!supp) {
    if (verbosity() > 0) {
      std::cout << "    Virtual Memory API not supported on this system - Skipping." << std::endl;
      std::cout << kSubTestSeparator << std::endl;
    }
    return;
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

void VirtMemoryTestBasic::TestRefCount(hsa_agent_t agent, hsa_amd_memory_pool_t pool) {
  rocrtst::pool_info_t pool_i;
  hsa_device_type_t ag_type;
  hsa_status_t err;
  void* addrRange;

  ASSERT_SUCCESS(hsa_agent_get_info(agent, HSA_AGENT_INFO_DEVICE, &ag_type));
  ASSERT_SUCCESS(rocrtst::AcquirePoolInfo(pool, &pool_i));

  if ((ag_type != HSA_DEVICE_TYPE_GPU && ag_type != HSA_DEVICE_TYPE_CPU) ||
      !pool_i.alloc_allowed) return;

  if (ag_type == HSA_DEVICE_TYPE_CPU && pool_i.segment != HSA_AMD_SEGMENT_GLOBAL) return;

  // Query whether this system supports host memory allocation via vmem APIs
  bool vmem_host_supported = false;
  ASSERT_SUCCESS(QueryHostAllocDmaBufSupported(&vmem_host_supported));

  // Skip test for CPU pools if host memory allocation is not supported
  if (ag_type == HSA_DEVICE_TYPE_CPU && !vmem_host_supported) {
    if (verbosity() > 0) {
      std::cout << "    Host memory allocation not supported on this CPU agent - Skipping test." << std::endl;
      std::cout << kSubTestSeparator << std::endl;
    }
    return;
  }

  size_t granule_size = pool_i.alloc_granule;
  if (granule_size == 0) return;

  /* Ten granules, or enough to hold an address 2 MiB into the mapping. */
  const size_t two_mib = 2 * 1024 * 1024;
  const size_t granule_count = std::max<size_t>(10, (two_mib / granule_size) + 2);
  const size_t map_size = granule_count * granule_size;

  ASSERT_SUCCESS(hsa_amd_vmem_address_reserve(&addrRange, map_size, 0, 0));

  hsa_amd_vmem_alloc_handle_t mem_handleA1;
  ASSERT_SUCCESS(
      hsa_amd_vmem_handle_create(pool, map_size, MEMORY_TYPE_NONE, 0, &mem_handleA1));
  ASSERT_SUCCESS(hsa_amd_vmem_map(addrRange, map_size, 0, mem_handleA1, 0));

  /* Allocate duplicate handle from the mapping base. */
  hsa_amd_vmem_alloc_handle_t mem_handleA1Dup;
  ASSERT_SUCCESS(hsa_amd_vmem_retain_alloc_handle(&mem_handleA1Dup, addrRange));
  ASSERT_EQ(mem_handleA1Dup.handle, mem_handleA1.handle);

  /* An address inside the mapping retains the same handle, including the last
   * byte. The byte after the mapping does not. Release each extra retain so
   * the refcount checks below still see one duplicate. */
  auto* base = reinterpret_cast<uint8_t*>(addrRange);

  hsa_amd_vmem_alloc_handle_t interior_handle;
  ASSERT_SUCCESS(hsa_amd_vmem_retain_alloc_handle(&interior_handle, base + two_mib));
  ASSERT_EQ(interior_handle.handle, mem_handleA1.handle);
  ASSERT_SUCCESS(hsa_amd_vmem_handle_release(interior_handle));

  hsa_amd_vmem_alloc_handle_t last_handle;
  ASSERT_SUCCESS(hsa_amd_vmem_retain_alloc_handle(&last_handle, base + map_size - 1));
  ASSERT_EQ(last_handle.handle, mem_handleA1.handle);
  ASSERT_SUCCESS(hsa_amd_vmem_handle_release(last_handle));

  hsa_amd_vmem_alloc_handle_t past_handle;
  err = hsa_amd_vmem_retain_alloc_handle(&past_handle, base + map_size);
  ASSERT_EQ(err, HSA_STATUS_ERROR_INVALID_ALLOCATION);

  /* Try to unmap with incorrect size */
  err = hsa_amd_vmem_unmap(addrRange, 5 * granule_size);
  ASSERT_NE(err, HSA_STATUS_SUCCESS);

  ASSERT_SUCCESS(hsa_amd_vmem_handle_release(mem_handleA1));

  /* Try to release duplicate handle twice - second time should fail */
  ASSERT_SUCCESS(hsa_amd_vmem_handle_release(mem_handleA1Dup));

  /* Already released so should fail*/
  err = hsa_amd_vmem_handle_release(mem_handleA1Dup);
  ASSERT_NE(err, HSA_STATUS_SUCCESS);

  /* Unmap with correct size - un-mapping after releasing the handle is valid */
  ASSERT_SUCCESS(hsa_amd_vmem_unmap(addrRange, map_size));

  /* Try to free with incorrect size */
  err = hsa_amd_vmem_address_free(addrRange, 5 * granule_size);
  ASSERT_NE(err, HSA_STATUS_SUCCESS);

  /* Free with correct size */
  ASSERT_SUCCESS(hsa_amd_vmem_address_free(addrRange, map_size));
}

void VirtMemoryTestBasic::TestRefCount(void) {
  hsa_status_t err;
  std::vector<std::shared_ptr<rocrtst::agent_pools_t>> agent_pools;

  if (verbosity() > 0) {
    PrintMemorySubtestHeader("Reference Count Test");
  }
  bool supp = false;
  ASSERT_SUCCESS(hsa_system_get_info(HSA_AMD_SYSTEM_INFO_VIRTUAL_MEM_API_SUPPORTED, (void*)&supp));
  if (!supp) {
    if (verbosity() > 0) {
      std::cout << "    Virtual Memory API not supported on this system - Skipping." << std::endl;
      std::cout << kSubTestSeparator << std::endl;
    }
    return;
  }
  ASSERT_SUCCESS(rocrtst::GetAgentPools(&agent_pools));

  auto pool_idx = 0;
  for (auto a : agent_pools) {
    for (auto p : a->pools) TestRefCount(a->agent, p);
  }

  if (verbosity() > 0) {
    std::cout << "    Subtest finished" << std::endl;
    std::cout << kSubTestSeparator << std::endl;
  }
}

void VirtMemoryTestBasic::TestPartialMapping(hsa_agent_t agent, hsa_amd_memory_pool_t pool) {
  rocrtst::pool_info_t pool_i;
  hsa_device_type_t ag_type;
  char ag_name[64];
  void* addrRangeUnmapped;
  hsa_status_t err;
  void* addrRange;

  ASSERT_SUCCESS(hsa_agent_get_info(agent, HSA_AGENT_INFO_DEVICE, &ag_type));

  ASSERT_SUCCESS(rocrtst::AcquirePoolInfo(pool, &pool_i));

  if ((ag_type != HSA_DEVICE_TYPE_GPU && ag_type != HSA_DEVICE_TYPE_CPU) ||
      !pool_i.alloc_allowed) return;

  if (ag_type == HSA_DEVICE_TYPE_CPU && pool_i.segment != HSA_AMD_SEGMENT_GLOBAL) return;

  // Query whether this system supports host memory DMA-BUF allocation via vmem APIs
  bool vmem_host_supported = false;
  ASSERT_SUCCESS(QueryHostAllocDmaBufSupported(&vmem_host_supported));

  // Skip test for CPU pools if host memory DMA-BUF is not supported
  if (ag_type == HSA_DEVICE_TYPE_CPU && !vmem_host_supported) {
    if (verbosity() > 0) {
      std::cout << "    Host memory allocation not supported on this CPU agent - Skipping test." << std::endl;
      std::cout << kSubTestSeparator << std::endl;
    }
    return;
  }

  size_t granule_size = pool_i.alloc_granule;

  /************************************************************************************************
    Map partial chunks within the address range and confirm what overlaps fail.
    Units below are in multiples of granule_size.

              ------------------------------------------------------------------
              | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 |
              ------------------------------------------------------------------
    Step 1:             A   A   A   A   A   A
    Step 2:                                                  B    B    B
    Step 3:                                                                 B
    Step 4:                                     B   B    B

   ***********************************************************************************************/

  ASSERT_SUCCESS(hsa_amd_vmem_address_reserve(&addrRange, 15 * granule_size, 0, 0));

  hsa_amd_vmem_alloc_handle_t mem_handleA;

  // Step 1
  ASSERT_SUCCESS(
      hsa_amd_vmem_handle_create(pool, 8 * granule_size, MEMORY_TYPE_NONE, 0, &mem_handleA));

  ASSERT_SUCCESS(hsa_amd_vmem_map((void*)((uint64_t)addrRange + (2 * granule_size)),
                                  6 * granule_size, 0, mem_handleA, 0));

  // Step 2
  hsa_amd_vmem_alloc_handle_t mem_handleB;
  ASSERT_SUCCESS(
      hsa_amd_vmem_handle_create(pool, 8 * granule_size, MEMORY_TYPE_NONE, 0, &mem_handleB));

  ASSERT_SUCCESS(hsa_amd_vmem_map((void*)((uint64_t)addrRange + (11 * granule_size)),
                                  3 * granule_size, 0, mem_handleB, 0));

  // Step 3
  // Should fail as this is exceeding size of address range
  err = hsa_amd_vmem_map((void*)((uint64_t)addrRange + (14 * granule_size)),
                                  2 * granule_size, 0, mem_handleB, 0);
  ASSERT_NE(err, HSA_STATUS_SUCCESS);

  ASSERT_SUCCESS(hsa_amd_vmem_map((void*)((uint64_t)addrRange + (14 * granule_size)),
                                  1 * granule_size, 0, mem_handleB, 0));

  // Step 4
  // Should fail as this is overlapping with AddressRange[11] already mapped
  err = hsa_amd_vmem_map((void*)((uint64_t)addrRange + (8 * granule_size)),
                                  4 * granule_size, 0, mem_handleB, 0);
  ASSERT_NE(err, HSA_STATUS_SUCCESS);

  ASSERT_SUCCESS(hsa_amd_vmem_map((void*)((uint64_t)addrRange + (8 * granule_size)),
                                  3 * granule_size, 0, mem_handleB, 0));

  // Done, unmap all
  ASSERT_SUCCESS(
      hsa_amd_vmem_unmap((void*)((uint64_t)addrRange + (2 * granule_size)), 6 * granule_size));
  ASSERT_SUCCESS(
      hsa_amd_vmem_unmap((void*)((uint64_t)addrRange + (8 * granule_size)), 3 * granule_size));
  ASSERT_SUCCESS(
      hsa_amd_vmem_unmap((void*)((uint64_t)addrRange + (11 * granule_size)), 3 * granule_size));
  ASSERT_SUCCESS(
      hsa_amd_vmem_unmap((void*)((uint64_t)addrRange + (14 * granule_size)), 1 * granule_size));
  ASSERT_SUCCESS(hsa_amd_vmem_address_free(addrRange, 15 * granule_size));

  ASSERT_SUCCESS(hsa_amd_vmem_handle_release(mem_handleA));
  ASSERT_SUCCESS(hsa_amd_vmem_handle_release(mem_handleB));
}

void VirtMemoryTestBasic::TestPartialMapping(void) {
  hsa_status_t err;
  std::vector<std::shared_ptr<rocrtst::agent_pools_t>> agent_pools;

  if (verbosity() > 0) {
    PrintMemorySubtestHeader("Partial Mapping Test");
  }

  bool supp = false;
  ASSERT_SUCCESS(hsa_system_get_info(HSA_AMD_SYSTEM_INFO_VIRTUAL_MEM_API_SUPPORTED, (void*)&supp));
  if (!supp) {
    if (verbosity() > 0) {
      std::cout << "    Virtual Memory API not supported on this system - Skipping." << std::endl;
      std::cout << kSubTestSeparator << std::endl;
    }
    return;
  }

  ASSERT_SUCCESS(rocrtst::GetAgentPools(&agent_pools));

  auto pool_idx = 0;
  for (auto a : agent_pools) {
    for (auto p : a->pools) TestPartialMapping(a->agent, p);
  }

  if (verbosity() > 0) {
    std::cout << "    Subtest finished" << std::endl;
    std::cout << kSubTestSeparator << std::endl;
  }
}

typedef struct __attribute__((aligned(16))) args_t {
  int* a;
  int* b;
  int* c;
} args;

args* kernArgsVirt = NULL;

// Test to check CPU can read & write to GPU memory
void VirtMemoryTestBasic::CPUAccessToGPUMemoryTest(hsa_agent_t cpuAgent, hsa_agent_t gpuAgent,
                                                   hsa_amd_memory_pool_t device_pool) {
  hsa_status_t err;

  rocrtst::pool_info_t pool_i;
  ASSERT_SUCCESS(rocrtst::AcquirePoolInfo(device_pool, &pool_i));

  if (!(pool_i.segment == HSA_AMD_SEGMENT_GLOBAL &&
        pool_i.global_flag == HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_COARSE_GRAINED))
    return;

  hsa_amd_memory_pool_access_t access;
  hsa_amd_agent_memory_pool_get_info(cpuAgent, device_pool, HSA_AMD_AGENT_MEMORY_POOL_INFO_ACCESS,
                                     &access);
  if (access == HSA_AMD_MEMORY_POOL_ACCESS_NEVER_ALLOWED) {
    if (verbosity() > 0) {
      std::cout << "    Test not applicable as system is not large bar - Skipping." << std::endl;
      std::cout << kSubTestSeparator << std::endl;
    }
    return;
  }
  if (!pool_i.alloc_allowed || pool_i.alloc_granule == 0 || pool_i.alloc_alignment == 0) {
    if (verbosity() > 0) {
      std::cout << "    Test not applicable. Skipping." << std::endl;
      std::cout << kSubTestSeparator << std::endl;
    }
    return;
  }

  auto max_alloc_size = pool_i.alloc_granule * 100;
  unsigned int max_element = max_alloc_size / sizeof(unsigned int);
  unsigned int* dev_data = NULL;
  unsigned int* host_data = NULL;
  host_data = (unsigned int*)malloc(max_alloc_size);

  ASSERT_NE(host_data, nullptr);

  for (unsigned int i = 0; i < max_element; ++i) {
    host_data[i] = i;
  }

  hsa_amd_memory_access_desc_t permsAccess[] = {{HSA_ACCESS_PERMISSION_RW, cpuAgent},
                                                {HSA_ACCESS_PERMISSION_RW, gpuAgent}};

  hsa_amd_vmem_alloc_handle_t mem_handle_host, mem_handle_dev;
  ASSERT_SUCCESS(
      hsa_amd_vmem_address_reserve(reinterpret_cast<void**>(&dev_data), max_alloc_size, 0, 0));

  ASSERT_NE(dev_data, nullptr);

  ASSERT_SUCCESS(hsa_amd_vmem_handle_create(device_pool, max_alloc_size, MEMORY_TYPE_NONE, 0,
                                            &mem_handle_dev));
  ASSERT_SUCCESS(
      hsa_amd_vmem_map(reinterpret_cast<void*>(dev_data), max_alloc_size, 0, mem_handle_dev, 0));

  // Give device access to host data
  ASSERT_SUCCESS(hsa_amd_vmem_set_access(dev_data, max_alloc_size, permsAccess, 2));

  // Verify CPU can read & write to GPU memory
  std::cout << "    Verify CPU can read & write to GPU memory" << std::endl;
  for (unsigned int i = 0; i < max_element; ++i) {
    dev_data[i] = i;  // Write to gpu memory directly
  }

  for (unsigned int i = 0; i < max_element; ++i) {
    if (host_data[i] != dev_data[i]) {  // Reading GPU memory
      fprintf(stdout,
              "    Values not mathing !! host_data[%d]:%d ,"
              "dev_data[%d]\n",
              host_data[i], i, dev_data[i]);
    }
  }
  std::cout << "    CPU have read & write to GPU memory successfully" << std::endl;

  // Cleanup
  EXPECT_SUCCESS(hsa_amd_vmem_unmap(dev_data, max_alloc_size));
  EXPECT_SUCCESS(hsa_amd_vmem_handle_release(mem_handle_dev));
  EXPECT_SUCCESS(hsa_amd_vmem_address_free(reinterpret_cast<void*>(dev_data), max_alloc_size));
  free(host_data);
}

void VirtMemoryTestBasic::CPUAccessToGPUMemoryTest(void) {
  hsa_status_t err;
  // find all cpu agents
  std::vector<hsa_agent_t> cpus;
  ASSERT_SUCCESS(hsa_iterate_agents(rocrtst::IterateCPUAgents, &cpus));

  // find all gpu agents
  std::vector<hsa_agent_t> gpus;
  ASSERT_SUCCESS(hsa_iterate_agents(rocrtst::IterateGPUAgents, &gpus));

  if (verbosity() > 0) PrintMemorySubtestHeader("CPU To GPU Access test");

  bool supp = false;
  ASSERT_SUCCESS(hsa_system_get_info(HSA_AMD_SYSTEM_INFO_VIRTUAL_MEM_API_SUPPORTED, (void*)&supp));
  if (!supp) {
    if (verbosity() > 0) {
      std::cout << "    Virtual Memory API not supported on this system - Skipping." << std::endl;
      std::cout << kSubTestSeparator << std::endl;
    }
    return;
  }

  for (unsigned int i = 0; i < gpus.size(); ++i) {
    hsa_amd_memory_pool_t gpu_pool;
    memset(&gpu_pool, 0, sizeof(gpu_pool));
    ASSERT_SUCCESS(
        hsa_amd_agent_iterate_memory_pools(gpus[i], rocrtst::GetGlobalMemoryPool, &gpu_pool));
    if (gpu_pool.handle == 0) {
      std::cout << "    No global mempool in gpu agent" << std::endl;
      return;
    }
    CPUAccessToGPUMemoryTest(cpus[0], gpus[i], gpu_pool);
  }
  if (verbosity() > 0) {
    std::cout << "    Subtest finished" << std::endl;
    std::cout << kSubTestSeparator << std::endl;
  }
}

// Test to check GPU can read & write to CPU memory
void VirtMemoryTestBasic::GPUAccessToCPUMemoryTest(hsa_agent_t cpuAgent, hsa_agent_t gpuAgent,
                                                   hsa_amd_memory_pool_t device_pool) {
  rocrtst::pool_info_t pool_i;
  hsa_device_type_t ag_type;
  char ag_name[64];
  hsa_status_t err;

  ASSERT_SUCCESS(rocrtst::AcquirePoolInfo(device_pool, &pool_i));

  if (!pool_i.alloc_allowed || pool_i.segment != HSA_AMD_SEGMENT_GLOBAL ||
      pool_i.global_flag != HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_COARSE_GRAINED)
    return;

  hsa_amd_memory_pool_access_t access;
  ASSERT_SUCCESS(hsa_amd_agent_memory_pool_get_info(
      cpuAgent, device_pool, HSA_AMD_AGENT_MEMORY_POOL_INFO_ACCESS, &access));

  if (access == HSA_AMD_MEMORY_POOL_ACCESS_NEVER_ALLOWED) {
    if (verbosity() > 0) {
      std::cout << "    Test not applicable as system is not large bar - Skipping." << std::endl;
      std::cout << kSubTestSeparator << std::endl;
      return;
    }
  }

  hsa_queue_t* queue = NULL;  // command queue
  hsa_signal_t signal = {0};  // completion signal

  size_t& granule_size = pool_i.alloc_granule;
  size_t alloc_size = granule_size * 100;
  static const int kMemoryAllocSize = 1024;
  unsigned int max_element = alloc_size / sizeof(unsigned int);

  // get queue size
  uint32_t queue_size = 0;
  ASSERT_SUCCESS(hsa_agent_get_info(gpuAgent, HSA_AGENT_INFO_QUEUE_MAX_SIZE, &queue_size));

  // create queue
  ASSERT_SUCCESS(
      hsa_queue_create(gpuAgent, queue_size, HSA_QUEUE_TYPE_MULTI, NULL, NULL, 0, 0, &queue));

  // Find a memory pool that supports kernel arguments.
  hsa_amd_memory_pool_t kernarg_pool;
  ASSERT_SUCCESS(
      hsa_amd_agent_iterate_memory_pools(cpuAgent, rocrtst::GetKernArgMemoryPool, &kernarg_pool));

  // Get System Memory Pool on the cpuAgent to allocate host side buffers
  hsa_amd_memory_pool_t global_pool;
  ASSERT_SUCCESS(
      hsa_amd_agent_iterate_memory_pools(cpuAgent, rocrtst::GetGlobalMemoryPool, &global_pool));

  struct host_data_t {
    int data[kMemoryAllocSize * 4];
    int dup_data[kMemoryAllocSize * 4];
    int result[kMemoryAllocSize * 4];
  };

  struct dev_data_t {
    int result[kMemoryAllocSize * 4];
  };


  struct host_data_t* host_data;
  struct dev_data_t* dev_data;

  ASSERT_SUCCESS(hsa_amd_memory_pool_allocate(global_pool, sizeof(*host_data), 0,
                                              reinterpret_cast<void**>(&host_data)));

  // Allow gpuAgent access to all allocated system memory.
  ASSERT_SUCCESS(hsa_amd_agents_allow_access(1, &gpuAgent, NULL, host_data));
  ASSERT_SUCCESS(hsa_amd_vmem_address_reserve((void**)&dev_data, sizeof(*dev_data), 0, 0));

  hsa_amd_vmem_alloc_handle_t mem_handle;

  ASSERT_SUCCESS(
      hsa_amd_vmem_handle_create(device_pool, sizeof(*dev_data), MEMORY_TYPE_NONE, 0, &mem_handle));
  ASSERT_SUCCESS(hsa_amd_vmem_map(dev_data, sizeof(*dev_data), 0, mem_handle, 0));

  // Give host and device access to device data
  hsa_amd_memory_access_desc_t permsAccess[] = {{HSA_ACCESS_PERMISSION_RW, gpuAgent},
                                                {HSA_ACCESS_PERMISSION_RW, cpuAgent}};

  ASSERT_SUCCESS(hsa_amd_vmem_set_access(dev_data, sizeof(*dev_data), permsAccess, 2));

  // Allocate the kernel argument buffer from the kernarg_pool.
  ASSERT_SUCCESS(hsa_amd_memory_pool_allocate(kernarg_pool, sizeof(args_t), 0,
                                              reinterpret_cast<void**>(&kernArgsVirt)));

  // initialize the host buffers
  for (int i = 0; i < kMemoryAllocSize; ++i) {
    unsigned int seed = time(NULL);
    host_data->data[i] = 1 + rand_r(&seed) % 1;
    host_data->dup_data[i] = host_data->data[i];
  }

  memset(host_data->result, 0, sizeof(host_data->result));
  memset(dev_data->result, 0, sizeof(dev_data->result));

  ASSERT_SUCCESS(hsa_amd_agents_allow_access(1, &gpuAgent, NULL, kernArgsVirt));

  kernArgsVirt->a = host_data->data;
  kernArgsVirt->b = host_data->result;  // system memory passed to gpu for write
  kernArgsVirt->c = dev_data->result;   // gpu memory to verify that gpu read system data

  // Create the executable, get symbol by name and load the code object
  set_kernel_file_name("gpuReadWrite_kernels.hsaco");
  set_kernel_name("gpuReadWrite");
  ASSERT_SUCCESS(rocrtst::LoadKernelFromObjFile(this, &gpuAgent));

  // Fill the dispatch packet with
  // workgroup_size, grid_size, kernelArgs and completion signal
  // Put it on the queue and launch the kernel by ringing the doorbell

  // create completion signal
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
  aql.kernarg_address = kernArgsVirt;
  aql.completion_signal = signal;

  // const uint32_t queue_size = queue->size;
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
  while (hsa_signal_wait_scacquire(signal, HSA_SIGNAL_CONDITION_LT, 1, (uint64_t)-1,
                                   HSA_WAIT_STATE_ACTIVE)) {
  }
  hsa_signal_store_relaxed(signal, 1);

  // compare device and host side results
  if (verbosity() > 0) {
    std::cout << "    Check GPU has read the system memory" << std::endl;
  }
  for (int i = 0; i < kMemoryAllocSize; ++i) {
    // printf("Verifying data at index[%d]\n", i);
    ASSERT_EQ(dev_data->result[i], host_data->dup_data[i]);
  }

  if (verbosity() > 0) {
    std::cout << "    GPU has read the system memory successfully" << std::endl;
    std::cout << "    Check GPU has written to system memory" << std::endl;
  }
  for (int i = 0; i < kMemoryAllocSize; ++i) {
    ASSERT_EQ(host_data->result[i], i);
  }

  if (verbosity() > 0) {
    std::cout << "    GPU has written to system memory successfully" << std::endl;
  }

  // Cleanup
  EXPECT_SUCCESS(hsa_amd_vmem_unmap(dev_data, sizeof(*dev_data)));
  EXPECT_SUCCESS(hsa_amd_vmem_handle_release(mem_handle));

  if (dev_data) {
    EXPECT_SUCCESS(hsa_amd_vmem_address_free(dev_data, sizeof(*dev_data)));
  }

  if (host_data) hsa_amd_memory_pool_free(host_data);
  if (kernArgsVirt) {
    hsa_amd_memory_pool_free(kernArgsVirt);
  }
  if (signal.handle) {
    hsa_signal_destroy(signal);
  }
  if (queue) {
    hsa_queue_destroy(queue);
  }
}

void VirtMemoryTestBasic::GPUAccessToCPUMemoryTest(void) {
  hsa_status_t err;
  // find all cpu agents
  std::vector<hsa_agent_t> cpus;
  ASSERT_SUCCESS(hsa_iterate_agents(rocrtst::IterateCPUAgents, &cpus));

  // find all gpu agents
  std::vector<hsa_agent_t> gpus;
  ASSERT_SUCCESS(hsa_iterate_agents(rocrtst::IterateGPUAgents, &gpus));

  if (verbosity() > 0) PrintMemorySubtestHeader("CPU To GPU Access test");

  bool supp = false;
  ASSERT_SUCCESS(hsa_system_get_info(HSA_AMD_SYSTEM_INFO_VIRTUAL_MEM_API_SUPPORTED, (void*)&supp));
  if (!supp) {
    if (verbosity() > 0) {
      std::cout << "    Virtual Memory API not supported on this system - Skipping." << std::endl;
      std::cout << kSubTestSeparator << std::endl;
    }
    return;
  }

  for (unsigned int i = 0; i < gpus.size(); ++i) {
    hsa_amd_memory_pool_t gpu_pool;
    memset(&gpu_pool, 0, sizeof(gpu_pool));
    ASSERT_SUCCESS(
        hsa_amd_agent_iterate_memory_pools(gpus[i], rocrtst::GetGlobalMemoryPool, &gpu_pool));
    if (gpu_pool.handle == 0) {
      std::cout << "no global mempool in GPU agent" << std::endl;
      return;
    }
    GPUAccessToCPUMemoryTest(cpus[0], gpus[i], gpu_pool);
  }
  if (verbosity() > 0) {
    std::cout << "    Subtest finished" << std::endl;
    std::cout << kSubTestSeparator << std::endl;
  }
}

// Test to check GPU can read & write to GPU memory
void VirtMemoryTestBasic::GPUAccessToGPUMemoryTest(hsa_agent_t cpuAgent, hsa_agent_t gpuAgent,
                                                   hsa_amd_memory_pool_t device_pool) {
  rocrtst::pool_info_t pool_i;
  hsa_device_type_t ag_type;
  char ag_name[64];
  hsa_status_t err;

  ASSERT_SUCCESS(rocrtst::AcquirePoolInfo(device_pool, &pool_i));

  if (!pool_i.alloc_allowed || pool_i.segment != HSA_AMD_SEGMENT_GLOBAL ||
      pool_i.global_flag != HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_COARSE_GRAINED)
    return;

  hsa_amd_memory_pool_access_t access;
  ASSERT_SUCCESS(hsa_amd_agent_memory_pool_get_info(
      cpuAgent, device_pool, HSA_AMD_AGENT_MEMORY_POOL_INFO_ACCESS, &access));

  if (access == HSA_AMD_MEMORY_POOL_ACCESS_NEVER_ALLOWED) {
    if (verbosity() > 0) {
      std::cout << "    Test not applicable as system is not large bar - Skipping." << std::endl;
      std::cout << kSubTestSeparator << std::endl;
      return;
    }
  }

  hsa_queue_t* queue = NULL;  // command queue
  hsa_signal_t signal = {0};  // completion signal

  size_t& granule_size = pool_i.alloc_granule;
  size_t alloc_size = granule_size * 100;
  static const int kMemoryAllocSize = 4096;
  unsigned int max_element = alloc_size / sizeof(unsigned int);

  // get queue size
  uint32_t queue_size = 0;
  ASSERT_SUCCESS(hsa_agent_get_info(gpuAgent, HSA_AGENT_INFO_QUEUE_MAX_SIZE, &queue_size));

  // create queue
  ASSERT_SUCCESS(
      hsa_queue_create(gpuAgent, queue_size, HSA_QUEUE_TYPE_MULTI, NULL, NULL, 0, 0, &queue));

  // Find a memory pool that supports kernel arguments.
  hsa_amd_memory_pool_t kernarg_pool;
  ASSERT_SUCCESS(
      hsa_amd_agent_iterate_memory_pools(cpuAgent, rocrtst::GetKernArgMemoryPool, &kernarg_pool));

  // Get System Memory Pool on the cpuAgent to allocate host side buffers
  hsa_amd_memory_pool_t global_pool;
  ASSERT_SUCCESS(
      hsa_amd_agent_iterate_memory_pools(cpuAgent, rocrtst::GetGlobalMemoryPool, &global_pool));

  struct host_data_t {
    int data[kMemoryAllocSize * 4];
    int gpuWrite[kMemoryAllocSize * 4];
    int result[kMemoryAllocSize * 4];
  };

  struct dev_data_t {
    int data[kMemoryAllocSize * 4];
    int result[kMemoryAllocSize * 4];
  };


  struct host_data_t* host_data;
  struct dev_data_t* dev_data;

  ASSERT_SUCCESS(hsa_amd_memory_pool_allocate(global_pool, sizeof(*host_data), 0,
                                              reinterpret_cast<void**>(&host_data)));

  // Allow gpuAgent access to all allocated system memory.
  ASSERT_SUCCESS(hsa_amd_agents_allow_access(1, &gpuAgent, NULL, host_data));
  ASSERT_SUCCESS(hsa_amd_vmem_address_reserve((void**)&dev_data, sizeof(*dev_data), 0, 0));

  hsa_amd_vmem_alloc_handle_t mem_handle;

  ASSERT_SUCCESS(hsa_amd_vmem_handle_create(device_pool, sizeof(*dev_data), MEMORY_TYPE_PINNED, 0,
                                            &mem_handle));

  ASSERT_SUCCESS(hsa_amd_vmem_map(dev_data, sizeof(*dev_data), 0, mem_handle, 0));

  // Give host and device access to device data
  hsa_amd_memory_access_desc_t permsAccess[] = {{HSA_ACCESS_PERMISSION_RW, gpuAgent}};

  ASSERT_SUCCESS(
      hsa_amd_vmem_set_access(dev_data, sizeof(*dev_data), permsAccess, ARRAY_SIZE(permsAccess)));

  // Allocate the kernel argument buffer from the kernarg_pool.
  ASSERT_SUCCESS(hsa_amd_memory_pool_allocate(kernarg_pool, sizeof(args_t), 0,
                                              reinterpret_cast<void**>(&kernArgsVirt)));

  // create completion signal
  ASSERT_SUCCESS(hsa_signal_create(1, 0, NULL, &signal));

  // initialize the host buffers
  for (int i = 0; i < kMemoryAllocSize; ++i) {
    unsigned int seed = time(NULL);
    host_data->data[i] = 1 + rand_r(&seed) % 1;
  }

  ASSERT_SUCCESS(hsa_amd_memory_async_copy(dev_data->data, gpuAgent, host_data->data, cpuAgent,
                                           kMemoryAllocSize * 4, 0, NULL, signal));

  while (hsa_signal_wait_scacquire(signal, HSA_SIGNAL_CONDITION_LT, 1, (uint64_t)-1,
                                   HSA_WAIT_STATE_ACTIVE)) {
  }
  hsa_signal_store_relaxed(signal, 1);

  memset(host_data->result, 0, sizeof(host_data->result));

  ASSERT_SUCCESS(hsa_amd_agents_allow_access(1, &gpuAgent, NULL, kernArgsVirt));


  kernArgsVirt->a = dev_data->data;
  kernArgsVirt->b = host_data->gpuWrite;  // system memory passed to gpu for write
  kernArgsVirt->c = dev_data->result;     // gpu memory to verify that gpu read system data

  // Create the executable, get symbol by name and load the code object
  set_kernel_file_name("gpuReadWrite_kernels.hsaco");
  set_kernel_name("gpuReadWrite");
  ASSERT_SUCCESS(rocrtst::LoadKernelFromObjFile(this, &gpuAgent));

  // Fill the dispatch packet with
  // workgroup_size, grid_size, kernelArgs and completion signal
  // Put it on the queue and launch the kernel by ringing the doorbell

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
  aql.kernarg_address = kernArgsVirt;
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
  while (hsa_signal_wait_scacquire(signal, HSA_SIGNAL_CONDITION_LT, 1, (uint64_t)-1,
                                   HSA_WAIT_STATE_ACTIVE)) {
  }
  hsa_signal_store_relaxed(signal, 1);

  ASSERT_SUCCESS(hsa_amd_memory_async_copy(host_data->result, cpuAgent, dev_data->result, gpuAgent,
                                           kMemoryAllocSize * 4, 0, NULL, signal));

  while (hsa_signal_wait_scacquire(signal, HSA_SIGNAL_CONDITION_LT, 1, (uint64_t)-1,
                                   HSA_WAIT_STATE_ACTIVE)) {
  }
  // compare device and host side results
  if (verbosity() > 0) {
    std::cout << "    Check GPU has read the system memory" << std::endl;
  }
  for (int i = 0; i < kMemoryAllocSize; ++i) {
    // printf("Verifying data at index[%d]\n", i);
    ASSERT_EQ(host_data->result[i], host_data->data[i]);
  }

  if (verbosity() > 0) {
    std::cout << "    GPU has read the system memory successfully" << std::endl;
    std::cout << "    Check GPU has written to system memory" << std::endl;
  }
  for (int i = 0; i < kMemoryAllocSize; ++i) {
    ASSERT_EQ(host_data->gpuWrite[i], i);
  }

  if (verbosity() > 0) {
    std::cout << "    GPU has written to system memory successfully" << std::endl;
  }

  // Cleanup
  EXPECT_SUCCESS(hsa_amd_vmem_unmap(dev_data, sizeof(*dev_data)));
  EXPECT_SUCCESS(hsa_amd_vmem_handle_release(mem_handle));

  if (dev_data) {
    EXPECT_SUCCESS(hsa_amd_vmem_address_free(dev_data, sizeof(*dev_data)));
  }

  if (host_data) hsa_amd_memory_pool_free(host_data);
  if (kernArgsVirt) {
    hsa_amd_memory_pool_free(kernArgsVirt);
  }
  if (signal.handle) {
    hsa_signal_destroy(signal);
  }
  if (queue) {
    hsa_queue_destroy(queue);
  }
}

void VirtMemoryTestBasic::GPUAccessToGPUMemoryTest(void) {
  hsa_status_t err;
  // find all cpu agents
  std::vector<hsa_agent_t> cpus;
  ASSERT_SUCCESS(hsa_iterate_agents(rocrtst::IterateCPUAgents, &cpus));

  // find all gpu agents
  std::vector<hsa_agent_t> gpus;
  ASSERT_SUCCESS(hsa_iterate_agents(rocrtst::IterateGPUAgents, &gpus));

  if (verbosity() > 0) PrintMemorySubtestHeader("GPU To GPU Access test");

  bool supp = false;
  ASSERT_SUCCESS(hsa_system_get_info(HSA_AMD_SYSTEM_INFO_VIRTUAL_MEM_API_SUPPORTED, (void*)&supp));
  if (!supp) {
    if (verbosity() > 0) {
      std::cout << "    Virtual Memory API not supported on this system - Skipping." << std::endl;
      std::cout << kSubTestSeparator << std::endl;
    }
    return;
  }

  for (unsigned int i = 0; i < gpus.size(); ++i) {
    hsa_amd_memory_pool_t gpu_pool;
    memset(&gpu_pool, 0, sizeof(gpu_pool));
    ASSERT_SUCCESS(
        hsa_amd_agent_iterate_memory_pools(gpus[i], rocrtst::GetGlobalMemoryPool, &gpu_pool));
    if (gpu_pool.handle == 0) {
      std::cout << "no global mempool in GPU agent" << std::endl;
      return;
    }
    GPUAccessToGPUMemoryTest(cpus[0], gpus[i], gpu_pool);
  }
  if (verbosity() > 0) {
    std::cout << "    Subtest finished" << std::endl;
    std::cout << kSubTestSeparator << std::endl;
  }
}

// Latched per test by the caller below, so an unreadable counter is reported
// once rather than once for every agent pool.
static bool vram_skip_reported = false;

void VirtMemoryTestBasic::MemoryAccountingTest(hsa_agent_t agent, hsa_amd_memory_pool_t pool) {
  if (verbosity() > 0) {
    PrintAgentNameAndType(agent);
  }

  hsa_status_t err;
  hsa_amd_memory_pool_access_t access;
  ASSERT_SUCCESS(hsa_amd_agent_memory_pool_get_info(agent, pool, HSA_AMD_AGENT_MEMORY_POOL_INFO_ACCESS, &access));
  if (access == HSA_AMD_MEMORY_POOL_ACCESS_NEVER_ALLOWED) return;

  rocrtst::pool_info_t pool_info;
  err = rocrtst::AcquirePoolInfo(pool, &pool_info);
  if (err != HSA_STATUS_SUCCESS || !pool_info.alloc_allowed) return;

  if (pool_info.segment != HSA_AMD_SEGMENT_GLOBAL) return;

  hsa_device_type_t device_type;
  err = hsa_agent_get_info(agent, HSA_AGENT_INFO_DEVICE, &device_type);
  if (err != HSA_STATUS_SUCCESS || device_type != HSA_DEVICE_TYPE_GPU) return;

  bool vmem_supported = false;
  err = hsa_system_get_info(HSA_AMD_SYSTEM_INFO_VIRTUAL_MEM_API_SUPPORTED, &vmem_supported);
  if (err != HSA_STATUS_SUCCESS || !vmem_supported) return;

  rocrtst::pool_info_t pool_i;

  ASSERT_SUCCESS(rocrtst::AcquirePoolInfo(pool, &pool_i));

  size_t granule_size = pool_i.alloc_rec_granule;
  size_t allocation_size = 10 * granule_size;

  // Queried at each step to check the attribute answers, not compared across
  // steps: it is device-wide, so no comparison of two readings is sound.
  size_t amount_begin = 0, amount_current = 0;
  void* reserved_addr = nullptr;
  hsa_amd_vmem_alloc_handle_t mem_handle;

  ASSERT_SUCCESS(hsa_agent_get_info(agent, (hsa_agent_info_t)HSA_AMD_AGENT_INFO_MEMORY_AVAIL, &amount_begin));

  // MEMORY_AVAIL is device-wide, so any other process on this GPU moves it.
  // The charge against this process is judged on KFD's per-process counter.
  uint64_t vram_before = 0;
  const bool vram_accounted = rocrtst::GetProcessVramUsage(agent, &vram_before);
  // Report the drop rather than passing silently with nothing asserted, once
  // per test: this runs per pool, and one skip per pool inflates the summary.
  if (!vram_accounted && !vram_skip_reported) {
    vram_skip_reported = true;
    rocrtst::SkipCurrentTest("KFD per-process VRAM counter not readable");
  }

  ASSERT_SUCCESS(hsa_amd_vmem_address_reserve(&reserved_addr, allocation_size, 0, 0));

  // The checks below are fatal assertions, so without these guards a failure
  // part way through leaks. They destruct in order: unmap, release, free.
  MAKE_NAMED_SCOPE_GUARD(addrGuard,
                         [&]() { EXPECT_SUCCESS(hsa_amd_vmem_address_free(reserved_addr, allocation_size)); });

  hsa_amd_pointer_info_t ptr_info = {};
  ptr_info.size = sizeof(ptr_info);
  ASSERT_SUCCESS(hsa_amd_pointer_info(reserved_addr, &ptr_info, nullptr, nullptr, nullptr));
  ASSERT_SUCCESS(hsa_amd_vmem_handle_create(pool, allocation_size, MEMORY_TYPE_NONE, 0, &mem_handle));

  MAKE_NAMED_SCOPE_GUARD(handleGuard, [&]() { EXPECT_SUCCESS(hsa_amd_vmem_handle_release(mem_handle)); });

  ASSERT_SUCCESS(hsa_agent_get_info(agent, (hsa_agent_info_t)HSA_AMD_AGENT_INFO_MEMORY_AVAIL, &amount_current));
  // The handle commits the whole reserved size through one KFD allocation, so
  // the charge is exactly it. Address reserve above takes no VRAM.
  if (vram_accounted) {
    uint64_t vram_after_create = 0;
    ASSERT_TRUE(rocrtst::GetProcessVramUsage(agent, &vram_after_create));
    ASSERT_EQ(vram_after_create - vram_before, allocation_size)
        << "VRAM charged to this process before handle create " << vram_before
        << ", after " << vram_after_create << ", requested " << allocation_size << ".";
  }

  ASSERT_SUCCESS(hsa_amd_vmem_map(reserved_addr, allocation_size, 0, mem_handle, 0));

  MAKE_NAMED_SCOPE_GUARD(mapGuard,
                         [&]() { EXPECT_SUCCESS(hsa_amd_vmem_unmap(reserved_addr, allocation_size)); });

  hsa_amd_memory_access_desc_t access_desc = {HSA_ACCESS_PERMISSION_RW, agent};
  ASSERT_SUCCESS(hsa_amd_vmem_set_access(reserved_addr, allocation_size, &access_desc, 1));

  // Dismiss each guard as soon as its release has been attempted, whatever the
  // status: none of these may be given back twice.
  err = hsa_amd_vmem_unmap(reserved_addr, allocation_size);
  mapGuard.Dismiss();
  ASSERT_SUCCESS(err);

  err = hsa_amd_vmem_handle_release(mem_handle);
  handleGuard.Dismiss();
  ASSERT_SUCCESS(err);

  err = hsa_amd_vmem_address_free(reserved_addr, allocation_size);
  addrGuard.Dismiss();
  ASSERT_SUCCESS(err);

  ASSERT_SUCCESS(hsa_agent_get_info(agent, (hsa_agent_info_t)HSA_AMD_AGENT_INFO_MEMORY_AVAIL, &amount_current));

  // The handle is released, so KFD must have refunded the whole charge. Exact:
  // it refunds the same page-aligned figure it charged, and no other process
  // can move this counter.
  if (vram_accounted) {
    uint64_t vram_end = 0;
    ASSERT_TRUE(rocrtst::GetProcessVramUsage(agent, &vram_end));
    ASSERT_EQ(vram_end, vram_before)
        << "VRAM charged to this process before the test " << vram_before
        << ", after releasing everything " << vram_end << ".";
  }
}

void VirtMemoryTestBasic::MemoryAccountingTest(void) {
  hsa_status_t err;
  std::vector<std::shared_ptr<rocrtst::agent_pools_t>> agent_pools;

  if (verbosity() > 0) {
    PrintMemorySubtestHeader("Memory Accounting Test");
  }

  vram_skip_reported = false;
  err = rocrtst::GetAgentPools(&agent_pools);
  ASSERT_EQ(err, HSA_STATUS_SUCCESS);

  auto pool_idx = 0;
  for (auto a : agent_pools) {
    for (auto p : a->pools) {
      if (verbosity() > 0) {
        std::cout << "  Pool " << pool_idx++ << ":" << std::endl;
      }
      MemoryAccountingTest(a->agent, p);
    }
  }

  if (verbosity() > 0) {
    std::cout << "    Subtest finished" << std::endl;
    std::cout << kSubTestSeparator << std::endl;
  }
}

void VirtMemoryTestBasic::TestVirtAddressAlias(hsa_agent_t agent, hsa_amd_memory_pool_t pool) {
  hsa_device_type_t ag_type;
  ASSERT_SUCCESS(hsa_agent_get_info(agent, HSA_AGENT_INFO_DEVICE, &ag_type));
  if (ag_type != HSA_DEVICE_TYPE_CPU) return;

  // Query whether this system supports host memory allocation via vmem APIs
  bool vmem_host_supported = false;
  ASSERT_SUCCESS(QueryHostAllocDmaBufSupported(&vmem_host_supported));

  // Skip test for CPU pools if host memory is not supported
  if (!vmem_host_supported) {
    if (verbosity() > 0) {
      std::cout << "    Host memory allocation not supported on this CPU agent - Skipping test." << std::endl;
      std::cout << kSubTestSeparator << std::endl;
    }
    return;
  }

  rocrtst::pool_info_t pool_i;
  ASSERT_SUCCESS(rocrtst::AcquirePoolInfo(pool, &pool_i));
  if (!pool_i.alloc_allowed || pool_i.segment != HSA_AMD_SEGMENT_GLOBAL) return;

  size_t granule_size = pool_i.alloc_granule;
  size_t alloc_size = granule_size * 10;
  static const int kMemoryAllocSize = static_cast<int>(alloc_size / sizeof(int));

  void* addr1 = nullptr;
  void* addr2 = nullptr;
  ASSERT_SUCCESS(hsa_amd_vmem_address_reserve(&addr1, alloc_size, 0, 0));
  ASSERT_SUCCESS(hsa_amd_vmem_address_reserve(&addr2, alloc_size, 0, 0));

  if (verbosity() > 0) {
    std::cout << "    Reserved VA addr1: " << addr1 << std::endl;
    std::cout << "    Reserved VA addr2: " << addr2 << std::endl;
  }

  hsa_amd_vmem_alloc_handle_t memory_handle;
  ASSERT_SUCCESS(hsa_amd_vmem_handle_create(pool, alloc_size, MEMORY_TYPE_NONE, 0, &memory_handle));

  // Map the same memory handle to both VA ranges (creating VA aliases)
  ASSERT_SUCCESS(hsa_amd_vmem_map(addr1, alloc_size, 0, memory_handle, 0));
  ASSERT_SUCCESS(hsa_amd_vmem_map(addr2, alloc_size, 0, memory_handle, 0));

  if (verbosity() > 0) {
    std::cout << "    Mapped memory_handle to both addr1 and addr2" << std::endl;
  }

  // Both VAs should start with no access
  {
    hsa_access_permission_t perm1 = HSA_ACCESS_PERMISSION_RW;
    hsa_access_permission_t perm2 = HSA_ACCESS_PERMISSION_RW;
    ASSERT_SUCCESS(hsa_amd_vmem_get_access(addr1, &perm1, agent));
    ASSERT_SUCCESS(hsa_amd_vmem_get_access(addr2, &perm2, agent));
    ASSERT_EQ(perm1, HSA_ACCESS_PERMISSION_NONE);
    ASSERT_EQ(perm2, HSA_ACCESS_PERMISSION_NONE);
  }

  // Set RW access on addr1 only
  hsa_amd_memory_access_desc_t access_desc = {HSA_ACCESS_PERMISSION_RW, agent};
  if (verbosity() > 0) {
    std::cout << "    Setting access on addr1..." << std::endl;
  }
  ASSERT_SUCCESS(hsa_amd_vmem_set_access(addr1, alloc_size, &access_desc, 1));

  // addr2 should still have no access
  {
    hsa_access_permission_t perm1 = HSA_ACCESS_PERMISSION_NONE;
    hsa_access_permission_t perm2 = HSA_ACCESS_PERMISSION_RW;
    ASSERT_SUCCESS(hsa_amd_vmem_get_access(addr1, &perm1, agent));
    ASSERT_SUCCESS(hsa_amd_vmem_get_access(addr2, &perm2, agent));
    ASSERT_EQ(perm1, HSA_ACCESS_PERMISSION_RW);
    ASSERT_EQ(perm2, HSA_ACCESS_PERMISSION_NONE);
  }

  // Write to addr1
  int* data1 = reinterpret_cast<int*>(addr1);
  for (int i = 0; i < kMemoryAllocSize; ++i) {
    data1[i] = i;
  }

  // Now set RW access on addr2
  if (verbosity() > 0) {
    std::cout << "    Setting access on addr2 (VA alias)..." << std::endl;
  }
  ASSERT_SUCCESS(hsa_amd_vmem_set_access(addr2, alloc_size, &access_desc, 1));

  // Both VAs should now have RW access
  {
    hsa_access_permission_t perm1 = HSA_ACCESS_PERMISSION_NONE;
    hsa_access_permission_t perm2 = HSA_ACCESS_PERMISSION_NONE;
    ASSERT_SUCCESS(hsa_amd_vmem_get_access(addr1, &perm1, agent));
    ASSERT_SUCCESS(hsa_amd_vmem_get_access(addr2, &perm2, agent));
    ASSERT_EQ(perm1, HSA_ACCESS_PERMISSION_RW);
    ASSERT_EQ(perm2, HSA_ACCESS_PERMISSION_RW);
  }

  // Data written via addr1 must be visible via addr2 (same physical memory)
  if (verbosity() > 0) {
    std::cout << "    Verifying data written via addr1 is visible via addr2..." << std::endl;
  }
  int* data2 = reinterpret_cast<int*>(addr2);
  for (int i = 0; i < kMemoryAllocSize; ++i) {
    ASSERT_EQ(data2[i], i);
  }

  if (verbosity() > 0) {
    std::cout << "    Host VA alias test PASSED - data visible through both aliases" << std::endl;
  }

  // Cleanup
  ASSERT_SUCCESS(hsa_amd_vmem_unmap(addr1, alloc_size));
  ASSERT_SUCCESS(hsa_amd_vmem_unmap(addr2, alloc_size));
  ASSERT_SUCCESS(hsa_amd_vmem_handle_release(memory_handle));
  ASSERT_SUCCESS(hsa_amd_vmem_address_free(addr1, alloc_size));
  ASSERT_SUCCESS(hsa_amd_vmem_address_free(addr2, alloc_size));
}

void VirtMemoryTestBasic::TestVirtAddressAlias(hsa_agent_t cpuAgent, hsa_agent_t gpuAgent,
                                      hsa_amd_memory_pool_t device_pool) {
  rocrtst::pool_info_t pool_i;
  hsa_status_t err;

  ASSERT_SUCCESS(rocrtst::AcquirePoolInfo(device_pool, &pool_i));

  if (!pool_i.alloc_allowed || pool_i.segment != HSA_AMD_SEGMENT_GLOBAL ||
      pool_i.global_flag != HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_COARSE_GRAINED)
    return;

  hsa_amd_memory_pool_access_t access;
  ASSERT_SUCCESS(hsa_amd_agent_memory_pool_get_info(
      cpuAgent, device_pool, HSA_AMD_AGENT_MEMORY_POOL_INFO_ACCESS, &access));

  if (access == HSA_AMD_MEMORY_POOL_ACCESS_NEVER_ALLOWED) {
    if (verbosity() > 0) {
      std::cout << "    Test not applicable as system is not large bar - Skipping." << std::endl;
      std::cout << kSubTestSeparator << std::endl;
    }
    return;
  }

  hsa_queue_t* queue = NULL;
  hsa_signal_t signal = {0};

  size_t& granule_size = pool_i.alloc_granule;
  size_t alloc_size = granule_size * 10;
  static const int kMemoryAllocSize = alloc_size / sizeof(int);

  // Get queue size and create queue
  uint32_t queue_size = 0;
  ASSERT_SUCCESS(hsa_agent_get_info(gpuAgent, HSA_AGENT_INFO_QUEUE_MAX_SIZE, &queue_size));
  ASSERT_SUCCESS(
      hsa_queue_create(gpuAgent, queue_size, HSA_QUEUE_TYPE_MULTI, NULL, NULL, 0, 0, &queue));

  // Find memory pools
  hsa_amd_memory_pool_t kernarg_pool;
  ASSERT_SUCCESS(
      hsa_amd_agent_iterate_memory_pools(cpuAgent, rocrtst::GetKernArgMemoryPool, &kernarg_pool));

  hsa_amd_memory_pool_t global_pool;
  ASSERT_SUCCESS(
      hsa_amd_agent_iterate_memory_pools(cpuAgent, rocrtst::GetGlobalMemoryPool, &global_pool));

  // Reserve two separate virtual address ranges
  void* addr1 = nullptr;
  void* addr2 = nullptr;

  ASSERT_SUCCESS(hsa_amd_vmem_address_reserve(&addr1, alloc_size, 0, 0));
  ASSERT_SUCCESS(hsa_amd_vmem_address_reserve(&addr2, alloc_size, 0, 0));

  if (verbosity() > 0) {
    std::cout << "    Reserved VA addr1: " << addr1 << std::endl;
    std::cout << "    Reserved VA addr2: " << addr2 << std::endl;
  }

  // Create a single memory handle (physical allocation)
  hsa_amd_vmem_alloc_handle_t memory_handle;
  ASSERT_SUCCESS(
      hsa_amd_vmem_handle_create(device_pool, alloc_size, MEMORY_TYPE_NONE, 0, &memory_handle));

  // Map the same memory handle to both VA ranges (creating VA aliases)
  ASSERT_SUCCESS(hsa_amd_vmem_map(addr1, alloc_size, 0, memory_handle, 0));
  ASSERT_SUCCESS(hsa_amd_vmem_map(addr2, alloc_size, 0, memory_handle, 0));

  if (verbosity() > 0) {
    std::cout << "    Mapped memory_handle to both addr1 and addr2" << std::endl;
  }

  // Verify initial per-VA permissions are NONE for both addr1 and addr2
  {
    hsa_access_permission_t perm1 = HSA_ACCESS_PERMISSION_RW;
    hsa_access_permission_t perm2 = HSA_ACCESS_PERMISSION_RW;

    ASSERT_SUCCESS(hsa_amd_vmem_get_access(addr1, &perm1, gpuAgent));
    ASSERT_SUCCESS(hsa_amd_vmem_get_access(addr2, &perm2, gpuAgent));

    if (verbosity() > 0) {
      std::cout << "    Initial permissions - addr1: " << perm1 << ", addr2: " << perm2 << std::endl;
    }

    // Both should start with no access
    ASSERT_EQ(perm1, HSA_ACCESS_PERMISSION_NONE);
    ASSERT_EQ(perm2, HSA_ACCESS_PERMISSION_NONE);
  }

  // Set access permissions on VA alias
  hsa_amd_memory_access_desc_t access_desc[] = {{HSA_ACCESS_PERMISSION_RW, gpuAgent},
                                                {HSA_ACCESS_PERMISSION_RW, cpuAgent}};

  if (verbosity() > 0) {
    std::cout << "    Setting access on addr1..." << std::endl;
  }
  ASSERT_SUCCESS(hsa_amd_vmem_set_access(addr1, alloc_size, access_desc, 2));

  // Verify that access permissions changed only for addr1, not addr2
  {
    hsa_access_permission_t perm1 = HSA_ACCESS_PERMISSION_NONE;
    hsa_access_permission_t perm2 = HSA_ACCESS_PERMISSION_RW;

    ASSERT_SUCCESS(hsa_amd_vmem_get_access(addr1, &perm1, gpuAgent));
    ASSERT_SUCCESS(hsa_amd_vmem_get_access(addr2, &perm2, gpuAgent));

    if (verbosity() > 0) {
      std::cout << "    After setting addr1 - addr1: " << perm1 << ", addr2: " << perm2 << std::endl;
    }

    ASSERT_EQ(perm1, HSA_ACCESS_PERMISSION_RW);
    ASSERT_EQ(perm2, HSA_ACCESS_PERMISSION_NONE);
  }

  // Allocate host buffer for verification
  int* host_data = nullptr;
  ASSERT_SUCCESS(hsa_amd_memory_pool_allocate(global_pool, kMemoryAllocSize * sizeof(int), 0,
                                              reinterpret_cast<void**>(&host_data)));
  ASSERT_SUCCESS(hsa_amd_agents_allow_access(1, &gpuAgent, NULL, host_data));

  // Allocate a dummy buffer for kernArgs->b
  int* dummy_data = nullptr;
  ASSERT_SUCCESS(hsa_amd_memory_pool_allocate(global_pool, kMemoryAllocSize * sizeof(int), 0,
                                              reinterpret_cast<void**>(&dummy_data)));
  ASSERT_SUCCESS(hsa_amd_agents_allow_access(1, &gpuAgent, NULL, dummy_data));

  // Initialize host data
  for (int i = 0; i < kMemoryAllocSize; ++i) {
    host_data[i] = i;
  }

  // Allocate kernel arguments
  args_t* kernArgs = nullptr;
  ASSERT_SUCCESS(hsa_amd_memory_pool_allocate(kernarg_pool, sizeof(args_t), 0,
                                              reinterpret_cast<void**>(&kernArgs)));
  ASSERT_SUCCESS(hsa_amd_agents_allow_access(1, &gpuAgent, NULL, kernArgs));

  // Create completion signal
  ASSERT_SUCCESS(hsa_signal_create(1, 0, NULL, &signal));

  // Load kernel
  set_kernel_file_name("gpuReadWrite_kernels.hsaco");
  set_kernel_name("gpuReadWrite");
  ASSERT_SUCCESS(rocrtst::LoadKernelFromObjFile(this, &gpuAgent));

  // Setup kernel args to write to addr1
  kernArgs->a = host_data;
  kernArgs->b = dummy_data;  // dummy buffer kernel writes to
  kernArgs->c = reinterpret_cast<int*>(addr1);

  // Create and dispatch AQL packet for addr1
  hsa_kernel_dispatch_packet_t aql;
  memset(&aql, 0, sizeof(aql));
  aql.workgroup_size_x = 256;
  aql.workgroup_size_y = 1;
  aql.workgroup_size_z = 1;
  aql.grid_size_x = kMemoryAllocSize;
  aql.grid_size_y = 1;
  aql.grid_size_z = 1;
  aql.kernel_object = kernel_object();
  aql.kernarg_address = kernArgs;
  aql.completion_signal = signal;

  const uint32_t queue_mask = queue->size - 1;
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

  hsa_signal_store_relaxed(queue->doorbell_signal, index);
  while (hsa_signal_wait_scacquire(signal, HSA_SIGNAL_CONDITION_LT, 1, (uint64_t)-1,
                                   HSA_WAIT_STATE_ACTIVE)) {
  }
  hsa_signal_store_relaxed(signal, 1);

  if (verbosity() > 0) {
    std::cout << "    Kernel using addr1 completed successfully" << std::endl;
  }

  // set access permission on second VA alias
  if (verbosity() > 0) {
    std::cout << "    Setting access on addr2 (VA alias)..." << std::endl;
  }
  ASSERT_SUCCESS(hsa_amd_vmem_set_access(addr2, alloc_size, access_desc, 2));

  // Verify that addr2 now has RW access and addr1 remains RW (not clobbered)
  {
    hsa_access_permission_t perm1 = HSA_ACCESS_PERMISSION_NONE;
    hsa_access_permission_t perm2 = HSA_ACCESS_PERMISSION_NONE;

    ASSERT_SUCCESS(hsa_amd_vmem_get_access(addr1, &perm1, gpuAgent));
    ASSERT_SUCCESS(hsa_amd_vmem_get_access(addr2, &perm2, gpuAgent));

    if (verbosity() > 0) {
      std::cout << "    After setting addr2 - addr1: " << perm1 << ", addr2: " << perm2 << std::endl;
    }

    // Verify addr1 was not clobbered
    ASSERT_EQ(perm1, HSA_ACCESS_PERMISSION_RW);
    // Verify addr2 now has RW access
    ASSERT_EQ(perm2, HSA_ACCESS_PERMISSION_RW);
  }

  if (verbosity() > 0) {
    std::cout << "    Verifying data written via addr1 is visible via addr2..." << std::endl;
  }

  int* addr2_data = reinterpret_cast<int*>(addr2);
  for (int i = 0; i < kMemoryAllocSize; ++i) {
    ASSERT_EQ(addr2_data[i], host_data[i]);
  }

  if (verbosity() > 0) {
    std::cout << "    VA alias test PASSED - data visible through both aliases" << std::endl;
  }

  // Cleanup
  ASSERT_SUCCESS(hsa_amd_vmem_unmap(addr1, alloc_size));
  ASSERT_SUCCESS(hsa_amd_vmem_unmap(addr2, alloc_size));
  ASSERT_SUCCESS(hsa_amd_vmem_handle_release(memory_handle));
  ASSERT_SUCCESS(hsa_amd_vmem_address_free(addr1, alloc_size));
  ASSERT_SUCCESS(hsa_amd_vmem_address_free(addr2, alloc_size));

  if (host_data) hsa_amd_memory_pool_free(host_data);
  if (dummy_data) hsa_amd_memory_pool_free(dummy_data);
  if (kernArgs) hsa_amd_memory_pool_free(kernArgs);
  if (signal.handle) hsa_signal_destroy(signal);
  if (queue) hsa_queue_destroy(queue);
}

void VirtMemoryTestBasic::TestVirtAddressAlias(void) {
  hsa_status_t err;

  if (verbosity() > 0) {
    PrintMemorySubtestHeader("VA Alias Access Test");
  }

#ifdef ROCRTST_ASAN
  // The ASAN interceptors do not support multiple VA mappings of one handle,
  // so skip this subtest under ASAN (bug to be filed to compiler-rt).
  if (verbosity() > 0) {
    std::cout << "    Skipping VA alias test under ASAN (vmem aliasing unsupported by interceptors)"
              << std::endl;
    std::cout << kSubTestSeparator << std::endl;
  }
  return;
#endif

  bool supp = false;
  ASSERT_SUCCESS(hsa_system_get_info(HSA_AMD_SYSTEM_INFO_VIRTUAL_MEM_API_SUPPORTED, (void*)&supp));
  if (!supp) {
    if (verbosity() > 0) {
      std::cout << "    Virtual Memory API not supported on this system - Skipping." << std::endl;
      std::cout << kSubTestSeparator << std::endl;
    }
    return;
  }

  // Find all cpu agents
  std::vector<hsa_agent_t> cpus;
  ASSERT_SUCCESS(hsa_iterate_agents(rocrtst::IterateCPUAgents, &cpus));

  // Find all gpu agents
  std::vector<hsa_agent_t> gpus;
  ASSERT_SUCCESS(hsa_iterate_agents(rocrtst::IterateGPUAgents, &gpus));

  // Run on CPU pools - CPU-only alias verification via direct reads/writes
  std::vector<std::shared_ptr<rocrtst::agent_pools_t>> agent_pools;
  ASSERT_SUCCESS(rocrtst::GetAgentPools(&agent_pools));
  for (auto a : agent_pools) {
    for (auto p : a->pools) {
      TestVirtAddressAlias(a->agent, p);
    }
  }
  if (verbosity() > 0) {
    std::cout << "    Host Memory VA alias test done" << std::endl;
  }

  // Run on gpu agent pools
  for (unsigned int i = 0; i < gpus.size(); ++i) {
    hsa_amd_memory_pool_t gpu_pool;
    memset(&gpu_pool, 0, sizeof(gpu_pool));
    ASSERT_SUCCESS(
        hsa_amd_agent_iterate_memory_pools(gpus[i], rocrtst::GetGlobalMemoryPool, &gpu_pool));
    if (gpu_pool.handle == 0) {
      std::cout << "    No global mempool in GPU agent" << std::endl;
      continue;
    }
    TestVirtAddressAlias(cpus[0], gpus[i], gpu_pool);
  }

  if (verbosity() > 0) {
    std::cout << "    Subtest finished" << std::endl;
    std::cout << kSubTestSeparator << std::endl;
  }
}

void VirtMemoryTestBasic::NonContiguousChunks(hsa_agent_t agent, hsa_amd_memory_pool_t pool) {
  hsa_device_type_t ag_type;
  ASSERT_SUCCESS(hsa_agent_get_info(agent, HSA_AGENT_INFO_DEVICE, &ag_type));
  if (ag_type != HSA_DEVICE_TYPE_CPU) return;

  bool vmem_host_supported = false;
  ASSERT_SUCCESS(QueryHostAllocDmaBufSupported(&vmem_host_supported));

  // Skip test for CPU pools if host memory allocation is not supported
  if (!vmem_host_supported) {
    if (verbosity() > 0) {
      std::cout << "    Host memory allocation not supported on this CPU agent - Skipping test." << std::endl;
      std::cout << kSubTestSeparator << std::endl;
    }
    return;
  }

  rocrtst::pool_info_t pool_i;
  ASSERT_SUCCESS(rocrtst::AcquirePoolInfo(pool, &pool_i));
  if (!pool_i.alloc_allowed || pool_i.segment != HSA_AMD_SEGMENT_GLOBAL) return;

  size_t granule_size = pool_i.alloc_granule;
  size_t alloc_size = granule_size * 512;
  const unsigned NUM_BUFFERS = 6;

  void* addr;
  void* addr_chunks[NUM_BUFFERS];
  hsa_amd_vmem_alloc_handle_t mem_handles[NUM_BUFFERS];

  ASSERT_SUCCESS(hsa_amd_vmem_address_reserve((void**)&addr, NUM_BUFFERS * alloc_size, 0, 0));

  for (unsigned i = 0; i < NUM_BUFFERS; i++) {
    ASSERT_SUCCESS(hsa_amd_vmem_handle_create(pool, alloc_size, MEMORY_TYPE_PINNED, 0,
                                              &(mem_handles[i])));
    addr_chunks[i] = ((uint8_t*)addr) + (i * alloc_size);
  }

  for (unsigned i = 0; i < NUM_BUFFERS; i++) {
    // Map each chunk in reverse order
    ASSERT_SUCCESS(hsa_amd_vmem_map(addr_chunks[i], alloc_size, 0,
                                    mem_handles[NUM_BUFFERS - i - 1], alloc_size));
  }

  hsa_amd_memory_access_desc_t permsAccess[] = {{HSA_ACCESS_PERMISSION_RW, agent}};
  ASSERT_SUCCESS(hsa_amd_vmem_set_access(addr, NUM_BUFFERS * alloc_size, permsAccess,
                                         ARRAY_SIZE(permsAccess)));

  for (unsigned i = 0; i < NUM_BUFFERS; i++) {
    ASSERT_SUCCESS(hsa_amd_vmem_unmap(addr_chunks[i], alloc_size));
  }

  for (unsigned i = 0; i < NUM_BUFFERS; i++) {
    ASSERT_SUCCESS(hsa_amd_vmem_handle_release(mem_handles[i]));
  }
  ASSERT_SUCCESS(hsa_amd_vmem_address_free(addr, NUM_BUFFERS * alloc_size));
}

void VirtMemoryTestBasic::NonContiguousChunks(hsa_agent_t cpuAgent, hsa_agent_t gpuAgent,
                                              hsa_amd_memory_pool_t device_pool) {
  rocrtst::pool_info_t pool_i;
  hsa_device_type_t ag_type;
  char ag_name[64];
  hsa_status_t err;

  ASSERT_SUCCESS(rocrtst::AcquirePoolInfo(device_pool, &pool_i));

  if (!pool_i.alloc_allowed || pool_i.segment != HSA_AMD_SEGMENT_GLOBAL ||
      pool_i.global_flag != HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_COARSE_GRAINED)
    return;

  hsa_amd_memory_pool_access_t access;
  ASSERT_SUCCESS(hsa_amd_agent_memory_pool_get_info(
      cpuAgent, device_pool, HSA_AMD_AGENT_MEMORY_POOL_INFO_ACCESS, &access));

  if (access == HSA_AMD_MEMORY_POOL_ACCESS_NEVER_ALLOWED) {
    if (verbosity() > 0) {
      std::cout << "    Test not applicable as system is not large bar - Skipping." << std::endl;
      std::cout << kSubTestSeparator << std::endl;
      return;
    }
  }

  size_t& granule_size = pool_i.alloc_granule;
  size_t alloc_size = granule_size * 512;
  const unsigned NUM_BUFFERS = 6;

  void* addr;
  void* addr_chunks[NUM_BUFFERS];
  hsa_amd_vmem_alloc_handle_t mem_handles[NUM_BUFFERS];

  static const int kMemoryAllocSize = 4096;
  unsigned int max_element = alloc_size / sizeof(unsigned int);

  ASSERT_SUCCESS(hsa_amd_vmem_address_reserve((void**)&addr, NUM_BUFFERS * alloc_size, 0, 0));

  for (unsigned i = 0; i < NUM_BUFFERS; i++) {
    // Allocate 6 separate memory memory handles
    ASSERT_SUCCESS(hsa_amd_vmem_handle_create(device_pool, alloc_size, MEMORY_TYPE_PINNED, 0,
                                              &(mem_handles[i])));
    addr_chunks[i] = ((uint8_t*)addr) + (i * alloc_size);
  }

  for (unsigned i = 0; i < NUM_BUFFERS; i++) {
    // Map each chunk in reverse order
    ASSERT_SUCCESS(hsa_amd_vmem_map(addr_chunks[i], alloc_size, 0, mem_handles[NUM_BUFFERS - i - 1],
                                    alloc_size));
  }

  hsa_amd_memory_access_desc_t permsAccess[] = {{HSA_ACCESS_PERMISSION_RW, gpuAgent}};

  ASSERT_SUCCESS(hsa_amd_vmem_set_access(addr, NUM_BUFFERS * alloc_size, permsAccess,
                                         ARRAY_SIZE(permsAccess)));

  for (unsigned i = 0; i < NUM_BUFFERS; i++) {
    // TODO Map them in opposite order
    ASSERT_SUCCESS(hsa_amd_vmem_unmap(addr_chunks[i], alloc_size));
  }

  for (unsigned i = 0; i < NUM_BUFFERS; i++) {
    ASSERT_SUCCESS(hsa_amd_vmem_handle_release(mem_handles[i]));
  }

  ASSERT_SUCCESS(hsa_amd_vmem_address_free(addr, NUM_BUFFERS * alloc_size));
}

void VirtMemoryTestBasic::NonContiguousChunks(void) {
  hsa_status_t err;

  if (verbosity() > 0) PrintMemorySubtestHeader("NonContiguousChunks test");

  bool supp = false;
  ASSERT_SUCCESS(hsa_system_get_info(HSA_AMD_SYSTEM_INFO_VIRTUAL_MEM_API_SUPPORTED, (void*)&supp));
  if (!supp) {
    if (verbosity() > 0) {
      std::cout << "    Virtual Memory API not supported on this system - Skipping." << std::endl;
      std::cout << kSubTestSeparator << std::endl;
    }
    return;
  }

  // find all cpu agents
  std::vector<hsa_agent_t> cpus;
  ASSERT_SUCCESS(hsa_iterate_agents(rocrtst::IterateCPUAgents, &cpus));

  // find all gpu agents
  std::vector<hsa_agent_t> gpus;
  ASSERT_SUCCESS(hsa_iterate_agents(rocrtst::IterateGPUAgents, &gpus));

  for (unsigned int i = 0; i < gpus.size(); ++i) {
    hsa_amd_memory_pool_t gpu_pool;
    memset(&gpu_pool, 0, sizeof(gpu_pool));
    ASSERT_SUCCESS(
        hsa_amd_agent_iterate_memory_pools(gpus[i], rocrtst::GetGlobalMemoryPool, &gpu_pool));
    if (gpu_pool.handle == 0) {
      std::cout << "no global mempool in GPU agent" << std::endl;
      return;
    }
    NonContiguousChunks(cpus[0], gpus[i], gpu_pool);
  }

  // Run on CPU agent pools
  std::vector<std::shared_ptr<rocrtst::agent_pools_t>> agent_pools;
  ASSERT_SUCCESS(rocrtst::GetAgentPools(&agent_pools));
  for (auto a : agent_pools) {
    for (auto p : a->pools) {
      NonContiguousChunks(a->agent, p);
    }
  }

}

void VirtMemoryTestBasic::TestGpuAccessToHostMemoryAllocation(void) {
  bool supp = false;
  ASSERT_SUCCESS(hsa_system_get_info(HSA_AMD_SYSTEM_INFO_VIRTUAL_MEM_API_SUPPORTED, (void*)&supp));
  if (!supp) {
    if (verbosity() > 0) {
      std::cout << "    Virtual Memory API not supported on this system - Skipping." << std::endl;
      std::cout << kSubTestSeparator << std::endl;
    }
    return;
  }

  if (verbosity() > 0) PrintMemorySubtestHeader("GPU Access To Host Memory Allocation test");

  std::vector<hsa_agent_t> gpus;
  ASSERT_SUCCESS(hsa_iterate_agents(rocrtst::IterateGPUAgents, &gpus));
  ASSERT_GT(gpus.size(), 0);

  std::vector<std::shared_ptr<rocrtst::agent_pools_t>> agent_pools;
  ASSERT_SUCCESS(rocrtst::GetAgentPools(&agent_pools));

  for (auto& a : agent_pools) {
    hsa_device_type_t ag_type;
    ASSERT_SUCCESS(hsa_agent_get_info(a->agent, HSA_AGENT_INFO_DEVICE, &ag_type));
    if (ag_type != HSA_DEVICE_TYPE_CPU) continue;
    for (auto& p : a->pools) {
      for (auto& gpu_agent : gpus) {
        TestGpuAccessToHostMemoryAllocation(a->agent, gpu_agent, p);
      }
    }
  }

  if (verbosity() > 0) {
    std::cout << "    Subtest finished" << std::endl;
    std::cout << kSubTestSeparator << std::endl;
  }
}

void VirtMemoryTestBasic::SetUp(void) {
  hsa_status_t err;

  TestBase::SetUp();
  if (test_skipped_) return;

  ASSERT_SUCCESS(rocrtst::SetDefaultAgents(this));
  ASSERT_SUCCESS(rocrtst::SetPoolsTypical(this));

  return;
}

void VirtMemoryTestBasic::Run(void) {
  // Compare required profile for this test case with what we're actually
  // running on
  if (!rocrtst::CheckProfile(this)) {
    return;
  }

  TestBase::Run();
}

void VirtMemoryTestBasic::DisplayTestInfo(void) { TestBase::DisplayTestInfo(); }

void VirtMemoryTestBasic::DisplayResults(void) const {
  // Compare required profile for this test case with what we're actually
  // running on
  if (!rocrtst::CheckProfile(this)) {
    return;
  }

  return;
}

void VirtMemoryTestBasic::Close() {
  // This will close handles opened within rocrtst utility calls and call
  // hsa_shut_down(), so it should be done after other hsa cleanup
  TestBase::Close();
}

VirtMemoryTestInterProcess::VirtMemoryTestInterProcess(PoolType pool_type) : TestBase(), pool_type_(pool_type) {
  const char* pool_name = "Device pool";
  if (pool_type == PoolType::kCpuPool) pool_name = "CPU pool";
  if (pool_type == PoolType::kPeerGpuHostAccess) pool_name = "peer GPU Host access";
  set_title((std::string("ROCr Virtual Memory Test - InterProcess (") + pool_name + ")").c_str());
  set_description(" Tests Virtual Memory API with memory shared between two processes");
}

VirtMemoryTestInterProcess::~VirtMemoryTestInterProcess(void) {}

// See if the other process wrote an error value to the token; if not, write
// the newVal to the token.
static int CheckAndSetToken(std::atomic<int>* token, int newVal) {
  if (*token == -1) {
    return -1;
  } else {
    *token = newVal;
  }

  return 0;
}

static void ClearShared(SharedVirtMem* s) {
  s->token = 0;
  s->count = 0;
  s->size = 0;
  s->child_status = 0;
  s->parent_status = 0;
  memset(&s->sv, 0, sizeof(s->sv));
}

// Any 1-time setup involving member variables used in the rest of the test
// should be done here.
void VirtMemoryTestInterProcess::SetUp(void) {
  if (!checkPlatformFiltering()) return;

  hsa_status_t err;

  // We must fork process before doing HSA stuff, specifically, hsa_init, as
  // each process needs to do this.
  // Allocate linux shared_ memory.
  shared_ = reinterpret_cast<SharedVirtMem*>(mmap(
      nullptr, sizeof(SharedVirtMem), PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0));
  ASSERT_NE(shared_, MAP_FAILED) << "mmap failed to allocated shared_ memory";

  // Initialize shared control block to zeros. The field "token"
  // is used to signal state changes between the 2 processes.
  ClearShared(shared_);

  if (socketpair(AF_UNIX, SOCK_DGRAM, 0, shared_->sv) != 0) {
    std::cout << "Failed to create Unix-domain socket pair" << std::endl;
    ASSERT_EQ(0, 1);
  }

  // Spawn second process and verify communication
  child_ = 0;
  child_ = fork();
  ASSERT_NE(-1, child_) << "fork failed";
  std::atomic<int>* token = &shared_->token;
  if (child_ != 0) {
    parentProcess_ = true;

    // Signal to other process we are waiting, and then wait...
    *token = 1;
    while (*token == 1) {
      sched_yield();
    }

    PROCESS_LOG("Second process observed, handshake...\n");
    *token = 1;
    while (*token == 1) {
      sched_yield();
    }

  } else {
    parentProcess_ = false;
    set_verbosity(0);
    PROCESS_LOG("Second process running.\n");

    while (*token == 0) {
      sched_yield();
    }

    int ret;
    ret = CheckAndSetToken(token, 0);
    ASSERT_EQ(0, ret) << "Error detected in child process\n";
    // Wait for handshake
    while (*token == 0) {
      sched_yield();
    }
    ret = CheckAndSetToken(token, 0);
    ASSERT_EQ(0, ret) << "Error detected in child process\n";
  }

  TestBase::SetUp();
  if (test_skipped_) return;

  ASSERT_SUCCESS(rocrtst::SetDefaultAgents(this));
  ASSERT_SUCCESS(rocrtst::SetPoolsTypical(this));

  auto pool = (pool_type_ == PoolType::kCpuPool) ? cpu_pool() : device_pool();
  ASSERT_SUCCESS(hsa_amd_memory_pool_get_info(
      pool, HSA_AMD_MEMORY_POOL_INFO_RUNTIME_ALLOC_GRANULE, &min_mem_granule));

  ASSERT_SUCCESS(hsa_amd_memory_pool_get_info(
      pool, HSA_AMD_MEMORY_POOL_INFO_RUNTIME_ALLOC_REC_GRANULE, &rec_mem_granule));

  return;
}

void VirtMemoryTestInterProcess::Run(void) {
  // Compare required profile for this test case with what we're actually
  // running on
  if (!rocrtst::CheckProfile(this)) {
    return;
  }

  TestBase::Run();

  // Note: Close() (and hsa_shut_down()) will be called from main() for parent.
  // Child process must shut down HSA runtime before exiting.
  if (parentProcess_) {
    ParentProcessImpl();
  } else {
    ChildProcessImpl();
    hsa_shut_down();
    exit(0);
  }
}

void VirtMemoryTestInterProcess::DisplayTestInfo(void) { TestBase::DisplayTestInfo(); }

void VirtMemoryTestInterProcess::DisplayResults(void) const {
  // Compare required profile for this test case with what we're actually
  // running on
  if (!rocrtst::CheckProfile(this)) {
    return;
  }

  return;
}

void VirtMemoryTestInterProcess::Close() {
  // This will close handles opened within rocrtst utility calls and call
  // hsa_shut_down(), so it should be done after other hsa cleanup
  TestBase::Close();
}

/* Send the dmabuf_fd to another process via Unix socket */
int VirtMemoryTestInterProcess::SendDmaBufFd(int socket, int dmabuf_fd) {
  char* iov_str = (char*)"rocrtst";
  struct msghdr msg = {0};
  char buf[CMSG_SPACE(sizeof(dmabuf_fd))];

  memset(buf, '\0', sizeof(buf));

  struct iovec io = {.iov_base = iov_str, .iov_len = strlen(iov_str)};

  msg.msg_iov = &io;
  msg.msg_iovlen = 1;
  msg.msg_control = buf;
  msg.msg_controllen = sizeof(buf);

  struct cmsghdr* cmsg = CMSG_FIRSTHDR(&msg);
  cmsg->cmsg_level = SOL_SOCKET;
  cmsg->cmsg_type = SCM_RIGHTS;
  cmsg->cmsg_len = CMSG_LEN(sizeof(dmabuf_fd));

  // memmove(CMSG_DATA(cmsg), &dmabuf_fd, sizeof(dmabuf_fd));
  memcpy(CMSG_DATA(cmsg), &dmabuf_fd, sizeof(dmabuf_fd));

  msg.msg_controllen = CMSG_SPACE(sizeof(dmabuf_fd));

  size_t sent = sendmsg(socket, &msg, 0);

  return (sent < 0) ? -1 : 0;
}

/* Receive the dmabuf_fd to from process via Unix socket */
int VirtMemoryTestInterProcess::ReceiveDmaBufFd(int socket) {
  struct msghdr msg = {0};

  /* On Mac OS X, the struct iovec is needed, even if it points to minimal data */
  char m_buffer[1];
  struct iovec io = {.iov_base = m_buffer, .iov_len = sizeof(m_buffer)};
  msg.msg_iov = &io;
  msg.msg_iovlen = 1;

  char c_buffer[256];
  msg.msg_control = c_buffer;
  msg.msg_controllen = sizeof(c_buffer);

  size_t rcv = recvmsg(socket, &msg, 0);
  if (rcv < 0) return -1;

  struct cmsghdr* cmsg = CMSG_FIRSTHDR(&msg);

  int fd;
  memmove(&fd, CMSG_DATA(cmsg), sizeof(fd));

  return fd;
}

void VirtMemoryTestInterProcess::ParentProcessImpl() {
  if (pool_type_ == PoolType::kPeerGpuHostAccess) {
    ParentProcessPeerGpuHostAccess();
    return;
  }

  hsa_status_t err;

  void* addrRange = NULL;

  bool supp = false;
  ASSERT_SUCCESS(hsa_system_get_info(HSA_AMD_SYSTEM_INFO_VIRTUAL_MEM_API_SUPPORTED, (void*)&supp));
  if (!supp) {
    if (verbosity() > 0) {
      std::cout << "    Virtual Memory API not supported on this system - Skipping." << std::endl;
      std::cout << kSubTestSeparator << std::endl;
    }
    return;
  }

  ASSERT_SUCCESS(hsa_amd_vmem_address_reserve(&addrRange, 20 * rec_mem_granule, 0, 0));

  auto pool = (pool_type_ == PoolType::kCpuPool) ? cpu_pool() : device_pool();
  hsa_amd_vmem_alloc_handle_t exported_handle;
  ASSERT_SUCCESS(hsa_amd_vmem_handle_create(pool, 20 * rec_mem_granule,
                                            MEMORY_TYPE_NONE, 0, &exported_handle));

  int dmabuf_fd;
  ASSERT_SUCCESS(hsa_amd_vmem_export_shareable_handle(&dmabuf_fd, exported_handle, 0));
  ASSERT_GE(dmabuf_fd, 0);

  // Signal child process that the gpu buffer is ready to read.
  PROCESS_LOG("Parent: Signalling child proces process\n");
  CheckAndSetToken(&shared_->token, 1);

  close(shared_->sv[1]);
  ASSERT_EQ(SendDmaBufFd(shared_->sv[0], dmabuf_fd), 0);

  hsa_amd_vmem_alloc_handle_t imported_handle;
  ASSERT_SUCCESS(hsa_amd_vmem_import_shareable_handle(dmabuf_fd, &imported_handle));

  /* Test importing same handle twice */
  hsa_amd_vmem_alloc_handle_t imported_handle2;
  ASSERT_SUCCESS(hsa_amd_vmem_import_shareable_handle(dmabuf_fd, &imported_handle2));
  ASSERT_SUCCESS(hsa_amd_vmem_map(addrRange, 10 * rec_mem_granule, 0, imported_handle, 0));
  ASSERT_SUCCESS(hsa_amd_vmem_unmap(addrRange, 10 * rec_mem_granule));
  ASSERT_SUCCESS(hsa_amd_vmem_handle_release(imported_handle));
  ASSERT_SUCCESS(hsa_amd_vmem_handle_release(imported_handle2));

  PROCESS_LOG("Parent: Waiting for child process to signal\n");
  while (shared_->token == 1) {
    sched_yield();
  }
  if (shared_->token != 2) {
    shared_->token = -1;
  }
  FORK_ASSERT_EQ(2, shared_->token, "Parent: Error detected in signaling token\n");
  PROCESS_LOG("Parent: Waking upon signal from child process\n");

  ASSERT_SUCCESS(hsa_amd_vmem_handle_release(exported_handle));

  ASSERT_SUCCESS(hsa_amd_vmem_address_free(addrRange, 20 * rec_mem_granule));

  PROCESS_LOG("Parent: Virtual Memory test PASSED\n");
}

void VirtMemoryTestInterProcess::ChildProcessImpl() {
  if (pool_type_ == PoolType::kPeerGpuHostAccess) {
    ChildProcessPeerGpuHostAccess();
    return;
  }

  int dmabuf_fd = -1;
  bool supp = false;
  hsa_status_t err;
  ASSERT_SUCCESS(hsa_system_get_info(HSA_AMD_SYSTEM_INFO_VIRTUAL_MEM_API_SUPPORTED, (void*)&supp));
  if (!supp) {
    if (verbosity() > 0) {
      std::cout << "    Virtual Memory API not supported on this system - Skipping." << std::endl;
      std::cout << kSubTestSeparator << std::endl;
    }
    return;
  }

  void* addrRange = NULL;
  ASSERT_SUCCESS(hsa_amd_vmem_address_reserve(&addrRange, 20 * rec_mem_granule, 0, 0));

  // Yield until shared token value changes i.e. is updated by parent.
  // Validate parent's update is per expectation
  PROCESS_LOG("Child: Waiting for parent process to signal\n");
  while (shared_->token == 0) {
    sched_yield();
  }
  if (shared_->token != 1) {
    shared_->token = -1;
  }
  FORK_ASSERT_EQ(1, shared_->token, "Child: Error detected in signaling token\n");
  PROCESS_LOG("Child: Waking upon signal from parent process\n");

  close(shared_->sv[0]);
  dmabuf_fd = ReceiveDmaBufFd(shared_->sv[1]);

  hsa_amd_vmem_alloc_handle_t imported_handle;
  ASSERT_SUCCESS(hsa_amd_vmem_import_shareable_handle(dmabuf_fd, &imported_handle));
  ASSERT_SUCCESS(hsa_amd_vmem_map(addrRange, 10 * rec_mem_granule, 0, imported_handle, 0));

  // Verify set_access api works on an imported handle for every CPU and GPU agent
  {
    std::vector<hsa_agent_t> cpus;
    std::vector<hsa_agent_t> gpus;
    EXPECT_SUCCESS(hsa_iterate_agents(rocrtst::IterateCPUAgents, &cpus));
    EXPECT_SUCCESS(hsa_iterate_agents(rocrtst::IterateGPUAgents, &gpus));

    // gpu agents
    std::vector<hsa_amd_memory_access_desc_t> gpu_desc;
    for (const auto& gpu : gpus) gpu_desc.push_back({HSA_ACCESS_PERMISSION_RW, gpu});
    PROCESS_LOG("Child: set_access on imported handle for all available GPU agents\n");
    EXPECT_SUCCESS(hsa_amd_vmem_set_access(addrRange, 10 * rec_mem_granule, gpu_desc.data(), gpu_desc.size()));
    for (const auto& d : gpu_desc) {
      hsa_access_permission_t perm = HSA_ACCESS_PERMISSION_NONE;
      EXPECT_SUCCESS(hsa_amd_vmem_get_access(addrRange, &perm, d.agent_handle));
      EXPECT_EQ(perm, HSA_ACCESS_PERMISSION_RW);
    }

    // cpu agents
    std::vector<hsa_amd_memory_access_desc_t> cpu_desc;
    for (const auto& cpu : cpus) cpu_desc.push_back({HSA_ACCESS_PERMISSION_RW, cpu});
    PROCESS_LOG("Child: set_access on imported handle for all available CPU agents\n");
    EXPECT_SUCCESS(hsa_amd_vmem_set_access(addrRange, 10 * rec_mem_granule, cpu_desc.data(), cpu_desc.size()));
    for (const auto& d : cpu_desc) {
      hsa_access_permission_t perm = HSA_ACCESS_PERMISSION_NONE;
      EXPECT_SUCCESS(hsa_amd_vmem_get_access(addrRange, &perm, d.agent_handle));
      EXPECT_EQ(perm, HSA_ACCESS_PERMISSION_RW);
    }
  }

  ASSERT_SUCCESS(hsa_amd_vmem_unmap(addrRange, 10 * rec_mem_granule));

  PROCESS_LOG("Child: Signalling parent process\n");
  CheckAndSetToken(&shared_->token, 2);

  ASSERT_SUCCESS(hsa_amd_vmem_handle_release(imported_handle));

  PROCESS_LOG("Child: Virtual Memory test PASSED\n");
}

/*
 * Peer-GPU Host access on imported VMM handles (ROCM-35365).
 *
 * Runtime::MappedHandleAllowedAgent::EnableAccess imports an imported dmabuf handle a second time
 * when a CPU agent is granted access, so that it has a DRM fd to mmap through. It used to pick the
 * first GPU agent for that import whatever GPU owned the memory. With the memory on any other GPU,
 * the first GPU ended up holding a second import of a peer GPU's VRAM, and GPU to GPU copies
 * between the owning GPUs stopped completing once two such buffers existed.
 *
 * The buffers have to live on two GPUs that are not the first GPU agent: with the owner equal to
 * the first GPU the wrong choice is also the right one. Hence this test needs three GPUs. The
 * exporter shares one VMM buffer from each of the second and third GPU, the importer grants
 * {owner GPU, CPU} access on both, and the exporter runs large GPU to GPU copies between the two
 * owning GPUs while the importer still holds the imports.
 */
namespace {

// Phases of the peer-GPU Host access test, carried in SharedVirtMem::count.
enum PeerPhase {
  kPeerStart = 0,
  kPeerFdsSent = 1,        // exporter: both dmabuf fds are in the socket
  kPeerImportsReady = 2,   // importer: both buffers imported, mapped and CPU accessible
  kPeerExporterDone = 3,   // exporter: copies finished, importer may release
};

constexpr size_t kPeerNumBufs = 2;               // one exported buffer on each of two GPUs
constexpr size_t kPeerMinGpus = kPeerNumBufs + 1;  // plus the first GPU agent
constexpr size_t kPeerMaxBufSize = 1ull << 30;
constexpr size_t kPeerMinBufSize = 64ull << 20;
constexpr size_t kPeerPatternBytes = 4096;       // written by the importer through its CPU mapping
constexpr int kPeerCopyRounds = 3;
constexpr uint64_t kPeerPhaseTimeoutNs = 120ull * 1000000000ull;
constexpr uint64_t kPeerCopyTimeoutNs = 60ull * 1000000000ull;

uint64_t NowNs() {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return static_cast<uint64_t>(ts.tv_sec) * 1000000000ull + ts.tv_nsec;
}

// Wait for the other process to reach 'phase'. False on timeout or when that process failed.
bool WaitForPeerPhase(SharedVirtMem* shared, int phase, const std::atomic<int>& peer_status) {
  const uint64_t deadline = NowNs() + kPeerPhaseTimeoutNs;
  while (shared->count < phase) {
    if (peer_status < 0 || NowNs() > deadline) return false;
    sched_yield();
  }
  return true;
}

// Both processes derive the owning GPUs from the same enumeration order. The first GPU agent is
// the one the runtime used for the second import.
bool PickPeerGpus(std::vector<hsa_agent_t>* owners, size_t* min_avail) {
  std::vector<hsa_agent_t> gpus;
  if (hsa_iterate_agents(rocrtst::IterateGPUAgents, &gpus) != HSA_STATUS_SUCCESS) return false;
  if (gpus.size() < kPeerMinGpus) return false;

  *min_avail = SIZE_MAX;
  for (size_t i = 1; i <= kPeerNumBufs; ++i) {
    size_t avail = 0;
    if (hsa_agent_get_info(gpus[i], static_cast<hsa_agent_info_t>(HSA_AMD_AGENT_INFO_MEMORY_AVAIL),
                           &avail) != HSA_STATUS_SUCCESS) {
      return false;
    }
    *min_avail = std::min(*min_avail, avail);
    owners->push_back(gpus[i]);
  }
  return true;
}

sigjmp_buf g_peer_fault_env;

void PeerFaultHandler(int) { siglongjmp(g_peer_fault_env, 1); }

// Fill the first kPeerPatternBytes of a buffer through its CPU mapping. False if the mapping
// faults, instead of killing the process.
bool WritePatternThroughCpuMapping(void* va, size_t index) {
  struct sigaction sa = {}, old_bus = {}, old_segv = {};
  sa.sa_handler = PeerFaultHandler;
  sigemptyset(&sa.sa_mask);
  sigaction(SIGBUS, &sa, &old_bus);
  sigaction(SIGSEGV, &sa, &old_segv);

  bool ok = true;
  if (sigsetjmp(g_peer_fault_env, 1) == 0) {
    volatile uint32_t* words = static_cast<volatile uint32_t*>(va);
    for (size_t w = 0; w < kPeerPatternBytes / sizeof(uint32_t); ++w) {
      words[w] = 0xC0DE0000u + static_cast<uint32_t>(index) * 0x100 + static_cast<uint32_t>(w);
    }
    // Push the write-combined stores out before the exporter looks.
    std::atomic_thread_fence(std::memory_order_seq_cst);
  } else {
    ok = false;
  }

  sigaction(SIGBUS, &old_bus, nullptr);
  sigaction(SIGSEGV, &old_segv, nullptr);
  return ok;
}

}  // namespace

void VirtMemoryTestInterProcess::ParentProcessPeerGpuHostAccess() {
  hsa_status_t err;

  bool supp = false;
  ASSERT_SUCCESS(hsa_system_get_info(HSA_AMD_SYSTEM_INFO_VIRTUAL_MEM_API_SUPPORTED, (void*)&supp));
  std::vector<hsa_agent_t> owners;
  size_t min_avail = 0;
  if (!supp || !PickPeerGpus(&owners, &min_avail)) {
    if (verbosity() > 0) {
      std::cout << "    Needs the Virtual Memory API and at least " << kPeerMinGpus
                << " GPUs - Skipping." << std::endl;
      std::cout << kSubTestSeparator << std::endl;
    }
    return;
  }

  hsa_amd_memory_pool_t pools[kPeerNumBufs] = {};
  size_t granule = rec_mem_granule;
  for (size_t i = 0; i < kPeerNumBufs; ++i) {
    ASSERT_SUCCESS(hsa_amd_agent_iterate_memory_pools(owners[i], rocrtst::GetGlobalMemoryPool,
                                                      &pools[i]));
    rocrtst::pool_info_t pool_i;
    if (pools[i].handle == 0 || rocrtst::AcquirePoolInfo(pools[i], &pool_i) != HSA_STATUS_SUCCESS ||
        !pool_i.alloc_allowed) {
      if (verbosity() > 0) std::cout << "    No allocatable GPU pool - Skipping." << std::endl;
      shared_->parent_status = -1;  // Tell the importer to exit instead of waiting out the phase.
      return;
    }
    granule = std::max(granule, pool_i.alloc_rec_granule);
  }

  // Leave room on every GPU for the exported buffer and two copy buffers.
  size_t buf_size = std::min(kPeerMaxBufSize, min_avail / 8) / granule * granule;
  if (buf_size < kPeerMinBufSize) {
    if (verbosity() > 0) std::cout << "    Not enough free GPU memory - Skipping." << std::endl;
    shared_->parent_status = -1;  // Tell the importer to exit instead of waiting out the phase.
    return;
  }
  shared_->size = buf_size;
  PROCESS_LOG("Parent: owners are GPU agents 1 and 2, buffer size %zu MiB\n", buf_size >> 20);

  std::vector<hsa_agent_t> cpus;
  ASSERT_SUCCESS(hsa_iterate_agents(rocrtst::IterateCPUAgents, &cpus));
  ASSERT_FALSE(cpus.empty());

  hsa_amd_vmem_alloc_handle_t handles[kPeerNumBufs] = {};
  void* exported_va[kPeerNumBufs] = {};
  void* copy_src[kPeerNumBufs] = {};
  void* copy_dst[kPeerNumBufs] = {};

  close(shared_->sv[1]);
  for (size_t i = 0; i < kPeerNumBufs; ++i) {
    // The exported VMM buffer, as PyTorch's expandable segments would create it.
    ASSERT_SUCCESS(hsa_amd_vmem_handle_create(pools[i], buf_size, MEMORY_TYPE_NONE, 0, &handles[i]));
    ASSERT_SUCCESS(hsa_amd_vmem_address_reserve(&exported_va[i], buf_size, 0, 0));
    ASSERT_SUCCESS(hsa_amd_vmem_map(exported_va[i], buf_size, 0, handles[i], 0));
    hsa_amd_memory_access_desc_t desc = {HSA_ACCESS_PERMISSION_RW, owners[i]};
    ASSERT_SUCCESS(hsa_amd_vmem_set_access(exported_va[i], buf_size, &desc, 1));

    int dmabuf_fd = -1;
    ASSERT_SUCCESS(hsa_amd_vmem_export_shareable_handle(&dmabuf_fd, handles[i], 0));
    ASSERT_GE(dmabuf_fd, 0);
    ASSERT_EQ(SendDmaBufFd(shared_->sv[0], dmabuf_fd), 0);
    close(dmabuf_fd);

    // The buffers the "broadcast" moves between the two GPUs.
    ASSERT_SUCCESS(hsa_amd_memory_pool_allocate(pools[i], buf_size, 0, &copy_src[i]));
    ASSERT_SUCCESS(hsa_amd_memory_pool_allocate(pools[i], buf_size, 0, &copy_dst[i]));
    ASSERT_SUCCESS(hsa_amd_agents_allow_access(owners.size(), owners.data(), nullptr, copy_src[i]));
    ASSERT_SUCCESS(hsa_amd_agents_allow_access(owners.size(), owners.data(), nullptr, copy_dst[i]));
    ASSERT_SUCCESS(hsa_amd_memory_fill(copy_src[i], 0xA5A50000u + static_cast<uint32_t>(i),
                                       buf_size / sizeof(uint32_t)));
  }
  shared_->count = kPeerFdsSent;

  PROCESS_LOG("Parent: waiting for the importer to grant Host access\n");
  FORK_ASSERT_EQ(true, WaitForPeerPhase(shared_, kPeerImportsReady, shared_->child_status),
                 "Parent: importer did not finish importing\n");

  // The importer wrote a pattern through its CPU mapping. The owning GPU must see it.
  void* host_buf = nullptr;
  ASSERT_SUCCESS(hsa_amd_memory_pool_allocate(cpu_pool(), kPeerPatternBytes, 0, &host_buf));
  ASSERT_SUCCESS(hsa_amd_agents_allow_access(owners.size(), owners.data(), nullptr, host_buf));
  hsa_signal_t sig;
  ASSERT_SUCCESS(hsa_signal_create(1, 0, nullptr, &sig));
  for (size_t i = 0; i < kPeerNumBufs; ++i) {
    memset(host_buf, 0, kPeerPatternBytes);
    hsa_signal_store_screlease(sig, 1);
    ASSERT_SUCCESS(hsa_amd_memory_async_copy(host_buf, cpus[0], exported_va[i], owners[i],
                                             kPeerPatternBytes, 0, nullptr, sig));
    ASSERT_EQ(0, hsa_signal_wait_scacquire(sig, HSA_SIGNAL_CONDITION_LT, 1, kPeerCopyTimeoutNs,
                                           HSA_WAIT_STATE_BLOCKED));
    const uint32_t* words = static_cast<const uint32_t*>(host_buf);
    for (size_t w = 0; w < kPeerPatternBytes / sizeof(uint32_t); ++w) {
      ASSERT_EQ(0xC0DE0000u + static_cast<uint32_t>(i) * 0x100 + w, words[w])
          << "Importer CPU write not visible to the owning GPU, buffer " << i << " word " << w;
    }
  }

  // GPU to GPU traffic between the owners while the importer holds the two imports.
  for (int round = 0; round < kPeerCopyRounds; ++round) {
    hsa_signal_t sigs[kPeerNumBufs];
    for (size_t i = 0; i < kPeerNumBufs; ++i) {
      const size_t j = (i + 1) % kPeerNumBufs;
      ASSERT_SUCCESS(hsa_signal_create(1, 0, nullptr, &sigs[i]));
      ASSERT_SUCCESS(hsa_amd_memory_async_copy(copy_dst[j], owners[j], copy_src[i], owners[i],
                                               buf_size, 0, nullptr, sigs[i]));
    }
    for (size_t i = 0; i < kPeerNumBufs; ++i) {
      const hsa_signal_value_t v = hsa_signal_wait_scacquire(
          sigs[i], HSA_SIGNAL_CONDITION_LT, 1, kPeerCopyTimeoutNs, HSA_WAIT_STATE_BLOCKED);
      if (v != 0) {
        // The GPUs are wedged. Tearing down the runtime would block as well, so stop here and let
        // the importer exit.
        std::cout << "Parent: GPU to GPU copy " << i << " in round " << round
                  << " did not complete in " << kPeerCopyTimeoutNs / 1000000000ull
                  << " s: HANG (ROCM-35365)" << std::endl;
        shared_->count = kPeerExporterDone;
        ADD_FAILURE() << "GPU to GPU copy hung after Host access was granted on imported handles";
        fflush(stdout);
        kill(child_, SIGKILL);
        _exit(EXIT_FAILURE);
      }
    }
    for (size_t i = 0; i < kPeerNumBufs; ++i) hsa_signal_destroy(sigs[i]);
  }

  // The data must have arrived.
  for (size_t i = 0; i < kPeerNumBufs; ++i) {
    const size_t j = (i + 1) % kPeerNumBufs;
    memset(host_buf, 0, kPeerPatternBytes);
    hsa_signal_store_screlease(sig, 1);
    ASSERT_SUCCESS(hsa_amd_memory_async_copy(host_buf, cpus[0], copy_dst[j], owners[j],
                                             kPeerPatternBytes, 0, nullptr, sig));
    ASSERT_EQ(0, hsa_signal_wait_scacquire(sig, HSA_SIGNAL_CONDITION_LT, 1, kPeerCopyTimeoutNs,
                                           HSA_WAIT_STATE_BLOCKED));
    const uint32_t expected = 0xA5A50000u + static_cast<uint32_t>(i);
    for (size_t w = 0; w < kPeerPatternBytes / sizeof(uint32_t); ++w) {
      ASSERT_EQ(expected, static_cast<const uint32_t*>(host_buf)[w]);
    }
  }

  shared_->count = kPeerExporterDone;
  int child_exit = 0;
  ASSERT_EQ(child_, waitpid(child_, &child_exit, 0));
  child_ = 0;
  ASSERT_EQ(0, shared_->child_status) << "Importer reported an error";

  ASSERT_SUCCESS(hsa_signal_destroy(sig));
  ASSERT_SUCCESS(hsa_amd_memory_pool_free(host_buf));
  for (size_t i = 0; i < kPeerNumBufs; ++i) {
    ASSERT_SUCCESS(hsa_amd_memory_pool_free(copy_src[i]));
    ASSERT_SUCCESS(hsa_amd_memory_pool_free(copy_dst[i]));
    ASSERT_SUCCESS(hsa_amd_vmem_unmap(exported_va[i], buf_size));
    ASSERT_SUCCESS(hsa_amd_vmem_handle_release(handles[i]));
    ASSERT_SUCCESS(hsa_amd_vmem_address_free(exported_va[i], buf_size));
  }
  PROCESS_LOG("Parent: peer GPU Host access test PASSED\n");
}

void VirtMemoryTestInterProcess::ChildProcessPeerGpuHostAccess() {
  // Fatal for this process: tell the exporter and leave. There is nothing to clean up that
  // process exit does not do.
#define CHILD_CHECK(expr)                                                                          \
  do {                                                                                             \
    const hsa_status_t status_ = (expr);                                                           \
    if (status_ != HSA_STATUS_SUCCESS) {                                                           \
      std::cerr << "Child: " #expr " failed with " << status_ << " at line " << __LINE__           \
                << std::endl;                                                                      \
      shared_->child_status = -1;                                                                  \
      return;                                                                                      \
    }                                                                                              \
  } while (0)

  bool supp = false;
  CHILD_CHECK(hsa_system_get_info(HSA_AMD_SYSTEM_INFO_VIRTUAL_MEM_API_SUPPORTED, (void*)&supp));
  std::vector<hsa_agent_t> owners;
  size_t min_avail = 0;
  // The exporter takes the same decision from the same data and does not wait for us when it skips.
  if (!supp || !PickPeerGpus(&owners, &min_avail)) return;

  if (!WaitForPeerPhase(shared_, kPeerFdsSent, shared_->parent_status)) {
    // The exporter skipped, or died.
    return;
  }
  const size_t buf_size = shared_->size;

  std::vector<hsa_agent_t> cpus;
  CHILD_CHECK(hsa_iterate_agents(rocrtst::IterateCPUAgents, &cpus));

  close(shared_->sv[0]);
  hsa_amd_vmem_alloc_handle_t imported[kPeerNumBufs] = {};
  void* va[kPeerNumBufs] = {};
  for (size_t i = 0; i < kPeerNumBufs; ++i) {
    const int dmabuf_fd = ReceiveDmaBufFd(shared_->sv[1]);
    if (dmabuf_fd < 0) {
      std::cerr << "Child: failed to receive dmabuf fd " << i << std::endl;
      shared_->child_status = -1;
      return;
    }
    CHILD_CHECK(hsa_amd_vmem_import_shareable_handle(dmabuf_fd, &imported[i]));
    close(dmabuf_fd);
    CHILD_CHECK(hsa_amd_vmem_address_reserve(&va[i], buf_size, 0, 0));
    CHILD_CHECK(hsa_amd_vmem_map(va[i], buf_size, 0, imported[i], 0));

    // What hipMemSetAccess({Device, Host}) asks for: the owning GPU plus the CPU.
    std::vector<hsa_amd_memory_access_desc_t> desc;
    desc.push_back({HSA_ACCESS_PERMISSION_RW, owners[i]});
    for (const auto& cpu : cpus) desc.push_back({HSA_ACCESS_PERMISSION_RW, cpu});
    CHILD_CHECK(hsa_amd_vmem_set_access(va[i], buf_size, desc.data(), desc.size()));

    // The CPU mapping must be usable. A mapping made through the wrong GPU's DRM fd faults.
    if (!WritePatternThroughCpuMapping(va[i], i)) {
      std::cerr << "Child: SIGBUS writing through the CPU mapping of imported buffer " << i
                << ": the mapping was made through a GPU that does not own the memory"
                << std::endl;
      shared_->child_status = -1;
      return;
    }
  }
  PROCESS_LOG("Child: imported both buffers with Host access\n");
  shared_->count = kPeerImportsReady;

  // Keep the imports alive while the exporter's GPUs copy.
  if (!WaitForPeerPhase(shared_, kPeerExporterDone, shared_->parent_status)) {
    std::cerr << "Child: exporter did not finish" << std::endl;
    shared_->child_status = -1;
    return;
  }

  for (size_t i = 0; i < kPeerNumBufs; ++i) {
    CHILD_CHECK(hsa_amd_vmem_unmap(va[i], buf_size));
    CHILD_CHECK(hsa_amd_vmem_handle_release(imported[i]));
    CHILD_CHECK(hsa_amd_vmem_address_free(va[i], buf_size));
  }
  PROCESS_LOG("Child: peer GPU Host access test PASSED\n");
#undef CHILD_CHECK
}

void VirtMemoryTestBasic::TestGpuAccessToHostMemoryAllocation(hsa_agent_t cpu_agent,
                                                               hsa_agent_t gpu_agent,
                                                               hsa_amd_memory_pool_t cpu_pool) {
  // Query whether this system supports host memory DMA-BUF allocation via vmem APIs
  bool vmem_host_supported = false;
  ASSERT_SUCCESS(QueryHostAllocDmaBufSupported(&vmem_host_supported));

  // Skip test if host memory is not supported
  if (!vmem_host_supported) {
    if (verbosity() > 0) {
      std::cout << "    Host memory DMA-BUF allocation not supported on this CPU agent - Skipping test." << std::endl;
      std::cout << kSubTestSeparator << std::endl;
    }
    return;
  }

  // Check if pool supports allocation
  rocrtst::pool_info_t pool_i;
  ASSERT_SUCCESS(rocrtst::AcquirePoolInfo(cpu_pool, &pool_i));
  if (!pool_i.alloc_allowed || pool_i.segment != HSA_AMD_SEGMENT_GLOBAL) return;

  static const int kMemoryAllocSize = 1024;

  /* host data allocated via vmem apis has two sub-regions so that GPU can read and write to the same allocation.
  input[]:  CPU initializes, GPU reads via kernel arg a
  output[]: GPU writes via kernel arg b, CPU verifies later */
  struct vmem_host_data_t {
    int input[kMemoryAllocSize * 4];
    int output[kMemoryAllocSize * 4];
  };

  /* Lives in system memory not allocated via vmem apis, used as kernel arg c so that the GPU
  can write what it read from vmem area into this for independent verification */
  struct host_data_t {
    int result[kMemoryAllocSize * 4];
  };

  // Reserve VA and create a vmem handle from CPU pool
  struct vmem_host_data_t* vmem_data = nullptr;
  size_t vmem_alloc_size = sizeof(*vmem_data);
  // Round up to pool granularity
  vmem_alloc_size = ((vmem_alloc_size + pool_i.alloc_granule - 1) / pool_i.alloc_granule)
                    * pool_i.alloc_granule;

  // Reserve VA
  ASSERT_SUCCESS(hsa_amd_vmem_address_reserve((void**)&vmem_data, vmem_alloc_size, 0, 0));
  ASSERT_NE(vmem_data, nullptr);

  // Create memory handle from system memory
  hsa_amd_vmem_alloc_handle_t mem_handle;
  ASSERT_SUCCESS(hsa_amd_vmem_handle_create(cpu_pool, vmem_alloc_size, MEMORY_TYPE_NONE, 0, &mem_handle));

  // Map the reserved VA to above memory only handle
  ASSERT_SUCCESS(hsa_amd_vmem_map(vmem_data, vmem_alloc_size, 0, mem_handle, 0));

  // Give both GPU and CPU agents RW access to the vmem region
  hsa_amd_memory_access_desc_t permsAccess[] = {{HSA_ACCESS_PERMISSION_RW, gpu_agent},
                                                {HSA_ACCESS_PERMISSION_RW, cpu_agent}};
  ASSERT_SUCCESS(hsa_amd_vmem_set_access(vmem_data, vmem_alloc_size, permsAccess, 2));

  // Create queue
  hsa_queue_t* queue = nullptr;
  uint32_t queue_size = 0;
  ASSERT_SUCCESS(hsa_agent_get_info(gpu_agent, HSA_AGENT_INFO_QUEUE_MAX_SIZE, &queue_size));
  ASSERT_SUCCESS(hsa_queue_create(gpu_agent, queue_size, HSA_QUEUE_TYPE_MULTI, NULL, NULL, 0, 0, &queue));

  // Find memory pools for kernel args and host buffers
  hsa_amd_memory_pool_t kernarg_pool, global_pool;
  ASSERT_SUCCESS(hsa_amd_agent_iterate_memory_pools(cpu_agent, rocrtst::GetKernArgMemoryPool, &kernarg_pool));
  ASSERT_SUCCESS(hsa_amd_agent_iterate_memory_pools(cpu_agent, rocrtst::GetGlobalMemoryPool, &global_pool));

  /* Allocate host_data from regular system memory pool, not via VMEM APIs and
  and allow GPU agent access to it */
  struct host_data_t* host_data = nullptr;
  ASSERT_SUCCESS(hsa_amd_memory_pool_allocate(global_pool, sizeof(*host_data), 0,
                                              reinterpret_cast<void**>(&host_data)));
  ASSERT_SUCCESS(hsa_amd_agents_allow_access(1, &gpu_agent, NULL, host_data));

  // CPU initializes vmem input region with known values (0, 10, 20, ...)
  for (int i = 0; i < kMemoryAllocSize; ++i) {
    vmem_data->input[i] = i * 10;
  }
  // Initialize all verification buffers with zeroes
  memset(vmem_data->output, 0, sizeof(vmem_data->output));
  memset(host_data->result, 0, sizeof(host_data->result));

  // Allocate kernel arguments
  args_t* kernArgs = nullptr;
  ASSERT_SUCCESS(hsa_amd_memory_pool_allocate(kernarg_pool, sizeof(args_t), 0,
                                              reinterpret_cast<void**>(&kernArgs)));
  ASSERT_SUCCESS(hsa_amd_agents_allow_access(1, &gpu_agent, NULL, kernArgs));

  // Kernel: c[i] = a[i]; b[i] = i;
  // a -> vmem input (GPU reads from host vmem area)
  // b -> vmem output (GPU writes indices here)
  // c -> host_data->result (GPU writes values read from a[i] into regular system memory for verification)
  kernArgs->a = vmem_data->input;
  kernArgs->b = vmem_data->output;
  kernArgs->c = host_data->result;

  // Load the kernel
  set_kernel_file_name("gpuReadWrite_kernels.hsaco");
  set_kernel_name("gpuReadWrite");
  ASSERT_SUCCESS(rocrtst::LoadKernelFromObjFile(this, &gpu_agent));

  // Create completion signal
  hsa_signal_t signal = {0};
  ASSERT_SUCCESS(hsa_signal_create(1, 0, NULL, &signal));

  // Create and initialize AQL packet
  hsa_kernel_dispatch_packet_t aql;
  memset(&aql, 0, sizeof(aql));
  aql.workgroup_size_x = 256;
  aql.workgroup_size_y = 1;
  aql.workgroup_size_z = 1;
  aql.grid_size_x = kMemoryAllocSize;
  aql.grid_size_y = 1;
  aql.grid_size_z = 1;
  aql.private_segment_size = 0;
  aql.group_segment_size = 0;
  aql.kernel_object = kernel_object();
  aql.kernarg_address = kernArgs;
  aql.completion_signal = signal;

  const uint32_t queue_mask = queue->size - 1;

  // Submit to queue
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

  // Ring doorbell and wait for completion
  hsa_signal_store_relaxed(queue->doorbell_signal, index);
  while (hsa_signal_wait_scacquire(signal, HSA_SIGNAL_CONDITION_LT, 1, (uint64_t)-1,
                                   HSA_WAIT_STATE_ACTIVE)) {}

  // Kernel did c[i] = a[i], so host_data->result[i] should equal the original input
  for (int i = 0; i < kMemoryAllocSize; ++i) {
    ASSERT_EQ(host_data->result[i], i * 10);
  }
  if (verbosity() > 0) {
    std::cout << "    GPU read from host vmem verified successfully" << std::endl;
  }

  // Kernel did b[i] = i, so vmem_data->output[i] should equal i
  for (int i = 0; i < kMemoryAllocSize; ++i) {
    ASSERT_EQ(vmem_data->output[i], i);
  }
  if (verbosity() > 0) {
    std::cout << "    GPU write to host vmem verified successfully" << std::endl;
  }

  // Cleanup
  EXPECT_SUCCESS(hsa_amd_vmem_unmap(vmem_data, vmem_alloc_size));
  EXPECT_SUCCESS(hsa_amd_vmem_handle_release(mem_handle));
  if (vmem_data) {
    EXPECT_SUCCESS(hsa_amd_vmem_address_free(vmem_data, vmem_alloc_size));
  }
  if (host_data) hsa_amd_memory_pool_free(host_data);
  if (kernArgs) hsa_amd_memory_pool_free(kernArgs);
  if (signal.handle) hsa_signal_destroy(signal);
  if (queue) hsa_queue_destroy(queue);
}

void VirtMemoryTestBasic::ImportedShareableHandleSetAccessAfterFdClose(hsa_agent_t agent,
                                                                       hsa_amd_memory_pool_t pool) {
  rocrtst::pool_info_t pool_i;
  ASSERT_SUCCESS(rocrtst::AcquirePoolInfo(pool, &pool_i));
  if (!pool_i.alloc_allowed || pool_i.segment != HSA_AMD_SEGMENT_GLOBAL) return;

  const size_t alloc_size = pool_i.alloc_granule * 10;
  void* addr = nullptr;
  hsa_amd_vmem_alloc_handle_t exported_handle;
  ASSERT_SUCCESS(
      hsa_amd_vmem_handle_create(pool, alloc_size, MEMORY_TYPE_NONE, 0, &exported_handle));

  int dmabuf_fd = -1;
  ASSERT_SUCCESS(hsa_amd_vmem_export_shareable_handle(&dmabuf_fd, exported_handle, 0));
  ASSERT_GE(dmabuf_fd, 0);

  hsa_amd_vmem_alloc_handle_t imported_handle;
  ASSERT_SUCCESS(hsa_amd_vmem_import_shareable_handle(dmabuf_fd, &imported_handle));

  /* Normal IPC ownership: the importer closes its fd right after import. Per-GPU import is
   * deferred until set_access, so the runtime must keep its own dup of the fd alive. */
  ASSERT_EQ(close(dmabuf_fd), 0);
  dmabuf_fd = -1;

  ASSERT_SUCCESS(hsa_amd_vmem_address_reserve(&addr, alloc_size, 0, 0));
  ASSERT_SUCCESS(hsa_amd_vmem_map(addr, alloc_size, 0, imported_handle, 0));

  /* Release the exporter handle before set_access, matching cross-process IPC where the
   * importer does not retain the exporter's allocation handle. */
  ASSERT_SUCCESS(hsa_amd_vmem_handle_release(exported_handle));

  /* Peer agent access only: imported shareable handles do not support CPU set_access
   * (no mmap_offset on the dmabuf import path). */
  hsa_amd_memory_access_desc_t access_desc = {HSA_ACCESS_PERMISSION_RW, agent};
  ASSERT_SUCCESS(hsa_amd_vmem_set_access(addr, alloc_size, &access_desc, 1));

  hsa_access_permission_t perm = HSA_ACCESS_PERMISSION_NONE;
  ASSERT_SUCCESS(hsa_amd_vmem_get_access(addr, &perm, agent));
  ASSERT_EQ(perm, HSA_ACCESS_PERMISSION_RW);

  ASSERT_SUCCESS(hsa_amd_vmem_unmap(addr, alloc_size));
  ASSERT_SUCCESS(hsa_amd_vmem_handle_release(imported_handle));
  ASSERT_SUCCESS(hsa_amd_vmem_address_free(addr, alloc_size));
}

void VirtMemoryTestBasic::ImportedShareableHandleSetAccessAfterFdClose(void) {
  if (verbosity() > 0) {
    PrintMemorySubtestHeader("Imported Shareable Handle Set Access After FD Close");
  }

  bool supp = false;
  ASSERT_SUCCESS(hsa_system_get_info(HSA_AMD_SYSTEM_INFO_VIRTUAL_MEM_API_SUPPORTED, (void*)&supp));
  if (!supp) {
    if (verbosity() > 0) {
      std::cout << "    Virtual Memory API not supported on this system - Skipping." << std::endl;
      std::cout << kSubTestSeparator << std::endl;
    }
    return;
  }

  std::vector<hsa_agent_t> gpus;
  ASSERT_SUCCESS(hsa_iterate_agents(rocrtst::IterateGPUAgents, &gpus));
  if (gpus.empty()) return;

  for (unsigned int i = 0; i < gpus.size(); ++i) {
    hsa_amd_memory_pool_t gpu_pool = {};
    ASSERT_SUCCESS(
        hsa_amd_agent_iterate_memory_pools(gpus[i], rocrtst::GetGlobalMemoryPool, &gpu_pool));
    if (gpu_pool.handle == 0) continue;
    ImportedShareableHandleSetAccessAfterFdClose(gpus[i], gpu_pool);
  }

  std::vector<hsa_agent_t> aies;
  ASSERT_SUCCESS(hsa_iterate_agents(rocrtst::IterateAIEAgents, &aies));
  for (unsigned int i = 0; i < aies.size(); ++i) {
    hsa_amd_memory_pool_t aie_pool = {};
    ASSERT_SUCCESS(
        hsa_amd_agent_iterate_memory_pools(aies[i], rocrtst::GetGlobalMemoryPool, &aie_pool));
    if (aie_pool.handle == 0) continue;
    ImportedShareableHandleSetAccessAfterFdClose(aies[i], aie_pool);
  }

  if (verbosity() > 0) {
    std::cout << "    Subtest finished" << std::endl;
    std::cout << kSubTestSeparator << std::endl;
  }
}

void VirtMemoryTestBasic::ExportShareableHandlePcieMapping(hsa_agent_t agent,
                                                           hsa_amd_memory_pool_t pool) {
  rocrtst::pool_info_t pool_i;
  ASSERT_SUCCESS(rocrtst::AcquirePoolInfo(pool, &pool_i));
  if (!pool_i.alloc_allowed || pool_i.segment != HSA_AMD_SEGMENT_GLOBAL) return;

  const size_t alloc_size = pool_i.alloc_granule * 10;
  hsa_amd_vmem_alloc_handle_t exported_handle;
  ASSERT_SUCCESS(
      hsa_amd_vmem_handle_create(pool, alloc_size, MEMORY_TYPE_NONE, 0, &exported_handle));

  /* Request the dmabuf be mapped over PCIe (BAR)
   * and fail if this is not supported on this system. */
  int dmabuf_fd = -1;
  hsa_status_t status = hsa_amd_vmem_export_shareable_handle(&dmabuf_fd, exported_handle,
                                                             HSA_AMD_DMABUF_MAPPING_TYPE_PCIE);

  /* PCIe dma-buf mapping is only supported on large-BAR enabled or xgmi connected devices.
   * Unsupported devices return HSA_STATUS_ERROR_NOT_SUPPORTED - treat that as a
   * valid, hardware-gated outcome rather than a test failure. */
  if (status == HSA_STATUS_ERROR_NOT_SUPPORTED) {
    if (verbosity() > 0) {
      std::cout << "    PCIe dma-buf mapping not supported on this agent - Skipping." << std::endl;
    }
    ASSERT_SUCCESS(hsa_amd_vmem_handle_release(exported_handle));
    return;
  }

  ASSERT_SUCCESS(status);
  ASSERT_GE(dmabuf_fd, 0);

  /* The PCIe-mapped fd must round-trip back into a usable vmem handle. */
  hsa_amd_vmem_alloc_handle_t imported_handle;
  ASSERT_SUCCESS(hsa_amd_vmem_import_shareable_handle(dmabuf_fd, &imported_handle));

  ASSERT_EQ(close(dmabuf_fd), 0);

  /* A round-tripped handle is not enough: prove the PCIe-mapped memory is actually usable by
   * the agent. Map it, grant the agent RW access, and DMA a known pattern host->device->host
   * through the agent, verifying the bytes survive the trip over the PCIe BAR. */
  std::vector<hsa_agent_t> cpus;
  ASSERT_SUCCESS(hsa_iterate_agents(rocrtst::IterateCPUAgents, &cpus));
  ASSERT_FALSE(cpus.empty());
  hsa_agent_t cpu_agent = cpus[0];

  hsa_amd_memory_pool_t system_pool = {};
  ASSERT_SUCCESS(
      hsa_amd_agent_iterate_memory_pools(cpu_agent, rocrtst::GetGlobalMemoryPool, &system_pool));

  const unsigned int element_count = alloc_size / sizeof(unsigned int);
  unsigned int* host_src = nullptr;
  unsigned int* host_dst = nullptr;
  ASSERT_SUCCESS(hsa_amd_memory_pool_allocate(system_pool, alloc_size, 0,
                                              reinterpret_cast<void**>(&host_src)));
  ASSERT_SUCCESS(hsa_amd_memory_pool_allocate(system_pool, alloc_size, 0,
                                              reinterpret_cast<void**>(&host_dst)));
  ASSERT_SUCCESS(hsa_amd_agents_allow_access(1, &agent, nullptr, host_src));
  ASSERT_SUCCESS(hsa_amd_agents_allow_access(1, &agent, nullptr, host_dst));
  for (unsigned int i = 0; i < element_count; ++i) {
    host_src[i] = i;
  }
  memset(host_dst, 0, alloc_size);

  void* dev_ptr = nullptr;
  ASSERT_SUCCESS(hsa_amd_vmem_address_reserve(&dev_ptr, alloc_size, 0, 0));
  ASSERT_SUCCESS(hsa_amd_vmem_map(dev_ptr, alloc_size, 0, imported_handle, 0));

  hsa_amd_memory_access_desc_t perms[] = {{HSA_ACCESS_PERMISSION_RW, agent}};
  ASSERT_SUCCESS(hsa_amd_vmem_set_access(dev_ptr, alloc_size, perms, ARRAY_SIZE(perms)));

  hsa_access_permission_t perm = HSA_ACCESS_PERMISSION_NONE;
  ASSERT_SUCCESS(hsa_amd_vmem_get_access(dev_ptr, &perm, agent));
  ASSERT_EQ(perm, HSA_ACCESS_PERMISSION_RW);

  hsa_signal_t signal = {0};
  ASSERT_SUCCESS(hsa_signal_create(1, 0, nullptr, &signal));

  ASSERT_SUCCESS(
      hsa_amd_memory_async_copy(dev_ptr, agent, host_src, cpu_agent, alloc_size, 0, nullptr, signal));
  while (hsa_signal_wait_scacquire(signal, HSA_SIGNAL_CONDITION_LT, 1, (uint64_t)-1,
                                   HSA_WAIT_STATE_ACTIVE)) {
  }
  hsa_signal_store_relaxed(signal, 1);

  ASSERT_SUCCESS(
      hsa_amd_memory_async_copy(host_dst, cpu_agent, dev_ptr, agent, alloc_size, 0, nullptr, signal));
  while (hsa_signal_wait_scacquire(signal, HSA_SIGNAL_CONDITION_LT, 1, (uint64_t)-1,
                                   HSA_WAIT_STATE_ACTIVE)) {
  }

  for (unsigned int i = 0; i < element_count; ++i) {
    ASSERT_EQ(host_dst[i], host_src[i]);
  }

  ASSERT_SUCCESS(hsa_signal_destroy(signal));
  ASSERT_SUCCESS(hsa_amd_vmem_unmap(dev_ptr, alloc_size));
  ASSERT_SUCCESS(hsa_amd_vmem_address_free(dev_ptr, alloc_size));
  ASSERT_SUCCESS(hsa_amd_memory_pool_free(host_dst));
  ASSERT_SUCCESS(hsa_amd_memory_pool_free(host_src));
  ASSERT_SUCCESS(hsa_amd_vmem_handle_release(imported_handle));
  ASSERT_SUCCESS(hsa_amd_vmem_handle_release(exported_handle));
}

void VirtMemoryTestBasic::ExportShareableHandlePcieMapping(void) {
  if (verbosity() > 0) {
    PrintMemorySubtestHeader("Export Shareable Handle - PCIe DMA-BUF Mapping");
  }

  bool supp = false;
  ASSERT_SUCCESS(hsa_system_get_info(HSA_AMD_SYSTEM_INFO_VIRTUAL_MEM_API_SUPPORTED, (void*)&supp));
  if (!supp) {
    if (verbosity() > 0) {
      std::cout << "    Virtual Memory API not supported on this system - Skipping." << std::endl;
      std::cout << kSubTestSeparator << std::endl;
    }
    return;
  }

  std::vector<hsa_agent_t> gpus;
  ASSERT_SUCCESS(hsa_iterate_agents(rocrtst::IterateGPUAgents, &gpus));
  if (gpus.empty()) return;

  for (unsigned int i = 0; i < gpus.size(); ++i) {
    hsa_amd_memory_pool_t gpu_pool = {};
    ASSERT_SUCCESS(
        hsa_amd_agent_iterate_memory_pools(gpus[i], rocrtst::GetGlobalMemoryPool, &gpu_pool));
    if (gpu_pool.handle == 0) continue;
    ExportShareableHandlePcieMapping(gpus[i], gpu_pool);
  }

  if (verbosity() > 0) {
    std::cout << "    Subtest finished" << std::endl;
    std::cout << kSubTestSeparator << std::endl;
  }
}

void VirtMemoryTestBasic::TestFabricExportAcceleratorReadiness(hsa_agent_t gpu_agent,
                                                               hsa_amd_memory_pool_t pool) {
  const auto read_accel_state = [](int32_t drm_render_minor, char* state_out) {
    char path[256];
    snprintf(path, sizeof(path), "/sys/class/drm/renderD%d/device/ualink/accel_state",
             drm_render_minor);

    FILE* file = fopen(path, "r");
    if (!file) {
      return false;
    }

    const bool read_ok = fscanf(file, "%255s", state_out) == 1;
    fclose(file);
    return read_ok;
  };

  const auto accel_state_expects_export_success = [](const char* state) {
    return strcmp(state, "ready") == 0 || strcmp(state, "active") == 0;
  };

  rocrtst::pool_info_t pool_i;
  hsa_device_type_t ag_type;
  uint32_t driver_node_id = 0;
  int32_t drm_render_minor = 0;
  char accel_state[256] = {};

  ASSERT_SUCCESS(hsa_agent_get_info(gpu_agent, HSA_AGENT_INFO_DEVICE, &ag_type));
  if (ag_type != HSA_DEVICE_TYPE_GPU) {
    return;
  }

  ASSERT_SUCCESS(rocrtst::AcquirePoolInfo(pool, &pool_i));
  if (!pool_i.alloc_allowed || pool_i.segment != HSA_AMD_SEGMENT_GLOBAL) {
    return;
  }

  ASSERT_SUCCESS(hsa_agent_get_info(
      gpu_agent, static_cast<hsa_agent_info_t>(HSA_AMD_AGENT_INFO_DRIVER_NODE_ID),
      &driver_node_id));
  if (!rocrtst::ReadDrmRenderMinor(driver_node_id, &drm_render_minor)) {
    if (verbosity() > 0) {
      std::cout << "    Unable to read drm_render_minor for node " << driver_node_id
                << " - Skipping GPU." << std::endl;
    }
    return;
  }

  if (!read_accel_state(drm_render_minor, accel_state)) {
    if (verbosity() > 0) {
      std::cout << "    Unable to read ualink accel_state for renderD" << drm_render_minor
                << " - Skipping GPU." << std::endl;
    }
    return;
  }

  const bool expect_export_success = accel_state_expects_export_success(accel_state);
  if (verbosity() > 0) {
    std::cout << "    renderD" << drm_render_minor << " accel_state=" << accel_state
              << " expect_export_success=" << (expect_export_success ? "true" : "false")
              << std::endl;
  }

  const size_t alloc_size = pool_i.alloc_granule;
  hsa_amd_vmem_alloc_handle_t mem_handle;
  ASSERT_SUCCESS(
      hsa_amd_vmem_handle_create(pool, alloc_size, MEMORY_TYPE_PINNED, 0, &mem_handle));

  hsa_fabric_handle_t fabric_handle = {};
  const hsa_status_t export_status =
      hsa_amd_vmem_export_fabric_handle(&fabric_handle, mem_handle, 0);
  const hsa_status_t resource_not_ready =
      static_cast<hsa_status_t>(HSA_STATUS_ERROR_RESOURCE_NOT_READY);

  if (expect_export_success) {
    ASSERT_EQ(export_status, HSA_STATUS_SUCCESS);
    const auto fabric_handle_is_zero = [](const hsa_fabric_handle_t& handle) {
      for (uint8_t byte : handle.handle) {
        if (byte != 0) {
          return false;
        }
      }
      return true;
    };
    ASSERT_FALSE(fabric_handle_is_zero(fabric_handle));

    hsa_amd_vmem_alloc_handle_t imported_handle;
    ASSERT_SUCCESS(hsa_amd_vmem_import_fabric_handle(fabric_handle, &imported_handle));
    ASSERT_SUCCESS(hsa_amd_vmem_handle_release(imported_handle));
  } else {
    ASSERT_EQ(export_status, resource_not_ready);
  }

  ASSERT_SUCCESS(hsa_amd_vmem_handle_release(mem_handle));
}

void VirtMemoryTestBasic::TestFabricExportAcceleratorReadiness(void) {
  std::vector<hsa_agent_t> gpus;

  if (verbosity() > 0) {
    PrintMemorySubtestHeader("Fabric Export Accelerator Readiness Test");
  }

  bool vmem_supported = false;
  ASSERT_SUCCESS(
      hsa_system_get_info(HSA_AMD_SYSTEM_INFO_VIRTUAL_MEM_API_SUPPORTED, &vmem_supported));
  if (!vmem_supported) {
    if (verbosity() > 0) {
      std::cout << "    Virtual Memory API not supported on this system - Skipping." << std::endl;
      std::cout << kSubTestSeparator << std::endl;
    }
    return;
  }

  bool fabric_supported = false;
  ASSERT_SUCCESS(
      hsa_system_get_info(HSA_AMD_SYSTEM_INFO_FABRIC_HANDLES_SUPPORTED, &fabric_supported));
  if (!fabric_supported) {
    if (verbosity() > 0) {
      std::cout << "    Fabric handle export not supported on this system - Skipping." << std::endl;
      std::cout << kSubTestSeparator << std::endl;
    }
    return;
  }

  ASSERT_SUCCESS(hsa_iterate_agents(rocrtst::IterateGPUAgents, &gpus));
  if (gpus.empty()) {
    if (verbosity() > 0) {
      std::cout << "    No GPU agents available - Skipping." << std::endl;
      std::cout << kSubTestSeparator << std::endl;
    }
    return;
  }

  for (hsa_agent_t gpu : gpus) {
    hsa_amd_memory_pool_t gpu_pool = {};
    ASSERT_SUCCESS(
        hsa_amd_agent_iterate_memory_pools(gpu, rocrtst::GetGlobalMemoryPool, &gpu_pool));
    if (gpu_pool.handle == 0) {
      continue;
    }
    TestFabricExportAcceleratorReadiness(gpu, gpu_pool);
  }

  if (verbosity() > 0) {
    std::cout << "    Subtest finished" << std::endl;
    std::cout << kSubTestSeparator << std::endl;
  }
}

// Fabric handles need both a runtime that knows the query and a system that supports them.
// Runtimes predating the query report an error rather than false, so treat any failure as
// unsupported instead of failing the test.
static bool FabricHandlesSupported() {
  bool supported = false;
  if (hsa_system_get_info(HSA_AMD_SYSTEM_INFO_FABRIC_HANDLES_SUPPORTED, &supported) !=
      HSA_STATUS_SUCCESS) {
    return false;
  }
  return supported;
}

// Queries hsa_amd_pointer_info() on a mapped VMM address. Both variants are exercised:
// without an accessible-agent list, and with one, which is what rocprofiler-sdk's copy
// interceptor uses when it attributes a hipMemcpyAsync.
static void QueryVmemPointerInfo(void* addr, hsa_agent_t expected_owner) {
  hsa_amd_pointer_info_t info = {};
  info.size = sizeof(info);
  ASSERT_SUCCESS(hsa_amd_pointer_info(addr, &info, nullptr, nullptr, nullptr));
  EXPECT_EQ(info.type, HSA_EXT_POINTER_TYPE_HSA_VMEM);
  EXPECT_EQ(info.agentOwner.handle, expected_owner.handle);

  hsa_amd_pointer_info_t info_agents = {};
  info_agents.size = sizeof(info_agents);
  uint32_t num_agents = 0;
  hsa_agent_t* accessible = nullptr;
  ASSERT_SUCCESS(hsa_amd_pointer_info(addr, &info_agents, malloc, &num_agents, &accessible));
  EXPECT_EQ(info_agents.type, HSA_EXT_POINTER_TYPE_HSA_VMEM);
  EXPECT_EQ(info_agents.agentOwner.handle, expected_owner.handle);
  if (accessible != nullptr) free(accessible);
}

// True when KFD reports the exported dmabuf is not VRAM-backed. A device pool can be
// GTT-backed (e.g. on APUs), and ROCr then resolves the import to system memory.
static bool DmaBufIsHostBacked(int dmabuf_fd) {
  if (rocrtst::isWslEnvironment()) return false;
  kfd_ioctl_get_dmabuf_info_args args = {};
  args.dmabuf_fd = dmabuf_fd;
  const int kfd_fd = open("/dev/kfd", O_RDWR | O_CLOEXEC);
  if (kfd_fd < 0) return false;
  const bool host_backed = ioctl(kfd_fd, AMDKFD_IOC_GET_DMABUF_INFO, &args) == 0 &&
                           !(args.flags & KFD_IOC_ALLOC_MEM_FLAGS_VRAM);
  close(kfd_fd);
  return host_backed;
}

// Asks the imported handle itself which device backs it. Uses hsa_amd_vmem_get_vmem_info
// rather than pointer_info, so the check is independent of the pointer_info under test.
[[nodiscard]] static bool VmemImportResolvedAgent(hsa_amd_vmem_alloc_handle_t imported_handle,
                                                  hsa_agent_t* agent) {
  hsa_amd_vmem_handle_info_t info = {};
  info.size = sizeof(info);
  if (hsa_amd_vmem_get_vmem_info(imported_handle, &info) != HSA_STATUS_SUCCESS ||
      info.agent.handle == 0) {
    return false;
  }
  *agent = info.agent;
  return true;
}

void VirtMemoryTestBasic::FabricImportedHandlePointerInfo(hsa_agent_t gpu_agent,
                                                          hsa_amd_memory_pool_t pool) {
  if (!FabricHandlesSupported()) {
    if (verbosity() > 0) {
      std::cout << "    Fabric handles not supported on this system - Skipping." << std::endl;
    }
    return;
  }

  rocrtst::pool_info_t pool_i;
  ASSERT_SUCCESS(rocrtst::AcquirePoolInfo(pool, &pool_i));
  if (!pool_i.alloc_allowed || pool_i.segment != HSA_AMD_SEGMENT_GLOBAL) return;

  const size_t alloc_size = pool_i.alloc_granule;
  hsa_amd_vmem_alloc_handle_t exported_handle;
  ASSERT_SUCCESS(
      hsa_amd_vmem_handle_create(pool, alloc_size, MEMORY_TYPE_PINNED, 0, &exported_handle));

  hsa_fabric_handle_t fabric_handle = {};
  if (hsa_amd_vmem_export_fabric_handle(&fabric_handle, exported_handle, 0) !=
      HSA_STATUS_SUCCESS) {
    /* Fabric export requires the UALink accelerator to be ready on this GPU. */
    if (verbosity() > 0) {
      std::cout << "    Fabric export unavailable on this GPU - Skipping." << std::endl;
    }
    EXPECT_SUCCESS(hsa_amd_vmem_handle_release(exported_handle));
    return;
  }

  hsa_amd_vmem_alloc_handle_t imported_handle;
  ASSERT_SUCCESS(hsa_amd_vmem_import_fabric_handle(fabric_handle, &imported_handle));

  void* addr = nullptr;
  ASSERT_SUCCESS(hsa_amd_vmem_address_reserve(&addr, alloc_size, 0, 0));
  ASSERT_SUCCESS(hsa_amd_vmem_map(addr, alloc_size, 0, imported_handle, 0));

  /* Placement of a fabric-imported handle is resolved on the first per-agent import in
   * hsa_amd_vmem_set_access so we do not blindly import through gpu_agents()[0] at import time. */
  hsa_amd_memory_access_desc_t access_desc = {HSA_ACCESS_PERMISSION_RW, gpu_agent};
  ASSERT_SUCCESS(hsa_amd_vmem_set_access(addr, alloc_size, &access_desc, 1));

  /* ROCM-30769: an imported handle has no local MemoryRegion, so resolving an agent owner
   * through it dereferences NULL. */
  if (verbosity() > 0) {
    std::cout << "    Pointer info on fabric-imported VA " << addr << std::endl;
  }

  /* ROCM-35879: without a resolved owner, HIP treats a peer's fabric memory as local and copies
   * to it with a shader instead of SDMA. */
  hsa_agent_t resolved_agent = {};
  const bool placement_known = VmemImportResolvedAgent(imported_handle, &resolved_agent);
  if (placement_known) {
    EXPECT_EQ(resolved_agent.handle, gpu_agent.handle)
        << "imported handle resolved to a device other than the exporter";
  } else if (verbosity() > 0) {
    std::cout << "    Import placement not recoverable on this system - owner not checked."
              << std::endl;
  }

  /* pointer_info reports no owner for an import; owner coverage comes from
   * hsa_amd_vmem_get_vmem_info above. */
  QueryVmemPointerInfo(addr, hsa_agent_t{0});

  EXPECT_SUCCESS(hsa_amd_vmem_unmap(addr, alloc_size));
  EXPECT_SUCCESS(hsa_amd_vmem_handle_release(imported_handle));
  EXPECT_SUCCESS(hsa_amd_vmem_handle_release(exported_handle));
  EXPECT_SUCCESS(hsa_amd_vmem_address_free(addr, alloc_size));
}

void VirtMemoryTestBasic::DmaBufImportedHandlePointerInfo(hsa_agent_t gpu_agent,
                                                          hsa_amd_memory_pool_t pool) {
  rocrtst::pool_info_t pool_i;
  ASSERT_SUCCESS(rocrtst::AcquirePoolInfo(pool, &pool_i));
  if (!pool_i.alloc_allowed || pool_i.segment != HSA_AMD_SEGMENT_GLOBAL) return;

  const size_t alloc_size = pool_i.alloc_granule;
  hsa_amd_vmem_alloc_handle_t exported_handle;
  ASSERT_SUCCESS(
      hsa_amd_vmem_handle_create(pool, alloc_size, MEMORY_TYPE_NONE, 0, &exported_handle));

  int dmabuf_fd = -1;
  ASSERT_SUCCESS(hsa_amd_vmem_export_shareable_handle(&dmabuf_fd, exported_handle, 0));
  ASSERT_GE(dmabuf_fd, 0);
  const bool host_backed = DmaBufIsHostBacked(dmabuf_fd);

  hsa_amd_vmem_alloc_handle_t imported_handle;
  ASSERT_SUCCESS(hsa_amd_vmem_import_shareable_handle(dmabuf_fd, &imported_handle));
  ASSERT_EQ(close(dmabuf_fd), 0);

  void* addr = nullptr;
  ASSERT_SUCCESS(hsa_amd_vmem_address_reserve(&addr, alloc_size, 0, 0));
  ASSERT_SUCCESS(hsa_amd_vmem_map(addr, alloc_size, 0, imported_handle, 0));

  hsa_amd_memory_access_desc_t access_desc = {HSA_ACCESS_PERMISSION_RW, gpu_agent};
  EXPECT_SUCCESS(hsa_amd_vmem_set_access(addr, alloc_size, &access_desc, 1));

  /* ROCM-30769: same NULL MemoryRegion as the fabric path above, reachable without UALink. */
  if (verbosity() > 0) {
    std::cout << "    Pointer info on dmabuf-imported VA " << addr << std::endl;
  }
  hsa_agent_t resolved_agent = {};
  const bool placement_known = VmemImportResolvedAgent(imported_handle, &resolved_agent);
  if (placement_known && host_backed) {
    hsa_device_type_t resolved_type = HSA_DEVICE_TYPE_GPU;
    EXPECT_SUCCESS(hsa_agent_get_info(resolved_agent, HSA_AGENT_INFO_DEVICE, &resolved_type));
    EXPECT_EQ(resolved_type, HSA_DEVICE_TYPE_CPU)
        << "GTT-backed import resolved to a device other than system memory";
  } else if (placement_known) {
    EXPECT_EQ(resolved_agent.handle, gpu_agent.handle)
        << "imported handle resolved to a device other than the exporter";
  } else if (verbosity() > 0) {
    std::cout << "    Import placement not recoverable on this system - owner not checked."
              << std::endl;
  }

  /* pointer_info reports no owner for an import: the handle has no local MemoryRegion to
   * resolve one through. Owner coverage comes from hsa_amd_vmem_get_vmem_info above. */
  QueryVmemPointerInfo(addr, hsa_agent_t{0});

  EXPECT_SUCCESS(hsa_amd_vmem_unmap(addr, alloc_size));
  EXPECT_SUCCESS(hsa_amd_vmem_handle_release(imported_handle));
  EXPECT_SUCCESS(hsa_amd_vmem_handle_release(exported_handle));
  EXPECT_SUCCESS(hsa_amd_vmem_address_free(addr, alloc_size));
}

// A host-backed import has no GPU owner to report.
void VirtMemoryTestBasic::HostBackedImportedHandlePointerInfo(hsa_agent_t gpu_agent,
                                                              hsa_amd_memory_pool_t cpu_pool) {
  rocrtst::pool_info_t pool_i;
  ASSERT_SUCCESS(rocrtst::AcquirePoolInfo(cpu_pool, &pool_i));
  if (!pool_i.alloc_allowed || pool_i.segment != HSA_AMD_SEGMENT_GLOBAL) return;

  const size_t alloc_size = pool_i.alloc_granule;
  hsa_amd_vmem_alloc_handle_t exported_handle;
  ASSERT_SUCCESS(
      hsa_amd_vmem_handle_create(cpu_pool, alloc_size, MEMORY_TYPE_NONE, 0, &exported_handle));

  int dmabuf_fd = -1;
  /* Exporting host memory requires a GPU to pin it through, which not every configuration
   * supports. Treat a failed export as "not applicable here" rather than a failure. */
  if (hsa_amd_vmem_export_shareable_handle(&dmabuf_fd, exported_handle, 0) != HSA_STATUS_SUCCESS) {
    if (verbosity() > 0) {
      std::cout << "    Host-backed dmabuf export not supported - Skipping." << std::endl;
    }
    EXPECT_SUCCESS(hsa_amd_vmem_handle_release(exported_handle));
    return;
  }
  ASSERT_GE(dmabuf_fd, 0);

  hsa_amd_vmem_alloc_handle_t imported_handle;
  ASSERT_SUCCESS(hsa_amd_vmem_import_shareable_handle(dmabuf_fd, &imported_handle));
  ASSERT_EQ(close(dmabuf_fd), 0);

  void* addr = nullptr;
  ASSERT_SUCCESS(hsa_amd_vmem_address_reserve(&addr, alloc_size, 0, 0));
  ASSERT_SUCCESS(hsa_amd_vmem_map(addr, alloc_size, 0, imported_handle, 0));

  hsa_amd_memory_access_desc_t access_desc = {HSA_ACCESS_PERMISSION_RW, gpu_agent};
  EXPECT_SUCCESS(hsa_amd_vmem_set_access(addr, alloc_size, &access_desc, 1));

  if (verbosity() > 0) {
    std::cout << "    Pointer info on host-backed imported VA " << addr << std::endl;
  }
  QueryVmemPointerInfo(addr, hsa_agent_t{0});

  EXPECT_SUCCESS(hsa_amd_vmem_unmap(addr, alloc_size));
  EXPECT_SUCCESS(hsa_amd_vmem_handle_release(imported_handle));
  EXPECT_SUCCESS(hsa_amd_vmem_handle_release(exported_handle));
  EXPECT_SUCCESS(hsa_amd_vmem_address_free(addr, alloc_size));
}

void VirtMemoryTestBasic::TestImportedHandlePointerInfo(void) {
  std::vector<hsa_agent_t> gpus;

  if (verbosity() > 0) {
    PrintMemorySubtestHeader("Imported Handle Pointer Info Test");
  }

  bool vmem_supported = false;
  ASSERT_SUCCESS(
      hsa_system_get_info(HSA_AMD_SYSTEM_INFO_VIRTUAL_MEM_API_SUPPORTED, &vmem_supported));
  if (!vmem_supported) {
    if (verbosity() > 0) {
      std::cout << "    Virtual Memory API not supported on this system - Skipping." << std::endl;
      std::cout << kSubTestSeparator << std::endl;
    }
    return;
  }

  ASSERT_SUCCESS(hsa_iterate_agents(rocrtst::IterateGPUAgents, &gpus));
  if (gpus.empty()) {
    if (verbosity() > 0) {
      std::cout << "    No GPU agents available - Skipping." << std::endl;
      std::cout << kSubTestSeparator << std::endl;
    }
    return;
  }

  const bool fabric_supported = FabricHandlesSupported();
  if (!fabric_supported && verbosity() > 0) {
    std::cout << "    Fabric handles not supported on this system - dmabuf import only."
              << std::endl;
  }

  for (hsa_agent_t gpu : gpus) {
    hsa_amd_memory_pool_t gpu_pool = {};
    ASSERT_SUCCESS(
        hsa_amd_agent_iterate_memory_pools(gpu, rocrtst::GetGlobalMemoryPool, &gpu_pool));
    if (gpu_pool.handle == 0) {
      continue;
    }
    DmaBufImportedHandlePointerInfo(gpu, gpu_pool);
    if (fabric_supported) {
      FabricImportedHandlePointerInfo(gpu, gpu_pool);
    }
  }

  // Host-backed imports must keep reporting no owner. One CPU agent is enough.
  std::vector<hsa_agent_t> cpus;
  ASSERT_SUCCESS(hsa_iterate_agents(rocrtst::IterateCPUAgents, &cpus));
  if (!cpus.empty()) {
    hsa_amd_memory_pool_t cpu_pool = {};
    ASSERT_SUCCESS(
        hsa_amd_agent_iterate_memory_pools(cpus[0], rocrtst::GetGlobalMemoryPool, &cpu_pool));
    if (cpu_pool.handle != 0) {
      HostBackedImportedHandlePointerInfo(gpus[0], cpu_pool);
    }
  }

  if (verbosity() > 0) {
    std::cout << "    Subtest finished" << std::endl;
    std::cout << kSubTestSeparator << std::endl;
  }
}

namespace {
struct PoolOwnerQuery {
  hsa_amd_memory_pool_t target;
  hsa_device_type_t owner_type;
  bool found;
};

hsa_status_t MatchPoolOnAgent(hsa_amd_memory_pool_t pool, void* data) {
  auto* query = static_cast<PoolOwnerQuery*>(data);
  if (pool.handle == query->target.handle) query->found = true;
  return HSA_STATUS_SUCCESS;
}

hsa_status_t FindPoolOwnerAgent(hsa_agent_t agent, void* data) {
  auto* query = static_cast<PoolOwnerQuery*>(data);
  if (query->found) return HSA_STATUS_SUCCESS;

  if (hsa_amd_agent_iterate_memory_pools(agent, MatchPoolOnAgent, query) != HSA_STATUS_SUCCESS) {
    return HSA_STATUS_SUCCESS;
  }
  if (query->found) {
    hsa_agent_get_info(agent, HSA_AGENT_INFO_DEVICE, &query->owner_type);
  }
  return HSA_STATUS_SUCCESS;
}

// Resolves which agent owns a pool. The recovered placement is checked by owner
// device type rather than by exact pool handle: a dmabuf carries no NUMA node, so
// the runtime may legitimately name a different host pool than the source one.
bool PoolOwnerDeviceType(hsa_amd_memory_pool_t pool, hsa_device_type_t* owner_type) {
  PoolOwnerQuery query = {pool, HSA_DEVICE_TYPE_CPU, false};
  if (hsa_iterate_agents(FindPoolOwnerAgent, &query) != HSA_STATUS_SUCCESS) return false;
  if (!query.found) return false;
  *owner_type = query.owner_type;
  return true;
}
}  // namespace

void VirtMemoryTestBasic::ImportedAllocInfoForPool(hsa_amd_memory_pool_t pool,
                                                   hsa_device_type_t expected_owner,
                                                   const char* label) {
  rocrtst::pool_info_t pool_i;
  ASSERT_SUCCESS(rocrtst::AcquirePoolInfo(pool, &pool_i));
  if (!pool_i.alloc_allowed || pool_i.segment != HSA_AMD_SEGMENT_GLOBAL) return;

  const size_t alloc_size = pool_i.alloc_granule;
  hsa_amd_vmem_alloc_handle_t exported_handle;
  ASSERT_SUCCESS(
      hsa_amd_vmem_handle_create(pool, alloc_size, MEMORY_TYPE_PINNED, 0, &exported_handle));

  int dmabuf_fd = -1;
  if (hsa_amd_vmem_export_shareable_handle(&dmabuf_fd, exported_handle, 0) != HSA_STATUS_SUCCESS) {
    /* Exporting host memory needs a GPU DRM context; skip where unavailable. */
    if (verbosity() > 0) {
      std::cout << "    " << label << ": export unavailable - Skipping." << std::endl;
    }
    EXPECT_SUCCESS(hsa_amd_vmem_handle_release(exported_handle));
    return;
  }
  ASSERT_GE(dmabuf_fd, 0);

  /* A device pool can be GTT-backed (e.g. on APUs); expect the owner matching
   * the backing KFD reports for the exported buffer. */
  if (expected_owner == HSA_DEVICE_TYPE_GPU && DmaBufIsHostBacked(dmabuf_fd)) {
    expected_owner = HSA_DEVICE_TYPE_CPU;
  }

  hsa_amd_vmem_alloc_handle_t imported_handle;
  ASSERT_SUCCESS(hsa_amd_vmem_import_shareable_handle(dmabuf_fd, &imported_handle));
  ASSERT_EQ(close(dmabuf_fd), 0);

  hsa_amd_memory_pool_t got_pool = {};
  hsa_amd_memory_type_t got_type = MEMORY_TYPE_NONE;
  ASSERT_SUCCESS(
      hsa_amd_vmem_get_alloc_properties_from_handle(imported_handle, &got_pool, &got_type));

  /* Recovery is best-effort: a kernel without GET_DMABUF_INFO, or a thunk without
   * hsaKmtQueryDmaBufInfo, leaves the handle unresolved and the runtime reports
   * that rather than inventing a placement. That is documented behaviour, so skip
   * the feature check instead of failing. */
  hsa_amd_vmem_handle_info_t info = {};
  info.size = sizeof(info);
  const hsa_status_t info_status = hsa_amd_vmem_get_vmem_info(imported_handle, &info);

  if (info_status == HSA_STATUS_ERROR_INVALID_ALLOCATION && got_pool.handle == 0) {
    if (verbosity() > 0) {
      std::cout << "    " << label << ": driver cannot describe imported handle - Skipping."
                << std::endl;
    }
    EXPECT_SUCCESS(hsa_amd_vmem_handle_release(imported_handle));
    EXPECT_SUCCESS(hsa_amd_vmem_handle_release(exported_handle));
    return;
  }

  /* Imported handles previously reported no region at all, which left callers with
   * nothing to consult and forced HIP to assume device memory. */
  EXPECT_NE(got_pool.handle, 0u) << label << ": imported handle reported no owning pool";

  if (got_pool.handle != 0) {
    hsa_device_type_t owner_type = HSA_DEVICE_TYPE_CPU;
    EXPECT_TRUE(PoolOwnerDeviceType(got_pool, &owner_type))
        << label << ": recovered pool belongs to no known agent";
    EXPECT_EQ(owner_type, expected_owner)
        << label << ": recovered placement names the wrong agent type";
  }

  EXPECT_SUCCESS(info_status);
  EXPECT_EQ(info.alloc_size, alloc_size) << label << ": imported handle reported wrong size";

  if (verbosity() > 0) {
    std::cout << "    " << label << ": pool 0x" << std::hex << got_pool.handle << std::dec
              << " size " << info.alloc_size << std::endl;
  }

  EXPECT_SUCCESS(hsa_amd_vmem_handle_release(imported_handle));
  EXPECT_SUCCESS(hsa_amd_vmem_handle_release(exported_handle));
}

void VirtMemoryTestBasic::TestHostBackedAllocImportInfo(void) {
  if (verbosity() > 0) {
    PrintMemorySubtestHeader("Host Backed Alloc Import Info Test");
  }

  bool vmem_supported = false;
  ASSERT_SUCCESS(
      hsa_system_get_info(HSA_AMD_SYSTEM_INFO_VIRTUAL_MEM_API_SUPPORTED, &vmem_supported));
  if (!vmem_supported) {
    if (verbosity() > 0) {
      std::cout << "    Virtual Memory API not supported on this system - Skipping." << std::endl;
      std::cout << kSubTestSeparator << std::endl;
    }
    return;
  }

  std::vector<hsa_agent_t> cpus;
  std::vector<hsa_agent_t> gpus;
  ASSERT_SUCCESS(hsa_iterate_agents(rocrtst::IterateCPUAgents, &cpus));
  ASSERT_SUCCESS(hsa_iterate_agents(rocrtst::IterateGPUAgents, &gpus));
  if (cpus.empty() || gpus.empty()) {
    if (verbosity() > 0) {
      std::cout << "    Need both a CPU and a GPU agent - Skipping." << std::endl;
      std::cout << kSubTestSeparator << std::endl;
    }
    return;
  }

  /* The case that regressed: a host-backed allocation exported and re-imported
   * must still be reported as host memory, with its original size. */
  hsa_amd_memory_pool_t cpu_pool = {};
  ASSERT_SUCCESS(
      hsa_amd_agent_iterate_memory_pools(cpus[0], rocrtst::GetGlobalMemoryPool, &cpu_pool));
  if (cpu_pool.handle != 0) {
    ImportedAllocInfoForPool(cpu_pool, HSA_DEVICE_TYPE_CPU, "host pool");
  }

  /* Control case. Without it, a regression that reported every import as host
   * memory would still pass the check above. */
  hsa_amd_memory_pool_t gpu_pool = {};
  ASSERT_SUCCESS(
      hsa_amd_agent_iterate_memory_pools(gpus[0], rocrtst::GetGlobalMemoryPool, &gpu_pool));
  if (gpu_pool.handle != 0) {
    ImportedAllocInfoForPool(gpu_pool, HSA_DEVICE_TYPE_GPU, "device pool");
  }

  if (verbosity() > 0) {
    std::cout << "    Subtest finished" << std::endl;
    std::cout << kSubTestSeparator << std::endl;
  }
}
