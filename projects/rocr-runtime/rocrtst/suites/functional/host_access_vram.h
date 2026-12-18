/*
 * Copyright © Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef ROCRTST_SUITES_FUNCTIONAL_HOST_ACCESS_VRAM_H_
#define ROCRTST_SUITES_FUNCTIONAL_HOST_ACCESS_VRAM_H_

#include "common/base_rocr.h"
#include "hsa/hsa.h"
#include "suites/test_common/test_base.h"

// Validates HSA_AMD_MEMORY_POOL_HOST_ACCESS_FLAG, which CLR uses to place
// kernel arguments in device memory on platforms without a large BAR (WSL and
// native Windows). Placement is checked through the owning agent reported by
// hsa_amd_pointer_info, not through timing, so the tests are deterministic.
//   * Host_Access_Vram_Alloc_Test: on each GPU's coarse-grained device pool,
//     the flag must fail with INVALID_ARGUMENT when
//     HSA_AMD_MEMORY_POOL_INFO_HOST_ACCESS_ALLOC_SUPPORTED is false. When it is
//     true, the allocation must be owned by the GPU and be directly readable
//     and writable by the CPU. On a system pool the flag is a no-op.
//   * Host_Access_Vram_Kernarg_Test: dispatches a small copy kernel several
//     times with its kernel arguments in one host-access device buffer, which
//     the CPU rewrites before each dispatch to point at a different source.
//     Each output must match its own source.
class HostAccessVram : public TestBase {
 public:
  HostAccessVram();
  virtual ~HostAccessVram();

  virtual void SetUp();
  virtual void Run();
  virtual void Close();
  virtual void DisplayResults() const;
  virtual void DisplayTestInfo(void);

  // @Brief: Query, allocation, ownership and CPU access of host-access VRAM.
  void AllocTest(void);

  // @Brief: Kernel dispatches with kernel arguments in host-access VRAM.
  void KernargDispatchTest(void);

 private:
  void KernargDispatch(hsa_agent_t cpu, hsa_agent_t gpu, hsa_amd_memory_pool_t device_pool);
};

#endif  // ROCRTST_SUITES_FUNCTIONAL_HOST_ACCESS_VRAM_H_
