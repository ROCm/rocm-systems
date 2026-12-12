/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#include <hip_test_common.hh>
#include <hip_test_process.hh>

// The helper this spawns is built for AMD on Linux only, and identifies itself through
// /proc/self/exe, so the test is scoped to match.
#if (HT_AMD == 1) && (HT_LINUX == 1)
/**
 * ROCM-35934. The ticket's probe: four processes per device started together, each bringing HIP
 * up and reading hipMemGetInfo. Processes reading the same device must report the same free
 * memory; before the fix their readings differed by hundreds of MiB.
 *
 * Reads a device-wide figure, so an unrelated process on these GPUs will move it; this is a
 * guard for an otherwise idle machine.
 */
HIP_TEST_CASE(Unit_hipMemGetInfo_ConsistentAcrossConcurrentInit) {
  hip::SpawnProc proc("hipMemGetInfoConcurrentInit", true);
  const int result = proc.run();
  INFO(proc.getOutput());
  REQUIRE(result == 0);
}
#endif

HIP_TEST_CASE(Unit_hipMemGetInfo_FreeLessThanTotal) {
  unsigned int* A_mem{nullptr};
  size_t freeMemInit, totalMemInit;
  size_t freeMem, totalMem;

  HIP_CHECK(hipMemGetInfo(&freeMemInit, &totalMemInit));
  REQUIRE(freeMemInit <= totalMemInit);
  HIP_CHECK(hipMalloc(&A_mem, 1024));
  HIP_CHECK(hipMemGetInfo(&freeMem, &totalMem));
  REQUIRE(freeMem < totalMem);
  REQUIRE(totalMem == totalMemInit);

  HIP_CHECK(hipFree(A_mem));
}
