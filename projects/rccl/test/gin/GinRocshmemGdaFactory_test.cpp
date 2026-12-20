/*************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// rocSHMEM-GDA factory unit tests: host-side initialization only (QP-set
// creation, MR registration, teardown). Calls the factory C API directly, not
// through the RCCL GIN plugin layer (see GinRocshmemGdaPlugin_test.cpp).
// Device put/signal coverage lives in GinDeviceMPITests / GinRocshmemGdaTemplate_test.
// Null-handle tests run anywhere; creation tests skip via GTEST_SKIP when no GDA
// capable NIC or GPU is present.

#include "gin/gin_rocshmem_gda_factory.h"

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>

// Stubs: gin_rocshmem_gda_factory.cc logs through these. Self-contained test (no
// librccl.so link), so provide no-op fallbacks.
#include "debug.h"
uint32_t ncclDebugLevelMask = 0;
uint64_t ncclDebugMask = 0;
thread_local int ncclDebugNoWarn = 0;
void ncclDebugLog(ncclDebugLogLevel, unsigned long, const char*, int, const char*, ...) {}

// Param/env plumbing normally provided by misc/param.cc (which drags in the
// full parameter registry): ibvwrap.cc and the factory only need plain
// env-or-default integer lookups.
#include "param.h"
const char* ncclGetEnv(const char* name) { return getenv(name); }
int64_t ncclLoadParam(char const* env, int64_t deftVal, int64_t, int64_t* cache, int8_t* noCache) {
  const char* str = getenv(env);
  *cache = str ? strtoll(str, nullptr, 0) : deftVal;
  *noCache = 0;
  return *cache;
}

// ibvwrap.cc installs fault-injection shims when built with ENABLE_FAULT_INJECTION;
// this test injects no faults, so the hooks are no-ops.
#include "ibvwrap.h"
#ifdef ENABLE_FAULT_INJECTION
extern "C" ncclResult_t ncclIbOpsFaultInstall(struct ibv_context*) { return ncclSuccess; }
extern "C" ncclResult_t ncclIbOpsFaultRemove(struct ibv_context*) { return ncclSuccess; }
#endif

// Real definition lives in rocmwrap.cc, which arms it once ROCr advertises
// dmabuf. The factory registers GPU-memory CQ/QP buffers through it (bnxt
// rejects a VA registration), so gdaHardwareAvailable() arms it below.
#include "rocmwrap.h"
PFN_hsa_amd_portable_export_dmabuf pfn_hsa_amd_portable_export_dmabuf = nullptr;

// Defined in rocmwrap.cc in the real build; referenced by common/EnvVars.cpp's
// GPU probe. This binary never needs cuMem, so report it unsupported.
int ncclCuMemRuntimeSupported() { return 0; }

namespace {

// One rank: the in-place allgather already holds this rank's contribution.
int identityAllgather(void*, void*, size_t) { return 0; }

int failingAllgather(void*, void*, size_t) { return -1; }

bool gdaHardwareAvailable() {
  int ndev = 0;
  if (hipGetDeviceCount(&ndev) != hipSuccess || ndev < 1) return false;
  if (hipSetDevice(0) != hipSuccess) return false;
  // HIP init has brought up ROCr; the weak HSA entry point is null if unsupported.
  pfn_hsa_amd_portable_export_dmabuf = hsa_amd_portable_export_dmabuf;
  return rocshmem_gin_probe_devices() > 0;
}

}  // namespace

TEST(GinRocshmemGdaFactory, NullHandles) {
  EXPECT_EQ(rocshmem_gin_get_provider(nullptr), -1);

  void* mr = nullptr;
  uint32_t lkey = 0, rkey = 0;
  char buf[64];
  EXPECT_EQ(rocshmem_gin_reg_mr(nullptr, buf, sizeof(buf), 0, &mr, &lkey, &rkey), -1);
  EXPECT_EQ(mr, nullptr);

  rocshmem_gin_dereg_mr(nullptr);
  rocshmem_gin_destroy_qps(nullptr);
}

TEST(GinRocshmemGdaFactory, ListDevicesMatchesProbe) {
  const int probed = rocshmem_gin_probe_devices();
  EXPECT_GE(probed, 0);
  EXPECT_EQ(rocshmem_gin_list_devices(nullptr, 0, 0), probed);

  char names[4][64] = {};
  EXPECT_EQ(rocshmem_gin_list_devices(&names[0][0], 4, sizeof(names[0])), probed);
  for (int i = 0; i < probed && i < 4; ++i) {
    EXPECT_GT(strlen(names[i]), 0u) << "device " << i;
  }
}

TEST(GinRocshmemGdaFactory, CreateFailsWithoutUsableNic) {
  if (rocshmem_gin_probe_devices() > 0) GTEST_SKIP() << "GDA-capable NIC present";

  rocshmem_gin_qp_set_t set = nullptr;
  void** gpuQps = nullptr;
  EXPECT_NE(rocshmem_gin_create_qps(1, 0, identityAllgather, nullptr, 0, nullptr, &set, &gpuQps), 0);
}

TEST(GinRocshmemGdaFactory, CreateFailsForUnknownPreferredNic) {
  if (!gdaHardwareAvailable()) GTEST_SKIP() << "No GDA-capable NIC or GPU";

  // The factory only considers the NIC named by the caller's topology affinity;
  // a name that matches no device leaves nothing to open.
  rocshmem_gin_qp_set_t set = nullptr;
  void** gpuQps = nullptr;
  EXPECT_NE(rocshmem_gin_create_qps(1, 0, identityAllgather, nullptr, 0, "no_such_nic0", &set, &gpuQps), 0);
  EXPECT_EQ(set, nullptr);
}

TEST(GinRocshmemGdaFactory, CreateAllgatherFailure) {
  if (!gdaHardwareAvailable()) GTEST_SKIP() << "No GDA-capable NIC or GPU";

  rocshmem_gin_qp_set_t set = nullptr;
  void** gpuQps = nullptr;
  EXPECT_NE(rocshmem_gin_create_qps(1, 0, failingAllgather, nullptr, 0, nullptr, &set, &gpuQps), 0);
  EXPECT_EQ(set, nullptr);
}

TEST(GinRocshmemGdaFactory, CreateRegisterDestroy_1Rank) {
  if (!gdaHardwareAvailable()) GTEST_SKIP() << "No GDA-capable NIC or GPU";

  rocshmem_gin_qp_set_t set = nullptr;
  void** gpuQps = nullptr;
  ASSERT_EQ(rocshmem_gin_create_qps(1, 0, identityAllgather, nullptr, 0, nullptr, &set, &gpuQps), 0);
  ASSERT_NE(set, nullptr);
  EXPECT_NE(gpuQps, nullptr);
  EXPECT_GE(rocshmem_gin_get_provider(set), 0);

  constexpr size_t kBytes = 4096;
  void* dev = nullptr;
  ASSERT_EQ(hipMalloc(&dev, kBytes), hipSuccess);

  for (int atomic = 0; atomic <= 1; ++atomic) {
    void* mr = nullptr;
    uint32_t lkey = 0, rkey = 0;
    ASSERT_EQ(rocshmem_gin_reg_mr(set, dev, kBytes, atomic, &mr, &lkey, &rkey), 0) << "atomic=" << atomic;
    EXPECT_NE(mr, nullptr);
    EXPECT_NE(lkey, 0u);
    EXPECT_NE(rkey, 0u);
    rocshmem_gin_dereg_mr(mr);
  }

  EXPECT_EQ(hipFree(dev), hipSuccess);
  rocshmem_gin_destroy_qps(set);
}
