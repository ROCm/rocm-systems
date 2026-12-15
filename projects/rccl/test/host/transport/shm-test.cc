/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Host-only microtests for the cuMem POSIX-fd arm of ncclShmImportShareableBuffer
// in src/transport/shm.cc (via SHM_CC_PATH): the fd stays open until set-access, and a
// failure releases exactly the stages that were built.

#include <gtest/gtest.h>

#include <fcntl.h>
#include <unistd.h>

#include <string>
#include <vector>

#include "ScopedHook.h"
#include "fakes/comm_fakes.h"
#include "fakes/env_fakes.h"
#include "fakes/hip_fakes.h"
#include "fakes/nccl_fakes.h"

#include "comm.h"
#include "compiler.h"
#include "shm.h"
#include "shmutils.h"
#include "transport.h"

// AICOMRCCL-3047: in the host-gate arm of alloc.h the ncclCuMemHostAlloc macro names an undeclared
// function, so shm.cc's allocate path calls the function itself.
#if NCCL_CUMEM_HOST_GATE
#undef ncclCuMemHostAlloc
#endif
// ROCm leaves CUDART_VERSION undefined, which compiles out shm.cc's cuMem arm. Its headers are
// included above, so the define reaches only shm.cc's own bodies. hipify maps that arm's host-NUMA
// names only from HIP 7.2, so older ROCm keeps it compiled out.
#if !defined(CUDART_VERSION) && HIP_VERSION >= 70200000
#define CUDART_VERSION 12020
#define RCCL_SHM_TEST_DEFINED_CUDART_VERSION
#endif
#include SHM_CC_PATH
#if CUDART_VERSION >= 12020
#define RCCL_SHM_TEST_CUMEM_ARM 1
#endif
#ifdef RCCL_SHM_TEST_DEFINED_CUDART_VERSION
#undef CUDART_VERSION
#endif

// shm.cc's legacy and proxy paths reference these. The import tests never reach them.
ncclResult_t ncclShmOpen(char*, size_t, size_t, void**, void**, int, ncclShmHandle_t*) { return ncclInternalError; }
ncclResult_t ncclShmClose(ncclShmHandle_t) { return ncclInternalError; }

#if RCCL_SHM_TEST_CUMEM_ARM

namespace {

void* const kReservedVa = reinterpret_cast<void*>(0x7f0000000000ull);
const hipMemGenericAllocationHandle_t kImported = reinterpret_cast<hipMemGenericAllocationHandle_t>(0x5);
constexpr size_t kGranularity = 4096;

bool FdOpen(int fd) { return fcntl(fd, F_GETFD) != -1; }

class ShmImportTest : public ::testing::Test {
 protected:
  void SetUp() override {
    savedHandleType_ = ncclCuMemHandleType;
    ncclCuMemHandleType = hipMemHandleTypePosixFileDescriptor;
    desc_.legacy = false;
    desc_.shmci.size = 3 * kGranularity + 1;
    proxyFd_ = ::dup(STDERR_FILENO);
    ASSERT_GE(proxyFd_, 0);
    g_ncclProxyClientGetFdBlocking = [this](ncclComm*, int, void*, int* fd) {
      *fd = proxyFd_;
      return ncclSuccess;
    };
    g_hipMemImportFromShareableHandle = [](hipMemGenericAllocationHandle_t* handle, void*, hipMemAllocationHandleType) {
      *handle = kImported;
      return hipSuccess;
    };
    g_hipGetDevice = [](int* dev) {
      *dev = 0;
      return hipSuccess;
    };
    g_hipDeviceGet = [](hipDevice_t* dev, int ordinal) {
      *dev = ordinal;
      return hipSuccess;
    };
    g_hipDeviceGetAttribute = [](int* value, hipDeviceAttribute_t, int) {
      *value = 0;
      return hipSuccess;
    };
    g_hipMemGetAllocationGranularity = [](size_t* granularity, const hipMemAllocationProp*,
                                          hipMemAllocationGranularity_flags) {
      *granularity = kGranularity;
      return hipSuccess;
    };
    g_hipMemAddressReserve = [](void** ptr, size_t, size_t, void*, unsigned long long) {
      *ptr = kReservedVa;
      return hipSuccess;
    };
    g_hipMemMap = [](void*, size_t, size_t, hipMemGenericAllocationHandle_t, unsigned long long) {
      return hipSuccess;
    };
    g_hipMemSetAccess = [](void*, size_t, const hipMemAccessDesc*, size_t) { return hipSuccess; };
    g_hipMemUnmap = [](void*, size_t) { return hipSuccess; };
    g_hipMemAddressFree = [](void*, size_t) { return hipSuccess; };
    g_hipMemRelease = [](hipMemGenericAllocationHandle_t) { return hipSuccess; };
  }

  void TearDown() override {
    if (proxyFd_ >= 0 && FdOpen(proxyFd_)) ::close(proxyFd_);
    ncclCuMemHandleType = savedHandleType_;
    ResetHipFakes();
    ResetNcclFakes();
    ResetCommFakes();
    ResetEnvFakes();
  }

  ncclResult_t Import() { return ncclShmImportShareableBuffer(&comm_, /*proxyRank=*/1, &desc_, &hptr_, &dptr_, &out_); }

  ncclComm comm_{};
  ncclShmIpcDesc_t desc_{};
  ncclShmIpcDesc_t out_{};
  void* hptr_ = nullptr;
  void* dptr_ = nullptr;
  int proxyFd_ = -1;
  hipMemAllocationHandleType savedHandleType_{};
};

// The runtime may read the imported fd only in set-access, so it is closed after both calls.
TEST_F(ShmImportTest, PosixFd_KeepsFdOpenThroughSetAccessThenClosesIt) {
  std::vector<bool> fdOpenAtSetAccess;
  ScopedHook setAccess(g_hipMemSetAccess, [&](void* ptr, size_t size, const hipMemAccessDesc*, size_t) {
    EXPECT_EQ(ptr, kReservedVa);
    EXPECT_EQ(size, 4 * kGranularity);
    fdOpenAtSetAccess.push_back(FdOpen(proxyFd_));
    return hipSuccess;
  });
  ScopedHook release(g_hipMemRelease, [](hipMemGenericAllocationHandle_t) { return hipSuccess; });

  ASSERT_EQ(Import(), ncclSuccess);
  EXPECT_EQ(fdOpenAtSetAccess, (std::vector<bool>{true, true}));
  EXPECT_FALSE(FdOpen(proxyFd_)) << "the imported fd leaked";
  EXPECT_EQ(hptr_, kReservedVa);
  EXPECT_EQ(dptr_, kReservedVa);
  EXPECT_EQ(out_.shmci.ptr, kReservedVa);
  EXPECT_FALSE(out_.legacy);
  EXPECT_EQ(release.calls, 0) << "a live mapping must keep its handle";
}

// A failed import has nothing to release, but the fd is still closed.
TEST_F(ShmImportTest, PosixFd_ImportFails_ClosesFdAndReleasesNothing) {
  ScopedHook import(g_hipMemImportFromShareableHandle,
                    [](hipMemGenericAllocationHandle_t*, void*, hipMemAllocationHandleType) {
                      return hipErrorInvalidValue;
                    });
  ScopedHook release(g_hipMemRelease, [](hipMemGenericAllocationHandle_t) { return hipSuccess; });
  ScopedHook reserve(g_hipMemAddressReserve, [](void**, size_t, size_t, void*, unsigned long long) {
    return hipSuccess;
  });

  EXPECT_NE(Import(), ncclSuccess);
  EXPECT_FALSE(FdOpen(proxyFd_));
  EXPECT_EQ(release.calls, 0);
  EXPECT_EQ(reserve.calls, 0);
}

// Reserve fails: release the imported handle, and free nothing that was never reserved.
TEST_F(ShmImportTest, PosixFd_ReserveFails_ReleasesHandleOnly) {
  ScopedHook reserve(g_hipMemAddressReserve, [](void**, size_t, size_t, void*, unsigned long long) {
    return hipErrorOutOfMemory;
  });
  std::vector<hipMemGenericAllocationHandle_t> released;
  ScopedHook release(g_hipMemRelease, [&](hipMemGenericAllocationHandle_t h) {
    released.push_back(h);
    return hipSuccess;
  });
  ScopedHook addressFree(g_hipMemAddressFree, [](void*, size_t) { return hipSuccess; });
  ScopedHook unmap(g_hipMemUnmap, [](void*, size_t) { return hipSuccess; });

  EXPECT_NE(Import(), ncclSuccess);
  EXPECT_FALSE(FdOpen(proxyFd_));
  EXPECT_EQ(released, (std::vector<hipMemGenericAllocationHandle_t>{kImported}));
  EXPECT_EQ(addressFree.calls, 0);
  EXPECT_EQ(unmap.calls, 0);
}

// Map fails: free the reservation and release the handle, but unmap nothing.
TEST_F(ShmImportTest, PosixFd_MapFails_FreesReservationAndReleasesHandle) {
  ScopedHook map(g_hipMemMap, [](void*, size_t, size_t, hipMemGenericAllocationHandle_t, unsigned long long) {
    return hipErrorOutOfMemory;
  });
  ScopedHook release(g_hipMemRelease, [](hipMemGenericAllocationHandle_t) { return hipSuccess; });
  std::vector<void*> freed;
  ScopedHook addressFree(g_hipMemAddressFree, [&](void* ptr, size_t size) {
    EXPECT_EQ(size, 4 * kGranularity);
    freed.push_back(ptr);
    return hipSuccess;
  });
  ScopedHook unmap(g_hipMemUnmap, [](void*, size_t) { return hipSuccess; });

  EXPECT_NE(Import(), ncclSuccess);
  EXPECT_FALSE(FdOpen(proxyFd_));
  EXPECT_EQ(release.calls, 1);
  EXPECT_EQ(freed, (std::vector<void*>{kReservedVa}));
  EXPECT_EQ(unmap.calls, 0);
}

// Set-access fails after mapping: every stage is undone once, in reverse order.
TEST_F(ShmImportTest, PosixFd_SetAccessFails_UnwindsEveryStageOnceInReverse) {
  std::vector<std::string> order;
  ScopedHook setAccess(g_hipMemSetAccess, [](void*, size_t, const hipMemAccessDesc*, size_t) {
    return hipErrorInvalidValue;
  });
  ScopedHook unmap(g_hipMemUnmap, [&](void* ptr, size_t) {
    EXPECT_EQ(ptr, kReservedVa);
    order.push_back("unmap");
    return hipSuccess;
  });
  ScopedHook addressFree(g_hipMemAddressFree, [&](void* ptr, size_t) {
    EXPECT_EQ(ptr, kReservedVa);
    order.push_back("free");
    return hipSuccess;
  });
  ScopedHook release(g_hipMemRelease, [&](hipMemGenericAllocationHandle_t h) {
    EXPECT_EQ(h, kImported);
    order.push_back("release");
    return hipSuccess;
  });

  EXPECT_NE(Import(), ncclSuccess);
  EXPECT_FALSE(FdOpen(proxyFd_));
  EXPECT_EQ(order, (std::vector<std::string>{"unmap", "free", "release"}));
  EXPECT_EQ(hptr_, nullptr);
}

}  // namespace

#else
TEST(ShmImportTest, CuMemArmNotCompiled) { GTEST_SKIP() << "shm.cc's cuMem arm needs HIP 7.2 or later"; }
#endif
