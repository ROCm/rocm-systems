/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Host-only microtests for the fork-only single-MR registration in net_ib_multiseg/gin.cc. Only that RMA path is
// linked; the rest of gin.cc is discarded by --gc-sections, so this binary compiles with -fdata-sections.

#include <gtest/gtest.h>

#include <fcntl.h>
#include <unistd.h>

#include <cstdint>
#include <cstring>
#include <functional>

#include "ScopedHook.h"
#include "fakes/hip_fakes.h"
#include "fakes/nccl_fakes.h"
#include "fakes/rocmwrap_fakes.h"
#include "gin/gin_host.h"
#include "net_ib_multiseg/common_mseg.h"
#include "net_ib_multiseg/gin_mseg.h"
#include "rocmwrap.h"

namespace {

constexpr auto kHookFails = [](auto&&...) { return ncclSystemError; };

std::function<ncclResult_t()> g_gdrSupport = kHookFails;
std::function<ncclResult_t(int)> g_dmaBufSupport = kHookFails;
std::function<ncclResult_t(void*, void*, size_t, int, uint64_t, int, uint64_t, void**)> g_regMrDmaBuf = kHookFails;
std::function<hsa_status_t(const void*, size_t, int*, uint64_t*)> g_exportDmaBuf = [](auto&&...) {
  ADD_FAILURE() << "unexpected DMA-BUF export";
  return HSA_STATUS_ERROR;
};
std::function<ncclResult_t(void*, void*)> g_deregMr = kHookFails;
std::function<ncclResult_t(IbMsegGinIbCollComm*, void*, void*, size_t)> g_allGather = kHookFails;

ncclResult_t TestGdrSupport() { return g_gdrSupport(); }
ncclResult_t TestDmaBufSupport(int dev) { return g_dmaBufSupport(dev); }
ncclResult_t TestRegMrDmaBuf(void* comm, void* data, size_t size, int type, uint64_t offset, int fd, uint64_t flags,
                             void** mhandle) {
  return g_regMrDmaBuf(comm, data, size, type, offset, fd, flags, mhandle);
}
hsa_status_t TestExportDmaBuf(const void* ptr, size_t size, int* fd, uint64_t* offset) {
  return g_exportDmaBuf(ptr, size, fd, offset);
}
ncclResult_t TestDeregMr(void* comm, void* mhandle) { return g_deregMr(comm, mhandle); }
ncclResult_t TestAllGather(IbMsegGinIbCollComm* comm, void* src, void* dst, size_t size) {
  return g_allGather(comm, src, dst, size);
}

ncclNet_t g_testNet{};

}  // namespace

#define ncclNetIbMseg g_testNet
#define IbMsegGdrSupport TestGdrSupport
#define IbMsegDmaBufSupport TestDmaBufSupport
#define IbMsegRegMrDmaBufInternal TestRegMrDmaBuf
#define hsa_amd_portable_export_dmabuf TestExportDmaBuf
#include NET_IB_MSEG_GIN_CC_PATH
#undef hsa_amd_portable_export_dmabuf
#undef IbMsegRegMrDmaBufInternal
#undef IbMsegDmaBufSupport
#undef IbMsegGdrSupport
#undef ncclNetIbMseg

namespace {

const uintptr_t kPage = (uintptr_t)sysconf(_SC_PAGESIZE);

class NetIbMsegRmaSingleMrMicrotest : public ::testing::Test {
 protected:
  void SetUp() override {
    g_testNet = {};
    g_testNet.deregMr = TestDeregMr;
    coll_.rank = 0;
    coll_.nranks = 1;
    coll_.recvComm = &recvToken_;
    coll_.allGather = TestAllGather;
    mr_.rkey = 0x44;
    ibHandle_.mrs[0] = &mr_;
    g_dmaBufSupport = [](int dev) {
      EXPECT_EQ(dev, 0);
      return ncclSuccess;
    };
    g_allGather = [](IbMsegGinIbCollComm*, void* src, void* dst, size_t size) {
      std::memcpy(dst, src, size);
      return ncclSuccess;
    };
  }

  void TearDown() override {
    g_gdrSupport = kHookFails;
    g_dmaBufSupport = kHookFails;
    g_regMrDmaBuf = kHookFails;
    g_exportDmaBuf = [](auto&&...) {
      ADD_FAILURE() << "unexpected DMA-BUF export";
      return HSA_STATUS_ERROR;
    };
    g_deregMr = kHookFails;
    g_allGather = kHookFails;
    ResetNcclFakes();
  }

  // Registers through the RMA proxy entry point that passes fd -1.
  ncclResult_t RegMrSym(void* data, size_t size, int type, IbMsegRmaIbProxyMrHandle** handle) {
    return IbMsegRmaIbProxyRegMrSym(&coll_, data, size, type, 0, reinterpret_cast<void**>(handle));
  }

  void Dereg(IbMsegRmaIbProxyMrHandle* handle) {
    g_deregMr = [&](void* comm, void* mhandle) {
      EXPECT_EQ(comm, &recvToken_);
      EXPECT_EQ(mhandle, &ibHandle_);
      return ncclSuccess;
    };
    EXPECT_EQ(IbMsegRmaIbProxyDeregMrSym(&coll_, handle), ncclSuccess);
  }

  IbMsegGinIbCollComm coll_{};
  int recvToken_ = 1;
  ibv_mr mr_{};
  IbMsegMrHandle ibHandle_{};
};

// Expects one registration of data by VA with fd -1, as the fork does when it cannot or may not export.
void ExpectRegistersByVaWithFdMinusOne(void* data, IbMsegMrHandle* ibHandle) {
  g_regMrDmaBuf = [=](void*, void* addr, size_t, int, uint64_t offset, int fd, uint64_t, void** mhandle) {
    EXPECT_EQ(addr, data);
    EXPECT_EQ(offset, 0u);
    EXPECT_EQ(fd, -1);
    *mhandle = ibHandle;
    return ncclSuccess;
  };
}

// Without GDR a GPU VA cannot be registered, so the fork exports the page-aligned range itself and registers that
// fd at the offset the export returned.
TEST_F(NetIbMsegRmaSingleMrMicrotest, RegMrSym_GpuBufferWithoutGdr_RegistersTheExportedFdAtItsOffsetAndClosesIt) {
  void* data = reinterpret_cast<void*>(16 * kPage + 0x10);
  const size_t size = 2 * kPage;
  int exportedFd = -1;
  g_gdrSupport = [] { return ncclSystemError; };
  g_exportDmaBuf = [&](const void* ptr, size_t len, int* fd, uint64_t* offset) {
    EXPECT_EQ(ptr, reinterpret_cast<void*>(16 * kPage));
    EXPECT_EQ(len, 3 * kPage);
    exportedFd = open("/dev/null", O_RDONLY);
    *fd = exportedFd;
    *offset = 0x5000;
    return HSA_STATUS_SUCCESS;
  };
  g_regMrDmaBuf = [&](void* comm, void* addr, size_t len, int type, uint64_t offset, int fd, uint64_t,
                      void** mhandle) {
    EXPECT_EQ(comm, &recvToken_);
    EXPECT_EQ(addr, data);
    EXPECT_EQ(len, size);
    EXPECT_EQ(type, NCCL_PTR_CUDA);
    EXPECT_EQ(offset, 0x5000u);
    EXPECT_GE(fd, 0);
    EXPECT_EQ(fd, exportedFd);
    *mhandle = &ibHandle_;
    return ncclSuccess;
  };
  IbMsegRmaIbProxyMrHandle* handle = nullptr;

  ASSERT_EQ(RegMrSym(data, size, NCCL_PTR_CUDA, &handle), ncclSuccess);
  ASSERT_NE(handle, nullptr);
  ASSERT_GE(exportedFd, 0);
  EXPECT_FALSE(FdOpen(exportedFd)) << "the exported fd must be closed after registration";
  EXPECT_EQ(handle->rkeys[0], 0x44u);
  Dereg(handle);
}

TEST_F(NetIbMsegRmaSingleMrMicrotest, RegMrSym_ExportedFdIsClosedWhenRegistrationFails) {
  int exportedFd = -1;
  g_gdrSupport = [] { return ncclSystemError; };
  g_exportDmaBuf = [&](const void*, size_t, int* fd, uint64_t* offset) {
    exportedFd = open("/dev/null", O_RDONLY);
    *fd = exportedFd;
    *offset = 0;
    return HSA_STATUS_SUCCESS;
  };
  g_regMrDmaBuf = [](auto&&...) { return ncclSystemError; };
  IbMsegRmaIbProxyMrHandle* handle = nullptr;

  EXPECT_EQ(RegMrSym(reinterpret_cast<void*>(16 * kPage), kPage, NCCL_PTR_CUDA, &handle), ncclSystemError);
  EXPECT_EQ(handle, nullptr);
  ASSERT_GE(exportedFd, 0);
  EXPECT_FALSE(FdOpen(exportedFd));
}

TEST_F(NetIbMsegRmaSingleMrMicrotest, RegMrSym_GpuBufferWithGdr_RegistersByVaWithoutExporting) {
  void* data = reinterpret_cast<void*>(16 * kPage + 0x10);
  g_gdrSupport = [] { return ncclSuccess; };
  g_regMrDmaBuf = [&](void*, void* addr, size_t, int, uint64_t offset, int fd, uint64_t, void** mhandle) {
    EXPECT_EQ(addr, data);
    EXPECT_EQ(offset, 0u);
    EXPECT_EQ(fd, -1);
    *mhandle = &ibHandle_;
    return ncclSuccess;
  };
  IbMsegRmaIbProxyMrHandle* handle = nullptr;

  ASSERT_EQ(RegMrSym(data, kPage, NCCL_PTR_CUDA, &handle), ncclSuccess);
  Dereg(handle);
}

TEST_F(NetIbMsegRmaSingleMrMicrotest, RegMrSym_HostBuffer_RegistersByVaWithoutExporting) {
  int data = 0;
  g_gdrSupport = [] { return ncclSystemError; };
  g_regMrDmaBuf = [&](void*, void* addr, size_t, int, uint64_t, int fd, uint64_t, void** mhandle) {
    EXPECT_EQ(addr, &data);
    EXPECT_EQ(fd, -1);
    *mhandle = &ibHandle_;
    return ncclSuccess;
  };
  IbMsegRmaIbProxyMrHandle* handle = nullptr;

  ASSERT_EQ(RegMrSym(&data, sizeof(data), NCCL_PTR_HOST, &handle), ncclSuccess);
  Dereg(handle);
}

// A caller's fd is registered as given; the fork exports only for fd -1.
TEST_F(NetIbMsegRmaSingleMrMicrotest, RegMrSymDmaBuf_CallerFdWithoutGdr_RegistersThatFdWithoutExporting) {
  void* data = reinterpret_cast<void*>(16 * kPage);
  const int callerFd = open("/dev/null", O_RDONLY);
  ASSERT_GE(callerFd, 0);
  g_gdrSupport = [] { return ncclSystemError; };
  g_regMrDmaBuf = [&](void*, void* addr, size_t, int, uint64_t offset, int fd, uint64_t, void** mhandle) {
    EXPECT_EQ(addr, data);
    EXPECT_EQ(offset, 0x3000u);
    EXPECT_EQ(fd, callerFd);
    *mhandle = &ibHandle_;
    return ncclSuccess;
  };
  IbMsegRmaIbProxyMrHandle* handle = nullptr;

  ASSERT_EQ(IbMsegRmaIbProxyRegMrSymDmaBuf(&coll_, data, kPage, NCCL_PTR_CUDA, 0x3000, callerFd, 0,
                                           reinterpret_cast<void**>(&handle)),
            ncclSuccess);
  EXPECT_TRUE(FdOpen(callerFd)) << "the caller's fd stays the caller's to close";
  Dereg(handle);
  close(callerFd);
}

TEST_F(NetIbMsegRmaSingleMrMicrotest, RegMrSym_DmaBufUnsupported_RegistersByVaWithoutExporting) {
  void* data = reinterpret_cast<void*>(16 * kPage);
  g_gdrSupport = [] { return ncclSystemError; };
  g_dmaBufSupport = [](int) { return ncclSystemError; };
  ExpectRegistersByVaWithFdMinusOne(data, &ibHandle_);
  IbMsegRmaIbProxyMrHandle* handle = nullptr;

  ASSERT_EQ(RegMrSym(data, kPage, NCCL_PTR_CUDA, &handle), ncclSuccess);
  Dereg(handle);
}

TEST_F(NetIbMsegRmaSingleMrMicrotest, RegMrSym_DmaBufDisabled_RegistersByVaWithoutExporting) {
  void* data = reinterpret_cast<void*>(16 * kPage);
  ScopedHook dmaBufOff(g_loadParam, ParamOverride({{"DMABUF_ENABLE", 0}}));
  g_gdrSupport = [] { return ncclSystemError; };
  ExpectRegistersByVaWithFdMinusOne(data, &ibHandle_);
  IbMsegRmaIbProxyMrHandle* handle = nullptr;

  ASSERT_EQ(RegMrSym(data, kPage, NCCL_PTR_CUDA, &handle), ncclSuccess);
  Dereg(handle);
}

TEST_F(NetIbMsegRmaSingleMrMicrotest, RegMrSym_ExportFailsWithoutCuMem_RegistersByVaWithFdMinusOne) {
  void* data = reinterpret_cast<void*>(16 * kPage);
  bool exported = false;
  g_gdrSupport = [] { return ncclSystemError; };
  g_exportDmaBuf = [&](const void*, size_t, int*, uint64_t*) {
    exported = true;
    return HSA_STATUS_ERROR;
  };
  ExpectRegistersByVaWithFdMinusOne(data, &ibHandle_);
  IbMsegRmaIbProxyMrHandle* handle = nullptr;

  ASSERT_EQ(RegMrSym(data, kPage, NCCL_PTR_CUDA, &handle), ncclSuccess);
  EXPECT_TRUE(exported);
  Dereg(handle);
}

#if NCCL_CUMEM_DMABUF_EXPORT_GATE
// When ROCr cannot export, a cuMem buffer exports the page-aligned range through cuMem and registers that fd at
// offset 0, whatever offset the failed export left behind.
TEST_F(NetIbMsegRmaSingleMrMicrotest, RegMrSym_ExportFailsWithCuMem_RegistersTheCuMemFdAtOffsetZeroAndClosesIt) {
  void* data = reinterpret_cast<void*>(16 * kPage + 0x10);
  g_gdrSupport = [] { return ncclSystemError; };
  g_exportDmaBuf = [](const void*, size_t, int*, uint64_t* offset) {
    *offset = 0x5000;
    return HSA_STATUS_ERROR;
  };
  ScopedHook<int()> cuMemEnable(g_cuMemEnable, [] { return 1; });
  // The mapping starts at the exported page, so its fd offset is 0.
  ScopedHook<hipError_t(hipDeviceptr_t*, size_t*, hipDeviceptr_t)> ranges(
      g_hipMemGetAddressRange, [](hipDeviceptr_t* base, size_t* size, hipDeviceptr_t) {
        *base = reinterpret_cast<hipDeviceptr_t>(16 * kPage);
        *size = 4 * kPage;
        return hipSuccess;
      });
  ScopedHook restoreExport(g_hipMemGetHandleForAddressRange, g_hipMemGetHandleForAddressRange);
  CuMemExportRecorder exports;
  exports.Install();
  int registeredFd = -1;
  g_regMrDmaBuf = [&](void*, void* addr, size_t, int, uint64_t offset, int fd, uint64_t, void** mhandle) {
    EXPECT_EQ(addr, data);
    EXPECT_EQ(offset, 0u);
    registeredFd = fd;
    *mhandle = &ibHandle_;
    return ncclSuccess;
  };
  IbMsegRmaIbProxyMrHandle* handle = nullptr;

  ASSERT_EQ(RegMrSym(data, 2 * kPage, NCCL_PTR_CUDA, &handle), ncclSuccess);
  ASSERT_EQ(exports.size(), 1u);
  EXPECT_EQ(exports[0].ptr, reinterpret_cast<void*>(16 * kPage));
  EXPECT_EQ(exports[0].size, 3 * kPage);
  EXPECT_EQ(exports[0].flags, 0u);
  EXPECT_EQ(exports[0].type, static_cast<int>(hipMemRangeHandleTypeDmaBufFd));
  EXPECT_EQ(registeredFd, exports[0].fd);
  EXPECT_FALSE(FdOpen(exports[0].fd)) << "the cuMem fd must be closed after registration";
  Dereg(handle);
  exports.CloseOpen();
}
#endif

}  // namespace
