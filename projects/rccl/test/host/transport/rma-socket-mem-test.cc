/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * Host-only tests for src/transport/rma_socket_mem.cc.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#include <gtest/gtest.h>

#include <array>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <future>

#include "ScopedHook.h"
#include "fakes/gdrwrap_fakes.h"
#include "fakes/hip_fakes.h"
#include "fakes/nccl_fakes.h"
#include "transport/RmaSocketTest.h"

#include "fakes/gdrwrap_seam.h"
#include RMA_SOCKET_MEM_CC_PATH
#include "fakes/gdrwrap_seam_undef.h"

namespace {

using rma_socket_test::Scene;

class RmaSocketMemMicrotest : public ::testing::Test {
 protected:
  void SetUp() override { g_hipAsyncOpsResult = hipSuccess; }

  void TearDown() override {
    ncclGdrCopy = nullptr;
    ResetGdrwrapFakes();
    ResetHipFakes();
    ResetNcclFakes();
  }
};

TEST_F(RmaSocketMemMicrotest, SupportedPtrType_HostAndCudaAreSupported) {
  EXPECT_TRUE(ncclRmaSocketProxySupportedPtrType(NCCL_PTR_HOST));
  EXPECT_TRUE(ncclRmaSocketProxySupportedPtrType(NCCL_PTR_CUDA));
  EXPECT_FALSE(ncclRmaSocketProxySupportedPtrType(NCCL_PTR_DMABUF));
  EXPECT_FALSE(ncclRmaSocketProxySupportedPtrType(0));
}

TEST_F(RmaSocketMemMicrotest, ValidateRange_ContainedAndEmptyBoundaryRangesSucceed) {
  EXPECT_EQ(ncclRmaSocketProxyValidateRange(16, 4, 12, "object"), ncclSuccess);
  EXPECT_EQ(ncclRmaSocketProxyValidateRange(16, 16, 0, "object"), ncclSuccess);
}

TEST_F(RmaSocketMemMicrotest, ValidateRange_OffsetOrExtentPastObjectIsRejected) {
  EXPECT_EQ(ncclRmaSocketProxyValidateRange(16, 17, 0, "object"), ncclInvalidArgument);
  EXPECT_EQ(ncclRmaSocketProxyValidateRange(16, 15, 2, "object"), ncclInvalidArgument);
  EXPECT_EQ(ncclRmaSocketProxyValidateRange(0, UINT64_MAX, 1, "object"), ncclInvalidArgument);
}

TEST_F(RmaSocketMemMicrotest, GdrPtr_MappedRangeReturnsBarPointerAtMatchingOffset) {
  std::array<unsigned char, 32> data{};
  std::array<unsigned char, 32> bar{};
  ncclRmaSocketProxyMrHandle handle{};
  handle.data = data.data();
  handle.size = data.size();
  handle.gdr.mapped = 1;
  handle.gdr.barPtr = bar.data();
  void* result = nullptr;

  EXPECT_EQ(ncclRmaSocketProxyGdrPtr(&handle, data.data() + 7, 5, &result), ncclSuccess);
  EXPECT_EQ(result, bar.data() + 7);
}

TEST_F(RmaSocketMemMicrotest, GdrPtr_InvalidHandleMappingOrRangeIsRejectedAndClearsOutput) {
  std::array<unsigned char, 16> data{};
  std::array<unsigned char, 16> bar{};
  ncclRmaSocketProxyMrHandle handle{};
  handle.data = data.data();
  handle.size = data.size();
  void* result = reinterpret_cast<void*>(0x1);

  EXPECT_EQ(ncclRmaSocketProxyGdrPtr(nullptr, data.data(), 1, &result), ncclInternalError);
  EXPECT_EQ(result, nullptr);
  result = reinterpret_cast<void*>(0x1);
  handle.gdr.barPtr = bar.data();
  EXPECT_EQ(ncclRmaSocketProxyGdrPtr(&handle, data.data(), 1, &result), ncclInternalError);
  EXPECT_EQ(result, nullptr);
  result = reinterpret_cast<void*>(0x1);
  handle.gdr.mapped = 1;
  handle.gdr.barPtr = nullptr;
  EXPECT_EQ(ncclRmaSocketProxyGdrPtr(&handle, data.data(), 1, &result), ncclInternalError);
  EXPECT_EQ(result, nullptr);
  handle.gdr.barPtr = bar.data();
  const void* beforeBase = reinterpret_cast<const void*>(reinterpret_cast<uintptr_t>(data.data()) - 1);
  EXPECT_EQ(ncclRmaSocketProxyGdrPtr(&handle, beforeBase, 1, &result), ncclInvalidArgument);
  EXPECT_EQ(ncclRmaSocketProxyGdrPtr(&handle, data.data() + 15, 2, &result), ncclInvalidArgument);
  EXPECT_EQ(ncclRmaSocketProxyGdrPtr(&handle, data.data(), 1, nullptr), ncclInvalidArgument);
}

TEST_F(RmaSocketMemMicrotest, Copy_EmptyCopySucceedsWithoutInspectingPointersOrTypes) {
  EXPECT_EQ(ncclRmaSocketProxyCopy(nullptr, -1, nullptr, nullptr, -1, nullptr, 0), ncclSuccess);
}

TEST_F(RmaSocketMemMicrotest, Copy_HostToHostCopiesRequestedBytes) {
  const std::array<unsigned char, 5> source{{1, 2, 3, 4, 5}};
  std::array<unsigned char, 5> destination{};

  EXPECT_EQ(ncclRmaSocketProxyCopy(destination.data(), NCCL_PTR_HOST, nullptr, source.data(), NCCL_PTR_HOST, nullptr,
                                  source.size()),
            ncclSuccess);
  EXPECT_EQ(destination, source);
}

TEST_F(RmaSocketMemMicrotest, Copy_CudaDirectionWithoutMatchingHandleReturnsError) {
  std::array<unsigned char, 8> bytes{};

  EXPECT_EQ(ncclRmaSocketProxyCopy(bytes.data(), NCCL_PTR_HOST, nullptr, bytes.data(), NCCL_PTR_CUDA, nullptr, 1),
            ncclInternalError);
  EXPECT_EQ(ncclRmaSocketProxyCopy(bytes.data(), NCCL_PTR_CUDA, nullptr, bytes.data(), NCCL_PTR_HOST, nullptr, 1),
            ncclInternalError);
}

#if !NCCL_RMA_SOCKET_HIP_DEVICE_COPY
TEST_F(RmaSocketMemMicrotest, Copy_CudaDirectionsPropagateCopyErrorAfterResolvingMapping) {
  alignas(uint64_t) std::array<unsigned char, 8> data{};
  alignas(uint64_t) std::array<unsigned char, 8> bar{};
  std::array<unsigned char, 8> host{};
  auto handle = Scene::MakeGdrMappedMr(data.data(), data.size(), bar.data(), gdr_mh_t{11});
  ScopedHook copyFrom(g_wrapGdrCopyFromMapping, [](gdr_mh_t mh, void*, const void*, size_t) {
    EXPECT_EQ(mh.h, 11u);
    return ncclInternalError;
  });
  ScopedHook copyTo(g_wrapGdrCopyToMapping, [](gdr_mh_t mh, void*, const void*, size_t) {
    EXPECT_EQ(mh.h, 11u);
    return ncclInternalError;
  });

  EXPECT_EQ(ncclRmaSocketProxyCopy(host.data(), NCCL_PTR_HOST, nullptr, data.data(), NCCL_PTR_CUDA, &handle, 1),
            ncclInternalError);
  EXPECT_EQ(ncclRmaSocketProxyCopy(data.data(), NCCL_PTR_CUDA, &handle, host.data(), NCCL_PTR_HOST, nullptr, 1),
            ncclInternalError);
  EXPECT_EQ(copyFrom.calls, 1);
  EXPECT_EQ(copyTo.calls, 1);
}
#else
TEST_F(RmaSocketMemMicrotest, Copy_CudaDirectionsPropagateHipCopyError) {
  std::array<unsigned char, 8> data{};
  std::array<unsigned char, 8> host{};
  auto handle = Scene::MakeDeviceMr(data.data(), data.size());
  rma_socket_test::ScopedHipDeviceCopy hip;
  hip.copyResult = hipErrorInvalidValue;

  EXPECT_EQ(ncclRmaSocketProxyCopy(host.data(), NCCL_PTR_HOST, nullptr, data.data(), NCCL_PTR_CUDA, &handle, 1),
            ncclUnhandledCudaError);
  EXPECT_EQ(ncclRmaSocketProxyCopy(data.data(), NCCL_PTR_CUDA, &handle, host.data(), NCCL_PTR_HOST, nullptr, 1),
            ncclUnhandledCudaError);
  EXPECT_EQ(hip.copies(), 2);
}
#endif  // !NCCL_RMA_SOCKET_HIP_DEVICE_COPY

TEST_F(RmaSocketMemMicrotest, Copy_UnsupportedDirectionIsRejected) {
  std::array<unsigned char, 8> bytes{};
  ncclRmaSocketProxyMrHandle handle{};

  EXPECT_EQ(ncclRmaSocketProxyCopy(bytes.data(), NCCL_PTR_CUDA, &handle, bytes.data(), NCCL_PTR_CUDA, &handle, 1),
            ncclInvalidArgument);
}

TEST_F(RmaSocketMemMicrotest, ValidateRange_MaximumExtentDoesNotWrap) {
  EXPECT_EQ(ncclSuccess, ncclRmaSocketProxyValidateRange(SIZE_MAX, 1, SIZE_MAX - 1, "object"));
  EXPECT_EQ(ncclInvalidArgument, ncclRmaSocketProxyValidateRange(SIZE_MAX, 1, SIZE_MAX, "object"));
  EXPECT_EQ(ncclSuccess, ncclRmaSocketProxyValidateRange(0, 0, 0, "object"));
}

TEST_F(RmaSocketMemMicrotest, GdrPtr_EmptyEndRangeSucceedsAndOffsetPastEndClearsOutput) {
  std::array<char, 18> data{};
  std::array<char, 18> bar{};
  auto handle = Scene::MakeGdrMappedMr(data.data(), 16, bar.data(), gdr_mh_t{29});
  void* result = nullptr;

  ASSERT_EQ(ncclSuccess, ncclRmaSocketProxyGdrPtr(&handle, data.data() + 16, 0, &result));
  EXPECT_EQ(bar.data() + 16, result);
  EXPECT_EQ(ncclInvalidArgument, ncclRmaSocketProxyGdrPtr(&handle, data.data() + 17, 0, &result));
  EXPECT_EQ(nullptr, result);
}

TEST_F(RmaSocketMemMicrotest, Copy_OutOfRangeMappingNeverCallsGdrCopy) {
  std::array<char, 16> device{};
  std::array<char, 16> bar{};
  std::array<char, 8> host{};
  auto handle = Scene::MakeGdrMappedMr(device.data(), device.size(), bar.data(), gdr_mh_t{31});
  ScopedHook copyFrom(g_wrapGdrCopyFromMapping, [](gdr_mh_t, void*, const void*, size_t) {
    return ncclSuccess;
  });
  ScopedHook copyTo(g_wrapGdrCopyToMapping, [](gdr_mh_t, void*, const void*, size_t) {
    return ncclSuccess;
  });

  EXPECT_EQ(ncclInvalidArgument,
            ncclRmaSocketProxyCopy(host.data(), NCCL_PTR_HOST, nullptr, device.data() + 12,
                                  NCCL_PTR_CUDA, &handle, host.size()));
  EXPECT_EQ(ncclInvalidArgument,
            ncclRmaSocketProxyCopy(device.data() + 12, NCCL_PTR_CUDA, &handle, host.data(),
                                  NCCL_PTR_HOST, nullptr, host.size()));
  EXPECT_EQ(0, copyFrom.calls);
  EXPECT_EQ(0, copyTo.calls);
}

#if !NCCL_RMA_SOCKET_HIP_DEVICE_COPY
TEST_F(RmaSocketMemMicrotest, Copy_MappingOffsetsAndLengthsReachCorrectGdrOperation) {
  std::array<unsigned char, 24> device{};
  std::array<unsigned char, 24> bar{};
  std::array<unsigned char, 12> host{};
  auto handle = Scene::MakeGdrMappedMr(device.data(), device.size(), bar.data(), gdr_mh_t{33});
  host[3] = 5;
  host[4] = 6;
  ScopedHook copyTo(g_wrapGdrCopyToMapping, [&](gdr_mh_t mapping, void* destination, const void* source, size_t size) {
    EXPECT_EQ(33u, mapping.h);
    EXPECT_EQ(bar.data() + 11, destination);
    EXPECT_EQ(host.data() + 3, source);
    EXPECT_EQ(5u, size);
    std::memcpy(destination, source, size);
    return ncclSuccess;
  });
  ScopedHook copyFrom(g_wrapGdrCopyFromMapping, [&](gdr_mh_t mapping, void* destination, const void* source, size_t size) {
    EXPECT_EQ(33u, mapping.h);
    EXPECT_EQ(host.data() + 2, destination);
    EXPECT_EQ(bar.data() + 7, source);
    EXPECT_EQ(3u, size);
    std::memcpy(destination, source, size);
    return ncclSuccess;
  });

  ASSERT_EQ(ncclSuccess, ncclRmaSocketProxyCopy(device.data() + 11, NCCL_PTR_CUDA, &handle,
                                              host.data() + 3, NCCL_PTR_HOST, nullptr, 5));
  EXPECT_EQ(1, copyTo.calls);
  EXPECT_EQ(0, copyFrom.calls);
  EXPECT_EQ(5, bar[11]);
  EXPECT_EQ(6, bar[12]);
  bar[7] = 9;
  bar[8] = 10;
  ASSERT_EQ(ncclSuccess, ncclRmaSocketProxyCopy(host.data() + 2, NCCL_PTR_HOST, nullptr,
                                              device.data() + 7, NCCL_PTR_CUDA, &handle, 3));
  EXPECT_EQ(1, copyTo.calls);
  EXPECT_EQ(1, copyFrom.calls);
  EXPECT_EQ(9, host[2]);
  EXPECT_EQ(10, host[3]);
}
#else
TEST_F(RmaSocketMemMicrotest, Copy_DeviceOffsetsAndLengthsReachCorrectHipCopy) {
  std::array<unsigned char, 24> device{};
  std::array<unsigned char, 12> host{};
  auto handle = Scene::MakeDeviceMr(device.data(), device.size());
  rma_socket_test::ScopedHipDeviceCopy hip;
  host[3] = 5;
  host[4] = 6;

  ASSERT_EQ(ncclSuccess, ncclRmaSocketProxyCopy(device.data() + 11, NCCL_PTR_CUDA, &handle, host.data() + 3,
                                                NCCL_PTR_HOST, nullptr, 5));
  ASSERT_EQ(1u, g_hipMemcpyAsyncArgs.size());
  EXPECT_EQ(device.data() + 11, g_hipMemcpyAsyncArgs[0].dst);
  EXPECT_EQ(host.data() + 3, g_hipMemcpyAsyncArgs[0].src);
  EXPECT_EQ(5u, g_hipMemcpyAsyncArgs[0].bytes);
  EXPECT_EQ(5, device[11]);
  EXPECT_EQ(6, device[12]);

  device[7] = 9;
  device[8] = 10;
  ASSERT_EQ(ncclSuccess, ncclRmaSocketProxyCopy(host.data() + 2, NCCL_PTR_HOST, nullptr, device.data() + 7,
                                                NCCL_PTR_CUDA, &handle, 3));
  ASSERT_EQ(2u, g_hipMemcpyAsyncArgs.size());
  EXPECT_EQ(host.data() + 2, g_hipMemcpyAsyncArgs[1].dst);
  EXPECT_EQ(device.data() + 7, g_hipMemcpyAsyncArgs[1].src);
  EXPECT_EQ(3u, g_hipMemcpyAsyncArgs[1].bytes);
  EXPECT_EQ(9, host[2]);
  EXPECT_EQ(10, host[3]);
  EXPECT_EQ(hip.copies(), 2);
}

TEST_F(RmaSocketMemMicrotest, Copy_DeviceRangeOutsideMrOrBeforeItIsRejectedWithoutCopying) {
  std::array<unsigned char, 32> device{};
  std::array<unsigned char, 8> host{};
  auto handle = Scene::MakeDeviceMr(device.data() + 8, 16);
  rma_socket_test::ScopedHipDeviceCopy hip;

  // Runs past the end of the MR, starts before it, and wraps the offset arithmetic.
  EXPECT_EQ(ncclInvalidArgument, ncclRmaSocketProxyCopy(host.data(), NCCL_PTR_HOST, nullptr, device.data() + 20,
                                                        NCCL_PTR_CUDA, &handle, 8));
  EXPECT_EQ(ncclInvalidArgument, ncclRmaSocketProxyCopy(device.data() + 4, NCCL_PTR_CUDA, &handle, host.data(),
                                                        NCCL_PTR_HOST, nullptr, 4));
  EXPECT_EQ(ncclInvalidArgument, ncclRmaSocketProxyCopy(host.data(), NCCL_PTR_HOST, nullptr, device.data() + 8,
                                                        NCCL_PTR_CUDA, &handle, SIZE_MAX));
  // A copy ending exactly at the MR end is accepted.
  EXPECT_EQ(ncclSuccess, ncclRmaSocketProxyCopy(host.data(), NCCL_PTR_HOST, nullptr, device.data() + 16,
                                                NCCL_PTR_CUDA, &handle, 8));
  EXPECT_EQ(hip.copies(), 1);
}
#endif  // !NCCL_RMA_SOCKET_HIP_DEVICE_COPY

TEST_F(RmaSocketMemMicrotest, DeregMrSym_UnmapFailureUnlinksOnlyRequestedHandle) {
  Scene scene;
  auto* first = static_cast<ncclRmaSocketProxyMrHandle*>(std::calloc(1, sizeof(ncclRmaSocketProxyMrHandle)));
  auto* second = static_cast<ncclRmaSocketProxyMrHandle*>(std::calloc(1, sizeof(ncclRmaSocketProxyMrHandle)));
  auto* third = static_cast<ncclRmaSocketProxyMrHandle*>(std::calloc(1, sizeof(ncclRmaSocketProxyMrHandle)));
  ASSERT_NE(nullptr, first);
  ASSERT_NE(nullptr, second);
  ASSERT_NE(nullptr, third);
  scene.comm.mrHead = first;
  first->next = second;
  second->next = third;
  second->gdr.mapped = 1;
  second->gdr.mh.h = 37;
  ncclGdrCopy = reinterpret_cast<gdr_t>(0x1);
  ScopedHook unmap(g_ncclGdrCudaUnmapPointer, [](gdr_mh_t mapping, void*, size_t) {
    EXPECT_EQ(37u, mapping.h);
    return ncclSystemError;
  });

  EXPECT_EQ(ncclSystemError, ncclRmaSocketProxyDeregMrSym(&scene.comm, second));
  EXPECT_EQ(first, scene.comm.mrHead);
  EXPECT_EQ(third, first->next);
  EXPECT_EQ(1, unmap.calls);
  EXPECT_EQ(ncclSuccess, ncclRmaSocketProxyDeregMrSym(&scene.comm, first));
  EXPECT_EQ(third, scene.comm.mrHead);
  EXPECT_EQ(ncclSuccess, ncclRmaSocketProxyDeregMrSym(&scene.comm, third));
  EXPECT_EQ(nullptr, scene.comm.mrHead);
  EXPECT_EQ(1, unmap.calls);
}

TEST_F(RmaSocketMemMicrotest, AllocAndFreeChunkBuffer_UseHostAllocationLifecycle) {
  void* ptr = nullptr;
  ScopedHook alloc(g_hipHostMalloc, [](void** out, size_t size, unsigned flags) {
    EXPECT_EQ(size, 64u);
    unsigned expectedFlags = hipHostMallocMapped;
#if defined(HIP_HOST_UNCACHED_MEMORY)
    expectedFlags |= hipHostMallocUncached;
#endif
    EXPECT_EQ(flags, expectedFlags);
    *out = std::calloc(1, size);
    return *out == nullptr ? hipErrorOutOfMemory : hipSuccess;
  });
  ScopedHook release(g_hipHostFree, [](void* p) {
    std::free(p);
    return hipSuccess;
  });

  ASSERT_EQ(ncclRmaSocketProxyAllocChunkBuffer(&ptr, 64), ncclSuccess);
  ASSERT_NE(ptr, nullptr);
  EXPECT_EQ(ncclRmaSocketProxyFreeChunkBuffer(ptr), ncclSuccess);
  EXPECT_EQ(ncclRmaSocketProxyFreeChunkBuffer(nullptr), ncclSuccess);
  EXPECT_EQ(alloc.calls, 1);
  EXPECT_EQ(release.calls, 1);
}

TEST_F(RmaSocketMemMicrotest, RegMrSym_InvalidArgumentsOrPointerTypeAreRejected) {
  Scene scene;
  int data = 0;
  void* handle = reinterpret_cast<void*>(0x1);

  EXPECT_EQ(ncclRmaSocketProxyRegMrSym(nullptr, &data, sizeof(data), NCCL_PTR_HOST, 0, &handle),
            ncclInvalidArgument);
  EXPECT_EQ(ncclRmaSocketProxyRegMrSym(&scene.comm, &data, sizeof(data), NCCL_PTR_HOST, 0, nullptr),
            ncclInvalidArgument);
  EXPECT_EQ(ncclRmaSocketProxyRegMrSym(&scene.comm, &data, sizeof(data), NCCL_PTR_DMABUF, 0, &handle),
            ncclInvalidArgument);
}

TEST_F(RmaSocketMemMicrotest, FreeMr_MappedHandleIsUnmappedWhenGdrCopyIsActive) {
  auto* handle = static_cast<ncclRmaSocketProxyMrHandle*>(std::calloc(1, sizeof(ncclRmaSocketProxyMrHandle)));
  ASSERT_NE(handle, nullptr);
  handle->gdr.mapped = 1;
  handle->gdr.map = reinterpret_cast<void*>(0x1000);
  handle->gdr.mapSize = 4096;
  handle->gdr.mh.h = 23;
  ncclGdrCopy = reinterpret_cast<gdr_t>(0x1);
  ScopedHook unmap(g_ncclGdrCudaUnmapPointer, [](gdr_mh_t mh, void* map, size_t size) {
    EXPECT_EQ(mh.h, 23u);
    EXPECT_EQ(map, reinterpret_cast<void*>(0x1000));
    EXPECT_EQ(size, 4096u);
    return ncclSuccess;
  });

  EXPECT_EQ(ncclRmaSocketProxyFreeMr(handle), ncclSuccess);
  EXPECT_EQ(ncclRmaSocketProxyFreeMr(nullptr), ncclSuccess);
  EXPECT_EQ(unmap.calls, 1);
}

TEST_F(RmaSocketMemMicrotest, RegMrSym_HostRegistrationPublishesOrderedHandleAndDeregisterRemovesIt) {
  Scene scene;
  int firstData = 0;
  int secondData = 0;
  void* firstOpaque = nullptr;
  void* secondOpaque = nullptr;

  ASSERT_EQ(ncclRmaSocketProxyRegMrSym(&scene.comm, &firstData, sizeof(firstData), NCCL_PTR_HOST, 0, &firstOpaque),
            ncclSuccess);
  ASSERT_EQ(ncclRmaSocketProxyRegMrSym(&scene.comm, &secondData, sizeof(secondData), NCCL_PTR_HOST, 0, &secondOpaque),
            ncclSuccess);
  auto* first = static_cast<ncclRmaSocketProxyMrHandle*>(firstOpaque);
  auto* second = static_cast<ncclRmaSocketProxyMrHandle*>(secondOpaque);

  EXPECT_EQ(first->data, &firstData);
  EXPECT_EQ(first->size, sizeof(firstData));
  EXPECT_EQ(first->type, NCCL_PTR_HOST);
  EXPECT_EQ(first->mrId, 0u);
  EXPECT_EQ(second->mrId, 1u);
  EXPECT_EQ(scene.comm.mrHead, second);
  EXPECT_EQ(second->next, first);
  EXPECT_EQ(scene.comm.nextMrId, 2u);

  EXPECT_EQ(ncclRmaSocketProxyDeregMrSym(&scene.comm, first), ncclSuccess);
  EXPECT_EQ(scene.comm.mrHead, second);
  EXPECT_EQ(second->next, nullptr);
  EXPECT_EQ(ncclRmaSocketProxyDeregMrSym(&scene.comm, second), ncclSuccess);
  EXPECT_EQ(scene.comm.mrHead, nullptr);
}

TEST_F(RmaSocketMemMicrotest, DeregMrSym_ActiveReceiveKeepsMrRegisteredUntilReleased) {
  Scene scene;
  int data = 0;
  void* opaque = nullptr;
  ASSERT_EQ(ncclRmaSocketProxyRegMrSym(&scene.comm, &data, sizeof(data), NCCL_PTR_HOST, 0, &opaque), ncclSuccess);
  auto* handle = static_cast<ncclRmaSocketProxyMrHandle*>(opaque);
  ASSERT_NE(handle, nullptr);
  ncclAtomicRefCountIncrement(&handle->recvActiveOps);
  std::promise<void> entered;
  auto enteredFuture = entered.get_future();
  auto deregister = std::async(std::launch::async, [&] {
    entered.set_value();
    return ncclRmaSocketProxyDeregMrSym(&scene.comm, handle);
  });
  enteredFuture.wait();

  ASSERT_EQ(deregister.wait_for(std::chrono::milliseconds(10)), std::future_status::timeout);
  EXPECT_EQ(scene.comm.mrHead, handle);

  ncclAtomicRefCountDecrement(&handle->recvActiveOps);
  EXPECT_EQ(deregister.get(), ncclSuccess);
  EXPECT_EQ(scene.comm.mrHead, nullptr);
}

TEST_F(RmaSocketMemMicrotest, RegMrSym_EmptyCudaRegistrationDoesNotAttemptUnsupportedMapping) {
  Scene scene;
  void* opaque = nullptr;

  ASSERT_EQ(ncclRmaSocketProxyRegMrSym(&scene.comm, nullptr, 0, NCCL_PTR_CUDA, 0, &opaque), ncclSuccess);
  auto* handle = static_cast<ncclRmaSocketProxyMrHandle*>(opaque);
  EXPECT_EQ(handle->type, NCCL_PTR_CUDA);
  EXPECT_EQ(handle->gdr.mapped, 0);

  EXPECT_EQ(ncclRmaSocketProxyDeregMrSym(&scene.comm, handle), ncclSuccess);
}

#if !NCCL_RMA_SOCKET_HIP_DEVICE_COPY
TEST_F(RmaSocketMemMicrotest, RegMrSym_NonEmptyCudaRegistrationPropagatesMappingFailure) {
  Scene scene;
  int data = 0;
  void* opaque = reinterpret_cast<void*>(0x1);
  ScopedHook map(g_ncclGdrCudaMapPointer,
                 [&data](void* ptr, size_t size, gdr_mh_t*, void**, size_t*, gdr_info_t*, uint32_t pinFlags) {
                   EXPECT_EQ(ptr, &data);
                   EXPECT_EQ(size, sizeof(data));
                   EXPECT_EQ(pinFlags, 0u);
                   return ncclInvalidUsage;
                 });

  EXPECT_EQ(ncclRmaSocketProxyRegMrSym(&scene.comm, &data, sizeof(data), NCCL_PTR_CUDA, 0, &opaque),
            ncclInvalidUsage);
  EXPECT_EQ(opaque, nullptr);
  EXPECT_EQ(scene.comm.mrHead, nullptr);
  EXPECT_EQ(scene.comm.nextMrId, 0u);
  EXPECT_EQ(map.calls, 1);
}
#else
TEST_F(RmaSocketMemMicrotest, RegMrSym_NonEmptyCudaRegistrationNeverMapsThroughGdrCopy) {
  Scene scene;
  int data = 0;
  void* opaque = nullptr;
  ScopedHook map(g_ncclGdrCudaMapPointer,
                 [](void*, size_t, gdr_mh_t*, void**, size_t*, gdr_info_t*, uint32_t) { return ncclInvalidUsage; });

  ASSERT_EQ(ncclRmaSocketProxyRegMrSym(&scene.comm, &data, sizeof(data), NCCL_PTR_CUDA, 0, &opaque), ncclSuccess);
  auto* handle = static_cast<ncclRmaSocketProxyMrHandle*>(opaque);
  ASSERT_NE(handle, nullptr);
  EXPECT_EQ(handle->type, NCCL_PTR_CUDA);
  EXPECT_EQ(handle->data, &data);
  EXPECT_EQ(handle->size, sizeof(data));
  EXPECT_EQ(handle->gdr.mapped, 0);
  EXPECT_EQ(map.calls, 0);
  EXPECT_EQ(scene.comm.mrHead, handle);

  EXPECT_EQ(ncclRmaSocketProxyDeregMrSym(&scene.comm, handle), ncclSuccess);
  EXPECT_EQ(scene.comm.mrHead, nullptr);
}
#endif  // !NCCL_RMA_SOCKET_HIP_DEVICE_COPY

#if !NCCL_RMA_SOCKET_HIP_DEVICE_COPY
TEST_F(RmaSocketMemMicrotest, RegMrSym_CudaMappingSuccessPublishesMappedHandle) {
  Scene scene;
  alignas(uint64_t) std::array<unsigned char, 16> data{};
  alignas(uint64_t) std::array<unsigned char, 32> bar{};
  void* opaque = nullptr;
  ncclGdrCopy = reinterpret_cast<gdr_t>(0x1);
  ScopedHook map(g_ncclGdrCudaMapPointer,
                 [&data, &bar](void* ptr, size_t size, gdr_mh_t* mh, void** mapped, size_t* mappedSize,
                               gdr_info_t* info, uint32_t pinFlags) {
                   EXPECT_EQ(ptr, data.data());
                   EXPECT_EQ(size, data.size());
                   EXPECT_EQ(pinFlags, 0u);
                   mh->h = 17;
                   *mapped = bar.data();
                   *mappedSize = bar.size();
                   *info = gdr_info_t{};
                   info->va = reinterpret_cast<uint64_t>(data.data()) - 4;
                   return ncclSuccess;
                 });
  ScopedHook unmap(g_ncclGdrCudaUnmapPointer, [&bar](gdr_mh_t mh, void* map, size_t size) {
    EXPECT_EQ(mh.h, 17u);
    EXPECT_EQ(map, bar.data());
    EXPECT_EQ(size, bar.size());
    return ncclSuccess;
  });

  ASSERT_EQ(ncclRmaSocketProxyRegMrSym(&scene.comm, data.data(), data.size(), NCCL_PTR_CUDA, 0, &opaque),
            ncclSuccess);
  auto* handle = static_cast<ncclRmaSocketProxyMrHandle*>(opaque);
  ASSERT_NE(handle, nullptr);
  EXPECT_EQ(handle->gdr.mapped, 1);
  EXPECT_EQ(handle->gdr.mh.h, 17u);
  EXPECT_EQ(handle->gdr.map, bar.data());
  EXPECT_EQ(handle->gdr.barPtr, bar.data() + 4);
  EXPECT_EQ(handle->gdr.mapSize, bar.size());
  EXPECT_EQ(map.calls, 1);

  EXPECT_EQ(ncclRmaSocketProxyDeregMrSym(&scene.comm, handle), ncclSuccess);
  EXPECT_EQ(unmap.calls, 1);
}
#else
#endif  // !NCCL_RMA_SOCKET_HIP_DEVICE_COPY

TEST_F(RmaSocketMemMicrotest, DeregMrSym_InvalidOrUnknownHandleIsRejected) {
  Scene scene;
  ncclRmaSocketProxyMrHandle unknown{};

  EXPECT_EQ(ncclRmaSocketProxyDeregMrSym(nullptr, &unknown), ncclInvalidArgument);
  EXPECT_EQ(ncclRmaSocketProxyDeregMrSym(&scene.comm, nullptr), ncclInvalidArgument);
  EXPECT_EQ(ncclRmaSocketProxyDeregMrSym(&scene.comm, &unknown), ncclInvalidArgument);
}

TEST_F(RmaSocketMemMicrotest, RegMrSymDmaBuf_AlwaysReportsUnsupported) {
  EXPECT_EQ(ncclRmaSocketProxyRegMrSymDmaBuf(nullptr, nullptr, 0, NCCL_PTR_HOST, 0, -1, 0, nullptr),
            ncclInvalidUsage);
}

}  // namespace
