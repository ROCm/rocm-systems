/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * Host-only fixture builders shared by src/transport/rma_socket*.cc tests.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#ifndef RCCL_TEST_HOST_TRANSPORT_RMA_SOCKET_TEST_H_
#define RCCL_TEST_HOST_TRANSPORT_RMA_SOCKET_TEST_H_

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#include "ScopedHook.h"
#include "fakes/hip_fakes.h"
#include "transport/rma_socket.h"

namespace rma_socket_test {

constexpr int kRanks = 2;
constexpr int kQueueCapacity = 4;

struct Scene {
  explicit Scene(int nranks = kRanks, int nContexts = 1, int queueCapacity = kQueueCapacity)
      : senders(nranks),
        receivers(nranks),
        taskStorage(nranks),
        contexts(nContexts),
        requestStorage(nContexts) {
    comm.rank = 0;
    comm.nranks = nranks;
    comm.peerSender = senders.data();
    comm.peerReceiver = receivers.data();
    comm.nContexts = nContexts;
    comm.lastError = ncclSuccess;

    for (int peer = 0; peer < nranks; ++peer) {
      taskStorage[peer].resize(queueCapacity);
      senders[peer].tasks = taskStorage[peer].data();
      senders[peer].capacity = queueCapacity;
      senders[peer].lastCompletedRequestGlobalId = UINT64_MAX;
      receivers[peer].lastCompletedRequestGlobalId = UINT64_MAX;
    }

    const int requestCount = NCCL_RMA_SOCKET_MAX_REQUESTS_PER_PEER * nranks;
    for (int c = 0; c < nContexts; ++c) {
      requestStorage[c].resize(requestCount);
      contexts[c].collComm = &comm;
      contexts[c].nContexts = nContexts;
      contexts[c].requests = requestStorage[c].data();
      contexts[c].requestCount = requestCount;
    }
  }

  static ncclRmaSocketProxyMrHandle MakeMr(void* data, size_t size, int type, uint64_t id) {
    ncclRmaSocketProxyMrHandle handle{};
    handle.data = data;
    handle.size = size;
    handle.type = type;
    handle.mrId = id;
    return handle;
  }

  // `mh` is the GDRCopy handle the copy hooks should receive for this MR.
  static ncclRmaSocketProxyMrHandle MakeGdrMappedMr(void* data, size_t size, void* barPtr, gdr_mh_t mh,
                                                    uint64_t id = 0) {
    ncclRmaSocketProxyMrHandle handle = MakeMr(data, size, NCCL_PTR_CUDA, id);
    handle.gdr.mapped = 1;
    handle.gdr.barPtr = barPtr;
    handle.gdr.mh = mh;
    return handle;
  }

  // A device MR as the HIP build sees it: there is no GDRCopy mapping, so `gdr` stays empty.
  static ncclRmaSocketProxyMrHandle MakeDeviceMr(void* data, size_t size, uint64_t id = 0) {
    return MakeMr(data, size, NCCL_PTR_CUDA, id);
  }

  void LinkMrs(std::vector<ncclRmaSocketProxyMrHandle>& handles) {
    for (size_t i = 0; i < handles.size(); ++i) {
      handles[i].next = i + 1 < handles.size() ? &handles[i + 1] : nullptr;
    }
    comm.mrHead = handles.empty() ? nullptr : &handles[0];
  }

  ncclRmaSocketProxyCollComm comm{};
  std::vector<ncclRmaSocketProxyPeerSender> senders;
  std::vector<ncclRmaSocketProxyPeerReceiver> receivers;
  std::vector<std::vector<ncclRmaSocketProxySendTask>> taskStorage;
  std::vector<ncclRmaSocketProxyCtx> contexts;
  std::vector<std::vector<ncclRmaSocketProxyRequest>> requestStorage;
};

#if NCCL_RMA_SOCKET_HIP_DEVICE_COPY
// Drives ncclCudaMemcpy() (the HIP device<->host copy used by rma_socket_mem.cc) on host memory: stream creation and
// synchronization succeed, and hipMemcpyAsync performs a real memcpy and is recorded in g_hipMemcpyAsyncArgs.
// Set `copyResult` to make copies fail with that status (the bytes are then left untouched); the first
// `successfulCopies` copies still succeed, so a read-modify-write can be made to fail on its write.
class ScopedHipDeviceCopy {
 public:
  ScopedHipDeviceCopy()
      : memcpyAsync_(g_hipMemcpyAsync,
                     [this](void* dst, const void* src, size_t bytes, hipMemcpyKind, hipStream_t) {
                       const int index = issued_++;
                       if (copyResult != hipSuccess && index >= successfulCopies) return copyResult;
                       std::memcpy(dst, src, bytes);
                       return hipSuccess;
                     }),
        sync_(g_hipStreamSynchronize, [](hipStream_t) { return hipSuccess; }) {
    g_hipAsyncOpsResult = hipSuccess;
    g_hipStreamCreateResult = hipSuccess;
    g_hipMemcpyAsyncCalls = 0;
    g_hipMemcpyAsyncArgs.clear();
  }

  int copies() const { return memcpyAsync_.calls; }

  hipError_t copyResult = hipSuccess;
  int successfulCopies = 0;

 private:
  int issued_ = 0;
  ScopedHook<hipError_t(void*, const void*, size_t, hipMemcpyKind, hipStream_t)> memcpyAsync_;
  ScopedHook<hipError_t(hipStream_t)> sync_;
};
#endif

}  // namespace rma_socket_test

#endif  // RCCL_TEST_HOST_TRANSPORT_RMA_SOCKET_TEST_H_
