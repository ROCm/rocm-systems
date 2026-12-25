/*************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#ifdef ENABLE_ROCSHMEM_GIN

#include "gin/gin_anvil_sdma_factory.h"
#include "gin/gin_anvil_queue_plan.h"
#include "nccl_device/gin/anvil_sdma/gin_anvil_sdma_device_host_common.h"

#include "sdma/anvil.hpp"
#include <hip/hip_runtime.h>
#include <cstdlib>
#include <mutex>
#include <unordered_map>
#include <vector>
#include <cstring>
#include <algorithm>

#include "debug.h"

struct gin_anvil_sdma_opaque {
  int nRanks;
  int numChannels;
  int myRank;
  int myDeviceId;
  int sdmaChannelStride;
  sdma_anvil::SdmaQueueDeviceHandle** deviceHandles_d;
  uint64_t* sdmaDirty_d;
  int* splitSlots_d;
  uint64_t* splitPeers_d;
  int splitQueueCount;
  int splitSegments;
};

extern "C" int gin_anvil_sdma_probe(void) {
  int ndev = 0;
  if (hipGetDeviceCount(&ndev) != hipSuccess || ndev < 1) return 0;
  return sdma_anvil::initEndpoint() ? 1 : 0;
}

static int checkHip(hipError_t e, const char* what) {
  if (e != hipSuccess) {
    WARN("GIN anvil-sdma: %s: %s", what, hipGetErrorString(e));
    return -1;
  }
  return 0;
}

static int ginAnvilSpreadChannelsFromEnv() {
  const char* e = getenv("NCCL_GIN_ANVIL_SDMA_SPREAD_CHANNELS");
  if (!e || !e[0]) return 1;
  if (e[0] == '0' && e[1] == '\0') return 0;
  return atoi(e) != 0 ? 1 : 0;
}

// Names a GPU on another host, as reached from local GPU myDev, for Anvil's
// remote-peer queues. A queue is built on myDev's SDMA engines and is not shared
// between GPUs, so a process driving two local GPUs needs a key per local GPU.
static uint64_t ginAnvilRemotePeerKey(int myDev, const gin_anvil_sdma_peer_t& p) {
  return p.host_id ^ ((static_cast<uint64_t>(p.device_id) + 1) * 0x9E3779B97F4A7C15ull) ^
         ((static_cast<uint64_t>(myDev) + 1) * 0xBF58476D1CE4E5B9ull);
}

// Remote-GPU placements (ginAnvilPlanRemoteQueues) per local GPU. Like the queues they name, they
// outlive the communicator that made them.
static std::unordered_map<int, std::unordered_map<uint64_t, uint64_t>> remoteShareByDev;
// Serializes creates. Taken after the allgather, which needs every rank of this process to progress.
// Shared with gin_anvil_sdma_host_inc.cc: both mutate the same Anvil singleton.
std::mutex& gin_anvil_sdma_anvil_mutex() {
  static std::mutex m;
  return m;
}

extern "C" int gin_anvil_sdma_create(int nRanks, int myRank, int my_device_id, uint64_t my_host_id,
                                     int remote_hosts_ok,
                                     int (*allgather)(void* ctx, void* buf, size_t bytes_per_rank),
                                     void* allgather_ctx, int num_channels,
                                     gin_anvil_sdma_handle_t* out_handle, void** out_gpu_handles,
                                     uint64_t** out_sdma_dirty) {
  if (!out_handle || !out_gpu_handles || !out_sdma_dirty || !allgather || nRanks < 1 || myRank < 0 ||
      myRank >= nRanks)
    return -1;

  const int numChannels = std::max(1, std::min(8, num_channels));
  // markSdmaDirty drops a queue past the mask, and a flush would not wait for it.
  if (nRanks > NCCL_GIN_ANVIL_SDMA_DIRTY_BITS / numChannels) {
    WARN("GIN anvil-sdma: %d ranks x %d channels exceed the %d-bit dirty mask", nRanks, numChannels,
         NCCL_GIN_ANVIL_SDMA_DIRTY_BITS);
    return -1;
  }

  std::vector<gin_anvil_sdma_peer_t> peers(static_cast<size_t>(nRanks), gin_anvil_sdma_peer_t{-1, 0, 0});
  peers[static_cast<size_t>(myRank)] = gin_anvil_sdma_peer_t{my_device_id, 0, my_host_id};
  if (allgather(allgather_ctx, peers.data(), sizeof(gin_anvil_sdma_peer_t)) != 0) {
    WARN("GIN anvil-sdma: allgather(device ids) failed");
    return -1;
  }

  for (int i = 0; i < nRanks; ++i) {
    if (peers[static_cast<size_t>(i)].device_id < 0) {
      WARN("GIN anvil-sdma: invalid device id for rank %d", i);
      return -1;
    }
  }

  const int myDev = peers[static_cast<size_t>(myRank)].device_id;

  // Which peers are on another host, and the key of each (ginAnvilRemotePeerKey).
  std::vector<char> sameHost(static_cast<size_t>(nRanks), 1);
  std::vector<uint64_t> remoteKeys(static_cast<size_t>(nRanks), 0);
  int remotePeers = 0;
  for (int i = 0; i < nRanks; ++i) {
    const gin_anvil_sdma_peer_t& p = peers[static_cast<size_t>(i)];
    const bool remote = my_host_id != 0 && p.host_id != 0 && p.host_id != my_host_id;
    if (remote && !remote_hosts_ok) {
      WARN("GIN anvil-sdma: rank %d is on another host, outside this GPU's SDMA reach", i);
      return -1;
    }
    sameHost[static_cast<size_t>(i)] = remote ? 0 : 1;
    if (remote) remoteKeys[static_cast<size_t>(i)] = ginAnvilRemotePeerKey(myDev, p);
    remotePeers += remote ? 1 : 0;
  }

  std::lock_guard<std::mutex> createLock(gin_anvil_sdma_anvil_mutex());
  if (!sdma_anvil::initEndpoint()) {
    WARN("GIN anvil-sdma: Anvil SDMA init failed");
    return -1;
  }

  // Committed to remoteShareByDev only once this create succeeds.
  std::unordered_map<uint64_t, uint64_t> shareOf;
  if (remotePeers > 0) {
    std::vector<int> localDevs;
    std::vector<uint64_t> remoteGpus;
    for (int i = 0; i < nRanks; ++i) {
      if (sameHost[static_cast<size_t>(i)]) {
        const int dev = peers[static_cast<size_t>(i)].device_id;
        if (std::find(localDevs.begin(), localDevs.end(), dev) == localDevs.end()) localDevs.push_back(dev);
      } else if (std::find(remoteGpus.begin(), remoteGpus.end(), remoteKeys[static_cast<size_t>(i)]) ==
                 remoteGpus.end()) {
        remoteGpus.push_back(remoteKeys[static_cast<size_t>(i)]);
      }
    }
    shareOf = remoteShareByDev[myDev];
    for (auto it = shareOf.begin(); it != shareOf.end();) {
      it = sdma_anvil::anvil.getRemotePeerQueue(it->second, 0) != nullptr ? std::next(it) : shareOf.erase(it);
    }
    // Local queues an earlier create left to GPUs outside this communicator take engines too.
    int ndev = 0;
    if (hipGetDeviceCount(&ndev) != hipSuccess) ndev = 0;
    std::vector<int> heldLocal = localDevs;
    for (int dev = 0; dev < ndev; ++dev) {
      if (std::find(heldLocal.begin(), heldLocal.end(), dev) == heldLocal.end() &&
          sdma_anvil::anvil.getSdmaQueue(myDev, dev, 0) != nullptr)
        heldLocal.push_back(dev);
    }
    // Remote GPUs share queues only once there are more queues than this GPU has SDMA engines.
    const uint32_t engines = sdma_anvil::anvil.sdmaEngineCount();
    const int sets =
      ginAnvilPlanRemoteQueues(remoteGpus, static_cast<int>(heldLocal.size()), numChannels, engines, shareOf);
    for (int i = 0; i < nRanks; ++i) {
      uint64_t& key = remoteKeys[static_cast<size_t>(i)];
      if (!sameHost[static_cast<size_t>(i)]) key = shareOf.at(key);
    }
    INFO(NCCL_INIT,
         "GIN anvil-sdma: %d of %d peers are on other hosts: %zu remote GPUs on %d SDMA queue set(s), "
         "%zu local (%zu with queues held for other communicators), %u engines",
         remotePeers, nRanks, remoteGpus.size(), sets, localDevs.size(), heldLocal.size(), engines);
  }

  // Queues live in the process-global singleton, so a failed create has to give back the ones it
  // took or they keep charging the budget. It must give back no more than that either: each
  // communicator gets its own ginState and the loop below deliberately reuses queues a previous
  // create left behind, whose device handles are already published to the GPU.
  std::vector<int> connectedDevs;
  std::vector<uint64_t> connectedRemotes;
  auto abandon = [&connectedDevs, &connectedRemotes]() {
    for (int dev : connectedDevs) sdma_anvil::anvil.disconnectDevice(dev);
    for (uint64_t key : connectedRemotes) sdma_anvil::anvil.disconnectRemotePeer(key);
    return -1;
  };

  try {
    for (int local_pe = 0; local_pe < nRanks; ++local_pe) {
      if (!sameHost[static_cast<size_t>(local_pe)]) {
        const uint64_t key = remoteKeys[static_cast<size_t>(local_pe)];
        if (sdma_anvil::anvil.getRemotePeerQueue(key, 0) != nullptr) continue;
        if (!sdma_anvil::anvil.connectRemotePeer(myDev, key, numChannels)) {
          WARN("GIN anvil-sdma: connect(%d -> rank %d on another host) failed", myDev, local_pe);
          return abandon();
        }
        connectedRemotes.push_back(key);
        continue;
      }
      const int remoteDev = peers[static_cast<size_t>(local_pe)].device_id;
      if (sdma_anvil::anvil.getSdmaQueue(myDev, remoteDev, 0) != nullptr) continue;
      if (myDev != remoteDev) sdma_anvil::EnablePeerAccess(myDev, remoteDev);
      if (!sdma_anvil::anvil.connect(myDev, remoteDev, numChannels)) {
        WARN("GIN anvil-sdma: connect(%d -> %d) failed", myDev, remoteDev);
        return abandon();
      }
      connectedDevs.push_back(remoteDev);
    }
  } catch (const std::exception& e) {
    WARN("GIN anvil-sdma: SDMA connect failed: %s", e.what());
    return abandon();
  }

  const int total = nRanks * numChannels;
  std::vector<sdma_anvil::SdmaQueueDeviceHandle*> host_handles(
      static_cast<size_t>(total), nullptr);
  int validHandles = 0;
  for (int local_pe = 0; local_pe < nRanks; ++local_pe) {
    const bool local = sameHost[static_cast<size_t>(local_pe)];
    const int remoteDev = peers[static_cast<size_t>(local_pe)].device_id;
    for (int c = 0; c < numChannels; ++c) {
      sdma_anvil::SdmaQueue* q =
          local ? sdma_anvil::anvil.getSdmaQueue(myDev, remoteDev, c)
                : sdma_anvil::anvil.getRemotePeerQueue(remoteKeys[static_cast<size_t>(local_pe)], c);
      auto* h = q ? q->deviceHandle() : nullptr;
      host_handles[static_cast<size_t>(local_pe * numChannels + c)] = h;
      if (h != nullptr) validHandles++;
    }
  }
  if (validHandles == 0) {
    WARN("GIN anvil-sdma: no SDMA queue handles for device %d", myDev);
    return abandon();
  }

  sdma_anvil::SdmaQueueDeviceHandle** dev_row = nullptr;
  if (checkHip(hipMalloc(&dev_row, static_cast<size_t>(total) * sizeof(void*)), "hipMalloc handles") != 0)
    return abandon();
  if (checkHip(hipMemcpy(dev_row, host_handles.data(), static_cast<size_t>(total) * sizeof(void*),
                         hipMemcpyHostToDevice),
               "hipMemcpy handles") != 0) {
    checkHip(hipFree(dev_row), "hipFree handles (cleanup)");
    return abandon();
  }

  constexpr size_t maskBytes = NCCL_GIN_ANVIL_SDMA_DIRTY_WORDS * sizeof(uint64_t);
  uint64_t* dirty = nullptr;
  if (checkHip(hipExtMallocWithFlags((void**)&dirty, maskBytes, hipDeviceMallocFinegrained),
               "hipExtMallocWithFlags sdmaDirty") != 0) {
    checkHip(hipFree(dev_row), "hipFree handles (cleanup)");
    return abandon();
  }
  if (checkHip(hipMemset(dirty, 0, maskBytes), "hipMemset sdmaDirty") != 0) {
    checkHip(hipFree(dev_row), "hipFree handles (cleanup)");
    checkHip(hipFree(dirty), "hipFree dirty (cleanup)");
    return abandon();
  }

  std::vector<int> splitSlots;
  const int splitSegments = ginAnvilPlanSplitPut(std::vector<const void*>(host_handles.begin(), host_handles.end()),
                                                 nRanks, numChannels, NCCL_GIN_ANVIL_SDMA_DIRTY_BITS, splitSlots);
  int* splitSlots_d = nullptr;
  uint64_t* splitPeers_d = nullptr;
  if (splitSegments > 1) {
    const size_t slotBytes = splitSlots.size() * sizeof(int);
    if (checkHip(hipMalloc(&splitSlots_d, slotBytes), "hipMalloc split slots") != 0 ||
        checkHip(hipMemcpy(splitSlots_d, splitSlots.data(), slotBytes, hipMemcpyHostToDevice),
                 "hipMemcpy split slots") != 0 ||
        checkHip(hipExtMallocWithFlags((void**)&splitPeers_d, maskBytes, hipDeviceMallocFinegrained),
                 "hipExtMallocWithFlags split peers") != 0 ||
        checkHip(hipMemset(splitPeers_d, 0, maskBytes), "hipMemset split peers") != 0) {
      if (splitPeers_d) checkHip(hipFree(splitPeers_d), "hipFree split peers (cleanup)");
      if (splitSlots_d) checkHip(hipFree(splitSlots_d), "hipFree split slots (cleanup)");
      checkHip(hipFree(dev_row), "hipFree handles (cleanup)");
      checkHip(hipFree(dirty), "hipFree dirty (cleanup)");
      return abandon();
    }
    INFO(NCCL_INIT, "GIN anvil-sdma: %d ranks share %zu SDMA queues; large puts split over %d of them", nRanks,
         splitSlots.size(), splitSegments);
  }

  auto* impl = new gin_anvil_sdma_opaque{};
  impl->nRanks = nRanks;
  impl->numChannels = numChannels;
  impl->myRank = myRank;
  impl->myDeviceId = myDev;
  impl->sdmaChannelStride = ginAnvilSpreadChannelsFromEnv();
  impl->deviceHandles_d = dev_row;
  impl->sdmaDirty_d = dirty;
  impl->splitSlots_d = splitSlots_d;
  impl->splitPeers_d = splitPeers_d;
  impl->splitQueueCount = static_cast<int>(splitSlots.size());
  impl->splitSegments = splitSegments;

  if (remotePeers > 0) remoteShareByDev[myDev] = std::move(shareOf);

  *out_handle = impl;
  *out_gpu_handles = dev_row;
  *out_sdma_dirty = dirty;
  return 0;
}

extern "C" void gin_anvil_sdma_destroy(gin_anvil_sdma_handle_t handle) {
  if (!handle) return;
  auto* impl = handle;
  if (impl->deviceHandles_d) checkHip(hipFree(impl->deviceHandles_d), "hipFree handles (destroy)");
  if (impl->sdmaDirty_d) checkHip(hipFree(impl->sdmaDirty_d), "hipFree dirty (destroy)");
  if (impl->splitSlots_d) checkHip(hipFree(impl->splitSlots_d), "hipFree split slots (destroy)");
  if (impl->splitPeers_d) checkHip(hipFree(impl->splitPeers_d), "hipFree split peers (destroy)");
  delete impl;
}

extern "C" int gin_anvil_sdma_get_n_ranks(gin_anvil_sdma_handle_t handle) {
  return handle ? handle->nRanks : 0;
}

extern "C" int gin_anvil_sdma_get_num_channels(gin_anvil_sdma_handle_t handle) {
  return handle ? handle->numChannels : 0;
}

extern "C" int gin_anvil_sdma_get_channel_stride(gin_anvil_sdma_handle_t handle) {
  return handle ? handle->sdmaChannelStride : 0;
}

extern "C" int gin_anvil_sdma_get_split_plan(gin_anvil_sdma_handle_t handle, const int** out_slots,
                                             int* out_queue_count) {
  const bool split = handle && handle->splitSegments > 1;
  if (out_slots) *out_slots = split ? handle->splitSlots_d : nullptr;
  if (out_queue_count) *out_queue_count = split ? handle->splitQueueCount : 0;
  return split ? handle->splitSegments : 1;
}

extern "C" uint64_t* gin_anvil_sdma_get_split_peers(gin_anvil_sdma_handle_t handle) {
  return handle && handle->splitSegments > 1 ? handle->splitPeers_d : nullptr;
}

#endif // ENABLE_ROCSHMEM_GIN
