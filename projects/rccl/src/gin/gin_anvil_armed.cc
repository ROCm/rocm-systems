/*************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Host side of the experimental armed channels (nccl_device/gin/anvil_sdma/gin_anvil_sdma_armed.h).

#ifdef ENABLE_ROCSHMEM_GIN

#include "comm.h"
#include "debug.h"
#include "param.h"
#include "utils.h"
#include "gin/gin_anvil_armed_device.h"
#include "nccl_device/gin/anvil_sdma/gin_anvil_sdma_armed.h"

#include "sdma/anvil.hpp"
#include <hip/hip_runtime.h>
#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>

#include <algorithm>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <vector>

// A gfx1250 GPU time-slices every SDMA queue once it has more than about 12 (measured on MI450), and
// the GIN backend's own queues count too.
RCCL_PARAM(GinArmedMaxQueues, "GIN_ARMED_MAX_QUEUES", 8);

namespace {

struct ArmedChannelHost {
  int device = -1;
  int peer = -1;
  uint32_t engine = 0;
  std::unique_ptr<sdma_anvil::SdmaQueue> queue;
  ncclGinAnvilArmedChannel* dev = nullptr;  // device copy of the channel struct
  uint64_t* trigger = nullptr;              // coherent host memory
  uint64_t* postSeq = nullptr;
  uint64_t* sendSeq = nullptr;
  uint64_t* endWptr = nullptr;
  uint32_t depth = 0;
};

std::mutex armedMutex;
std::map<ncclGinAnvilArmedChannel*, ArmedChannelHost*> armedChannels;
std::map<int, int> armedQueuesByDevice;
// Armed queues per (device, engine), to spread channels: an engine has a few queue slots only.
std::map<std::pair<int, uint32_t>, int> armedQueuesByEngine;

bool isGfx1250(int dev) {
  hipDeviceProp_t prop{};
  if (hipGetDeviceProperties(&prop, dev) != hipSuccess) return false;
  return strncmp(prop.gcnArchName, "gfx1250", 7) == 0;
}

// The HSA agent of HIP device dev, matched on its PCI location (SdmaQueue needs it; AnvilLib keeps
// its own map private).
bool hsaAgentOf(int dev, hsa_agent_t* out) {
  hipDeviceProp_t prop{};
  if (hipGetDeviceProperties(&prop, dev) != hipSuccess) return false;
  struct Find {
    uint32_t bdf;
    uint32_t domain;
    hsa_agent_t agent;
    bool found;
  } f{(uint32_t)((prop.pciBusID << 8) | (prop.pciDeviceID << 3)), (uint32_t)prop.pciDomainID, {}, false};
  hsa_iterate_agents(
      [](hsa_agent_t agent, void* data) {
        auto* f = static_cast<Find*>(data);
        hsa_device_type_t type;
        if (hsa_agent_get_info(agent, HSA_AGENT_INFO_DEVICE, &type) != HSA_STATUS_SUCCESS || type != HSA_DEVICE_TYPE_GPU)
          return HSA_STATUS_SUCCESS;
        uint32_t bdf = 0, domain = 0;
        hsa_agent_get_info(agent, (hsa_agent_info_t)HSA_AMD_AGENT_INFO_BDFID, &bdf);
        hsa_agent_get_info(agent, (hsa_agent_info_t)HSA_AMD_AGENT_INFO_DOMAIN, &domain);
        if (!f->found && (bdf & ~7u) == f->bdf && domain == f->domain) {
          f->agent = agent;
          f->found = true;
        }
        return HSA_STATUS_SUCCESS;
      },
      &f);
  if (f.found) *out = f.agent;
  return f.found;
}

// This process's HIP ordinal of the GPU at busId, or -1.
int localDeviceOfBusId(int64_t busId) {
  char str[32];  // "dddd:bb:dd.f" plus room
  if (int64ToBusId(busId, str) != ncclSuccess) return -1;
  int dev = -1;
  return hipDeviceGetByPCIBusId(&dev, str) == hipSuccess ? dev : -1;
}

void freeChannel(ArmedChannelHost* c) {
  if (c->dev) (void)hipFree(c->dev);
  if (c->endWptr) (void)hipFree(c->endWptr);
  if (c->sendSeq) (void)hipFree(c->sendSeq);
  if (c->postSeq) (void)hipFree(c->postSeq);
  if (c->trigger) (void)hipHostFree(c->trigger);
  c->queue.reset();
  delete c;
}

}  // namespace

NCCL_API(ncclResult_t, ncclGinAnvilArmedChannelCreate, ncclComm_t comm, int peer, int depth,
         ncclGinAnvilArmedChannel_t* channel);
ncclResult_t ncclGinAnvilArmedChannelCreate(ncclComm_t comm, int peer, int depth,
                                            ncclGinAnvilArmedChannel_t* channel) {
  if (comm == nullptr || channel == nullptr || peer < 0 || peer >= comm->nRanks || depth < 0) {
    WARN("GIN armed: invalid argument (comm %p, peer %d, depth %d, channel %p)", comm, peer, depth, channel);
    return ncclInvalidArgument;
  }
  *channel = nullptr;
  const int myDev = comm->cudaDev;
  if (!isGfx1250(myDev)) {
    WARN("GIN armed: needs a gfx1250 GPU");
    return ncclInvalidUsage;
  }
  if (comm->peerInfo[peer].hostHash != comm->peerInfo[comm->rank].hostHash) {
    WARN("GIN armed: rank %d is on another host; armed channels reach peers on this host only", peer);
    return ncclInvalidUsage;
  }
  const int peerDev = localDeviceOfBusId(comm->peerInfo[peer].busId);
  if (peerDev < 0) {
    WARN("GIN armed: rank %d's GPU is not visible to this process", peer);
    return ncclInvalidUsage;
  }
  // The GIN Anvil SDMA backend made a queue to every peer it connected; the armed queue shares its engine.
  sdma_anvil::SdmaQueue* base = sdma_anvil::anvil.getSdmaQueue(myDev, peerDev, 0);
  if (base == nullptr) {
    WARN("GIN armed: no Anvil SDMA queue to rank %d; the GIN Anvil SDMA backend is not active on this communicator",
         peer);
    return ncclInvalidUsage;
  }
  hsa_agent_t agent;
  if (!hsaAgentOf(myDev, &agent)) {
    WARN("GIN armed: no HSA agent for HIP device %d", myDev);
    return ncclSystemError;
  }

  std::lock_guard<std::mutex> lock(armedMutex);
  const int maxQueues = (int)rcclParamGinArmedMaxQueues();
  if (armedQueuesByDevice[myDev] >= maxQueues) {
    WARN("GIN armed: GPU %d already has %d armed channels (RCCL_GIN_ARMED_MAX_QUEUES=%d)", myDev,
         armedQueuesByDevice[myDev], maxQueues);
    return ncclInvalidUsage;
  }

  int oldDev = 0;
  CUDACHECK(hipGetDevice(&oldDev));
  CUDACHECK(hipSetDevice(myDev));
  auto* c = new ArmedChannelHost{};
  c->device = myDev;
  c->peer = peer;
  c->depth = depth == 0 ? NCCL_GIN_ANVIL_ARMED_DEPTH_DEFAULT
                        : (uint32_t)std::min(depth, NCCL_GIN_ANVIL_ARMED_DEPTH_MAX);
  ncclResult_t ret = ncclSuccess;
  void* t = nullptr;
  ncclGinAnvilArmedChannel host{};
  {
    // Usable (even) engines, those with the fewest armed queues of this GPU first, the peer's own
    // engine first among equals. A parked queue does not slow its engine on gfx1250, but an engine
    // has only a few queue slots, so a full one (NO_MEMORY) is skipped.
    const uint32_t total = base->selection().numSdmaEnginesTotal;
    std::vector<uint32_t> engines;
    for (uint32_t i = 0; i < (total + 1) / 2; ++i) engines.push_back((base->engineId() + 2 * i) % (total ? total : 1));
    std::stable_sort(engines.begin(), engines.end(), [myDev](uint32_t a, uint32_t b) {
      return armedQueuesByEngine[{myDev, a}] < armedQueuesByEngine[{myDev, b}];
    });
    for (uint32_t e : engines) {
      sdma_anvil::EngineSelection sel = base->selection();
      sel.engineId = (int)e;
      sel.usedPreferred = false;
      c->queue = std::make_unique<sdma_anvil::SdmaQueue>(myDev, peerDev, agent, e, sel);
      if (c->queue->valid()) {
        c->engine = e;
        break;
      }
      c->queue.reset();
    }
  }
  if (!c->queue) {
    WARN("GIN armed: could not create an SDMA queue to rank %d on any engine", peer);
    ret = ncclSystemError;
    goto fail;
  }
  CUDACHECKGOTO(hipHostMalloc(&t, sizeof(uint64_t), hipHostMallocCoherent | hipHostMallocPortable | hipHostMallocMapped),
                ret, fail);
  c->trigger = static_cast<uint64_t*>(t);
  *c->trigger = 0;
  CUDACHECKGOTO(hipMalloc(&c->postSeq, sizeof(uint64_t)), ret, fail);
  CUDACHECKGOTO(hipMalloc(&c->sendSeq, sizeof(uint64_t)), ret, fail);
  CUDACHECKGOTO(hipMalloc(&c->endWptr, c->depth * sizeof(uint64_t)), ret, fail);
  CUDACHECKGOTO(hipMemset(c->postSeq, 0, sizeof(uint64_t)), ret, fail);
  CUDACHECKGOTO(hipMemset(c->sendSeq, 0, sizeof(uint64_t)), ret, fail);
  CUDACHECKGOTO(hipMemset(c->endWptr, 0, c->depth * sizeof(uint64_t)), ret, fail);

  host.magic = NCCL_GIN_ANVIL_ARMED_MAGIC;
  host.peer = peer;
  host.depth = c->depth;
  host.queue = c->queue->deviceHandle();
  host.trigger = c->trigger;  // unified addressing: the host pointer is the device-mapped one
  host.postSeq = c->postSeq;
  host.sendSeq = c->sendSeq;
  host.endWptr = c->endWptr;
  CUDACHECKGOTO(hipMalloc(&c->dev, sizeof(host)), ret, fail);
  CUDACHECKGOTO(hipMemcpy(c->dev, &host, sizeof(host), hipMemcpyHostToDevice), ret, fail);

  armedChannels[c->dev] = c;
  armedQueuesByDevice[myDev]++;
  armedQueuesByEngine[{myDev, c->engine}]++;
  *channel = c->dev;
  INFO(NCCL_INIT, "GIN armed: channel to rank %d (GPU %d -> %d) on SDMA engine %u, depth %u, %d of %d on this GPU",
       peer, myDev, peerDev, c->engine, c->depth, armedQueuesByDevice[myDev], maxQueues);
  (void)hipSetDevice(oldDev);
  return ncclSuccess;

fail:
  freeChannel(c);
  (void)hipSetDevice(oldDev);
  return ret;
}

NCCL_API(ncclResult_t, ncclGinAnvilArmedChannelDestroy, ncclComm_t comm, ncclGinAnvilArmedChannel_t channel);
ncclResult_t ncclGinAnvilArmedChannelDestroy(ncclComm_t comm, ncclGinAnvilArmedChannel_t channel) {
  (void)comm;
  ArmedChannelHost* c = nullptr;
  {
    std::lock_guard<std::mutex> lock(armedMutex);
    auto it = armedChannels.find(channel);
    if (it == armedChannels.end()) {
      WARN("GIN armed: %p is not an armed channel", channel);
      return ncclInvalidArgument;
    }
    c = it->second;
    armedChannels.erase(it);
    armedQueuesByDevice[c->device]--;
    armedQueuesByEngine[{c->device, c->engine}]--;
  }
  int oldDev = 0;
  CUDACHECK(hipGetDevice(&oldDev));
  CUDACHECK(hipSetDevice(c->device));
  // Release every posted put so the queue is not left parked, then wait (bounded, on the GPU: the
  // queue's read index is only reliably visible there) until the engine has consumed the last one.
  uint64_t posted = 0;
  ncclResult_t ret = ncclSuccess;
  if (hipMemcpy(&posted, c->postSeq, sizeof(posted), hipMemcpyDeviceToHost) == hipSuccess && posted != 0) {
    __atomic_store_n(c->trigger, posted, __ATOMIC_RELEASE);
    uint64_t end = 0;
    if (hipMemcpy(&end, c->endWptr + posted % c->depth, sizeof(end), hipMemcpyDeviceToHost) != hipSuccess ||
        gin_anvil::armed::waitQueueDrained(c->queue->deviceHandle(), end) != 1) {
      WARN("GIN armed: queue to rank %d did not drain; destroying it anyway", c->peer);
      ret = ncclSystemError;
    }
  }
  freeChannel(c);
  (void)hipSetDevice(oldDev);
  return ret;
}

#endif  // ENABLE_ROCSHMEM_GIN
