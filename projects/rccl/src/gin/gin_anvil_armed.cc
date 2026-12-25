/*************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Host side of the experimental armed channels (nccl_device/gin/anvil_sdma/gin_anvil_sdma_armed.h).

#ifdef ENABLE_ROCSHMEM_GIN

#include "archinfo.h"
#include "comm.h"
#include "debug.h"
#include "param.h"
#include "utils.h"
#include "gin/gin_anvil_armed_device.h"
#include "gin/gin_anvil_sdma_factory.h"
#include "nccl_device/gin/anvil_sdma/gin_anvil_sdma_armed.h"

#include "sdma/anvil.hpp"
#include <hip/hip_runtime.h>
#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <vector>

// Most SDMA queues this process may hold on the GPU, the GIN backend's included: past about 12 the GPU
// time-slices them all (see the note in gin_anvil_sdma_armed.h). Checked when an armed channel is created.
RCCL_PARAM(GinArmedMaxQueues, "GIN_ARMED_MAX_QUEUES", 12);

namespace {

struct ArmedChannelHost {
  int device = -1;
  int peer = -1;
  uint32_t engine = 0;
  std::unique_ptr<sdma_anvil::SdmaQueue> queue;
  ncclGinAnvilArmedChannel* dev = nullptr;  // device copy of the channel struct
  uint64_t* trigger = nullptr;              // coherent host memory
  uint64_t* endWptr = nullptr;
  uint32_t depth = 0;
  bool grouped = false;                     // a group member: the group owns the trigger
};

struct ArmedGroupHost {
  int device = -1;
  std::vector<ArmedChannelHost*> members;
  uint64_t* trigger = nullptr;              // coherent host memory, shared by the members
  ncclGinAnvilArmedGroup* dev = nullptr;    // device copy of the group struct
};

std::mutex armedMutex;
std::map<ncclGinAnvilArmedChannel*, ArmedChannelHost*> armedChannels;
std::map<int, int> armedQueuesByDevice;
// Armed queues per (device, engine), to spread channels: an engine has a few queue slots only.
std::map<std::pair<int, uint32_t>, int> armedQueuesByEngine;
std::map<ncclGinAnvilArmedGroup*, ArmedGroupHost*> armedGroups;

// SDMA queues this process holds on GPU dev: the GIN backend's and the armed channels'. A process may
// drive several GPUs, so only dev's own backend queues count. Call with ginAnvilSdmaQueueMapMutex() and
// then armedMutex held.
int queuesOnDevice(int dev) { return (int)sdma_anvil::anvil.queuesUsedOn(dev) + armedQueuesByDevice[dev]; }

// The HSA agent of HIP device dev, matched on its full PCI address, function included: on a
// partitioned gfx1250 (DPX/CPX) each partition is one function of the device. AnvilLib maps devices
// the same way but keeps its map private, and SdmaQueue needs the agent.
bool hsaAgentOf(int dev, hsa_agent_t* out) {
  char busId[32];
  unsigned domain = 0, bus = 0, device = 0, function = 0;
  if (hipDeviceGetPCIBusId(busId, sizeof(busId), dev) != hipSuccess ||
      sscanf(busId, "%x:%x:%x.%x", &domain, &bus, &device, &function) != 4) {
    return false;
  }
  struct Find {
    uint32_t bdf;
    uint32_t domain;
    hsa_agent_t agent;
    bool found;
  } f{(bus << 8) | (device << 3) | function, domain, {}, false};
  hsa_iterate_agents(
      [](hsa_agent_t agent, void* data) {
        auto* f = static_cast<Find*>(data);
        hsa_device_type_t type;
        if (hsa_agent_get_info(agent, HSA_AGENT_INFO_DEVICE, &type) != HSA_STATUS_SUCCESS ||
            type != HSA_DEVICE_TYPE_GPU) {
          return HSA_STATUS_SUCCESS;
        }
        uint32_t bdf = 0, domain = 0;
        hsa_agent_get_info(agent, (hsa_agent_info_t)HSA_AMD_AGENT_INFO_BDFID, &bdf);
        hsa_agent_get_info(agent, (hsa_agent_info_t)HSA_AMD_AGENT_INFO_DOMAIN, &domain);
        if (!f->found && bdf == f->bdf && domain == f->domain) {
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

// The queue goes first: destroying it stops the engine, which may still be waiting on the trigger word
// (a queue that did not drain) when that word is freed.
void freeChannel(ArmedChannelHost* c) {
  c->queue.reset();
  if (c->dev) (void)hipFree(c->dev);
  if (c->endWptr) (void)hipFree(c->endWptr);
  if (c->trigger && !c->grouped) (void)hipHostFree(c->trigger);
  delete c;
}

uint64_t* allocTrigger() {
  void* t = nullptr;
  if (hipHostMalloc(&t, sizeof(uint64_t), hipHostMallocCoherent | hipHostMallocPortable | hipHostMallocMapped) !=
      hipSuccess) {
    return nullptr;
  }
  *static_cast<uint64_t*>(t) = 0;
  return static_cast<uint64_t*>(t);
}

// True when Anvil SDMA is one of comm's active GIN backends. On a communicator that spans hosts, that
// means every rank agreed on an MI450 fabric pod: ncclGinSetDefaultBackend removes Anvil SDMA otherwise.
bool anvilActive(ncclComm_t comm) {
  for (int i = 0; i < comm->ginState.numActiveBackends; ++i) {
    if (comm->ginState.backends[i].ginType == NCCL_GIN_TYPE_ANVIL_SDMA) return true;
  }
  return false;
}

// Checks shared by single channels and group members. Returns ncclSuccess with the peer's HIP device.
// A peer on another host is reachable only in a fabric pod, where its windows and signals are
// fabric-mapped; *remote is then set and *peerDev is this GPU, since the queue's destination is a
// fabric address rather than a GPU on this host (as for AnvilLib::connectRemotePeer).
ncclResult_t checkPeer(ncclComm_t comm, int peer, int* peerDev, bool* remote) {
  *remote = comm->peerInfo[peer].hostHash != comm->peerInfo[comm->rank].hostHash;
  if (*remote) {
    if (!anvilActive(comm)) {
      WARN("GIN armed: rank %d is on another host, and the GIN Anvil SDMA backend does not span hosts on this "
           "communicator; armed channels reach other hosts only in a fabric pod (RCCL_GIN_ANVIL_FABRIC_POD=1 and "
           "RCCL_GIN_ANVIL_FABRIC_MEM=1 on every rank)",
           peer);
      return ncclInvalidUsage;
    }
    *peerDev = comm->cudaDev;
    return ncclSuccess;
  }
  // AnvilLib's queues are per process: another communicator's queue to this peer does not make the
  // backend active here, and the device functions refuse every post on a communicator without it.
  if (!anvilActive(comm)) {
    WARN("GIN armed: the GIN Anvil SDMA backend is not active on this communicator (peer rank %d)", peer);
    return ncclInvalidUsage;
  }
  *peerDev = localDeviceOfBusId(comm->peerInfo[peer].busId);
  if (*peerDev < 0) {
    WARN("GIN armed: rank %d's GPU is not visible to this process", peer);
    return ncclInvalidUsage;
  }
  return ncclSuccess;
}

// Creates and registers a channel to `peer`. With `sharedTrigger`, the channel is a group member that
// waits on that word (owned by the group); otherwise it gets a trigger of its own.
ncclResult_t createChannel(ncclComm_t comm, int peer, int depth, uint64_t* sharedTrigger, ArmedChannelHost** out) {
  *out = nullptr;
  const int myDev = comm->cudaDev;
  int peerDev = -1;
  bool remote = false;
  NCCLCHECK(checkPeer(comm, peer, &peerDev, &remote));
  // AnvilLib's queue maps change under the factory's lock, so hold it while reading them (queue lookup,
  // engine choice, the queue count). Lock order: the factory's, then armedMutex.
  std::lock_guard<std::mutex> anvilLock(ginAnvilSdmaQueueMapMutex());
  // The GIN Anvil SDMA backend made a queue to every GPU of the communicator on this host, this one
  // included; the armed queue starts from that queue's engine (this GPU's own for a peer on another host).
  sdma_anvil::SdmaQueue* base = sdma_anvil::anvil.getSdmaQueue(myDev, peerDev, 0);
  if (base == nullptr) {
    WARN("GIN armed: no Anvil SDMA queue to rank %d; create a device communicator that uses GIN first", peer);
    return ncclInvalidUsage;
  }
  hsa_agent_t agent;
  if (!hsaAgentOf(myDev, &agent)) {
    WARN("GIN armed: no HSA agent for HIP device %d", myDev);
    return ncclSystemError;
  }

  std::lock_guard<std::mutex> lock(armedMutex);
  const int maxQueues = (int)rcclParamGinArmedMaxQueues();
  if (queuesOnDevice(myDev) >= maxQueues) {
    WARN("GIN armed: GPU %d already has %d SDMA queues, %d of them armed (RCCL_GIN_ARMED_MAX_QUEUES=%d)", myDev,
         queuesOnDevice(myDev), armedQueuesByDevice[myDev], maxQueues);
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
  c->grouped = sharedTrigger != nullptr;
  ncclResult_t ret = ncclSuccess;
  ncclGinAnvilArmedChannel host{};
  {
    // Usable (even) engines, those with the fewest armed queues of this GPU first, the peer's own
    // engine first among equals. A parked queue does not slow its engine on gfx1250, but an engine
    // has only a few queue slots, so a full one (NO_MEMORY) is skipped.
    const uint32_t total = base->selection().numSdmaEnginesTotal;
    std::vector<uint32_t> engines;
    for (uint32_t i = 0; i < (total + 1) / 2; ++i) {
      engines.push_back((base->engineId() + 2 * i) % (total ? total : 1));
    }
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
  c->trigger = c->grouped ? sharedTrigger : allocTrigger();
  if (c->trigger == nullptr) {
    WARN("GIN armed: could not allocate the trigger word");
    ret = ncclSystemError;
    goto fail;
  }
  CUDACHECKGOTO(hipMalloc(&c->endWptr, c->depth * sizeof(uint64_t)), ret, fail);
  CUDACHECKGOTO(hipMemset(c->endWptr, 0, c->depth * sizeof(uint64_t)), ret, fail);

  host.magic = NCCL_GIN_ANVIL_ARMED_MAGIC;
  host.peer = peer;
  host.depth = c->depth;
  host.flags = c->grouped ? NCCL_GIN_ANVIL_ARMED_FLAG_GROUPED : 0;
  host.queue = c->queue->deviceHandle();
  host.trigger = c->trigger;  // unified addressing: the host pointer is the device-mapped one
  host.endWptr = c->endWptr;  // the counters start at 0, as `host` does
  CUDACHECKGOTO(hipMalloc(&c->dev, sizeof(host)), ret, fail);
  CUDACHECKGOTO(hipMemcpy(c->dev, &host, sizeof(host), hipMemcpyHostToDevice), ret, fail);

  armedChannels[c->dev] = c;
  armedQueuesByDevice[myDev]++;
  armedQueuesByEngine[{myDev, c->engine}]++;
  *out = c;
  INFO(NCCL_INIT, "GIN armed: %schannel to rank %d (GPU %d -> %s%d) on SDMA engine %u, depth %u, %d SDMA queues of %d "
       "on this GPU", c->grouped ? "group " : "", peer, myDev, remote ? "another host over the fabric, queue on GPU " : "",
       peerDev, c->engine, c->depth, queuesOnDevice(myDev), maxQueues);
  (void)hipSetDevice(oldDev);
  return ncclSuccess;

fail:
  freeChannel(c);
  (void)hipSetDevice(oldDev);
  return ret;
}

// Forgets a channel (map and queue counts); the caller drains and frees it.
void unregisterChannel(ArmedChannelHost* c) {
  std::lock_guard<std::mutex> lock(armedMutex);
  armedChannels.erase(c->dev);
  armedQueuesByDevice[c->device]--;
  armedQueuesByEngine[{c->device, c->engine}]--;
}

// The channel's last posted sequence number (0 if none).
ncclResult_t postedOf(ArmedChannelHost* c, uint64_t* posted) {
  *posted = 0;
  if (hipMemcpy(posted, &c->dev->postSeq, sizeof(*posted), hipMemcpyDeviceToHost) != hipSuccess) {
    WARN("GIN armed: could not read what the channel to rank %d has posted; destroying it without releasing its puts",
         c->peer);
    return ncclUnhandledCudaError;
  }
  return ncclSuccess;
}

// Waits (on the GPU: the queue's read index is only reliably visible there) until the engine has
// consumed put `posted`, which must already be released; gives up once the queue stops making progress.
ncclResult_t waitDrained(ArmedChannelHost* c, uint64_t posted) {
  if (posted == 0) return ncclSuccess;
  uint64_t end = 0;
  if (hipMemcpy(&end, c->endWptr + posted % c->depth, sizeof(end), hipMemcpyDeviceToHost) != hipSuccess ||
      gin_anvil::armed::waitQueueDrained(c->queue->deviceHandle(), end) != 1) {
    WARN("GIN armed: queue to rank %d did not drain; destroying it anyway", c->peer);
    return ncclSystemError;
  }
  return ncclSuccess;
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
  if (!IsArchMatch(comm->archName, "gfx1250")) {
    WARN("GIN armed: needs a gfx1250 GPU");
    return ncclInvalidUsage;
  }
  ArmedChannelHost* c = nullptr;
  NCCLCHECK(createChannel(comm, peer, depth, /*sharedTrigger=*/nullptr, &c));
  *channel = c->dev;
  return ncclSuccess;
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
    if (it->second->grouped) {
      WARN("GIN armed: channel %p belongs to a group; destroy the group instead", channel);
      return ncclInvalidUsage;
    }
    c = it->second;
  }
  int oldDev = 0;
  CUDACHECK(hipGetDevice(&oldDev));
  CUDACHECK(hipSetDevice(c->device));
  // Only now: had the device switch failed, the channel would stay registered and could be destroyed again.
  unregisterChannel(c);
  // Release every posted put so the queue is not left parked, then wait until it has drained.
  uint64_t posted = 0;
  ncclResult_t ret = postedOf(c, &posted);
  if (ret == ncclSuccess) {
    if (posted != 0) __atomic_store_n(c->trigger, posted, __ATOMIC_RELEASE);
    ret = waitDrained(c, posted);
  }
  freeChannel(c);
  (void)hipSetDevice(oldDev);
  return ret;
}

NCCL_API(ncclResult_t, ncclGinAnvilArmedGroupCreate, ncclComm_t comm, int nPeers, const int* peers, int depth,
         ncclGinAnvilArmedGroup_t* group);
ncclResult_t ncclGinAnvilArmedGroupCreate(ncclComm_t comm, int nPeers, const int* peers, int depth,
                                          ncclGinAnvilArmedGroup_t* group) {
  if (comm == nullptr || group == nullptr || peers == nullptr || nPeers < 1 ||
      nPeers > NCCL_GIN_ANVIL_ARMED_GROUP_MAX || depth < 0) {
    WARN("GIN armed: invalid group argument (comm %p, nPeers %d, peers %p, depth %d, group %p)", comm, nPeers, peers,
         depth, group);
    return ncclInvalidArgument;
  }
  *group = nullptr;
  for (int i = 0; i < nPeers; ++i) {
    bool bad = peers[i] < 0 || peers[i] >= comm->nRanks || peers[i] == comm->rank;
    for (int k = 0; k < i; ++k) {
      bad |= peers[k] == peers[i];
    }
    if (bad) {
      WARN("GIN armed: group peer %d (rank %d) is out of range, this rank, or repeated", i, peers[i]);
      return ncclInvalidArgument;
    }
  }
  if (!IsArchMatch(comm->archName, "gfx1250")) {
    WARN("GIN armed: needs a gfx1250 GPU");
    return ncclInvalidUsage;
  }
  {
    std::lock_guard<std::mutex> anvilLock(ginAnvilSdmaQueueMapMutex());
    std::lock_guard<std::mutex> lock(armedMutex);
    const int maxQueues = (int)rcclParamGinArmedMaxQueues();
    if (queuesOnDevice(comm->cudaDev) + nPeers > maxQueues) {
      WARN("GIN armed: a group of %d would exceed RCCL_GIN_ARMED_MAX_QUEUES=%d on GPU %d (%d SDMA queues in use)",
           nPeers, maxQueues, comm->cudaDev, queuesOnDevice(comm->cudaDev));
      return ncclInvalidUsage;
    }
  }

  int oldDev = 0;
  CUDACHECK(hipGetDevice(&oldDev));
  CUDACHECK(hipSetDevice(comm->cudaDev));
  auto* g = new ArmedGroupHost{};
  g->device = comm->cudaDev;
  ncclResult_t ret = ncclSuccess;
  ncclGinAnvilArmedGroup host{};
  g->trigger = allocTrigger();
  if (g->trigger == nullptr) {
    WARN("GIN armed: could not allocate the group trigger word");
    ret = ncclSystemError;
    goto fail;
  }
  for (int i = 0; i < nPeers; ++i) {
    ArmedChannelHost* c = nullptr;
    NCCLCHECKGOTO(createChannel(comm, peers[i], depth, g->trigger, &c), ret, fail);
    g->members.push_back(c);
  }
  host.magic = NCCL_GIN_ANVIL_ARMED_GROUP_MAGIC;
  host.n = nPeers;
  host.trigger = g->trigger;
  for (int i = 0; i < nPeers; ++i) {
    host.chans[i] = g->members[i]->dev;
  }
  CUDACHECKGOTO(hipMalloc(&g->dev, sizeof(host)), ret, fail);
  CUDACHECKGOTO(hipMemcpy(g->dev, &host, sizeof(host), hipMemcpyHostToDevice), ret, fail);
  {
    std::lock_guard<std::mutex> lock(armedMutex);
    armedGroups[g->dev] = g;
  }
  *group = g->dev;
  (void)hipSetDevice(oldDev);
  return ncclSuccess;

fail:
  // Nothing has been posted on the members yet.
  for (ArmedChannelHost* c : g->members) {
    unregisterChannel(c);
    freeChannel(c);
  }
  if (g->dev) (void)hipFree(g->dev);
  if (g->trigger) (void)hipHostFree(g->trigger);
  delete g;
  (void)hipSetDevice(oldDev);
  return ret;
}

NCCL_API(ncclResult_t, ncclGinAnvilArmedGroupDestroy, ncclComm_t comm, ncclGinAnvilArmedGroup_t group);
ncclResult_t ncclGinAnvilArmedGroupDestroy(ncclComm_t comm, ncclGinAnvilArmedGroup_t group) {
  (void)comm;
  ArmedGroupHost* g = nullptr;
  {
    std::lock_guard<std::mutex> lock(armedMutex);
    auto it = armedGroups.find(group);
    if (it == armedGroups.end()) {
      WARN("GIN armed: %p is not an armed group", group);
      return ncclInvalidArgument;
    }
    g = it->second;
  }
  int oldDev = 0;
  CUDACHECK(hipGetDevice(&oldDev));
  CUDACHECK(hipSetDevice(g->device));
  // As in ncclGinAnvilArmedChannelDestroy: a failed device switch leaves the group registered.
  {
    std::lock_guard<std::mutex> lock(armedMutex);
    armedGroups.erase(group);
  }
  // One store releases every member's posted puts: raise the shared trigger to the highest one. A member
  // whose count cannot be read is not waited for, and the failure is returned.
  ncclResult_t ret = ncclSuccess;
  std::vector<uint64_t> posted(g->members.size(), 0);
  std::vector<bool> known(g->members.size(), false);
  uint64_t highest = 0;
  for (size_t i = 0; i < g->members.size(); ++i) {
    const ncclResult_t res = postedOf(g->members[i], &posted[i]);
    if (res != ncclSuccess) {
      ret = res;
      continue;
    }
    known[i] = true;
    highest = std::max(highest, posted[i]);
  }
  if (highest != 0) __atomic_store_n(g->trigger, highest, __ATOMIC_RELEASE);
  for (size_t i = 0; i < g->members.size(); ++i) {
    ArmedChannelHost* c = g->members[i];
    if (known[i] && waitDrained(c, posted[i]) != ncclSuccess && ret == ncclSuccess) ret = ncclSystemError;
    unregisterChannel(c);
    freeChannel(c);
  }
  if (g->dev) (void)hipFree(g->dev);
  (void)hipHostFree(g->trigger);
  delete g;
  (void)hipSetDevice(oldDev);
  return ret;
}

#endif  // ENABLE_ROCSHMEM_GIN
