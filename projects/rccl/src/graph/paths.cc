/*************************************************************************
 * Copyright (c) 2018-2022, NVIDIA CORPORATION. All rights reserved.
 * Modifications Copyright (c) 2019-2023 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#include "core.h"
#include "graph.h"
#include "topo.h"
#include "comm.h"
#include "net.h"
#include "channel.h"
#include "transport.h"
#include "device.h"
#include "xml.h"
#include <atomic>

// Pre-compute GPU->NIC, GPU->GPU and NIC->GPU paths

// RCCL: a BFS level can hold nodes of every type, e.g. all DEVs behind the shared UALoE fabric NVS
// plus the base GPU's CPU and NIC. Entries are unique and each type has at most NCCL_TOPO_MAX_NODES.
struct ncclTopoNodeList {
  struct ncclTopoNode* list[NCCL_TOPO_MAX_NODES * NCCL_TOPO_NODE_TYPES];
  int count;
};

static ncclResult_t getPath(struct ncclTopoSystem* system, struct ncclTopoNode* node, int t, int64_t id,
                            struct ncclTopoLinkList** path) {
  for (int i = 0; i < system->nodes[t].count; i++) {
    if (system->nodes[t].nodes[i].id == id) {
      *path = node->paths[t] + i;
      return ncclSuccess;
    }
  }
  WARN("Could not find node of type %d id %lx", t, id);
  return ncclInternalError;
}

NCCL_PARAM(NvbDisable, "NVB_DISABLE", 0);

static ncclResult_t ncclTopoPathReserve(struct ncclTopoLinkList* path, int required) {
  if (required <= path->capacity) return ncclSuccess;
  if (required > NCCL_TOPO_MAX_HOPS) {
    WARN("Path has %d hops, maximum is %d", required, NCCL_TOPO_MAX_HOPS);
    return ncclInternalError;
  }

  int capacity = std::max(required + 2, path->capacity * 2);
  capacity = std::min(capacity, NCCL_TOPO_MAX_HOPS);
  NCCLCHECK(ncclReallocQuiet(&path->list, path->capacity, capacity));
  path->capacity = capacity;
  return ncclSuccess;
}

static ncclResult_t ncclTopoSetPaths(struct ncclTopoNode* baseNode, struct ncclTopoSystem* system) {
  if (baseNode->paths[baseNode->type] == NULL) {
    NCCLCHECK(ncclCalloc(baseNode->paths + baseNode->type, system->nodes[baseNode->type].count));
    for (int i = 0; i < system->nodes[baseNode->type].count; i++) baseNode->paths[baseNode->type][i].type = PATH_DIS;
  }

  // breadth-first search to set all paths to that node in the system
  struct ncclTopoNodeList nodeList;
  struct ncclTopoNodeList nextNodeList = {{0}, 0};
  nodeList.count = 1;
  nodeList.list[0] = baseNode;
  struct ncclTopoLinkList* basePath;
  NCCLCHECK(getPath(system, baseNode, baseNode->type, baseNode->id, &basePath));
  basePath->count = 0;
  basePath->bw = LOC_BW;
  basePath->type = PATH_LOC;

  while (nodeList.count) {
    nextNodeList.count = 0;
    for (int n = 0; n < nodeList.count; n++) {
      struct ncclTopoNode* node = nodeList.list[n];
      struct ncclTopoLinkList* path;
      NCCLCHECK(getPath(system, node, baseNode->type, baseNode->id, &path));
      for (int l = 0; l < node->nlinks; l++) {
        struct ncclTopoLink* link = node->links + l;
        struct ncclTopoNode* remNode = link->remNode;
        if (remNode->paths[baseNode->type] == NULL) {
          NCCLCHECK(ncclCalloc(remNode->paths + baseNode->type, system->nodes[baseNode->type].count));
          for (int i = 0; i < system->nodes[baseNode->type].count; i++)
            remNode->paths[baseNode->type][i].type = PATH_DIS;
        }
        struct ncclTopoLinkList* remPath;
        NCCLCHECK(getPath(system, remNode, baseNode->type, baseNode->id, &remPath));
        float bw = std::min(path->bw, link->bw);

        // Only allow path to go through a DEV if either
        // - the remNode is a GPU and the link type is PATH_LOC, or
        // - NVB is enabled and remNode is a DEV and link type is NVLink and the path isn't too long for NVB;
        // else, discard the path.
        int pathMaxLength = (baseNode->type == GPU) ? 2 : 1;
        ncclTopoNode* baseDevNode = (baseNode->type == GPU) ? baseNode->gpu.parent : baseNode;
        if (node != baseDevNode && node->type == DEV && (link->type != LINK_LOC || remNode->type != GPU) &&
            (ncclParamNvbDisable() || link->type != LINK_NVL || remNode->type != DEV || path->count > pathMaxLength))
          continue;

        // Start with path type = link type. PATH and LINK types are supposed to match.
        // Don't consider LINK_NET as we only care about the NIC->GPU path.
        int newType = link->type == LINK_NET ? LINK_LOC : link->type;
        // Differentiate between one and multiple PCI switches
        if (node->type == PCI && remNode->type == PCI) newType = PATH_PXB;
        // Consider a path going through the CPU as PATH_PHB
        if (link->type == LINK_PCI && (node->type == CPU || link->remNode->type == CPU)) newType = PATH_PHB;
        // Set 1 hop NVLink as NVB.
        if (node->type == DEV && path->type == PATH_NVL && newType == PATH_NVL && path->count == pathMaxLength)
          newType = PATH_NVB;
        newType = std::max(path->type, newType);

        // Update if better path type, OR same type with higher bw, OR same type/bw with strickly fewer hops.
        // Note: path->count +1 to account for the existing path + current candidate, see remPath->count update.
        if (newType < remPath->type || (newType == remPath->type && remPath->bw < bw) ||
            (newType == remPath->type && remPath->bw == bw && remPath->count > (path->count + 1))) {
          // Find reverse link
          struct ncclTopoLink* reverseLink = nullptr;
          for (int l = 0; l < remNode->nlinks; l++) {
            if (remNode->links[l].remNode == node && remNode->links[l].type == link->type) {
              reverseLink = remNode->links + l;
              break;
            }
          }
          if (reverseLink == nullptr) {
            WARN("Failed to find reverse path from remNode %d/%lx nlinks %d to node %d/%lx", remNode->type, remNode->id,
                 remNode->nlinks, node->type, node->id);
            return ncclInternalError;
          }
          NCCLCHECK(ncclTopoPathReserve(remPath, path->count + 1));
          remPath->list[0] = reverseLink;
          // Copy the rest of the path
          for (int i = 0; i < path->count; i++) remPath->list[i + 1] = path->list[i];
          remPath->count = path->count + 1;
          remPath->bw = bw;
          remPath->type = newType;

          // Add to the list for the next iteration if not already in the list
          int i;
          for (i = 0; i < nextNodeList.count; i++) {
            if (nextNodeList.list[i] == remNode) break;
          }
          if (i == nextNodeList.count) nextNodeList.list[nextNodeList.count++] = remNode;
        }
      }
    }
    memcpy(&nodeList, &nextNodeList, sizeof(nodeList));
  }
  return ncclSuccess;
}

static void printNodePaths(struct ncclTopoSystem* system, struct ncclTopoNode* node) {
  const int linesize = 2048;
  char line[linesize];
#ifdef ENABLE_TRACE
  INFO(NCCL_GRAPH, "Paths from %s/%lx-%lx :", topoNodeTypeStr[node->type], NCCL_TOPO_ID_SYSTEM_ID(node->id),
       NCCL_TOPO_ID_LOCAL_ID(node->id));
#else
  snprintf(line, linesize, "%s/%lx-%lx :", topoNodeTypeStr[node->type], NCCL_TOPO_ID_SYSTEM_ID(node->id),
           NCCL_TOPO_ID_LOCAL_ID(node->id));
  int offset = strlen(line);
#endif
  for (int t = 0; t < NCCL_TOPO_NODE_TYPES; t++) {
    if (node->paths[t] == NULL) continue;
    for (int n = 0; n < system->nodes[t].count; n++) {
#ifdef ENABLE_TRACE
      line[0] = 0;
      int offset = 0;
      for (int i = 0; i < node->paths[t][n].count; i++) {
        struct ncclTopoLink* link = node->paths[t][n].list[i];
        struct ncclTopoNode* remNode = link->remNode;
        snprintf(line + offset, linesize - offset, "--%s(%g)->%s/%lx-%lx", topoLinkTypeStr[link->type], link->bw,
                 topoNodeTypeStr[remNode->type], NCCL_TOPO_ID_SYSTEM_ID(remNode->id),
                 NCCL_TOPO_ID_LOCAL_ID(remNode->id));
        offset = strlen(line);
      }
      INFO(NCCL_GRAPH, "%s (%f)", line, node->paths[t][n].bw);
#else
      snprintf(line + offset, linesize - offset, "%s/%lx-%lx (%d/%.1f/%s) ", topoNodeTypeStr[t],
               NCCL_TOPO_ID_SYSTEM_ID(system->nodes[t].nodes[n].id),
               NCCL_TOPO_ID_LOCAL_ID(system->nodes[t].nodes[n].id), node->paths[t][n].count, node->paths[t][n].bw,
               topoPathTypeStr[node->paths[t][n].type]);
      offset = strlen(line);
#endif
    }
  }
#ifndef ENABLE_TRACE
  INFO(NCCL_GRAPH, "%s", line);
#endif
}

ncclResult_t ncclTopoPrintPaths(struct ncclTopoSystem* system) {
  for (int i = 0; i < system->nodes[GPU].count; i++) {
    printNodePaths(system, system->nodes[GPU].nodes + i);
  }
  for (int i = 0; i < system->nodes[NET].count; i++) {
    printNodePaths(system, system->nodes[NET].nodes + i);
  }
  for (int i = 0; i < system->nodes[GIN].count; i++) {
    printNodePaths(system, system->nodes[GIN].nodes + i);
  }
  for (int i = 0; i < system->nodes[RMA].count; i++) {
    printNodePaths(system, system->nodes[RMA].nodes + i);
  }
  return ncclSuccess;
}

ncclResult_t ncclGetLocalCpu(struct ncclTopoSystem* system, int gpu, int* retCpu) {
  // Find the closest CPU to a GPU
  int minHops = 0;
  int localCpu = -1;
  struct ncclTopoLinkList* paths = system->nodes[GPU].nodes[gpu].paths[CPU];
  for (int c = 0; c < system->nodes[CPU].count; c++) {
    int hops = paths[c].count;
    if (hops > 0 && (minHops == 0 || hops < minHops)) {
      localCpu = c;
      minHops = hops;
    }
  }
  if (localCpu == -1) {
    WARN("Error : could not find CPU close to GPU %d", gpu);
    return ncclInternalError;
  }
  *retCpu = localCpu;
  return ncclSuccess;
}

static int mergePathType(int type0, int type1) {
  int max = std::max(type0, type1);
  int min = std::min(type0, type1);
  if (max == PATH_PHB && min == PATH_C2C) return PATH_P2C;
  else return max;
}

static ncclResult_t addInterStep(struct ncclTopoSystem* system, int tx, int ix, int t1, int i1, int t2, int i2) {
  struct ncclTopoNode* cpuNode = system->nodes[tx].nodes + ix;
  struct ncclTopoNode* srcNode = system->nodes[t1].nodes + i1;
  struct ncclTopoLinkList* path = srcNode->paths[t2] + i2;
  int count = srcNode->paths[tx][ix].count + cpuNode->paths[t2][i2].count;
  NCCLCHECK(ncclTopoPathReserve(path, count));

  int l = 0;
  // Node 1 -> CPU
  for (int i = 0; i < srcNode->paths[tx][ix].count; i++) path->list[l++] = srcNode->paths[tx][ix].list[i];
  // CPU -> Node 2
  for (int i = 0; i < cpuNode->paths[t2][i2].count; i++) path->list[l++] = cpuNode->paths[t2][i2].list[i];

  // Update path characteristics
  path->count = l;
  path->type = mergePathType(srcNode->paths[tx][ix].type, cpuNode->paths[t2][i2].type);
  if (tx == GPU) path->type = PATH_PXN;
  path->bw = std::min(srcNode->paths[tx][ix].bw, cpuNode->paths[t2][i2].bw);
  return ncclSuccess;
}

// Remove/free all paths
void ncclTopoRemovePaths(struct ncclTopoSystem* system) {
  for (int t1 = 0; t1 < NCCL_TOPO_NODE_TYPES; t1++) {
    for (int n = 0; n < system->nodes[t1].count; n++) {
      struct ncclTopoNode* node = system->nodes[t1].nodes + n;
      for (int t2 = 0; t2 < NCCL_TOPO_NODE_TYPES; t2++) {
        if (node->paths[t2]) {
          for (int p = 0; p < system->nodes[t2].count; p++) free(node->paths[t2][p].list);
          free(node->paths[t2]);
          node->paths[t2] = nullptr;
        }
      }
    }
  }
}

static const int levelsOldToNew[] = {PATH_LOC, PATH_PIX, PATH_PXB, PATH_PHB, PATH_SYS, PATH_SYS};
ncclResult_t ncclGetLevel(int* level, const char* disableEnv, const char* levelEnv) {
  if (*level == -1) {
    int l = -1;
    if (disableEnv) {
      const char* str = ncclGetEnv(disableEnv);
      if (str) {
        int disable = strtol(str, NULL, 0);
        if (disable == 1) l = PATH_LOC;
        if (l >= 0) INFO(NCCL_ALL, "%s set by environment to %d", disableEnv, disable);
      }
    }
    if (l == -1) {
      const char* str = ncclGetEnv(levelEnv);
      if (str) {
        for (int i = 0; i <= PATH_SYS; i++) {
          if (strcmp(str, topoPathTypeStr[i]) == 0) {
            l = i;
            break;
          }
        }
        // Old style numbering
        // levelsOldToNew to is an array with each index corresponding to the
        // "old level" int, and each value mapping to the correct value defined in topo.h
        // maxOldLevel is a quick check to handle out of bounds (based on the length of levelsOldToNew)
        if (l == -1 && str[0] >= '0' && str[0] <= '9') {
          int oldLevel = strtol(str, NULL, 0);
          const int maxOldLevel = sizeof(levelsOldToNew) / sizeof(int) - 1;
          if (oldLevel > maxOldLevel) oldLevel = maxOldLevel;
          l = levelsOldToNew[oldLevel];
        }
        if (l >= 0) INFO(NCCL_ALL, "%s set by environment to %s", levelEnv, topoPathTypeStr[l]);
      }
    }
    *level = l >= 0 ? l : -2;
  }
  return ncclSuccess;
}

NCCL_PARAM(IgnoreDisabledP2p, "IGNORE_DISABLED_P2P", 0);

static int ncclTopoUserP2pLevel = -1; // Initially "uninitialized".  When initialized but unset, changes to -2.

// Gets the user-provided value of NCCL_P2P_LEVEL/NCCL_P2P_DISABLE.  If the user did not provide any, the value
// of the "level" argument is left unchanged.
ncclResult_t ncclGetUserP2pLevel(int* level) {
  if (ncclTopoUserP2pLevel == -1) NCCLCHECK(ncclGetLevel(&ncclTopoUserP2pLevel, "NCCL_P2P_DISABLE", "NCCL_P2P_LEVEL"));
  if (ncclTopoUserP2pLevel != -2) *level = ncclTopoUserP2pLevel;
  return ncclSuccess;
}

// Tests two ranks for CUDA P2P connectivity.
// *cudaP2p returns 1 if CUDA P2P between the ranks is supported.
// *p2p returns 1 only if the distance between the ranks is no greater than NCCL_P2P_LEVEL.
// *isCrossClique returns 1 when P2P is classified using MNNVL fabric metadata.
// The connection may go through an intermediate rank.
ncclResult_t ncclTopoCheckP2p(struct ncclComm* comm, struct ncclTopoSystem* system, int rank1, int rank2, int* p2p,
                              int* read, int* intermediateRank, int* cudaP2p, int* isCrossClique) {
  int mnnvl = 0;
  struct ncclPeerInfo* info1 = NULL;
  struct ncclPeerInfo* info2 = NULL;
  *p2p = 0;
  if (read) *read = 0;
  if (intermediateRank) *intermediateRank = -1;
  if (cudaP2p) *cudaP2p = 0;
  if (isCrossClique) *isCrossClique = 0;

  // Rule out different nodes / isolated containers
  if (comm) {
    info1 = comm->peerInfo + rank1;
    info2 = comm->peerInfo + rank2;
    if (info1->hostHash != info2->hostHash) {
      if (comm->MNNVL) {
        NCCLCHECK(ncclTopoCheckMNNVL(comm, info1, info2, &mnnvl));
        TRACE(NCCL_GRAPH, "ncclTopoCheckP2p rank%d->rank%d: cross-node, MNNVL=%d mnnvl=%d", rank1, rank2, comm->MNNVL,
              mnnvl);
        if (mnnvl < 0) {
          // Cross-clique connectivity comes from communicator-wide fabric metadata because the peer is absent from
          // this rank's topology.
          int p2pLevel = PATH_NVL;
          NCCLCHECK(ncclGetUserP2pLevel(&p2pLevel));
          *p2p = p2pLevel >= PATH_NVL;
          if (cudaP2p) *cudaP2p = 1;
          if (isCrossClique) *isCrossClique = 1;
          return ncclSuccess;
        }
        if (!mnnvl) return ncclSuccess;
      } else {
        TRACE(NCCL_GRAPH, "ncclTopoCheckP2p rank%d->rank%d: cross-node, comm->MNNVL=0, returning p2p=0", rank1, rank2);
        return ncclSuccess;
      }
    } else if (info1->shmDev != info2->shmDev) {
      return ncclSuccess;
    } else if (rcclNoPeerAccess(info1, info2)) {
      // RCCL: as below, p2pCanConnect alone would leave the rest of RCCL treating the pair as P2P.
      static std::atomic<bool> logged{false};
      if (!logged.exchange(true)) {
        WARN("P2P disabled: GPUs %lx and %lx have no peer access (hipDeviceCanAccessPeer); using SHM", info1->busId,
             info2->busId);
      }
      return ncclSuccess;
    } else if (info1->pidHash != info2->pidHash && (!info1->hasIpcExport || !info2->hasIpcExport)) {
      // RCCL: such pairs must be routed like NCCL_P2P_DISABLE routes them (see rcclP2pPairBlocked), not only
      // refused by p2pCanConnect.
      static std::atomic<bool> logged{false};
      if (!logged.exchange(true)) {
        WARN("P2P disabled between processes: a P2P buffer cannot be exported to another process (hasIpcExport "
             "%d/%d; check HSA_ENABLE_IPC_MODE_LEGACY); using SHM", info1->hasIpcExport, info2->hasIpcExport);
      }
      return ncclSuccess;
    }
  }

  // Get GPUs from topology
  int g1, g2;
  NCCLCHECK(ncclTopoRankToIndex(system, rank1, &g1, /*showWarn=*/true));
  struct ncclTopoNode* gpu1 = system->nodes[GPU].nodes + g1;
  if (ncclTopoRankToIndex(system, rank2, &g2, /*showWarn=*/false) == ncclInternalError) {
    // GPU not found, we can't use p2p.
    // For MNNVL cross-node pairs, rank2 may live on a remote node and never be added to the local
    // system topology — this is expected. Warn only if MNNVL is enabled so operators can diagnose
    // cases where a clique peer is unexpectedly absent.
    if (comm && comm->MNNVL)
      WARN("ncclTopoCheckP2p rank%d->rank%d: rank%d not in local topology (MNNVL active), returning p2p=0", rank1,
           rank2, rank2);
    else TRACE(NCCL_GRAPH, "ncclTopoCheckP2p rank%d->rank%d: rank2 not in topology, returning p2p=0", rank1, rank2);
    return ncclSuccess;
  }
#if !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
  int intermediateIndex = -1;
#endif
  // Set intermediate GPU rank, if routing through an intermediate GPU.
  struct ncclTopoLinkList* path = gpu1->paths[GPU] + g2;
  // xGMI fabric routes non-adjacent GPU pairs directly in hardware, so a
  // software GPU relay is unnecessary and slower.
#if !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
  if (path->count == 4) { // Intermediate goes through DEV, not GPU.
    // path is GPU1 - DEV1 - DEV2 - DEV3 - GPU2, so the intermediate DEV is located at path->list[1]->remNode
    struct ncclTopoNode* intermediateNode = path->list[1]->remNode;
    if (intermediateNode->type == DEV) {
      int interRank;
      NCCLCHECK(ncclTopoDevToRank(system, NCCL_TOPO_ID_SYSTEM_ID(intermediateNode->id), intermediateNode->dev.dev,
                                  /*warn=*/true, &interRank));
      NCCLCHECK(ncclTopoRankToIndex(system, interRank, &intermediateIndex, true));
      if (intermediateRank) *intermediateRank = interRank;
    }
  }
#endif

  // In general, use P2P whenever we can.
  int p2pLevel = PATH_SYS;

  // Don't use P2P through ARM CPUs
  int arch, vendor, model;
  NCCLCHECK(ncclTopoCpuType(system, &arch, &vendor, &model));
  if (arch == NCCL_TOPO_CPU_ARCH_ARM) p2pLevel = PATH_PXB;
  if (arch == NCCL_TOPO_CPU_ARCH_X86 && vendor == NCCL_TOPO_CPU_VENDOR_INTEL) {
    p2pLevel = PATH_PXB;
  }
  if (arch == NCCL_TOPO_CPU_ARCH_X86 && vendor == NCCL_TOPO_CPU_VENDOR_ZHAOXIN) {
    p2pLevel = PATH_PXB;
  }

  // Explicit NCCL_P2P_LEVEL/NCCL_P2P_DISABLE settings take precedence over
  // platform defaults.
  NCCLCHECK(ncclGetUserP2pLevel(&p2pLevel));

  // Compute the PCI distance and compare with the p2pLevel. PATH_LOC is the
  // explicit disable sentinel, not an allowed inter-rank path. This distinction
  // matters for ranks that share a DEV node (e.g. MLOPart partitions with
  // NCCL_TOPO_SPLIT_MLOPART=0) and therefore have a PATH_LOC path between them.
  // RCCL: MNNVL clique peers on another host always use P2P, as fabric memory handles give direct
  // access. In a scale-out comm, peers on UALoE fabric hosts are PATH_NVL through the shared NVS
  // anyway; other cross-host clique peers are PATH_DIS and need this bypass.
  if (mnnvl || ((g1 == g2 || p2pLevel != PATH_LOC) && path->type <= p2pLevel)) *p2p = 1;

#if !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
  if (*p2p == 1) {
    if (checkNvml) {
      int indexes[3] = {-1, -1, -1};
      int verticeN = 0;
      NCCLCHECK(ncclNvmlEnsureInitialized());

      indexes[verticeN++] = system->nodes[GPU].nodes[g1].gpu.dev;
      if (intermediateIndex != -1) indexes[verticeN++] = system->nodes[GPU].nodes[intermediateIndex].gpu.dev;
      indexes[verticeN++] = system->nodes[GPU].nodes[g2].gpu.dev;

      for (int i = 1; i < verticeN; i++) {
        nvmlGpuP2PStatus_t status;
        status = ncclNvmlDevicePairs[indexes[i - 1]][indexes[i - 0]].p2pStatusRead;
        bool good = status == NVML_P2P_STATUS_OK;
        status = ncclNvmlDevicePairs[indexes[i - 1]][indexes[i - 0]].p2pStatusWrite;
        good &= status == NVML_P2P_STATUS_OK;
        if (!good) {
          if (!ncclParamIgnoreDisabledP2p()) {
            if (path->type <= PATH_NVB) {
              WARN("P2P is disabled between NVLINK connected GPUs %d and %d. This should not be the case given their "
                   "connectivity, and is probably due to a hardware issue. If you still want to proceed, you can set "
                   "NCCL_IGNORE_DISABLED_P2P=1.",
                   indexes[i - 1], indexes[i - 0]);
              return ncclUnhandledCudaError;
            } else if (path->type < PATH_SYS) {
              INFO(NCCL_INIT,
                   "P2P is disabled between connected GPUs %d and %d. You can repress this message with "
                   "NCCL_IGNORE_DISABLED_P2P=1.",
                   indexes[i - 1], indexes[i - 0]);
            }
          }
          *p2p = 0;
        }
      }
    }
  }
#endif

  if (path->type == PATH_NVL) {
    struct ncclTopoNode* gpu2 = system->nodes[GPU].nodes + g2;
    // Enable P2P Read for Ampere/NVLink only
    if (read && (gpu1->gpu.cudaCompCap == gpu2->gpu.cudaCompCap) && (gpu1->gpu.cudaCompCap == 80)) *read = 1;
  }

#if !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
  if (cudaP2p) {
    if (checkNvml) {
      int n1, n2;
      n1 = system->nodes[GPU].nodes[g1].gpu.dev;
      n2 = system->nodes[GPU].nodes[g2].gpu.dev;
      *cudaP2p = (ncclNvmlDevicePairs[n1][n2].p2pStatusRead == NVML_P2P_STATUS_OK &&
                  ncclNvmlDevicePairs[n1][n2].p2pStatusWrite == NVML_P2P_STATUS_OK);
    } else {
      // We assume P2P connectivity in case the ranks are connected using MNNVL or are on the same host.
      *cudaP2p = (mnnvl || comm == NULL || info1->hostHash == info2->hostHash);
    }
  }
#else
  if (cudaP2p) {
    // On AMD/HIP, assume P2P connectivity based on MNNVL or same host
    *cudaP2p = (mnnvl || comm == NULL || info1->hostHash == info2->hostHash);
  }
#endif

  return ncclSuccess;
}

// MNNVL: Check whether peers are in the same fabric cluster and clique
ncclResult_t ncclTopoCheckMNNVL(struct ncclComm* comm, struct ncclPeerInfo* info1, struct ncclPeerInfo* info2,
                                int* ret) {
  *ret = 0;
  auto fabricInfo1 = &info1->fabricInfo;
  auto fabricInfo2 = &info2->fabricInfo;
  // A zero UUID means we don't have MNNVL fabric info
  unsigned long uuid0 = 0;
  unsigned long uuid1 = 0;
  memcpy(&uuid0, fabricInfo2->clusterUuid, sizeof(uuid0));
  memcpy(&uuid1, fabricInfo2->clusterUuid + sizeof(uuid0), sizeof(uuid1));
  if ((uuid0 | uuid1) == 0) return ncclSuccess;
  // Same UUID required. Within same UUID: either same clique OR cross-clique enabled
  if ((memcmp(fabricInfo1->clusterUuid, fabricInfo2->clusterUuid, NVML_GPU_FABRIC_UUID_LEN) == 0) &&
      (comm->p2pCrossClique || fabricInfo1->cliqueId == fabricInfo2->cliqueId)) {
    TRACE(NCCL_NET, "MNNVL rank %d matching peer %d 0x%lx UUID %lx.%lx cliqueId 0x%x/0x%x crossClique %d", info1->rank,
          info2->rank, info2->busId, uuid0, uuid1, fabricInfo1->cliqueId, fabricInfo2->cliqueId, comm->p2pCrossClique);
    // Return -1 to distinguish cross-clique peers (different clique but same UUID).
    *ret = (comm->p2pCrossClique && fabricInfo1->cliqueId != fabricInfo2->cliqueId) ? -1 : 1;
  }
  return ncclSuccess;
}

NCCL_PARAM(NetGdrRead, "NET_GDR_READ", -2);
int ncclTopoUserGdrLevel = -1;
const char* ncclTopoGdrModeStr[ncclTopoGdrModeNum] = {"Disabled", "Default", "PCI"};

// On C2C platforms use GDRDMA on NICs which are connected to the CPUs
NCCL_PARAM(NetGdrC2c, "NET_GDR_C2C", 1);
// MLOPart partitions reach a NIC over the physical device's single DMA path, so GDR is as available
// to a partition as it is to the whole GPU. Set to 0 to opt every partition out of GDR again.
NCCL_PARAM(NetGdrMloPart, "NET_GDR_MLOPART", 1);

// Distance to NET n for the GDR decision. MLOPart partitions are HIP logical devices sharing one PCI
// function, so their distance is a property of the physical device, not of the partition: read it
// from the parent DEV node, which ncclTopoSetPaths derives from the physical PCI hierarchy and which
// the no-GDR diversion below (addInterStep, which only rewrites GPU<->NET) never degrades. Reading
// the partition's own entry instead would feed the decision back its own diverted path and let
// partitions of one device disagree about GDR.
// A PXN relay is the exception: addInterStep marks it on the partition's own GPU<->NET entry only, never
// on the DEV, so report PATH_PXN from there or ncclTopoCheckGdr cannot switch to the relay GPU's distance.
static int ncclTopoGdrDistance(struct ncclTopoNode* gpu, int n) {
  if (gpu->paths[NET] != NULL && gpu->paths[NET][n].type == PATH_PXN) return PATH_PXN;
  if (gpu->gpu.mloPart != NCCL_TOPO_UNDEF && gpu->gpu.parent != NULL && gpu->gpu.parent->paths[NET] != NULL)
    return gpu->gpu.parent->paths[NET][n].type;
  return gpu->paths[NET][n].type;
}

ncclResult_t ncclTopoCheckGdr(struct ncclTopoSystem* system, int rank, int64_t netId, int read,
                              enum ncclTopoGdrMode* gdrMode) {
  *gdrMode = ncclTopoGdrModeDisable;

  // Get GPU and NET
  int n, g;
  NCCLCHECK(ncclTopoIdToIndex(system, NET, netId, &n));
  struct ncclTopoNode* net = system->nodes[NET].nodes + n;
  NCCLCHECK(ncclTopoRankToIndex(system, rank, &g, /*showWarn=*/true));
  struct ncclTopoNode* gpu = system->nodes[GPU].nodes + g;
#ifdef ENABLE_TRACE
  char gpuNetMsg[1024] = "";
  snprintf(gpuNetMsg, sizeof(gpuNetMsg), "GPU/%ld-%ld (rank %d) - NET/%ld-%ld (", NCCL_TOPO_ID_SYSTEM_ID(gpu->id),
           NCCL_TOPO_ID_LOCAL_ID(gpu->id), rank, NCCL_TOPO_ID_SYSTEM_ID(net->id), NCCL_TOPO_ID_LOCAL_ID(net->id));
#endif

  // Check that both the NIC and GPUs support it
  if (net->net.gdrSupport == 0) return ncclSuccess;
  if (gpu->gpu.gdrSupport == 0) return ncclSuccess;
  // NVIDIA MLO partitions disable GDR unless NCCL_NET_GDR_MLOPART=1. HIP fillInfo
  // also stamps mloPart=0 on every physical function-0 GPU as a topo overlay hint
  // (not a real MLO partition); that must not suppress GDR or P2P NET UBR never
  // sets NCCL_DIRECT_NIC (see init.cc hasMloPart carve-out).
  if (gpu->gpu.mloPart != NCCL_TOPO_UNDEF && !ncclParamNetGdrMloPart()) {
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
    int fn = (int)(NCCL_TOPO_ID_LOCAL_ID(gpu->id) & 0xf);
    if (!(gpu->gpu.mloPart == 0 && fn == 0))
#endif
      return ncclSuccess;
  }

  if (read) {
    // For reads (sends) only enable under certain conditions
    int gdrReadParam = ncclParamNetGdrRead();
    if (gdrReadParam == 0) return ncclSuccess;
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
#else
    // Disable GDR Reads pre-Ampere when we have other PCI flows
    if (gdrReadParam < 0 && gpu->gpu.cudaCompCap < 80) {
      int nvlink = 0;
      // Since we don't know whether there are other communicators,
      // it's better to keep things local if we have a single GPU.
      if (system->nodes[GPU].count == 1) nvlink = 1;
      for (int i = 0; i < system->nodes[GPU].count; i++) {
        if (i == g) continue;
        if (gpu->paths[GPU][i].type == PATH_NVL) {
          nvlink = 1;
          break;
        }
      }
      if (!nvlink) return ncclSuccess;
    }
#endif
  }

  // Check if we are close enough that it makes sense to enable GDR
  int netGdrLevel = PATH_PXB;
  if (ncclParamNetGdrC2c()) {
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
    // The MLOPart C2C restriction below keys on the CUDA driver version; RCCL's MLOPart GDR policy is
    // NCCL_NET_GDR_MLOPART above, so partitions follow the whole-GPU level here.
    netGdrLevel = PATH_P2C;
#else
    // MloPart over C2C requires cuMem GDR support with CUDA 13.4+ (must be available communicator wide)
    bool gdrSupport = system->cuMemGdrSupport && system->minDriverVersion >= 13040;
    if (gpu->gpu.mloPart == NCCL_TOPO_UNDEF || gdrSupport) netGdrLevel = PATH_P2C;
#endif
  }
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
  // An integrated GPU sits on the root complex and its memory is system memory, so every NIC is at least PHB away
  // and there is no peer PCIe traffic for the PXB limit to avoid. Limited to gfx117x; other APUs (gfx1151,
  // MI300A) keep PXB until GDR is validated on them, and NCCL_NET_GDR_LEVEL=PHB opts them in.
  if (gpu->gpu.integrated && IsArchMatch(gpu->gpu.gcn, "gfx117")) netGdrLevel = std::max(netGdrLevel, (int)PATH_PHB);
#endif
  if (system->netGdrLevel != -2) netGdrLevel = system->netGdrLevel;
  NCCLCHECK(ncclGetLevel(&ncclTopoUserGdrLevel, NULL, "NCCL_NET_GDR_LEVEL"));
  if (ncclTopoUserGdrLevel != -2) netGdrLevel = ncclTopoUserGdrLevel;
  else {
    if (rcclTopoCpuIsRome(system)) {
      int i, d1 = -1, d2 = -1;
      for (i = 0; i < system->nodes[CPU].count; i++)
        if (system->nodes[GPU].nodes[g].paths[CPU][i].count == 2) break;
      if (i < system->nodes[CPU].count) d1 = system->nodes[CPU].nodes[i].id;
      for (i = 0; i < system->nodes[CPU].count; i++)
        if (system->nodes[NET].nodes[n].paths[CPU][i].count == 2) break;
      if (i < system->nodes[CPU].count) d2 = system->nodes[CPU].nodes[i].id;
      if (d1 != -1 && d2 != -1 && d1 == d2 &&
          (system->nodes[GPU].nodes[g].id & 0xf0000) == (system->nodes[NET].nodes[n].net.busId & 0xf0000)) {
        netGdrLevel = PATH_PHB;
      }
    }
  }

  int distance = ncclTopoGdrDistance(gpu, n);
  if (distance == PATH_PXN) {
    // In case of PXN, use the intermediate GPU distance instead
    int proxyRank;
    NCCLCHECK(ncclTopoGetIntermediateRank(system, gpu->gpu.rank, netId, &proxyRank));
    NCCLCHECK(ncclTopoRankToIndex(system, proxyRank, &g, /*showWarn=*/true));
    gpu = system->nodes[GPU].nodes + g;
    distance = ncclTopoGdrDistance(gpu, n);
#ifdef ENABLE_TRACE
    snprintf(gpuNetMsg + strlen(gpuNetMsg), sizeof(gpuNetMsg) - strlen(gpuNetMsg), " using PXN via GPU/%ld-%ld, ",
             NCCL_TOPO_ID_SYSTEM_ID(gpu->id), NCCL_TOPO_ID_LOCAL_ID(gpu->id));
#endif
  }

  if (distance > netGdrLevel) {
#ifdef ENABLE_TRACE
    snprintf(gpuNetMsg + strlen(gpuNetMsg), sizeof(gpuNetMsg) - strlen(gpuNetMsg), "distance %d > %d)", distance,
             netGdrLevel);
    TRACE(NCCL_GRAPH | NCCL_NET, "GPU Direct RDMA Disabled for %s", gpuNetMsg);
#endif
    return ncclSuccess;
  }

  // Force PCIe mapping if path goes through PCI on a C2C system
  int c;
  NCCLCHECK(ncclGetLocalCpu(system, g, &c));
  if (gpu->paths[CPU][c].type == PATH_C2C && distance != PATH_P2C) *gdrMode = ncclTopoGdrModePci;
  else *gdrMode = ncclTopoGdrModeDefault;

#ifdef ENABLE_TRACE
  snprintf(gpuNetMsg + strlen(gpuNetMsg), sizeof(gpuNetMsg) - strlen(gpuNetMsg), "distance %d <= %d, read %d, mode %s)",
           distance, netGdrLevel, read, ncclTopoGdrModeStr[*gdrMode]);
  TRACE(NCCL_GRAPH | NCCL_NET, "GPU Direct RDMA Enabled for %s", gpuNetMsg);
#endif
  return ncclSuccess;
}

// Set to 0 to disable the flush on Hopper when using GDR
NCCL_PARAM(NetForceFlush, "NET_FORCE_FLUSH", 0);

// Based on the system topology, determine whether an explicit iflush is needed on the GDR recv path.
ncclResult_t ncclTopoNeedFlush(struct ncclComm* comm, int64_t netId, int netDev, int rank, bool netManaged,
                               enum ncclTopoFlushType* flush) {
  *flush = ncclTopoFlushAlways;
  ncclNetProperties_t props;
  NCCLCHECK(comm->ncclNet->getProperties(netDev, &props));
  if (props.forceFlush == 1 || ncclParamNetForceFlush()) {
    TRACE(NCCL_NET, "NET/%s/%d: flush type = Always (forced)", comm->ncclNet->name, netDev);
    return ncclSuccess;
  }
  int g;
  struct ncclTopoSystem* system = comm->topo;
  NCCLCHECK(ncclTopoRankToIndex(system, rank, &g, /*showWarn=*/true));
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
  *flush = netManaged ? ncclTopoFlushNone : ncclTopoFlushAlways;
#else
  struct ncclTopoNode* gpu = system->nodes[GPU].nodes + g; // unused variable - compiler warning
  // Flush is required on Ampere and earlier
  if (gpu->gpu.cudaCompCap >= 90) {
    *flush = ncclTopoFlushNone;
    // DataDirect NIC require a flush operation because control path is using C2C and data path is using PCIe.
    int c, n;
    NCCLCHECK(ncclGetLocalCpu(system, g, &c));
    NCCLCHECK(ncclTopoIdToIndex(system, NET, netId, &n));
    if (gpu->paths[NET][n].type <= PATH_PXB && gpu->paths[CPU][c].type == PATH_C2C) {
      *flush = ncclTopoFlushC2c;
    }
  }
#endif
  return ncclSuccess;
}

NCCL_PARAM(NetDisableIntra, "NET_DISABLE_INTRA", 1);

// Check whether going through the network would be faster than going through P2P/SHM.
ncclResult_t ncclTopoCheckNet(struct ncclTopoSystem* system, int rank1, int rank2, int* net) {
  if (ncclParamNetDisableIntra() == 1) {
    *net = 0;
    return ncclSuccess;
  }
  *net = 1;
  // First check the current GPU-to-GPU speed.
  int g1, g2;
  if (ncclTopoRankToIndex(system, rank1, &g1, /*showWarn=*/false) != ncclSuccess ||
      ncclTopoRankToIndex(system, rank2, &g2, /*showWarn=*/false) != ncclSuccess) {
    return ncclSuccess;
  }

  struct ncclTopoNode* gpu1 = system->nodes[GPU].nodes + g1;
  struct ncclTopoNode* gpu2 = system->nodes[GPU].nodes + g2;
  float speed = gpu1->paths[GPU][g2].bw;

  // Now check the speed each GPU can access the network through PXB or better.
  // For MNNVL cross-node pairs, the remote GPU has no local NICs so paths[NET] is NULL
  // and its netSpeed stays 0. Since both GPUs must beat the GPU-GPU speed for NET to win,
  // a zero netSpeed on either side means MNNVL P2P is preferred over RDMA for that pair.
  // NET remains a valid fallback when both GPUs have local NICs and sufficient bandwidth.
  float netSpeed1 = 0, netSpeed2 = 0;
  for (int n = 0; n < system->nodes[NET].count; n++) {
    if (gpu1->paths[NET] != NULL) {
      struct ncclTopoLinkList* path = gpu1->paths[NET] + n;
      if (path->type <= PATH_PXB && path->bw > netSpeed1) netSpeed1 = path->bw;
    }
    if (gpu2->paths[NET] != NULL) {
      struct ncclTopoLinkList* path = gpu2->paths[NET] + n;
      if (path->type <= PATH_PXB && path->bw > netSpeed2) netSpeed2 = path->bw;
    }
  }

  if (netSpeed1 > speed && netSpeed2 > speed) return ncclSuccess;
  *net = 0;
  return ncclSuccess;
}

ncclResult_t ncclTopoGetIntermediateRank(struct ncclTopoSystem* system, int rank, int64_t netId,
                                         int* intermediateRank) {
  // Get GPU and NET
  int n, g;
  NCCLCHECK(ncclTopoIdToIndex(system, NET, netId, &n));
  NCCLCHECK(ncclTopoRankToIndex(system, rank, &g, /*showWarn=*/true));
  struct ncclTopoNode* gpu = system->nodes[GPU].nodes + g;
  // Remote GPUs (MNNVL) have no NET paths allocated; they have no local NICs so no intermediate rank
  if (gpu->paths[NET] == NULL) {
    *intermediateRank = -1;
    return ncclSuccess;
  }
  struct ncclTopoLinkList* path = gpu->paths[NET] + n;
  if (path->type == PATH_PXN) {
    // PXN path follows GPU-DEV-NVS-..., start from the first NVS node and find the first DEV in the path
    int i = 1;
    while (i < path->count && path->list[i]->remNode->type == NVS) i++;
    struct ncclTopoNode* node = path->list[i]->remNode;

    // Select the first GPU on the device found to be the PXN intermediate rank
    if (node->type == DEV) {
      for (int i = 0; i < node->nlinks; i++) {
        if (node->links[i].remNode->type == GPU) {
          node = node->links[i].remNode;
          break;
        }
      }
    }
    if (node->type != GPU) {
      WARN("Could not find intermediate GPU between GPU rank %d and NIC %lx", rank, netId);
      return ncclInternalError;
    }
    NCCLCHECK(ncclTopoDevToRank(system, NCCL_TOPO_ID_SYSTEM_ID(node->id), node->gpu.dev, /*warn=*/true,
                                intermediateRank));
  } else {
    *intermediateRank = rank;
  }
  return ncclSuccess;
}
// Default value of PXN_DISABLE may be overwritten by changes in src/rccl_wrap.cc
NCCL_PARAM(PxnDisable, "PXN_DISABLE", 1);

// Net v4 plugins don't have non-blocking connect/accept. We can't therefore use
// remote proxies without risking deadlocks
int ncclPxnDisable(struct ncclComm* comm) {
#if defined(NCCL_OS_LINUX)
  // ncclTopoComputePaths() accepts comm==NULL when scoring a synthetic system
  // (TopoTests). PXN needs a live communicator (plugin version, cached
  // pxnDisable); without one, honour the env default and skip PXN.
  if (comm == NULL) return ncclParamPxnDisable();
  if (comm->pxnDisable > RCCL_VALUE_INVALID) return comm->pxnDisable;
  if (comm->ncclNetVer == 4) {
    INFO(NCCL_INIT, "PXN Disabled as plugin is v4");
    comm->pxnDisable = 1;
  } else {
    int v = -1;
    rcclSetPxn(comm, v);
    comm->pxnDisable = (v > RCCL_VALUE_INVALID) ? v : ncclParamPxnDisable();
  }
  return comm->pxnDisable;
#else
  return 1;
#endif
}

ncclResult_t ncclTopoGetPxnRanks(struct ncclComm* comm, int** intermediateRanks, int* nranks) {
  struct ncclTopoSystem* system = comm->topo;
  *nranks = 0;
  *intermediateRanks = NULL;
  if (system->inter == 0) return ncclSuccess;

  int nr = 0;
  int* ranks = NULL;
  for (int rank = 0; rank < comm->nRanks; rank++) {
    int64_t netId;
    int proxyRank;
    NCCLCHECK(ncclTopoGetNetDev(comm, comm->rank, NULL, 0, rank, &netId, NULL, &proxyRank));
    if (proxyRank == comm->rank) continue;
    enum ncclTopoGdrMode useGdr;
    NCCLCHECK(ncclTopoCheckGdr(comm->topo, comm->rank, netId, 1, &useGdr));
    if (useGdr == ncclTopoGdrModeDisable) continue;
    int found = 0;
    for (int r = 0; r < nr; r++) {
      if (ranks[r] == proxyRank) found = 1;
    }
    if (!found) {
      NCCLCHECK(ncclRealloc(&ranks, nr, nr + 1));
      ranks[nr++] = proxyRank;
    }
  }
  *nranks = nr;
  *intermediateRanks = ranks;
  return ncclSuccess;
}

static bool rcclPathOverride(struct ncclTopoSystem* system, uint64_t distance) {
  int i, j;

  for (i = 0; i < system->nodes[GPU].count; i++) {
    for (j = 0; j < system->nodes[NET].count; j++) {
      if ((system->nodes[NET].nodes[j].net.busId - system->nodes[GPU].nodes[i].id == distance) ||
          (system->nodes[GPU].nodes[i].id - system->nodes[NET].nodes[j].net.busId == distance))
        break;
    }
    if (j >= system->nodes[NET].count) break;
  }
  if (i >= system->nodes[GPU].count) {
    for (i = 0; i < system->nodes[GPU].count; i++) {
      for (j = 0; j < system->nodes[NET].count; j++) {
        if ((system->nodes[NET].nodes[j].net.busId - system->nodes[GPU].nodes[i].id == distance) ||
            (system->nodes[GPU].nodes[i].id - system->nodes[NET].nodes[j].net.busId == distance))
          system->nodes[GPU].nodes[i].paths[NET][j].type = PATH_PXB;
      }
    }
    return true;
  } else {
    return false;
  }
}

// Rewrite DEV/GPU <-> NET (or GIN / RMA) paths of type `fromType` to `toType` when the two devices share a
// PCI domain.
// Keyed on the physical device (DEV node), not on the GPU partitions layered on top of it: reaching a
// NIC is a property of the PCI function, and ncclTopoGdrDistance reads the DEV path for partitioned
// GPUs. Rewriting only the partitions leaves that decision on the original distance, and the no-GDR
// diversion in ncclTopoComputePaths then undoes the rewrite. Partitions mirror their parent so the
// graph search and the GDR decision see the same distance.
// GIN and RMA devices are separate node types, so each is rewritten like NET. Otherwise GIN still
// rates every NIC under the host bridge as equally close and spreads a GPU across NICs it cannot reach.
static void rcclRewriteSameDomainNetPaths(struct ncclTopoSystem* system, int netType, int fromType, int toType) {
  for (int d = 0; d < system->nodes[DEV].count; d++) {
    struct ncclTopoNode* dev = system->nodes[DEV].nodes + d;
    // MLOPart splitting overlays the partition index on the DEV id; strip it to recover the busId.
    int64_t devBusId = NCCL_TOPO_ID_LOCAL_ID(dev->id) & ~NCCL_TOPO_MLOPART_MASK;
    int64_t devDomain = NCCL_BUSID_DOMAIN(devBusId);
    for (int n = 0; n < system->nodes[netType].count; n++) {
      struct ncclTopoNode* net = system->nodes[netType].nodes + n;
      // Skip uninitialized/invalid busIds (raw id 0), but allow domain 0000:
      // it is a valid PCI domain and must still match.
      if (devBusId == 0 || net->net.busId == 0) continue;
      if (devDomain != NCCL_BUSID_DOMAIN(net->net.busId)) continue;
      if (dev->paths[netType] && dev->paths[netType][n].type == fromType) {
        dev->paths[netType][n].type = toType;
        INFO(NCCL_GRAPH, "Rewrote same-domain DEV %d -> %s %d path %d->%d (domain 0x%04lx)", d,
             topoNodeTypeStr[netType], n, fromType, toType, (unsigned long)devDomain);
      }
      if (net->paths[DEV] && net->paths[DEV][d].type == fromType) net->paths[DEV][d].type = toType;
      for (int g = 0; g < system->nodes[GPU].count; g++) {
        struct ncclTopoNode* gpu = system->nodes[GPU].nodes + g;
        if (gpu->gpu.parent != dev) continue;
        if (gpu->paths[netType] && gpu->paths[netType][n].type == fromType) gpu->paths[netType][n].type = toType;
        if (net->paths[GPU] && net->paths[GPU][g].type == fromType) net->paths[GPU][g].type = toType;
      }
    }
  }
}

NCCL_PARAM(PxnC2c, "PXN_C2C", 0);

// [RCCL] A fused vNIC is as close to a GPU as its closest member NIC: give every GPU under a member's PCI switch a
// PXB path to it (the bandwidth and hop list of the computed path are kept).
static void rcclRewriteVNicPaths(struct ncclTopoSystem* system) {
  for (int n = 0; n < system->nodes[NET].count; n++) {
    struct ncclTopoNode* net = system->nodes[NET].nodes + n;
    for (int m = 0; m < net->net.nMemberSwitch; m++) {
      uint64_t id = NCCL_TOPO_ID(NCCL_TOPO_ID_SYSTEM_ID(net->id), net->net.memberSwitch[m]);
      for (int p = 0; p < system->nodes[PCI].count; p++) {
        struct ncclTopoNode* sw = system->nodes[PCI].nodes + p;
        if (sw->id != id || sw->paths[GPU] == NULL) continue;
        for (int g = 0; g < system->nodes[GPU].count; g++) {
          struct ncclTopoNode* gpu = system->nodes[GPU].nodes + g;
          if (sw->paths[GPU][g].type > PATH_PXB || gpu->paths[NET] == NULL || net->paths[GPU] == NULL) continue;
          gpu->paths[NET][n].type = std::min(gpu->paths[NET][n].type, (int)PATH_PXB);
          net->paths[GPU][g].type = std::min(net->paths[GPU][g].type, (int)PATH_PXB);
        }
      }
    }
  }
}

int rcclTopoPxnRelayGpu(struct ncclTopoSystem* system, int n, int g, int defaultGpu) {
  if (system->nodes[NET].nodes[n].net.nMemberSwitch == 0) return defaultGpu;
  int close[NCCL_TOPO_MAX_NODES];
  int nClose = 0;
  for (int p = 0; p < system->nodes[GPU].count; p++) {
    struct ncclTopoNode* gpu = system->nodes[GPU].nodes + p;
    if (gpu->paths[NET] == NULL || gpu->paths[NET][n].type > PATH_PXB) continue;
    if (p == g) return g;
    close[nClose++] = p;
  }
  return nClose ? close[g % nClose] : defaultGpu;
}

ncclResult_t ncclTopoComputePaths(struct ncclTopoSystem* system, struct ncclComm* comm) {
  // Precompute paths between GPUs/NICs.

  // Remove everything in case we're re-computing
  ncclTopoRemovePaths(system);

  // Set direct paths to CPUs. We need them in many cases.
  for (int c = 0; c < system->nodes[CPU].count; c++) {
    NCCLCHECK(ncclTopoSetPaths(system->nodes[CPU].nodes + c, system));
  }

  // Set direct paths to DEVs, needed in the graph search.
  for (int d = 0; d < system->nodes[DEV].count; d++) {
    NCCLCHECK(ncclTopoSetPaths(system->nodes[DEV].nodes + d, system));
  }

  // Set direct paths to GPUs.
  for (int g = 0; g < system->nodes[GPU].count; g++) {
    NCCLCHECK(ncclTopoSetPaths(system->nodes[GPU].nodes + g, system));
  }

  // Set direct paths to NICs.
  for (int n = 0; n < system->nodes[NET].count; n++) {
    NCCLCHECK(ncclTopoSetPaths(system->nodes[NET].nodes + n, system));
  }

  // Set direct paths to GIN devices.
  for (int n = 0; n < system->nodes[GIN].count; n++) {
    NCCLCHECK(ncclTopoSetPaths(system->nodes[GIN].nodes + n, system));
  }

  // Set direct paths to RMA devices.
  for (int n = 0; n < system->nodes[RMA].count; n++) {
    NCCLCHECK(ncclTopoSetPaths(system->nodes[RMA].nodes + n, system));
  }

  // Set direct paths to NVSwitches.
  for (int n = 0; n < system->nodes[NVS].count; n++) {
    NCCLCHECK(ncclTopoSetPaths(system->nodes[NVS].nodes + n, system));
  }

  rcclRewriteVNicPaths(system);

  if (system->nodes[GPU].count > 0 && IsArchMatch(system->nodes[GPU].nodes[0].gpu.gcn, "gfx1250")) {
    rcclRewriteSameDomainNetPaths(system, NET, PATH_PHB, PATH_PXB);
    rcclRewriteSameDomainNetPaths(system, GIN, PATH_PHB, PATH_PXB);
    rcclRewriteSameDomainNetPaths(system, RMA, PATH_PHB, PATH_PXB);
  }

  // Update path for GPUs when we don't want to / can't use GPU Direct P2P
  for (int g = 0; g < system->nodes[GPU].count; g++) {
    for (int p = 0; p < system->nodes[GPU].count; p++) {
      int p2p;
      NCCLCHECK(ncclTopoCheckP2p(comm, system, system->nodes[GPU].nodes[p].gpu.rank,
                                 system->nodes[GPU].nodes[g].gpu.rank, &p2p, NULL, NULL, NULL));
      if (p2p == 0) {
        // Divert all traffic through the CPU
        int cpu;
        NCCLCHECK(ncclGetLocalCpu(system, g, &cpu));
        NCCLCHECK(addInterStep(system, CPU, cpu, GPU, p, GPU, g));
      }
    }

    if (comm == NULL) continue;
    // Remove GPUs we can't (or don't want to) communicate with through P2P or SHM
    struct ncclPeerInfo* dstInfo = comm->peerInfo + system->nodes[GPU].nodes[g].gpu.rank;
    for (int p = 0; p < system->nodes[GPU].count; p++) {
      if (p == g) continue;
      struct ncclPeerInfo* srcInfo = comm->peerInfo + system->nodes[GPU].nodes[p].gpu.rank;
      int p2p;
      NCCLCHECK(ncclTransports[TRANSPORT_P2P]->canConnect(&p2p, comm, NULL, srcInfo, dstInfo));
      if (p2p == 0) {
        int shm;
        NCCLCHECK(ncclTransports[TRANSPORT_SHM]->canConnect(&shm, comm, NULL, srcInfo, dstInfo));
        if (shm == 0) {
          // Mark this peer as inaccessible. We'll trim it later.
          system->nodes[GPU].nodes[p].paths[GPU][g].type = PATH_NET;
        }
      }
    }
  }
  // update the GPU -> NIC path in the case of C2C + PHB
  // P2C is only set when the NET is the closest to the GPU. Otherwise PXN connections should be preferred
  for (int g = 0; g < system->nodes[GPU].count; g++) {
    struct ncclTopoNode* gpuNode = system->nodes[GPU].nodes + g;
    int c = 1, localNetCount = 0, localNet[NCCL_TOPO_MAX_NODES];
    NCCLCHECK(ncclGetLocalCpu(system, g, &c));
    if (c == -1) continue;
    NCCLCHECK(ncclTopoGetLocal(system, GPU, g, NET, localNet, &localNetCount, /*pathType=*/NULL));
    for (int l = 0; l < localNetCount; l++) {
      int n = localNet[l];
      struct ncclTopoNode* netNode = system->nodes[NET].nodes + n;
      if (mergePathType(gpuNode->paths[CPU][c].type, netNode->paths[CPU][c].type) == PATH_P2C) {
        // Skip MNNVL remote GPUs: paths[NET]==NULL means no physical NIC path on this node.
        // Local GPUs always have paths[NET] allocated by ncclTopoSetPaths BFS.
        if (gpuNode->paths[NET] != NULL) {
          gpuNode->paths[NET][n].type = std::min(PATH_P2C, gpuNode->paths[NET][n].type);
          netNode->paths[GPU][g].type = std::min(PATH_P2C, netNode->paths[GPU][g].type);
        }
      }
    }
  }

  // Special handling of gfx94x and gfx950

#if !defined(TOPO_EXPL)
  char strValue[1024];
  NCCLCHECK(ncclOsTopoGetStrFromSys("/sys/devices/virtual/dmi/id", "bios_version", strValue, sizeof(strValue)));
  if (strncmp("Hyper-V UEFI Release", strValue, 20) == 0) {
#endif
    int arch, vendor, model;
    NCCLCHECK(ncclTopoCpuType(system, &arch, &vendor, &model));
    if (
      arch == NCCL_TOPO_CPU_ARCH_X86 && vendor == NCCL_TOPO_CPU_VENDOR_INTEL &&
      (IsArchMatch(system->nodes[GPU].nodes[0].gpu.gcn, "gfx942") ||
       IsArchMatch(system->nodes[GPU].nodes[0].gpu.gcn, "gfx950")) &&
      ((system->nodes[GPU].count == 8 && system->nodes[NET].count == 8 && system->nodes[GPU].count == system->nRanks) ||
       (system->nodes[GPU].count != system->nRanks))) {
      if (!rcclPathOverride(system, 0x100000) && !rcclPathOverride(system, 0x1000)) rcclPathOverride(system, 0xff00000);
    }
#if !defined(TOPO_EXPL)
  }
#endif

  // Update paths for NICs (no GPU Direct, PXN, ...)
  for (int n = 0; n < system->nodes[NET].count; n++) {
    struct ncclTopoNode* netNode = system->nodes[NET].nodes + n;

    for (int g = 0; g < system->nodes[GPU].count; g++) {
      // Check whether we can access the NIC through another NVLink-connected GPU (PXN)
      struct ncclTopoNode* gpu = system->nodes[GPU].nodes + g;
      if (ncclPxnDisable(comm) != 1) {
        int localGpuIndex;
        NCCLCHECK(ncclTopoGetLocalGpu(system, netNode->id, &localGpuIndex));
        if (localGpuIndex != -1) localGpuIndex = rcclTopoPxnRelayGpu(system, n, g, localGpuIndex);
        if (localGpuIndex != g && localGpuIndex != -1) {
          // PXN = PCI + NVLink.
          struct ncclTopoNode* peerNode = system->nodes[GPU].nodes + localGpuIndex;
          enum ncclTopoGdrMode gdrMode;
          NCCLCHECK(ncclTopoCheckGdr(system, peerNode->gpu.rank, netNode->id, 1, &gdrMode));
          // Only use PXN for NIC n if remote GPU p ...
          int pxnType = ncclParamPxnC2c() ? PATH_P2C : PATH_PXB;
          if (/* null paths[NET] means PATH_DIS — NIC unreachable, skip PXN */
              peerNode->paths[NET] != NULL && gpu->paths[NET] != NULL &&
              /* (1) is connected to the NIC with PxN type and GDR is enabled*/
              peerNode->paths[NET][n].type <= pxnType && (gdrMode != ncclTopoGdrModeDisable) &&
              /* and (2) is connected to us through NVLink */
              peerNode->paths[GPU][g].type <= PATH_NVL &&
              /* and (3) is on the same node as us */
              NCCL_TOPO_ID_SYSTEM_ID(peerNode->id) == NCCL_TOPO_ID_SYSTEM_ID(gpu->id) &&
              /* and (4) has either higher bw to that NIC or avoid going through the CPU (path.type is > PATH_PXN)*/
              (peerNode->paths[NET][n].bw > gpu->paths[NET][n].bw || gpu->paths[NET][n].type > PATH_PXN)) {
            // We can use that GPU as relay to communicate with that NIC.
            // Only enabling it in the GPU->NIC direction for now to favor
            // receiving locally and sending remotely (consistent with net.cc)
            NCCLCHECK(addInterStep(system, GPU, localGpuIndex, GPU, g, NET, n));
          }
        }
      }
      if (gpu->paths[NET] != NULL && gpu->paths[NET][n].type < PATH_PHB) {
        // Update path when we dont want to / can't use GPU Direct RDMA.
        enum ncclTopoGdrMode gdr;
        NCCLCHECK(ncclTopoCheckGdr(system, system->nodes[GPU].nodes[g].gpu.rank, netNode->id, 0, &gdr));
        if (gdr == 0) {
          // We cannot use GPU Direct RDMA, divert all traffic through the CPU local to the GPU
          int localCpu;
          NCCLCHECK(ncclGetLocalCpu(system, g, &localCpu));
          NCCLCHECK(addInterStep(system, CPU, localCpu, NET, n, GPU, g));
          NCCLCHECK(addInterStep(system, CPU, localCpu, GPU, g, NET, n));
        }
      }
    }
  }

  // Pre-compute NET local gpus to accelerate search
  for (int n = 0; n < system->nodes[NET].count; n++) {
    struct ncclTopoNode* net = system->nodes[NET].nodes + n;
    NCCLCHECK(ncclTopoGetLocalGpu(system, net->id, &net->net.localGpu));
  }
  return ncclSuccess;
}

RCCL_PARAM(EnableIntranet, "ENABLE_INTRANET", -2);

ncclResult_t ncclTopoTrimSystem(struct ncclTopoSystem* system, struct ncclComm* comm) {
  ncclResult_t ret = ncclSuccess;
  int* domains;
  int64_t* ids = NULL;
  int myDomain = 0;
  int ngpus = system->nodes[GPU].count;
  int remove = 1;
  enum ncclTopoGdrMode useGdr = ncclTopoGdrModeDefault;
  bool allXgmi = true;
  NCCLCHECK(ncclCalloc(&domains, system->nodes[GPU].count));
  NCCLCHECKGOTO(ncclCalloc(&ids, system->nodes[GPU].count), ret, fail);

  // RCCL: in a scale-out comm, clique peers on hosts with UALoE fabric entries (fabric_supported=1)
  // are PATH_NVL through the shared NVS (ncclTopoAddXGMI), so paths[GPU][p].type < PATH_NET already
  // holds for them. sameCliqueP2p covers the other cross-host clique peers, which have no topology path.
  {
    if (comm->MNNVL && comm->peerInfo != NULL) {
      INFO(NCCL_GRAPH, "ncclTopoTrimSystem: MNNVL enabled, checking clique membership for %d ranks (cliqueSize %d)",
           comm->nRanks, comm->clique.size);
    }

    for (int g = 0; g < system->nodes[GPU].count; g++) {
      struct ncclTopoNode* gpu = system->nodes[GPU].nodes + g;
      domains[g] = g;
      ids[g] = gpu->id;
      for (int p = 0; p < g; p++) {
        bool sameCliqueP2p = false;
        // Cross-host clique peers off the shared NVS have no topology path (PATH_DIS) but are reachable via IFoE fabric.
        // Treat them as same domain so they are not trimmed from the topology.
        if (comm->MNNVL && comm->peerInfo != NULL) {
          struct ncclTopoNode* peerGpu = system->nodes[GPU].nodes + p;
          // Use rank as direct index into peerInfo — avoids busId key collisions across nodes
          // where two hosts can have GPUs at the same PCI bus address.
          int rank1 = gpu->gpu.rank, rank2 = peerGpu->gpu.rank;
          if (rank1 >= 0 && rank1 < comm->nRanks && rank2 >= 0 && rank2 < comm->nRanks) {
            int mnnvl = 0;
            NCCLCHECKGOTO(ncclTopoCheckMNNVL(comm, &comm->peerInfo[rank1], &comm->peerInfo[rank2], &mnnvl), ret, fail);
            if (mnnvl) {
              sameCliqueP2p = true;
              TRACE(NCCL_GRAPH,
                    "ncclTopoTrimSystem: GPU %lx and GPU %lx are MNNVL clique peers, merging into domain %d",
                    NCCL_TOPO_ID_LOCAL_ID(gpu->id), NCCL_TOPO_ID_LOCAL_ID(peerGpu->id),
                    std::min(domains[g], domains[p]));
            }
          }
        }
        if (sameCliqueP2p || gpu->paths[GPU][p].type < PATH_NET) {
          domains[g] = std::min(domains[g], domains[p]);
        }
      }
      if (gpu->gpu.rank == comm->rank) myDomain = domains[g];
    }
  }

  // 2.31 refuses to remove nodes while paths are computed, so drop them here and
  // rebuild them below for RCCL's XGMI/GDR detection.
  ncclTopoRemovePaths(system);
  for (int i = 0; i < ngpus; i++) {
    if (domains[i] == myDomain) continue;
    struct ncclTopoNode* gpu = NULL;
    int g;
    for (g = 0; g < system->nodes[GPU].count /* This one varies over the loops */; g++) {
      gpu = system->nodes[GPU].nodes + g;
      if (gpu->id == ids[i]) break;
      else gpu = NULL;
    }
    if (gpu == NULL) {
      WARN("Could not find id %lx", ids[i]);
      ret = ncclInternalError;
      goto fail;
    }
    NCCLCHECKGOTO(ncclTopoRemoveNode(system, GPU, g), ret, fail);
  }

  // trim low speed port on same NIC
  for (int i = 0; i < system->nodes[NET].count; i++) {
    for (int j = 0; j < system->nodes[NET].count; j++) {
      if (i == j) continue;
      if (system->nodes[NET].nodes[i].net.asic == system->nodes[NET].nodes[j].net.asic) {
        if (system->nodes[NET].nodes[i].net.bw > system->nodes[NET].nodes[j].net.bw)
          system->nodes[NET].nodes[j].net.bw = 0;
      }
    }
  }
  do {
    int n;
    for (n = 0; n < system->nodes[NET].count; n++) {
      if (system->nodes[NET].nodes[n].net.bw == 0) break;
    }
    if (n < system->nodes[NET].count) {
      NCCLCHECKGOTO(ncclTopoRemoveNode(system, NET, n), ret, fail);
    } else break;
  } while (system->nodes[NET].count);

  // The XGMI and GDR detection below reads gpu->paths[], so rebuild them over the
  // trimmed node set.
  NCCLCHECKGOTO(ncclTopoComputePaths(system, comm), ret, fail);

  // detect if all GPUs are connected by XGMI
  for (int i = 0; i < system->nodes[GPU].count && allXgmi; i++) {
    int dev1 = system->nodes[GPU].nodes[i].gpu.dev;
    for (int j = 0; j < system->nodes[GPU].count && allXgmi; j++) {
      if (i == j) continue;
      int dev2 = system->nodes[GPU].nodes[j].gpu.dev;
      bool isXGMI;
      NCCLCHECKGOTO(ncclTopoGetLinkType(comm->topo, dev1, dev2, &isXGMI), ret, fail);
      allXgmi &= isXGMI;
    }
  }
  if (allXgmi) system->type |= RCCL_TOPO_XGMI_ALL;
  for (int g = 0; g < system->nodes[GPU].count; g++) {
    int64_t netId;
    // Skip remote GPUs (MNNVL): paths[NET] is null, they have no local NICs on this node
    if (system->nodes[GPU].nodes[g].paths[NET] == NULL) continue;
    NCCLCHECKGOTO(ncclTopoGetLocalNet(system, system->nodes[GPU].nodes[g].gpu.rank, 0, &netId, nullptr), ret, fail);
    NCCLCHECKGOTO(ncclTopoCheckGdr(system, system->nodes[GPU].nodes[g].gpu.rank, netId, 1, &useGdr), ret, fail);
    if (!useGdr) break;
  }
  if (useGdr && !allXgmi) {
    remove = 0;
    system->type |= RCCL_TOPO_GDR_ALL;
    INFO(NCCL_GRAPH, "GDR is available on all GPUs");
  }

  if (rcclParamEnableIntranet() == 1) {
    remove = 0;
    system->type |= RCCL_TOPO_FORCE_INTRA;
  }

  comm->localRanks = system->nodes[GPU].count;
  // Drop paths again before the last round of node removal; the caller recomputes them.
  ncclTopoRemovePaths(system);
  if (system->nodes[GPU].count == comm->nRanks && remove) {
    for (int n = system->nodes[NET].count - 1; n >= 0; n--)
      NCCLCHECKGOTO(ncclTopoRemoveNode(system, NET, n), ret, fail);
  }
  system->inter = system->nodes[GPU].count == comm->nRanks ? 0 : 1;
exit:
  free(domains);
  free(ids);
  return ret;
fail:
  goto exit;
}

void ncclTopoFree(struct ncclTopoSystem* system) {
  ncclTopoRemovePaths(system);
  free(system);
}

NCCL_PARAM(P2pPerChannelNetBw, "P2P_PER_CHANNEL_NET_BW", /*GB/s*/ 14);

static ncclResult_t ncclTopoGetNchannels(struct ncclComm* comm, int g /*local gpu index*/, int peerRank,
                                         int* nChannels) {
  int peer;
  struct ncclTopoSystem* system = comm->topo;
  struct ncclTopoLinkList* path = NULL;
  if (ncclTopoRankToIndex(system, peerRank, &peer, /*showWarn=*/false) == ncclSuccess) {
    // Same rank
    if (g == peer) {
      *nChannels = -1;
      return ncclSuccess;
    }
    // Local rank
    path = system->nodes[GPU].nodes[peer].paths[GPU] + g;
    if (path->type == PATH_NVL &&
        ncclTopoIsMloPartSibling(system->nodes[GPU].nodes + g, system->nodes[GPU].nodes + peer)) {
      // On-package hop between compute partitions of one device: path->bw is MLOPART_LOC_BW,
      // which is not a multiple of the XGMI width, so the division below cannot read a link
      // count out of it. See MLOPART_P2P_NCHANNELS.
      *nChannels = MLOPART_P2P_NCHANNELS;
    } else if (path->type == PATH_NVL) {
      float nvlBw = ncclTopoXGMISpeed(system->nodes[GPU].nodes[g].gpu.gcn);
      *nChannels = ((IsArchMatch(system->nodes[GPU].nodes[0].gpu.gcn, "gfx942") ||
                     IsArchMatch(system->nodes[GPU].nodes[0].gpu.gcn, "gfx950") ||
                     IsArchMatch(system->nodes[GPU].nodes[0].gpu.gcn, "gfx1250")) ?
                      4 :
                      2) *
                   std::max(1, (int)(path->bw / nvlBw));
    } else {
      // PCIe connection
      *nChannels = 2;
    }
  } else {
    // Remote rank — check for MNNVL fabric peer before falling back to NIC channel math.
    // MNNVL cross-node peers are not in the local topology so RankToIndex fails, but their
    // effective bandwidth matches intra-node XGMI; use the same formula as PATH_NVL.
    if (comm && comm->MNNVL) {
      bool isMnnvlPeer = false;
      for (int ci = 0; ci < comm->clique.size; ci++) {
        if (comm->clique.ranks[ci] == peerRank) {
          isMnnvlPeer = true;
          break;
        }
      }
      if (isMnnvlPeer) {
        float nvlBw = ncclTopoXGMISpeed(system->nodes[GPU].nodes[g].gpu.gcn);
        *nChannels = ((IsArchMatch(system->nodes[GPU].nodes[0].gpu.gcn, "gfx942") ||
                       IsArchMatch(system->nodes[GPU].nodes[0].gpu.gcn, "gfx950") ||
                       IsArchMatch(system->nodes[GPU].nodes[0].gpu.gcn, "gfx1250")) ?
                        4 :
                        2);
        // MNNVL fabric runs at one XGMI link width per direction; no bw multiplier here.
        (void)nvlBw;
        return ncclSuccess;
      }
    }
    // Remote rank, use network
    int nNetChannels = comm->config.nChannelsPerNetPeer;
    if (nNetChannels == NCCL_CONFIG_UNDEF_INT) {
      float netBw = 0.0;
      int netCount = 0;
      NCCLCHECK(ncclTopoGetLocalNetCountByBw(system, g, &netCount, &netBw));
      // We use at least 1 channel per NIC, and more if needed to meet the bw requirement.
      nNetChannels = 2;
      if (netCount > 0) nNetChannels = std::max(netCount, divUp((int)netBw, (int)ncclParamP2pPerChannelNetBw()));
    }
    *nChannels = nNetChannels;
  }
  return ncclSuccess;
}

NCCL_PARAM(MinP2pNChannels, "MIN_P2P_NCHANNELS", 1);
NCCL_PARAM(MaxP2pNChannels, "MAX_P2P_NCHANNELS", -2);

int ncclMaxP2pNchannels() {
  int maxP2pNchannels = MAXCHANNELS;
  if (ncclParamMaxP2pNChannels() != -2) maxP2pNchannels = (int)ncclParamMaxP2pNChannels();
  maxP2pNchannels = std::min(maxP2pNchannels, (int)MAXCHANNELS);
  if (maxP2pNchannels < 1) {
    INFO(NCCL_GRAPH | NCCL_ENV, "User asked for a maximum of %d P2P channels, setting it to 1", maxP2pNchannels);
    maxP2pNchannels = 1;
  }
  return maxP2pNchannels;
}

int ncclP2pChannelsUpperBound(struct ncclComm* comm, bool* userOptedHigherOut) {
  int64_t userMaxP2pParam = ncclParamMaxP2pNChannels();
  // gfx1250 full pool on single node only; the NET path stays at the historical bound.
  bool gfx1250SingleNode =
    comm->nNodes == 1 && IsArchMatch(comm->topo->nodes[GPU].nodes[0].gpu.gcn, "gfx1250");
  // Clamp by CU count; pow2Down since ncclP2pChannelForPart masks with (n - 1).
  // cu <= 0 means the topology never reported it: leave the pool unclamped.
  int cu = comm->topo->nodes[GPU].nodes[0].gpu.cu;
  int cuBound = (cu > 0) ? pow2Down(std::min(cu, (int)MAXCHANNELS)) : (int)MAXCHANNELS;
  int defaultMax = gfx1250SingleNode ? cuBound : 4 * CHANNEL_LIMIT;
  bool userOptedHigher = (userMaxP2pParam != -2 && userMaxP2pParam > defaultMax);
  if (userOptedHigherOut != nullptr) *userOptedHigherOut = userOptedHigher;
  // pow2Down: ncclP2pChannelForPart masks with (nP2pChannels - 1). defaultMax is pow2.
  return userOptedHigher ? pow2Down(std::min((int)userMaxP2pParam, (int)MAXCHANNELS)) : defaultMax;
}

// When enabled, caps p2pnChannels to 16 on gfx950 (MI350) for large-scale jobs
// (nNodes >= 16) to reduce P2P CU usage. Disabled by default.
NCCL_PARAM(P2pCuReduceScaleEnable, "P2P_CU_REDUCE_SCALE_ENABLE", 0);
// When set, pick p2pnChannelsPerPeer so that a P2P plan touches every channel
// in the pool: ppp = pow2Down(p2pnChannels / maxP2pPeers), where maxP2pPeers is
// the configured peer limit and defaults to nRanks. The pow2 step keeps the
// per-peer tile a divisor of the pool. Declaring fewer peers than a job actually
// uses deliberately oversubscribes channels across rounds.
// Unset defaults to on for gfx1250, off elsewhere.
RCCL_PARAM(SaturateP2pNChannels, "SATURATE_P2P_NCHANNELS", RCCL_VALUE_UNSET);
// The gfx1250 CE P2P path allocates one staging buffer and event ring per channel;
// its connections share one stream per proxy thread. Capping channels limits VMM
// resources and avoids over-subscribing SDMA queues.
RCCL_PARAM(P2pCeChannelsPerPeer, "P2P_CE_CHANNELS_PER_PEER", 16);
extern int64_t ncclParamWorkArgsBytes();

int rcclP2pCeChannelsPerPeerCap(int current, int pool, bool isGfx1250, bool useMemcpy, int64_t configuredCap) {
  if (!isGfx1250 || !useMemcpy || configuredCap <= 0 || pool <= 0) return current;
  int cap = pow2Down((int)std::min<int64_t>(configuredCap, pool));
  return std::min(current, std::max(1, cap));
}

ncclResult_t ncclTopoComputeP2pChannelsPerPeer(struct ncclComm* comm) {
  int g = 0;
  while (comm->topo->nodes[GPU].nodes[g].gpu.rank != comm->rank) g++;
  if (g == comm->topo->nodes[GPU].count) return ncclInternalError;

  int minChannels = MAXCHANNELS;
  for (int r = 0; r < comm->nRanks; r++) {
    int nChannels;
    NCCLCHECK(ncclTopoGetNchannels(comm, g, r, &nChannels));
    if (nChannels >= 0) minChannels = std::min(minChannels, nChannels);
  }
  comm->p2pnChannelsPerPeer = minChannels;
  comm->p2pMaxPeers = (comm->config.maxP2pPeers == NCCL_CONFIG_UNDEF_INT) ? comm->nRanks : comm->config.maxP2pPeers;
  return ncclSuccess;
}

// RCCL: true when no pair of local GPUs is connected by XGMI (PCIe-only GPUs).
static ncclResult_t rcclTopoNoXgmiGpus(struct ncclTopoSystem* system, bool* noXgmi) {
  *noXgmi = true;
  for (int i = 0; i < system->nodes[GPU].count && *noXgmi; i++) {
    for (int j = 0; j < system->nodes[GPU].count && *noXgmi; j++) {
      if (i == j) continue;
      bool isXGMI;
      NCCLCHECK(ncclTopoGetLinkType(system, system->nodes[GPU].nodes[i].gpu.dev,
                                    system->nodes[GPU].nodes[j].gpu.dev, &isXGMI));
      if (isXGMI) *noXgmi = false;
    }
  }
  return ncclSuccess;
}

// Single-node, multi-socket AMD x86 (not Zen 1/2) with gfx950 GPUs and no XGMI between them.
// Zen 1/2 keep the 16 GB/s SYS rate, and one CPU node has no SYS link, so neither matches.
// A 2-GPU comm has a single peer and does not collapse, while the cap cuts its busbw, so it does not match either.
// NCCL_MAX_P2P_NCHANNELS left unset: an explicit max is the opt-out from the P2P channel cap.
static ncclResult_t isSingleNodeAMDCPUMultisocketGFX950System(struct ncclComm* comm, bool* match) {
  *match = false;
  int arch, vendor, model;
  NCCLCHECK(ncclTopoCpuType(comm->topo, &arch, &vendor, &model));
  *match = comm->nNodes == 1 && ncclParamMaxP2pNChannels() == -2 && arch == NCCL_TOPO_CPU_ARCH_X86 &&
           vendor == NCCL_TOPO_CPU_VENDOR_AMD && model != NCCL_TOPO_CPU_MODEL_AMD_ZEN12 &&
           comm->topo->nodes[CPU].count > 1 && IsArchMatch(comm->topo->nodes[GPU].nodes[0].gpu.gcn, "gfx950") &&
           comm->nRanks > 2;
  if (*match) NCCLCHECK(rcclTopoNoXgmiGpus(comm->topo, match));
  return ncclSuccess;
}

ncclResult_t ncclTopoComputeP2pChannels(struct ncclComm* comm) {
  if (comm->sharedRes->owner != comm) {
    comm->p2pnChannels = std::min(comm->nChannels, ncclMaxP2pNchannels());
    comm->p2pnChannels =
      std::min(std::max(comm->p2pnChannels, (int)ncclParamMinP2pNChannels()), comm->sharedRes->tpP2pNChannels);
  } else {
    comm->p2pnChannels = std::min(comm->nChannels, ncclMaxP2pNchannels());
    comm->p2pnChannels = std::max(comm->p2pnChannels, (int)ncclParamMinP2pNChannels());
  }

  // comm->p2pnChannelsPerPeer was set by ncclTopoComputeP2pChannelsPerPeer().
  int minChannels = comm->p2pnChannelsPerPeer;
  const bool isGfx1250 = IsArchMatch(comm->topo->nodes[GPU].nodes[0].gpu.gcn, "gfx1250");

  int arch, vendor, model;
  NCCLCHECK(ncclTopoCpuType(comm->topo, &arch, &vendor, &model));
  if (arch == NCCL_TOPO_CPU_ARCH_X86 && vendor == NCCL_TOPO_CPU_VENDOR_INTEL &&
      !(comm->topo->type & RCCL_TOPO_XGMI_ALL)) {
    // Adjust P2P channels on Intel platform
    comm->p2pnChannelsPerPeer = 8;
    comm->p2pnChannels = 8;
  } else if (comm->topo->nodes[GPU].count == comm->topo->nRanks && (comm->topo->type & RCCL_TOPO_4P2H_ROME) &&
             !(comm->topo->type & RCCL_TOPO_GDR_ALL) && !(comm->topo->type & RCCL_TOPO_XGMI_ALL)) {
    // Adjust P2P channels on Rome
    comm->p2pnChannelsPerPeer = 2;
    comm->p2pnChannels =
      std::min(pow2Up(comm->p2pnChannels), pow2Down(ncclDevMaxChannelsForArgsBytes(ncclParamWorkArgsBytes())));
  } else {
    // Round to next pow2 nChannelsPerPeer and nChannels
    comm->p2pnChannelsPerPeer = pow2Up(minChannels);
    // Doubling P2P channels per peer on single node
    if (comm->topo->nodes[GPU].count == comm->topo->nRanks &&
        (IsArchMatch(comm->topo->nodes[GPU].nodes[0].gpu.gcn, "gfx942") ||
         IsArchMatch(comm->topo->nodes[GPU].nodes[0].gpu.gcn, "gfx950") ||
         IsArchMatch(comm->topo->nodes[GPU].nodes[0].gpu.gcn, "gfx1250")))
      comm->p2pnChannelsPerPeer *= 2;
    // p2pnChannels must be >= p2pnChannelsPerPeer: the device-side inverse
    // ncclP2pChannelToPart cannot recover part indices >= nP2pChannels, so
    // higher parts silently alias onto lower ones and produce wrong data
    // (seen on MI455 2x1p1g alltoall when topology fallback yields 2 channels
    // but the gfx1250 single-node doubling above asks for 4 parts per peer).
    //
    // gfx1250 defaults to the full pool so P2P follows the collective channel count.
    // Setting NCCL_MAX_P2P_NCHANNELS is an opt-in to a different upper bound (up to
    // MAXCHANNELS). Otherwise keep the historical 64 cap and the per-arch caps below.
    //
    // Detect the opt-in from the environment, not from the value: the param default is
    // MAXCHANNELS (kept in sync with NCCL), so a value test reads every unset run as an
    // opt-in. pow2Down because ncclP2pChannelForPart masks with (nP2pChannels - 1).
    {
      bool userOptedHigher = false;
      int upper = ncclP2pChannelsUpperBound(comm, &userOptedHigher);
      // When the user set MAX_P2P_NCHANNELS, it is also a downward cap. pow2Up(p2pnChannelsPerPeer)
      // (single-node doubling on gfx942/950/1250) would otherwise raise the pool above a small
      // request such as NCCL_MAX_P2P_NCHANNELS=1. pow2Up of the user max keeps the existing
      // non-pow2 rounding (48 -> 64).
      if (ncclParamMaxP2pNChannels() != -2) {
        int userMax = pow2Up(std::max(1, ncclMaxP2pNchannels()));
        int minP2p = (int)ncclParamMinP2pNChannels();
        if (minP2p > userMax) {
          INFO(NCCL_GRAPH | NCCL_ENV,
               "NCCL_MAX_P2P_NCHANNELS=%d overrides NCCL_MIN_P2P_NCHANNELS=%d; using %d P2P channels",
               (int)ncclParamMaxP2pNChannels(), minP2p, userMax);
        }
        upper = std::min(upper, userMax);
      }
      comm->p2pnChannels = std::min(std::max(pow2Up(comm->p2pnChannels), pow2Up(comm->p2pnChannelsPerPeer)), upper);
      if (!userOptedHigher) {
        // p2pnChannelsPerPeer cannot be greater than MAXCHANNELS
        // Capping the comm->p2pnChannels to 32 for send/recv based collectives on multi-node MI350 (2 and 4 nodes)
        if (((comm->nNodes == 2 && comm->topo->nRanks == 16) || (comm->nNodes == 4 && comm->topo->nRanks == 32)) &&
            (IsArchMatch(comm->topo->nodes[GPU].nodes[0].gpu.gcn, "gfx950")))
          comm->p2pnChannels = std::min(comm->p2pnChannels, 32);
        // Capping the comm->p2pnChannels to 16 for send/recv based collectives with half-subscription (4 GPUs per node) multi-node MI350 (2 and 4 nodes)
        if (((comm->nNodes == 2 && comm->topo->nRanks == 8) || (comm->nNodes == 4 && comm->topo->nRanks == 16)) &&
            (IsArchMatch(comm->topo->nodes[GPU].nodes[0].gpu.gcn, "gfx950")))
          comm->p2pnChannels = std::min(comm->p2pnChannels, 16);
        // Opt-in P2P CU reduction on gfx950 (MI350) at scale: cap p2pnChannels to 16 when nNodes >= 16
        if (ncclParamP2pCuReduceScaleEnable() && comm->nNodes >= 16 &&
            IsArchMatch(comm->topo->nodes[GPU].nodes[0].gpu.gcn, "gfx950"))
          comm->p2pnChannels = std::min(comm->p2pnChannels, 16);
        // Cap p2pnChannels to 4 on single-node PCIe gfx950 with AMD CPUs; a larger pool cuts alltoall/scatter busbw.
        // The cap never goes below p2pnChannelsPerPeer or the user's NCCL_MIN_P2P_NCHANNELS (rounded up
        // to a power of two, as for the pool above), so an explicit MIN is not silently overridden.
        bool capSingleNodePcieGfx950 = false;
        NCCLCHECK(isSingleNodeAMDCPUMultisocketGFX950System(comm, &capSingleNodePcieGfx950));
        if (capSingleNodePcieGfx950) {
          int cap = std::max({4, comm->p2pnChannelsPerPeer, pow2Up((int)ncclParamMinP2pNChannels())});
          if (comm->p2pnChannels > cap) {
            INFO(NCCL_GRAPH | NCCL_INIT, "Capping P2P channels from %d to %d on single-node PCIe gfx950 with AMD CPU",
                 comm->p2pnChannels, cap);
            comm->p2pnChannels = cap;
          }
        }
      }
    }
    comm->p2pnChannelsPerPeer = std::min(comm->p2pnChannelsPerPeer, MAXCHANNELS);
  }
  // Rounding up may exceed maxCTAs, which bounds the grid of every kernel; round down to honor it.
  comm->p2pnChannels = std::min(comm->p2pnChannels, pow2Down(comm->config.maxCTAs));

  // Pick p2pnChannelsPerPeer so a P2P plan tiles the channel pool without wrapping.
  // Saturates gridDim.x for alltoall-style workloads. On by default for gfx1250,
  // which needs the larger per-peer count to use its full pool; opt-in elsewhere.
  int saturateP2p = (int)rcclParamSaturateP2pNChannels();
  if (saturateP2p == RCCL_VALUE_UNSET) {
    saturateP2p = isGfx1250 ? 1 : 0;
  }
  // Divisor for both per-peer heuristics below, resolved from config.maxP2pPeers (or
  // nRanks when unset) by ncclTopoComputeP2pChannelsPerPeer, which init.cc runs first.
  const int maxP2pPeers = comm->p2pMaxPeers;
  if (saturateP2p && maxP2pPeers > 0) {
    int target = std::max(1, comm->p2pnChannels / maxP2pPeers);
    int newPpp = std::min(pow2Down(target), (int)MAXCHANNELS);
    INFO(NCCL_INIT | NCCL_TUNING,
         "RCCL_SATURATE_P2P_NCHANNELS: p2pnChannelsPerPeer %d -> %d (p2pnChannels=%d, maxP2pPeers=%d)",
         comm->p2pnChannelsPerPeer, newPpp, comm->p2pnChannels, maxP2pPeers);
    comm->p2pnChannelsPerPeer = newPpp;
  }
  if (comm->nNodes > 1 && comm->config.nChannelsPerNetPeer == NCCL_CONFIG_UNDEF_INT) {
    // In the case of >1 NVLD (and the user didn't set nChannelsPerNetPeer), the network is the bottleneck.
    // Reduce the number of channels per host to avoid going above p2pnChannels to fit all the peers within a single round.
    INFO(NCCL_INIT, "Tuning P2P operations with maxP2pPeers = %d", maxP2pPeers);
    while (comm->p2pnChannelsPerPeer * divUp(maxP2pPeers, NCCL_MAX_DEV_WORK_P2P_PER_BATCH) >= comm->p2pnChannels &&
           comm->p2pnChannelsPerPeer > 1)
      comm->p2pnChannelsPerPeer /= 2;
    if (rcclUseAinic()) {
      // A single AINIC NIC is only saturated by two net-p2p channels per peer.
      // Restore the pre-2.29 count of max(netCountByBw, nChannelsMax) wherever the channel pool can hold it (was available up to 8 nodes).
      bool atScale = comm->nNodes > 8 && 2 * comm->nRanks > comm->p2pnChannels;
      int nChannelsMax = atScale ? 1 : 2;
      comm->p2pnChannelsPerPeer = std::max(
        comm->p2pnChannelsPerPeer, std::min(std::max(comm->minNetCount, nChannelsMax), comm->p2pnChannels));
    }
  } else {
    comm->p2pnChannelsPerPeer = std::min(comm->p2pnChannelsPerPeer, comm->p2pnChannels);
    // Across compute partitions the on-package fabric is the bottleneck the network is above
    // multi-node, and every peer of a plan puts its channels on it at once. Past the point where
    // the peers fill the channel pool, more channels per peer only adds traffic that conflicts
    // with the other peers', so fit the peers into a single round the way the branch above does
    // for the NICs. On an 8x MI355X node in CPX, 1 GiB alltoall over 64 partitions runs 12.5 GB/s
    // at 8 channels per peer, 15.0 at 4 and 29.6 at 1; over the 8 partitions of one device it
    // runs 74.3 at 64 and 144.8 at 16.
    //
    // Strictly greater, where the branch above is >=, so a plan that exactly fills the pool is
    // left alone instead of halved once more. Exactly full is one round, which is all either loop
    // is after; the >= above goes a step past its own comment, and that step is not free here
    // because it is the case that keeps coming up -- 8 partitions land on 16 channels per peer
    // over 4 rounds and 16 partitions on 8 over 8, both exactly 64. Halving either would cost
    // about a quarter of the bandwidth: 8 partitions run 1 GiB sendrecv at 120.9 GB/s with 16
    // channels per peer and 88.5 with 8. The >= is left as it is because the net-bound branch has
    // its own history and is not what this change is about.
    //
    // Gated on MLOPart because that is the configuration the contention was measured in: a
    // whole-device (SPX) comm has its own per-peer counts and channel pool and is left as it was.
    // Within MLOPart it is not narrowed to CPX, though CPX is where the numbers above come from.
    // The bottleneck is that partitions of one device share one on-package fabric, which is true
    // of DPX and the other XCP modes too; what changes is how many of them there are, and that is
    // already the loop's input. A coarser partitioning has fewer peers per device and so needs
    // fewer rounds to cover them, which is why the loop mostly does not fire there -- it reduces
    // what the peer count says needs reducing rather than assuming a partition size.
    // Decided per communicator rather than per operation because the device recovers a work's
    // part index with comm->p2pnChannelsPerPeer (see sendrecv.h), so the channel stride cannot
    // vary between plans; a workload whose real peers are few declares them through
    // config.maxP2pPeers and keeps its full per-peer count.
    //
    // nNodes is tested here and not left to the else, which is also reached by a multi-node comm
    // whose user pinned nChannelsPerNetPeer -- that pin is the whole reason the branch above
    // declines to run, and ncclTopoGetNchannels() hands it straight back as the count for every
    // remote peer, so halving it here would undo it. Multi-node is the network's bottleneck to
    // size against, not the on-package fabric's.
    if (comm->nNodes == 1 && comm->hasMloPart) {
      while (comm->p2pnChannelsPerPeer * divUp(maxP2pPeers, NCCL_MAX_DEV_WORK_P2P_PER_BATCH) >
               comm->p2pnChannels &&
             comm->p2pnChannelsPerPeer > 1)
        comm->p2pnChannelsPerPeer /= 2;
    }
  }
  // Final safety: arch-specific caps above and the halving loop may still
  // leave p2pnChannelsPerPeer > p2pnChannels (e.g. when the loop bottoms out
  // at 1 but divUp(maxP2pPeers, NCCL_MAX_DEV_WORK_P2P_PER_BATCH) is large, or when
  // a later arch cap shrinks p2pnChannels). Covers the plain ncclP2pChannelToPart
  // bound only. The shift branch (device.h) needs p2pnChannels >> p2pChannelShiftSize;
  // rcclCommSetP2pShiftSize (rccl_wrap.cc), run after this, falls back to bit reversal
  // when that would be smaller than p2pnChannelsPerPeer.
  comm->p2pnChannelsPerPeer = std::min(comm->p2pnChannelsPerPeer, comm->p2pnChannels);

  // Same grow reconciliation as ncclTopoPostset, for p2p channels (the grow path
  // skips the tpP2pNChannels clamp, so arch-specific p2p caps can diverge).
  if (comm->isGrow) {
    NCCLCHECK(ncclTopoReconcileGrowChannels(comm, &comm->p2pnChannels));
    comm->p2pnChannelsPerPeer = std::min(comm->p2pnChannelsPerPeer, comm->p2pnChannels);
  }

  INFO(NCCL_INIT | NCCL_TUNING, "P2P channels: p2pnChannels=%d p2pnChannelsPerPeer=%d maxP2pPeers=%d",
       comm->p2pnChannels, comm->p2pnChannelsPerPeer, maxP2pPeers);

  // Init channels that weren't used so far
  for (int c = comm->nChannels; c < std::max(comm->nChannels, comm->p2pnChannels); c++) NCCLCHECK(initChannel(comm, c));

  return ncclSuccess;
}

ncclResult_t ncclTopoGetNvbGpus(struct ncclTopoSystem* system, int rank, int* nranks, int** ranks) {
  int ngpus = system->nodes[GPU].count;
  NCCLCHECK(ncclCalloc(ranks, ngpus));
  int nvbGpus = 0;
  for (int g = 0; g < ngpus; g++) {
    struct ncclTopoNode* gpu = system->nodes[GPU].nodes + g;
    if (gpu->gpu.rank != rank) continue;
    for (int p = 0; p < ngpus; p++) {
      if (gpu->paths[GPU][p].type == PATH_NVB) {
        (*ranks)[nvbGpus++] = system->nodes[GPU].nodes[p].gpu.rank;
      }
    }
  }
  *nranks = nvbGpus;
  return ncclSuccess;
}

ncclResult_t ncclTopoGetGpuMinPath(struct ncclTopoSystem* system, int type, int* min) {
  int minPath = PATH_SYS;
  for (int i = 0; i < system->nodes[GPU].count; i++) {
    struct ncclTopoLinkList* paths = system->nodes[GPU].nodes[i].paths[type];
    if (paths == NULL) continue;
    for (int j = 0; j < system->nodes[type].count; j++) {
      if (type == GPU && i == j) continue;
      minPath = std::min(minPath, paths[j].type);
    }
  }
  *min = minPath;
  return ncclSuccess;
}

ncclResult_t ncclTopoGetGpuMaxPath(struct ncclTopoSystem* system, int type, int* max) {
  int maxPath = PATH_LOC;
  for (int i = 0; i < system->nodes[GPU].count; i++) {
    struct ncclTopoLinkList* paths = system->nodes[GPU].nodes[i].paths[type];
    if (paths == NULL) continue;
    for (int j = 0; j < system->nodes[type].count; j++) {
      if (type == GPU && i == j) continue;
      maxPath = std::max(maxPath, paths[j].type);
    }
  }
  *max = maxPath;
  return ncclSuccess;
}

// RCCL: worst case over the GPUs of the best path each of them has to a NIC of its own. A PXN
// relay counts as one, since it reaches the NIC through the GPU that owns it, and a single relay
// raises the result for the whole system, so a search bounded by it still reaches the relays.
ncclResult_t ncclTopoGetGpuMaxLocalNetPath(struct ncclTopoSystem* system, int* max) {
  int maxPath = PATH_LOC;
  bool hasPxnRelay = false;

  for (int i = 0; i < system->nodes[GPU].count; i++) {
    struct ncclTopoLinkList* paths = system->nodes[GPU].nodes[i].paths[NET];
    if (paths == NULL) continue;

    int nearest = PATH_DIS;
    for (int n = 0; n < system->nodes[NET].count; n++) {
      nearest = std::min(nearest, paths[n].type);
      if (paths[n].type == PATH_PXN) hasPxnRelay = true;
    }

    // A GPU that reaches no NIC constrains nothing, and would otherwise force PATH_DIS.
    if (nearest == PATH_DIS) continue;

    maxPath = std::max(maxPath, nearest);
  }

  if (hasPxnRelay) maxPath = std::max(maxPath, PATH_PXN);

  *max = maxPath;
  return ncclSuccess;
}

// Check whether the system is all GPUs directly or indirectly connected to each other
// through NVLink and C2C.
ncclResult_t ncclTopoPathAllNVLink(struct ncclTopoSystem* system, int* allNvLink) {
  int maxPath;
  NCCLCHECK(ncclTopoGetGpuMaxPath(system, GPU, &maxPath));
  *allNvLink = maxPath >= PATH_PIX ? 0 : 1;
  return ncclSuccess;
}

// Check whether the system is all GPUs connected directly to each other through NVLink/NVSwitch.
// RCCL: another host's GPUs are only in the system as MNNVL clique peers, which have no topology edge (PATH_DIS)
// and reach each other through fabric memory handles, so only pairs on the same host are checked.
// TODO: Drop the host check once cross-node MNNVL pairs get PATH_NVL from the topology (see ncclTopoTrimSystem).
ncclResult_t ncclTopoPathAllDirectNVLink(struct ncclTopoSystem* system, bool* directNvlink) {
  int maxPath = PATH_LOC;
  for (int i = 0; i < system->nodes[GPU].count; i++) {
    struct ncclTopoNode* gpu = system->nodes[GPU].nodes + i;
    if (gpu->paths[GPU] == NULL) continue;
    for (int j = 0; j < system->nodes[GPU].count; j++) {
      struct ncclTopoNode* peer = system->nodes[GPU].nodes + j;
      if (i == j || NCCL_TOPO_ID_SYSTEM_ID(peer->id) != NCCL_TOPO_ID_SYSTEM_ID(gpu->id)) continue;
      maxPath = std::max(maxPath, gpu->paths[GPU][j].type);
    }
  }
  *directNvlink = maxPath <= PATH_NVL;
  return ncclSuccess;
}

// Check whether we are in a split NVLink situation, with two NVLink domains, not
// connected through NVLink (e.g. QPI).
ncclResult_t ncclTopoSplitNvLink(struct ncclTopoSystem* system, int* splitNvLink) {
  ncclResult_t res = ncclSuccess;
  int nvlDomains = 0;
  int *nvlDomain = NULL, *nvlDomainCount = NULL;
  // Compute NVLink domains
  NCCLCHECKGOTO(ncclCalloc(&nvlDomain, system->nodes[GPU].count), res, exit);
  for (int g = 0; g < system->nodes[GPU].count; g++) nvlDomain[g] = g;
  for (int g = 0; g < system->nodes[GPU].count; g++) {
    struct ncclTopoNode* gpu = system->nodes[GPU].nodes + g;
    int domain = nvlDomain[g];
    for (int p = g + 1; p < system->nodes[GPU].count; p++) {
      if (gpu->paths[GPU][p].type == PATH_NVL) {
        nvlDomain[p] = domain;
      }
    }
  }
  // Compute number of GPUs per NVLink domain.
  NCCLCHECKGOTO(ncclCalloc(&nvlDomainCount, system->nodes[GPU].count), res, exit);
  for (int g = 0; g < system->nodes[GPU].count; g++) {
    nvlDomainCount[nvlDomain[g]]++;
  }
  // Count the number of NVLink domains
  for (int g = 0; g < system->nodes[GPU].count; g++) {
    if (nvlDomainCount[g] > 1) nvlDomains++;
  }
  *splitNvLink = nvlDomains == 2 ? 1 : 0;

exit:
  free(nvlDomain);
  free(nvlDomainCount);
  return res;
}
