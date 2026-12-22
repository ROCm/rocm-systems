/*************************************************************************
 * Copyright (c) 2016-2022, NVIDIA CORPORATION. All rights reserved.
 * Modifications Copyright (c) 2019-2022 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#include "comm.h"
#include "device.h"
#include "graph.h"
#include "transport.h"
#include "trees.h"
#include "rings.h"
#include "topo.h"
#include "bootstrap.h"
#if !defined(TOPO_EXPL)
#include "bootstrap_agree.h"
#endif
#include "rccl_graph_gen.h"

#include <array>
#include <map>
#include <stdio.h>      // For NULL and
#include <stdlib.h>     // For malloc(), calloc(), and free()
#include <stdint.h>     // For uint8_t and other fixed-width types
#include <string.h>     // For memset()
#include <limits.h>     // For INT_MAX

// Allgather *value across the comm and reduce it to the global minimum. Leak-safe
// on the allgather error path. See declaration in graph.h for why grow needs this.
ncclResult_t ncclTopoReconcileGrowChannels(struct ncclComm* comm, int* value) {
#if defined(TOPO_EXPL)
  // topo_expl does not link the bootstrap layer and never grows comms.
  (void)comm;
  (void)value;
  return ncclSuccess;
#else
  return ncclBootstrapAllReduceMin(comm, value);
#endif
}

// Compact tree optimization for sorted domain ordering
NCCL_PARAM(TreeCompact, "TREE_COMPACT", 0);

#include <cmath>

/******************************************************************/
/********************* Internode connection ***********************/
/******************************************************************/
/**
 * ncclTopoPreset: Maps high-level topology graphs to local channel resources.
 *
 * This function bridges the gap between hardware discovery and active communication.
 * It populates the local rank's neighbor info (prev/next for Rings, up/down for Trees)
 * for every communication channel based on pre-calculated optimal paths.
 *
 * PRE-CONDITIONS & ASSUMPTIONS:
 * 1. Topology Detection: The hardware (PCIe/NVLink) must already be scanned into comm->topo.
 * 2. Graph Calculation: graphs[algo]->intra must be pre-populated. This function assumes
 * the 'intra' array contains local global ranks in their optimal traversal order,
 * indexed by [channel * localRanks + i].
 * 3. Rank Identity: comm->rank must be set. The function "finds" itself in the intra
 * list to identify its immediate neighbors.
 * 4. Resource Allocation: comm->channels must be allocated with enough space for
 * channel duplication (typically 2 * nChannels).
 *
 * LOGIC DETAILS:
 * - Intra-node Mapping: Iterates through local GPUs to identify neighbors for Ring,
 * Tree, and CollNet algorithms.
 * - Channel Duplication (Factor of 2): Clones the first N channels into the next N
 * slots. This maximizes bandwidth by utilizing multiple SMs and hardware paths
 * for the same logical operation, pushing utilization closer to physical limits
 * without over-congesting hardware command queues.
 * - NVLS Setup: Identifies unique "Head" ranks for NVLink Switch groups to coordinate
 * multi-GPU data movement.
 *
 * CAVEATS:
 * - Unbalanced Ranks: Assumes 'localRanks' is consistent with the graph's 'intra' layout.
 * - Tree Indexing: If localRanks < 2, ensure treeIntra indices don't overflow.
 * - Scale: Logic is O(nChannels * localRanks).
 *
 * @param comm     [in,out] The local communicator instance.
 * @param graphs   [in,out] Array of pre-computed topology templates (Ring, Tree, NVLS, etc.).
 * @param topoRanks[out] Scratchpad structure to store identified neighbor ranks.
 * @return          ncclSuccess on successful mapping, or internal error on failure.
 */
ncclResult_t ncclTopoPreset(struct ncclComm* comm, struct ncclTopoGraph* (&graphs)[NCCL_NUM_ALGORITHMS],
                            struct ncclTopoRanks* topoRanks) {
  // --- NULL Pointer & Basic State Checks ---
  if (comm == NULL || graphs == NULL || topoRanks == NULL) return ncclInvalidArgument;
  if (comm->topo == NULL) {
    WARN("TopoPreset: Communicator state is incomplete");
    return ncclInternalError;
  }

  int rank = comm->rank;
  int localRanks = comm->topo->nodes[GPU].count;
  int nChannels = comm->nChannels;

  // --- Bounds & Resource Checks ---
  if (nChannels <= 0 || nChannels > MAXCHANNELS) {
    WARN("TopoPreset: invalid nChannels=%d should be [1,%d]", nChannels, MAXCHANNELS);
    return ncclInvalidUsage;
  }

  // Ensure mandatory algorithms are present in the graphs array
  if (!graphs[NCCL_ALGO_RING] || !graphs[NCCL_ALGO_TREE]) {
    WARN("TopoPreset: Required topology graphs (Ring/Tree) are missing");
    return ncclInternalError;
  }

  if (graphs[NCCL_ALGO_RING]->nChannels < nChannels || graphs[NCCL_ALGO_TREE]->nChannels < nChannels) {
    WARN("TopoPreset: graph channel count smaller than comm->nChannels");
    return ncclInternalError;
  }

  if (localRanks <= 0) {
    WARN("TopoPreset: invalid localRanks=%d", localRanks);
    return ncclInternalError;
  }

  ncclResult_t res = ncclSuccess;

  // ---Pre-validation of Rank Presence ---
  // We check the first channel of the Ring to ensure this rank is even part of the plan
  bool rankFound = false;
  int* firstRing = graphs[NCCL_ALGO_RING]->intra;
  for (int i = 0; i < localRanks; i++) {
    if (firstRing[i] == rank) {
      rankFound = true;
      break;
    }
  }
  if (!rankFound) {
    WARN("TopoPreset: Local rank %d not found in intra-node graph. Topology misconfiguration.", rank);
    return ncclInternalError;
  }

  topoRanks->crossNicRing = graphs[NCCL_ALGO_RING]->crossNic;
  topoRanks->nvlsHeadNum = 0;

  const bool isGfx_110x_120x = IsArchMatch(comm->topo->nodes[GPU].nodes[0].gpu.gcn, "gfx110") ||
                               IsArchMatch(comm->topo->nodes[GPU].nodes[0].gpu.gcn, "gfx120");
  const bool p2pDisabled = rcclP2pOff(comm);
  const bool intraGraphGen = rcclParamIntraGraphGen() || (p2pDisabled && isGfx_110x_120x);
  const bool interGraphGen = rcclParamInterGraphGen();
  const bool disableRingDiversity = isGfx_110x_120x && !p2pDisabled;

  // ---- POISONING / INITIALIZATION ---
  // set all the uninitialized topoRanks rank values to -1 , 0 from calloc is ambiguous with rank 0
  for (int c = 0; c < MAXCHANNELS; c++) {
    topoRanks->ringNext[c] = topoRanks->ringPrev[c] = -1;
    topoRanks->ringSend[c] = topoRanks->ringRecv[c] = -1;
    topoRanks->treeToParent[c] = -1;
    topoRanks->treeToChild0[c] = -1;
    topoRanks->treeToChild1[c] = -1;
    topoRanks->nvlsHeads[c] = -1; // Align NVLS with Tree/Ring sentinels

    struct ncclChannel* channel = comm->channels + c;
    channel->ring.prev = channel->ring.next = -1;
    channel->tree.up = -1;
    channel->tree.upIndex = -1;
    channel->collnetChain.up = -1;
    channel->collnetChain.upIndex = -1;
    for (int i = 0; i < NCCL_MAX_TREE_ARITY; i++) {
      channel->tree.down[i] = -1;
      channel->tree.downIndices[i] = -1;
      channel->collnetChain.down[i] = -1;
      channel->collnetChain.downIndices[i] = -1;
    }
    channel->collnetDirect.out = -1;
    channel->collnetDirect.headRank = -1;
    channel->collnetDirect.nHeads = 0;
    channel->collnetDirect.shift = 0;
    for (int i = 0; i < NCCL_MAX_DIRECT_ARITY + 1; i++) channel->collnetDirect.heads[i] = -1;
    for (int i = 0; i < NCCL_MAX_DIRECT_ARITY; i++) {
      channel->collnetDirect.up[i] = -1;
      channel->collnetDirect.down[i] = -1;
    }
  }

  int* localRankOrder = nullptr;
  int* cutIndices = nullptr;
  if ( intraGraphGen ) {
     NCCLCHECKGOTO(ncclCalloc(&localRankOrder, nChannels * localRanks),res,fail);
     NCCLCHECKGOTO(generateRings(localRanks, nChannels, localRankOrder),res,fail);
     for ( int c = 1; c < nChannels ; c++ ) {
      memcpy(graphs[NCCL_ALGO_RING]->intra+c*localRanks, graphs[NCCL_ALGO_RING]->intra, localRanks*sizeof(int));
    }
    if ( interGraphGen ) {
      NCCLCHECKGOTO(ncclCalloc(&cutIndices,nChannels),res,fail);
      findRingCutIndices(nChannels, localRanks, localRankOrder,cutIndices);
    }
  }

  for (int c = 0; c < nChannels; c++) {
    struct ncclChannel* channel = comm->channels + c;

    int* ringIntra = graphs[NCCL_ALGO_RING]->intra + c * localRanks;
    // Permute only when we need diversity in rings
    if ( intraGraphGen && !disableRingDiversity) {
      permute_array_inplace(ringIntra,localRanks,localRankOrder + c*localRanks); 
    }
    int* treeIntra = graphs[NCCL_ALGO_TREE]->intra + c * localRanks;
    int* collNetIntra = graphs[NCCL_ALGO_COLLNET_CHAIN]->intra + c * localRanks;

    for (int i = 0; i < localRanks; i++) {
      if (ringIntra[i] == rank) {
        topoRanks->ringRecv[c] = ringIntra[0];
        topoRanks->ringSend[c] = ringIntra[localRanks - 1];
        topoRanks->ringPrev[c] = (i == 0) ? -1 : ringIntra[i - 1];
        topoRanks->ringNext[c] = (i == localRanks - 1) ? -1 : ringIntra[i + 1];
        if ( intraGraphGen && interGraphGen ) {
          topoRanks->ringRecv[c] = ringIntra[ ( cutIndices[c] + 1 ) % localRanks] ; 
          topoRanks->ringSend[c] = ringIntra[cutIndices[c]];
          topoRanks->ringPrev[c] = ringIntra[ ( localRanks  +  i-1 ) % localRanks];
          topoRanks->ringNext[c] = ringIntra[(i+1) % localRanks];
        }
      }
      if (treeIntra[i] == rank) {
        int parentIndex = 0;
        int child0Index = (graphs[NCCL_ALGO_TREE]->pattern == NCCL_TOPO_PATTERN_TREE) ? 0 : 1;
        int child1Index = (graphs[NCCL_ALGO_TREE]->pattern == NCCL_TOPO_PATTERN_SPLIT_TREE) ? 1 : 0;

        topoRanks->treeToParent[c] = treeIntra[parentIndex];
        topoRanks->treeToChild0[c] = treeIntra[child0Index];
        topoRanks->treeToChild1[c] = treeIntra[child1Index];
        channel->tree.up = i == 0 ? -1 : treeIntra[i - 1];
        channel->tree.upIndex = i == 0 ? -1 : ncclFlowTreeIndexIntra;
        channel->tree.down[0] = i == localRanks - 1 ? -1 : treeIntra[i + 1];
        channel->tree.downIndices[0] = i == localRanks - 1 ? -1 : ncclFlowTreeIndexIntra;
      }
      if (collNetIntra[i] == rank) {
        channel->collnetChain.up = (i == 0) ? comm->nRanks : collNetIntra[i - 1];
        channel->collnetChain.down[0] = (i == localRanks - 1) ? -1 : collNetIntra[i + 1];
      }
    }
  }
  // Duplicate channels trees
  {
    struct ncclChannel* channel0 = comm->channels;
    struct ncclChannel* channel1 = (nChannels > MAXCHANNELS / 2) ? 0 : channel0 + nChannels;
    if (channel1) memcpy(channel1, channel0, nChannels * sizeof(struct ncclChannel));
  }
  // The channel count can change before ncclTopoPostset, which sets the final ring, tree and CollNet chain links on
  // every channel from these nChannels preset channels.
  topoRanks->nChannels = nChannels;

  // Get nvls heads and the number of heads. Duplicate head is not allowed.
  for (int c = 0; c < graphs[NCCL_ALGO_NVLS]->nChannels; ++c) {
    bool addHead = true;
    int* nvlsIntra = graphs[NCCL_ALGO_NVLS]->intra + c * localRanks;

    for (int dup = 0; dup < topoRanks->nvlsHeadNum; dup++) {
      if (topoRanks->nvlsHeads[dup] == nvlsIntra[0]) {
        addHead = false;
        break;
      }
    }
    if (addHead) {
      topoRanks->nvlsHeads[topoRanks->nvlsHeadNum++] = nvlsIntra[0];
    }
  }
  memcpy(comm->nvlsHeads, topoRanks->nvlsHeads, sizeof(int) * topoRanks->nvlsHeadNum);

  free(localRankOrder);
  free(cutIndices);
  return ncclSuccess;

  fail:
    free(localRankOrder);
    free(cutIndices);
    return res;
}

bool isRankHere(const char* s, int start, int end, int rank) {
  if (end <= start || start < 0 || end < 0) return false;
  int num = 0;
  while (start < end) {
    char currChar = s[start];
    if (isdigit(currChar)) {
      num = num * 10 + (currChar - '0');
      if (isdigit(s[start + 1])) {
        start++;
        continue;
      }
    } else if (currChar == '(' || currChar == ')') {
      start++;
      num = 0;
      continue;
    }
    if (num == rank) return true;
    start++;
  }
  return false;
}

ncclResult_t ncclTreeBasePostset(struct ncclComm* comm, struct ncclTopoGraph* treeGraph) {
  int x = 0;
  for (int i = 0; treeGraph->treeBase[i][0] != 0; i++) {
    x = i + 1;
  }
  if (treeGraph->treeBase[0][0] == 0) return ncclSuccess;
  int nChannels = comm->nChannels;
  // int localRanks = comm->topo->nodes[GPU].count; // unused variable - compiler warning
  // new tree
  for (int c = 0; c < nChannels; c++) { // in here
    int buff = c % x;
    char tempString[NCCL_TOPO_MAX_NODES * 4];
    int ko = 0;
    while (treeGraph->treeBase[buff][ko] != 0) {
      tempString[ko] = treeGraph->treeBase[buff][ko];
      ko++;
    }
    tempString[ko] = 0;
    int start = 0;
    int curRank = comm->rank;
    struct ncclChannel* channel = comm->channels + c;
    int end = 0;
    while (tempString[end] != 0) end++;
    int parent = -1;
    // constructing a number from the continuous digits
    while (start < end) {
      int num = 0, num_found = 0;
      start++;
      while (start < end && tempString[start] != '(' && tempString[start] != ')') {
        int num_here = (int)(tempString[start] - '0');
        num = num * 10 + num_here;
        start = start + 1;
        if (tempString[start] == '(' || tempString[start] == ')' || start == end) num_found = 1;
      }
      if (num_found != 0 && num == curRank) {
        channel->tree.up = parent;
        int depth = 0;
        for (int childId = 0; childId < NCCL_MAX_TREE_ARITY; childId++) {
          int or_start = start;
          int child = -1;
          channel->tree.down[childId] = -1;
          if (or_start >= end - 1) continue;
          num = 0;
          or_start++;
          while (tempString[or_start] != 0 && tempString[or_start] != '(' && tempString[or_start] != ')') {
            int num_here = (int)(tempString[or_start] - '0');
            num = num * 10 + num_here;
            or_start++;
          }
          child = num;
          // find next child start
          while (start < end) {
            if (tempString[start] == '(') depth++;
            else if (tempString[start] == ')') depth--;
            if (depth == 0) break; // next child
            start++;
          }
          start++;
          channel->tree.down[childId] = child;
          // get kids, update numbers, get out of this string
        }
        break;
      } else { // go to the next one
        parent = num;
        int start_c = start;
        int end_c = start_c;
        while (end_c < end) {
          int depth = 0;
          while (end_c < end) {
            if (tempString[end_c] == '(') depth++;
            else if (tempString[end_c] == ')') depth--;
            if (depth == 0) break; // next child
            end_c++;
          }
          if (isRankHere(tempString, start_c, end_c, curRank)) {
            start = start_c;
            end = end_c;
            break;
          } else {
            end_c++;
            start_c = end_c;
          }
        }
      }
    }
  }
  return ncclSuccess;
}

/**
 * This is a helper function for debug logs
 *
 * @param comm     [in] ncclComm, read only variable
 * @param ringRecv [in] integer array of size >= MAXCHANNELS*nNodes
 * @param ringSend [in] integer array of size >= MAXCHANNELS*nNodes
 */
static ncclResult_t printRecvSendLocalRanks(const struct ncclComm* comm, const int* ringRecv, const int* ringSend) {
  int nChannels = comm->nChannels;
  int nNodes = comm->nNodes;
  char buff[2048] = "";
  int offset = 0;
  int inc;
  int numChannels = (nChannels > MAXCHANNELS / 2) ? 2 * nChannels : nChannels;

  for (int c = 0; c < numChannels; c++) {
    sprintf(buff + offset, "     %02d%n", c, &inc);
    offset += inc;
  }
  INFO(NCCL_GRAPH, "[RINGS] %s", buff);

  for (int n = 0; n < nNodes; n++) {
    offset = 0;
    for (int c = 0; c < nChannels; c++) {
      int recvRank = comm->rankToLocalRank[ringRecv[c * comm->nNodes + n]];
      int sendRank = comm->rankToLocalRank[ringSend[c * comm->nNodes + n]];
      sprintf(buff + offset, " %02d->%02d%n", recvRank, sendRank, &inc);
      offset += inc;
    }
    INFO(NCCL_GRAPH, "[RINGS] %s", buff);
  }
  return ncclSuccess;
}

/**
 * connectRingsLoadBalanced : Assumes every node has entry and exit ranks (ringRecv[channel][node] and ringSend[channel][node])
 * among all the ranks its holds i.e local ranks. This function internally constructs Walecki + heuristic edge usage
 * based Hamiltonian cycles ( where node in the graph correspond to physical nodes )
 * For example for a 4 node system with 6 channels, we create [[0,2,1,3],[1,0,2,3],[1,2,0,3],[2,0,1,3],[3,0,1,2],[0,3,2,1]] as rings
 * Each of the edge is used twice. This roughly gives Good network load balancing, assuming that all the nodes is P2P connected (via Switch)
 * Iterates over all nodes [0 to nNodes-1]
 */

static ncclResult_t connectRingsLoadBalanced(struct ncclComm* comm, int* ringRecv, int* ringSend, int* ringPrev,
                                             int* ringNext) {
  int nChannels = comm->nChannels;
  int nNodes = comm->nNodes;
  int nRanks = comm->nRanks;
  if (nChannels <= 0 || nNodes <= 0 || nRanks <= 0) return ncclInvalidArgument;
  ncclResult_t res = ncclSuccess;

  // 1. Allocate flat memory for nodeOrder [nChannels * nNodes]
  int* nodeOrder = nullptr;
  NCCLCHECKGOTO(ncclCalloc(&nodeOrder, nChannels * nNodes),res,fail);

  // Note: generateRings needs to handle the flat indexing (c * nNodes + i)
  // 2. Populate the Diverse/Greedy Node Order
  NCCLCHECKGOTO(generateRings(nNodes, nChannels, nodeOrder),res,fail);

  for (int c = 0; c < nChannels; c++) {
    // Correct offsets for global arrays
    int* c_recv = ringRecv + c * nNodes;
    int* c_send = ringSend + c * nNodes;
    int* c_prev = ringPrev + c * nRanks;
    int* c_next = ringNext + c * nRanks;

    // Current channel's node sequence
    int* c_order = nodeOrder + (c * nNodes);

    for (int i = 0; i < nNodes; i++) {
      // Find the physical nodes in the logical ring sequence
      int pNodeIdx = c_order[(i - 1 + nNodes) % nNodes]; // Physical Prev Node ID
      int cNodeIdx = c_order[i]; // Physical Curr Node ID
      int nNodeIdx = c_order[(i + 1) % nNodes]; // Physical Next Node ID

      // Link: Previous Node's EXIT rank -> Current Node's ENTRY rank
      // recv[cNodeIdx] gives the rank on the current node that receives from outside
      c_prev[c_recv[cNodeIdx]] = c_send[pNodeIdx];

      // Link: Current Node's EXIT rank -> Next Node's ENTRY rank
      c_next[c_send[cNodeIdx]] = c_recv[nNodeIdx];
    }
  }

  // 3. Clean up internal allocation
  free(nodeOrder);

  // [RCCL] Print off the recv/send local ranks per node, per channel
  if (comm->rank == 0) {
    printRecvSendLocalRanks(comm, ringRecv, ringSend);
  }

  return ncclSuccess;

  fail:
    free(nodeOrder);
    return res;
}

/**
 * connectRings: Assumes every node has entry and exit (ringRecv[channel][node] and ringSend[channel][node]) rank
 * among all the ranks its holds i.e local ranks. This function assumes node i and ((i + 1) mod nNodes) as logically
 * adjacent and connects previous node exit -> current node entry  and current node exit to next node entry.
 * Iterates over all nodes [0 to nNodes-1]
 */
static ncclResult_t connectRings(struct ncclComm* comm, int* ringRecv, int* ringSend, int* ringPrev, int* ringNext) {
  int nChannels = comm->nChannels;
  int nNodes = comm->nNodes;
  for (int c = 0; c < nChannels; c++) {
    int* recv = ringRecv + c * comm->nNodes;
    int* send = ringSend + c * comm->nNodes;
    int* prev = ringPrev + c * comm->nRanks;
    int* next = ringNext + c * comm->nRanks;
    for (int n = 0; n < nNodes; n++) {
      int recvRank = recv[n];
      int prevSendRank = send[(n - 1 + nNodes) % nNodes];
      prev[recvRank] = prevSendRank;
      int sendRank = send[n];
      int nextRecvRank = recv[(n + 1) % nNodes];
      next[sendRank] = nextRecvRank;
    }
  }

  // [RCCL] Print off the recv/send local ranks per node, per channel
  if (comm->rank == 0) {
    printRecvSendLocalRanks(comm, ringRecv, ringSend);
  }

  return ncclSuccess;
}

static ncclResult_t getIndexes(int* ranks, int* indexes, int nNodes) {
  for (int n = 0; n < nNodes; n++) indexes[n] = ranks[n];
  return ncclSuccess;
}

static ncclResult_t setTreeUp(struct ncclTree* tree, int* indexes, int u, int connectionIndex) {
  if (u == -1) return ncclSuccess;
  tree->up = indexes[u];
  tree->upIndex = connectionIndex;
  return ncclSuccess;
}

static ncclResult_t setTreeDown(struct ncclTree* tree, int* indexes, int d, int connectionIndex) {
  if (d == -1) return ncclSuccess;
  int x = 0;
  while (x < NCCL_MAX_TREE_ARITY && tree->down[x] >= 0) x++;
  if (x == NCCL_MAX_TREE_ARITY) {
    WARN("Internal error : tree already has %d children (%d %d %d)", x, tree->down[0], tree->down[1], tree->down[2]);
    return ncclInternalError;
  }
  tree->down[x] = indexes[d];
  tree->downIndices[x] = connectionIndex;
  return ncclSuccess;
}

NCCL_PARAM(MaxNchannels, "MAX_NCHANNELS", -2);

// MNNVL can be active locally while every inter-node transfer uses NET. Check all ranks,
// since looking only at our own clique could give different channel counts on different ranks.
static bool useMnnvlChannelLimits(const struct ncclComm* comm) {
  if (!comm->MNNVL) return false;
  if (comm->nNodes == 1) return true;

  using FabricId = std::array<unsigned char, NVML_GPU_FABRIC_UUID_LEN>;
  std::map<std::pair<FabricId, unsigned int>, int> firstNode;
  for (int r = 0; r < comm->nRanks; ++r) {
    const auto& fabric = comm->peerInfo[r].fabricInfo;
    FabricId uuid;
    memcpy(uuid.data(), fabric.clusterUuid, uuid.size());
    if (uuid == FabricId{}) continue;
    const auto key = std::make_pair(uuid, comm->p2pCrossClique ? 0u : fabric.cliqueId);
    const int node = comm->rankToNode[r];
    if (firstNode.emplace(key, node).first->second != node) return true;
  }
  return false;
}

// Number of search channels above which connectTrees splits them between the two trees (the first half carries the
// first tree, the second half the second one) instead of using channel c and c + nChannels for the two trees.
// It must match whether ncclTopoPostset doubles the channel count afterwards: channels added by the doubling get no
// link to the other node, and Tree AllReduce is silently wrong.
static int getTreeChannelLimit(const struct ncclComm* comm, bool useMnnvl) {
  const char* gcn = comm->topo->nodes[GPU].nodes[0].gpu.gcn;

  // Keep tree splitting in sync with the 64-channel cap in Postset, including an explicit opt-in.
  if (IsArchMatch(gcn, "gfx1250") && comm->nNodes > 1 && (useMnnvl || ncclParamMaxNchannels() > 64)) {
    return std::min(comm->topo->nodes[GPU].nodes[0].gpu.cu, MAXCHANNELS) / 2;
  }

  // gfx942/gfx950/gfx1250 use the doubled channel limit (2*CHANNEL_LIMIT)
  if (IsArchMatch(gcn, "gfx942") || IsArchMatch(gcn, "gfx950") || IsArchMatch(gcn, "gfx1250")) {
    return 2 * CHANNEL_LIMIT;
  }
  return CHANNEL_LIMIT;
}

static ncclResult_t connectTrees(struct ncclComm* comm, int* treeToParent, int* treeToChild0, int* treeToChild1,
                                 int* treePatterns, bool useMnnvl) {
  const int nChannels = (comm->nChannels > getTreeChannelLimit(comm, useMnnvl)) ? comm->nChannels / 2 : comm->nChannels;
  const int nNodes = comm->nNodes, node = comm->node;
  // Compute tree depth. Not an exact value but a good approximation in most
  // cases
  int depth = comm->nRanks / nNodes - 1 + log2i(nNodes);

  int t0u, t0d0, t0d1, t0ChildType = 0, t1u, t1d0, t1d1, t1ChildType = 0;
  int *ttp, *ttc0, *ttc1;

  // Use compact tree when enabled via NCCL_TREE_COMPACT=1
  const bool useCompactTree = ncclParamTreeCompact();
  if (useCompactTree) {
    NCCLCHECK(ncclGetDtreeCompact(nNodes, node, &t0u, &t0d0, &t0d1, &t0ChildType,
                                   &t1u, &t1d0, &t1d1, &t1ChildType));
    INFO(NCCL_GRAPH, "Using compact tree: nNodes=%d, node=%d", nNodes, node);
  } else {
    NCCLCHECK(ncclGetDtree(nNodes, node, &t0u, &t0d0, &t0d1, &t0ChildType, &t1u, &t1d0, &t1d1, &t1ChildType));
  }
  if (nChannels == comm->nChannels) {
    for (int c = 0; c < nChannels; c++) {
      struct ncclChannel* channel0 = comm->channels + c;
      struct ncclChannel* channel1 = channel0 + nChannels;
      ttp = treeToParent + c * comm->nNodes;
      ttc0 = treeToChild0 + c * comm->nNodes;
      ttc1 = treeToChild1 + c * comm->nNodes;
      if (comm->rank == ttp[node]) {
        NCCLCHECK(setTreeUp(&channel0->tree, t0ChildType == 0 ? ttc0 : ttc1, t0u,
                            t0ChildType == 0 ? ncclFlowTreeIndexChild0 : ncclFlowTreeIndexChild1));
        NCCLCHECK(setTreeUp(&channel1->tree, t1ChildType == 0 ? ttc0 : ttc1, t1u,
                            t1ChildType == 0 ? ncclFlowTreeIndexChild0 : ncclFlowTreeIndexChild1));
      }
      if (comm->rank == ttc0[node]) {
        NCCLCHECK(setTreeDown(&channel0->tree, ttp, t0d0, ncclFlowTreeIndexChild0));
        NCCLCHECK(setTreeDown(&channel1->tree, ttp, t1d0, ncclFlowTreeIndexChild0));
      }
      if (comm->rank == ttc1[node]) {
        NCCLCHECK(setTreeDown(&channel0->tree, ttp, t0d1, ncclFlowTreeIndexChild1));
        NCCLCHECK(setTreeDown(&channel1->tree, ttp, t1d1, ncclFlowTreeIndexChild1));
      }
      if (comm->rank == ttp[node] || comm->rank == ttc0[node] || comm->rank == ttc1[node]) {
        INFO(NCCL_GRAPH, "Tree %d : %d -> %d -> %d/%d/%d", c, channel0->tree.up, comm->rank, channel0->tree.down[0],
             channel0->tree.down[1], channel0->tree.down[2]);
        INFO(NCCL_GRAPH, "Tree %d : %d -> %d -> %d/%d/%d", c + nChannels, channel1->tree.up, comm->rank,
             channel1->tree.down[0], channel1->tree.down[1], channel1->tree.down[2]);
      }
      channel0->tree.depth = channel1->tree.depth = depth;
    }
  } else {
    for (int c = 0; c < nChannels; c++) {
      struct ncclChannel* channel0 = comm->channels + c;
      ttp = treeToParent + c * comm->nNodes;
      ttc0 = treeToChild0 + c * comm->nNodes;
      ttc1 = treeToChild1 + c * comm->nNodes;
      if (comm->rank == ttp[node]) {
        NCCLCHECK(setTreeUp(&channel0->tree, t0ChildType == 0 ? ttc0 : ttc1, t0u,
                            t0ChildType == 0 ? ncclFlowTreeIndexChild0 : ncclFlowTreeIndexChild1));
      }
      if (comm->rank == ttc0[node]) {
        NCCLCHECK(setTreeDown(&channel0->tree, ttp, t0d0, ncclFlowTreeIndexChild0));
      }
      if (comm->rank == ttc1[node]) {
        NCCLCHECK(setTreeDown(&channel0->tree, ttp, t0d1, ncclFlowTreeIndexChild1));
      }
      if (comm->rank == ttp[node] || comm->rank == ttc0[node] || comm->rank == ttc1[node]) {
        INFO(NCCL_GRAPH, "Tree %d : %d -> %d -> %d/%d/%d", c, channel0->tree.up, comm->rank, channel0->tree.down[0],
             channel0->tree.down[1], channel0->tree.down[2]);
      }
      channel0->tree.depth = depth;
    }
    for (int c = nChannels; c < nChannels * 2; c++) {
      struct ncclChannel* channel1 = comm->channels + c;
      ttp = treeToParent + c * comm->nNodes;
      ttc0 = treeToChild0 + c * comm->nNodes;
      ttc1 = treeToChild1 + c * comm->nNodes;
      if (comm->rank == ttp[node]) {
        NCCLCHECK(setTreeUp(&channel1->tree, t1ChildType == 0 ? ttc0 : ttc1, t1u,
                            t1ChildType == 0 ? ncclFlowTreeIndexChild0 : ncclFlowTreeIndexChild1));
      }
      if (comm->rank == ttc0[node]) {
        NCCLCHECK(setTreeDown(&channel1->tree, ttp, t1d0, ncclFlowTreeIndexChild0));
      }
      if (comm->rank == ttc1[node]) {
        NCCLCHECK(setTreeDown(&channel1->tree, ttp, t1d1, ncclFlowTreeIndexChild1));
      }
      if (comm->rank == ttp[node] || comm->rank == ttc0[node] || comm->rank == ttc1[node]) {
        INFO(NCCL_GRAPH, "Tree %d : %d -> %d -> %d/%d/%d", c + nChannels, channel1->tree.up, comm->rank,
             channel1->tree.down[0], channel1->tree.down[1], channel1->tree.down[2]);
      }
      channel1->tree.depth = depth;
    }
  }
  return ncclSuccess;
}

static ncclResult_t connectCollNet(struct ncclComm* comm, struct ncclTopoGraph* collNetGraph) {
  int rank = comm->rank;
  int localRanks = comm->localRanks;
  int nHeads = 0;
  int* heads;
  NCCLCHECK(ncclCalloc(&heads, localRanks));
  // Find all head ranks
  // Head index is always 0
  for (int c = 0; c < collNetGraph->nChannels; c++) {
    int* collNetIntra = collNetGraph->intra + c * localRanks;
    int head = collNetIntra[0];
    for (int h = 0; h < nHeads; h++)
      if (heads[h] == head) head = -1;
    if (head != -1) heads[nHeads++] = collNetIntra[0];
  }
  // For all channels
  for (int c = 0; c < comm->nChannels; c++) {
    struct ncclChannel* channel = comm->channels + c;
    char line[1024];
    sprintf(line, "CollNetDirect channel %d rank %d ", c, rank);
    int nDown = 0;
    for (int i = 0; i < nHeads; i++) {
      if (rank == heads[i]) { // is head
        channel->collnetDirect.headRank = i; // Mark the index for deciding offset in the CUDA kernel
        channel->collnetDirect.out = comm->nRanks; // Set root of collnetDirect to id nranks
        int* collNetIntra = collNetGraph->intra + i * localRanks;
        sprintf(line + strlen(line), "down ");
        for (int r = 0; r < localRanks; r++) {
          if (collNetIntra[r] == rank) continue;
          channel->collnetDirect.down[nDown++] = collNetIntra[r]; // connect to all peers
          sprintf(line + strlen(line), " %d ", collNetIntra[r]);
        }
        sprintf(line + strlen(line), "nDown %d ", nDown);
        break;
      }
    }
    // Connect to all heads
    int nUp = 0;
    sprintf(line + strlen(line), "up ");
    for (int h = 0; h < nHeads; h++) {
      if (rank == heads[h]) continue;
      channel->collnetDirect.up[nUp++] = heads[h];
      sprintf(line + strlen(line), " %d ", heads[h]);
    }
    sprintf(line + strlen(line), "heads ");
    { // heads[] is the list of heads ordered in head order startubg with self
      int h0 = (channel->collnetDirect.headRank == -1) ? 0 : channel->collnetDirect.headRank;
      for (int h1 = 0; h1 < nHeads; h1++) {
        int h = (h0 + h1) % nHeads;
        channel->collnetDirect.heads[h1] = heads[h];
        sprintf(line + strlen(line), " %d ", heads[h]);
      }
    }
    channel->collnetDirect.nHeads = nHeads;
    // nHeads should always be greater than 0.
    // coverity[divide_by_zero]
    channel->collnetDirect.shift =
      (rank % localRanks) % nHeads; // Shift by intraRank so that leaves don't send to same head simultaneously
    channel->collnetDirect.depth = (nUp == 0 && nDown == 0) ? 1 : 2;
    sprintf(line + strlen(line), "nUp %d nHeads %d ", nUp, nHeads);
    sprintf(line + strlen(line), "headRank %d out %d shift %d", channel->collnetDirect.headRank,
            channel->collnetDirect.out, channel->collnetDirect.shift);
    INFO(NCCL_GRAPH, "%s", line);
  }
  free(heads);
  return ncclSuccess;
}

static ncclResult_t connectNvls(struct ncclComm* comm, int* nvlsHeads, int nHeads) {
  int headRank = -1;
  if (nHeads == 0) {
    comm->nvlsChannels = 0;
    return ncclSuccess;
  }

  for (int h = 0; h < nHeads; h++) {
    if (nvlsHeads[h * comm->nNodes + comm->node] == comm->rank) headRank = h;
  }

  for (int c = 0; c < comm->nvlsChannels; c++) {
    struct ncclChannel* channel = comm->channels + c;
    channel->nvls.nHeads = nHeads;
    for (int h = 0; h < nHeads; h++) channel->nvls.up[h] = comm->nRanks + 1 + h;
    for (int h = nHeads; h < NCCL_MAX_NVLS_ARITY; h++) channel->nvls.up[h] = -1;
    channel->nvls.down = comm->nRanks + 1 + headRank;
    channel->nvls.out = -1; // NVLS+SHARP not yet implemented.
    channel->nvls.headRank = headRank;
    channel->nvls.treeUp = channel->nvls.treeDown[0] = channel->nvls.treeDown[1] = channel->nvls.treeDown[2] = -1;
    if (comm->config.collnetEnable && channel->nvls.headRank != -1) channel->nvls.out = comm->nRanks;
  }
  if (comm->nNodes == 1) return ncclSuccess;

  // Connect Trees
  int tree0Parent, tree0Child0, tree0Child1, tree1Parent, tree1Child0, tree1Child1;
  int pc0, pc1; // ignored

  // Use compact tree when enabled via NCCL_TREE_COMPACT=1
  const bool useCompactTree = ncclParamTreeCompact();
  if (useCompactTree) {
    NCCLCHECK(ncclGetDtreeCompact(comm->nNodes, comm->node,
          &tree0Parent, &tree0Child0, &tree0Child1, &pc0,
          &tree1Parent, &tree1Child0, &tree1Child1, &pc1));
  } else {
    NCCLCHECK(ncclGetDtree(comm->nNodes, comm->node,
          &tree0Parent, &tree0Child0, &tree0Child1, &pc0,
          &tree1Parent, &tree1Child0, &tree1Child1, &pc1));
  }

  int* heads = NULL;
  int treeUp[2] = {-1, -1};
  int treeDown0[2] = {-1, -1};
  int treeDown1[2] = {-1, -1};

  if (comm->node == 0) {
    for (int h = 0; h < nHeads; h++) {
      char line[1024];
      sprintf(line, "NVLS Head %2d:", h);
      heads = nvlsHeads + h * comm->nNodes;
      for (int n = 0; n < comm->nNodes && n < 20; n++) {
        sprintf(line + strlen(line), " %2d", heads[n]);
      }
      INFO(NCCL_INIT, "%s", line);
    }
  }

  // Find the heads where I'm the head rank and retain tree up/down
  for (int h = 0; h < nHeads; h++) {
    heads = nvlsHeads + h * comm->nNodes;
    if (heads[comm->node] == comm->rank) {
      treeUp[0] = tree0Parent == -1 ? -1 : heads[tree0Parent];
      treeDown0[0] = tree0Child0 == -1 ? -1 : heads[tree0Child0];
      treeDown1[0] = tree0Child1 == -1 ? -1 : heads[tree0Child1];
      treeUp[1] = tree1Parent == -1 ? -1 : heads[tree1Parent];
      treeDown0[1] = tree1Child0 == -1 ? -1 : heads[tree1Child0];
      treeDown1[1] = tree1Child1 == -1 ? -1 : heads[tree1Child1];
      break;
    }
  }
  // Set prev/next in all channels (NVLS compute channels work
  // orthogonally to NVLS search channels).
  for (int c = 0; c < comm->nvlsChannels; c++) {
    struct ncclChannel* channel = comm->channels + c;
    channel->nvls.treeUp = treeUp[c % 2];
    channel->nvls.treeDown[0] = channel->nvls.down;
    int ix = 1;
    if (treeDown0[c % 2] != -1) channel->nvls.treeDown[ix++] = treeDown0[c % 2];
    if (treeDown1[c % 2] != -1) channel->nvls.treeDown[ix] = treeDown1[c % 2];
  }

  struct ncclNvls* nvls0 = &comm->channels[0].nvls;
  struct ncclNvls* nvls1 = &comm->channels[1].nvls;
  INFO(NCCL_GRAPH, "NVLS Trees : %d/%d/%d->%d->%d %d/%d/%d->%d->%d", nvls0->treeDown[0], nvls0->treeDown[1],
       nvls0->treeDown[2], comm->rank, nvls0->treeUp, nvls1->treeDown[0], nvls1->treeDown[1], nvls1->treeDown[2],
       comm->rank, nvls1->treeUp);
  return ncclSuccess;
}

// Legacy naming
NCCL_PARAM(MinNrings, "MIN_NRINGS", -2);
NCCL_PARAM(MaxNrings, "MAX_NRINGS", -2);
// New naming
NCCL_PARAM(MinNchannels, "MIN_NCHANNELS", -2);

int ncclMinNchannels() {
  int minNchannels = 2;
  if (ncclParamMinNrings() != -2) minNchannels = ncclParamMinNrings();
  if (ncclParamMinNchannels() != -2) minNchannels = ncclParamMinNchannels();
  if (minNchannels > MAXCHANNELS) {
    INFO(NCCL_GRAPH | NCCL_ENV, "User asked for a minimum of %d channels, limiting to %d", minNchannels, MAXCHANNELS);
    minNchannels = MAXCHANNELS;
  }
  if (minNchannels < 0) minNchannels = 0;
  return minNchannels;
}

extern int64_t ncclParamWorkArgsBytes();

int ncclMaxNchannels() {
  int maxNchannels = MAXCHANNELS;
  if (ncclParamMaxNrings() != -2) maxNchannels = ncclParamMaxNrings();
  if (ncclParamMaxNchannels() != -2) maxNchannels = ncclParamMaxNchannels();
  maxNchannels = std::min(maxNchannels, ncclDevMaxChannelsForArgsBytes(ncclParamWorkArgsBytes()));
  if (maxNchannels > MAXCHANNELS) maxNchannels = MAXCHANNELS;
  if (maxNchannels < 1) {
    INFO(NCCL_GRAPH | NCCL_ENV, "User asked for a maximum of %d channels, setting it to 1", maxNchannels);
    maxNchannels = 1;
  }
  return maxNchannels;
}

static int copyChannels(struct ncclComm* comm, int start, int end, int* ringPrev, int* ringNext) {
  int nranks = comm->nRanks;
  int c;
  for (c = start; c < end; c++) {
    memcpy(ringPrev + c * nranks, ringPrev + (c - start) * nranks, nranks * sizeof(int));
    memcpy(ringNext + c * nranks, ringNext + (c - start) * nranks, nranks * sizeof(int));
    memcpy(comm->channels + c, comm->channels + c - start, sizeof(struct ncclChannel));
  }
  return c;
}

void exchangeValues(int* v0, int* v1) {
  int tmp = *v1;
  *v1 = *v0;
  *v0 = tmp;
}

int getTreeNodeParity(int treeDir, int nNodes, int node, bool useCompactTree) {
  if (node == -1) return -1;

  int parentNodes[2], child0Nodes[2], child1Nodes[2], childTypes[2];
  if (useCompactTree) {
    ncclGetDtreeCompact(nNodes, node,
                 &parentNodes[0], &child0Nodes[0], &child1Nodes[0], &childTypes[0],
                 &parentNodes[1], &child0Nodes[1], &child1Nodes[1], &childTypes[1]);
  } else {
    ncclGetDtree(nNodes, node,
                 &parentNodes[0], &child0Nodes[0], &child1Nodes[0], &childTypes[0],
                 &parentNodes[1], &child0Nodes[1], &child1Nodes[1], &childTypes[1]);
  }

  // Uptree and downtree have different parity
  if (parentNodes[treeDir] == -1) return treeDir;

  // Recurse and swap parity if this is child that exits from 2nd intranode rank (childType == 0)
  return ((childTypes[treeDir] + 1) + getTreeNodeParity(treeDir, nNodes, parentNodes[treeDir], useCompactTree)) % 2;
}

// [RCCL] Build rail-optimized trees
ncclResult_t connectRailOptimizedTrees(struct ncclComm* comm, int* treeToParent, int* treeToChild0, int* treeToChild1) {
  INFO(NCCL_GRAPH, "Building rail-optimized trees for %d nodes", comm->nNodes);

  /* Rail-optimized trees are implemented in RCCL via a set of specially crafted complimentary
     pairs of intra-node XGMI paths such that:
        A) Complimentary pairs alternate their first two elements
        B) Cover all the XGMI links exactly once

     E.g: For MI300X
       Path 1A 0 1 2 4 3 6 5 7       Path 2A 2 3 0 5 6 1 7 4
       Path 1B 1 0 4 7 3 5 2 6       Path 2B 3 2 7 0 6 4 1 5
               ^ ^                           ^ ^

       Path 3A 4 5 1 6 0 3 7 2       Path 4A 6 7 5 3 4 0 2 1
       Path 3B 5 4 6 2 0 7 1 3       Path 4B 7 6 3 1 4 2 5 0
               ^ ^                           ^ ^

     Due to the balanced tree pattern, the 1st rank in the Path gets connected to the first
     rank of the path of the left child node, while the 2nd rank in the path connects to the first
     rank of the right child node.

     In order to avoid crossing rails, any time a right child is visited, the channel should
     be swapped:

                             AB              BA
                            /  \            /  \
                           /    \          /    \
                          AB     BA       BA     AB
                         /  \   /  \     / \    /  \
                        AB  BA BA   AB  BA  AB AB   BA
  */

  const int nChannels = (comm->nChannels / 2);
  const int nNodes = comm->nNodes, node = comm->node, rank = comm->rank;
  const int depth = comm->nRanks / nNodes - 1 + log2i(nNodes);
  const int nGpus = comm->topo->nodes[GPU].count;
  struct ncclTopoGraph* treeGraph = &comm->graphs[NCCL_ALGO_TREE];

  // Compute parent/child nodes for this current node, for uptree and downtree
  int parentNodes[2], child0Nodes[2], child1Nodes[2], childTypes[2];

  // Use compact tree when enabled via NCCL_TREE_COMPACT=1
  const bool useCompactTree = ncclParamTreeCompact();
  if (useCompactTree) {
    NCCLCHECK(ncclGetDtreeCompact(nNodes, node,
                                   &parentNodes[0], &child0Nodes[0], &child1Nodes[0], &childTypes[0],
                                   &parentNodes[1], &child0Nodes[1], &child1Nodes[1], &childTypes[1]));
    INFO(NCCL_GRAPH, "Using compact tree (rail-optimized): nNodes=%d, node=%d", nNodes, node);
  } else {
    NCCLCHECK(ncclGetDtree(nNodes, node,
                           &parentNodes[0], &child0Nodes[0], &child1Nodes[0], &childTypes[0],
                           &parentNodes[1], &child0Nodes[1], &child1Nodes[1], &childTypes[1]));
  }

  // Loop over up-tree / down-tree
  for (int treeDir = 0; treeDir < 2; treeDir++) {
    // Collect the parent / child nodes for this tree direction
    int parentNode = parentNodes[treeDir];
    int child0Node = child0Nodes[treeDir];
    int child1Node = child1Nodes[treeDir];

    int* treeToChild = (childTypes[treeDir] == 0) ? treeToChild0 : treeToChild1;

    // Compute the parity for nodes for this tree direction
    int nodeParity = getTreeNodeParity(treeDir, nNodes, node, useCompactTree);
    int parentParity = getTreeNodeParity(treeDir, nNodes, parentNode, useCompactTree);
    int child0Parity = getTreeNodeParity(treeDir, nNodes, child0Node, useCompactTree);
    int child1Parity = getTreeNodeParity(treeDir, nNodes, child1Node, useCompactTree);

    // Loop over pairs of complimentary channels
    for (int ch = 0; ch < nChannels; ch += 2) {
      int ch0 = treeDir * nChannels + ch;
      int ch1 = ch0 + 1;

      ncclChannel* channel[2] = {&comm->channels[ch0], &comm->channels[ch1]};
      channel[0]->tree.depth = channel[1]->tree.depth = depth;

      // Determine ranks that connect to other nodes for each of the two channels
      int rankToParent[2] = {treeToParent[ch0 * nNodes + node], treeToParent[ch1 * nNodes + node]};
      int rankToChild0[2] = {treeToChild0[ch0 * nNodes + node], treeToChild0[ch1 * nNodes + node]};
      int rankToChild1[2] = {treeToChild1[ch0 * nNodes + node], treeToChild1[ch1 * nNodes + node]};

      // All ranks swizzle channels.  This maintains internal rank structures setup during TopoPreset
      if (nodeParity) {
        std::swap(channel[0]->tree, channel[1]->tree);
        std::swap(rankToParent[0], rankToParent[1]);
        std::swap(rankToChild0[0], rankToChild0[1]);
        std::swap(rankToChild1[0], rankToChild1[1]);

        // Swap NICs
        std::swap(treeGraph->inter[ch0 * 2], treeGraph->inter[ch1 * 2]);
        std::swap(treeGraph->inter[ch0 * 2 + 1], treeGraph->inter[ch1 * 2 + 1]);

        // Swap lines
        for (int j = 0; j < nGpus; j++) std::swap(treeGraph->intra[ch0 * nGpus + j], treeGraph->intra[ch1 * nGpus + j]);
      }

      // Connect ranks that connect to other nodes for each of the two channels
      for (int i = 0; i < 2; i++) {
        if (rank == rankToParent[i] && parentNode != -1) {
          // Connect this rank to correct child rank on parent node
          int parentChannel = (parentParity + i) % 2 == 0 ? ch0 : ch1;
          channel[i]->tree.up = treeToChild[parentChannel * nNodes + parentNode];
          channel[i]->tree.upIndex = (childTypes[treeDir] == 0) ? ncclFlowTreeIndexChild0 : ncclFlowTreeIndexChild1;
        }

        if (rank == rankToChild0[i] && child0Node != -1) {
          // Connect this rank to the parent rank on child0 node
          int child0Channel = (child0Parity + i) % 2 == 0 ? ch0 : ch1;
          setTreeDown(&channel[i]->tree, treeToParent + child0Channel * nNodes, child0Node,
                      ncclFlowTreeIndexChild0);
        }

        if (rank == rankToChild1[i] && child1Node != -1) {
          // Connect this rank to the parent rank on child1 node
          int child1Channel = (child1Parity + i) % 2 == 0 ? ch0 : ch1;
          setTreeDown(&channel[i]->tree, treeToParent + child1Channel * nNodes, child1Node,
                      ncclFlowTreeIndexChild1);
        }
        if (rank == rankToParent[i] || rank == rankToChild0[i] || rank == rankToChild1[i]) {
          INFO(NCCL_GRAPH, "Tree %d : %d -> %d -> %d/%d/%d", (i == 0 ? ch0 : ch1), channel[i]->tree.up, rank,
               channel[i]->tree.down[0], channel[i]->tree.down[1], channel[i]->tree.down[2]);
        }
      }
    }
  }
  return ncclSuccess;
}

// Each rank's ncclTopoPreset fills topoRanks->nChannels channels, and the channel count can change before
// ncclTopoPostset. Map every channel of the final count onto those, identically for rings and trees.
static ncclResult_t expandTopoRanks(struct ncclTopoRanks** allTopoRanks, int nranks, int nChannels) {
  for (int r = 0; r < nranks; r++) {
    struct ncclTopoRanks* t = allTopoRanks[r];
    if (t->nChannels <= 0 || t->nChannels > MAXCHANNELS) {
      WARN("TopoPostset: rank %d reported %d preset channels, expected [1,%d]", r, t->nChannels, MAXCHANNELS);
      return ncclInternalError;
    }
    for (int c = t->nChannels; c < nChannels; c++) {
      const int src = c % t->nChannels;
      t->ringRecv[c] = t->ringRecv[src];
      t->ringSend[c] = t->ringSend[src];
      t->ringPrev[c] = t->ringPrev[src];
      t->ringNext[c] = t->ringNext[src];
      t->treeToParent[c] = t->treeToParent[src];
      t->treeToChild0[c] = t->treeToChild0[src];
      t->treeToChild1[c] = t->treeToChild1[src];
    }
    t->nChannels = std::max(t->nChannels, nChannels);
  }
  return ncclSuccess;
}

// Neighbors of `rank` in one intra-node chain row, -1 where it has none. The head's up is `headUp`.
static void intraChainLinks(const int* intra, int localRanks, int rank, int headUp, int* up, int* down) {
  *up = *down = -1;
  for (int i = 0; i < localRanks; i++) {
    if (intra[i] != rank) continue;
    *up = (i == 0) ? headUp : intra[i - 1];
    *down = (i == localRanks - 1) ? -1 : intra[i + 1];
    return;
  }
}

/**
 * Check if search actually filled all requested channels
 * It is expected that these structures are filled by individual ranks followed by bootstrap allgather.
 * gfx1151 having 1-GPU/node communicating via ethernet is special case
 * But call to this function is a safety net for all architectures, and is idempotent, This only
 * handles Ring and Trees
 */
static ncclResult_t repairMissingChannels(struct ncclTopoRanks** allTopoRanks, int nranks, int nChannels) {
  for (int r = 0; r < nranks; r++) {
    for (int c = 1; c < nChannels; c++) {
      // 1. RING REPAIR: Handle uninitialized Ring data
      // Check if current channel is 0 (uninitialized) but Channel 0 has data
      if (allTopoRanks[r]->ringNext[c] == -1 && allTopoRanks[r]->ringPrev[c] == -1) {
        allTopoRanks[r]->ringNext[c] = allTopoRanks[r]->ringNext[0];
        allTopoRanks[r]->ringPrev[c] = allTopoRanks[r]->ringPrev[0];
        allTopoRanks[r]->ringSend[c] = allTopoRanks[r]->ringSend[0];
        allTopoRanks[r]->ringRecv[c] = allTopoRanks[r]->ringRecv[0];
        INFO(NCCL_GRAPH, " ring graph copied from  channel 0 to %d  in repairMissingChannels", c);
      }

      // 2. TREE REPAIR: Trees use -1 as the 'None' sentinel
      if (allTopoRanks[r]->treeToParent[c] == -1 && allTopoRanks[r]->treeToChild0[c] == -1) {
        allTopoRanks[r]->treeToParent[c] = allTopoRanks[r]->treeToParent[0];
        allTopoRanks[r]->treeToChild0[c] = allTopoRanks[r]->treeToChild0[0];
        allTopoRanks[r]->treeToChild1[c] = allTopoRanks[r]->treeToChild1[0];
        INFO(NCCL_GRAPH, " Tree graph copied from  channel 0 to %d in repairMissingChannels", c);
      }
    }
  }
  return ncclSuccess;
}

NCCL_PARAM(UnpackDoubleNChannels, "UNPACK_DOUBLE_NCHANNELS", 1);
RCCL_PARAM(OutputTrees, "OUTPUT_TREES", 0);
NCCL_PARAM(RubinSmBw, "RUBIN_SM_BW", 24);

ncclResult_t ncclTopoPostset(struct ncclComm* comm, int* firstRanks, int* treePatterns,
                             struct ncclTopoRanks** allTopoRanks, int* rings, struct ncclTopoGraph** graphs,
                             struct ncclComm* parent, int nc) {
  // Gather data from all ranks
  ncclResult_t ret = ncclSuccess;
  int *ringRecv = NULL, *ringSend = NULL, *ringPrev = NULL, *ringNext = NULL, *treeToParent = NULL,
      *treeToChild0 = NULL, *treeToChild1 = NULL, *nvlsHeads = NULL;
  int nranks = comm->nRanks;
  int nNodes = comm->nNodes;
  int nChannels = comm->nChannels;
  const bool useMnnvl = useMnnvlChannelLimits(comm);
  int symkNRingChannels = nChannels;
  int symkNTreeChannels;
  int symkNTreeSearchChannels;
  int presetChannels = 0;
  const int localRanks = comm->topo->nodes[GPU].count;
  int minHeadNum = INT_MAX;
  int shared = parent && ncclNvlsTransportEnabled(parent) && parent->shareResources;
  int maxChannels;
  int minNchannels, maxNchannels;
  int duplicateCount = 1;
  int channelMultiplier = 1;
#ifdef ENABLE_WARP_SPEED
  int adjustedMaxNchannels = (int)ncclMaxNchannels(); // has to add it here to avoid GOTO fail label error
  bool userUpdatedMaxChannels = adjustedMaxNchannels != MAXCHANNELS;
  const int wsEnabled = comm->topo->warpSpeedEnabled;
  const bool singleNode = comm->nNodes == 1;
  const bool isGfx950 = IsArchMatch(comm->topo->nodes[GPU].nodes[0].gpu.gcn, "gfx950");
#endif
  const bool isGfx1250 = IsArchMatch(comm->topo->nodes[GPU].nodes[0].gpu.gcn, "gfx1250");
  NCCLCHECK(ncclCalloc(&ringRecv, nNodes * MAXCHANNELS));
  NCCLCHECKGOTO(ncclCalloc(&ringSend, nNodes * MAXCHANNELS), ret, fail);
  NCCLCHECKGOTO(ncclCalloc(&ringPrev, nranks * MAXCHANNELS), ret, fail);
  NCCLCHECKGOTO(ncclCalloc(&ringNext, nranks * MAXCHANNELS), ret, fail);
  NCCLCHECKGOTO(ncclCalloc(&treeToParent, nNodes * MAXCHANNELS), ret, fail);
  NCCLCHECKGOTO(ncclCalloc(&treeToChild0, nNodes * MAXCHANNELS), ret, fail);
  NCCLCHECKGOTO(ncclCalloc(&treeToChild1, nNodes * MAXCHANNELS), ret, fail);
  NCCLCHECKGOTO(ncclCalloc(&nvlsHeads, nNodes * MAXCHANNELS), ret, fail);

  presetChannels = allTopoRanks[comm->rank]->nChannels;
  NCCLCHECKGOTO(expandTopoRanks(allTopoRanks, nranks, nChannels), ret, fail);
  NCCLCHECKGOTO(repairMissingChannels(allTopoRanks, nranks, nChannels), ret, fail);
  // Alternate rings to avoid crossing rails.
  // CrossNic values could be not the same on all nodes as it depends on the number of net devs and the NVLink bandwidth.
  // Therefore, it's only done if the rank obtained a solution with crossNic=2.
  if ((nChannels % 2) == 0 && nChannels > 0) {
    for (int r = 0; r < comm->nRanks; r++) {
      if (allTopoRanks[r]->crossNicRing == 2 && (comm->rankToNode[r] % 2) == 1) {
        // Exchange rings
        for (int c = 0; c < nChannels; c += 2) {
          exchangeValues(allTopoRanks[r]->ringRecv + c, allTopoRanks[r]->ringRecv + (c ^ 1));
          exchangeValues(allTopoRanks[r]->ringSend + c, allTopoRanks[r]->ringSend + (c ^ 1));
          exchangeValues(allTopoRanks[r]->ringPrev + c, allTopoRanks[r]->ringPrev + (c ^ 1));
          exchangeValues(allTopoRanks[r]->ringNext + c, allTopoRanks[r]->ringNext + (c ^ 1));
        }
      }
    }
  }

  for (int c = 0; c < nChannels; c++) {
    for (int n = 0; n < nNodes; n++) {
      int r = firstRanks[n];
      ringRecv[c * nNodes + n] = allTopoRanks[r]->ringRecv[c];
      ringSend[c * nNodes + n] = allTopoRanks[r]->ringSend[c];
      treeToParent[c * nNodes + n] = allTopoRanks[r]->treeToParent[c];
      treeToChild0[c * nNodes + n] = allTopoRanks[r]->treeToChild0[c];
      treeToChild1[c * nNodes + n] = allTopoRanks[r]->treeToChild1[c];
    }
    for (int r = 0; r < nranks; r++) {
      ringPrev[c * nranks + r] = allTopoRanks[r]->ringPrev[c];
      ringNext[c * nranks + r] = allTopoRanks[r]->ringNext[c];
    }
  }

  for (int n = 0; n < nNodes; n++) {
    int r = firstRanks[n];
    if (minHeadNum > allTopoRanks[r]->nvlsHeadNum) minHeadNum = allTopoRanks[r]->nvlsHeadNum;
  }

  for (int c = 0; c < minHeadNum; c++) {
    for (int n = 0; n < nNodes; n++) {
      int r = firstRanks[n];
      nvlsHeads[c * nNodes + n] = allTopoRanks[r]->nvlsHeads[c];
    }
  }

  /**
   * The following if/else assumes cluster is homogeneous w.r.t gfx arch
   * Ideally All the ranks should have consensus on to graphs.
   */
  if (rcclIsGfx1151Gfx117x(comm->topo->nodes[GPU].nodes[0].gpu.gcn) || rcclParamInterGraphGen()) {
    NCCLCHECKGOTO(connectRingsLoadBalanced(comm, ringRecv, ringSend, ringPrev, ringNext), ret, fail);
  } else {
    // Connect rings and trees. This should also duplicate the channels.
    NCCLCHECKGOTO(connectRings(comm, ringRecv, ringSend, ringPrev, ringNext), ret, fail);
  }

  // Intra-node tree and CollNet chain links, for both halves like the rings below; inter-node links are added next.
  // Only this rank reads them, so they come from the graph rows Preset used instead of the AllGather3 payload.
  for (int c = 0; c < nChannels; c++) {
    const int row = (c % presetChannels) * localRanks;
    struct ncclChannel* channel0 = comm->channels + c;
    intraChainLinks(graphs[NCCL_ALGO_TREE]->intra + row, localRanks, comm->rank, -1, &channel0->tree.up,
                    &channel0->tree.down[0]);
    channel0->tree.upIndex = (channel0->tree.up == -1) ? -1 : ncclFlowTreeIndexIntra;
    channel0->tree.downIndices[0] = (channel0->tree.down[0] == -1) ? -1 : ncclFlowTreeIndexIntra;
    intraChainLinks(graphs[NCCL_ALGO_COLLNET_CHAIN]->intra + row, localRanks, comm->rank, comm->nRanks,
                    &channel0->collnetChain.up, &channel0->collnetChain.down[0]);
    if (c + nChannels < MAXCHANNELS) {
      struct ncclChannel* channel1 = channel0 + nChannels;
      channel1->tree.up = channel0->tree.up;
      channel1->tree.upIndex = channel0->tree.upIndex;
      channel1->tree.down[0] = channel0->tree.down[0];
      channel1->tree.downIndices[0] = channel0->tree.downIndices[0];
      channel1->collnetChain.up = channel0->collnetChain.up;
      channel1->collnetChain.down[0] = channel0->collnetChain.down[0];
    }
  }

  // [RCCL] Connect rail-optimized trees
  if (comm->topo->useRailOptimizedTrees) {
    NCCLCHECKGOTO(connectRailOptimizedTrees(comm, treeToParent, treeToChild0, treeToChild1), ret, fail);
  } else {
    NCCLCHECKGOTO(connectTrees(comm, treeToParent, treeToChild0, treeToChild1, treePatterns, useMnnvl), ret, fail);
  }

  // Dump graphviz-friendly trees
  if (rcclParamOutputTrees()) {
    int rank = comm->rank;
    char color[8][16] = {"red", "orange", "yellow", "yellowgreen", "green", "cyan", "deepskyblue", "violet"};

    for (int i = 0; i < comm->nChannels; i++) {
      INFO(NCCL_GRAPH, "[TREE] %d.%d [style=filled, fillcolor=%s]", i, rank, color[rank % comm->localRanks]);
      for (int j = 0; j < 3; j++) {
        if (comm->channels[i].tree.down[j] != -1) {
          bool sameNode = (comm->rankToNode[rank] == comm->rankToNode[comm->channels[i].tree.down[j]]);
          INFO(NCCL_GRAPH, "[TREE] %d.%d->%d.%d [style=%s,width=10,color=%s,label=\"%s\"]", i, rank, i,
               comm->channels[i].tree.down[j], sameNode ? "solid" : "dashed",
               sameNode ? "black" : color[rank % comm->localRanks],
               sameNode ? "" : (std::string("N") + std::to_string(graphs[NCCL_ALGO_TREE]->inter[i * 2 + 1])).c_str());
        }
      }
    }
  }

  // Only use full MAXCHANNELS for gfx942, gfx950, and gfx1250
  // pre-gfx942 GPUs are capped at 2*CHANNEL_LIMIT
  maxChannels = (IsArchMatch(comm->topo->nodes[GPU].nodes[0].gpu.gcn, "gfx942") ||
                 IsArchMatch(comm->topo->nodes[GPU].nodes[0].gpu.gcn, "gfx950") ||
                 IsArchMatch(comm->topo->nodes[GPU].nodes[0].gpu.gcn, "gfx1250")) ?
                  std::min(comm->topo->nodes[GPU].nodes[0].gpu.cu, MAXCHANNELS) :
                  2 * CHANNEL_LIMIT;

  if (IsArchMatch(comm->topo->nodes[GPU].nodes[0].gpu.gcn, "gfx950") && comm->nNodes > 1) {
    int userMax = ncclParamMaxNchannels();
    if (userMax != -2) {
      // Honor NCCL_MAX_NCHANNELS up to MAXCHANNELS (was hard-capped at 64).
      maxChannels = std::max(std::min(userMax, MAXCHANNELS), 1);
      INFO(NCCL_TUNING, "RCCL MaxChannels is capped to: %d", maxChannels);
    }
  }

  // warpSpeed is not applicable to gfx1250 yet
#ifdef ENABLE_WARP_SPEED
  if (!wsEnabled && (graphs[NCCL_ALGO_RING]->nIntraChannels > 0 || comm->nNodes > 1)) {
    maxChannels = std::min(64, maxChannels);
  }
#else
  // Skip the 64-channel cap for gfx1250 single-node P2P and for MNNVL transports.
  // Also skip when the user explicitly raised NCCL_MAX_NCHANNELS past 64 — the
  // request is then taken as an opt-in to the extended upper bound.
  // Otherwise retain the 64-channel cap for gfx1250 multi-node non-MNNVL (NET
  // path) and all other arches. The NET path stays capped until there is
  // multi-node MI450 data showing more than 64 channels is correct and a win.
  {
    int userMax = (int)ncclParamMaxNchannels();
    bool userOptedHigher = (userMax != -2 && userMax > 64);
    if (!userOptedHigher && !useMnnvl && !(isGfx1250 && comm->nNodes == 1) &&
        (graphs[NCCL_ALGO_RING]->nIntraChannels > 0 || comm->nNodes > 1)) {
      maxChannels = std::min(64, maxChannels);
    }
  }
#endif
  // Duplicate ringPrev/ringNext for ncclBuildRing
  duplicateCount = maxChannels / nChannels;
  if (duplicateCount > 1) {
    int limit = duplicateCount;
    for (int dup = 1; dup < limit; ++dup) {
      memcpy(ringPrev + dup * nChannels * nranks, ringPrev, nChannels * nranks * sizeof(int));
      memcpy(ringNext + dup * nChannels * nranks, ringNext, nChannels * nranks * sizeof(int));
    }
  }
  // Get number of channels after duplication
#ifdef ENABLE_WARP_SPEED
  channelMultiplier = comm->warpSpeedChannelMultiplier = wsEnabled ? rcclGetMaxWarpsPerBlock(comm) : 1;
  if (wsEnabled) {
    nc = rcclWarpSpeedComputeNChannels(comm, nc, channelMultiplier, maxChannels, adjustedMaxNchannels,
                                       userUpdatedMaxChannels);
  } else {
    maxChannels = std::min(
      (singleNode ? (isGfx950 ? RCCL_MI3XX_MAX_SINGLE_NODE_CHANNELS * 2 : RCCL_MI3XX_MAX_SINGLE_NODE_CHANNELS) :
                    RCCL_MI3XX_MAX_MULTI_NODE_CHANNELS),
      maxChannels);
    maxNchannels = std::min((int)ncclMaxNchannels(), maxChannels);
    nc = std::min(maxNchannels / comm->nChannels, nc);
    nc *= comm->nChannels;
  }
#else
  maxNchannels = std::min((int)ncclMaxNchannels(), maxChannels);
  nc = std::min(maxNchannels / comm->nChannels, nc);
  nc *= comm->nChannels;
#endif
  // Set ring prev/next for my rank
  for (int c = 0; c < nChannels; c++) {
    struct ncclChannel* channel0 = comm->channels + c;
    struct ncclChannel* channel1 = channel0 + nChannels;
    channel0->ring.prev = ringPrev[c * nranks + comm->rank];
    channel0->ring.next = ringNext[c * nranks + comm->rank];

    if (c + nChannels < MAXCHANNELS) {
      channel1->ring.prev = channel0->ring.prev;
      channel1->ring.next = channel0->ring.next;
    }
  }

  // The second tree is distinct, while the corresponding rings are copies.
  symkNTreeSearchChannels = nChannels;
  nChannels = comm->nChannels = std::min(maxChannels, (nChannels <= maxChannels / 2) ? nChannels * 2 : nChannels);
  symkNTreeChannels = nChannels;

  // Setup CollNet
  if (comm->config.collnetEnable) {
    struct ncclTopoGraph* collNetChainGraph = graphs[NCCL_ALGO_COLLNET_CHAIN];
    // Add more channels to saturate intra-node bandwidth, except the 1 PPN case
    if (collNetChainGraph->bwIntra > collNetChainGraph->bwInter && comm->nRanks > comm->nNodes) {
      int collNetNchannels = std::min(maxChannels, nChannels + nChannels / 2);
      nChannels = comm->nChannels = copyChannels(comm, nChannels, collNetNchannels, ringPrev, ringNext);
    }

    for (int c = 0; c < comm->nChannels; c++) {
      comm->channels[c].collnetChain.depth = comm->nRanks / comm->nNodes;
    }

    if (comm->maxLocalRanks <= NCCL_MAX_DIRECT_ARITY + 1) {
      NCCLCHECKGOTO(connectCollNet(comm, graphs[NCCL_ALGO_COLLNET_DIRECT]), ret, fail);
    }
  }

  // Add compute channels until each CTA carries at most the configured bandwidth.
  // [RCCL] RUBIN_AND_LATER() is an NVIDIA compute-capability test that also matches AMD gfx11xx/gfx1250 values.
#if !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
  if (RUBIN_AND_LATER(comm->minCompCap)) {
    int totalBw = std::ceil(graphs[NCCL_ALGO_RING]->nChannels * graphs[NCCL_ALGO_RING]->bwIntra);
    int bwPerCta = std::max(1, (int)ncclParamRubinSmBw());
    while (nChannels < DIVUP(totalBw, bwPerCta) && nChannels < MAXCHANNELS) {
      nChannels = comm->nChannels =
        copyChannels(comm, nChannels, std::min(MAXCHANNELS, nChannels * 2), ringPrev, ringNext);
    }
  } else
#endif
  // Use 4 compute channels per search channel to reach peak BW on <8 PPN
  if (comm->minCompCap >= 90 && comm->nNodes > 1 && graphs[NCCL_ALGO_RING]->bwIntra > 45.0 &&
      2 * nChannels <= maxChannels) {
    nChannels = comm->nChannels = copyChannels(comm, nChannels, 2 * nChannels, ringPrev, ringNext);
  }
  graphs[NCCL_ALGO_RING]->nCtasPerChannel = DIVUP(nChannels, graphs[NCCL_ALGO_RING]->nChannels);
  graphs[NCCL_ALGO_TREE]->nCtasPerChannel = DIVUP(nChannels, graphs[NCCL_ALGO_TREE]->nChannels);

  // Double the number of channels when using unpack networking (greater than 1 node)
  // We won't automatically double past 16 channels, users can specify 32 if they want
  if (comm->netDeviceType == NCCL_NET_DEVICE_UNPACK && comm->nNodes > 1 && nChannels < 16 &&
      ncclParamUnpackDoubleNChannels()) {
    nChannels = comm->nChannels = copyChannels(comm, nChannels, 2 * nChannels, ringPrev, ringNext);
  }

  minNchannels = ncclMinNchannels();
  if (comm->nNodes > 1 && !useMnnvl) {
    // Was hard-capped at 64; lift to MAXCHANNELS so multi-node runs can opt
    // into the extended channel range via NCCL_MIN_NCHANNELS.
    minNchannels = std::min((int)MAXCHANNELS, minNchannels);
  }
  // gfx1250 can support high channel counts with fewer than 8 GPUs;
  // skip the nRanks < 8 clamp so NCCL_MIN_NCHANNELS is respected.
  if (comm->nRanks < 8 && 64 < minNchannels && !useMnnvl && !isGfx1250) {
    minNchannels = 2;
    WARN("NCCL_MIN_NCHANNELS set by environment is ignored due to less than 8 GPUs.");
  }
  if (minNchannels > maxChannels) {
    minNchannels = 2;
    WARN("NCCL_MIN_NCHANNELS set by environment is ignored due to greater than max allowed %d channels.", maxChannels);
  }

  // Honor NCCL_MIN_NRINGS/NCCL_MAX_NRINGS.
  // We permit combining max, then min, to only use the first channels, then duplicate them.
  if (comm->sharedRes->owner != comm) {
    /* child comm #channels cannot exceed top parent #channels. */
    nChannels = comm->nChannels =
      std::min(std::min(std::min(ncclMaxNchannels() * channelMultiplier, nChannels), comm->config.maxCTAs),
               comm->sharedRes->tpNChannels);
    symkNRingChannels = std::min(symkNRingChannels, nChannels);
    symkNTreeChannels = std::min(symkNTreeChannels, nChannels);
    // Bound the re-expansion target by maxCTAs (and the parent's tpNChannels) so the bandwidth channel count (nc) cannot exceed a user-requested maxCTAs.
    nChannels = comm->nChannels = copyChannels(comm, nChannels,
                                               std::min(std::min(comm->config.maxCTAs, comm->sharedRes->tpNChannels),
                                                        std::max(minNchannels, std::max(nc, comm->config.minCTAs))),
                                               ringPrev, ringNext);
  } else {
    nChannels = comm->nChannels =
      std::min(std::min(ncclMaxNchannels() * channelMultiplier, nChannels), comm->config.maxCTAs);
    symkNRingChannels = std::min(symkNRingChannels, nChannels);
    symkNTreeChannels = std::min(symkNTreeChannels, nChannels);
    // Bound the re-expansion target by maxCTAs so the bandwidth channel count (nc) cannot exceed a user-requested maxCTAs. No-op when maxCTAs is unset.
    nChannels = comm->nChannels =
      copyChannels(comm, nChannels,
                   std::min(comm->config.maxCTAs, std::max(minNchannels, std::max(nc, comm->config.minCTAs))), ringPrev,
                   ringNext);
  }

  if (comm->isGrow) {
    NCCLCHECKGOTO(ncclTopoReconcileGrowChannels(comm, &comm->nChannels), ret, fail);
    nChannels = comm->nChannels;
    symkNRingChannels = std::min(symkNRingChannels, nChannels);
    symkNTreeChannels = std::min(symkNTreeChannels, nChannels);
  }

  comm->collChannels = comm->nChannels;
#if CUDART_VERSION >= 12010
  // Support maximal channel usage for aggregation
  if (shared && comm->nvlsChannels > parent->nvlsResources->nChannels) {
    comm->nvlsChannels = parent->nvlsResources->nChannels;
  }
  NCCLCHECKGOTO(connectNvls(comm, nvlsHeads, minHeadNum), ret, fail);
#endif
  if (shared && comm->nChannels > parent->sharedRes->tpNChannels) {
    nChannels = comm->nChannels = parent->sharedRes->tpNChannels;
    symkNRingChannels = std::min(symkNRingChannels, nChannels);
    symkNTreeChannels = std::min(symkNTreeChannels, nChannels);
    comm->collChannels = std::min(comm->collChannels, comm->nChannels);
  }

  // Create rings array and check all is fine
  NCCLCHECKGOTO(rcclBuildRings(nChannels, rings, comm->rank, comm->nRanks, ringPrev, ringNext), ret, fail);
  comm->symkState.genkComm.nRingChannels = symkNRingChannels;
  comm->symkState.genkComm.nTreeChannels = symkNTreeChannels;
  comm->symkState.genkComm.nTreeSearchChannels = std::min(symkNTreeSearchChannels, symkNTreeChannels);

exit:
  free(ringRecv);
  free(ringSend);
  free(ringPrev);
  free(ringNext);
  free(treeToParent);
  free(treeToChild0);
  free(treeToChild1);
  free(nvlsHeads);
  return ret;
fail:
  goto exit;
}
