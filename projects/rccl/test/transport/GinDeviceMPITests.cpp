/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// MPI tests for the device-side GIN proxy backend. Each test launches a real
// gin.{put|putValue|waitSignal|...} kernel against a real proxy thread + IB,
// and validates the wire-level result on the receiving rank.
//
// GIN_PROXY_NTHREADS (AICOMRCCL-2017 / NVIDIA/nccl#2279): re-run this file with
// NCCL_GIN_TYPE=2 and NCCL_GIN_PROXY_NTHREADS=1, then 2, then 4. Recycle_* and
// SplitShare_SecondDevCommPut cover the multi-thread lifecycle; they skip on
// Anvil/rocSHMEM GDA where host progress threads are never spawned.

#include "DevrWindowTestHelpers.hpp"
#include "MPIHelpers.hpp"
#include "MPITestBase.hpp"
#include "MultiSegmentTestSupport.hpp"
#include "ResourceGuards.hpp"
#include "SymmetricMemPrereq.hpp"
#include "TestChecks.hpp"
#include "algorithms/gin/gin_all_reduce_policy.h"
#include "comm.h"
#include "gin/gin_anvil_reach.h"
#include "graph/topo.h"
#include "rccl_common.h"

#include "nccl_device.h"
// GIN-only backend header; the macro is pinned by test/CMakeLists.txt (see there).
#if NCCL_GIN_ANVIL_SDMA_ENABLE
#include "nccl_device/gin/anvil_sdma/gin_anvil_sdma_device_host_common.h"
#include "nccl_device/gin/anvil_sdma/gin_anvil_sdma_armed.h"
#endif
#ifdef ENABLE_ROCSHMEM_GIN
#include "algorithms/gin/gin_all_gather.h"
#include "gin/gin_anvil_sdma_factory.h"
#include "gin/gin_host_anvil_sdma.h"
#include "gin/gin_type_env.h"
#endif

#include <algorithm>
#include <cctype>
#include <chrono>
#include <array>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <hip/hip_runtime.h>
#include <ios>
#include <numeric>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#ifdef MPI_TESTS_ENABLED

using namespace RCCLTestGuards;

namespace {

std::string ginEnvDisabledReason() {
  if (const char* e = std::getenv("NCCL_GIN_ENABLE"); e && std::strcmp(e, "0") == 0)
    return "GIN explicitly disabled by environment (NCCL_GIN_ENABLE=0)";
  return "";
}

// GIN type requested for this run (proxy / rocshmem-gda / anvil-sdma), 0 if unset.
int requestedGinType() {
  const char* t = std::getenv("NCCL_GIN_TYPE");
  return t ? std::atoi(t) : 0;
}

// Valid NCCL_GIN_TYPE values, derived from the enum so the numbers stay correct
// if the type numbering ever changes.
std::string ginTypeUsage() {
  return "required NCCL_GIN_TYPE=" +
         std::to_string(NCCL_NET_DEVICE_GIN_PROXY) + " [proxy], " +
         std::to_string(NCCL_NET_DEVICE_GIN_ROCSHMEM_GDA) + " [rocshmem-gda] or " +
         std::to_string(NCCL_NET_DEVICE_GIN_ANVIL_SDMA) + " [anvil-sdma]";
}

std::string ginTypeReason() {
  const char* ginType = std::getenv("NCCL_GIN_TYPE");
  if (!ginType)
    return "GIN type not set (" + ginTypeUsage() + ")";
  int t = requestedGinType();
  if (t != NCCL_NET_DEVICE_GIN_PROXY && t != NCCL_NET_DEVICE_GIN_ROCSHMEM_GDA &&
      t != NCCL_NET_DEVICE_GIN_ANVIL_SDMA)
    return std::string("Invalid GIN type: ") + ginType + " (" + ginTypeUsage() + ")";
  return "";
}

std::string cuMemReason() { return symmetricMemEnvAndRuntimeSkipReason(); }

// Number of MPI ranks co-located on this rank's node.
int nodeLocalRanks() {
  MPI_Comm nodeComm;
  MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &nodeComm);
  int n = 0;
  MPI_Comm_size(nodeComm, &n);
  MPI_Comm_free(&nodeComm);
  return n;
}

// Collective topology check: every rank receives the same verdict, so an
// uneven placement cannot make one node skip while another enters NCCL setup.
bool uniformNodeLocalRanks(int* ranksPerNode) {
  int local = nodeLocalRanks();
  int minimum = local;
  int maximum = local;
  MPI_Allreduce(MPI_IN_PLACE, &minimum, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
  MPI_Allreduce(MPI_IN_PLACE, &maximum, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
  if (ranksPerNode) *ranksPerNode = minimum;
  return minimum == maximum;
}

// Single-node runs need intranet mode -- otherwise the topology pruner
// removes the NET node and GIN has no path to bind.
std::string intranetReason() {
  int worldSize = 0;
  MPI_Comm_size(MPI_COMM_WORLD, &worldSize);
  if (nodeLocalRanks() != worldSize) return "";
  // anvil-sdma works single-node without intranet mode
  if (requestedGinType() == NCCL_NET_DEVICE_GIN_ANVIL_SDMA) return "";
  const char* intra = std::getenv("RCCL_ENABLE_INTRANET");
  if (!intra || std::strcmp(intra, "1") != 0)
    return "Intranet mode required for single-node run (RCCL_ENABLE_INTRANET=1)";
  return "";
}

// Skip if all ranks share a node -- IB would silently loopback.
std::string crossNodeReason() {
  int worldSize = 0;
  MPI_Comm_size(MPI_COMM_WORLD, &worldSize);
  if (nodeLocalRanks() == worldSize)
    return "Cross-node test requires ranks on >=2 physical nodes";
  return "";
}

// A run that asks for an MI450 fabric pod: both pod opt-ins set, so Anvil SDMA may span hosts.
bool anvilPodRunRequested() {
  auto isOne = [](const char* name) {
    const char* v = std::getenv(name);
    return v != nullptr && std::strcmp(v, "1") == 0;
  };
  return isOne("RCCL_GIN_ANVIL_FABRIC_POD") && isOne("RCCL_GIN_ANVIL_FABRIC_MEM");
}

// anvil-SDMA is a single-node backend. Skip (rather than fail/hang) if it is
// accidentally launched with ranks spanning more than one physical node.
std::string anvilSingleNodeReason() {
  if (requestedGinType() != NCCL_NET_DEVICE_GIN_ANVIL_SDMA) return "";
  int worldSize = 0;
  MPI_Comm_size(MPI_COMM_WORLD, &worldSize);
  if (nodeLocalRanks() != worldSize)
    return "anvil-SDMA is a single-node backend; skipping multi-node run";
  return "";
}

// AICOMRCCL-3417: NCCL_GIN_TYPE must be unset so Anvil SDMA and PROXY are both eligible.
std::string mixedBackendTwoNodeSkipReason() {
  std::string local = ginEnvDisabledReason();
  if (local.empty()) local = cuMemReason();
#ifndef ENABLE_ROCSHMEM_GIN
  if (local.empty()) local = "Requires ENABLE_ROCSHMEM_GIN";
#else
  if (local.empty() && gin_anvil_sdma_probe() <= 0)
    local = "Requires Anvil SDMA (gin_anvil_sdma_probe)";
#endif
  // Presence, not value: ginAnvilInit rejects an empty NCCL_GIN_TYPE.
  if (local.empty() && std::getenv("NCCL_GIN_TYPE"))
    local = "Requires NCCL_GIN_TYPE to be unset";
  // crossNodeReason splits MPI_COMM_TYPE_SHARED. Every rank must call it.
  std::string cross = crossNodeReason();
  if (local.empty()) local = std::move(cross);
  return mpiCoordinatedSkipReason(!local.empty(), local.empty() ? nullptr : local.c_str());
}

// Unlike anvilSingleNodeReason() above, this applies on every backend: the
// fence-visibility tests pair each rank with one peer and read back the peer's
// write, so they are only meaningful with all ranks on one node.
std::string singleNodeReason() {
  int worldSize = 0;
  MPI_Comm_size(MPI_COMM_WORLD, &worldSize);
  if (nodeLocalRanks() != worldSize)
    return "Single-node test requires all ranks on one physical node";
  return "";
}

// First failing prerequisite, or "" if all met.
std::string ginProxyTestSkipReason() {
  for (auto check : {ginEnvDisabledReason, ginTypeReason, cuMemReason, intranetReason,
                     anvilSingleNodeReason}) {
    if (auto reason = check(); !reason.empty()) return reason;
  }
  return "";
}

// For runs that need anvil-sdma and the proxy active together: a set NCCL_GIN_TYPE
// filters out all but one backend type, and anvil-sdma is single-node only.
std::string ginMixedBackendSkipReason() {
  const char* ginType = std::getenv("NCCL_GIN_TYPE");
  if (ginType && ginType[0])
    return "Requires NCCL_GIN_TYPE unset so anvil-sdma and the proxy are both active";
  for (auto check : {ginEnvDisabledReason, cuMemReason, singleNodeReason}) {
    if (auto reason = check(); !reason.empty()) return reason;
  }
  return "";
}

#ifdef ENABLE_ROCSHMEM_GIN
uint64_t listedGinTypes() {
  uint64_t listed = 0;
  if (const char* list = std::getenv("RCCL_GIN_TYPE_LIST")) ncclGinParseTypeList(list, &listed);
  return listed;
}

bool ginTypeListed(uint64_t listed, ncclGinType_t type) { return (listed >> type) & 1; }

// AICOMRCCL-3418: single-node Anvil SDMA, and NIC backends on one node need intranet mode.
std::string gdaAlongsideSkipReason() {
  std::string local = ginEnvDisabledReason();
  if (local.empty()) local = cuMemReason();
  if (local.empty() && ncclGinTypeEnv())
    local = "Requires NCCL_GIN_TYPE unset so RCCL_GIN_TYPE_LIST selects the backends";
  const uint64_t listed = listedGinTypes();
  if (local.empty() && (!ginTypeListed(listed, NCCL_GIN_TYPE_ROCSHMEM_GDA) ||
                        !(ginTypeListed(listed, NCCL_GIN_TYPE_ANVIL_SDMA) ||
                          ginTypeListed(listed, NCCL_GIN_TYPE_PROXY))))
    local = "Requires RCCL_GIN_TYPE_LIST to list rocSHMEM GDA (6) with Anvil SDMA (7) and/or the proxy (2)";
  // Both split MPI_COMM_TYPE_SHARED, so every rank calls them.
  std::string single = singleNodeReason();
  std::string intranet = intranetReason();
  if (local.empty() && ginTypeListed(listed, NCCL_GIN_TYPE_ANVIL_SDMA)) local = std::move(single);
  if (local.empty()) local = std::move(intranet);
  return mpiCoordinatedSkipReason(!local.empty(), local.empty() ? nullptr : local.c_str());
}
#endif

// Host progress threads exist only on the PROXY backend.
std::string proxyNthreadsSkipReason() {
  if (auto reason = ginProxyTestSkipReason(); !reason.empty()) return reason;
  if (requestedGinType() != NCCL_NET_DEVICE_GIN_PROXY)
    return "GIN_PROXY_NTHREADS is a host-proxy feature (NCCL_GIN_TYPE=" +
           std::to_string(NCCL_NET_DEVICE_GIN_PROXY) + ")";
  return "";
}

// GIN_PROXY_POLL_BATCH and the aggregation hint exist only on the PROXY backend.
std::string proxyPollBatchSkipReason() {
  if (auto reason = ginProxyTestSkipReason(); !reason.empty()) return reason;
  if (requestedGinType() != NCCL_NET_DEVICE_GIN_PROXY)
    return "GIN_PROXY_POLL_BATCH is a host-proxy feature (NCCL_GIN_TYPE=" +
           std::to_string(NCCL_NET_DEVICE_GIN_PROXY) + ")";
  return "";
}

// BarrierFence_* exercises Anvil SDMA queue ordering and proxy per-context state.
// rocSHMEM GDA (NCCL_GIN_TYPE=6) runs the rest of this file but skips these cases.
std::string barrierFenceBackendSkipReason() {
  int t = requestedGinType();
  if (t == NCCL_NET_DEVICE_GIN_PROXY || t == NCCL_NET_DEVICE_GIN_ANVIL_SDMA) return "";
  return "BarrierFence tests target proxy/Anvil SDMA backends (NCCL_GIN_TYPE=" +
         std::to_string(t) + ")";
}

// rocSHMEM GDA traps in ncclGinApi_Get.
std::string getBackendSkipReason() {
  if (requestedGinType() == NCCL_NET_DEVICE_GIN_ROCSHMEM_GDA)
    return "GIN get is not supported by rocSHMEM-GDA (NCCL_GIN_TYPE=" +
           std::to_string(NCCL_NET_DEVICE_GIN_ROCSHMEM_GDA) + ")";
  return "";
}

// Missing, empty, signed, whitespace-prefixed, or overflowing values fall back
// to the compiled default. strtoull skips leading whitespace before it sees a
// sign, so " -1" would otherwise become ULLONG_MAX, and an unchecked overflow
// does the same. Either value silently skips the SDMA-path tests.
size_t anvilSdmaThresholdFromEnv() {
#if !NCCL_GIN_ANVIL_SDMA_ENABLE
  // No backend: callers are SDMA-only skip reasons that never fire here, and the
  // header owning the real default is not included, so return an inactive sentinel.
  return SIZE_MAX;
#else
  const char* e = std::getenv("NCCL_GIN_ANVIL_SDMA_THRESHOLD");
  if (!e || !e[0] || std::isspace(static_cast<unsigned char>(e[0])) || *e == '-')
    return NCCL_GIN_ANVIL_SDMA_THRESHOLD_DEFAULT;
  errno = 0;
  char* end = nullptr;
  unsigned long long v = std::strtoull(e, &end, 10);
  if (end == e || *end != '\0' || errno == ERANGE) return NCCL_GIN_ANVIL_SDMA_THRESHOLD_DEFAULT;
  return static_cast<size_t>(v);
#endif
}

// The GIN-SDMA alltoall exists only on the SDMA backend.
// BarrierFence uses kBytes=4096 to exercise the SDMA queue; a raised
// NCCL_GIN_ANVIL_SDMA_THRESHOLD sends the traffic down the IPC fallback instead.
std::string sdmaBarrierFenceEnvSkipReason() {
  if (requestedGinType() != NCCL_NET_DEVICE_GIN_ANVIL_SDMA) return "";
  constexpr size_t kBarrierFenceBytes = 4096;
  if (anvilSdmaThresholdFromEnv() >= kBarrierFenceBytes)
    return "BarrierFence tests assume NCCL_GIN_ANVIL_SDMA_THRESHOLD is below 4096 bytes";
  return "";
}

// Sub-threshold IPC SignalInc visibility: the payload must be visible as soon as
// waitSignal returns, without a producer Flush. Skip if the put would take SDMA.
std::string sdmaIpcSignalIncEnvSkipReason() {
  if (requestedGinType() != NCCL_NET_DEVICE_GIN_ANVIL_SDMA) return "";
  constexpr size_t kIpcBytes = 64;
  if (anvilSdmaThresholdFromEnv() < kIpcBytes)
    return "BarrierFence IPC SignalInc needs NCCL_GIN_ANVIL_SDMA_THRESHOLD >= 64";
  return "";
}

// AnvilStrongSignal_* needs the payload on the SDMA queue, so it runs only on
// Anvil SDMA and only while its put stays at or above the SDMA threshold.
constexpr size_t kAnvilStrongSignalBytes = 4u << 20;
std::string anvilStrongSignalSkipReason() {
  if (requestedGinType() != NCCL_NET_DEVICE_GIN_ANVIL_SDMA)
    return "AnvilStrongSignal tests target the Anvil SDMA backend (NCCL_GIN_TYPE=" +
           std::to_string(NCCL_NET_DEVICE_GIN_ANVIL_SDMA) + ")";
  if (anvilSdmaThresholdFromEnv() >= kAnvilStrongSignalBytes)
    return "AnvilStrongSignal tests assume NCCL_GIN_ANVIL_SDMA_THRESHOLD is below 4 MiB";
  return "";
}

std::string sdmaInternalA2AEnvSkipReason() {
  if (requestedGinType() != NCCL_NET_DEVICE_GIN_ANVIL_SDMA)
    return "GIN-SDMA alltoall requires NCCL_GIN_TYPE=" +
           std::to_string(NCCL_NET_DEVICE_GIN_ANVIL_SDMA);
  if (const char* e = std::getenv("NCCL_GIN_A2A_ENABLE"); e && std::strcmp(e, "0") == 0)
    return "GIN-SDMA alltoall disabled (NCCL_GIN_A2A_ENABLE=0)";
  // The count sweep needs both thresholds at their defaults: a raised floor drops
  // the smallest count, a raised SDMA cutoff keeps the largest on the LSA kernel.
  if (std::getenv("NCCL_GIN_A2A_MIN_BYTES"))
    return "count sweep assumes the default NCCL_GIN_A2A_MIN_BYTES";
  if (std::getenv("NCCL_GIN_A2A_SDMA_MIN_BYTES"))
    return "SDMA tier coverage assumes the default NCCL_GIN_A2A_SDMA_MIN_BYTES";
  return "";
}

// Comm-side subset of ncclAllToAllGinSdmaEligible in gin_alltoall_sdma.cu, which is
// the source of truth. Skipping keeps an ineligible setup from failing opaquely.
std::string sdmaInternalA2ACommSkipReason(ncclComm_t comm) {
  if (comm->nNodes != 1 || comm->topo->nHosts > 1)
    return "GIN-SDMA alltoall is scaleup on one host only (requires nNodes=1 and nHosts=1)";
  if (!comm->symmetricSupport)
    return "GIN-SDMA alltoall requires symmetric memory support";
  if (comm->globalGinSupport != NCCL_GIN_CONNECTION_FULL)
    return "GIN-SDMA alltoall requires full GIN connectivity";
  return "";
}

std::string sdmaInternalAgEnvSkipReason() {
  if (requestedGinType() != NCCL_NET_DEVICE_GIN_ANVIL_SDMA)
    return "GIN-SDMA allgather requires NCCL_GIN_TYPE=" +
           std::to_string(NCCL_NET_DEVICE_GIN_ANVIL_SDMA);
  if (const char* e = std::getenv("NCCL_GIN_ALLGATHER_ENABLE"); e && std::strcmp(e, "0") == 0)
    return "GIN-SDMA allgather disabled (NCCL_GIN_ALLGATHER_ENABLE=0)";
  if (std::getenv("NCCL_GIN_ALLGATHER_MIN_BYTES"))
    return "count sweep assumes the default NCCL_GIN_ALLGATHER_MIN_BYTES";
  if (std::getenv("NCCL_GIN_ALLGATHER_SDMA_MIN_BYTES"))
    return "SDMA tier coverage assumes the default NCCL_GIN_ALLGATHER_SDMA_MIN_BYTES";
  return "";
}

std::string sdmaInternalAgCommSkipReason(ncclComm_t comm) {
  if (comm->archName == nullptr ||
      (std::strncmp(comm->archName, "gfx950", 6) != 0 && std::strncmp(comm->archName, "gfx1250", 7) != 0))
    return "GIN-SDMA allgather requires gfx950 or gfx1250";
  if (std::strncmp(comm->archName, "gfx1250", 7) == 0) {
    const char* gfx1250 = std::getenv("NCCL_GIN_ALLGATHER_GFX1250_ENABLE");
    if (gfx1250 == nullptr || std::strcmp(gfx1250, "1") != 0)
      return "GIN-SDMA allgather on gfx1250 requires NCCL_GIN_ALLGATHER_GFX1250_ENABLE=1";
  }
  if (comm->nNodes != 1 || comm->topo->nHosts > 1)
    return "GIN-SDMA allgather is scaleup on one host only (requires nNodes=1 and nHosts=1)";
  if (!comm->symmetricSupport)
    return "GIN-SDMA allgather requires symmetric memory support";
  if (comm->globalGinSupport != NCCL_GIN_CONNECTION_FULL)
    return "GIN-SDMA allgather requires full GIN connectivity";
  return "";
}

// Restates ginAnvilUseFabricPod in gin_anvil_reach.cc, which is the source of
// truth, without the two opt-ins. Each condition is one that removes Anvil SDMA
// from a multi-host communicator.
std::string fabricPodMissingReason(ncclComm_t comm) {
  if (comm->MNNVL != 1)
    return "fabric pod requires MNNVL";
  if (comm->clique.size != comm->nRanks)
    return "fabric pod requires one clique covering every rank";
  if (comm->archName == nullptr || std::strncmp(comm->archName, "gfx1250", 7) != 0)
    return "fabric pod requires gfx1250";
  if (!comm->cuMemSupport)
    return "fabric pod requires cuMem on every rank";
  if (comm->nRanks > kGinAnvilMaxRanks)
    return "fabric pod is capped at " + std::to_string(kGinAnvilMaxRanks) + " ranks";
  for (int r = 0; r < comm->nRanks; ++r) {
    if (!comm->peerInfo[r].crossNicSupport)
      return "fabric pod requires cross-NIC GIN on every rank (NCCL_CROSS_NIC=0 makes it rail-connected)";
  }
  return "";
}

std::string sdmaGinAllReduceEnvSkipReason() {
  if (requestedGinType() != NCCL_NET_DEVICE_GIN_ANVIL_SDMA)
    return "GIN-SDMA AllReduce requires NCCL_GIN_TYPE=" +
           std::to_string(NCCL_NET_DEVICE_GIN_ANVIL_SDMA);
  if (const char* e = std::getenv("NCCL_GIN_ALLREDUCE_ENABLE"); e && std::strcmp(e, "0") == 0)
    return "GIN-SDMA AllReduce disabled (NCCL_GIN_ALLREDUCE_ENABLE=0)";
  if (std::getenv("NCCL_ALGO"))
    return "NCCL_ALGO bypasses the GIN-SDMA AllReduce selection";
  return "";
}

// Comm-side subset of ginAllReduceBaseEligible (gfx950; gfx1250 is opt-in and takes GinScatter, not two-shot).
std::string sdmaGinAllReduceCommSkipReason(ncclComm_t comm) {
  if (comm->archName == nullptr || std::strncmp(comm->archName, "gfx950", 6) != 0)
    return "GIN-SDMA two-shot AllReduce runs on gfx950 only (ginAllReduceBaseEligible)";
  if (comm->nNodes != 1 || comm->topo->nHosts > 1)
    return "GIN-SDMA AllReduce is scaleup on one host only (requires nNodes=1 and nHosts=1)";
  if (!comm->symmetricSupport)
    return "GIN-SDMA AllReduce requires symmetric memory support";
  if (comm->globalGinSupport != NCCL_GIN_CONNECTION_FULL)
    return "GIN-SDMA AllReduce requires full GIN connectivity";
  return "";
}

// Initialized reqs with ginConnectionType=FULL; default for all tests here.
ncclDevCommRequirements defaultGinReqs() {
  ncclDevCommRequirements r = NCCL_DEV_COMM_REQUIREMENTS_INITIALIZER;
  r.ginConnectionType = NCCL_GIN_CONNECTION_FULL;
  return r;
}

// Must match the INFO line ncclGinDevCommSetup() emits when a DevComm binds a backend.
std::string ginBackendLogLine(ncclComm_t comm, const ncclGinBackendState& backend) {
  char line[256];
  std::snprintf(line, sizeof(line), "GIN: comm %p rank %d commId 0x%llx using backend %s type %d",
                static_cast<void*>(comm), comm->rank, static_cast<unsigned long long>(comm->commHash),
                backend.ncclGin->name, static_cast<int>(backend.ginType));
  return line;
}

int countOccurrences(const std::string& text, const std::string& needle) {
  int n = 0;
  for (size_t pos = text.find(needle); pos != std::string::npos; pos = text.find(needle, pos + 1)) ++n;
  return n;
}

// Active backend of `type` on `comm`, or nullptr if that type is not active.
const ncclGinBackendState* activeGinBackend(ncclComm_t comm, ncclGinType_t type) {
  const ncclGinState& ginState = comm->ginState;
  for (int i = 0; i < ginState.numActiveBackends; i++) {
    if (ginState.backends[i].ginType == type) return &ginState.backends[i];
  }
  return nullptr;
}

// No-ops on backends other than anvil-sdma. acquire() asserts, so callers wrap
// it in ASSERT_NO_FATAL_FAILURE.
struct SdmaScratchWindow {
  ncclComm_t   comm = nullptr;
  void*        buf  = nullptr;
  ncclWindow_t win  = nullptr;

  ~SdmaScratchWindow() {
    if (win) (void)ncclCommWindowDeregister(comm, win);
    if (buf) (void)ncclMemFree(buf);
  }

  void acquire(ncclComm_t c) {
    if (requestedGinType() != NCCL_NET_DEVICE_GIN_ANVIL_SDMA) return;
    constexpr size_t kBytes = 4 * 1024;
    comm = c;
    ASSERT_MPI_EQ(ncclSuccess, ncclMemAlloc(&buf, kBytes));
    ASSERT_MPI_EQ(ncclSuccess,
        ncclCommWindowRegister(c, buf, kBytes, &win, NCCL_WIN_COLL_SYMMETRIC));
  }
};

// Bounded stream drain: poll with a deadline so a device-side hang becomes a
// reported timeout instead of an infinite hipStreamSynchronize. Returns the
// final stream status so the caller can distinguish the three outcomes:
//   hipSuccess       - stream completed cleanly
//   hipErrorNotReady - deadline elapsed while the stream was still busy (hang)
//   any other error  - a genuine device/launch error, propagated as-is
hipError_t syncStreamWithinTimeout(hipStream_t stream, int seconds) {
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(seconds);
  for (;;) {
    hipError_t q = hipStreamQuery(stream);
    if (q != hipErrorNotReady) return q;  // hipSuccess or a real error
    if (std::chrono::steady_clock::now() >= deadline) return hipErrorNotReady;  // timed out
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }
}
// Multi-context trigger for the Tier-1 *_MultiContext tests. Returns the
// requested context count N (>=2) parsed from NCCL_GIN_NCONTEXTS, clamped to
// NCCL_GIN_MAX_CONTEXTS; returns 0 when the var is unset or <=1 so the caller
// can skip and keep the default suite single-context. NCCL_GIN_NCONTEXTS is the
// same knob the runtime uses to provision contexts, so setting it both triggers
// the test and makes the runtime grant the contexts.
int ginEnvContextCount() {
  const char* e = std::getenv("NCCL_GIN_NCONTEXTS");
  if (!e || !*e) return 0;
  int n = std::atoi(e);
  if (n <= 1) return 0;
  return std::min(n, NCCL_GIN_MAX_CONTEXTS);
}

// Standard single-CTA GIN kernel launch (thread 0 issues, whole CTA waits/flushes).
constexpr int kGinKernelBlocks  = 1;
constexpr int kGinKernelThreads = 32;

// Single-thread GIN kernel launch, for kernels where one thread both issues and
// polls so there is no CTA-wide wait or flush to widen.
constexpr int kGinSingleThreadBlocks  = 1;
constexpr int kGinSingleThreadThreads = 1;

// An LSA team only becomes non-trivial once a node hosts more than one rank; at
// one rank per node it has size 1 and any LSA assertion is vacuous.
constexpr int kMinLsaRanksPerNode = 2;

enum class BarrierFenceOperation : int {
  Put,
  SelfPut,
  Get,
};

enum class GetCompletion : int {
  Flush,
  FlushAsyncWait,
};

enum class DeviceTimeoutCase : int {
  WaitSignal,
  WaitSignalVA,
  WaitCounter,
  Flush,
  FlushAsyncWait,
  AllOps,
};

}  // namespace

// Producer: thread 0 of block 0 issues one put with a SignalInc; CTA flushes.
__global__ void putBasicProducerKernel(
    ncclWindow_t srcWin, size_t srcOff,
    ncclWindow_t dstWin, size_t dstOff,
    size_t bytes, ncclGinSignal_t sigIdx, int peer,
    struct ncclDevComm devComm) {
  ncclGin gin{devComm, /*ginContext=*/0};
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    gin.put(ncclTeamWorld(devComm), peer,
            dstWin, dstOff,
            srcWin, srcOff,
            bytes,
            ncclGin_SignalInc{sigIdx});
  }
  // Drain the posted GFD before the kernel exits.
  gin.flush(ncclCoopCta());
}

// Consumer: whole CTA cooperatively waits for the signal to reach the target.
__global__ void putBasicConsumerKernel(
    ncclGinSignal_t sigIdx, uint64_t expectedSignalValue,
    struct ncclDevComm devComm) {
  ncclGin gin{devComm, /*ginContext=*/0};
  gin.waitSignal(ncclCoopCta(), sigIdx, expectedSignalValue);
}

// On the type-2 IB proxy, this checks same-QP ordering rather than enforcement
// of the strong bit, which that backend ignores.
__global__ void explicitSignalProducerKernel(
    ncclWindow_t srcWin, ncclWindow_t dstWin, size_t chunkBytes,
    ncclGinSignal_t sigIdx, int peer, bool strong,
    struct ncclDevComm devComm) {
  ncclGin gin{devComm, /*ginContext=*/0};
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    auto team = ncclTeamWorld(devComm);
    if (strong) {
      gin.put(team, peer, dstWin, /*dstOff=*/0, srcWin, /*srcOff=*/0,
              chunkBytes, ncclGin_None{});
      gin.put(team, peer, dstWin, /*dstOff=*/chunkBytes,
              srcWin, /*srcOff=*/chunkBytes, chunkBytes,
              ncclGin_StrongSignalInc{sigIdx});
    } else {
      gin.put(team, peer, dstWin, /*dstOff=*/chunkBytes,
              srcWin, /*srcOff=*/chunkBytes, chunkBytes,
              ncclGin_WeakSignalInc{sigIdx});
    }
  }
  gin.flush(ncclCoopCta());
}

__global__ void explicitSignalConsumerKernel(
    const uint8_t* dst, size_t chunkBytes, ncclGinSignal_t sigIdx,
    bool strong, int* error, struct ncclDevComm devComm) {
  ncclGin gin{devComm, /*ginContext=*/0};
  gin.waitSignal(ncclCoopCta(), sigIdx, /*least=*/1);

  for (size_t i = threadIdx.x; i < 2 * chunkBytes; i += blockDim.x) {
    // The weak producer never issues the preceding put, so that chunk stays zero.
    const uint8_t expected = i >= chunkBytes
        ? static_cast<uint8_t>(0x91 + ((i - chunkBytes) & 0x3f))
        : (strong ? static_cast<uint8_t>(0x31 + (i & 0x3f)) : static_cast<uint8_t>(0));
    if (dst[i] != expected) atomicCAS(error, 0, static_cast<int>(i + 1));
  }
}

// Combined producer + consumer for alltoall: thread 0 puts to every non-self
// peer (one slot each), the CTA flushes, then waits for the same number of
// signal increments to arrive from peers.
__global__ void alltoallKernel(
    ncclWindow_t sendWin,
    ncclWindow_t recvWin,
    size_t bytesPerSlot,
    int nRanks, int myRank,
    size_t slotStrideBytes,
    ncclGinSignal_t sigIdx,
    uint64_t expectedSignalValue,
    struct ncclDevComm devComm) {
  ncclGin gin{devComm, /*ginContext=*/0};
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    auto team = ncclTeamWorld(devComm);
    // Send slot p of our send buffer into peer p's recv slot for our rank.
    for (int p = 0; p < nRanks; ++p) {
      if (p == myRank) continue;
      gin.put(team, p,
              recvWin, /*dstOff=*/(size_t)myRank * slotStrideBytes,
              sendWin, /*srcOff=*/(size_t)p     * slotStrideBytes,
              bytesPerSlot,
              ncclGin_SignalInc{sigIdx});
    }
  }
  gin.flush(ncclCoopCta());
  gin.waitSignal(ncclCoopCta(), sigIdx, expectedSignalValue);
}

class GinMPIDeviceTests : public MPITestBase {
 protected:
  // Minimal 64-byte put + waitSignal round-trip from rank 0 to rank 1 on the
  // caller's comm and stream. A ginType other than NONE must also be the
  // backend the DevComm binds. Contains ASSERT_MPI_* and rank-1-only asserts,
  // so it must be the caller's last statement or be followed by
  // ASSERT_MPI_TRUE(!HasFatalFailure()).
  void runPutWaitRoundTrip(ncclComm_t comm, hipStream_t stream,
                           ncclGinType_t ginType = NCCL_GIN_TYPE_NONE) {
    int rank = -1, nRanks = -1;
    ncclCommUserRank(comm, &rank);
    ncclCommCount(comm, &nRanks);
    ASSERT_EQ(2, nRanks);

    // Tiny geometry: full-buffer transfer, signal 0, peer is rank 1.
    constexpr size_t          kBufBytes      = 64;
    constexpr size_t          kTransferBytes = 64;
    constexpr ncclGinSignal_t kSigIdx        = 0;
    constexpr int             kPeer          = 1;

    // Allocate symmetric src/dst on every rank; freed on scope exit.
    void* dSrc = nullptr;
    void* dDst = nullptr;
    ASSERT_MPI_EQ(ncclSuccess, ncclMemAlloc(&dSrc, kBufBytes));
    ASSERT_MPI_EQ(ncclSuccess, ncclMemAlloc(&dDst, kBufBytes));
    auto memCleanup = makeScopeGuard([&]() {
      if (dSrc) (void)ncclMemFree(dSrc);
      if (dDst) (void)ncclMemFree(dDst);
    });

    // Register collective symmetric windows so the device side can address
    // peer memory through srcWin/dstWin.
    ncclWindow_t srcWin = nullptr, dstWin = nullptr;
    ASSERT_MPI_EQ(ncclSuccess,
                  ncclCommWindowRegister(comm, dSrc, kBufBytes, &srcWin, NCCL_WIN_COLL_SYMMETRIC));
    ASSERT_MPI_EQ(ncclSuccess,
                  ncclCommWindowRegister(comm, dDst, kBufBytes, &dstWin, NCCL_WIN_COLL_SYMMETRIC));
    auto winCleanup = makeScopeGuard([&]() {
      if (srcWin) (void)ncclCommWindowDeregister(comm, srcWin);
      if (dstWin) (void)ncclCommWindowDeregister(comm, dstWin);
    });

    // Bring up the GIN device comm (1 barrier slot, 1 signal cell).
    ncclDevCommRequirements reqs = defaultGinReqs();
    reqs.railGinBarrierCount = 1;
    reqs.ginSignalCount      = 1;
    reqs.ginType             = ginType;
    ncclDevComm devComm{};
    ASSERT_MPI_EQ(ncclSuccess, ncclDevCommCreate(comm, &reqs, &devComm));
    auto devCommCleanup = makeScopeGuard([&]() {
      (void)ncclDevCommDestroy(comm, &devComm);
    });
    if (ginType != NCCL_GIN_TYPE_NONE) {
      ASSERT_MPI_EQ(static_cast<int>(ginType), static_cast<int>(devComm.ginNetDeviceTypes[0]));
    }
    // proxyNthreads is written only by ncclGinConnectOnce, which this create
    // reaches. Reading it before a GIN DevComm exists observes the calloc zero
    // whenever the internal sym-kernel DevComm did not already connect.
    if (checkProxyNthreads_) {
      ASSERT_MPI_EQ(expectedProxyNthreads(), comm->ginState.proxyNthreads);
    }

    // Stage a deterministic byte pattern in the source buffer; dst stays zero.
    std::vector<uint8_t> hostSrc(kBufBytes, 0);
    std::vector<uint8_t> hostDst(kBufBytes, 0);
    for (size_t i = 0; i < kTransferBytes; i++) {
      hostSrc[i] = static_cast<uint8_t>(0xA0 + (i & 0x3F));
    }
    ASSERT_MPI_EQ(hipSuccess, hipMemcpy(dSrc, hostSrc.data(), kBufBytes, hipMemcpyHostToDevice));
    ASSERT_MPI_EQ(hipSuccess, hipMemcpy(dDst, hostDst.data(), kBufBytes, hipMemcpyHostToDevice));

    // Sync so neither rank launches before the other has finished setup.
    MPI_Barrier(MPI_COMM_WORLD);

    // Drain a HIP error left by setup. An untyped DevComm can fail one backend
    // and fall back; that leftover must not look like a launch failure.
    (void)hipGetLastError();

    // Rank 0 puts the payload + bumps the signal; rank 1 waits on it.
    if (rank == 0) {
      putBasicProducerKernel<<<kGinKernelBlocks, kGinKernelThreads, 0, stream>>>(
          srcWin, /*srcOff=*/0,
          dstWin, /*dstOff=*/0,
          kTransferBytes, kSigIdx, kPeer,
          devComm);
    } else {
      putBasicConsumerKernel<<<kGinKernelBlocks, kGinKernelThreads, 0, stream>>>(
          kSigIdx, /*expectedSignalValue=*/1, devComm);
    }
    // A failed launch enqueues nothing, so the sync passes; catch it here, not as a byte mismatch on rank 1.
    ASSERT_MPI_EQ(hipSuccess, hipGetLastError());
    ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(stream));

    // Sync so rank 1's verify isn't racing rank 0's kernel completion.
    MPI_Barrier(MPI_COMM_WORLD);

    // Rank 1 reads dst back and checks every byte landed.
    if (rank == 1) {
      std::vector<uint8_t> hostResult(kBufBytes, 0);
      ASSERT_EQ(hipSuccess,
                hipMemcpy(hostResult.data(), dDst, kBufBytes, hipMemcpyDeviceToHost));
      for (size_t i = 0; i < kTransferBytes; i++) {
        ASSERT_EQ(hostSrc[i], hostResult[i]) << "byte " << i << " mismatched";
      }
    }
  }

  // Minimal 64-byte put + waitSignal round-trip from rank 0 to rank 1.
  // Used by the Invalid_*Pool tests to confirm comm bring-up + the GIN
  // data path still work after the runtime clamps an oversized pool.
  void runBasicPutSelfCheck() {
    ASSERT_EQ(ncclSuccess, createTestCommunicator());
    SKIP_IF_GIN_UNSUPPORTED();
    runPutWaitRoundTrip(getActiveCommunicator(), getActiveStream());
  }

  // Tier-1 test bodies, parameterized by GIN context count. Each is defined
  // out-of-line just before its TEST_F (after that test's kernels are declared).
  // The single-context TEST_F calls run*(1); the *_MultiContext sibling passes
  // the count from NCCL_GIN_NCONTEXTS (see ginEnvContextCount()).
  void runPutBasicAndOffsets(int nContexts);
  void runExplicitSignalSemantics(bool strong);
  void runPutValueInline(int nContexts);
  void runWaitCounterAndSignal(int nContexts);
  void runVASignalPut(int nContexts);
  void runBarrierFenceVisibility(BarrierFenceOperation operation, bool allContexts, bool defaultFence,
                                 bool coopAny = false);

  // Set by the GIN_PROXY_NTHREADS tests. runPutWaitRoundTrip asserts the
  // connected value after its own ncclDevCommCreate, which is the call that
  // writes proxyNthreads when nothing earlier has.
  bool checkProxyNthreads_ = false;

  // Same clamp as ncclGinConnectOnce: default 1, values <= 1 stay 1, cap at
  // NCCL_GIN_MAX_CONNECTIONS.
  int expectedProxyNthreads() const {
    int n = 1;
    if (const char* e = std::getenv("NCCL_GIN_PROXY_NTHREADS")) {
      char* end = nullptr;
      long v = std::strtol(e, &end, 10);
      if (end != e && *end == '\0' && v > 1) n = static_cast<int>(v);
    }
    if (n > NCCL_GIN_MAX_CONNECTIONS) n = NCCL_GIN_MAX_CONNECTIONS;
    return n;
  }

  // PROXY backend and exactly two ranks. Coordinated: a skip on one rank skips all.
  std::string proxyNthreadsTwoRankSkipReason() {
    auto localSkip = proxyNthreadsSkipReason();
    if (auto reason = mpiCoordinatedSkipReason(!localSkip.empty(), localSkip.c_str()); !reason.empty())
      return reason;
    if (auto reason = mpiCoordinatedSkipReason(
            !validateTestPrerequisites(/*min_processes=*/2, /*max_processes=*/2),
            "Requires exactly 2 ranks");
        !reason.empty())
      return reason;
    return {};
  }
  void runGetVisibility(GetCompletion completion, int nBlocks, int nChunks, const std::vector<size_t>& chunkSizes);
  void runDeviceTimeout(DeviceTimeoutCase timeoutCase);
};

// Context-aware producer/consumer for Put_BasicAndOffsets: one block per GIN
// context (ctx = blockIdx.x), each writing into its own slot at base =
// ctx*slotStride and signaling sigIdx in its own per-context signal pool.
// Launched with 1 block this reproduces the original single-context behavior.
__global__ void putMultiCtxProducerKernel(
    ncclWindow_t srcWin, size_t srcOff,
    ncclWindow_t dstWin, size_t dstOff,
    size_t bytes, size_t slotStride,
    ncclGinSignal_t sigIdx, int peer,
    struct ncclDevComm devComm) {
  const int    ctx  = (int)blockIdx.x;
  const size_t base = (size_t)ctx * slotStride;
  ncclGin gin{devComm, ctx};
  if (threadIdx.x == 0) {
    gin.put(ncclTeamWorld(devComm), peer,
            dstWin, base + dstOff,
            srcWin, base + srcOff,
            bytes,
            ncclGin_SignalInc{sigIdx});
  }
  gin.flush(ncclCoopCta());
}

__global__ void putMultiCtxConsumerKernel(
    ncclGinSignal_t sigIdx, uint64_t expectedSignalValue,
    struct ncclDevComm devComm) {
  ncclGin gin{devComm, (int)blockIdx.x};
  gin.waitSignal(ncclCoopCta(), sigIdx, expectedSignalValue);
}

// Smallest end-to-end exercise of the device put -> proxy -> IB -> peer
// signal chain, with non-zero src/dst/signal offsets so address-arithmetic
// regressions surface as a verification mismatch. Runs nContexts contexts in
// parallel (one block each); nContexts=1 is the default single-context path.
void GinMPIDeviceTests::runPutBasicAndOffsets(int nContexts) {
  if (auto reason = ginProxyTestSkipReason(); !reason.empty())
    GTEST_SKIP() << reason;

  if (!validateTestPrerequisites(/*min_processes=*/2, /*max_processes=*/2))
    GTEST_SKIP() << "Requires exactly 2 ranks";

  ASSERT_EQ(ncclSuccess, createTestCommunicator());
  SKIP_IF_GIN_UNSUPPORTED();
  ncclComm_t  comm   = getActiveCommunicator();
  hipStream_t stream = getActiveStream();

  int rank = -1, nRanks = -1;
  ncclCommUserRank(comm, &rank);
  ncclCommCount(comm, &nRanks);
  ASSERT_EQ(2, nRanks);

  // 8 KiB per-context slot; 4 KiB transfer at non-zero src/dst offsets;
  // signal at non-zero index. Forces every offset to be exercised.
  constexpr size_t kSlotStride    = 8 * 1024;
  constexpr size_t kTransferBytes = 4 * 1024;
  constexpr size_t kSrcOff        = 4 * 1024;
  constexpr size_t kDstOff        = 2 * 1024;
  constexpr ncclGinSignal_t kSigIdx = 1;
  constexpr int kPeer = 1;
  const size_t kBufBytes = (size_t)nContexts * kSlotStride;

  // Allocate symmetric src/dst on every rank.
  void* dSrc = nullptr;
  void* dDst = nullptr;
  ASSERT_MPI_EQ(ncclSuccess, ncclMemAlloc(&dSrc, kBufBytes));
  ASSERT_MPI_EQ(ncclSuccess, ncclMemAlloc(&dDst, kBufBytes));
  auto memCleanup = makeScopeGuard([&]() {
    if (dSrc) (void)ncclMemFree(dSrc);
    if (dDst) (void)ncclMemFree(dDst);
  });

  // Register collective windows over the symmetric buffers.
  ncclWindow_t srcWin = nullptr, dstWin = nullptr;
  ASSERT_MPI_EQ(ncclSuccess,
                ncclCommWindowRegister(comm, dSrc, kBufBytes, &srcWin, NCCL_WIN_COLL_SYMMETRIC));
  ASSERT_MPI_EQ(ncclSuccess,
                ncclCommWindowRegister(comm, dDst, kBufBytes, &dstWin, NCCL_WIN_COLL_SYMMETRIC));
  auto winCleanup = makeScopeGuard([&]() {
    if (srcWin) (void)ncclCommWindowDeregister(comm, srcWin);
    if (dstWin) (void)ncclCommWindowDeregister(comm, dstWin);
  });

  // Bring up GIN with nContexts contexts and 2 signals so kSigIdx=1 is a valid
  // in-pool index within each per-context signal pool.
  ncclDevCommRequirements reqs = defaultGinReqs();
  reqs.railGinBarrierCount = 1;
  reqs.ginContextCount     = nContexts;
  reqs.ginSignalCount      = 2;
  ncclDevComm devComm{};
  ASSERT_MPI_EQ(ncclSuccess, ncclDevCommCreate(comm, &reqs, &devComm));
  auto devCommCleanup = makeScopeGuard([&]() {
    (void)ncclDevCommDestroy(comm, &devComm);
  });

  if ((int)devComm.ginContextCount < nContexts) {
    GTEST_SKIP() << "Test requires >= " << nContexts << " GIN contexts, got "
                 << (int)devComm.ginContextCount
                 << " (set NCCL_GIN_NCONTEXTS=" << nContexts << ")";
  }

  // Stage per-context source patterns in [base+kSrcOff, +kTransferBytes); rest
  // is zero. The +ctx salt makes a stray cross-context landing a value mismatch.
  std::vector<uint8_t> hostSrc(kBufBytes, 0);
  std::vector<uint8_t> hostDst(kBufBytes, 0);
  for (int ctx = 0; ctx < nContexts; ctx++) {
    const size_t base = (size_t)ctx * kSlotStride;
    for (size_t i = 0; i < kTransferBytes; i++) {
      hostSrc[base + kSrcOff + i] = static_cast<uint8_t>(0x40 + ((i + ctx) & 0xFF));
    }
  }
  ASSERT_MPI_EQ(hipSuccess, hipMemcpy(dSrc, hostSrc.data(), kBufBytes, hipMemcpyHostToDevice));
  ASSERT_MPI_EQ(hipSuccess, hipMemcpy(dDst, hostDst.data(), kBufBytes, hipMemcpyHostToDevice));

  // Sync so neither rank launches its kernel before setup is done globally.
  MPI_Barrier(MPI_COMM_WORLD);

  // Rank 0 puts payload + bumps signal on each context; rank 1 waits per ctx.
  if (rank == 0) {
    putMultiCtxProducerKernel<<<nContexts, kGinKernelThreads, 0, stream>>>(
        srcWin, kSrcOff,
        dstWin, kDstOff,
        kTransferBytes, kSlotStride, kSigIdx, kPeer,
        devComm);
  } else {
    putMultiCtxConsumerKernel<<<nContexts, kGinKernelThreads, 0, stream>>>(
        kSigIdx, /*expectedSignalValue=*/1, devComm);
  }
  ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(stream));

  // Sync before verify; both ranks have finished their kernel.
  MPI_Barrier(MPI_COMM_WORLD);

  // Rank 1 verifies each context's slot independently: payload landed exactly
  // in [base+kDstOff, +kTransferBytes), and bytes before/after are still zero.
  if (rank == 1) {
    std::vector<uint8_t> hostResult(kBufBytes, 0);
    ASSERT_EQ(hipSuccess,
              hipMemcpy(hostResult.data(), dDst, kBufBytes, hipMemcpyDeviceToHost));

    for (int ctx = 0; ctx < nContexts; ctx++) {
      const size_t base = (size_t)ctx * kSlotStride;
      for (size_t i = 0; i < kTransferBytes; i++) {
        const uint8_t expected = static_cast<uint8_t>(0x40 + ((i + ctx) & 0xFF));
        ASSERT_EQ(expected, hostResult[base + kDstOff + i])
            << "ctx " << ctx << " byte " << i << " in [dstOff, dstOff+xfer) differs";
      }
      for (size_t i = 0; i < kDstOff; i++) {
        ASSERT_EQ(0u, hostResult[base + i])
            << "ctx " << ctx << " byte " << i << " before dstOff was unexpectedly written";
      }
      for (size_t i = kDstOff + kTransferBytes; i < kSlotStride; i++) {
        ASSERT_EQ(0u, hostResult[base + i])
            << "ctx " << ctx << " byte " << i << " after dstOff+xfer was unexpectedly written";
      }
    }
  }
}

void GinMPIDeviceTests::runExplicitSignalSemantics(bool strong) {
  if (auto reason = ginProxyTestSkipReason(); !reason.empty())
    GTEST_SKIP() << reason;

  if (!validateTestPrerequisites(/*min_processes=*/2, /*max_processes=*/2))
    GTEST_SKIP() << "Requires exactly 2 ranks";

  ASSERT_EQ(ncclSuccess, createTestCommunicator());
  SKIP_IF_GIN_UNSUPPORTED();
  ncclComm_t comm = getActiveCommunicator();
  hipStream_t stream = getActiveStream();

  int rank = -1, nRanks = -1;
  ncclCommUserRank(comm, &rank);
  ncclCommCount(comm, &nRanks);
  ASSERT_EQ(2, nRanks);

  constexpr size_t kChunkBytes = 4 * 1024;
  constexpr size_t kBufBytes = 2 * kChunkBytes;
  constexpr ncclGinSignal_t kSigIdx = 0;
  constexpr int kPeer = 1;

  void* dSrc = nullptr;
  void* dDst = nullptr;
  int* dError = nullptr;
  ASSERT_MPI_EQ(ncclSuccess, ncclMemAlloc(&dSrc, kBufBytes));
  ASSERT_MPI_EQ(ncclSuccess, ncclMemAlloc(&dDst, kBufBytes));
  ASSERT_MPI_EQ(hipSuccess, hipMalloc(&dError, sizeof(int)));
  auto memCleanup = makeScopeGuard([&]() {
    if (dSrc) (void)ncclMemFree(dSrc);
    if (dDst) (void)ncclMemFree(dDst);
    if (dError) (void)hipFree(dError);
  });

  ncclWindow_t srcWin = nullptr, dstWin = nullptr;
  auto winCleanup = makeScopeGuard([&]() {
    if (srcWin) (void)ncclCommWindowDeregister(comm, srcWin);
    if (dstWin) (void)ncclCommWindowDeregister(comm, dstWin);
  });
  ASSERT_MPI_EQ(ncclSuccess,
                ncclCommWindowRegister(comm, dSrc, kBufBytes, &srcWin, NCCL_WIN_COLL_SYMMETRIC));
  ASSERT_MPI_EQ(ncclSuccess,
                ncclCommWindowRegister(comm, dDst, kBufBytes, &dstWin, NCCL_WIN_COLL_SYMMETRIC));

  ncclDevCommRequirements reqs = defaultGinReqs();
  reqs.railGinBarrierCount = 1;
  reqs.ginSignalCount = 1;
  // A weak-only kernel can opt out of requiring backend strong-signal support.
  reqs.ginStrongSignalsRequired = strong;
  ncclDevComm devComm{};
  ASSERT_MPI_EQ(ncclSuccess, ncclDevCommCreate(comm, &reqs, &devComm));
  auto devCommCleanup = makeScopeGuard([&]() {
    (void)ncclDevCommDestroy(comm, &devComm);
  });

  std::vector<uint8_t> hostSrc(kBufBytes);
  std::vector<uint8_t> hostDst(kBufBytes, 0);
  for (size_t i = 0; i < kChunkBytes; ++i) {
    hostSrc[i] = static_cast<uint8_t>(0x31 + (i & 0x3f));
    hostSrc[kChunkBytes + i] = static_cast<uint8_t>(0x91 + (i & 0x3f));
  }
  ASSERT_MPI_EQ(hipSuccess, hipMemcpy(dSrc, hostSrc.data(), kBufBytes, hipMemcpyHostToDevice));
  ASSERT_MPI_EQ(hipSuccess, hipMemcpy(dDst, hostDst.data(), kBufBytes, hipMemcpyHostToDevice));
  ASSERT_MPI_EQ(hipSuccess, hipMemset(dError, 0, sizeof(int)));

  MPI_Barrier(MPI_COMM_WORLD);
  if (rank == 0) {
    explicitSignalProducerKernel<<<kGinKernelBlocks, kGinKernelThreads, 0, stream>>>(
        srcWin, dstWin, kChunkBytes, kSigIdx, kPeer, strong, devComm);
  } else {
    explicitSignalConsumerKernel<<<kGinKernelBlocks, kGinKernelThreads, 0, stream>>>(
        static_cast<const uint8_t*>(dDst), kChunkBytes, kSigIdx,
        strong, dError, devComm);
  }
  const hipError_t drainStatus = syncStreamWithinTimeout(stream, /*seconds=*/30);
  int localTimedOut = drainStatus == hipErrorNotReady ? 1 : 0;
  int anyTimedOut = 0;
  MPI_Allreduce(&localTimedOut, &anyTimedOut, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
  ASSERT_EQ(0, anyTimedOut)
      << (strong ? "strong" : "weak") << " signal test timed out";

  int localDeviceError =
      drainStatus != hipSuccess && drainStatus != hipErrorNotReady ? 1 : 0;
  int anyDeviceError = 0;
  MPI_Allreduce(&localDeviceError, &anyDeviceError, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
  ASSERT_EQ(0, anyDeviceError)
      << "stream drain reported: " << hipGetErrorString(drainStatus);
  MPI_Barrier(MPI_COMM_WORLD);

  int visibilityError = 0;
  hipError_t copyError = hipSuccess;
  if (rank == 1)
    copyError = hipMemcpy(&visibilityError, dError, sizeof(int), hipMemcpyDeviceToHost);
  ASSERT_MPI_HIP_OK_ON_RANK(rank, 1, copyError);
  ASSERT_MPI_EQ_ON_RANK(rank, 1, 0, visibilityError);
}

TEST_F(GinMPIDeviceTests, Put_BasicAndOffsets) {
  runPutBasicAndOffsets(/*nContexts=*/1);
}

// GIN IB links pass nQpsPerDev=1. Collective links still follow
// NCCL_IB_QPS_PER_CONNECTION, and P2P links follow RCCL_IB_QPS_PER_P2P when it
// is set. Both params are cached on first read, so they have to be set before
// this process starts.
TEST_F(GinMPIDeviceTests, QpCount_GinStaysBelowConnectionEnv) {
  const char* qpEnv = std::getenv("NCCL_IB_QPS_PER_CONNECTION");
  const int qpPerConn = qpEnv ? std::atoi(qpEnv) : 1;
  if (qpPerConn <= 1)
    GTEST_SKIP() << "Set NCCL_IB_QPS_PER_CONNECTION>1 before the process";
  const char* p2pEnv = std::getenv("RCCL_IB_QPS_PER_P2P");
  const int qpPerP2p = p2pEnv ? std::atoi(p2pEnv) : 0;

  if (requestedGinType() != NCCL_NET_DEVICE_GIN_PROXY)
    GTEST_SKIP() << "IB QP override applies to the proxy backend (NCCL_GIN_TYPE="
                 << NCCL_NET_DEVICE_GIN_PROXY << ")";

  if (auto reason = ginProxyTestSkipReason(); !reason.empty())
    GTEST_SKIP() << reason;
  if (!validateTestPrerequisites(/*min_processes=*/2, /*max_processes=*/2))
    GTEST_SKIP() << "Requires exactly 2 ranks";
  // MPI collective: must run on every rank before the self-check, which can
  // return early on one rank only.
  const bool crossNode = crossNodeReason().empty();

  MPIHelpers::MpiEnvGuard debugGuard("NCCL_DEBUG", "INFO");
  MPIHelpers::MpiEnvGuard subsysGuard("NCCL_DEBUG_SUBSYS", "NET");
  MPIHelpers::TestLogAssertionContext logCtx(
      MPIHelpers::makeNcclDebugFileAssertionOptions(getTestMpiRank()));

  runBasicPutSelfCheck();
  // The P2P exchange below needs both ranks, so bail out on every rank together.
  int selfCheckOk = HasFatalFailure() ? 0 : 1;
  MPI_Allreduce(MPI_IN_PLACE, &selfCheckOk, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
  if (!selfCheckOk) return;

  ncclComm_t comm = getActiveCommunicator();
  if (!comm || !comm->ncclNet || std::strcmp(comm->ncclNet->name, "IB") != 0)
    GTEST_SKIP() << "qpPerDev is only logged by the IB network transport";

  // A cross-node send/recv opens a P2P IB connection through the public
  // connect/accept path, the only way RCCL_IB_QPS_PER_P2P is reached.
  const bool checkP2p = crossNode && qpPerP2p > 1 && qpPerP2p != qpPerConn;
  if (checkP2p) {
    constexpr size_t kCount = 1024;
    float* dSend = nullptr;
    float* dRecv = nullptr;
    ASSERT_MPI_EQ(hipSuccess, hipMalloc(&dSend, kCount * sizeof(float)));
    ASSERT_MPI_EQ(hipSuccess, hipMalloc(&dRecv, kCount * sizeof(float)));
    auto bufCleanup = makeScopeGuard([&]() {
      (void)hipFree(dSend);
      (void)hipFree(dRecv);
    });
    int rank = -1;
    ASSERT_MPI_EQ(ncclSuccess, ncclCommUserRank(comm, &rank));
    const int peer = 1 - rank;
    hipStream_t stream = getActiveStream();
    ASSERT_MPI_EQ(ncclSuccess, ncclGroupStart());
    ASSERT_MPI_EQ(ncclSuccess, ncclSend(dSend, kCount, ncclFloat, peer, comm, stream));
    ASSERT_MPI_EQ(ncclSuccess, ncclRecv(dRecv, kCount, ncclFloat, peer, comm, stream));
    ASSERT_MPI_EQ(ncclSuccess, ncclGroupEnd());
    ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(stream));
  }

  const std::string log = logCtx.readNcclDebugLog();
  const std::string marker = "qpPerDev=";
  bool sawGin = false;
  bool sawEnv = false;
  bool sawP2p = false;
  for (size_t pos = 0; (pos = log.find(marker, pos)) != std::string::npos; pos += marker.size()) {
    const int perDev = std::atoi(log.c_str() + pos + marker.size());
    if (perDev == 1) sawGin = true;
    if (perDev == qpPerConn) sawEnv = true;
    if (perDev == qpPerP2p) sawP2p = true;
  }
  // qpPerDev is the per-device multiplier, so a GIN link logs 1 for any ndevs.
  EXPECT_TRUE(sawGin) << "no IB connect used one QP per device while NCCL_IB_QPS_PER_CONNECTION="
                      << qpPerConn;
  // Two nodes also open collective links. Those must still follow the env value.
  if (crossNode) {
    EXPECT_TRUE(sawEnv) << "no collective IB connect logged qpPerDev=" << qpPerConn;
  }
  if (checkP2p) {
    EXPECT_TRUE(sawP2p) << "no P2P IB connect logged qpPerDev=" << qpPerP2p
                        << " while RCCL_IB_QPS_PER_P2P=" << qpPerP2p;
  }
}

// Each DevComm logs its comm and the backend it bound to exactly once. The line is
// INIT-only, so NCCL_DEBUG_SUBSYS must include INIT. On multi-node comms, comm init
// already logs it for the internal symmetric-kernel DevComm, so counts are taken after init.
TEST_F(GinMPIDeviceTests, Log_ReportsUsedBackend) {
  if (auto reason = ginProxyTestSkipReason(); !reason.empty())
    GTEST_SKIP() << reason;
  if (!validateTestPrerequisites(/*min_processes=*/2, /*max_processes=*/2))
    GTEST_SKIP() << "Requires exactly 2 ranks";

  MPIHelpers::MpiEnvGuard debugGuard("NCCL_DEBUG", "INFO");
  MPIHelpers::MpiEnvGuard subsysGuard("NCCL_DEBUG_SUBSYS", "INIT");
  MPIHelpers::TestLogAssertionContext logCtx(
      MPIHelpers::makeNcclDebugFileAssertionOptions(getTestMpiRank()));

  ASSERT_EQ(ncclSuccess, createTestCommunicator());
  SKIP_IF_GIN_UNSUPPORTED();
  ncclComm_t comm = getActiveCommunicator();

  const ncclGinBackendState* backend = activeGinBackend(comm, static_cast<ncclGinType_t>(requestedGinType()));
  ASSERT_MPI_TRUE(backend != nullptr);
  const std::string expected = ginBackendLogLine(comm, *backend);
  auto countExpected = [&]() { return countOccurrences(logCtx.readNcclDebugLog(), expected); };
  const int afterInit = countExpected();

  ncclDevCommRequirements reqs = defaultGinReqs();
  reqs.ginContextCount = 1;
  reqs.ginSignalCount = 1;

  ncclDevComm first{};
  ASSERT_MPI_EQ(ncclSuccess, ncclDevCommCreate(comm, &reqs, &first));
  auto firstCleanup = makeScopeGuard([&]() { (void)ncclDevCommDestroy(comm, &first); });
  EXPECT_EQ(afterInit + 1, countExpected()) << "after first DevComm, expected: " << expected << "\nactual log:\n"
                                            << logCtx.readNcclDebugLog();

  ncclDevComm second{};
  ASSERT_MPI_EQ(ncclSuccess, ncclDevCommCreate(comm, &reqs, &second));
  auto secondCleanup = makeScopeGuard([&]() { (void)ncclDevCommDestroy(comm, &second); });
  EXPECT_EQ(afterInit + 2, countExpected()) << "after second DevComm, expected: " << expected << "\nactual log:\n"
                                            << logCtx.readNcclDebugLog();
}

// Comms keep separate GIN state, so two comms can bind different backends. Each DevComm
// requests its backend through reqs.ginType, which ncclGinDevCommSetup() honors only while
// NCCL_GIN_TYPE is unset, and its line must name its own comm.
TEST_F(GinMPIDeviceTests, Log_ReportsBackendPerComm) {
  if (auto reason = ginMixedBackendSkipReason(); !reason.empty())
    GTEST_SKIP() << reason;
  if (!validateTestPrerequisites(/*min_processes=*/2, /*max_processes=*/2))
    GTEST_SKIP() << "Requires exactly 2 ranks";

  MPIHelpers::MpiEnvGuard debugGuard("NCCL_DEBUG", "INFO");
  MPIHelpers::MpiEnvGuard subsysGuard("NCCL_DEBUG_SUBSYS", "INIT");
  MPIHelpers::TestLogAssertionContext logCtx(
      MPIHelpers::makeNcclDebugFileAssertionOptions(getTestMpiRank()));

  ASSERT_EQ(ncclSuccess, createTestCommunicator());
  SKIP_IF_GIN_UNSUPPORTED();
  ncclComm_t parent = getActiveCommunicator();

  ncclConfig_t childConfig = NCCL_CONFIG_INITIALIZER;
  childConfig.splitShare = 0;
  ncclComm_t child = nullptr;
  ASSERT_MPI_EQ(ncclSuccess, ncclCommSplit(parent, 0, getTestMpiRank(), &child, &childConfig));
  ASSERT_MPI_TRUE(child != nullptr);
  auto childCleanup = makeScopeGuard([&]() {
    if (child) (void)ncclCommDestroy(child);
  });
  ASSERT_MPI_TRUE(parent->sharedRes != child->sharedRes);

  const ncclGinBackendState* sdma = activeGinBackend(parent, NCCL_GIN_TYPE_ANVIL_SDMA);
  const ncclGinBackendState* proxy = activeGinBackend(child, NCCL_GIN_TYPE_PROXY);
  if (sdma == nullptr || proxy == nullptr)
    GTEST_SKIP() << "Requires anvil-sdma active on the parent comm and the proxy active on the child comm";

  const std::string parentLine = ginBackendLogLine(parent, *sdma);
  const std::string childLine = ginBackendLogLine(child, *proxy);
  const std::string before = logCtx.readNcclDebugLog();
  const int parentBefore = countOccurrences(before, parentLine);
  const int childBefore = countOccurrences(before, childLine);

  ncclDevCommRequirements reqs = defaultGinReqs();
  reqs.ginContextCount = 1;
  reqs.ginSignalCount = 1;

  reqs.ginType = NCCL_GIN_TYPE_ANVIL_SDMA;
  ncclDevComm parentDev{};
  ASSERT_MPI_EQ(ncclSuccess, ncclDevCommCreate(parent, &reqs, &parentDev));
  auto parentDevCleanup = makeScopeGuard([&]() { (void)ncclDevCommDestroy(parent, &parentDev); });

  reqs.ginType = NCCL_GIN_TYPE_PROXY;
  ncclDevComm childDev{};
  ASSERT_MPI_EQ(ncclSuccess, ncclDevCommCreate(child, &reqs, &childDev));
  auto childDevCleanup = makeScopeGuard([&]() { (void)ncclDevCommDestroy(child, &childDev); });

  const std::string log = logCtx.readNcclDebugLog();
  EXPECT_EQ(parentBefore + 1, countOccurrences(log, parentLine)) << "expected: " << parentLine << "\nactual log:\n"
                                                                 << log;
  EXPECT_EQ(childBefore + 1, countOccurrences(log, childLine)) << "expected: " << childLine << "\nactual log:\n"
                                                               << log;
}

#ifdef ENABLE_ROCSHMEM_GIN
// AICOMRCCL-3418: run with RCCL_GIN_TYPE_LIST=6,7 and 6,2; each listed backend completes a put + signal.
TEST_F(GinMPIDeviceTests, MixedBackends_GdaAlongside) {
  if (auto reason = gdaAlongsideSkipReason(); !reason.empty())
    GTEST_SKIP() << reason;
  if (!validateTestPrerequisites(/*min_processes=*/2, /*max_processes=*/2))
    GTEST_SKIP() << "Requires exactly 2 ranks";

  ASSERT_EQ(ncclSuccess, createTestCommunicator());
  SKIP_IF_GIN_UNSUPPORTED();
  ncclComm_t comm = getActiveCommunicator();
  hipStream_t stream = getActiveStream();

  // Default-backend order: Anvil SDMA, then rocSHMEM GDA, then the proxy.
  const uint64_t listed = listedGinTypes();
  std::vector<ncclGinType_t> types;
  for (ncclGinType_t type : {NCCL_GIN_TYPE_ANVIL_SDMA, NCCL_GIN_TYPE_ROCSHMEM_GDA, NCCL_GIN_TYPE_PROXY}) {
    if (ginTypeListed(listed, type)) types.push_back(type);
  }
  const ncclGinType_t expectedDefault = types.front();

  const ncclGinState& ginState = comm->ginState;
  for (ncclGinType_t type : types) {
    SCOPED_TRACE("listed GIN type " + std::to_string(type));
    ASSERT_MPI_TRUE(activeGinBackend(comm, type) != nullptr);
  }
  for (int i = 0; i < ginState.numActiveBackends; i++) {
    SCOPED_TRACE("active GIN type " + std::to_string(ginState.backends[i].ginType));
    ASSERT_MPI_TRUE(ginTypeListed(listed, ginState.backends[i].ginType));
  }
  ASSERT_MPI_EQ(static_cast<int>(expectedDefault), static_cast<int>(ginState.backends[0].ginType));

  ncclCommProperties_t props = NCCL_COMM_PROPERTIES_INITIALIZER;
  ASSERT_MPI_EQ(ncclSuccess, ncclCommQueryProperties(comm, &props));
  EXPECT_EQ(expectedDefault, props.ginType);
  for (ncclGinType_t type : types) EXPECT_TRUE(props.ginSupport[type]) << "ginSupport[" << type << "]";

  {
    ncclDevCommRequirements reqs = defaultGinReqs();
    reqs.ginSignalCount = 1;
    ncclDevComm devComm{};
    ASSERT_MPI_EQ(ncclSuccess, ncclDevCommCreate(comm, &reqs, &devComm));
    auto devCommCleanup = makeScopeGuard([&]() { (void)ncclDevCommDestroy(comm, &devComm); });
    ASSERT_MPI_EQ(static_cast<int>(expectedDefault), static_cast<int>(devComm.ginNetDeviceTypes[0]));
  }

  for (ncclGinType_t type : types) {
    SCOPED_TRACE("put + signal on GIN type " + std::to_string(type));
    runPutWaitRoundTrip(comm, stream, type);
    // The round trip ends in a rank-1-only byte check; agree before the next one.
    ASSERT_MPI_TRUE(!HasFatalFailure());
  }
}
#endif

TEST_F(GinMPIDeviceTests, Put_BasicAndOffsets_MultiContext) {
  int n = ginEnvContextCount();
  if (n == 0) GTEST_SKIP() << "Set NCCL_GIN_NCONTEXTS>1 to run the multi-context variant";
  runPutBasicAndOffsets(n);
}

TEST_F(GinMPIDeviceTests, Signal_ExplicitWeak) {
  runExplicitSignalSemantics(/*strong=*/false);
}

TEST_F(GinMPIDeviceTests, Signal_ExplicitStrong) {
  runExplicitSignalSemantics(/*strong=*/true);
}

// Same wire-level put as Put_BasicAndOffsets, but requires the two ranks to
// live on different physical nodes so IB actually traverses the fabric
// instead of falling back to a single-node loopback path.
TEST_F(GinMPIDeviceTests, Put_CrossNode) {
  if (auto reason = ginProxyTestSkipReason(); !reason.empty())
    GTEST_SKIP() << reason;

  if (!validateTestPrerequisites(/*min_processes=*/2, /*max_processes=*/2))
    GTEST_SKIP() << "Requires exactly 2 ranks";

  // Skip on single-node runs; otherwise we'd just be retesting loopback.
  if (auto reason = crossNodeReason(); !reason.empty())
    GTEST_SKIP() << reason;

  ASSERT_EQ(ncclSuccess, createTestCommunicator());
  SKIP_IF_GIN_UNSUPPORTED();
  ncclComm_t  comm   = getActiveCommunicator();
  hipStream_t stream = getActiveStream();

  int rank = -1, nRanks = -1;
  ncclCommUserRank(comm, &rank);
  ncclCommCount(comm, &nRanks);
  ASSERT_EQ(2, nRanks);

  // Same geometry as Put_BasicAndOffsets so the comparison is apples-to-apples.
  constexpr size_t kBufBytes      = 8 * 1024;
  constexpr size_t kTransferBytes = 4 * 1024;
  constexpr size_t kSrcOff        = 4 * 1024;
  constexpr size_t kDstOff        = 2 * 1024;
  constexpr ncclGinSignal_t kSigIdx = 1;
  constexpr int kPeer = 1;

  // Allocate symmetric src/dst on every rank.
  void* dSrc = nullptr;
  void* dDst = nullptr;
  ASSERT_MPI_EQ(ncclSuccess, ncclMemAlloc(&dSrc, kBufBytes));
  ASSERT_MPI_EQ(ncclSuccess, ncclMemAlloc(&dDst, kBufBytes));
  auto memCleanup = makeScopeGuard([&]() {
    if (dSrc) (void)ncclMemFree(dSrc);
    if (dDst) (void)ncclMemFree(dDst);
  });

  // Register collective windows over the symmetric buffers.
  ncclWindow_t srcWin = nullptr, dstWin = nullptr;
  ASSERT_MPI_EQ(ncclSuccess,
                ncclCommWindowRegister(comm, dSrc, kBufBytes, &srcWin, NCCL_WIN_COLL_SYMMETRIC));
  ASSERT_MPI_EQ(ncclSuccess,
                ncclCommWindowRegister(comm, dDst, kBufBytes, &dstWin, NCCL_WIN_COLL_SYMMETRIC));
  auto winCleanup = makeScopeGuard([&]() {
    if (srcWin) (void)ncclCommWindowDeregister(comm, srcWin);
    if (dstWin) (void)ncclCommWindowDeregister(comm, dstWin);
  });

  // Bring up GIN with 2 signals so kSigIdx=1 is valid.
  ncclDevCommRequirements reqs = defaultGinReqs();
  reqs.railGinBarrierCount = 1;
  reqs.ginSignalCount      = 2;
  ncclDevComm devComm{};
  ASSERT_MPI_EQ(ncclSuccess, ncclDevCommCreate(comm, &reqs, &devComm));
  auto devCommCleanup = makeScopeGuard([&]() {
    (void)ncclDevCommDestroy(comm, &devComm);
  });

  // Stage source pattern in [kSrcOff, kSrcOff+kTransferBytes); rest zero.
  std::vector<uint8_t> hostSrc(kBufBytes, 0);
  std::vector<uint8_t> hostDst(kBufBytes, 0);
  for (size_t i = 0; i < kTransferBytes; i++) {
    hostSrc[kSrcOff + i] = static_cast<uint8_t>(0x40 + (i & 0xFF));
  }
  ASSERT_MPI_EQ(hipSuccess, hipMemcpy(dSrc, hostSrc.data(), kBufBytes, hipMemcpyHostToDevice));
  ASSERT_MPI_EQ(hipSuccess, hipMemcpy(dDst, hostDst.data(), kBufBytes, hipMemcpyHostToDevice));

  MPI_Barrier(MPI_COMM_WORLD);

  // Rank 0 puts + signals; rank 1 waits.
  if (rank == 0) {
    putBasicProducerKernel<<<kGinKernelBlocks, kGinKernelThreads, 0, stream>>>(
        srcWin, kSrcOff,
        dstWin, kDstOff,
        kTransferBytes, kSigIdx, kPeer,
        devComm);
  } else {
    putBasicConsumerKernel<<<kGinKernelBlocks, kGinKernelThreads, 0, stream>>>(
        kSigIdx, /*expectedSignalValue=*/1, devComm);
  }
  ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(stream));

  MPI_Barrier(MPI_COMM_WORLD);

  // Verify payload + zero-tails on rank 1.
  if (rank == 1) {
    std::vector<uint8_t> hostResult(kBufBytes, 0);
    ASSERT_EQ(hipSuccess,
              hipMemcpy(hostResult.data(), dDst, kBufBytes, hipMemcpyDeviceToHost));

    for (size_t i = 0; i < kTransferBytes; i++) {
      const uint8_t expected = static_cast<uint8_t>(0x40 + (i & 0xFF));
      ASSERT_EQ(expected, hostResult[kDstOff + i])
          << "byte " << i << " in [dstOff, dstOff+xfer) differs";
    }
    for (size_t i = 0; i < kDstOff; i++) {
      ASSERT_EQ(0u, hostResult[i])
          << "byte " << i << " before dstOff was unexpectedly written";
    }
    for (size_t i = kDstOff + kTransferBytes; i < kBufBytes; i++) {
      ASSERT_EQ(0u, hostResult[i])
          << "byte " << i << " after dstOff+xfer was unexpectedly written";
    }
  }
}

// Whole CTA cooperatively issues one gin.put via ncclCoopCta (every lane enters put()).
__global__ void putCoopCtaProducerKernel(
    ncclWindow_t srcWin, size_t srcOff,
    ncclWindow_t dstWin, size_t dstOff,
    size_t bytes, ncclGinSignal_t sigIdx, int peer,
    struct ncclDevComm devComm) {
  ncclGin gin{devComm, /*ginContext=*/0};
  gin.put(ncclTeamWorld(devComm), peer,
          dstWin, dstOff,
          srcWin, srcOff,
          bytes,
          ncclGin_SignalInc{sigIdx},
          ncclGin_None{},
          ncclCoopCta());
  gin.flush(ncclCoopCta());
}

// A cooperative whole-CTA gin.put must complete rather than deadlock: rank 0 puts a
// payload + signal, rank 1 waits and verifies. A hang is caught by the bounded drain.
TEST_F(GinMPIDeviceTests, Put_CoopCta_Regression) {
  if (auto reason = ginProxyTestSkipReason(); !reason.empty())
    GTEST_SKIP() << reason;

  if (!validateTestPrerequisites(/*min_processes=*/2, /*max_processes=*/2))
    GTEST_SKIP() << "Requires exactly 2 ranks";

  ASSERT_EQ(ncclSuccess, createTestCommunicator());
  SKIP_IF_GIN_UNSUPPORTED();
  ncclComm_t  comm   = getActiveCommunicator();
  hipStream_t stream = getActiveStream();

  int rank = -1, nRanks = -1;
  ncclCommUserRank(comm, &rank);
  ncclCommCount(comm, &nRanks);
  ASSERT_EQ(2, nRanks);

  // Minimal geometry: single-slot full-buffer transfer, signal 0, peer rank 1.
  constexpr size_t          kBufBytes      = 4 * 1024;
  constexpr size_t          kTransferBytes = 4 * 1024;
  constexpr ncclGinSignal_t kSigIdx        = 0;
  constexpr int             kPeer          = 1;
  // A full wavefront (>=64 on gfx9) so the coop group spans many lanes; this is
  // what exercises the coop/thread_rank mismatch. 256 threads = several warps.
  constexpr int             kThreadsPerCta = 256;

  void* dSrc = nullptr;
  void* dDst = nullptr;
  ASSERT_MPI_EQ(ncclSuccess, ncclMemAlloc(&dSrc, kBufBytes));
  ASSERT_MPI_EQ(ncclSuccess, ncclMemAlloc(&dDst, kBufBytes));
  auto memCleanup = makeScopeGuard([&]() {
    if (dSrc) (void)ncclMemFree(dSrc);
    if (dDst) (void)ncclMemFree(dDst);
  });

  ncclWindow_t srcWin = nullptr, dstWin = nullptr;
  ASSERT_MPI_EQ(ncclSuccess,
                ncclCommWindowRegister(comm, dSrc, kBufBytes, &srcWin, NCCL_WIN_COLL_SYMMETRIC));
  ASSERT_MPI_EQ(ncclSuccess,
                ncclCommWindowRegister(comm, dDst, kBufBytes, &dstWin, NCCL_WIN_COLL_SYMMETRIC));
  auto winCleanup = makeScopeGuard([&]() {
    if (srcWin) (void)ncclCommWindowDeregister(comm, srcWin);
    if (dstWin) (void)ncclCommWindowDeregister(comm, dstWin);
  });

  ncclDevCommRequirements reqs = defaultGinReqs();
  reqs.railGinBarrierCount = 1;
  reqs.ginSignalCount      = 1;
  ncclDevComm devComm{};
  ASSERT_MPI_EQ(ncclSuccess, ncclDevCommCreate(comm, &reqs, &devComm));
  auto devCommCleanup = makeScopeGuard([&]() {
    (void)ncclDevCommDestroy(comm, &devComm);
  });

  std::vector<uint8_t> hostSrc(kBufBytes, 0);
  std::vector<uint8_t> hostDst(kBufBytes, 0);
  for (size_t i = 0; i < kTransferBytes; i++) {
    hostSrc[i] = static_cast<uint8_t>(0xC0 + (i & 0x3F));
  }
  ASSERT_MPI_EQ(hipSuccess, hipMemcpy(dSrc, hostSrc.data(), kBufBytes, hipMemcpyHostToDevice));
  ASSERT_MPI_EQ(hipSuccess, hipMemcpy(dDst, hostDst.data(), kBufBytes, hipMemcpyHostToDevice));

  MPI_Barrier(MPI_COMM_WORLD);

  if (rank == 0) {
    putCoopCtaProducerKernel<<<1, kThreadsPerCta, 0, stream>>>(
        srcWin, /*srcOff=*/0,
        dstWin, /*dstOff=*/0,
        kTransferBytes, kSigIdx, kPeer,
        devComm);
  } else {
    putBasicConsumerKernel<<<1, kThreadsPerCta, 0, stream>>>(
        kSigIdx, /*expectedSignalValue=*/1, devComm);
  }

  // Bounded drain: a hang never completes, so cap the wait and fail instead of blocking.
  const hipError_t drainStatus = syncStreamWithinTimeout(stream, /*seconds=*/60);

  // Surface the timeout on both ranks so neither is left waiting at the barrier.
  int localTimedOut = (drainStatus == hipErrorNotReady) ? 1 : 0;
  int anyTimedOut   = 0;
  MPI_Allreduce(&localTimedOut, &anyTimedOut, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
  ASSERT_EQ(0, anyTimedOut)
      << "cooperative gin.put(ncclCoopCta) did not complete within the timeout "
         "(missing coop->ncclCoopThread fix)";

  // A genuine device/launch error must fail loudly rather than be treated as success.
  ASSERT_EQ(hipSuccess, drainStatus)
      << "stream drain reported a device error: " << hipGetErrorString(drainStatus);

  MPI_Barrier(MPI_COMM_WORLD);

  if (rank == 1) {
    std::vector<uint8_t> hostResult(kBufBytes, 0);
    ASSERT_EQ(hipSuccess,
              hipMemcpy(hostResult.data(), dDst, kBufBytes, hipMemcpyDeviceToHost));
    for (size_t i = 0; i < kTransferBytes; i++) {
      ASSERT_EQ(hostSrc[i], hostResult[i]) << "byte " << i << " mismatched";
    }
  }
}

// Warp-span variant: same cooperative put through a multi-warp ncclCoopWarpSpan, whose
// sync() is the AMD software named barrier. Unlike ncclCoopCta's convergent __syncthreads
// it deadlocks under divergent participation without the coop->ncclCoopThread fix, giving
// AMD coverage the whole-CTA test cannot.
__global__ void putCoopWarpSpanProducerKernel(
    ncclWindow_t srcWin, size_t srcOff,
    ncclWindow_t dstWin, size_t dstOff,
    size_t bytes, ncclGinSignal_t sigIdx, int peer,
    struct ncclDevComm devComm) {
  ncclCoopNamedBarrierInit();  // zero LDS barrier slots (all threads)
  ncclGin gin{devComm, /*ginContext=*/0};
  const int nWarps = blockDim.x / warpSize;  // >=2 warps -> software barrier active
  gin.put(ncclTeamWorld(devComm), peer,
          dstWin, dstOff,
          srcWin, srcOff,
          bytes,
          ncclGin_SignalInc{sigIdx},
          ncclGin_None{},
          ncclCoopWarpSpan(/*warp0=*/0, nWarps, /*id=*/0));
  gin.flush(ncclCoopCta());
}

// Warp-span flavor: with the fix this drains and verifies; without it lane 0 deadlocks
// in the software barrier and the bounded drain turns the hang into a failure.
TEST_F(GinMPIDeviceTests, Put_CoopWarpSpan_Regression_AMD) {
  if (auto reason = ginProxyTestSkipReason(); !reason.empty())
    GTEST_SKIP() << reason;

  if (!validateTestPrerequisites(/*min_processes=*/2, /*max_processes=*/2))
    GTEST_SKIP() << "Requires exactly 2 ranks";

  ASSERT_EQ(ncclSuccess, createTestCommunicator());
  SKIP_IF_GIN_UNSUPPORTED();
  ncclComm_t  comm   = getActiveCommunicator();
  hipStream_t stream = getActiveStream();

  int rank = -1, nRanks = -1;
  ncclCommUserRank(comm, &rank);
  ncclCommCount(comm, &nRanks);
  ASSERT_EQ(2, nRanks);

  constexpr size_t          kBufBytes      = 4 * 1024;
  constexpr size_t          kTransferBytes = 4 * 1024;
  constexpr ncclGinSignal_t kSigIdx        = 0;
  constexpr int             kPeer          = 1;
  constexpr int             kThreadsPerCta = 256;  // 4 warps -> warp-span software barrier active

  void* dSrc = nullptr;
  void* dDst = nullptr;
  ASSERT_MPI_EQ(ncclSuccess, ncclMemAlloc(&dSrc, kBufBytes));
  ASSERT_MPI_EQ(ncclSuccess, ncclMemAlloc(&dDst, kBufBytes));
  auto memCleanup = makeScopeGuard([&]() {
    if (dSrc) (void)ncclMemFree(dSrc);
    if (dDst) (void)ncclMemFree(dDst);
  });

  ncclWindow_t srcWin = nullptr, dstWin = nullptr;
  ASSERT_MPI_EQ(ncclSuccess,
                ncclCommWindowRegister(comm, dSrc, kBufBytes, &srcWin, NCCL_WIN_COLL_SYMMETRIC));
  ASSERT_MPI_EQ(ncclSuccess,
                ncclCommWindowRegister(comm, dDst, kBufBytes, &dstWin, NCCL_WIN_COLL_SYMMETRIC));
  auto winCleanup = makeScopeGuard([&]() {
    if (srcWin) (void)ncclCommWindowDeregister(comm, srcWin);
    if (dstWin) (void)ncclCommWindowDeregister(comm, dstWin);
  });

  ncclDevCommRequirements reqs = defaultGinReqs();
  reqs.railGinBarrierCount = 1;
  reqs.ginSignalCount      = 1;
  ncclDevComm devComm{};
  ASSERT_MPI_EQ(ncclSuccess, ncclDevCommCreate(comm, &reqs, &devComm));
  auto devCommCleanup = makeScopeGuard([&]() {
    (void)ncclDevCommDestroy(comm, &devComm);
  });

  std::vector<uint8_t> hostSrc(kBufBytes, 0);
  std::vector<uint8_t> hostDst(kBufBytes, 0);
  for (size_t i = 0; i < kTransferBytes; i++) {
    hostSrc[i] = static_cast<uint8_t>(0xC0 + (i & 0x3F));
  }
  ASSERT_MPI_EQ(hipSuccess, hipMemcpy(dSrc, hostSrc.data(), kBufBytes, hipMemcpyHostToDevice));
  ASSERT_MPI_EQ(hipSuccess, hipMemcpy(dDst, hostDst.data(), kBufBytes, hipMemcpyHostToDevice));

  MPI_Barrier(MPI_COMM_WORLD);

  if (rank == 0) {
    putCoopWarpSpanProducerKernel<<<1, kThreadsPerCta, 0, stream>>>(
        srcWin, /*srcOff=*/0,
        dstWin, /*dstOff=*/0,
        kTransferBytes, kSigIdx, kPeer,
        devComm);
  } else {
    putBasicConsumerKernel<<<1, kThreadsPerCta, 0, stream>>>(
        kSigIdx, /*expectedSignalValue=*/1, devComm);
  }

  const hipError_t drainStatus = syncStreamWithinTimeout(stream, /*seconds=*/60);

  int localTimedOut = (drainStatus == hipErrorNotReady) ? 1 : 0;
  int anyTimedOut   = 0;
  MPI_Allreduce(&localTimedOut, &anyTimedOut, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
  ASSERT_EQ(0, anyTimedOut)
      << "cooperative gin.put(ncclCoopWarpSpan) did not complete within the timeout "
         "(missing coop->ncclCoopThread fix)";

  // A genuine device/launch error must fail loudly rather than be treated as success.
  ASSERT_EQ(hipSuccess, drainStatus)
      << "stream drain reported a device error: " << hipGetErrorString(drainStatus);

  MPI_Barrier(MPI_COMM_WORLD);

  if (rank == 1) {
    std::vector<uint8_t> hostResult(kBufBytes, 0);
    ASSERT_EQ(hipSuccess,
              hipMemcpy(hostResult.data(), dDst, kBufBytes, hipMemcpyDeviceToHost));
    for (size_t i = 0; i < kTransferBytes; i++) {
      ASSERT_EQ(hostSrc[i], hostResult[i]) << "byte " << i << " mismatched";
    }
  }
}

// Producer: putValue carries the 8-byte payload inside the GFD itself
// (no source MR is dereferenced); also bumps a signal so the receiver
// can wait synchronously. Context-aware: one block per GIN context
// (ctx = blockIdx.x), each writing value+ctx into its own slot at
// base = ctx*slotStride. Launched with 1 block this is the original path.
__global__ void putValueInlineProducerKernel(
    ncclWindow_t dstWin, size_t dstOff, size_t slotStride,
    uint64_t value, ncclGinSignal_t sigIdx, int peer,
    struct ncclDevComm devComm) {
  const int    ctx  = (int)blockIdx.x;
  const size_t base = (size_t)ctx * slotStride;
  ncclGin gin{devComm, ctx};
  if (threadIdx.x == 0) {
    gin.putValue<uint64_t>(ncclTeamWorld(devComm), peer,
                           dstWin, base + dstOff, value + (uint64_t)ctx,
                           ncclGin_SignalInc{sigIdx});
  }
  gin.flush(ncclCoopCta());
}

// Consumer: just waits for the inline-value signal on its own context.
__global__ void putValueInlineConsumerKernel(
    ncclGinSignal_t sigIdx, uint64_t expectedSignalValue,
    struct ncclDevComm devComm) {
  ncclGin gin{devComm, (int)blockIdx.x};
  gin.waitSignal(ncclCoopCta(), sigIdx, expectedSignalValue);
}

// Sends a single 8-byte uint64_t inline (no source buffer / MR involved)
// and verifies it lands intact at the requested offset on the peer. Runs
// nContexts contexts in parallel, each reconstructing an independent inline
// value (hostGpuCtx->inlines is per-context); nContexts=1 is the default path.
void GinMPIDeviceTests::runPutValueInline(int nContexts) {
  if (auto reason = ginProxyTestSkipReason(); !reason.empty())
    GTEST_SKIP() << reason;

  if (!validateTestPrerequisites(/*min_processes=*/2, /*max_processes=*/2))
    GTEST_SKIP() << "Requires exactly 2 ranks";

  ASSERT_EQ(ncclSuccess, createTestCommunicator());
  SKIP_IF_GIN_UNSUPPORTED();
  ncclComm_t  comm   = getActiveCommunicator();
  hipStream_t stream = getActiveStream();

  int rank = -1, nRanks = -1;
  ncclCommUserRank(comm, &rank);
  ncclCommCount(comm, &nRanks);
  ASSERT_EQ(2, nRanks);

  // kValue exercises all three pieces of the inline 4+2+2 byte split,
  // so any field-reconstruction regression in the host proxy surfaces.
  constexpr size_t   kSlotStride = 4 * 1024;
  constexpr size_t   kDstOff     = 1 * 1024;
  constexpr uint64_t kValue      = 0x123456789ABCDEF0ULL;
  constexpr ncclGinSignal_t kSigIdx = 1;
  constexpr int kPeer = 1;
  const size_t kBufBytes = (size_t)nContexts * kSlotStride;

  // Allocate symmetric dst on every rank (no src needed: value is inline).
  void* dDst = nullptr;
  ASSERT_MPI_EQ(ncclSuccess, ncclMemAlloc(&dDst, kBufBytes));
  auto memCleanup = makeScopeGuard([&]() {
    if (dDst) (void)ncclMemFree(dDst);
  });

  // Register dst window collectively.
  ncclWindow_t dstWin = nullptr;
  ASSERT_MPI_EQ(ncclSuccess,
                ncclCommWindowRegister(comm, dDst, kBufBytes, &dstWin, NCCL_WIN_COLL_SYMMETRIC));
  auto winCleanup = makeScopeGuard([&]() {
    if (dstWin) (void)ncclCommWindowDeregister(comm, dstWin);
  });

  // Bring up GIN with nContexts contexts and 2 signals so kSigIdx=1 is valid
  // within each per-context signal pool.
  ncclDevCommRequirements reqs = defaultGinReqs();
  reqs.railGinBarrierCount = 1;
  reqs.ginContextCount     = nContexts;
  reqs.ginSignalCount      = 2;
  ncclDevComm devComm{};
  ASSERT_MPI_EQ(ncclSuccess, ncclDevCommCreate(comm, &reqs, &devComm));
  auto devCommCleanup = makeScopeGuard([&]() {
    (void)ncclDevCommDestroy(comm, &devComm);
  });

  if ((int)devComm.ginContextCount < nContexts) {
    GTEST_SKIP() << "Test requires >= " << nContexts << " GIN contexts, got "
                 << (int)devComm.ginContextCount
                 << " (set NCCL_GIN_NCONTEXTS=" << nContexts << ")";
  }

  // Zero dst so any spurious write outside the 8-byte landing surfaces.
  std::vector<uint8_t> hostDst(kBufBytes, 0);
  ASSERT_MPI_EQ(hipSuccess, hipMemcpy(dDst, hostDst.data(), kBufBytes, hipMemcpyHostToDevice));

  MPI_Barrier(MPI_COMM_WORLD);

  // Rank 0 sends the inline value + signal on each context; rank 1 waits.
  if (rank == 0) {
    putValueInlineProducerKernel<<<nContexts, kGinKernelThreads, 0, stream>>>(
        dstWin, kDstOff, kSlotStride, kValue, kSigIdx, kPeer, devComm);
  } else {
    putValueInlineConsumerKernel<<<nContexts, kGinKernelThreads, 0, stream>>>(
        kSigIdx, /*expectedSignalValue=*/1, devComm);
  }
  ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(stream));

  MPI_Barrier(MPI_COMM_WORLD);

  // Rank 1 verifies, per context, the 8 bytes at base+dstOff match kValue+ctx
  // and nothing else in the slot moved.
  if (rank == 1) {
    std::vector<uint8_t> hostResult(kBufBytes, 0);
    ASSERT_EQ(hipSuccess,
              hipMemcpy(hostResult.data(), dDst, kBufBytes, hipMemcpyDeviceToHost));

    for (int ctx = 0; ctx < nContexts; ctx++) {
      const size_t base = (size_t)ctx * kSlotStride;
      uint64_t got = 0;
      std::memcpy(&got, hostResult.data() + base + kDstOff, sizeof(got));
      ASSERT_EQ(kValue + (uint64_t)ctx, got)
          << "ctx " << ctx << " inline value mismatch (4+2+2 split likely corrupted)";

      for (size_t i = 0; i < kDstOff; i++) {
        ASSERT_EQ(0u, hostResult[base + i])
            << "ctx " << ctx << " byte " << i << " before dstOff was unexpectedly written";
      }
      for (size_t i = kDstOff + sizeof(uint64_t); i < kSlotStride; i++) {
        ASSERT_EQ(0u, hostResult[base + i])
            << "ctx " << ctx << " byte " << i << " after dstOff+8 was unexpectedly written";
      }
    }
  }
}

TEST_F(GinMPIDeviceTests, PutValue_Inline) {
  runPutValueInline(/*nContexts=*/1);
}

TEST_F(GinMPIDeviceTests, PutValue_Inline_MultiContext) {
  int n = ginEnvContextCount();
  if (n == 0) GTEST_SKIP() << "Set NCCL_GIN_NCONTEXTS>1 to run the multi-context variant";
  runPutValueInline(n);
}

// Producer: thread 0 issues a zero-byte gin.signal (no src/dst windows).
// The GFD becomes a non-inline put with size=0, hasInline=false; the proxy
// dispatches it through the signal-only iputSignal path
// (gin_host_proxy.cc:271-273).
__global__ void signalNoPayloadProducerKernel(
    ncclGinSignal_t sigIdx, int peer, struct ncclDevComm devComm) {
  ncclGin gin{devComm, /*ginContext=*/0};
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    gin.signal(ncclTeamWorld(devComm), peer, ncclGin_SignalInc{sigIdx});
  }
  // Drain the posted GFD before the kernel exits.
  gin.flush(ncclCoopCta());
}

// Consumer: whole CTA cooperatively waits for the signal to reach the target.
__global__ void signalNoPayloadConsumerKernel(
    ncclGinSignal_t sigIdx, uint64_t expectedSignalValue,
    struct ncclDevComm devComm) {
  ncclGin gin{devComm, /*ginContext=*/0};
  gin.waitSignal(ncclCoopCta(), sigIdx, expectedSignalValue);
}

// Bare-minimum signal RTT: rank 0 issues a zero-byte gin.signal that only
// bumps rank 1's signal cell -- no data, no src/dst windows. It's the
// latency-floor primitive the barrier is built on and exercises the proxy's
// signal-only path. Signal index is non-zero so a regression that drops the
// index multiplier would land at cell 0 and the consumer's waitSignal(1)
// would never observe the bump.
TEST_F(GinMPIDeviceTests, Signal_NoPayload) {
  if (auto reason = ginProxyTestSkipReason(); !reason.empty())
    GTEST_SKIP() << reason;

  if (!validateTestPrerequisites(/*min_processes=*/2, /*max_processes=*/2))
    GTEST_SKIP() << "Requires exactly 2 ranks";

  ASSERT_EQ(ncclSuccess, createTestCommunicator());
  SKIP_IF_GIN_UNSUPPORTED();
  ncclComm_t  comm   = getActiveCommunicator();
  hipStream_t stream = getActiveStream();

  int rank = -1, nRanks = -1;
  ncclCommUserRank(comm, &rank);
  ncclCommCount(comm, &nRanks);
  ASSERT_EQ(2, nRanks);

  constexpr ncclGinSignal_t kSigIdx = 1;
  constexpr int             kPeer   = 1;  // rank 0 -> rank 1

  // anvil-sdma binds signal routes only when >=1 window is registered
  // (dev_runtime.cc gates on winSortedCount>0). Proxy backends need no window.
  SdmaScratchWindow scratch;
  ASSERT_NO_FATAL_FAILURE(scratch.acquire(comm));

  ncclDevCommRequirements reqs = defaultGinReqs();
  reqs.railGinBarrierCount = 1;
  reqs.ginSignalCount      = 2;
  ncclDevComm devComm{};
  ASSERT_MPI_EQ(ncclSuccess, ncclDevCommCreate(comm, &reqs, &devComm));
  auto devCommCleanup = makeScopeGuard([&]() {
    (void)ncclDevCommDestroy(comm, &devComm);
  });

  // Sync so neither rank launches its kernel before setup is done globally.
  MPI_Barrier(MPI_COMM_WORLD);

  // Producer (rank 0) emits a single signal; consumer (rank 1) waits for
  // signal cell kSigIdx to reach 1. The successful return of waitSignal on
  // the consumer IS the assertion -- there is no payload to verify.
  if (rank == 0) {
    signalNoPayloadProducerKernel<<<kGinKernelBlocks, kGinKernelThreads, 0, stream>>>(kSigIdx, kPeer, devComm);
  } else {
    signalNoPayloadConsumerKernel<<<kGinKernelBlocks, kGinKernelThreads, 0, stream>>>(
        kSigIdx, /*expectedSignalValue=*/1, devComm);
  }
  ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(stream));

  // Both kernels are done; rank 1's signal cell is settled.
  MPI_Barrier(MPI_COMM_WORLD);
}

// Validates the NCCL 2.29.7 defect (AICOMRCCL-1115): "Fix a 16-bit overflow of
// signal and counter ids with GIN proxy." Pre-fix, the proxy GPU-flush
// descriptor packed signalId/counterId into uint16_t fields
// (gin_proxy_device_host_common.h), so any id >= 65536 truncated to (id &
// 0xFFFF). The fix widens those fields to uint32_t bitfields (signalId : 24,
// counterId : 23) and grows the pools/validation to match. Here rank 0 bumps a
// signal whose index is exactly one past the old 16-bit range; rank 1 waits on
// that same index. With the fix the bump lands at cell 65536 and waitSignal
// returns; pre-fix the id truncates to cell 0, the waiter on 65536 never
// observes it, and the consumer hangs (surfaced as a timeout) -- exactly the
// discrimination we want. This reuses the Signal_NoPayload kernels unchanged;
// only the index and pool size differ from the in-range control above.
TEST_F(GinMPIDeviceTests, Signal_HighIdNoOverflow) {
  if (auto reason = ginProxyTestSkipReason(); !reason.empty())
    GTEST_SKIP() << reason;

  if (!validateTestPrerequisites(/*min_processes=*/2, /*max_processes=*/2))
    GTEST_SKIP() << "Requires exactly 2 ranks";

  ASSERT_EQ(ncclSuccess, createTestCommunicator());
  SKIP_IF_GIN_UNSUPPORTED();
  ncclComm_t  comm   = getActiveCommunicator();
  hipStream_t stream = getActiveStream();

  int rank = -1, nRanks = -1;
  ncclCommUserRank(comm, &rank);
  ncclCommCount(comm, &nRanks);
  ASSERT_EQ(2, nRanks);

  // Index one past the old uint16_t range. ginSignalCount must exceed it so the
  // cell is a valid in-pool index (post-fix default pool is 512Ki).
  constexpr ncclGinSignal_t kSigIdx          = 65536;  // > 0xFFFF
  constexpr uint32_t        kSignalPoolCount = 65537;
  constexpr int             kPeer            = 1;       // rank 0 -> rank 1

  // anvil-sdma needs >=1 window for signal routes to bind (see Signal_NoPayload).
  // Proxy backends keep the no-window path.
  SdmaScratchWindow scratch;
  ASSERT_NO_FATAL_FAILURE(scratch.acquire(comm));

  ncclDevCommRequirements reqs = defaultGinReqs();
  reqs.railGinBarrierCount = 1;
  reqs.ginSignalCount      = kSignalPoolCount;
  ncclDevComm devComm{};
  ASSERT_MPI_EQ(ncclSuccess, ncclDevCommCreate(comm, &reqs, &devComm));
  auto devCommCleanup = makeScopeGuard([&]() {
    (void)ncclDevCommDestroy(comm, &devComm);
  });

  MPI_Barrier(MPI_COMM_WORLD);

  // Producer (rank 0) bumps signal cell kSigIdx; consumer (rank 1) waits for it
  // to reach 1. The consumer's successful return IS the assertion -- pre-fix it
  // never returns because the bump truncates to cell 0.
  if (rank == 0) {
    signalNoPayloadProducerKernel<<<kGinKernelBlocks, kGinKernelThreads, 0, stream>>>(kSigIdx, kPeer, devComm);
  } else {
    signalNoPayloadConsumerKernel<<<kGinKernelBlocks, kGinKernelThreads, 0, stream>>>(
        kSigIdx, /*expectedSignalValue=*/1, devComm);
  }
  ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(stream));

  MPI_Barrier(MPI_COMM_WORLD);
}

// Producer-only kernel: rank 0 issues a put with no remote action and a
// CounterInc local action, then waits on its OWN counter. The counter is
// bumped by the local proxy thread when the IB CQE for the put lands
// (gin_host_proxy.cc:147-152, inside proxyGinPollCompletions). That's a
// distinct path from the remote-signal write dispatched via iputSignal
// (gin_host_proxy.cc:271-273) which the prior put/signal tests exercise.
__global__ void waitCounterLocalProducerKernel(
    ncclWindow_t srcWin, size_t srcOff,
    ncclWindow_t dstWin, size_t dstOff,
    size_t bytes, ncclGinCounter_t cntIdx, int peer,
    struct ncclDevComm devComm) {
  ncclGin gin{devComm, /*ginContext=*/0};
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    gin.put(ncclTeamWorld(devComm), peer,
            dstWin, dstOff, srcWin, srcOff, bytes,
            ncclGin_None{},                  // no remote action (no signal)
            ncclGin_CounterInc{cntIdx});     // local: bump cntIdx on IB CQE
  }
  // CTA-collective wait; only thread 0 spins on the cell. Once it returns,
  // the proxy thread has observed the IB CQE for the put and bumped the
  // counter.
  gin.waitCounter(ncclCoopCta(), cntIdx, /*least=*/1);
}

// Exercises the local IB-completion -> counter-bump path. Rank 1 is a
// passive RDMA target (no kernel) - the payload lands in its dst window
// via the IB plugin. The successful return of waitCounter(1) on rank 0
// (gated by hipStreamSynchronize) IS the assertion.
TEST_F(GinMPIDeviceTests, WaitCounter_Local) {
  if (auto reason = ginProxyTestSkipReason(); !reason.empty())
    GTEST_SKIP() << reason;

  if (!validateTestPrerequisites(/*min_processes=*/2, /*max_processes=*/2))
    GTEST_SKIP() << "Requires exactly 2 ranks";

  ASSERT_EQ(ncclSuccess, createTestCommunicator());
  SKIP_IF_GIN_UNSUPPORTED();
  ncclComm_t  comm   = getActiveCommunicator();
  hipStream_t stream = getActiveStream();

  int rank = -1, nRanks = -1;
  ncclCommUserRank(comm, &rank);
  ncclCommCount(comm, &nRanks);
  ASSERT_EQ(2, nRanks);

  // 8 KiB symmetric buffers; 4 KiB payload at non-zero src/dst offsets so
  // the put is a realistic data move. The counter (not the payload) is
  // what we verify -- this test is about the LOCAL completion path.
  constexpr size_t kBufBytes      = 8 * 1024;
  constexpr size_t kTransferBytes = 4 * 1024;
  constexpr size_t kSrcOff        = 4 * 1024;
  constexpr size_t kDstOff        = 2 * 1024;
  constexpr ncclGinCounter_t kCntIdx = 1;  // non-zero counter index
  constexpr int kPeer = 1;

  // Symmetric src + dst (every rank allocates because window registration
  // is collective for SYMMETRIC-mode windows).
  void* dSrc = nullptr;
  void* dDst = nullptr;
  ASSERT_MPI_EQ(ncclSuccess, ncclMemAlloc(&dSrc, kBufBytes));
  ASSERT_MPI_EQ(ncclSuccess, ncclMemAlloc(&dDst, kBufBytes));
  auto memCleanup = makeScopeGuard([&]() {
    if (dSrc) (void)ncclMemFree(dSrc);
    if (dDst) (void)ncclMemFree(dDst);
  });

  ncclWindow_t srcWin = nullptr, dstWin = nullptr;
  ASSERT_MPI_EQ(ncclSuccess,
                ncclCommWindowRegister(comm, dSrc, kBufBytes, &srcWin, NCCL_WIN_COLL_SYMMETRIC));
  ASSERT_MPI_EQ(ncclSuccess,
                ncclCommWindowRegister(comm, dDst, kBufBytes, &dstWin, NCCL_WIN_COLL_SYMMETRIC));
  auto winCleanup = makeScopeGuard([&]() {
    if (srcWin) (void)ncclCommWindowDeregister(comm, srcWin);
    if (dstWin) (void)ncclCommWindowDeregister(comm, dstWin);
  });

  // ginCounterCount=2 so kCntIdx=1 is in range; no ginSignalCount needed
  // (the put has no remote-signal action). railGinBarrierCount=1 because
  // the runtime allocates per-CTA barrier state for any 1-CTA launch.
  ncclDevCommRequirements reqs = defaultGinReqs();
  reqs.railGinBarrierCount = 1;
  reqs.ginCounterCount     = 2;
  ncclDevComm devComm{};
  ASSERT_MPI_EQ(ncclSuccess, ncclDevCommCreate(comm, &reqs, &devComm));
  auto devCommCleanup = makeScopeGuard([&]() {
    (void)ncclDevCommDestroy(comm, &devComm);
  });

  // Known fill on src so the put has real bytes to move; both ranks zero
  // their dst as a baseline. We don't verify the destination -- this test
  // is about the local counter, not data delivery.
  std::vector<uint8_t> hostSrc(kBufBytes, 0xCC);
  std::vector<uint8_t> hostDst(kBufBytes, 0);
  ASSERT_MPI_EQ(hipSuccess, hipMemcpy(dSrc, hostSrc.data(), kBufBytes, hipMemcpyHostToDevice));
  ASSERT_MPI_EQ(hipSuccess, hipMemcpy(dDst, hostDst.data(), kBufBytes, hipMemcpyHostToDevice));

  // Sync so neither rank launches its kernel before setup is done globally.
  MPI_Barrier(MPI_COMM_WORLD);

  // Only rank 0 launches a kernel; the local counter lives on rank 0. Rank
  // 1 is purely the RDMA target -- the IB plugin lands the payload in its
  // dst window passively.
  if (rank == 0) {
    waitCounterLocalProducerKernel<<<kGinKernelBlocks, kGinKernelThreads, 0, stream>>>(
        srcWin, kSrcOff, dstWin, kDstOff,
        kTransferBytes, kCntIdx, kPeer, devComm);
  }
  ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(stream));

  // Sync so ScopeGuards (window/comm teardown is collective) see both
  // ranks past the kernel phase.
  MPI_Barrier(MPI_COMM_WORLD);
}

// Every thread of the CTA puts to one peer at once, each put bumping a local
// counter, so the proxy finds several GFDs queued and drains them per
// GIN_PROXY_POLL_BATCH. Launched as a single CTA, which waits for all nPuts.
__global__ void putBurstLocalCounterKernel(
    ncclWindow_t srcWin, ncclWindow_t dstWin, size_t bytes, int nPuts,
    ncclGinCounter_t cntIdx, int peer, struct ncclDevComm devComm) {
  ncclGin gin{devComm, /*ginContext=*/0};
  for (int i = threadIdx.x; i < nPuts; i += blockDim.x) {
    gin.put(ncclTeamWorld(devComm), peer, dstWin, 0, srcWin, 0, bytes,
            ncclGin_None{}, ncclGin_CounterInc{cntIdx});
  }
  gin.waitCounter(ncclCoopCta(), cntIdx, /*least=*/nPuts);
}

// Waits only on local completion, so it also runs over a backend that moves no
// data, such as plugins/rma/example. The ext-rma suite uses it to check the
// aggregation hint that backend receives.
TEST_F(GinMPIDeviceTests, PutBurst_LocalCounter) {
  if (auto reason = proxyPollBatchSkipReason(); !reason.empty())
    GTEST_SKIP() << reason;

  if (!validateTestPrerequisites(/*min_processes=*/2, /*max_processes=*/2))
    GTEST_SKIP() << "Requires exactly 2 ranks";

  ASSERT_EQ(ncclSuccess, createTestCommunicator());
  SKIP_IF_GIN_UNSUPPORTED();
  ncclComm_t  comm   = getActiveCommunicator();
  hipStream_t stream = getActiveStream();

  int rank = -1, nRanks = -1;
  ncclCommUserRank(comm, &rank);
  ncclCommCount(comm, &nRanks);
  ASSERT_EQ(2, nRanks);

  constexpr size_t kBufBytes = 4 * 1024;
  constexpr size_t kPutBytes = 64;
  constexpr int kPuts = 256;
  constexpr ncclGinCounter_t kCntIdx = 1;
  constexpr int kPeer = 1;

  void* dSrc = nullptr;
  void* dDst = nullptr;
  ASSERT_MPI_EQ(ncclSuccess, ncclMemAlloc(&dSrc, kBufBytes));
  ASSERT_MPI_EQ(ncclSuccess, ncclMemAlloc(&dDst, kBufBytes));
  auto memCleanup = makeScopeGuard([&]() {
    if (dSrc) (void)ncclMemFree(dSrc);
    if (dDst) (void)ncclMemFree(dDst);
  });

  ncclWindow_t srcWin = nullptr, dstWin = nullptr;
  ASSERT_MPI_EQ(ncclSuccess,
                ncclCommWindowRegister(comm, dSrc, kBufBytes, &srcWin, NCCL_WIN_COLL_SYMMETRIC));
  ASSERT_MPI_EQ(ncclSuccess,
                ncclCommWindowRegister(comm, dDst, kBufBytes, &dstWin, NCCL_WIN_COLL_SYMMETRIC));
  auto winCleanup = makeScopeGuard([&]() {
    if (srcWin) (void)ncclCommWindowDeregister(comm, srcWin);
    if (dstWin) (void)ncclCommWindowDeregister(comm, dstWin);
  });

  ncclDevCommRequirements reqs = defaultGinReqs();
  reqs.railGinBarrierCount = 1;
  reqs.ginCounterCount     = 2;
  ncclDevComm devComm{};
  ASSERT_MPI_EQ(ncclSuccess, ncclDevCommCreate(comm, &reqs, &devComm));
  auto devCommCleanup = makeScopeGuard([&]() {
    (void)ncclDevCommDestroy(comm, &devComm);
  });

  MPI_Barrier(MPI_COMM_WORLD);

  if (rank == 0) {
    putBurstLocalCounterKernel<<<kGinKernelBlocks, kGinKernelThreads, 0, stream>>>(
        srcWin, dstWin, kPutBytes, kPuts, kCntIdx, kPeer, devComm);
  }
  ASSERT_MPI_EQ(hipSuccess, syncStreamWithinTimeout(stream, /*seconds=*/60));

  MPI_Barrier(MPI_COMM_WORLD);
}

// Producer kernel: rank 0 issues a single put carrying BOTH a remote
// SignalInc action and a local CounterInc action, then waits on its OWN
// counter. The remote SignalInc bumps the peer's signal cell when the IB
// write lands at the target (gin_host_proxy.cc:271-273); the local
// CounterInc bumps rank 0's counter when the IB CQE for the put is
// observed by the local proxy (gin_host_proxy.cc:147-152). One put,
// two completion sites.
// Context-aware: one block per GIN context (ctx = blockIdx.x), each putting
// into its own slot at base = ctx*slotStride and using sigIdx/cntIdx in its
// own per-context pools. Launched with 1 block this is the original path.
__global__ void waitCounterAndSignalProducerKernel(
    ncclWindow_t srcWin, size_t srcOff,
    ncclWindow_t dstWin, size_t dstOff,
    size_t bytes, size_t slotStride,
    ncclGinSignal_t sigIdx, ncclGinCounter_t cntIdx, int peer,
    struct ncclDevComm devComm) {
  const int    ctx  = (int)blockIdx.x;
  const size_t base = (size_t)ctx * slotStride;
  ncclGin gin{devComm, ctx};
  if (threadIdx.x == 0) {
    gin.put(ncclTeamWorld(devComm), peer,
            dstWin, base + dstOff, srcWin, base + srcOff, bytes,
            ncclGin_SignalInc{sigIdx},        // remote: bump peer's signal cell
            ncclGin_CounterInc{cntIdx});      // local: bump cntIdx on IB CQE
  }
  // CTA-collective wait gating kernel exit on local CQ completion. On the
  // proxy backend, the local CQE strictly follows the remote SignalInc
  // landing, so once this returns the consumer's waitSignal is unblocked
  // (or already past).
  gin.waitCounter(ncclCoopCta(), cntIdx, /*least=*/1);
}

// Consumer kernel: rank 1 waits on its signal cell to reach 1. No put is
// issued from this side -- the IB plugin lands rank 0's payload + signal
// passively.
__global__ void waitCounterAndSignalConsumerKernel(
    ncclGinSignal_t sigIdx, uint64_t expectedSignalValue,
    struct ncclDevComm devComm) {
  ncclGin gin{devComm, (int)blockIdx.x};
  gin.waitSignal(ncclCoopCta(), sigIdx, expectedSignalValue);
}

// Exercises both completion sites of a single gin.put with combined
// (SignalInc, CounterInc) actions:
//   - Remote signal notification: rank 1's waitSignal returns when the
//     IB write of the SignalInc lands on its signal cell.
//   - Local IB-CQE -> counter bump: rank 0's waitCounter returns when the
//     local proxy thread has observed the CQE for the put.
// Together with the post-sync host-side payload check on rank 1, this
// proves the same put delivered (a) bytes, (b) remote signal, and
// (c) local counter -- all driven by one gin.put.
void GinMPIDeviceTests::runWaitCounterAndSignal(int nContexts) {
  if (auto reason = ginProxyTestSkipReason(); !reason.empty())
    GTEST_SKIP() << reason;

  if (!validateTestPrerequisites(/*min_processes=*/2, /*max_processes=*/2))
    GTEST_SKIP() << "Requires exactly 2 ranks";

  ASSERT_EQ(ncclSuccess, createTestCommunicator());
  SKIP_IF_GIN_UNSUPPORTED();
  ncclComm_t  comm   = getActiveCommunicator();
  hipStream_t stream = getActiveStream();

  int rank = -1, nRanks = -1;
  ncclCommUserRank(comm, &rank);
  ncclCommCount(comm, &nRanks);
  ASSERT_EQ(2, nRanks);

  // 8 KiB per-context slot; 4 KiB payload at non-zero src/dst offsets so
  // the put is a realistic data move. Both signal and counter indices are
  // non-zero so a regression that drops the index multiplier would land
  // at cell 0 and the waits would never observe the bump.
  constexpr size_t kSlotStride    = 8 * 1024;
  constexpr size_t kTransferBytes = 4 * 1024;
  constexpr size_t kSrcOff        = 4 * 1024;
  constexpr size_t kDstOff        = 2 * 1024;
  constexpr ncclGinSignal_t  kSigIdx = 1;
  constexpr ncclGinCounter_t kCntIdx = 1;
  constexpr int kPeer = 1;
  const size_t kBufBytes = (size_t)nContexts * kSlotStride;

  // Symmetric src + dst on every rank (window registration is collective
  // for SYMMETRIC-mode windows).
  void* dSrc = nullptr;
  void* dDst = nullptr;
  ASSERT_MPI_EQ(ncclSuccess, ncclMemAlloc(&dSrc, kBufBytes));
  ASSERT_MPI_EQ(ncclSuccess, ncclMemAlloc(&dDst, kBufBytes));
  auto memCleanup = makeScopeGuard([&]() {
    if (dSrc) (void)ncclMemFree(dSrc);
    if (dDst) (void)ncclMemFree(dDst);
  });

  ncclWindow_t srcWin = nullptr, dstWin = nullptr;
  ASSERT_MPI_EQ(ncclSuccess,
                ncclCommWindowRegister(comm, dSrc, kBufBytes, &srcWin, NCCL_WIN_COLL_SYMMETRIC));
  ASSERT_MPI_EQ(ncclSuccess,
                ncclCommWindowRegister(comm, dDst, kBufBytes, &dstWin, NCCL_WIN_COLL_SYMMETRIC));
  auto winCleanup = makeScopeGuard([&]() {
    if (srcWin) (void)ncclCommWindowDeregister(comm, srcWin);
    if (dstWin) (void)ncclCommWindowDeregister(comm, dstWin);
  });

  // ginSignalCount=2 and ginCounterCount=2 so kSigIdx=1 and kCntIdx=1 are
  // both in range within each per-context pool. railGinBarrierCount=1 covers
  // the launch; ginContextCount=nContexts provisions the contexts.
  ncclDevCommRequirements reqs = defaultGinReqs();
  reqs.railGinBarrierCount = 1;
  reqs.ginContextCount     = nContexts;
  reqs.ginSignalCount      = 2;
  reqs.ginCounterCount     = 2;
  ncclDevComm devComm{};
  ASSERT_MPI_EQ(ncclSuccess, ncclDevCommCreate(comm, &reqs, &devComm));
  auto devCommCleanup = makeScopeGuard([&]() {
    (void)ncclDevCommDestroy(comm, &devComm);
  });

  if ((int)devComm.ginContextCount < nContexts) {
    GTEST_SKIP() << "Test requires >= " << nContexts << " GIN contexts, got "
                 << (int)devComm.ginContextCount
                 << " (set NCCL_GIN_NCONTEXTS=" << nContexts << ")";
  }

  // Deterministic per-context byte pattern in src so the post-sync data check
  // on rank 1 catches wrong-bytes / wrong-offset / cross-context regressions.
  // Both ranks zero their dst as a baseline.
  std::vector<uint8_t> hostSrc(kBufBytes, 0);
  std::vector<uint8_t> hostDst(kBufBytes, 0);
  for (int ctx = 0; ctx < nContexts; ctx++) {
    const size_t base = (size_t)ctx * kSlotStride;
    for (size_t i = 0; i < kTransferBytes; i++) {
      hostSrc[base + kSrcOff + i] = static_cast<uint8_t>(0x40 + ((i + ctx) & 0xFF));
    }
  }
  ASSERT_MPI_EQ(hipSuccess, hipMemcpy(dSrc, hostSrc.data(), kBufBytes, hipMemcpyHostToDevice));
  ASSERT_MPI_EQ(hipSuccess, hipMemcpy(dDst, hostDst.data(), kBufBytes, hipMemcpyHostToDevice));

  // Sync so neither rank launches before setup is done globally.
  MPI_Barrier(MPI_COMM_WORLD);

  // Rank 0 puts + bumps remote signal + bumps local counter on each context;
  // rank 1 waits for the signal. Each side's gin wait IS its assertion
  // (counter on rank 0, signal on rank 1); the host-side memcmp on rank 1
  // below verifies the payload.
  if (rank == 0) {
    waitCounterAndSignalProducerKernel<<<nContexts, kGinKernelThreads, 0, stream>>>(
        srcWin, kSrcOff, dstWin, kDstOff,
        kTransferBytes, kSlotStride, kSigIdx, kCntIdx, kPeer, devComm);
  } else {
    waitCounterAndSignalConsumerKernel<<<nContexts, kGinKernelThreads, 0, stream>>>(
        kSigIdx, /*expectedSignalValue=*/1, devComm);
  }
  ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(stream));

  // Sync so rank 1's verify isn't racing rank 0's kernel completion.
  MPI_Barrier(MPI_COMM_WORLD);

  // Rank 1 verifies, per context, the payload landed at
  // [base+kDstOff, +kTransferBytes) and nothing outside that range was touched.
  if (rank == 1) {
    std::vector<uint8_t> hostResult(kBufBytes, 0);
    ASSERT_EQ(hipSuccess,
              hipMemcpy(hostResult.data(), dDst, kBufBytes, hipMemcpyDeviceToHost));
    for (int ctx = 0; ctx < nContexts; ctx++) {
      const size_t base = (size_t)ctx * kSlotStride;
      for (size_t i = 0; i < kDstOff; i++) {
        ASSERT_EQ(0u, hostResult[base + i])
            << "ctx " << ctx << " byte " << i << " before dstOff was unexpectedly written";
      }
      for (size_t i = 0; i < kTransferBytes; i++) {
        ASSERT_EQ(hostSrc[base + kSrcOff + i], hostResult[base + kDstOff + i])
            << "ctx " << ctx << " payload byte " << i << " mismatched";
      }
      for (size_t i = kDstOff + kTransferBytes; i < kSlotStride; i++) {
        ASSERT_EQ(0u, hostResult[base + i])
            << "ctx " << ctx << " byte " << i << " after dstOff+kTransferBytes was unexpectedly written";
      }
    }
  }

  // Final sync so collective teardown (ScopeGuards) see both ranks past
  // the verification phase.
  MPI_Barrier(MPI_COMM_WORLD);
}

TEST_F(GinMPIDeviceTests, WaitCounterAndSignal) {
  runWaitCounterAndSignal(/*nContexts=*/1);
}

TEST_F(GinMPIDeviceTests, WaitCounterAndSignal_MultiContext) {
  int n = ginEnvContextCount();
  if (n == 0) GTEST_SKIP() << "Set NCCL_GIN_NCONTEXTS>1 to run the multi-context variant";
  runWaitCounterAndSignal(n);
}

// Fill and check byte for BarrierFence visibility: 0x20 + rank + (i & 0x3f).
__host__ __device__ inline uint8_t barrierFencePattern(int rank, size_t i) {
  return static_cast<uint8_t>(0x20 + rank + (i & 0x3f));
}

template <typename Coop, typename GinOrAllContexts>
__device__ void syncFenceVisibilityBarrierWith(Coop coop, GinOrAllContexts ginOrAllContexts,
                                               BarrierFenceOperation operation, bool defaultFence) {
  ncclGinBarrierSession<Coop> bar{coop, ginOrAllContexts, ncclTeamTagWorld{}, /*barrierIndex=*/0};
  if (defaultFence) {
    bar.sync(coop, cuda::memory_order_acq_rel);
  } else {
    ncclGinFenceLevel fence =
      operation == BarrierFenceOperation::Get ? ncclGinFenceLevel::Get : ncclGinFenceLevel::Put;
    bar.sync(coop, cuda::memory_order_acq_rel, fence);
  }
}

template <typename GinOrAllContexts>
__device__ void syncFenceVisibilityBarrier(GinOrAllContexts ginOrAllContexts, BarrierFenceOperation operation,
                                           bool defaultFence, bool coopAny) {
  if (coopAny) {
    syncFenceVisibilityBarrierWith(ncclCoopAny{ncclCoopCta()}, ginOrAllContexts, operation, defaultFence);
  } else {
    syncFenceVisibilityBarrierWith(ncclCoopCta(), ginOrAllContexts, operation, defaultFence);
  }
}

__global__ void barrierFenceVisibilityKernel(
    ncclWindow_t srcWin, ncclWindow_t dstWin, uint8_t* dst, size_t bytes,
    BarrierFenceOperation operation, bool allContexts, bool defaultFence, bool coopAny, int* error,
    struct ncclDevComm devComm) {
  int rank = devComm.rank;
  int peer = operation == BarrierFenceOperation::SelfPut ? rank : (rank + 1) % devComm.nRanks;
  int context = allContexts ? 1 : 0;
  ncclGin gin{devComm, context};

  if (threadIdx.x == 0) {
    if (operation == BarrierFenceOperation::Get) {
      gin.get(ncclTeamWorld(devComm), peer, srcWin, /*remoteOffset=*/0,
              dstWin, /*localOffset=*/0, bytes);
    } else {
      gin.put(ncclTeamWorld(devComm), peer, dstWin, /*dstOffset=*/0,
              srcWin, /*srcOffset=*/0, bytes);
    }
  }

  if (allContexts) {
    syncFenceVisibilityBarrier(ncclGinAllContexts(devComm), operation, defaultFence, coopAny);
  } else {
    syncFenceVisibilityBarrier(gin, operation, defaultFence, coopAny);
  }

  int sourceRank = operation == BarrierFenceOperation::Put ? (rank + devComm.nRanks - 1) % devComm.nRanks : peer;
  for (size_t i = threadIdx.x; i < bytes; i += blockDim.x) {
    if (dst[i] != barrierFencePattern(sourceRank, i)) atomicCAS(error, 0, static_cast<int>(i + 1));
  }
}

// Rank 0: sub-threshold put + SignalInc, no Flush. Rank 1: waitSignal then
// read the window. Pins that signalPeer's pre-atomic system fence orders IPC
// stores (swapping that fence with the add still passes a fence *count*).
__global__ void barrierFenceIpcSignalIncKernel(
    ncclWindow_t srcWin, ncclWindow_t dstWin, uint8_t* dst, size_t bytes, int* error,
    struct ncclDevComm devComm) {
  constexpr ncclGinSignal_t kSigIdx = 0;
  int rank = devComm.rank;
  int peer = (rank + 1) % devComm.nRanks;
  ncclGin gin{devComm, /*ginContext=*/0};
  if (rank == 0) {
    if (threadIdx.x == 0) {
      gin.put(ncclTeamWorld(devComm), peer, dstWin, /*dstOffset=*/0, srcWin, /*srcOffset=*/0, bytes,
              ncclGin_SignalInc{kSigIdx});
    }
    return;
  }
  gin.waitSignal(ncclCoopCta(), kSigIdx, /*least=*/1);
  for (size_t i = threadIdx.x; i < bytes; i += blockDim.x) {
    if (dst[i] != barrierFencePattern(/*sourceRank=*/0, i)) atomicCAS(error, 0, static_cast<int>(i + 1));
  }
}

// Shared alloc, window register, and devComm setup for the single-node GIN
// visibility tests. Destruction runs on every exit, including a failing assert.
struct GinSymmetricSetupStatus {
  const char* step = "";
  ncclResult_t nccl = ncclSuccess;
  hipError_t hip = hipSuccess;
};

struct GinSymmetricBuffers {
  ncclComm_t comm = nullptr;
  void* dSrc = nullptr;
  void* dDst = nullptr;
  int* dError = nullptr;
  ncclWindow_t srcWin = nullptr;
  ncclWindow_t dstWin = nullptr;
  ncclDevComm devComm{};
  bool devCommCreated = false;

  GinSymmetricBuffers() = default;
  GinSymmetricBuffers(const GinSymmetricBuffers&) = delete;
  GinSymmetricBuffers& operator=(const GinSymmetricBuffers&) = delete;

  ~GinSymmetricBuffers() {
    if (devCommCreated && comm) (void)ncclDevCommDestroy(comm, &devComm);
    if (srcWin && comm) (void)ncclCommWindowDeregister(comm, srcWin);
    if (dstWin && comm) (void)ncclCommWindowDeregister(comm, dstWin);
    if (dError) (void)hipFree(dError);
    if (dSrc) (void)ncclMemFree(dSrc);
    if (dDst) (void)ncclMemFree(dDst);
  }
};

GinSymmetricSetupStatus prepareGinSymmetricBuffers(GinSymmetricBuffers* b, ncclComm_t comm, size_t bytes,
                                                   const uint8_t* hostSrc, const ncclDevCommRequirements& reqs) {
  b->comm = comm;
  GinSymmetricSetupStatus st;
  st.nccl = ncclMemAlloc(&b->dSrc, bytes);
  if (st.nccl != ncclSuccess) { st.step = "ncclMemAlloc src"; return st; }
  st.nccl = ncclMemAlloc(&b->dDst, bytes);
  if (st.nccl != ncclSuccess) { st.step = "ncclMemAlloc dst"; return st; }
  st.hip = hipMalloc(&b->dError, sizeof(int));
  if (st.hip != hipSuccess) { st.step = "hipMalloc error"; return st; }
  st.nccl = ncclCommWindowRegister(comm, b->dSrc, bytes, &b->srcWin, NCCL_WIN_COLL_SYMMETRIC);
  if (st.nccl != ncclSuccess) { st.step = "ncclCommWindowRegister src"; return st; }
  st.nccl = ncclCommWindowRegister(comm, b->dDst, bytes, &b->dstWin, NCCL_WIN_COLL_SYMMETRIC);
  if (st.nccl != ncclSuccess) { st.step = "ncclCommWindowRegister dst"; return st; }
  st.hip = hipMemcpy(b->dSrc, hostSrc, bytes, hipMemcpyHostToDevice);
  if (st.hip != hipSuccess) { st.step = "hipMemcpy src"; return st; }
  st.hip = hipMemset(b->dDst, 0, bytes);
  if (st.hip != hipSuccess) { st.step = "hipMemset dst"; return st; }
  st.hip = hipMemset(b->dError, 0, sizeof(int));
  if (st.hip != hipSuccess) { st.step = "hipMemset error"; return st; }
  st.hip = hipStreamSynchronize(nullptr);
  if (st.hip != hipSuccess) { st.step = "hipStreamSynchronize"; return st; }
  st.nccl = ncclDevCommCreate(comm, &reqs, &b->devComm);
  if (st.nccl != ncclSuccess) { st.step = "ncclDevCommCreate"; return st; }
  b->devCommCreated = true;
  return st;
}

// ASSERT_MPI_EQ runs in the caller, so a peer-skip GTEST_SKIP returns from the
// test body. Checking IsSkipped() after a helper that asserted internally would
// miss ranks that already have an EXPECT failure (IsSkipped() is then false).
#define ASSERT_GIN_SYMMETRIC_SETUP(st)     \
  do {                                     \
    SCOPED_TRACE((st).step);               \
    ASSERT_MPI_EQ(ncclSuccess, (st).nccl); \
    ASSERT_MPI_EQ(hipSuccess, (st).hip);   \
  } while (0)

void GinMPIDeviceTests::runBarrierFenceVisibility(
    BarrierFenceOperation operation, bool allContexts, bool defaultFence, bool coopAny) {
  if (auto reason = ginProxyTestSkipReason(); !reason.empty())
    GTEST_SKIP() << reason;
  if (auto reason = barrierFenceBackendSkipReason(); !reason.empty())
    GTEST_SKIP() << reason;
  if (auto reason = sdmaBarrierFenceEnvSkipReason(); !reason.empty())
    GTEST_SKIP() << reason;
  if (auto reason = singleNodeReason(); !reason.empty())
    GTEST_SKIP() << reason;
  if (!validateTestPrerequisites(/*min_processes=*/2, /*max_processes=*/2))
    GTEST_SKIP() << "Requires exactly 2 ranks";

  ASSERT_EQ(ncclSuccess, createTestCommunicator());
  SKIP_IF_GIN_UNSUPPORTED();
  ncclComm_t comm = getActiveCommunicator();
  hipStream_t stream = getActiveStream();

  int rank = -1;
  ncclCommUserRank(comm, &rank);

  // Larger than the default SDMA threshold so Anvil SDMA (NCCL_GIN_TYPE=7)
  // exercises a real SDMA copy rather than the small-transfer IPC fallback.
  constexpr size_t kBytes = 4096;
  std::vector<uint8_t> hostSrc(kBytes);
  for (size_t i = 0; i < kBytes; ++i) {
    hostSrc[i] = barrierFencePattern(rank, i);
  }

  ncclDevCommRequirements reqs = defaultGinReqs();
  reqs.worldGinBarrierCount = 1;
  reqs.ginContextCount = allContexts ? 2 : 1;
  GinSymmetricBuffers buf;
  auto setup = prepareGinSymmetricBuffers(&buf, comm, kBytes, hostSrc.data(), reqs);
  ASSERT_GIN_SYMMETRIC_SETUP(setup);
  if (allContexts && buf.devComm.ginContextCount < 2)
    GTEST_SKIP() << "Backend granted only " << static_cast<int>(buf.devComm.ginContextCount)
                 << " GIN context(s); AllContexts test requires 2";

  MPI_Barrier(MPI_COMM_WORLD);
  barrierFenceVisibilityKernel<<<1, kGinKernelThreads, 0, stream>>>(
    buf.srcWin, buf.dstWin, static_cast<uint8_t*>(buf.dDst), kBytes, operation, allContexts, defaultFence, coopAny,
    buf.dError, buf.devComm);
  ASSERT_MPI_EQ(hipSuccess, syncStreamWithinTimeout(stream, /*seconds=*/30));

  int error = 0;
  ASSERT_MPI_EQ(hipSuccess, hipMemcpy(&error, buf.dError, sizeof(error), hipMemcpyDeviceToHost));
  EXPECT_EQ(0, error) << "Fence visibility mismatch at byte " << (error == 0 ? 0 : error - 1);
  MPI_Barrier(MPI_COMM_WORLD);
}

// For non-self traffic, even a None barrier emits a windowless arrival signal
// that drains the peer queue used by the payload. These tests assert the
// documented visibility outcomes; the self-put case below is the one that
// directly distinguishes Put from None because None omits the self slot.
// BarrierFence_AllContextsGet_SingleNode is the only case here that reaches
// the new FlushAsync/Wait path (AllContexts Get fence); single-context Get
// still uses ncclGinApi_Flush.
TEST_F(GinMPIDeviceTests, BarrierFence_PutMakesInboundPutVisible_SingleNode) {
  runBarrierFenceVisibility(BarrierFenceOperation::Put, /*allContexts=*/false, /*defaultFence=*/false);
}

TEST_F(GinMPIDeviceTests, BarrierFence_PutIncludesSelfPut_SingleNode) {
  runBarrierFenceVisibility(BarrierFenceOperation::SelfPut, /*allContexts=*/false, /*defaultFence=*/false);
}

TEST_F(GinMPIDeviceTests, BarrierFence_GetMakesLocalGetVisible_SingleNode) {
  runBarrierFenceVisibility(BarrierFenceOperation::Get, /*allContexts=*/false, /*defaultFence=*/false);
}

TEST_F(GinMPIDeviceTests, BarrierFence_DefaultIncludesGet_SingleNode) {
  runBarrierFenceVisibility(BarrierFenceOperation::Get, /*allContexts=*/false, /*defaultFence=*/true);
}

TEST_F(GinMPIDeviceTests, BarrierFence_DefaultIncludesPut_SingleNode) {
  runBarrierFenceVisibility(BarrierFenceOperation::Put, /*allContexts=*/false, /*defaultFence=*/true);
}

TEST_F(GinMPIDeviceTests, BarrierFence_AllContextsPut_SingleNode) {
  runBarrierFenceVisibility(BarrierFenceOperation::Put, /*allContexts=*/true, /*defaultFence=*/false);
}

TEST_F(GinMPIDeviceTests, BarrierFence_AllContextsGet_SingleNode) {
  runBarrierFenceVisibility(BarrierFenceOperation::Get, /*allContexts=*/true, /*defaultFence=*/false);
}

TEST_F(GinMPIDeviceTests, BarrierFence_CoopAnyFlushMakesPutVisible_SingleNode) {
  runBarrierFenceVisibility(BarrierFenceOperation::Put, /*allContexts=*/false, /*defaultFence=*/false,
                            /*coopAny=*/true);
}

TEST_F(GinMPIDeviceTests, BarrierFence_IpcSignalIncMakesPutVisible_SingleNode) {
  if (auto reason = ginProxyTestSkipReason(); !reason.empty())
    GTEST_SKIP() << reason;
  if (auto reason = barrierFenceBackendSkipReason(); !reason.empty())
    GTEST_SKIP() << reason;
  if (auto reason = sdmaIpcSignalIncEnvSkipReason(); !reason.empty())
    GTEST_SKIP() << reason;
  if (auto reason = singleNodeReason(); !reason.empty())
    GTEST_SKIP() << reason;
  if (!validateTestPrerequisites(/*min_processes=*/2, /*max_processes=*/2))
    GTEST_SKIP() << "Requires exactly 2 ranks";

  ASSERT_EQ(ncclSuccess, createTestCommunicator());
  SKIP_IF_GIN_UNSUPPORTED();
  ncclComm_t comm = getActiveCommunicator();
  hipStream_t stream = getActiveStream();

  constexpr size_t kBytes = 64;
  std::vector<uint8_t> hostSrc(kBytes);
  for (size_t i = 0; i < kBytes; ++i) {
    hostSrc[i] = barrierFencePattern(/*rank0 pattern*/ 0, i);
  }

  ncclDevCommRequirements reqs = defaultGinReqs();
  reqs.worldGinBarrierCount = 1;
  reqs.ginSignalCount = 1;
  GinSymmetricBuffers buf;
  auto setup = prepareGinSymmetricBuffers(&buf, comm, kBytes, hostSrc.data(), reqs);
  ASSERT_GIN_SYMMETRIC_SETUP(setup);

  MPI_Barrier(MPI_COMM_WORLD);
  barrierFenceIpcSignalIncKernel<<<1, kGinKernelThreads, 0, stream>>>(
    buf.srcWin, buf.dstWin, static_cast<uint8_t*>(buf.dDst), kBytes, buf.dError, buf.devComm);
  ASSERT_MPI_EQ(hipSuccess, syncStreamWithinTimeout(stream, /*seconds=*/30));
  MPI_Barrier(MPI_COMM_WORLD);

  int err = 0;
  ASSERT_MPI_EQ(hipSuccess, hipMemcpy(&err, buf.dError, sizeof(int), hipMemcpyDeviceToHost));
  ASSERT_EQ(err, 0) << "payload byte mismatch at index " << (err - 1);
}

constexpr unsigned long long kNoGetMismatch = ~0ULL;
constexpr int kGetVisibilityThreads = 256;

struct GetVisibilityResult {
  unsigned long long mismatchOffset;
  unsigned long long mismatchBytes;
  // Completion calls that did not post the expected count of flush GFDs.
  unsigned long long badFlushGfdCalls;
};

// The salt changes on every launch, so a destination that still holds an
// earlier launch's payload (or the zero fill) mismatches.
__host__ __device__ inline uint8_t getVisibilityPattern(int srcRank, uint32_t salt, size_t offset) {
  uint32_t x = static_cast<uint32_t>(offset) * 2654435761u ^ static_cast<uint32_t>(offset >> 32);
  x ^= static_cast<uint32_t>(srcRank) * 0x9E3779B9u ^ salt * 0x85EBCA6Bu;
  return static_cast<uint8_t>((x >> 24) ^ x);
}

// Block b reads slice b of the peer's window in nChunks gets. Each get is
// completed with flush() or flushAsync()+wait() and then read back in this same
// kernel, so the completion call is the only thing that can order the landed
// payload before these loads.
//
// Payload checks alone cannot catch a missing get flush, since the race rarely
// loses. With countFlushGfds (proxy backend, one CTA) the kernel also counts
// flush GFDs deterministically: the proxy posts them to this rank's own queue
// and gets go to the peer's queue, so this rank's producer index advances only
// by flush GFDs.
__global__ void getVisibilityKernel(
    ncclWindow_t srcWin, ncclWindow_t dstWin, const uint8_t* dst, size_t chunkBytes, int nChunks, int peer,
    uint32_t salt, GetCompletion completion, bool countFlushGfds, GetVisibilityResult* result,
    struct ncclDevComm devComm) {
  ncclGin gin{devComm, /*ginContext=*/0};
  ncclTeam team = ncclTeamWorld(devComm);
  const size_t sliceBase = (size_t)blockIdx.x * nChunks * chunkBytes;

  uint32_t* flushGfdPi = nullptr;
  auto ctx = gin._makeCtx();
  // The host picks the backend from NCCL_GIN_TYPE, which an env plugin can
  // override, so the handle is only cast once the device agrees it is proxy.
  // Only thread 0 counts, the other threads keep a null pointer.
  if (countFlushGfds && threadIdx.x == 0 && ctx.backend == NCCL_NET_DEVICE_GIN_PROXY) {
    ncclGinProxyGpuCtx_t* proxyCtx = &((ncclGinProxyGpuCtx_t*)ctx.handle)[ctx.contextId];
    flushGfdPi = &proxyCtx->pis[ctx.rank];
  }
  auto checkFlushGfds = [&](uint32_t before, uint32_t expected) {
    if (flushGfdPi != nullptr && __atomic_load_n(flushGfdPi, __ATOMIC_RELAXED) - before != expected) {
      atomicAdd(&result->badFlushGfdCalls, 1ULL);
    }
  };
  auto loadFlushGfdPi = [&]() -> uint32_t {
    return flushGfdPi != nullptr ? __atomic_load_n(flushGfdPi, __ATOMIC_RELAXED) : 0;
  };

  // With one CTA no get is outstanding, so this skips the get flush. With
  // several CTAs another may already have bumped the per-context lastIssuedGet.
  uint32_t before = loadFlushGfdPi();
  gin.flush(ncclCoopCta());
  checkFlushGfds(before, 0);

  for (int c = 0; c < nChunks; ++c) {
    const size_t off = sliceBase + (size_t)c * chunkBytes;
    before = loadFlushGfdPi();
    if (threadIdx.x == 0) {
      gin.get(team, peer, srcWin, /*remoteOffset=*/off, dstWin, /*localOffset=*/off, chunkBytes);
    }
    if (completion == GetCompletion::Flush) {
      gin.flush(ncclCoopCta());
    } else {
      ncclGinRequest_t request;
      gin.flushAsync(team, peer, &request, ncclCoopCta());
      gin.wait(request, ncclCoopCta());
    }
    checkFlushGfds(before, 1);
    // Walk from the tail of the chunk, the bytes most likely still in flight,
    // so a visibility gap is read before it has time to close.
    for (size_t j = threadIdx.x; j < chunkBytes; j += blockDim.x) {
      const size_t i = chunkBytes - 1 - j;
      if (dst[off + i] != getVisibilityPattern(peer, salt, off + i)) {
        atomicCAS(&result->mismatchOffset, kNoGetMismatch, (unsigned long long)(off + i));
        atomicAdd(&result->mismatchBytes, 1ULL);
      }
    }
  }
}

// Every rank reads from rank+1, so with 2 ranks both directions run at once.
void GinMPIDeviceTests::runGetVisibility(GetCompletion completion, int nBlocks, int nChunks,
                                         const std::vector<size_t>& chunkSizes) {
  if (auto reason = ginProxyTestSkipReason(); !reason.empty())
    GTEST_SKIP() << reason;
  if (auto reason = getBackendSkipReason(); !reason.empty())
    GTEST_SKIP() << reason;
  if (!validateTestPrerequisites(/*min_processes=*/2, /*max_processes=*/8))
    GTEST_SKIP() << "Requires 2-8 ranks";

  ASSERT_EQ(ncclSuccess, createTestCommunicator());
  SKIP_IF_GIN_UNSUPPORTED();
  ncclComm_t comm = getActiveCommunicator();
  hipStream_t stream = getActiveStream();

  int rank = -1, nRanks = -1;
  ncclCommUserRank(comm, &rank);
  ncclCommCount(comm, &nRanks);
  const int peer = (rank + 1) % nRanks;

  const size_t maxChunkBytes = *std::max_element(chunkSizes.begin(), chunkSizes.end());
  const size_t winBytes = (size_t)nBlocks * nChunks * maxChunkBytes;

  void* dSrc = nullptr;
  void* dDst = nullptr;
  GetVisibilityResult* dResult = nullptr;
  ASSERT_MPI_EQ(ncclSuccess, ncclMemAlloc(&dSrc, winBytes));
  auto srcCleanup = makeScopeGuard([&]() {
    if (dSrc) (void)ncclMemFree(dSrc);
  });
  ASSERT_MPI_EQ(ncclSuccess, ncclMemAlloc(&dDst, winBytes));
  auto dstCleanup = makeScopeGuard([&]() {
    if (dDst) (void)ncclMemFree(dDst);
  });
  ASSERT_MPI_EQ(hipSuccess, hipMalloc(&dResult, sizeof(GetVisibilityResult)));
  auto resultCleanup = makeScopeGuard([&]() {
    if (dResult) (void)hipFree(dResult);
  });

  ncclWindow_t srcWin = nullptr;
  ncclWindow_t dstWin = nullptr;
  ASSERT_MPI_EQ(ncclSuccess,
                ncclCommWindowRegister(comm, dSrc, winBytes, &srcWin, NCCL_WIN_COLL_SYMMETRIC));
  auto srcWinCleanup = makeScopeGuard([&]() {
    if (srcWin) (void)ncclCommWindowDeregister(comm, srcWin);
  });
  ASSERT_MPI_EQ(ncclSuccess,
                ncclCommWindowRegister(comm, dDst, winBytes, &dstWin, NCCL_WIN_COLL_SYMMETRIC));
  auto dstWinCleanup = makeScopeGuard([&]() {
    if (dstWin) (void)ncclCommWindowDeregister(comm, dstWin);
  });

  ncclDevCommRequirements reqs = defaultGinReqs();
  // The proxy flush reads back through the signals MR, which is only
  // registered when at least one signal is requested.
  reqs.ginSignalCount = 1;
  ncclDevComm devComm{};
  ASSERT_MPI_EQ(ncclSuccess, ncclDevCommCreate(comm, &reqs, &devComm));
  auto devCommCleanup = makeScopeGuard([&]() {
    (void)ncclDevCommDestroy(comm, &devComm);
  });

  // Other CTAs post their own flush GFDs to the same queue, so only a single
  // CTA can count them.
  const bool countFlushGfds = requestedGinType() == NCCL_NET_DEVICE_GIN_PROXY && nBlocks == 1;

  constexpr int kLaunchesPerSize = 4;
  std::vector<uint8_t> hostSrc(winBytes);
  uint32_t salt = 0;
  for (size_t chunkBytes : chunkSizes) {
    const size_t bytes = (size_t)nBlocks * nChunks * chunkBytes;
    for (int launch = 0; launch < kLaunchesPerSize; ++launch, ++salt) {
      for (size_t i = 0; i < bytes; ++i) hostSrc[i] = getVisibilityPattern(rank, salt, i);
      ASSERT_MPI_EQ(hipSuccess, hipMemcpy(dSrc, hostSrc.data(), bytes, hipMemcpyHostToDevice));
      ASSERT_MPI_EQ(hipSuccess, hipMemset(dDst, 0, bytes));
      const GetVisibilityResult resultInit = {kNoGetMismatch, 0, 0};
      ASSERT_MPI_EQ(hipSuccess, hipMemcpy(dResult, &resultInit, sizeof(resultInit), hipMemcpyHostToDevice));

      // The peer's source must be staged before any rank issues its gets.
      MPI_Barrier(MPI_COMM_WORLD);
      getVisibilityKernel<<<nBlocks, kGetVisibilityThreads, 0, stream>>>(
          srcWin, dstWin, static_cast<const uint8_t*>(dDst), chunkBytes, nChunks, peer, salt, completion,
          countFlushGfds, dResult, devComm);
      ASSERT_MPI_EQ(hipSuccess, syncStreamWithinTimeout(stream, /*seconds=*/60));

      GetVisibilityResult result = {};
      ASSERT_MPI_EQ(hipSuccess, hipMemcpy(&result, dResult, sizeof(result), hipMemcpyDeviceToHost));
      if (result.mismatchBytes != 0) {
        uint8_t afterKernel = 0;
        EXPECT_EQ(hipSuccess, hipMemcpy(&afterKernel, static_cast<uint8_t*>(dDst) + result.mismatchOffset, 1,
                                        hipMemcpyDeviceToHost));
        const uint8_t expected = getVisibilityPattern(peer, salt, result.mismatchOffset);
        ADD_FAILURE() << result.mismatchBytes << " byte(s) not visible after get completion (chunkBytes="
                      << chunkBytes << ", launch=" << launch << "). Offset " << result.mismatchOffset
                      << ": expected "
                      << static_cast<int>(expected) << ", after the kernel it holds "
                      << static_cast<int>(afterKernel)
                      << (afterKernel == expected ? " (landed, but was not visible inside the kernel)" : "");
      }
      EXPECT_EQ(0ULL, result.badFlushGfdCalls)
          << result.badFlushGfdCalls << " of " << nChunks + 1
          << " completion call(s) did not post the expected flush GFD (0 with no get outstanding, 1 after a get;"
             " chunkBytes="
          << chunkBytes << ", launch=" << launch << ")";
      // The peer must not restage its source while this rank's gets are in flight.
      MPI_Barrier(MPI_COMM_WORLD);
    }
  }
}

// 8 B to 4 MiB per get: straddles the Anvil SDMA IPC/SDMA threshold and covers
// multi-MiB RDMA reads on the proxy backend.
static const std::vector<size_t> kGetVisibilityChunkSizes = {8, 4 * 1024, 64 * 1024, 1024 * 1024, 4 * 1024 * 1024};

TEST_F(GinMPIDeviceTests, GetFlush_Visibility) {
  runGetVisibility(GetCompletion::Flush, /*nBlocks=*/1, /*nChunks=*/4, kGetVisibilityChunkSizes);
}

TEST_F(GinMPIDeviceTests, GetFlushAsyncWait_Visibility) {
  runGetVisibility(GetCompletion::FlushAsyncWait, /*nBlocks=*/1, /*nChunks=*/4, kGetVisibilityChunkSizes);
}

// Several CTAs get and flush on the same context at once, so flushes race on
// the per-peer get-visibility tracking.
//
// Anvil SDMA forces one channel, so these eight CTAs share one queue and one
// dirty bit. A re-mark of that bit between Flush's load and its fetch_and is
// cleared, and a later Flush can return without quieting a copy submitted
// after quiet() sampled the queue. Skip until a per-queue submission counter
// covers that. GetFlush_Visibility still runs the single-CTA path.
TEST_F(GinMPIDeviceTests, GetFlush_ConcurrentBlocks) {
  if (requestedGinType() == NCCL_NET_DEVICE_GIN_ANVIL_SDMA)
    GTEST_SKIP() << "Anvil SDMA shares one dirty bit across concurrent CTAs; "
                    "needs a per-queue submission counter";
  runGetVisibility(GetCompletion::Flush, /*nBlocks=*/8, /*nChunks=*/8, {64 * 1024});
}



// Rank 0: an SDMA put with no signal, then a separate strong signal, no Flush.
// Rank 1: waitSignal then read the window. A strong signal must not be seen
// before an earlier put to the same peer has landed, so this fails if the
// signal path skips draining the peer's SDMA queue (weak semantics).
__global__ void anvilStrongSignalAfterSdmaPutKernel(
    ncclWindow_t srcWin, ncclWindow_t dstWin, uint8_t* dst, size_t bytes, int* error,
    struct ncclDevComm devComm) {
  constexpr ncclGinSignal_t kSigIdx = 0;
  int rank = devComm.rank;
  int peer = (rank + 1) % devComm.nRanks;
  ncclGin gin{devComm, /*ginContext=*/0};
  if (rank == 0) {
    if (threadIdx.x == 0) {
      gin.put(ncclTeamWorld(devComm), peer, dstWin, /*dstOffset=*/0, srcWin, /*srcOffset=*/0, bytes);
      gin.signal(ncclTeamWorld(devComm), peer, ncclGin_StrongSignalInc{kSigIdx});
    }
    return;
  }
  gin.waitSignal(ncclCoopCta(), kSigIdx, /*least=*/1);
  for (size_t i = threadIdx.x; i < bytes; i += blockDim.x) {
    uint8_t expected = static_cast<uint8_t>(0x20 + (i & 0x3f));
    if (dst[i] != expected) atomicCAS(error, 0, static_cast<int>(i + 1));
  }
}

TEST_F(GinMPIDeviceTests, AnvilStrongSignal_OrdersEarlierSdmaPut_SingleNode) {
  if (auto reason = ginProxyTestSkipReason(); !reason.empty())
    GTEST_SKIP() << reason;
  if (auto reason = anvilStrongSignalSkipReason(); !reason.empty())
    GTEST_SKIP() << reason;
  if (auto reason = singleNodeReason(); !reason.empty())
    GTEST_SKIP() << reason;
  if (!validateTestPrerequisites(/*min_processes=*/2, /*max_processes=*/2))
    GTEST_SKIP() << "Requires exactly 2 ranks";

  ASSERT_EQ(ncclSuccess, createTestCommunicator());
  SKIP_IF_GIN_UNSUPPORTED();
  ncclComm_t comm = getActiveCommunicator();
  hipStream_t stream = getActiveStream();

  constexpr size_t kBytes = kAnvilStrongSignalBytes;
  std::vector<uint8_t> hostSrc(kBytes);
  for (size_t i = 0; i < kBytes; ++i)
    hostSrc[i] = static_cast<uint8_t>(0x20 + (i & 0x3f));

  ncclDevCommRequirements reqs = defaultGinReqs();
  reqs.ginSignalCount = 1;
  GinSymmetricBuffers buf;
  auto setup = prepareGinSymmetricBuffers(&buf, comm, kBytes, hostSrc.data(), reqs);
  ASSERT_GIN_SYMMETRIC_SETUP(setup);

  MPI_Barrier(MPI_COMM_WORLD);
  anvilStrongSignalAfterSdmaPutKernel<<<1, kGinKernelThreads, 0, stream>>>(
    buf.srcWin, buf.dstWin, static_cast<uint8_t*>(buf.dDst), kBytes, buf.dError, buf.devComm);
  ASSERT_MPI_EQ(hipSuccess, syncStreamWithinTimeout(stream, /*seconds=*/30));
  MPI_Barrier(MPI_COMM_WORLD);

  int err = 0;
  ASSERT_MPI_EQ(hipSuccess, hipMemcpy(&err, buf.dError, sizeof(int), hipMemcpyDeviceToHost));
  ASSERT_EQ(err, 0) << "strong signal observed before the earlier SDMA put landed; first bad byte "
                    << (err - 1);
}

#if NCCL_GIN_ANVIL_SDMA_ENABLE
// Armed channels (gin_anvil_sdma_armed.h). Each rank posts kRounds puts to the other up front, then
// the two ping-pong with rcclGinArmedSend only. Before each send a rank stamps the first and last
// words of its source with the round; on each arrival it checks both words of its destination.
// Failures are counted per kind in error[]: 0 a post that returned the wrong sequence, 1 a put done
// before its send (a parked put must not look complete), 2 a send that returned the wrong sequence,
// 3 a signal that did not arrive within the limit, 4 a stale payload, 5 the last put not complete.
constexpr int kAnvilArmedErrorKinds = 6;
// About a second of clock64: how long an armed test kernel waits for a signal or a completion.
constexpr uint64_t kAnvilArmedTimeoutCycles = 2000000000ull;

// Spins until put `seq` on `ch` is done. On timeout counts error[kind] and returns false.
__device__ bool anvilArmedWaitDone(ncclGinAnvilArmedChannel_t ch, uint64_t seq, int* error, int kind) {
  const uint64_t t0 = clock64();
  while (!rcclGinArmedDone(ch, seq)) {
    if (clock64() - t0 > kAnvilArmedTimeoutCycles) {
      atomicAdd(&error[kind], 1);
      return false;
    }
  }
  return true;
}

__global__ void anvilArmedPingPongKernel(ncclWindow_t srcWin, ncclWindow_t dstWin, uint64_t* src, const uint64_t* dst,
                                         size_t bytes, int rounds, ncclGinAnvilArmedChannel_t ch, int* error,
                                         struct ncclDevComm devComm) {
  if (threadIdx.x != 0) return;
  constexpr ncclGinSignal_t kSigIdx = 0;
  const int rank = devComm.rank;
  ncclGin gin{devComm, /*ginContext=*/0};
  for (int r = 1; r <= rounds; ++r) {
    if (rcclGinArmedPost(gin, ch, dstWin, 0, srcWin, 0, bytes, ncclGin_SignalInc{kSigIdx}) != (uint64_t)r) {
      atomicAdd(&error[0], 1);
      return;
    }
  }
  if (rcclGinArmedDone(ch, 1)) atomicAdd(&error[1], 1);
  const size_t last = bytes / sizeof(uint64_t) - 1;
  for (int r = 1; r <= rounds; ++r) {
    if (rank == 1) {
      // Rank 1 echoes: it waits for round r from rank 0 first.
      if (gin.waitSignal(ncclCoopThread(), kSigIdx, r, 64, cuda::memory_order_acquire, kAnvilArmedTimeoutCycles) !=
          ncclSuccess) {
        atomicAdd(&error[3], 1);
        return;
      }
      if (dst[0] != (uint64_t)r || dst[last] != (uint64_t)r) atomicAdd(&error[4], 1);
    }
    src[0] = r;
    src[last] = r;
    if (rcclGinArmedSend(ch) != (uint64_t)r) atomicAdd(&error[2], 1);
    if (rank == 0) {
      if (gin.waitSignal(ncclCoopThread(), kSigIdx, r, 64, cuda::memory_order_acquire, kAnvilArmedTimeoutCycles) !=
          ncclSuccess) {
        atomicAdd(&error[3], 1);
        return;
      }
      if (dst[0] != (uint64_t)r || dst[last] != (uint64_t)r) atomicAdd(&error[4], 1);
    }
  }
  if (!anvilArmedWaitDone(ch, rounds, error, 5)) return;
  // Every posted put has been sent, so there is nothing left to send.
  uint64_t seq = 1;
  if (rcclGinArmedSendMany(&ch, 1, &seq) != 0 || seq != 0) atomicAdd(&error[2], 1);
}

static std::string anvilArmedSkipReason() {
  if (requestedGinType() != NCCL_NET_DEVICE_GIN_ANVIL_SDMA)
    return "Armed channels need the Anvil SDMA backend (NCCL_GIN_TYPE=" +
           std::to_string(NCCL_NET_DEVICE_GIN_ANVIL_SDMA) + ")";
  int dev = 0;
  hipDeviceProp_t prop{};
  if (hipGetDevice(&dev) != hipSuccess || hipGetDeviceProperties(&prop, dev) != hipSuccess)
    return "hipGetDeviceProperties failed";
  if (strncmp(prop.gcnArchName, "gfx1250", 7) != 0) return "Armed channels are gfx1250 only";
  return "";
}

// Armed channels reach a peer on another host only in a fabric pod, so a pod run may span hosts.
static std::string armedNodeReason() { return anvilPodRunRequested() ? std::string() : singleNodeReason(); }

// ginProxyTestSkipReason for the armed tests: in a pod run they may span hosts, while other Anvil
// tests keep to one node (anvilSingleNodeReason).
static std::string armedGinSkipReason() {
  if (!anvilPodRunRequested()) return ginProxyTestSkipReason();
  for (auto check : {ginEnvDisabledReason, ginTypeReason, cuMemReason, intranetReason}) {
    if (auto reason = check(); !reason.empty()) return reason;
  }
  return "";
}

TEST_F(GinMPIDeviceTests, AnvilArmed_PingPongPayload_SingleNode) {
  if (auto reason = armedGinSkipReason(); !reason.empty())
    GTEST_SKIP() << reason;
  if (auto reason = anvilArmedSkipReason(); !reason.empty())
    GTEST_SKIP() << reason;
  if (auto reason = armedNodeReason(); !reason.empty())
    GTEST_SKIP() << reason;
  if (!validateTestPrerequisites(/*min_processes=*/2, /*max_processes=*/2))
    GTEST_SKIP() << "Requires exactly 2 ranks";

  ASSERT_EQ(ncclSuccess, createTestCommunicator());
  SKIP_IF_GIN_UNSUPPORTED();
  ncclComm_t comm = getActiveCommunicator();
  hipStream_t stream = getActiveStream();

  constexpr int kRounds = 256;
  for (const size_t bytes : {size_t(8), size_t(4096), size_t(1) << 20}) {
    SCOPED_TRACE(::testing::Message() << "bytes=" << bytes);
    std::vector<uint8_t> zeros(bytes, 0);
    ncclDevCommRequirements reqs = defaultGinReqs();
    reqs.ginSignalCount = 1;
    GinSymmetricBuffers buf;
    auto setup = prepareGinSymmetricBuffers(&buf, comm, bytes, zeros.data(), reqs);
    ASSERT_GIN_SYMMETRIC_SETUP(setup);
    int* dErrors = nullptr;
    ASSERT_MPI_EQ(hipSuccess, hipMalloc(&dErrors, kAnvilArmedErrorKinds * sizeof(int)));
    ASSERT_MPI_EQ(hipSuccess, hipMemset(dErrors, 0, kAnvilArmedErrorKinds * sizeof(int)));

    ncclGinAnvilArmedChannel_t ch = nullptr;
    const int peer = 1 - MPIEnvironment::world_rank;
    ASSERT_MPI_EQ(ncclSuccess, ncclGinAnvilArmedChannelCreate(comm, peer, /*depth=*/0, &ch));

    MPI_Barrier(MPI_COMM_WORLD);
    anvilArmedPingPongKernel<<<1, 1, 0, stream>>>(buf.srcWin, buf.dstWin, static_cast<uint64_t*>(buf.dSrc),
                                                  static_cast<const uint64_t*>(buf.dDst), bytes, kRounds, ch,
                                                  dErrors, buf.devComm);
    ASSERT_MPI_EQ(hipSuccess, syncStreamWithinTimeout(stream, /*seconds=*/60));
    MPI_Barrier(MPI_COMM_WORLD);

    int errors[kAnvilArmedErrorKinds] = {};
    ASSERT_MPI_EQ(hipSuccess, hipMemcpy(errors, dErrors, sizeof(errors), hipMemcpyDeviceToHost));
    EXPECT_EQ(ncclSuccess, ncclGinAnvilArmedChannelDestroy(comm, ch));
    (void)hipFree(dErrors);
    EXPECT_EQ(errors[0], 0) << "rcclGinArmedPost returned the wrong sequence number";
    EXPECT_EQ(errors[1], 0) << "a parked put looked complete before its send";
    EXPECT_EQ(errors[2], 0) << "rcclGinArmedSend returned the wrong sequence number";
    EXPECT_EQ(errors[3], 0) << "a signal did not arrive";
    EXPECT_EQ(errors[4], 0) << "stale payloads";
    EXPECT_EQ(errors[5], 0) << "the last put did not complete";
    int bad = 0;
    for (int e : errors) bad += e;
    ASSERT_MPI_EQ(0, bad);
  }
}

// One-way put+signal latency through RCCL: today's gin.put against an armed send. Ranks pair up as
// (0,1), (2,3), ..., and every pair runs at once: the even rank sends and the odd rank echoes. One-way
// time is the measured round trips' time over 2. Both modes stamp the first and last words of the
// source before each send and check both words of the destination on each arrival, so they do the
// same work. Signals accumulate across runs: round r of a run waits for sigBase + r. Failures per kind
// in error[]: 0 a post that failed, 1 a send that failed, 2 a signal that did not arrive within the
// limit, 3 a stale payload, 4 the last armed put not complete.
enum class AnvilLatencyMode { Put, Armed, Group };  // Group: the all-peers test only
constexpr int kAnvilLatencyErrorKinds = 5;

__global__ void anvilLatencyPingPongKernel(ncclWindow_t srcWin, ncclWindow_t dstWin, uint64_t* src,
                                           const uint64_t* dst, size_t bytes, int warmup, int rounds,
                                           uint64_t sigBase, AnvilLatencyMode mode, ncclGinAnvilArmedChannel_t ch,
                                           int* error, uint64_t* ticks, struct ncclDevComm devComm) {
  if (threadIdx.x != 0) return;
  constexpr ncclGinSignal_t kSigIdx = 0;
  const int rank = devComm.rank;
  const int total = warmup + rounds;
  ncclGin gin{devComm, /*ginContext=*/0};
  if (mode == AnvilLatencyMode::Armed) {
    for (int r = 1; r <= total; ++r) {
      if (rcclGinArmedPost(gin, ch, dstWin, 0, srcWin, 0, bytes, ncclGin_SignalInc{kSigIdx}) == 0) {
        atomicAdd(&error[0], 1);
        return;
      }
    }
  }
  const size_t last = bytes / sizeof(uint64_t) - 1;
  auto arrive = [&](uint64_t expect) {
    if (gin.waitSignal(ncclCoopThread(), kSigIdx, expect, 64, cuda::memory_order_acquire, kAnvilArmedTimeoutCycles) !=
        ncclSuccess) {
      atomicAdd(&error[2], 1);
      return false;
    }
    if (dst[0] != expect || dst[last] != expect) atomicAdd(&error[3], 1);
    return true;
  };
  uint64_t t0 = wall_clock64();
  for (int r = 1; r <= total; ++r) {
    if (r == warmup + 1) t0 = wall_clock64();
    const uint64_t stamp = sigBase + r;
    if ((rank & 1) && !arrive(stamp)) return;
    src[0] = stamp;
    src[last] = stamp;
    if (mode == AnvilLatencyMode::Armed) {
      if (rcclGinArmedSend(ch) == 0) atomicAdd(&error[1], 1);
    } else {
      gin.put(ncclTeamWorld(devComm), rank ^ 1, dstWin, 0, srcWin, 0, bytes, ncclGin_SignalInc{kSigIdx});
    }
    if (!(rank & 1) && !arrive(stamp)) return;
  }
  ticks[0] = wall_clock64() - t0;
  if (mode == AnvilLatencyMode::Armed) {
    (void)anvilArmedWaitDone(ch, total, error, 4);
  } else {
    gin.flush(ncclCoopThread());
  }
}

// Posts one put on each of n channels and never sends it, so each channel's queue stays parked on its
// trigger. The put goes to the second half of the destination window with signal 1, away from the
// ping-pong's; destroying the channel releases it. error[0] counts posts that failed.
__global__ void anvilArmedParkKernel(ncclWindow_t srcWin, ncclWindow_t dstWin, size_t bytes,
                                     const ncclGinAnvilArmedChannel_t* chans, int n, int* error,
                                     struct ncclDevComm devComm) {
  if (threadIdx.x != 0) return;
  ncclGin gin{devComm, /*ginContext=*/0};
  for (int i = 0; i < n; ++i)
    if (rcclGinArmedPost(gin, chans[i], dstWin, bytes, srcWin, bytes, bytes, ncclGin_SignalInc{1}) == 0)
      atomicAdd(&error[0], 1);
}

// Opt-in latency report (RCCL_GIN_ARMED_LATENCY=1): prints each pair's one-way time per size and
// mode, and fails only on a lost signal, a stale payload or a failed post or send. Today's path
// depends on NCCL_GIN_ANVIL_SDMA_THRESHOLD (at or below it a put is a load/store copy, not SDMA); run
// it with the default and with 0. RCCL_GIN_ARMED_LATENCY_SIZES overrides the sizes (comma-separated
// bytes). With RCCL_GIN_ARMED_LATENCY_PARK=1 every rank also keeps a parked armed channel to each
// rank outside its pair for the whole size, to show whether parked queues slow the measured ones.
TEST_F(GinMPIDeviceTests, AnvilArmed_PingPongLatency_SingleNode) {
  if (std::getenv("RCCL_GIN_ARMED_LATENCY") == nullptr)
    GTEST_SKIP() << "Opt-in latency report: set RCCL_GIN_ARMED_LATENCY=1";
  if (auto reason = armedGinSkipReason(); !reason.empty())
    GTEST_SKIP() << reason;
  if (auto reason = anvilArmedSkipReason(); !reason.empty())
    GTEST_SKIP() << reason;
  if (auto reason = armedNodeReason(); !reason.empty())
    GTEST_SKIP() << reason;
  if (!validateTestPrerequisites(/*min_processes=*/2) || MPIEnvironment::world_size % 2 != 0)
    GTEST_SKIP() << "Requires an even number of ranks";

  ASSERT_EQ(ncclSuccess, createTestCommunicator());
  SKIP_IF_GIN_UNSUPPORTED();
  ncclComm_t comm = getActiveCommunicator();
  hipStream_t stream = getActiveStream();
  const int rank = MPIEnvironment::world_rank, nRanks = MPIEnvironment::world_size;
  const bool park = std::getenv("RCCL_GIN_ARMED_LATENCY_PARK") != nullptr;
  int dev = 0, rateKHz = 0;
  ASSERT_MPI_EQ(hipSuccess, hipGetDevice(&dev));
  ASSERT_MPI_EQ(hipSuccess, hipDeviceGetAttribute(&rateKHz, hipDeviceAttributeWallClockRate, dev));
  ASSERT_MPI_GT(rateKHz, 0);

  std::vector<size_t> sizes = {8, 4096, 65536, size_t(1) << 20};
  if (const char* s = std::getenv("RCCL_GIN_ARMED_LATENCY_SIZES")) {
    sizes.clear();
    for (std::stringstream ss(s); ss.good();) {
      std::string tok;
      std::getline(ss, tok, ',');
      if (!tok.empty()) sizes.push_back(std::stoull(tok));
    }
  }
  const char* threshold = std::getenv("NCCL_GIN_ANVIL_SDMA_THRESHOLD");
  constexpr int kWarmup = 100, kRounds = 2000, kReps = 5;  // kWarmup + kRounds fits one channel's depth

  for (const size_t bytes : sizes) {
    SCOPED_TRACE(::testing::Message() << "bytes=" << bytes);
    ASSERT_MPI_TRUE(bytes >= sizeof(uint64_t));
    // Two halves: the ping-pong uses the first, parked puts (signal 1) the second.
    std::vector<uint8_t> zeros(2 * bytes, 0);
    ncclDevCommRequirements reqs = defaultGinReqs();
    reqs.ginSignalCount = 2;
    GinSymmetricBuffers buf;
    auto setup = prepareGinSymmetricBuffers(&buf, comm, 2 * bytes, zeros.data(), reqs);
    ASSERT_GIN_SYMMETRIC_SETUP(setup);
    int* dErrors = nullptr;
    uint64_t* dTicks = nullptr;
    ASSERT_MPI_EQ(hipSuccess, hipMalloc(&dErrors, kAnvilLatencyErrorKinds * sizeof(int)));
    ASSERT_MPI_EQ(hipSuccess, hipMalloc(&dTicks, sizeof(uint64_t)));
    ASSERT_MPI_EQ(hipSuccess, hipMemset(dErrors, 0, kAnvilLatencyErrorKinds * sizeof(int)));
    uint64_t sigBase = 0;

    std::vector<ncclGinAnvilArmedChannel_t> parked;
    ncclGinAnvilArmedChannel_t* dParked = nullptr;
    if (park) {
      for (int p = 0; p < nRanks; ++p) {
        if (p == rank || p == (rank ^ 1)) continue;
        ncclGinAnvilArmedChannel_t c = nullptr;
        ASSERT_MPI_EQ(ncclSuccess, ncclGinAnvilArmedChannelCreate(comm, p, /*depth=*/16, &c));
        parked.push_back(c);
      }
      if (!parked.empty()) {
        ASSERT_MPI_EQ(hipSuccess, hipMalloc(&dParked, parked.size() * sizeof(*dParked)));
        ASSERT_MPI_EQ(hipSuccess, hipMemcpy(dParked, parked.data(), parked.size() * sizeof(*dParked),
                                            hipMemcpyHostToDevice));
        anvilArmedParkKernel<<<1, 1, 0, stream>>>(buf.srcWin, buf.dstWin, bytes, dParked, (int)parked.size(),
                                                  dErrors, buf.devComm);
        ASSERT_MPI_EQ(hipSuccess, syncStreamWithinTimeout(stream, /*seconds=*/60));
      }
    }

    for (const AnvilLatencyMode mode : {AnvilLatencyMode::Put, AnvilLatencyMode::Armed}) {
      std::vector<double> oneWayUs;
      for (int rep = 0; rep < kReps; ++rep) {
        ncclGinAnvilArmedChannel_t ch = nullptr;
        if (mode == AnvilLatencyMode::Armed)
          ASSERT_MPI_EQ(ncclSuccess, ncclGinAnvilArmedChannelCreate(comm, rank ^ 1, 0, &ch));
        MPI_Barrier(MPI_COMM_WORLD);
        anvilLatencyPingPongKernel<<<1, 1, 0, stream>>>(
            buf.srcWin, buf.dstWin, static_cast<uint64_t*>(buf.dSrc), static_cast<const uint64_t*>(buf.dDst), bytes,
            kWarmup, kRounds, sigBase, mode, ch, dErrors, dTicks, buf.devComm);
        ASSERT_MPI_EQ(hipSuccess, syncStreamWithinTimeout(stream, /*seconds=*/120));
        MPI_Barrier(MPI_COMM_WORLD);
        if (ch != nullptr) EXPECT_EQ(ncclSuccess, ncclGinAnvilArmedChannelDestroy(comm, ch));
        sigBase += kWarmup + kRounds;
        uint64_t ticks = 0;
        ASSERT_MPI_EQ(hipSuccess, hipMemcpy(&ticks, dTicks, sizeof(ticks), hipMemcpyDeviceToHost));
        oneWayUs.push_back(ticks * 1000.0 / rateKHz / (2.0 * kRounds));
      }
      std::sort(oneWayUs.begin(), oneWayUs.end());
      // The even rank of each pair timed its round trips; gather {median, min, max} per rank.
      const double mine[3] = {oneWayUs[kReps / 2], oneWayUs.front(), oneWayUs.back()};
      std::vector<double> all(3 * nRanks);
      MPI_Gather(mine, 3, MPI_DOUBLE, all.data(), 3, MPI_DOUBLE, 0, MPI_COMM_WORLD);
      if (rank == 0) {
        for (int r = 0; r < nRanks; r += 2)
          printf("[ ARMED-LAT ] bytes=%zu mode=%s threshold=%s ranks=%d pair=%d-%d parked=%d one-way us: median %.2f "
                 "min %.2f max %.2f (%d runs of %d round trips)\n",
                 bytes, mode == AnvilLatencyMode::Armed ? "armed" : "put", threshold ? threshold : "default", nRanks, r,
                 r + 1, park ? nRanks - 2 : 0, all[3 * r], all[3 * r + 1], all[3 * r + 2], kReps, kRounds);
        fflush(stdout);
      }
    }

    // Destroying a parked channel releases its put into the peer's window, so every rank finishes
    // before any rank frees its buffers.
    for (auto c : parked) EXPECT_EQ(ncclSuccess, ncclGinAnvilArmedChannelDestroy(comm, c));
    if (dParked) (void)hipFree(dParked);
    MPI_Barrier(MPI_COMM_WORLD);

    int errors[kAnvilLatencyErrorKinds] = {};
    ASSERT_MPI_EQ(hipSuccess, hipMemcpy(errors, dErrors, sizeof(errors), hipMemcpyDeviceToHost));
    (void)hipFree(dErrors);
    (void)hipFree(dTicks);
    EXPECT_EQ(errors[0], 0) << "rcclGinArmedPost failed";
    EXPECT_EQ(errors[1], 0) << "rcclGinArmedSend failed";
    EXPECT_EQ(errors[2], 0) << "a signal did not arrive";
    EXPECT_EQ(errors[3], 0) << "stale payloads";
    EXPECT_EQ(errors[4], 0) << "the last armed put did not complete";
    int bad = 0;
    for (int e : errors) bad += e;
    ASSERT_MPI_EQ(0, bad);
  }
}

// Every rank exchanges with every other rank at once. Each round a rank sends one put to every peer,
// then waits for every peer's put of that round and checks its first and last words. Armed mode uses
// one channel per peer and sends a round with one rcclGinArmedSendMany; group mode uses one group of
// channels and sends a round with rcclGinArmedGroupSend; put mode uses gin.put. The source for (round
// r, peer p) is slot (r % kAnvilAllPeersSlots, p) of the source window, and it lands in slot
// (r % kAnvilAllPeersSlots, sender) of the peer's destination window. An armed put's source is
// rewritten only once that put is done (rcclGinArmedDone); a destination slot is rewritten only after
// its owner has checked it, since a sender is at most kAnvilAllPeersSlots - 1 rounds ahead of any
// receiver. Signal s counts rank s's puts, so round r of a run waits for sigBase + r on each. error[]:
// 0 a post that failed, 1 a send that failed, 2 a signal that did not arrive, 3 a stale payload, 4 an
// armed put not done in time.
constexpr int kAnvilAllPeersSlots = 4;
constexpr int kAnvilAllPeersErrorKinds = 5;

__global__ void anvilAllPeersKernel(ncclWindow_t srcWin, ncclWindow_t dstWin, uint64_t* src, const uint64_t* dst,
                                    size_t bytes, int rounds, uint64_t sigBase, AnvilLatencyMode mode,
                                    const ncclGinAnvilArmedChannel_t* chans, ncclGinAnvilArmedGroup_t group,
                                    int* error, uint64_t* ticks, struct ncclDevComm devComm) {
  if (threadIdx.x != 0) return;
  const int me = devComm.rank, n = devComm.nRanks;
  ncclGin gin{devComm, /*ginContext=*/0};
  auto slot = [&](int r, int rank) { return ((size_t)(r % kAnvilAllPeersSlots) * n + rank) * bytes; };
  auto stamp = [&](int sender, int r) { return ((uint64_t)sender << 48) | (sigBase + r); };
  const size_t last = bytes / sizeof(uint64_t) - 1;
  const bool armed = mode != AnvilLatencyMode::Put;
  // The group's members go to every other rank in rank order.
  auto chOf = [&](int p) {
    return mode == AnvilLatencyMode::Group ? rcclGinArmedGroupChannel(group, p < me ? p : p - 1) : chans[p];
  };
  auto done = [&](int p, uint64_t seq) { return anvilArmedWaitDone(chOf(p), seq, error, 4); };
  if (armed) {
    for (int r = 1; r <= rounds; ++r)
      for (int p = 0; p < n; ++p)
        if (p != me && rcclGinArmedPost(gin, chOf(p), dstWin, slot(r, me), srcWin, slot(r, p), bytes,
                                        ncclGin_SignalInc{(ncclGinSignal_t)me}) != (uint64_t)r) {
          atomicAdd(&error[0], 1);
          return;
        }
  }
  const uint64_t t0 = wall_clock64();
  for (int r = 1; r <= rounds; ++r) {
    for (int p = 0; p < n; ++p) {
      if (p == me) continue;
      if (armed && r > kAnvilAllPeersSlots && !done(p, r - kAnvilAllPeersSlots)) return;
      uint64_t* s = src + slot(r, p) / sizeof(uint64_t);
      s[0] = s[last] = stamp(me, r);
      if (mode == AnvilLatencyMode::Put)
        gin.put(ncclTeamWorld(devComm), p, dstWin, slot(r, me), srcWin, slot(r, p), bytes,
                ncclGin_SignalInc{(ncclGinSignal_t)me});
    }
    if (mode == AnvilLatencyMode::Armed) {
      // One send for every peer; chans[me] is null and is skipped.
      uint64_t seqs[8];
      if (rcclGinArmedSendMany(chans, n, seqs) != n - 1) atomicAdd(&error[1], 1);
      for (int p = 0; p < n; ++p)
        if (seqs[p] != (p == me ? 0 : (uint64_t)r)) atomicAdd(&error[1], 1);
    } else if (mode == AnvilLatencyMode::Group) {
      if (rcclGinArmedGroupSend(group) != (uint64_t)r) atomicAdd(&error[1], 1);
    }
    for (int p = 0; p < n; ++p) {
      if (p == me) continue;
      if (gin.waitSignal(ncclCoopThread(), (ncclGinSignal_t)p, sigBase + r, 64, cuda::memory_order_acquire,
                         kAnvilArmedTimeoutCycles) != ncclSuccess) {
        atomicAdd(&error[2], 1);
        return;
      }
      const uint64_t* d = dst + slot(r, p) / sizeof(uint64_t);
      if (d[0] != stamp(p, r) || d[last] != stamp(p, r)) atomicAdd(&error[3], 1);
    }
  }
  ticks[0] = wall_clock64() - t0;
  if (armed) {
    for (int p = 0; p < n; ++p)
      if (p != me && !done(p, rounds)) return;
  } else {
    gin.flush(ncclCoopThread());
  }
}

// All ranks on one node exchange with each other at once, over armed channels (one per peer), over
// one group of armed channels, and over gin.put, with every payload checked. A short run by default;
// with RCCL_GIN_ARMED_LATENCY=1 a longer one that prints the time per round (one put to and one from
// every peer), the slowest rank's median over 5 runs. The armed modes need a queue per peer on top of
// the backend's (RCCL_GIN_ARMED_MAX_QUEUES); if any rank is refused one, they are skipped.
TEST_F(GinMPIDeviceTests, AnvilArmed_AllPeersExchange_SingleNode) {
  if (auto reason = armedGinSkipReason(); !reason.empty())
    GTEST_SKIP() << reason;
  if (auto reason = anvilArmedSkipReason(); !reason.empty())
    GTEST_SKIP() << reason;
  if (auto reason = armedNodeReason(); !reason.empty())
    GTEST_SKIP() << reason;
  if (!validateTestPrerequisites(/*min_processes=*/2, /*max_processes=*/8))
    GTEST_SKIP() << "Requires 2 to 8 ranks";

  ASSERT_EQ(ncclSuccess, createTestCommunicator());
  SKIP_IF_GIN_UNSUPPORTED();
  ncclComm_t comm = getActiveCommunicator();
  hipStream_t stream = getActiveStream();
  const int rank = MPIEnvironment::world_rank, nRanks = MPIEnvironment::world_size;
  const bool report = std::getenv("RCCL_GIN_ARMED_LATENCY") != nullptr;
  const int rounds = report ? 1000 : 64, reps = report ? 5 : 1;  // rounds fits one channel's depth
  int dev = 0, rateKHz = 0;
  ASSERT_MPI_EQ(hipSuccess, hipGetDevice(&dev));
  ASSERT_MPI_EQ(hipSuccess, hipDeviceGetAttribute(&rateKHz, hipDeviceAttributeWallClockRate, dev));
  ASSERT_MPI_GT(rateKHz, 0);
  const char* threshold = std::getenv("NCCL_GIN_ANVIL_SDMA_THRESHOLD");

  for (const size_t bytes : {size_t(8), size_t(4096), size_t(65536), size_t(1) << 20}) {
    SCOPED_TRACE(::testing::Message() << "bytes=" << bytes);
    const size_t windowBytes = kAnvilAllPeersSlots * nRanks * bytes;
    std::vector<uint8_t> zeros(windowBytes, 0);
    ncclDevCommRequirements reqs = defaultGinReqs();
    reqs.ginSignalCount = nRanks;
    GinSymmetricBuffers buf;
    auto setup = prepareGinSymmetricBuffers(&buf, comm, windowBytes, zeros.data(), reqs);
    ASSERT_GIN_SYMMETRIC_SETUP(setup);
    int* dErrors = nullptr;
    uint64_t* dTicks = nullptr;
    ncclGinAnvilArmedChannel_t* dChans = nullptr;
    ASSERT_MPI_EQ(hipSuccess, hipMalloc(&dErrors, kAnvilAllPeersErrorKinds * sizeof(int)));
    ASSERT_MPI_EQ(hipSuccess, hipMalloc(&dTicks, sizeof(uint64_t)));
    ASSERT_MPI_EQ(hipSuccess, hipMalloc(&dChans, nRanks * sizeof(*dChans)));
    ASSERT_MPI_EQ(hipSuccess, hipMemset(dErrors, 0, kAnvilAllPeersErrorKinds * sizeof(int)));
    uint64_t sigBase = 0;

    for (const AnvilLatencyMode mode : {AnvilLatencyMode::Put, AnvilLatencyMode::Armed, AnvilLatencyMode::Group}) {
      std::vector<double> roundUs;
      for (int rep = 0; rep < reps; ++rep) {
        std::vector<ncclGinAnvilArmedChannel_t> chans(nRanks, nullptr);
        ncclGinAnvilArmedGroup_t group = nullptr;
        ncclResult_t made = ncclSuccess;
        if (mode == AnvilLatencyMode::Armed) {
          for (int p = 0; p < nRanks && made == ncclSuccess; ++p) {
            if (p != rank) made = ncclGinAnvilArmedChannelCreate(comm, p, 0, &chans[p]);
          }
        }
        if (mode == AnvilLatencyMode::Group) {
          std::vector<int> peers;
          for (int p = 0; p < nRanks; ++p) {
            if (p != rank) peers.push_back(p);
          }
          made = ncclGinAnvilArmedGroupCreate(comm, (int)peers.size(), peers.data(), 0, &group);
        }
        // The queue budget may refuse a channel per peer (8 ranks on a node). Any other failure fails.
        ASSERT_MPI_TRUE(made == ncclSuccess || made == ncclInvalidUsage);
        if (!MPIHelpers::allRanksTrue(made == ncclSuccess)) {
          for (auto c : chans) {
            if (c != nullptr) EXPECT_EQ(ncclSuccess, ncclGinAnvilArmedChannelDestroy(comm, c));
          }
          if (group != nullptr) EXPECT_EQ(ncclSuccess, ncclGinAnvilArmedGroupDestroy(comm, group));
          (void)hipFree(dErrors);
          (void)hipFree(dTicks);
          (void)hipFree(dChans);
          GTEST_SKIP() << "RCCL_GIN_ARMED_MAX_QUEUES leaves no armed channel per peer at " << nRanks
                       << " ranks on a node";
        }
        ASSERT_MPI_EQ(hipSuccess,
                      hipMemcpy(dChans, chans.data(), nRanks * sizeof(*dChans), hipMemcpyHostToDevice));
        MPI_Barrier(MPI_COMM_WORLD);
        anvilAllPeersKernel<<<1, 1, 0, stream>>>(buf.srcWin, buf.dstWin, static_cast<uint64_t*>(buf.dSrc),
                                                 static_cast<const uint64_t*>(buf.dDst), bytes, rounds, sigBase, mode,
                                                 dChans, group, dErrors, dTicks, buf.devComm);
        ASSERT_MPI_EQ(hipSuccess, syncStreamWithinTimeout(stream, /*seconds=*/120));
        MPI_Barrier(MPI_COMM_WORLD);
        for (auto c : chans) {
          if (c != nullptr) EXPECT_EQ(ncclSuccess, ncclGinAnvilArmedChannelDestroy(comm, c));
        }
        if (group != nullptr) EXPECT_EQ(ncclSuccess, ncclGinAnvilArmedGroupDestroy(comm, group));
        sigBase += rounds;
        uint64_t ticks = 0;
        ASSERT_MPI_EQ(hipSuccess, hipMemcpy(&ticks, dTicks, sizeof(ticks), hipMemcpyDeviceToHost));
        roundUs.push_back(ticks * 1000.0 / rateKHz / rounds);
      }
      std::sort(roundUs.begin(), roundUs.end());
      double median = roundUs[reps / 2], slowest = 0;
      MPI_Reduce(&median, &slowest, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
      if (report && rank == 0) {
        printf("[ ARMED-A2A ] bytes=%zu mode=%s threshold=%s ranks=%d us per round: %.2f (slowest rank's median of %d "
               "runs of %d rounds)\n",
               bytes,
               mode == AnvilLatencyMode::Armed   ? "armed"
               : mode == AnvilLatencyMode::Group ? "group"
                                                 : "put",
               threshold ? threshold : "default", nRanks, slowest, reps, rounds);
        fflush(stdout);
      }
    }

    int errors[kAnvilAllPeersErrorKinds] = {};
    ASSERT_MPI_EQ(hipSuccess, hipMemcpy(errors, dErrors, sizeof(errors), hipMemcpyDeviceToHost));
    (void)hipFree(dErrors);
    (void)hipFree(dTicks);
    (void)hipFree(dChans);
    EXPECT_EQ(errors[0], 0) << "rcclGinArmedPost failed";
    EXPECT_EQ(errors[1], 0) << "rcclGinArmedSend returned the wrong sequence number";
    EXPECT_EQ(errors[2], 0) << "a signal did not arrive";
    EXPECT_EQ(errors[3], 0) << "stale payloads";
    EXPECT_EQ(errors[4], 0) << "an armed put did not complete";
    int bad = 0;
    for (int e : errors) bad += e;
    ASSERT_MPI_EQ(0, bad);
  }
}

// rcclGinArmedDone follows the engine. Rank 0 posts a 64 MiB put and an 8 B put behind it and sends
// the first: right after the send the copy is still running (it takes about a millisecond), so Done
// must say no for it, and for the second, which is not sent yet. Once the second has been sent and
// is done, the first must be done too (puts complete in order). error[]: 0 a post that failed, 1 a
// send that returned the wrong count or sequence, 2 a put done too early, 3 the last put not done
// in time, 4 an earlier put not done after a later one.
constexpr size_t kAnvilArmedDoneBigBytes = size_t(64) << 20;

__global__ void anvilArmedDoneKernel(ncclWindow_t srcWin, ncclWindow_t dstWin, ncclGinAnvilArmedChannel_t ch,
                                     int* error, struct ncclDevComm devComm) {
  if (threadIdx.x != 0) return;
  ncclGin gin{devComm, /*ginContext=*/0};
  if (rcclGinArmedPost(gin, ch, dstWin, 0, srcWin, 0, kAnvilArmedDoneBigBytes, ncclGin_SignalInc{0}) != 1 ||
      rcclGinArmedPost(gin, ch, dstWin, kAnvilArmedDoneBigBytes, srcWin, kAnvilArmedDoneBigBytes, 8,
                       ncclGin_SignalInc{0}) != 2) {
    atomicAdd(&error[0], 1);
    return;
  }
  uint64_t seq = 0;
  if (rcclGinArmedSendMany(&ch, 1, &seq) != 1 || seq != 1) atomicAdd(&error[1], 1);
  if (rcclGinArmedDone(ch, 1)) atomicAdd(&error[2], 1);
  if (rcclGinArmedDone(ch, 2)) atomicAdd(&error[2], 1);
  if (rcclGinArmedSend(ch) != 2) atomicAdd(&error[1], 1);
  if (!anvilArmedWaitDone(ch, 2, error, 3)) return;
  if (!rcclGinArmedDone(ch, 1)) atomicAdd(&error[4], 1);
  if (rcclGinArmedSendMany(&ch, 1, &seq) != 0 || seq != 0) atomicAdd(&error[1], 1);
}

TEST_F(GinMPIDeviceTests, AnvilArmed_DoneFollowsTheCopy_SingleNode) {
  if (auto reason = armedGinSkipReason(); !reason.empty())
    GTEST_SKIP() << reason;
  if (auto reason = anvilArmedSkipReason(); !reason.empty())
    GTEST_SKIP() << reason;
  if (auto reason = armedNodeReason(); !reason.empty())
    GTEST_SKIP() << reason;
  if (!validateTestPrerequisites(/*min_processes=*/2, /*max_processes=*/2))
    GTEST_SKIP() << "Requires exactly 2 ranks";

  ASSERT_EQ(ncclSuccess, createTestCommunicator());
  SKIP_IF_GIN_UNSUPPORTED();
  ncclComm_t comm = getActiveCommunicator();
  hipStream_t stream = getActiveStream();
  const size_t windowBytes = kAnvilArmedDoneBigBytes + 8;
  std::vector<uint8_t> zeros(windowBytes, 0);
  ncclDevCommRequirements reqs = defaultGinReqs();
  reqs.ginSignalCount = 1;
  GinSymmetricBuffers buf;
  auto setup = prepareGinSymmetricBuffers(&buf, comm, windowBytes, zeros.data(), reqs);
  ASSERT_GIN_SYMMETRIC_SETUP(setup);
  constexpr int kErrorKinds = 5;
  int* dErrors = nullptr;
  ASSERT_MPI_EQ(hipSuccess, hipMalloc(&dErrors, kErrorKinds * sizeof(int)));
  ASSERT_MPI_EQ(hipSuccess, hipMemset(dErrors, 0, kErrorKinds * sizeof(int)));

  // Only rank 0 sends; rank 1 provides the destination window.
  const int rank = MPIEnvironment::world_rank;
  ncclGinAnvilArmedChannel_t ch = nullptr;
  ASSERT_MPI_EQ_ON_RANK(rank, 0, ncclSuccess,
                        rank == 0 ? ncclGinAnvilArmedChannelCreate(comm, 1, 0, &ch) : ncclSuccess);
  MPI_Barrier(MPI_COMM_WORLD);
  if (rank == 0) anvilArmedDoneKernel<<<1, 1, 0, stream>>>(buf.srcWin, buf.dstWin, ch, dErrors, buf.devComm);
  ASSERT_MPI_HIP_OK_ON_RANK(rank, 0, rank == 0 ? syncStreamWithinTimeout(stream, /*seconds=*/60) : hipSuccess);
  MPI_Barrier(MPI_COMM_WORLD);
  if (ch != nullptr) EXPECT_EQ(ncclSuccess, ncclGinAnvilArmedChannelDestroy(comm, ch));
  MPI_Barrier(MPI_COMM_WORLD);

  int errors[kErrorKinds] = {};
  ASSERT_MPI_EQ(hipSuccess, hipMemcpy(errors, dErrors, sizeof(errors), hipMemcpyDeviceToHost));
  (void)hipFree(dErrors);
  EXPECT_EQ(errors[0], 0) << "rcclGinArmedPost failed";
  EXPECT_EQ(errors[1], 0) << "a send returned the wrong count or sequence number";
  EXPECT_EQ(errors[2], 0) << "a put looked done while its copy was running, or before it was sent";
  EXPECT_EQ(errors[3], 0) << "the last put did not complete";
  EXPECT_EQ(errors[4], 0) << "an earlier put was not done after a later one";
  int bad = 0;
  for (int e : errors) bad += e;
  ASSERT_MPI_EQ(0, bad);
}

// Group rules. Rank 0 holds a group of one channel to rank 1: rcclGinArmedGroupSend sends nothing
// until the round is posted, the member cannot be sent on its own (rcclGinArmedSend, SendMany), the
// round goes out with GroupSend and completes, and GroupSend with no new round posted sends nothing.
// Rank 1 waits for the put's signal. out[0] gets the member so the host can check that
// ncclGinAnvilArmedChannelDestroy refuses it. error[]: 0 a post that failed, 1 a send that went out
// when it should not have (or did not when it should), 2 the put not done in time, 3 a wrong member
// lookup, 4 rank 1's signal missing.
constexpr int kAnvilArmedGroupRulesErrorKinds = 5;

__global__ void anvilArmedGroupRulesKernel(ncclWindow_t srcWin, ncclWindow_t dstWin, ncclGinAnvilArmedGroup_t group,
                                           int* error, ncclGinAnvilArmedChannel_t* out, struct ncclDevComm devComm) {
  if (threadIdx.x != 0) return;
  ncclGin gin{devComm, /*ginContext=*/0};
  ncclGinAnvilArmedChannel_t ch = rcclGinArmedGroupChannel(group, 0);
  out[0] = ch;
  if (ch == nullptr || rcclGinArmedGroupChannel(group, 1) != nullptr ||
      rcclGinArmedGroupChannel(group, -1) != nullptr) {
    atomicAdd(&error[3], 1);
    return;
  }
  if (rcclGinArmedGroupSend(group) != 0) atomicAdd(&error[1], 1);
  if (rcclGinArmedPost(gin, ch, dstWin, 0, srcWin, 0, 8, ncclGin_SignalInc{0}) != 1) {
    atomicAdd(&error[0], 1);
    return;
  }
  if (rcclGinArmedSend(ch) != 0) atomicAdd(&error[1], 1);
  if (rcclGinArmedSendMany(&ch, 1, nullptr) != 0) atomicAdd(&error[1], 1);
  if (rcclGinArmedDone(ch, 1)) atomicAdd(&error[1], 1);
  if (rcclGinArmedGroupSend(group) != 1) atomicAdd(&error[1], 1);
  if (!anvilArmedWaitDone(ch, 1, error, 2)) return;
  if (rcclGinArmedGroupSend(group) != 0) atomicAdd(&error[1], 1);
}

__global__ void anvilWaitSignalKernel(ncclGinSignal_t signal, uint64_t least, int* error, struct ncclDevComm devComm) {
  if (threadIdx.x != 0) return;
  ncclGin gin{devComm, /*ginContext=*/0};
  if (gin.waitSignal(ncclCoopThread(), signal, least, 64, cuda::memory_order_acquire, kAnvilArmedTimeoutCycles) !=
      ncclSuccess) {
    atomicAdd(&error[4], 1);
  }
}

TEST_F(GinMPIDeviceTests, AnvilArmed_GroupRules_SingleNode) {
  if (auto reason = armedGinSkipReason(); !reason.empty())
    GTEST_SKIP() << reason;
  if (auto reason = anvilArmedSkipReason(); !reason.empty())
    GTEST_SKIP() << reason;
  if (auto reason = armedNodeReason(); !reason.empty())
    GTEST_SKIP() << reason;
  if (!validateTestPrerequisites(/*min_processes=*/2, /*max_processes=*/2))
    GTEST_SKIP() << "Requires exactly 2 ranks";

  ASSERT_EQ(ncclSuccess, createTestCommunicator());
  SKIP_IF_GIN_UNSUPPORTED();
  ncclComm_t comm = getActiveCommunicator();
  hipStream_t stream = getActiveStream();
  const int rank = MPIEnvironment::world_rank, other = 1 - rank;
  ncclDevCommRequirements reqs = defaultGinReqs();
  reqs.ginSignalCount = 1;
  std::vector<uint8_t> zeros(64, 0);
  GinSymmetricBuffers buf;
  auto setup = prepareGinSymmetricBuffers(&buf, comm, zeros.size(), zeros.data(), reqs);
  ASSERT_GIN_SYMMETRIC_SETUP(setup);

  // Bad peer lists are refused before anything is created.
  ncclGinAnvilArmedGroup_t group = nullptr;
  const std::vector<int> self = {rank}, twice = {other, other}, nine(NCCL_GIN_ANVIL_ARMED_GROUP_MAX + 1, other);
  EXPECT_EQ(ncclInvalidArgument, ncclGinAnvilArmedGroupCreate(comm, 1, self.data(), 0, &group));
  EXPECT_EQ(ncclInvalidArgument, ncclGinAnvilArmedGroupCreate(comm, 2, twice.data(), 0, &group));
  EXPECT_EQ(ncclInvalidArgument, ncclGinAnvilArmedGroupCreate(comm, 0, twice.data(), 0, &group));
  EXPECT_EQ(ncclInvalidArgument, ncclGinAnvilArmedGroupCreate(comm, (int)nine.size(), nine.data(), 0, &group));
  EXPECT_EQ(group, nullptr);

  int* dErrors = nullptr;
  ncclGinAnvilArmedChannel_t* dOut = nullptr;
  ASSERT_MPI_EQ(hipSuccess, hipMalloc(&dErrors, kAnvilArmedGroupRulesErrorKinds * sizeof(int)));
  ASSERT_MPI_EQ(hipSuccess, hipMemset(dErrors, 0, kAnvilArmedGroupRulesErrorKinds * sizeof(int)));
  ASSERT_MPI_EQ(hipSuccess, hipMalloc(&dOut, sizeof(*dOut)));
  ASSERT_MPI_EQ_ON_RANK(rank, 0, ncclSuccess,
                        rank == 0 ? ncclGinAnvilArmedGroupCreate(comm, 1, &other, 0, &group) : ncclSuccess);
  MPI_Barrier(MPI_COMM_WORLD);
  if (rank == 0)
    anvilArmedGroupRulesKernel<<<1, 1, 0, stream>>>(buf.srcWin, buf.dstWin, group, dErrors, dOut, buf.devComm);
  else
    anvilWaitSignalKernel<<<1, 1, 0, stream>>>(0, 1, dErrors, buf.devComm);
  ASSERT_MPI_EQ(hipSuccess, syncStreamWithinTimeout(stream, /*seconds=*/60));
  MPI_Barrier(MPI_COMM_WORLD);
  if (rank == 0) {
    ncclGinAnvilArmedChannel_t member = nullptr;
    EXPECT_EQ(hipSuccess, hipMemcpy(&member, dOut, sizeof(member), hipMemcpyDeviceToHost));
    EXPECT_NE(member, nullptr);
    EXPECT_EQ(ncclInvalidUsage, ncclGinAnvilArmedChannelDestroy(comm, member)) << "a group member was destroyed alone";
    EXPECT_EQ(ncclSuccess, ncclGinAnvilArmedGroupDestroy(comm, group));
  }
  MPI_Barrier(MPI_COMM_WORLD);

  int errors[kAnvilArmedGroupRulesErrorKinds] = {};
  ASSERT_MPI_EQ(hipSuccess, hipMemcpy(errors, dErrors, sizeof(errors), hipMemcpyDeviceToHost));
  (void)hipFree(dErrors);
  (void)hipFree(dOut);
  EXPECT_EQ(errors[0], 0) << "rcclGinArmedPost failed";
  EXPECT_EQ(errors[1], 0) << "a send went out when it should not have, or not when it should";
  EXPECT_EQ(errors[2], 0) << "the group's put did not complete";
  EXPECT_EQ(errors[3], 0) << "rcclGinArmedGroupChannel returned the wrong member";
  EXPECT_EQ(errors[4], 0) << "rank 1 did not get the put's signal";
  int bad = 0;
  for (int e : errors) bad += e;
  ASSERT_MPI_EQ(0, bad);
}

// Post size bounds and SendMany's later batches, in a test of their own. Rank 0 holds a channel to
// rank 1. A post on a null channel must be refused, and Done must say no for a null channel and for
// sequence number 0. Posts of 0 bytes and of NCCL_GIN_ANVIL_ARMED_MAX_BYTES + 1 must be refused without taking a
// sequence number (the packet's copy count is bytes - 1 in 30 bits, so 0 would copy 1 GiB); an 8 B
// post then gets 1. It is sent by a SendMany of 10 entries whose only channel is at index 8, so the
// call's second batch of 8 sends it: the count must be 1, seqs[8] 1 and every other entry 0. Rank 1
// waits for the put's signal. error[]: 0 a post that failed, or one of a bad size that was not
// refused, 1 a wrong count or seqs entry, 2 the put not done in time, 4 rank 1's signal missing.
constexpr int kAnvilArmedManyEntries = 10, kAnvilArmedManyAt = 8;

__global__ void anvilArmedPostSizeKernel(ncclWindow_t srcWin, ncclWindow_t dstWin, ncclGinAnvilArmedChannel_t ch,
                                         int* error, struct ncclDevComm devComm) {
  if (threadIdx.x != 0) return;
  ncclGin gin{devComm, /*ginContext=*/0};
  // A null channel posts nothing, and Done says no for it and for sequence number 0.
  if (rcclGinArmedPost(gin, nullptr, dstWin, 0, srcWin, 0, 8, ncclGin_SignalInc{0}) != 0 ||
      rcclGinArmedDone(nullptr, 1) || rcclGinArmedDone(ch, 0)) {
    atomicAdd(&error[0], 1);
    return;
  }
  if (rcclGinArmedPost(gin, ch, dstWin, 0, srcWin, 0, 0, ncclGin_SignalInc{0}) != 0 ||
      rcclGinArmedPost(gin, ch, dstWin, 0, srcWin, 0, NCCL_GIN_ANVIL_ARMED_MAX_BYTES + 1, ncclGin_SignalInc{0}) != 0 ||
      rcclGinArmedPost(gin, ch, dstWin, 0, srcWin, 0, 8, ncclGin_SignalInc{0}) != 1) {
    atomicAdd(&error[0], 1);
    return;
  }
  ncclGinAnvilArmedChannel_t many[kAnvilArmedManyEntries] = {};
  uint64_t seqs[kAnvilArmedManyEntries];
  many[kAnvilArmedManyAt] = ch;
  for (int i = 0; i < kAnvilArmedManyEntries; ++i) seqs[i] = ~0ull;
  if (rcclGinArmedSendMany(many, kAnvilArmedManyEntries, seqs) != 1) atomicAdd(&error[1], 1);
  for (int i = 0; i < kAnvilArmedManyEntries; ++i) {
    if (seqs[i] != (i == kAnvilArmedManyAt ? 1ull : 0ull)) atomicAdd(&error[1], 1);
  }
  (void)anvilArmedWaitDone(ch, 1, error, 2);
}

TEST_F(GinMPIDeviceTests, AnvilArmed_PostSizeAndSendManyBatches_SingleNode) {
  if (auto reason = ginProxyTestSkipReason(); !reason.empty())
    GTEST_SKIP() << reason;
  if (auto reason = anvilArmedSkipReason(); !reason.empty())
    GTEST_SKIP() << reason;
  if (auto reason = singleNodeReason(); !reason.empty())
    GTEST_SKIP() << reason;
  if (!validateTestPrerequisites(/*min_processes=*/2, /*max_processes=*/2))
    GTEST_SKIP() << "Requires exactly 2 ranks";

  ASSERT_EQ(ncclSuccess, createTestCommunicator());
  SKIP_IF_GIN_UNSUPPORTED();
  ncclComm_t comm = getActiveCommunicator();
  hipStream_t stream = getActiveStream();
  const int rank = MPIEnvironment::world_rank;
  ncclDevCommRequirements reqs = defaultGinReqs();
  reqs.ginSignalCount = 1;
  std::vector<uint8_t> zeros(64, 0);
  GinSymmetricBuffers buf;
  auto setup = prepareGinSymmetricBuffers(&buf, comm, zeros.size(), zeros.data(), reqs);
  ASSERT_GIN_SYMMETRIC_SETUP(setup);
  int* dErrors = nullptr;
  ASSERT_MPI_EQ(hipSuccess, hipMalloc(&dErrors, kAnvilArmedGroupRulesErrorKinds * sizeof(int)));
  ASSERT_MPI_EQ(hipSuccess, hipMemset(dErrors, 0, kAnvilArmedGroupRulesErrorKinds * sizeof(int)));

  // Only rank 0 posts; rank 1 provides the destination window and waits for the signal.
  ncclGinAnvilArmedChannel_t ch = nullptr;
  ASSERT_MPI_EQ_ON_RANK(rank, 0, ncclSuccess,
                        rank == 0 ? ncclGinAnvilArmedChannelCreate(comm, 1, 0, &ch) : ncclSuccess);
  MPI_Barrier(MPI_COMM_WORLD);
  if (rank == 0)
    anvilArmedPostSizeKernel<<<1, 1, 0, stream>>>(buf.srcWin, buf.dstWin, ch, dErrors, buf.devComm);
  else
    anvilWaitSignalKernel<<<1, 1, 0, stream>>>(0, 1, dErrors, buf.devComm);
  ASSERT_MPI_EQ(hipSuccess, syncStreamWithinTimeout(stream, /*seconds=*/60));
  MPI_Barrier(MPI_COMM_WORLD);
  if (ch != nullptr) EXPECT_EQ(ncclSuccess, ncclGinAnvilArmedChannelDestroy(comm, ch));
  MPI_Barrier(MPI_COMM_WORLD);

  int errors[kAnvilArmedGroupRulesErrorKinds] = {};
  ASSERT_MPI_EQ(hipSuccess, hipMemcpy(errors, dErrors, sizeof(errors), hipMemcpyDeviceToHost));
  (void)hipFree(dErrors);
  EXPECT_EQ(errors[0], 0) << "rcclGinArmedPost failed, or accepted 0 bytes or more than the maximum";
  EXPECT_EQ(errors[1], 0) << "SendMany's second batch returned the wrong count or seqs";
  EXPECT_EQ(errors[2], 0) << "the put did not complete";
  EXPECT_EQ(errors[4], 0) << "rank 1 did not get the put's signal";
  int bad = 0;
  for (int e : errors) bad += e;
  ASSERT_MPI_EQ(0, bad);
}

// A group sends a round only once every member has posted it. Rank 0 holds a group of two channels, to
// ranks 1 and 2. In round 1 it posts on member 0 only, in round 2 on member 1 only, so that neither the
// first nor the last member alone decides: rcclGinArmedGroupSend must return 0, and ranks 1 and 2 check
// that nothing arrived. (rcclGinArmedDone cannot tell: it says no until the round is marked sent.) Once
// the other member has posted, GroupSend sends the round, both puts complete, and ranks 1 and 2 check
// their signal and payload. error[] as for the group rules.
//
// Posts round `round` (8 B) on `member` and expects GroupSend to return `wantSent`; if that is not 0,
// waits for the round on both members.
__global__ void anvilArmedGroupPostOneKernel(ncclWindow_t srcWin, ncclWindow_t dstWin, ncclGinAnvilArmedGroup_t group,
                                             int member, uint64_t round, uint64_t wantSent, int* error,
                                             struct ncclDevComm devComm) {
  if (threadIdx.x != 0) return;
  ncclGin gin{devComm, /*ginContext=*/0};
  ncclGinAnvilArmedChannel_t ch = rcclGinArmedGroupChannel(group, member);
  if (ch == nullptr) {
    atomicAdd(&error[3], 1);
    return;
  }
  const size_t off = (round - 1) * 8;
  if (rcclGinArmedPost(gin, ch, dstWin, off, srcWin, off, 8, ncclGin_SignalInc{0}) != round) {
    atomicAdd(&error[0], 1);
    return;
  }
  if (rcclGinArmedGroupSend(group) != wantSent) atomicAdd(&error[1], 1);
  if (wantSent == 0) return;
  for (int m = 0; m < 2; ++m) {
    if (!anvilArmedWaitDone(rcclGinArmedGroupChannel(group, m), round, error, 2)) return;
  }
}

TEST_F(GinMPIDeviceTests, AnvilArmed_GroupWaitsForEveryMember_SingleNode) {
  if (auto reason = ginProxyTestSkipReason(); !reason.empty())
    GTEST_SKIP() << reason;
  if (auto reason = anvilArmedSkipReason(); !reason.empty())
    GTEST_SKIP() << reason;
  if (auto reason = singleNodeReason(); !reason.empty())
    GTEST_SKIP() << reason;
  if (!validateTestPrerequisites(/*min_processes=*/3, /*max_processes=*/8))
    GTEST_SKIP() << "Requires 3 to 8 ranks";

  ASSERT_EQ(ncclSuccess, createTestCommunicator());
  SKIP_IF_GIN_UNSUPPORTED();
  ncclComm_t comm = getActiveCommunicator();
  hipStream_t stream = getActiveStream();
  const int rank = MPIEnvironment::world_rank;
  ncclDevCommRequirements reqs = defaultGinReqs();
  reqs.ginSignalCount = 1;
  std::vector<uint8_t> pattern(64);
  for (size_t i = 0; i < pattern.size(); ++i) pattern[i] = static_cast<uint8_t>(0x40 + i);
  GinSymmetricBuffers buf;
  auto setup = prepareGinSymmetricBuffers(&buf, comm, pattern.size(), pattern.data(), reqs);
  ASSERT_GIN_SYMMETRIC_SETUP(setup);

  int* dErrors = nullptr;
  ASSERT_MPI_EQ(hipSuccess, hipMalloc(&dErrors, kAnvilArmedGroupRulesErrorKinds * sizeof(int)));
  ASSERT_MPI_EQ(hipSuccess, hipMemset(dErrors, 0, kAnvilArmedGroupRulesErrorKinds * sizeof(int)));
  ncclGinAnvilArmedGroup_t group = nullptr;
  const int peers[2] = {1, 2};
  ASSERT_MPI_EQ_ON_RANK(rank, 0, ncclSuccess,
                        rank == 0 ? ncclGinAnvilArmedGroupCreate(comm, 2, peers, 0, &group) : ncclSuccess);
  const bool isPeer = rank == 1 || rank == 2;
  bool early = false, wrong = false;
  // True if the round's 8 bytes in this rank's destination are those at `want`.
  auto arrived = [&](int round, const uint8_t* want) {
    uint8_t got[8];
    EXPECT_EQ(hipSuccess, hipMemcpy(got, static_cast<uint8_t*>(buf.dDst) + (round - 1) * 8, 8, hipMemcpyDeviceToHost));
    return std::equal(got, got + 8, want);
  };
  const uint8_t untouched[8] = {};
  for (int round = 1; round <= 2; ++round) {
    const int first = round - 1;
    if (rank == 0)
      anvilArmedGroupPostOneKernel<<<1, 1, 0, stream>>>(buf.srcWin, buf.dstWin, group, first, round, /*wantSent=*/0,
                                                        dErrors, buf.devComm);
    ASSERT_MPI_EQ(hipSuccess, syncStreamWithinTimeout(stream, /*seconds=*/60));
    MPI_Barrier(MPI_COMM_WORLD);
    // Give a wrongly released put time to land.
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    if (isPeer) early |= !arrived(round, untouched);
    MPI_Barrier(MPI_COMM_WORLD);
    if (rank == 0)
      anvilArmedGroupPostOneKernel<<<1, 1, 0, stream>>>(buf.srcWin, buf.dstWin, group, 1 - first, round,
                                                        /*wantSent=*/round, dErrors, buf.devComm);
    else if (isPeer)
      anvilWaitSignalKernel<<<1, 1, 0, stream>>>(0, 1, dErrors, buf.devComm);
    ASSERT_MPI_EQ(hipSuccess, syncStreamWithinTimeout(stream, /*seconds=*/60));
    MPI_Barrier(MPI_COMM_WORLD);
    if (isPeer) wrong |= !arrived(round, pattern.data() + (round - 1) * 8);
  }
  if (group != nullptr) EXPECT_EQ(ncclSuccess, ncclGinAnvilArmedGroupDestroy(comm, group));
  MPI_Barrier(MPI_COMM_WORLD);

  int errors[kAnvilArmedGroupRulesErrorKinds] = {};
  ASSERT_MPI_EQ(hipSuccess, hipMemcpy(errors, dErrors, sizeof(errors), hipMemcpyDeviceToHost));
  (void)hipFree(dErrors);
  EXPECT_EQ(errors[0], 0) << "rcclGinArmedPost failed";
  EXPECT_EQ(errors[1], 0) << "a round went out before every member had posted it, or not after";
  EXPECT_EQ(errors[2], 0) << "the round's puts did not complete";
  EXPECT_EQ(errors[3], 0) << "rcclGinArmedGroupChannel returned no member";
  EXPECT_EQ(errors[4], 0) << "rank " << rank << " did not get its put's signal";
  EXPECT_FALSE(early) << "a put reached rank " << rank << " before every member had posted its round";
  EXPECT_FALSE(wrong) << "rank " << rank << " did not get a round's payload";
  int bad = early + wrong;
  for (int e : errors) bad += e;
  ASSERT_MPI_EQ(0, bad);
}

// Posting past the channel's depth. Rank 0 holds a depth-4 channel to rank 1 and keeps it full: put k
// copies source slot k % 4 to destination slot k and signals 0. After the first 4 posts a 5th must be
// refused (nothing is sent, so no slot is free). Then each round r stamps source slot r % 4 with r,
// sends put r, posts put r + 4 (retrying while put r, whose slot it reuses, is still running), and
// checks that put r + 5 is refused, as puts r + 1 .. r + 4 are parked. So the endWptr ring wraps
// kRounds / 4 times. Rank 1 waits for all kRounds signals and checks every destination slot.
// error[]: 0 a post that returned the wrong sequence, 1 a post past the depth that was not refused,
// 2 a send that returned the wrong sequence, 3 a slot never freed, 4 the last put not done.
constexpr int kAnvilArmedDepth = 4;
constexpr int kAnvilArmedPastDepthRounds = 64;
constexpr int kAnvilArmedPastDepthErrorKinds = 5;

__global__ void anvilArmedPastDepthKernel(ncclWindow_t srcWin, ncclWindow_t dstWin, uint64_t* src,
                                          ncclGinAnvilArmedChannel_t ch, int* error, struct ncclDevComm devComm) {
  if (threadIdx.x != 0) return;
  ncclGin gin{devComm, /*ginContext=*/0};
  auto post = [&](int k) {
    return rcclGinArmedPost(gin, ch, dstWin, (size_t)k * sizeof(uint64_t), srcWin,
                            (size_t)(k % kAnvilArmedDepth) * sizeof(uint64_t), sizeof(uint64_t),
                            ncclGin_SignalInc{0});
  };
  for (int k = 1; k <= kAnvilArmedDepth; ++k) {
    if (post(k) != (uint64_t)k) {
      atomicAdd(&error[0], 1);
      return;
    }
  }
  if (post(kAnvilArmedDepth + 1) != 0) atomicAdd(&error[1], 1);
  for (int r = 1; r <= kAnvilArmedPastDepthRounds; ++r) {
    // Put r - 4 used this source slot and is done: post r waited for it.
    src[r % kAnvilArmedDepth] = (uint64_t)r;
    if (rcclGinArmedSend(ch) != (uint64_t)r) atomicAdd(&error[2], 1);
    const int next = r + kAnvilArmedDepth;
    if (next > kAnvilArmedPastDepthRounds) continue;
    const uint64_t t0 = clock64();
    uint64_t seq = 0;
    while ((seq = post(next)) == 0) {
      if (clock64() - t0 > kAnvilArmedTimeoutCycles) {
        atomicAdd(&error[3], 1);
        return;
      }
    }
    if (seq != (uint64_t)next) atomicAdd(&error[0], 1);
    // Past the last round the address would leave the window, which refuses the post for another reason.
    if (next + 1 <= kAnvilArmedPastDepthRounds && post(next + 1) != 0) atomicAdd(&error[1], 1);
  }
  (void)anvilArmedWaitDone(ch, kAnvilArmedPastDepthRounds, error, 4);
}

// Rank 1's side: waits for `rounds` puts on signal 0 and checks destination slot k holds k.
// error[]: 0 the signals did not all arrive, 1 a wrong payload.
__global__ void anvilArmedCheckSlotsKernel(const uint64_t* dst, int rounds, int* error, struct ncclDevComm devComm) {
  if (threadIdx.x != 0) return;
  ncclGin gin{devComm, /*ginContext=*/0};
  if (gin.waitSignal(ncclCoopThread(), 0, rounds, 64, cuda::memory_order_acquire, kAnvilArmedTimeoutCycles) !=
      ncclSuccess) {
    atomicAdd(&error[0], 1);
    return;
  }
  for (int k = 1; k <= rounds; ++k) {
    if (dst[k] != (uint64_t)k) atomicAdd(&error[1], 1);
  }
}

TEST_F(GinMPIDeviceTests, AnvilArmed_PastDepth_SingleNode) {
  if (auto reason = ginProxyTestSkipReason(); !reason.empty())
    GTEST_SKIP() << reason;
  if (auto reason = anvilArmedSkipReason(); !reason.empty())
    GTEST_SKIP() << reason;
  if (auto reason = singleNodeReason(); !reason.empty())
    GTEST_SKIP() << reason;
  if (!validateTestPrerequisites(/*min_processes=*/2, /*max_processes=*/2))
    GTEST_SKIP() << "Requires exactly 2 ranks";

  ASSERT_EQ(ncclSuccess, createTestCommunicator());
  SKIP_IF_GIN_UNSUPPORTED();
  ncclComm_t comm = getActiveCommunicator();
  hipStream_t stream = getActiveStream();
  const int rank = MPIEnvironment::world_rank;
  // Slot 0 of the destination is unused: put k lands in slot k.
  std::vector<uint8_t> zeros((kAnvilArmedPastDepthRounds + 1) * sizeof(uint64_t), 0);
  ncclDevCommRequirements reqs = defaultGinReqs();
  reqs.ginSignalCount = 1;
  GinSymmetricBuffers buf;
  auto setup = prepareGinSymmetricBuffers(&buf, comm, zeros.size(), zeros.data(), reqs);
  ASSERT_GIN_SYMMETRIC_SETUP(setup);
  int* dErrors = nullptr;
  ASSERT_MPI_EQ(hipSuccess, hipMalloc(&dErrors, kAnvilArmedPastDepthErrorKinds * sizeof(int)));
  ASSERT_MPI_EQ(hipSuccess, hipMemset(dErrors, 0, kAnvilArmedPastDepthErrorKinds * sizeof(int)));

  ncclGinAnvilArmedChannel_t ch = nullptr;
  ASSERT_MPI_EQ_ON_RANK(rank, 0, ncclSuccess,
                        rank == 0 ? ncclGinAnvilArmedChannelCreate(comm, 1, kAnvilArmedDepth, &ch) : ncclSuccess);
  MPI_Barrier(MPI_COMM_WORLD);
  if (rank == 0) {
    anvilArmedPastDepthKernel<<<1, 1, 0, stream>>>(buf.srcWin, buf.dstWin, static_cast<uint64_t*>(buf.dSrc), ch,
                                                   dErrors, buf.devComm);
  } else {
    anvilArmedCheckSlotsKernel<<<1, 1, 0, stream>>>(static_cast<const uint64_t*>(buf.dDst),
                                                    kAnvilArmedPastDepthRounds, dErrors, buf.devComm);
  }
  ASSERT_MPI_EQ(hipSuccess, syncStreamWithinTimeout(stream, /*seconds=*/60));
  MPI_Barrier(MPI_COMM_WORLD);
  if (ch != nullptr) EXPECT_EQ(ncclSuccess, ncclGinAnvilArmedChannelDestroy(comm, ch));
  MPI_Barrier(MPI_COMM_WORLD);

  int errors[kAnvilArmedPastDepthErrorKinds] = {};
  ASSERT_MPI_EQ(hipSuccess, hipMemcpy(errors, dErrors, sizeof(errors), hipMemcpyDeviceToHost));
  (void)hipFree(dErrors);
  if (rank == 0) {
    EXPECT_EQ(errors[0], 0) << "rcclGinArmedPost returned the wrong sequence number";
    EXPECT_EQ(errors[1], 0) << "a post past the channel's depth was not refused";
    EXPECT_EQ(errors[2], 0) << "rcclGinArmedSend returned the wrong sequence number";
    EXPECT_EQ(errors[3], 0) << "a slot was never freed for the next post";
    EXPECT_EQ(errors[4], 0) << "the last put did not complete";
  } else {
    EXPECT_EQ(errors[0], 0) << "not every put's signal arrived";
    EXPECT_EQ(errors[1], 0) << "wrong payloads";
  }
  int bad = 0;
  for (int e : errors) bad += e;
  ASSERT_MPI_EQ(0, bad);
}

// Destroy releases what was posted and never sent. Rank 0 posts one put on a channel (bytes [0, 64) of
// its source to [0, 64) on rank 1, signal 0) and one on a group member ([64, 128), signal 1), sends
// neither, and destroys the channel and the group. Rank 1 checks that nothing arrived before the
// destroy, then waits for both signals and checks both payloads. error[]: 0 a post that failed, 1 a
// signal that did not arrive.
constexpr size_t kAnvilArmedParkBytes = 64;

__global__ void anvilArmedPostOnlyKernel(ncclWindow_t srcWin, ncclWindow_t dstWin, ncclGinAnvilArmedChannel_t ch,
                                         ncclGinAnvilArmedGroup_t group, int* error, struct ncclDevComm devComm) {
  if (threadIdx.x != 0) return;
  ncclGin gin{devComm, /*ginContext=*/0};
  if (rcclGinArmedPost(gin, ch, dstWin, 0, srcWin, 0, kAnvilArmedParkBytes, ncclGin_SignalInc{0}) != 1 ||
      rcclGinArmedPost(gin, rcclGinArmedGroupChannel(group, 0), dstWin, kAnvilArmedParkBytes, srcWin,
                       kAnvilArmedParkBytes, kAnvilArmedParkBytes, ncclGin_SignalInc{1}) != 1) {
    atomicAdd(&error[0], 1);
  }
}

__global__ void anvilArmedWaitBothKernel(int* error, struct ncclDevComm devComm) {
  if (threadIdx.x != 0) return;
  ncclGin gin{devComm, /*ginContext=*/0};
  for (ncclGinSignal_t s = 0; s < 2; ++s) {
    if (gin.waitSignal(ncclCoopThread(), s, 1, 64, cuda::memory_order_acquire, kAnvilArmedTimeoutCycles) !=
        ncclSuccess) {
      atomicAdd(&error[1], 1);
    }
  }
}

TEST_F(GinMPIDeviceTests, AnvilArmed_DestroyReleasesParkedPuts_SingleNode) {
  if (auto reason = ginProxyTestSkipReason(); !reason.empty())
    GTEST_SKIP() << reason;
  if (auto reason = anvilArmedSkipReason(); !reason.empty())
    GTEST_SKIP() << reason;
  if (auto reason = singleNodeReason(); !reason.empty())
    GTEST_SKIP() << reason;
  if (!validateTestPrerequisites(/*min_processes=*/2, /*max_processes=*/2))
    GTEST_SKIP() << "Requires exactly 2 ranks";

  ASSERT_EQ(ncclSuccess, createTestCommunicator());
  SKIP_IF_GIN_UNSUPPORTED();
  ncclComm_t comm = getActiveCommunicator();
  hipStream_t stream = getActiveStream();
  const int rank = MPIEnvironment::world_rank, other = 1 - rank;
  constexpr size_t kBytes = 2 * kAnvilArmedParkBytes;
  std::vector<uint8_t> pattern(kBytes);
  for (size_t i = 0; i < kBytes; ++i) pattern[i] = static_cast<uint8_t>(0x40 + i);
  ncclDevCommRequirements reqs = defaultGinReqs();
  reqs.ginSignalCount = 2;
  GinSymmetricBuffers buf;
  auto setup = prepareGinSymmetricBuffers(&buf, comm, kBytes, pattern.data(), reqs);
  ASSERT_GIN_SYMMETRIC_SETUP(setup);
  int* dErrors = nullptr;
  ASSERT_MPI_EQ(hipSuccess, hipMalloc(&dErrors, 2 * sizeof(int)));
  ASSERT_MPI_EQ(hipSuccess, hipMemset(dErrors, 0, 2 * sizeof(int)));

  ncclGinAnvilArmedChannel_t ch = nullptr;
  ncclGinAnvilArmedGroup_t group = nullptr;
  ASSERT_MPI_EQ_ON_RANK(rank, 0, ncclSuccess,
                        rank == 0 ? ncclGinAnvilArmedChannelCreate(comm, other, 0, &ch) : ncclSuccess);
  ASSERT_MPI_EQ_ON_RANK(rank, 0, ncclSuccess,
                        rank == 0 ? ncclGinAnvilArmedGroupCreate(comm, 1, &other, 0, &group) : ncclSuccess);
  if (rank == 0) anvilArmedPostOnlyKernel<<<1, 1, 0, stream>>>(buf.srcWin, buf.dstWin, ch, group, dErrors, buf.devComm);
  ASSERT_MPI_HIP_OK_ON_RANK(rank, 0, rank == 0 ? syncStreamWithinTimeout(stream, /*seconds=*/60) : hipSuccess);
  MPI_Barrier(MPI_COMM_WORLD);

  // The posts are parked: give a wrongly released put time to land, then check nothing did.
  std::vector<uint8_t> got(kBytes, 0xff);
  if (rank == 1) {
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    EXPECT_EQ(hipSuccess, hipMemcpy(got.data(), buf.dDst, kBytes, hipMemcpyDeviceToHost));
    EXPECT_EQ(got, std::vector<uint8_t>(kBytes, 0)) << "a posted put went out before it was sent";
  }
  MPI_Barrier(MPI_COMM_WORLD);

  if (rank == 0) {
    EXPECT_EQ(ncclSuccess, ncclGinAnvilArmedChannelDestroy(comm, ch));
    EXPECT_EQ(ncclSuccess, ncclGinAnvilArmedGroupDestroy(comm, group));
  } else {
    anvilArmedWaitBothKernel<<<1, 1, 0, stream>>>(dErrors, buf.devComm);
  }
  ASSERT_MPI_EQ(hipSuccess, syncStreamWithinTimeout(stream, /*seconds=*/60));
  MPI_Barrier(MPI_COMM_WORLD);

  int errors[2] = {};
  ASSERT_MPI_EQ(hipSuccess, hipMemcpy(errors, dErrors, sizeof(errors), hipMemcpyDeviceToHost));
  (void)hipFree(dErrors);
  EXPECT_EQ(errors[0], 0) << "rcclGinArmedPost failed";
  EXPECT_EQ(errors[1], 0) << "a destroyed channel's parked put never arrived";
  if (rank == 1) {
    EXPECT_EQ(hipSuccess, hipMemcpy(got.data(), buf.dDst, kBytes, hipMemcpyDeviceToHost));
    EXPECT_EQ(got, pattern) << "the released puts' payloads are wrong";
  }
  int bad = errors[0] + errors[1] + (rank == 1 && got != pattern ? 1 : 0);
  ASSERT_MPI_EQ(0, bad);
}

// Group destroy releases every member's parked puts, up to the member with the most. Rank 0 holds a
// group of two members, to ranks 1 and 2, and posts one put on member 0 (bytes [0, 64) of its source
// to rank 1) and two on member 1 ([0, 64) and [64, 128) to rank 2), all on signal 0, and sends none.
// Ranks 1 and 2 check that nothing arrived before the destroy, then wait for 1 and 2 signals and
// check the payloads: a destroy that raised the shared trigger to member 0's count, or the lowest,
// would leave member 1's second put parked. error[]: 0 a post that failed, 4 a signal missing.
__global__ void anvilArmedPostUnevenKernel(ncclWindow_t srcWin, ncclWindow_t dstWin, ncclGinAnvilArmedGroup_t group,
                                           int* error, struct ncclDevComm devComm) {
  if (threadIdx.x != 0) return;
  ncclGin gin{devComm, /*ginContext=*/0};
  ncclGinAnvilArmedChannel_t ch0 = rcclGinArmedGroupChannel(group, 0), ch1 = rcclGinArmedGroupChannel(group, 1);
  if (rcclGinArmedPost(gin, ch0, dstWin, 0, srcWin, 0, kAnvilArmedParkBytes, ncclGin_SignalInc{0}) != 1 ||
      rcclGinArmedPost(gin, ch1, dstWin, 0, srcWin, 0, kAnvilArmedParkBytes, ncclGin_SignalInc{0}) != 1 ||
      rcclGinArmedPost(gin, ch1, dstWin, kAnvilArmedParkBytes, srcWin, kAnvilArmedParkBytes, kAnvilArmedParkBytes,
                       ncclGin_SignalInc{0}) != 2) {
    atomicAdd(&error[0], 1);
  }
}

TEST_F(GinMPIDeviceTests, AnvilArmed_GroupDestroyReleasesEveryMember_SingleNode) {
  if (auto reason = ginProxyTestSkipReason(); !reason.empty())
    GTEST_SKIP() << reason;
  if (auto reason = anvilArmedSkipReason(); !reason.empty())
    GTEST_SKIP() << reason;
  if (auto reason = singleNodeReason(); !reason.empty())
    GTEST_SKIP() << reason;
  if (!validateTestPrerequisites(/*min_processes=*/3, /*max_processes=*/8))
    GTEST_SKIP() << "Requires 3 to 8 ranks";

  ASSERT_EQ(ncclSuccess, createTestCommunicator());
  SKIP_IF_GIN_UNSUPPORTED();
  ncclComm_t comm = getActiveCommunicator();
  hipStream_t stream = getActiveStream();
  const int rank = MPIEnvironment::world_rank;
  constexpr size_t kBytes = 2 * kAnvilArmedParkBytes;
  std::vector<uint8_t> pattern(kBytes);
  for (size_t i = 0; i < kBytes; ++i) pattern[i] = static_cast<uint8_t>(0x40 + i);
  ncclDevCommRequirements reqs = defaultGinReqs();
  reqs.ginSignalCount = 1;
  GinSymmetricBuffers buf;
  auto setup = prepareGinSymmetricBuffers(&buf, comm, kBytes, pattern.data(), reqs);
  ASSERT_GIN_SYMMETRIC_SETUP(setup);
  int* dErrors = nullptr;
  ASSERT_MPI_EQ(hipSuccess, hipMalloc(&dErrors, kAnvilArmedGroupRulesErrorKinds * sizeof(int)));
  ASSERT_MPI_EQ(hipSuccess, hipMemset(dErrors, 0, kAnvilArmedGroupRulesErrorKinds * sizeof(int)));

  ncclGinAnvilArmedGroup_t group = nullptr;
  const int peers[2] = {1, 2};
  ASSERT_MPI_EQ_ON_RANK(rank, 0, ncclSuccess,
                        rank == 0 ? ncclGinAnvilArmedGroupCreate(comm, 2, peers, 0, &group) : ncclSuccess);
  if (rank == 0) anvilArmedPostUnevenKernel<<<1, 1, 0, stream>>>(buf.srcWin, buf.dstWin, group, dErrors, buf.devComm);
  ASSERT_MPI_HIP_OK_ON_RANK(rank, 0, rank == 0 ? syncStreamWithinTimeout(stream, /*seconds=*/60) : hipSuccess);
  MPI_Barrier(MPI_COMM_WORLD);

  // The posts are parked: give a wrongly released put time to land, then check nothing did.
  const size_t expectBytes = rank == 1 ? kAnvilArmedParkBytes : rank == 2 ? kBytes : 0;
  std::vector<uint8_t> got(kBytes, 0xff);
  if (expectBytes != 0) {
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    EXPECT_EQ(hipSuccess, hipMemcpy(got.data(), buf.dDst, kBytes, hipMemcpyDeviceToHost));
    EXPECT_EQ(got, std::vector<uint8_t>(kBytes, 0)) << "a posted put went out before it was sent";
  }
  MPI_Barrier(MPI_COMM_WORLD);

  ncclResult_t destroyed = ncclSuccess;
  if (rank == 0)
    destroyed = ncclGinAnvilArmedGroupDestroy(comm, group);
  else if (expectBytes != 0)
    anvilWaitSignalKernel<<<1, 1, 0, stream>>>(0, expectBytes / kAnvilArmedParkBytes, dErrors, buf.devComm);
  ASSERT_MPI_EQ(hipSuccess, syncStreamWithinTimeout(stream, /*seconds=*/60));
  MPI_Barrier(MPI_COMM_WORLD);

  int errors[kAnvilArmedGroupRulesErrorKinds] = {};
  ASSERT_MPI_EQ(hipSuccess, hipMemcpy(errors, dErrors, sizeof(errors), hipMemcpyDeviceToHost));
  (void)hipFree(dErrors);
  EXPECT_EQ(destroyed, ncclSuccess) << "a member's parked put did not drain";
  EXPECT_EQ(errors[0], 0) << "rcclGinArmedPost failed";
  EXPECT_EQ(errors[4], 0) << "rank " << rank << " did not get every parked put's signal";
  bool payloadOk = true;
  if (expectBytes != 0) {
    EXPECT_EQ(hipSuccess, hipMemcpy(got.data(), buf.dDst, kBytes, hipMemcpyDeviceToHost));
    payloadOk = std::equal(got.begin(), got.begin() + expectBytes, pattern.begin());
    EXPECT_TRUE(payloadOk) << "the released puts' payloads are wrong on rank " << rank;
  }
  int bad = errors[0] + errors[4] + (payloadOk ? 0 : 1) + (destroyed == ncclSuccess ? 0 : 1);
  ASSERT_MPI_EQ(0, bad);
}

// Channel creation refuses what it cannot serve: an out-of-range peer, and a channel past
// RCCL_GIN_ARMED_MAX_QUEUES (default 12) SDMA queues on the GPU. That budget includes the backend's
// queues, at least one per rank on the node (this one included), so fewer than 12 - nRanks channels
// fit, and at least one must.
TEST_F(GinMPIDeviceTests, AnvilArmed_CreateLimits_SingleNode) {
  if (auto reason = armedGinSkipReason(); !reason.empty())
    GTEST_SKIP() << reason;
  if (auto reason = anvilArmedSkipReason(); !reason.empty())
    GTEST_SKIP() << reason;
  if (auto reason = armedNodeReason(); !reason.empty())
    GTEST_SKIP() << reason;
  if (!validateTestPrerequisites(/*min_processes=*/2, /*max_processes=*/2))
    GTEST_SKIP() << "Requires exactly 2 ranks";
  if (std::getenv("RCCL_GIN_ARMED_MAX_QUEUES") != nullptr)
    GTEST_SKIP() << "Checks the default RCCL_GIN_ARMED_MAX_QUEUES";

  ASSERT_EQ(ncclSuccess, createTestCommunicator());
  SKIP_IF_GIN_UNSUPPORTED();
  ncclComm_t comm = getActiveCommunicator();
  // The backend's queues, which an armed channel needs, exist once a devComm has been created.
  ncclDevCommRequirements reqs = defaultGinReqs();
  reqs.ginSignalCount = 1;
  std::vector<uint8_t> zeros(64, 0);
  GinSymmetricBuffers buf;
  auto setup = prepareGinSymmetricBuffers(&buf, comm, zeros.size(), zeros.data(), reqs);
  ASSERT_GIN_SYMMETRIC_SETUP(setup);

  const int peer = 1 - MPIEnvironment::world_rank;
  ncclGinAnvilArmedChannel_t ch = nullptr;
  EXPECT_EQ(ncclInvalidArgument, ncclGinAnvilArmedChannelCreate(comm, /*peer=*/2, 0, &ch));
  std::vector<ncclGinAnvilArmedChannel_t> made;
  ncclResult_t res = ncclSuccess;
  for (int i = 0; i < 16 && res == ncclSuccess; ++i) {
    res = ncclGinAnvilArmedChannelCreate(comm, peer, /*depth=*/16, &ch);
    if (res == ncclSuccess) made.push_back(ch);
  }
  constexpr size_t kDefaultMaxQueues = 12;
  EXPECT_EQ(res, ncclInvalidUsage) << "a channel past the queue budget must be refused";
  EXPECT_GE(made.size(), 1u);
  EXPECT_LE(made.size(), kDefaultMaxQueues - (size_t)MPIEnvironment::world_size)
      << "the budget must count the backend's queues";
  for (auto c : made) EXPECT_EQ(ncclSuccess, ncclGinAnvilArmedChannelDestroy(comm, c));
  MPI_Barrier(MPI_COMM_WORLD);
}

// How many armed channels to `peer` fit in the GPU's queue budget now; all are destroyed again.
static int anvilArmedChannelsUntilRefused(ncclComm_t comm, int peer) {
  std::vector<ncclGinAnvilArmedChannel_t> made;
  ncclGinAnvilArmedChannel_t ch = nullptr;
  for (int i = 0; i < 64 && ncclGinAnvilArmedChannelCreate(comm, peer, /*depth=*/16, &ch) == ncclSuccess; ++i)
    made.push_back(ch);
  for (auto c : made) EXPECT_EQ(ncclSuccess, ncclGinAnvilArmedChannelDestroy(comm, c));
  return (int)made.size();
}

// A group that fails at a later member gives back the queues of the members it had made. The queue budget
// is checked for the whole group up front, so the second member fails here on a GPU that this process
// cannot find (its bus ID is replaced for the call).
TEST_F(GinMPIDeviceTests, AnvilArmed_FailedGroupGivesBackQueues_SingleNode) {
  if (auto reason = ginProxyTestSkipReason(); !reason.empty())
    GTEST_SKIP() << reason;
  if (auto reason = anvilArmedSkipReason(); !reason.empty())
    GTEST_SKIP() << reason;
  if (auto reason = singleNodeReason(); !reason.empty())
    GTEST_SKIP() << reason;
  if (!validateTestPrerequisites(/*min_processes=*/3, /*max_processes=*/8))
    GTEST_SKIP() << "Requires 3 to 8 ranks";

  ASSERT_EQ(ncclSuccess, createTestCommunicator());
  SKIP_IF_GIN_UNSUPPORTED();
  ncclComm_t comm = getActiveCommunicator();
  ncclDevCommRequirements reqs = defaultGinReqs();
  reqs.ginSignalCount = 1;
  std::vector<uint8_t> zeros(64, 0);
  GinSymmetricBuffers buf;
  auto setup = prepareGinSymmetricBuffers(&buf, comm, zeros.size(), zeros.data(), reqs);
  ASSERT_GIN_SYMMETRIC_SETUP(setup);

  const int rank = MPIEnvironment::world_rank, nRanks = MPIEnvironment::world_size;
  const int peers[2] = {(rank + 1) % nRanks, (rank + 2) % nRanks};
  const int before = anvilArmedChannelsUntilRefused(comm, peers[0]);
  // Room for both members, so the budget check lets the group through to the second one.
  ASSERT_MPI_TRUE(before >= 2);

  ncclGinAnvilArmedGroup_t group = nullptr;
  int64_t& busId = comm->peerInfo[peers[1]].busId;
  const int64_t realBusId = busId;
  busId = int64_t{0xffff} << 20;  // ffff:00:00.0
  const ncclResult_t refused = ncclGinAnvilArmedGroupCreate(comm, 2, peers, 0, &group);
  busId = realBusId;
  EXPECT_EQ(ncclInvalidUsage, refused);
  EXPECT_EQ(group, nullptr);
  EXPECT_EQ(anvilArmedChannelsUntilRefused(comm, peers[0]), before)
      << "a refused group must give back the queues of the members it had made";

  // With the real bus ID the same group is made, so nothing else refused it.
  EXPECT_EQ(ncclSuccess, ncclGinAnvilArmedGroupCreate(comm, 2, peers, 0, &group));
  if (group != nullptr) EXPECT_EQ(ncclSuccess, ncclGinAnvilArmedGroupDestroy(comm, group));
  MPI_Barrier(MPI_COMM_WORLD);
}

// Expects comm, on which Anvil SDMA is not active, to refuse a channel and a group to `peer`, a rank on
// this host to which the process already has an Anvil SDMA queue.
static void expectArmedRefusedWithoutAnvil(ncclComm_t comm, int peer) {
  ncclGinAnvilArmedChannel_t ch = nullptr;
  EXPECT_EQ(ncclInvalidUsage, ncclGinAnvilArmedChannelCreate(comm, peer, 0, &ch));
  EXPECT_EQ(ch, nullptr);
  if (ch != nullptr) (void)ncclGinAnvilArmedChannelDestroy(comm, ch);
  ncclGinAnvilArmedGroup_t group = nullptr;
  EXPECT_EQ(ncclInvalidUsage, ncclGinAnvilArmedGroupCreate(comm, 1, &peer, 0, &group));
  EXPECT_EQ(group, nullptr);
  if (group != nullptr) (void)ncclGinAnvilArmedGroupDestroy(comm, group);
}

// The backend's queues are per process, so finding one to the peer does not mean Anvil SDMA is active on
// this communicator. Here its backend list is emptied for the calls; the two-host test below has a real
// communicator without Anvil SDMA.
TEST_F(GinMPIDeviceTests, AnvilArmed_RefusedWithoutActiveBackend_SingleNode) {
  if (auto reason = ginProxyTestSkipReason(); !reason.empty())
    GTEST_SKIP() << reason;
  if (auto reason = anvilArmedSkipReason(); !reason.empty())
    GTEST_SKIP() << reason;
  if (auto reason = singleNodeReason(); !reason.empty())
    GTEST_SKIP() << reason;
  if (!validateTestPrerequisites(/*min_processes=*/2, /*max_processes=*/2))
    GTEST_SKIP() << "Requires exactly 2 ranks";

  ASSERT_EQ(ncclSuccess, createTestCommunicator());
  SKIP_IF_GIN_UNSUPPORTED();
  ncclComm_t comm = getActiveCommunicator();
  ncclDevCommRequirements reqs = defaultGinReqs();
  reqs.ginSignalCount = 1;
  std::vector<uint8_t> zeros(64, 0);
  GinSymmetricBuffers buf;
  auto setup = prepareGinSymmetricBuffers(&buf, comm, zeros.size(), zeros.data(), reqs);
  ASSERT_GIN_SYMMETRIC_SETUP(setup);

  const int peer = 1 - MPIEnvironment::world_rank;
  const int active = comm->ginState.numActiveBackends;
  comm->ginState.numActiveBackends = 0;
  expectArmedRefusedWithoutAnvil(comm, peer);
  comm->ginState.numActiveBackends = active;

  ncclGinAnvilArmedChannel_t ch = nullptr;
  EXPECT_EQ(ncclSuccess, ncclGinAnvilArmedChannelCreate(comm, peer, 0, &ch));
  if (ch != nullptr) EXPECT_EQ(ncclSuccess, ncclGinAnvilArmedChannelDestroy(comm, ch));
  MPI_Barrier(MPI_COMM_WORLD);
}

// 2 ranks on each of 2 hosts, outside a fabric pod: the world communicator has no Anvil SDMA, a per-host
// split of it does. The split's queues must not let the world communicator make a channel.
TEST_F(GinMPIDeviceTests, AnvilArmed_OtherCommsQueuesNotUsed_TwoNodes) {
  if (auto reason = ginEnvDisabledReason(); !reason.empty())
    GTEST_SKIP() << reason;
  if (auto reason = anvilArmedSkipReason(); !reason.empty())
    GTEST_SKIP() << reason;
  if (auto reason = cuMemReason(); !reason.empty())
    GTEST_SKIP() << reason;
  if (auto reason = mpiCoordinatedSkipReason(
          !validateTestPrerequisites(/*min_processes=*/4, /*max_processes=*/4,
                                     /*require_power_of_two=*/false, /*min_nodes=*/2, /*max_nodes=*/2) ||
              nodeLocalRanks() != 2,
          "Requires exactly 4 ranks, 2 on each of 2 hosts");
      !reason.empty())
    GTEST_SKIP() << reason;

  ASSERT_EQ(ncclSuccess, createTestCommunicator());
  ncclComm_t world = getActiveCommunicator();
  if (auto reason = mpiCoordinatedSkipReason(activeGinBackend(world, NCCL_GIN_TYPE_ANVIL_SDMA) != nullptr,
                                             "Anvil SDMA spans the hosts (a fabric pod run)");
      !reason.empty())
    GTEST_SKIP() << reason;
  ncclComm_t host = nullptr;
  ASSERT_MPI_EQ(ncclSuccess, ncclCommSplit(world, world->topo->hostIdx, world->rank, &host, nullptr));
  ASSERT_MPI_TRUE(host != nullptr);
  auto hostCleanup = makeScopeGuard([&]() { (void)ncclCommDestroy(host); });
  ASSERT_MPI_TRUE(activeGinBackend(host, NCCL_GIN_TYPE_ANVIL_SDMA) != nullptr);
  // Connects the backend, which makes its queues.
  ncclDevCommRequirements reqs = defaultGinReqs();
  reqs.ginSignalCount = 1;
  ncclDevComm hostDev{};
  ASSERT_MPI_EQ(ncclSuccess, ncclDevCommCreate(host, &reqs, &hostDev));
  auto devCleanup = makeScopeGuard([&]() { (void)ncclDevCommDestroy(host, &hostDev); });

  int worldPeer = -1;
  for (int r = 0; r < world->nRanks; ++r) {
    if (r != world->rank && world->peerInfo[r].hostHash == world->peerInfo[world->rank].hostHash) worldPeer = r;
  }
  ASSERT_MPI_TRUE(worldPeer >= 0);
  expectArmedRefusedWithoutAnvil(world, worldPeer);

  ncclGinAnvilArmedChannel_t ch = nullptr;
  EXPECT_EQ(ncclSuccess, ncclGinAnvilArmedChannelCreate(host, 1 - host->rank, 0, &ch));
  if (ch != nullptr) EXPECT_EQ(ncclSuccess, ncclGinAnvilArmedChannelDestroy(host, ch));
  MPI_Barrier(MPI_COMM_WORLD);
}

// Done asked from another workgroup than the one that posts and sends, over several rounds. In each,
// block 0 of rank 0 posts and sends put k (large, so it is still copying), and only then puts k + 1 and
// k + 2 (8 B) behind it. The last block asks Done(k) while put k copies, which brings the line of
// endWptr slots into its CU's cache while slots k + 1 and k + 2 are still 0, then Done(k + 2) once
// those have been sent. Each yes from Done is checked against fresh loads of the queue's read index and
// the put's end. The blocks hand off with relaxed flags, so only Done's own ordering makes the slots
// visible; the blocks in between exit at once, to put the two on different CUs. error[]: 0 a post or
// send failed or a hand-off timed out, 1 Done said yes before the read index reached the put, 2 a put
// not done in time, 3 (not an error) rounds where put k had finished before Done(k + 2) was asked.
constexpr int kAnvilArmedOtherBlockErrorKinds = 4;
constexpr int kAnvilArmedOtherBlockRounds = 32;
constexpr int kAnvilArmedOtherBlockGrid = 64;
constexpr size_t kAnvilArmedOtherBlockBigBytes = 16u << 20;

__device__ bool anvilArmedFlagWait(int* flag, int want, int* error) {
  const uint64_t t0 = clock64();
  while (__scoped_atomic_load_n(flag, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) < want) {
    if (clock64() - t0 > kAnvilArmedTimeoutCycles) {
      atomicAdd(&error[0], 1);
      return false;
    }
  }
  return true;
}

// True if the queue's read index, loaded fresh, has passed put `seq`'s end, also loaded fresh.
__device__ bool anvilArmedPassedFresh(ncclGinAnvilArmedChannel_t ch, uint64_t seq) {
  auto* q = nccl::gin::anvil::armed::queueOf(ch);
  const uint64_t end = __scoped_atomic_load_n(&ch->endWptr[seq % ch->depth], __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
  return __scoped_atomic_load_n(q->rptr, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) >= end;
}

__global__ void anvilArmedOtherBlockKernel(ncclWindow_t srcWin, ncclWindow_t dstWin, ncclGinAnvilArmedChannel_t ch,
                                           int* flag, int* error, struct ncclDevComm devComm) {
  if (threadIdx.x != 0) return;
  if (blockIdx.x == 0) {
    ncclGin gin{devComm, /*ginContext=*/0};
    for (int r = 0; r < kAnvilArmedOtherBlockRounds; ++r) {
      const uint64_t k = 3 * (uint64_t)r + 1;
      if (rcclGinArmedPost(gin, ch, dstWin, 0, srcWin, 0, kAnvilArmedOtherBlockBigBytes, ncclGin_SignalInc{0}) != k ||
          rcclGinArmedSend(ch) != k) {
        atomicAdd(&error[0], 1);
        __scoped_atomic_store_n(flag, 1 << 30, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
        return;
      }
      __scoped_atomic_store_n(flag, 4 * r + 1, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
      if (!anvilArmedFlagWait(flag, 4 * r + 2, error)) return;
      if (rcclGinArmedPost(gin, ch, dstWin, 0, srcWin, 0, 8, ncclGin_SignalInc{0}) != k + 1 ||
          rcclGinArmedPost(gin, ch, dstWin, 0, srcWin, 0, 8, ncclGin_SignalInc{0}) != k + 2 ||
          rcclGinArmedSend(ch) != k + 1 || rcclGinArmedSend(ch) != k + 2) {
        atomicAdd(&error[0], 1);
      }
      __scoped_atomic_store_n(flag, 4 * r + 3, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
      if (!anvilArmedFlagWait(flag, 4 * r + 4, error)) return;
    }
    return;
  }
  if (blockIdx.x != gridDim.x - 1) return;
  for (int r = 0; r < kAnvilArmedOtherBlockRounds; ++r) {
    const uint64_t k = 3 * (uint64_t)r + 1;
    if (!anvilArmedFlagWait(flag, 4 * r + 1, error)) return;
    if (rcclGinArmedDone(ch, k) && !anvilArmedPassedFresh(ch, k)) atomicAdd(&error[1], 1);
    __scoped_atomic_store_n(flag, 4 * r + 2, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
    if (!anvilArmedFlagWait(flag, 4 * r + 3, error)) return;
    if (anvilArmedPassedFresh(ch, k)) atomicAdd(&error[3], 1);
    const uint64_t t0 = clock64();
    while (!rcclGinArmedDone(ch, k + 2)) {
      if (clock64() - t0 > kAnvilArmedTimeoutCycles) {
        atomicAdd(&error[2], 1);
        return;
      }
    }
    if (!anvilArmedPassedFresh(ch, k + 2)) atomicAdd(&error[1], 1);
    __scoped_atomic_store_n(flag, 4 * r + 4, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
  }
}

TEST_F(GinMPIDeviceTests, AnvilArmed_DoneFromAnotherBlock_SingleNode) {
  if (auto reason = ginProxyTestSkipReason(); !reason.empty())
    GTEST_SKIP() << reason;
  if (auto reason = anvilArmedSkipReason(); !reason.empty())
    GTEST_SKIP() << reason;
  if (auto reason = singleNodeReason(); !reason.empty())
    GTEST_SKIP() << reason;
  if (!validateTestPrerequisites(/*min_processes=*/2, /*max_processes=*/2))
    GTEST_SKIP() << "Requires exactly 2 ranks";

  ASSERT_EQ(ncclSuccess, createTestCommunicator());
  SKIP_IF_GIN_UNSUPPORTED();
  ncclComm_t comm = getActiveCommunicator();
  hipStream_t stream = getActiveStream();
  const int rank = MPIEnvironment::world_rank;
  ncclDevCommRequirements reqs = defaultGinReqs();
  reqs.ginSignalCount = 1;
  std::vector<uint8_t> zeros(kAnvilArmedOtherBlockBigBytes, 0);
  GinSymmetricBuffers buf;
  auto setup = prepareGinSymmetricBuffers(&buf, comm, zeros.size(), zeros.data(), reqs);
  ASSERT_GIN_SYMMETRIC_SETUP(setup);
  int* dErrors = nullptr;
  int* dFlag = nullptr;
  ASSERT_MPI_EQ(hipSuccess, hipMalloc(&dErrors, kAnvilArmedOtherBlockErrorKinds * sizeof(int)));
  ASSERT_MPI_EQ(hipSuccess, hipMemset(dErrors, 0, kAnvilArmedOtherBlockErrorKinds * sizeof(int)));
  ASSERT_MPI_EQ(hipSuccess, hipMalloc(&dFlag, sizeof(int)));
  ASSERT_MPI_EQ(hipSuccess, hipMemset(dFlag, 0, sizeof(int)));

  ncclGinAnvilArmedChannel_t ch = nullptr;
  ASSERT_MPI_EQ_ON_RANK(rank, 0, ncclSuccess,
                        rank == 0 ? ncclGinAnvilArmedChannelCreate(comm, 1, 0, &ch) : ncclSuccess);
  MPI_Barrier(MPI_COMM_WORLD);
  if (rank == 0)
    anvilArmedOtherBlockKernel<<<kAnvilArmedOtherBlockGrid, 1, 0, stream>>>(buf.srcWin, buf.dstWin, ch, dFlag, dErrors,
                                                                             buf.devComm);
  else
    anvilWaitSignalKernel<<<1, 1, 0, stream>>>(0, 3 * kAnvilArmedOtherBlockRounds, dErrors, buf.devComm);
  ASSERT_MPI_EQ(hipSuccess, syncStreamWithinTimeout(stream, /*seconds=*/60));
  MPI_Barrier(MPI_COMM_WORLD);
  if (ch != nullptr) EXPECT_EQ(ncclSuccess, ncclGinAnvilArmedChannelDestroy(comm, ch));
  MPI_Barrier(MPI_COMM_WORLD);

  int errors[kAnvilArmedOtherBlockErrorKinds] = {};
  ASSERT_MPI_EQ(hipSuccess, hipMemcpy(errors, dErrors, sizeof(errors), hipMemcpyDeviceToHost));
  (void)hipFree(dErrors);
  (void)hipFree(dFlag);
  if (rank == 0 && errors[3] != 0)
    printf("[ INFO ] %d of %d rounds: put k finished before Done(k + 2) was asked; the stale-slot case was not "
           "reached there\n", errors[3], kAnvilArmedOtherBlockRounds);
  errors[3] = 0;
  EXPECT_EQ(errors[0], 0) << "a post or send failed, or a hand-off between the blocks timed out";
  EXPECT_EQ(errors[1], 0) << "rcclGinArmedDone said yes before the queue's read index reached the put";
  EXPECT_EQ(errors[2], 0) << "a put did not complete";
  int bad = 0;
  for (int e : errors) bad += e;
  ASSERT_MPI_EQ(0, bad);
}

// A channel to a rank on another host is refused, and a group that reaches one is refused as a whole:
// the members already made are rolled back, so the GPU's queue budget is unchanged. Needs ranks on at
// least two hosts, and for the rollback part a peer on this host that the Anvil SDMA backend reaches
// (the MI455 pod suite with its opt-ins); without one only the refusals run.
TEST_F(GinMPIDeviceTests, AnvilArmed_OtherHostRefused_MultiNode) {
  if (auto reason = cuMemReason(); !reason.empty())
    GTEST_SKIP() << reason;
  if (singleNodeReason().empty())
    GTEST_SKIP() << "Needs ranks on more than one host";
  int dev = 0;
  hipDeviceProp_t prop{};
  if (hipGetDevice(&dev) != hipSuccess || hipGetDeviceProperties(&prop, dev) != hipSuccess ||
      strncmp(prop.gcnArchName, "gfx1250", 7) != 0)
    GTEST_SKIP() << "Armed channels are gfx1250 only";

  ASSERT_EQ(ncclSuccess, createTestCommunicator());
  SKIP_IF_GIN_UNSUPPORTED();
  ncclComm_t comm = getActiveCommunicator();
  ncclDevCommRequirements reqs = defaultGinReqs();
  reqs.ginSignalCount = 1;
  std::vector<uint8_t> zeros(64, 0);
  GinSymmetricBuffers buf;
  auto setup = prepareGinSymmetricBuffers(&buf, comm, zeros.size(), zeros.data(), reqs);
  ASSERT_GIN_SYMMETRIC_SETUP(setup);

  // A peer on this host and one on another host, by MPI's shared-memory split.
  MPI_Comm nodeComm;
  MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &nodeComm);
  int nodeSize = 0;
  MPI_Comm_size(nodeComm, &nodeSize);
  std::vector<int> nodeRanks(nodeSize);
  int me = MPIEnvironment::world_rank;
  MPI_Allgather(&me, 1, MPI_INT, nodeRanks.data(), 1, MPI_INT, nodeComm);
  MPI_Comm_free(&nodeComm);
  int localPeer = -1, remotePeer = -1;
  for (int r = 0; r < MPIEnvironment::world_size; ++r) {
    const bool local = std::find(nodeRanks.begin(), nodeRanks.end(), r) != nodeRanks.end();
    if (r != me && local && localPeer < 0) localPeer = r;
    if (!local && remotePeer < 0) remotePeer = r;
  }
  ASSERT_GE(remotePeer, 0);

  ncclGinAnvilArmedChannel_t ch = nullptr;
  EXPECT_EQ(ncclInvalidUsage, ncclGinAnvilArmedChannelCreate(comm, remotePeer, 0, &ch));
  EXPECT_EQ(ch, nullptr);
  ncclGinAnvilArmedGroup_t group = nullptr;
  EXPECT_EQ(ncclInvalidUsage, ncclGinAnvilArmedGroupCreate(comm, 1, &remotePeer, 0, &group));
  EXPECT_EQ(group, nullptr);

  if (localPeer >= 0) {
    const int before = anvilArmedChannelsUntilRefused(comm, localPeer);
    if (before > 0) {
      const int peers[2] = {localPeer, remotePeer};
      EXPECT_EQ(ncclInvalidUsage, ncclGinAnvilArmedGroupCreate(comm, 2, peers, 0, &group));
      EXPECT_EQ(group, nullptr);
      EXPECT_EQ(anvilArmedChannelsUntilRefused(comm, localPeer), before)
          << "a refused group must give back the queues of the members it had made";
    } else {
      printf("[ INFO ] no armed channel to the peer on this host; the group rollback check did not run\n");
    }
  }
  MPI_Barrier(MPI_COMM_WORLD);
}

// Everywhere but gfx1250, creation is refused cleanly rather than handing out a channel the device
// functions would ignore.
TEST_F(GinMPIDeviceTests, AnvilArmed_RefusedOffGfx1250_SingleNode) {
  if (auto reason = armedGinSkipReason(); !reason.empty())
    GTEST_SKIP() << reason;
  if (requestedGinType() != NCCL_NET_DEVICE_GIN_ANVIL_SDMA)
    GTEST_SKIP() << "Armed channels need the Anvil SDMA backend";
  if (anvilArmedSkipReason().empty()) GTEST_SKIP() << "gfx1250 supports armed channels";
  if (auto reason = armedNodeReason(); !reason.empty())
    GTEST_SKIP() << reason;
  if (!validateTestPrerequisites(/*min_processes=*/2, /*max_processes=*/2))
    GTEST_SKIP() << "Requires exactly 2 ranks";
  ASSERT_EQ(ncclSuccess, createTestCommunicator());
  SKIP_IF_GIN_UNSUPPORTED();
  // Make the backend's queue to the peer first, so that only the gfx1250 check can refuse: without it
  // the create would also fail for want of a backend queue.
  ncclDevCommRequirements reqs = defaultGinReqs();
  reqs.ginSignalCount = 1;
  std::vector<uint8_t> zeros(64, 0);
  GinSymmetricBuffers buf;
  auto setup = prepareGinSymmetricBuffers(&buf, getActiveCommunicator(), zeros.size(), zeros.data(), reqs);
  ASSERT_GIN_SYMMETRIC_SETUP(setup);
  ncclGinAnvilArmedChannel_t ch = nullptr;
  EXPECT_EQ(ncclInvalidUsage,
            ncclGinAnvilArmedChannelCreate(getActiveCommunicator(), 1 - MPIEnvironment::world_rank, 0, &ch));
  EXPECT_EQ(ch, nullptr);
  const int other = 1 - MPIEnvironment::world_rank;
  ncclGinAnvilArmedGroup_t group = nullptr;
  EXPECT_EQ(ncclInvalidUsage, ncclGinAnvilArmedGroupCreate(getActiveCommunicator(), 1, &other, 0, &group));
  EXPECT_EQ(group, nullptr);
  MPI_Barrier(MPI_COMM_WORLD);
}
#endif  // NCCL_GIN_ANVIL_SDMA_ENABLE

// Collective kernel: every rank runs the same code. The barrier composes
// signal + waitSignal over a per-peer signal window (gin_barrier__funcs.h):
// each sync sends a SignalInc to every other rank -- bumping cell
// (base + myRank) on that peer -- then waits on its own (base + peer) cell
// for every peer. The expected value comes from the local signal shadow,
// incremented once per sync, so consecutive syncs don't collide on the same
// value. The ncclTeamTagRail{} overload routes to comm.railGinBarrier and
// the rail team automatically.
__global__ void barrier2RanksKernel(int iters, struct ncclDevComm devComm) {
  ncclGin gin{devComm, /*ginContext=*/0};
  // barrierIndex must be < railGinBarrierCount (we set =1, so 0).
  ncclGinBarrierSession<ncclCoopCta> bar{
      ncclCoopCta(), gin, ncclTeamTagRail{}, /*barrierIndex=*/0};
  for (int i = 0; i < iters; i++) {
    bar.sync(ncclCoopCta(), cuda::memory_order_relaxed, ncclGinFenceLevel::Relaxed);
  }
}

// Direct rail-team barrier coverage. Exactly one rank per node makes the
// two-rank rail team non-trivial and avoids conflating it with the world test.
TEST_F(GinMPIDeviceTests, Barrier_TwoRanks) {
  constexpr int kNodes = 2;
  constexpr int kRanksPerNode = 1;
  constexpr int kWorldRanks = kNodes * kRanksPerNode;

  if (auto reason = ginProxyTestSkipReason(); !reason.empty())
    GTEST_SKIP() << reason;
  if (auto reason = crossNodeReason(); !reason.empty())
    GTEST_SKIP() << reason;

  if (!validateTestPrerequisites(/*min_processes=*/kWorldRanks,
                                 /*max_processes=*/kWorldRanks,
                                 /*require_power_of_two=*/false,
                                 /*min_nodes=*/kNodes, /*max_nodes=*/kNodes))
    GTEST_SKIP() << "Requires exactly " << kWorldRanks << " ranks on " << kNodes
                 << " nodes";
  int ranksPerNode = 0;
  if (!uniformNodeLocalRanks(&ranksPerNode) || ranksPerNode != kRanksPerNode)
    GTEST_SKIP() << "Requires exactly " << kRanksPerNode << " rank per node";

  ASSERT_EQ(ncclSuccess, createTestCommunicator());
  SKIP_IF_GIN_UNSUPPORTED();
  ncclComm_t  comm   = getActiveCommunicator();
  hipStream_t stream = getActiveStream();

  int rank = -1, nRanks = -1;
  ncclCommUserRank(comm, &rank);
  ncclCommCount(comm, &nRanks);
  ASSERT_EQ(kWorldRanks, nRanks);

  // Large enough that a stuck-at-zero expected value would deadlock at
  // iter 1 (not silently pass on iter 0); small enough to stay fast. Each
  // round sends 1 SignalInc per peer (1 in the 2-rank case) and waits for
  // that peer's own cell to reach the incremented shadow value.
  constexpr int kIters = 16;

  // railGinBarrierCount=1 covers our 1-CTA launch (barrierIndex=0). The
  // barrier session uses the rail-team GIN barrier pool, which reserves
  // ncclGinBarrierSlots() cells per barrier (one per source rank, at least 2),
  // so a cell lives at (handle.signal0 + barrierIndex*slots + srcRank) and a
  // 1-rank rail team strides by 2. That pool is
  // appended after the user-facing ginSignalCount range, so it never shifts
  // user signal indices.
  //
  // GIN activation matters here: without it ginHandles[0] is NULL and the
  // barrier's internal waitSignal -> getSignalPtr dispatch faults on a NULL
  // ncclGinProxyGpuCtx. defaultGinReqs() asks for it explicitly by setting
  // ginConnectionType=FULL, which is what a single-node run needs since this
  // test requests no signal or counter pool of its own.
  ncclDevCommRequirements reqs = defaultGinReqs();
  reqs.railGinBarrierCount = 1;
  ncclDevComm devComm{};
  ASSERT_MPI_EQ(ncclSuccess, ncclDevCommCreate(comm, &reqs, &devComm));
  auto devCommCleanup = makeScopeGuard([&]() {
    (void)ncclDevCommDestroy(comm, &devComm);
  });

  // All ranks finished setup before any kernel launches.
  MPI_Barrier(MPI_COMM_WORLD);

  // Both ranks launch the same kernel -- barrier is collective, no
  // producer/consumer split. Each rank's iter i sends SignalInc to the other
  // rank's cell and waits for its own cell for that peer to reach the newly
  // incremented shadow value; if the barrier raced past the peer, iter i+1
  // would either spin forever or match a stale count. Kernel completion
  // means all kIters rounds stayed in lockstep.
  barrier2RanksKernel<<<kGinKernelBlocks, kGinKernelThreads, 0, stream>>>(kIters, devComm);
  ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(stream));

  // Successful return of the kernel IS the assertion: signal + waitSignal
  // + shadow bookkeeping all worked together for kIters rounds.
  MPI_Barrier(MPI_COMM_WORLD);
}

// AICOMRCCL-2339 regression: each logical context must have independent
// signal cells. Rank 1 deliberately arrives late at the second barrier. Before
// the fix, both contexts incremented one shared cell during the first barrier,
// so rank 0's second wait matched that stale count and returned immediately.
struct AllContextsBarrierObservation {
  uint64_t secondBarrierCycles;
  uint64_t ctxPeerSignals[2];
  uint64_t* ctxSignalPtrs[2];
};

__global__ void allContextsConsecutiveBarrierKernel(
    int rank, uint64_t delayTicks, AllContextsBarrierObservation* observation, struct ncclDevComm devComm) {
  ncclGinBarrierSession<ncclCoopCta> bar{
      ncclCoopCta(), ncclGinAllContexts(devComm), ncclTeamTagWorld{}, /*barrierIndex=*/0};
  bar.sync(ncclCoopCta(), cuda::memory_order_relaxed, ncclGinFenceLevel::Relaxed);

  if (rank == 1) {
    uint64_t start = wall_clock64();
    while (wall_clock64() - start < delayTicks) {}
  }
  ncclCoopCta().sync();

  uint64_t start = wall_clock64();
  bar.sync(ncclCoopCta(), cuda::memory_order_relaxed, ncclGinFenceLevel::Relaxed);
  if (threadIdx.x != 0) return;

  observation->secondBarrierCycles = wall_clock64() - start;
  const int peer = 1 - rank;
  const uint32_t sigIndex = devComm.worldGinBarrier.signal0 + peer;
  // Index 0 and ginConnectionCount are logical contexts 0 and 1 on connection 0.
  // Indices 0 and 1 land on different connections when ginConnectionCount > 1,
  // both with contextId 0, so that pair passes even if one connection still aliases.
  const int ctxIndex[2] = {0, (int)devComm.ginConnectionCount};
  for (int i = 0; i < 2; i++) {
    ncclGin gin{devComm, ctxIndex[i]};
    observation->ctxPeerSignals[i] = gin.readSignal(sigIndex, 64, cuda::memory_order_relaxed);
#if NCCL_GIN_ANVIL_SDMA_ENABLE
    ncclGinCtx ginCtx{};
    ginCtx.handle = gin._ginHandle;
    ginCtx.contextId = gin.contextId;
    ginCtx.backend = NCCL_NET_DEVICE_GIN_ANVIL_SDMA;
    ginCtx.rank = devComm.rank;
    ginCtx.nRanks = devComm.nRanks;
    observation->ctxSignalPtrs[i] =
        ncclGinApi_GetSignalPtr<NCCL_NET_DEVICE_GIN_ANVIL_SDMA>::call(ginCtx, sigIndex).ptr;
#endif
  }
}

TEST_F(GinMPIDeviceTests, Barrier_AllContextsConsecutiveSignalsDoNotAlias_SingleNode) {
  if (auto reason = ginProxyTestSkipReason(); !reason.empty())
    GTEST_SKIP() << reason;
  if (requestedGinType() != NCCL_NET_DEVICE_GIN_ANVIL_SDMA)
    GTEST_SKIP() << "AICOMRCCL-2339 is specific to the Anvil-SDMA backend";
  if (!validateTestPrerequisites(/*min_processes=*/2, /*max_processes=*/2))
    GTEST_SKIP() << "Requires exactly 2 ranks";
  if (nodeLocalRanks() != 2)
    GTEST_SKIP() << "Requires both ranks on one node";

  ASSERT_EQ(ncclSuccess, createTestCommunicator());
  SKIP_IF_GIN_UNSUPPORTED();
  ncclComm_t comm = getActiveCommunicator();
  hipStream_t stream = getActiveStream();
  int rank = -1;
  ncclCommUserRank(comm, &rank);

  ncclDevCommRequirements reqs = defaultGinReqs();
  // Two logical contexts on every connection. ncclDevCommCreate rounds the
  // request up to a multiple of ginConnectionCount, which is at most
  // NCCL_GIN_MAX_CONNECTIONS, so this stays at two per connection when
  // NCCL_GIN_NCONNECTIONS is not 1. A request of 2 with two connections
  // yields contextId 0 on each handle and the alias check below passes
  // with the stripes still shared.
  reqs.ginContextCount = 2 * NCCL_GIN_MAX_CONNECTIONS;
  reqs.worldGinBarrierCount = 1;
  ncclDevComm devComm{};
  ASSERT_MPI_EQ(ncclSuccess, ncclDevCommCreate(comm, &reqs, &devComm));
  auto devCommCleanup = makeScopeGuard([&]() {
    (void)ncclDevCommDestroy(comm, &devComm);
  });
  ASSERT_GT((int)devComm.ginConnectionCount, 0);
  ASSERT_GE((int)devComm.ginContextCount / (int)devComm.ginConnectionCount, 2);

  AllContextsBarrierObservation* dObservation = nullptr;
  ASSERT_MPI_EQ(hipSuccess, hipMalloc(&dObservation, sizeof(AllContextsBarrierObservation)));
  auto observationCleanup = makeScopeGuard([&]() {
    if (dObservation) (void)hipFree(dObservation);
  });
  ASSERT_MPI_EQ(hipSuccess, hipMemset(dObservation, 0, sizeof(AllContextsBarrierObservation)));

  // wall_clock64 is fixed-rate (hipDeviceAttributeWallClockRate). clock64 is
  // each GPU's shader clock, so a tick budget burned on rank 1 is not the
  // same real time as the delta rank 0 records. 10 ms, shared via the slower
  // device's rate so both ranks program the same tick count.
  int rateKhz = 0;
  ASSERT_EQ(hipSuccess, hipDeviceGetAttribute(&rateKhz, hipDeviceAttributeWallClockRate, 0));
  ASSERT_GT(rateKhz, 0);
  int commonRateKhz = 0;
  MPI_Allreduce(&rateKhz, &commonRateKhz, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
  const uint64_t kDelayTicks = 10ull * static_cast<uint64_t>(commonRateKhz);
  MPI_Barrier(MPI_COMM_WORLD);
  allContextsConsecutiveBarrierKernel<<<1, kGinKernelThreads, 0, stream>>>(
      rank, kDelayTicks, dObservation, devComm);
  ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(stream));

  AllContextsBarrierObservation observation{};
  ASSERT_MPI_EQ(hipSuccess,
                hipMemcpy(&observation, dObservation, sizeof(observation), hipMemcpyDeviceToHost));
  if (rank == 0) {
    EXPECT_GE(observation.secondBarrierCycles, kDelayTicks / 4)
        << "second AllContexts barrier returned before delayed peer arrival";
    EXPECT_EQ(observation.ctxPeerSignals[0], 2u);
    EXPECT_EQ(observation.ctxPeerSignals[1], 2u);
#if NCCL_GIN_ANVIL_SDMA_ENABLE
    EXPECT_NE(observation.ctxSignalPtrs[0], observation.ctxSignalPtrs[1])
        << "logical contexts must not alias the same signal cell";
#endif
  }
  MPI_Barrier(MPI_COMM_WORLD);
}

// Same barrier as barrier2RanksKernel but over the world team, so every rank
// has 3 peers instead of 1.
__global__ void barrier4RanksKernel(int iters, struct ncclDevComm devComm) {
  ncclGin gin{devComm, /*ginContext=*/0};
  // barrierIndex must be < worldGinBarrierCount (we set =1, so 0).
  ncclGinBarrierSession<ncclCoopCta> bar{
      ncclCoopCta(), gin, ncclTeamTagWorld{}, /*barrierIndex=*/0};
  for (int i = 0; i < iters; i++) {
    bar.sync(ncclCoopCta(), cuda::memory_order_relaxed, ncclGinFenceLevel::Relaxed);
  }
}

// Multi-peer counterpart to Barrier_TwoRanks. At 2 ranks the barrier has a
// single peer, so it never exercises the rotating peer order, the distribution
// of peers across the coop group, or several per-peer waits outstanding at
// once. With 4 ranks every rank has 3 peers and all three are in play.
//
// Deliberately asserts only that the barrier completes, same as
// Barrier_TwoRanks: how the barrier lays out or accounts for its signals is an
// internal detail that has already changed once (2.29.7) and may change again,
// so this test stays behavioural. A regression in the arrival accounting still
// surfaces -- as a deadlock at some round, not a silent pass.
//
// Uses the WORLD GIN barrier, not the rail one: ncclTeamRail has
// nRanks = comm.nRanks / lsaSize, so a 4-rank job only yields a 4-rank rail
// team at 4 nodes x 1 GPU, whereas the world team is 4 ranks on any layout
// (including the 2-node x 2-GPU config the other 4-rank GIN tests run on).
TEST_F(GinMPIDeviceTests, Barrier_FourRanks) {
  if (auto reason = ginProxyTestSkipReason(); !reason.empty())
    GTEST_SKIP() << reason;

  if (!validateTestPrerequisites(/*min_processes=*/4, /*max_processes=*/4))
    GTEST_SKIP() << "Requires exactly 4 ranks";

  ASSERT_EQ(ncclSuccess, createTestCommunicator());
  SKIP_IF_GIN_UNSUPPORTED();
  ncclComm_t  comm   = getActiveCommunicator();
  hipStream_t stream = getActiveStream();

  int nRanks = -1;
  ncclCommCount(comm, &nRanks);
  ASSERT_EQ(4, nRanks);

  // Same reasoning as Barrier_TwoRanks: large enough that stuck bookkeeping
  // deadlocks rather than passing on round 0, small enough to stay fast.
  constexpr int kIters = 16;

  // worldGinBarrierCount=1 covers the 1-CTA launch (barrierIndex=0) and sizes
  // the pool at 1*worldTeam.nRanks = 4 cells. GIN activation comes from
  // defaultGinReqs()'s ginConnectionType=FULL, as in Barrier_TwoRanks.
  ncclDevCommRequirements reqs = defaultGinReqs();
  reqs.worldGinBarrierCount = 1;
  ncclDevComm devComm{};
  ASSERT_MPI_EQ(ncclSuccess, ncclDevCommCreate(comm, &reqs, &devComm));
  auto devCommCleanup = makeScopeGuard([&]() {
    (void)ncclDevCommDestroy(comm, &devComm);
  });

  // All ranks finished setup before any kernel launches.
  MPI_Barrier(MPI_COMM_WORLD);

  // All four ranks run the same collective loop. Each round every rank signals
  // its 3 peers and waits for all 3 to arrive; if the arrival accounting broke
  // for any peer, that round would spin forever rather than pass.
  barrier4RanksKernel<<<kGinKernelBlocks, kGinKernelThreads, 0, stream>>>(kIters, devComm);
  ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(stream));

  // Successful return of the kernel IS the assertion, as in Barrier_TwoRanks:
  // all kIters rounds kept 4 ranks in lockstep across 3 peers each.
  MPI_Barrier(MPI_COMM_WORLD);
}

struct WorldBarrierObservation {
  int teamNRanks;
  int teamRank;
  int teamStride;
  uint32_t handleSignal0;
  uint32_t activeSignal;
  int selectionMatched;
  int completedIters;
  int signalMismatches;
};

// Observe the baked-in team and handle before synchronizing. A wrong world
// constructor returns cleanly with selectionMatched=0 instead of hanging on an
// unallocated or differently sized rail pool.
__global__ void worldBarrierObservationKernel(
    int iters, WorldBarrierObservation* observation,
    struct ncclDevComm devComm) {
  ncclGin gin{devComm, /*ginContext=*/0};
  ncclGinBarrierSession<ncclCoopCta> bar{
      ncclCoopCta(), gin, ncclTeamTagWorld{}, /*barrierIndex=*/0};
  ncclTeam world = ncclTeamWorld(devComm);
  bool selectionMatched =
      bar.team.nRanks == world.nRanks &&
      bar.team.rank == world.rank &&
      bar.team.stride == world.stride &&
      bar.handle.signal0 == devComm.worldGinBarrier.signal0 &&
      bar.signal == devComm.worldGinBarrier.signal0;

  if (threadIdx.x == 0 && blockIdx.x == 0) {
    observation->teamNRanks = bar.team.nRanks;
    observation->teamRank = bar.team.rank;
    observation->teamStride = bar.team.stride;
    observation->handleSignal0 = bar.handle.signal0;
    observation->activeSignal = bar.signal;
    observation->selectionMatched = selectionMatched ? 1 : 0;
  }
  if (!selectionMatched) return;

  for (int i = 0; i < iters; ++i) {
    bar.sync(ncclCoopCta(), cuda::memory_order_relaxed, ncclGinFenceLevel::Relaxed);
  }

  if (threadIdx.x == 0 && blockIdx.x == 0) {
    int mismatches = 0;
    for (int peer = 0; peer < world.nRanks; ++peer) {
      uint64_t expected = peer == world.rank ? 0 : static_cast<uint64_t>(iters);
      if (gin.readSignal(bar.signal + peer) != expected) ++mismatches;
    }
    observation->completedIters = iters;
    observation->signalMismatches = mismatches;
  }
}

// Two ranks per node make the world team (4 ranks, stride 1) observably
// different from each non-trivial rail team (2 ranks, stride 2).
TEST_F(GinMPIDeviceTests, Barrier_WorldTeamUsesWorldPool) {
  constexpr int kNodes = 2;
  constexpr int kRanksPerNode = 2;
  constexpr int kWorldRanks = kNodes * kRanksPerNode;
  constexpr int kRailRanks = kNodes;

  if (auto reason = ginProxyTestSkipReason(); !reason.empty())
    GTEST_SKIP() << reason;
  if (auto reason = crossNodeReason(); !reason.empty())
    GTEST_SKIP() << reason;
  if (!validateTestPrerequisites(/*min_processes=*/kWorldRanks,
                                 /*max_processes=*/kWorldRanks,
                                 /*require_power_of_two=*/false,
                                 /*min_nodes=*/kNodes, /*max_nodes=*/kNodes))
    GTEST_SKIP() << "Requires exactly " << kWorldRanks << " ranks on " << kNodes
                 << " nodes";
  int ranksPerNode = 0;
  if (!uniformNodeLocalRanks(&ranksPerNode) || ranksPerNode != kRanksPerNode)
    GTEST_SKIP() << "Requires exactly " << kRanksPerNode << " ranks per node";

  ASSERT_EQ(ncclSuccess, createTestCommunicator());
  SKIP_IF_GIN_UNSUPPORTED();
  ncclComm_t comm = getActiveCommunicator();
  hipStream_t stream = getActiveStream();
  ncclTeam_t world = ncclTeamWorld(comm);
  ncclTeam_t rail = ncclTeamRail(comm);
  ASSERT_EQ(kWorldRanks, world.nRanks);
  ASSERT_EQ(kRailRanks, rail.nRanks);
  ASSERT_NE(world.stride, rail.stride);

  ncclDevCommRequirements reqs = defaultGinReqs();
  reqs.worldGinBarrierCount = 1;
  ncclDevComm devComm{};
  ASSERT_MPI_EQ(ncclSuccess, ncclDevCommCreate(comm, &reqs, &devComm));
  auto devCommCleanup = makeScopeGuard([&]() {
    (void)ncclDevCommDestroy(comm, &devComm);
  });

  WorldBarrierObservation* dObservation = nullptr;
  ASSERT_MPI_EQ(hipSuccess, hipMalloc(&dObservation, sizeof(WorldBarrierObservation)));
  auto observationCleanup = makeScopeGuard([&]() {
    if (dObservation) (void)hipFree(dObservation);
  });
  ASSERT_MPI_EQ(hipSuccess, hipMemset(dObservation, 0, sizeof(WorldBarrierObservation)));

  constexpr int kIters = 16;
  MPI_Barrier(MPI_COMM_WORLD);
  worldBarrierObservationKernel<<<kGinKernelBlocks, kGinKernelThreads, 0, stream>>>(
      kIters, dObservation, devComm);
  ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(stream));

  WorldBarrierObservation observation{};
  ASSERT_MPI_EQ(hipSuccess,
                hipMemcpy(&observation, dObservation, sizeof(observation), hipMemcpyDeviceToHost));
  ASSERT_MPI_EQ(world.nRanks, observation.teamNRanks);
  ASSERT_MPI_EQ(world.rank, observation.teamRank);
  ASSERT_MPI_EQ(world.stride, observation.teamStride);
  ASSERT_MPI_EQ(devComm.worldGinBarrier.signal0, observation.handleSignal0);
  ASSERT_MPI_EQ(devComm.worldGinBarrier.signal0, observation.activeSignal);
  ASSERT_MPI_EQ(1, observation.selectionMatched);
  ASSERT_MPI_EQ(kIters, observation.completedIters);
  ASSERT_MPI_EQ(0, observation.signalMismatches);
  MPI_Barrier(MPI_COMM_WORLD);
}

// Small because all CTAs must be resident at once, each waiting on its peers.
constexpr int kWorldBarrierCtas = 4;

// Per-CTA view of the slice its barrier index resolved to, and of the arrivals
// that landed there.
struct MultiIndexBarrierObservation {
  uint32_t activeSignal;
  int      completedIters;
  int      signalMismatches;
};

// One barrier index per CTA, so the world pool's cell striding is exercised.
__global__ void barrierWorldMultiIndexKernel(
    int iters, MultiIndexBarrierObservation* observations,
    struct ncclDevComm devComm) {
  ncclGin gin{devComm, /*ginContext=*/0};
  ncclGinBarrierSession<ncclCoopCta> bar{
      ncclCoopCta(), gin, ncclTeamTagWorld{}, /*barrierIndex=*/blockIdx.x};
  ncclTeam world = ncclTeamWorld(devComm);

  if (threadIdx.x == 0) observations[blockIdx.x].activeSignal = bar.signal;

  for (int i = 0; i < iters; i++) {
    bar.sync(ncclCoopCta(), cuda::memory_order_relaxed, ncclGinFenceLevel::Relaxed);
  }

  // Only peer CTA k signals this CTA's slice, once per round, so every peer
  // cell holds exactly iters. CTAs sharing one slice inflates these instead.
  if (threadIdx.x == 0) {
    int mismatches = 0;
    for (int peer = 0; peer < world.nRanks; ++peer) {
      uint64_t expected = peer == world.rank ? 0 : static_cast<uint64_t>(iters);
      if (gin.readSignal(bar.signal + peer) != expected) ++mismatches;
    }
    observations[blockIdx.x].completedIters = iters;
    observations[blockIdx.x].signalMismatches = mismatches;
  }
}

// World-team GIN barrier driven on several barrier indices at the same time.
TEST_F(GinMPIDeviceTests, Barrier_WorldMultiIndex) {
  if (auto reason = ginProxyTestSkipReason(); !reason.empty())
    GTEST_SKIP() << reason;

  if (!validateTestPrerequisites(/*min_processes=*/2, /*max_processes=*/8))
    GTEST_SKIP() << "Requires 2-8 ranks";

  ASSERT_EQ(ncclSuccess, createTestCommunicator());
  SKIP_IF_GIN_UNSUPPORTED();
  ncclComm_t  comm   = getActiveCommunicator();
  hipStream_t stream = getActiveStream();

  int nRanks = -1;
  ncclCommCount(comm, &nRanks);
  ASSERT_GE(nRanks, 2);
  ASSERT_LE(nRanks, 8);

  // Enough rounds that broken bookkeeping deadlocks instead of passing round 0.
  constexpr int kIters = 16;

  // One barrier per CTA, with no ncclGinBarrierCreateRequirement call needed.
  ncclDevCommRequirements reqs = defaultGinReqs();
  reqs.worldGinBarrierCount = kWorldBarrierCtas;
  ncclDevComm devComm{};
  ASSERT_MPI_EQ(ncclSuccess, ncclDevCommCreate(comm, &reqs, &devComm));
  auto devCommCleanup = makeScopeGuard([&]() {
    (void)ncclDevCommDestroy(comm, &devComm);
  });

  constexpr size_t kObservationBytes =
      kWorldBarrierCtas * sizeof(MultiIndexBarrierObservation);
  MultiIndexBarrierObservation* dObservations = nullptr;
  ASSERT_MPI_EQ(hipSuccess, hipMalloc(&dObservations, kObservationBytes));
  auto observationsCleanup = makeScopeGuard([&]() {
    if (dObservations) (void)hipFree(dObservations);
  });
  ASSERT_MPI_EQ(hipSuccess, hipMemset(dObservations, 0, kObservationBytes));

  // All ranks finished setup before any kernel launches.
  MPI_Barrier(MPI_COMM_WORLD);

  // CTA k barriers with CTA k on every peer.
  barrierWorldMultiIndexKernel<<<kWorldBarrierCtas, kGinKernelThreads, 0, stream>>>(
      kIters, dObservations, devComm);
  ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(stream));

  MultiIndexBarrierObservation observations[kWorldBarrierCtas]{};
  ASSERT_MPI_EQ(hipSuccess, hipMemcpy(observations, dObservations, kObservationBytes,
                                      hipMemcpyDeviceToHost));

  // Completing the barrier is not enough: collapsing the pool's cell striding
  // scales arrivals and wait targets together, so every CTA still returns.
  for (int cta = 0; cta < kWorldBarrierCtas; ++cta) {
    SCOPED_TRACE("barrier index " + std::to_string(cta));
    ASSERT_MPI_EQ(devComm.worldGinBarrier.signal0 + cta * nRanks,
                  observations[cta].activeSignal);
    ASSERT_MPI_EQ(kIters, observations[cta].completedIters);
    ASSERT_MPI_EQ(0, observations[cta].signalMismatches);
  }

  MPI_Barrier(MPI_COMM_WORLD);
}

// Direct tests for ncclBarrierSession (barrier.h), separate from the alltoall
// kernels that use it incidentally: BarrierSession_LsaOnly (LSA-only subset,
// ncclTeamTagLsa, no GIN) and BarrierSession_Hybrid (world-team: inner LSA +
// outer rail-GIN).

// LSA-team collective for the LSA-only subset. Each round every rank stamps the
// iteration into its slot of each peer's window, barriers, then checks all
// peers' stamps are visible. acq_rel publishes our writes and acquires theirs;
// a broken barrier leaves a stale slot in dErr (or deadlocks on a broken epoch).
__global__ void barrierSessionLsaKernel(
    ncclWindow_t win, size_t off, int iters, int* dErr,
    struct ncclDevComm devComm) {
  // Dedicated LSA barrier session reads comm.lsaBarrier (sized by reqs.lsaBarrierCount, no GIN); the composite
  // ncclBarrierSession(ncclTeamTagLsa) reads the 0-sized comm.hybridLsaBarrier and overruns for LSA teams >2 ranks.
  ncclLsaBarrierSession<ncclCoopCta> bar{
      ncclCoopCta(), devComm, ncclTeamTagLsa(), /*index=*/blockIdx.x};
  ncclTeam lsa = ncclTeamLsa(devComm);
  int* myBuf = static_cast<int*>(ncclGetLocalPointer(win, off));
  for (int it = 1; it <= iters; ++it) {
    if (threadIdx.x == 0) {
      for (int p = 0; p < lsa.nRanks; ++p) {
        int* peer = static_cast<int*>(ncclGetLsaPointer(win, off, p));
        peer[lsa.rank] = it;
      }
    }
    // Publish our writes to LSA peers and acquire theirs (acq_rel so the loads
    // below are ordered after every peer's store, not relaxed).
    bar.sync(ncclCoopCta(), cuda::memory_order_acq_rel);
    if (threadIdx.x == 0) {
      for (int p = 0; p < lsa.nRanks; ++p) {
        if (myBuf[p] != it) atomicExch(dErr, it);
      }
    }
    // Gate the next round's overwrites on all peers having read this round.
    bar.sync(ncclCoopCta(), cuda::memory_order_acquire);
  }
}

// Exercises the LSA-only subset in isolation. Needs symmetric memory and >=2
// ranks co-located on a node; it does NOT require the GIN proxy, so it gates on
// cuMem + a node-local size check rather than the full GIN prerequisites.
TEST_F(GinMPIDeviceTests, BarrierSession_LsaOnly) {
  if (auto reason = cuMemReason(); !reason.empty())
    GTEST_SKIP() << reason;

  if (!validateTestPrerequisites(/*min_processes=*/2, /*max_processes=*/8))
    GTEST_SKIP() << "Requires 2-8 ranks";

  int ranksPerNode = 0;
  if (!uniformNodeLocalRanks(&ranksPerNode) || ranksPerNode < kMinLsaRanksPerNode)
    GTEST_SKIP() << "Requires a uniform placement with >=" << kMinLsaRanksPerNode
                 << " ranks per node";

  ASSERT_EQ(ncclSuccess, createTestCommunicator());
  ncclComm_t  comm   = getActiveCommunicator();
  hipStream_t stream = getActiveStream();

  int nRanks = -1;
  ncclCommCount(comm, &nRanks);
  ASSERT_GE(nRanks, 2);
  ASSERT_LE(nRanks, 8);

  // LSA-only path: start from the plain initializer (GIN disabled) and ask only
  // for the inner LSA barrier pool, so ncclDevCommCreate does not activate GIN.
  ncclDevCommRequirements reqs = NCCL_DEV_COMM_REQUIREMENTS_INITIALIZER;
  reqs.lsaBarrierCount = 1;
  ncclDevComm devComm{};
  ASSERT_MPI_EQ(ncclSuccess, ncclDevCommCreate(comm, &reqs, &devComm));
  auto devCommCleanup = makeScopeGuard([&]() {
    (void)ncclDevCommDestroy(comm, &devComm);
  });

  // One int slot per possible LSA peer (<= nRanks). Symmetric window so peers
  // can store into our buffer via ncclGetLsaPointer.
  constexpr int kIters = 16;
  const size_t  bytes  = static_cast<size_t>(nRanks) * sizeof(int);
  void* dBuf = nullptr;
  ASSERT_MPI_EQ(ncclSuccess, ncclMemAlloc(&dBuf, bytes));
  auto memCleanup = makeScopeGuard([&]() {
    if (dBuf) (void)ncclMemFree(dBuf);
  });

  ncclWindow_t win = nullptr;
  ASSERT_MPI_EQ(ncclSuccess,
      ncclCommWindowRegister(comm, dBuf, bytes, &win, NCCL_WIN_COLL_SYMMETRIC));
  auto winCleanup = makeScopeGuard([&]() {
    if (win) (void)ncclCommWindowDeregister(comm, win);
  });

  // Device-side error flag: set to the failing iteration if a peer's write
  // was not visible after the barrier.
  int* dErr = nullptr;
  ASSERT_MPI_EQ(hipSuccess, hipMalloc(&dErr, sizeof(int)));
  auto errCleanup = makeScopeGuard([&]() {
    if (dErr) (void)hipFree(dErr);
  });
  ASSERT_MPI_EQ(hipSuccess, hipMemset(dErr, 0, sizeof(int)));
  ASSERT_MPI_EQ(hipSuccess, hipMemset(dBuf, 0, bytes));

  MPI_Barrier(MPI_COMM_WORLD);

  // Collective: every rank runs the same kernel on its node's LSA team.
  barrierSessionLsaKernel<<<1, 64, 0, stream>>>(win, /*off=*/0, kIters, dErr, devComm);
  ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(stream));

  int hErr = 0;
  ASSERT_MPI_EQ(hipSuccess, hipMemcpy(&hErr, dErr, sizeof(int), hipMemcpyDeviceToHost));
  ASSERT_EQ(0, hErr) << "LSA barrier failed to make a peer's write visible at iteration " << hErr;

  MPI_Barrier(MPI_COMM_WORLD);
}

#ifdef ENABLE_ROCSHMEM_GIN
// AICOMRCCL-2739: ncclGinHostFinalize used to memset ginState, so the later
// ncclGinFinalize saw no active backend and skipped ncclGinPluginFinalize --
// the only delete of the Anvil init context and the only refCount decrement.
// The data path is unaffected, so the live context count is the only observable.
TEST_F(GinMPIDeviceTests, CommDestroy_FreesAnvilInitContext) {
  if (auto reason = ginProxyTestSkipReason(); !reason.empty())
    GTEST_SKIP() << reason;

  if (requestedGinType() != NCCL_NET_DEVICE_GIN_ANVIL_SDMA)
    GTEST_SKIP() << "Anvil-SDMA init context requires NCCL_GIN_TYPE=" +
                        std::to_string(NCCL_NET_DEVICE_GIN_ANVIL_SDMA);

  if (!validateTestPrerequisites(/*min_processes=*/2, /*max_processes=*/2))
    GTEST_SKIP() << "Requires exactly 2 ranks";

  // Contexts held by comms from earlier tests in this process are not ours.
  const int liveBefore = ncclGinAnvilPluginTestLiveInitCtxCount();

  ASSERT_EQ(ncclSuccess, createTestCommunicator());
  SKIP_IF_GIN_UNSUPPORTED();
  ncclComm_t comm = getActiveCommunicator();

  // ncclDevCommCreate is what drives ncclGinConnectOnce. Without a connected
  // backend the destroy path never reaches the branch under test.
  ncclDevCommRequirements reqs = defaultGinReqs();
  reqs.railGinBarrierCount = 1;
  reqs.ginSignalCount      = 1;
  ncclDevComm devComm{};
  ASSERT_MPI_EQ(ncclSuccess, ncclDevCommCreate(comm, &reqs, &devComm));
  // EXPECT_ before the collective ASSERT_MPI_EQ: a fatal ASSERT_ return leaves
  // the peer blocked in MPI_Allreduce.
  EXPECT_TRUE(comm->ginState.connected);
  EXPECT_GT(ncclGinAnvilPluginTestLiveInitCtxCount(), liveBefore);

  ASSERT_MPI_EQ(ncclSuccess, ncclDevCommDestroy(comm, &devComm));
  ASSERT_MPI_EQ(ncclSuccess, cleanupTestCommunicator());

  EXPECT_EQ(liveBefore, ncclGinAnvilPluginTestLiveInitCtxCount());

  MPI_Barrier(MPI_COMM_WORLD);
}
#endif  // ENABLE_ROCSHMEM_GIN

// AICOMRCCL-2241: registering a symmetric window after ncclDevCommCreate is
// legal. Anvil SDMA resolves the user VA via ncclDevrGetLsaSelfAddr, which
// only walks memHead, so ginEnabled must already see this mem on the list.
// BarrierSession_LsaOnly also registers after create, but it never activates
// GIN (plain NCCL_DEV_COMM_REQUIREMENTS_INITIALIZER), so it cannot catch this.
TEST_F(GinMPIDeviceTests, WindowRegister_AfterDevCommCreate) {
  if (auto reason = ginProxyTestSkipReason(); !reason.empty())
    GTEST_SKIP() << reason;

  if (!validateTestPrerequisites(/*min_processes=*/2, /*max_processes=*/2))
    GTEST_SKIP() << "Requires exactly 2 ranks";

  ASSERT_EQ(ncclSuccess, createTestCommunicator());
  ncclComm_t  comm   = getActiveCommunicator();
  hipStream_t stream = getActiveStream();

  int rank = -1, nRanks = -1;
  ncclCommUserRank(comm, &rank);
  ncclCommCount(comm, &nRanks);
  ASSERT_EQ(2, nRanks);

  ncclDevCommRequirements reqs = defaultGinReqs();
  reqs.railGinBarrierCount = 1;
  reqs.ginSignalCount      = 1;
  ncclDevComm devComm{};
  ASSERT_MPI_EQ(ncclSuccess, ncclDevCommCreate(comm, &reqs, &devComm));
  auto devCommCleanup = makeScopeGuard([&]() {
    (void)ncclDevCommDestroy(comm, &devComm);
  });

  constexpr size_t          kBufBytes      = 64;
  constexpr size_t          kTransferBytes = 64;
  constexpr ncclGinSignal_t kSigIdx        = 0;
  constexpr int             kPeer          = 1;

  void* dSrc = nullptr;
  void* dDst = nullptr;
  ASSERT_MPI_EQ(ncclSuccess, ncclMemAlloc(&dSrc, kBufBytes));
  ASSERT_MPI_EQ(ncclSuccess, ncclMemAlloc(&dDst, kBufBytes));
  auto memCleanup = makeScopeGuard([&]() {
    if (dSrc) (void)ncclMemFree(dSrc);
    if (dDst) (void)ncclMemFree(dDst);
  });

  ncclWindow_t srcWin = nullptr, dstWin = nullptr;
  ASSERT_MPI_EQ(ncclSuccess,
                ncclCommWindowRegister(comm, dSrc, kBufBytes, &srcWin, NCCL_WIN_COLL_SYMMETRIC));
  ASSERT_MPI_EQ(ncclSuccess,
                ncclCommWindowRegister(comm, dDst, kBufBytes, &dstWin, NCCL_WIN_COLL_SYMMETRIC));
  auto winCleanup = makeScopeGuard([&]() {
    if (srcWin) (void)ncclCommWindowDeregister(comm, srcWin);
    if (dstWin) (void)ncclCommWindowDeregister(comm, dstWin);
  });

  std::vector<uint8_t> hostSrc(kBufBytes, 0);
  std::vector<uint8_t> hostDst(kBufBytes, 0);
  for (size_t i = 0; i < kTransferBytes; i++) {
    hostSrc[i] = static_cast<uint8_t>(0xA0 + (i & 0x3F));
  }
  ASSERT_MPI_EQ(hipSuccess, hipMemcpy(dSrc, hostSrc.data(), kBufBytes, hipMemcpyHostToDevice));
  ASSERT_MPI_EQ(hipSuccess, hipMemcpy(dDst, hostDst.data(), kBufBytes, hipMemcpyHostToDevice));

  MPI_Barrier(MPI_COMM_WORLD);

  if (rank == 0) {
    putBasicProducerKernel<<<kGinKernelBlocks, kGinKernelThreads, 0, stream>>>(
        srcWin, /*srcOff=*/0,
        dstWin, /*dstOff=*/0,
        kTransferBytes, kSigIdx, kPeer,
        devComm);
  } else {
    putBasicConsumerKernel<<<kGinKernelBlocks, kGinKernelThreads, 0, stream>>>(
        kSigIdx, /*expectedSignalValue=*/1, devComm);
  }
  ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(stream));

  MPI_Barrier(MPI_COMM_WORLD);

  if (rank == 1) {
    std::vector<uint8_t> hostResult(kBufBytes, 0);
    ASSERT_EQ(hipSuccess,
              hipMemcpy(hostResult.data(), dDst, kBufBytes, hipMemcpyDeviceToHost));
    for (size_t i = 0; i < kTransferBytes; i++) {
      ASSERT_EQ(hostSrc[i], hostResult[i]) << "byte " << i << " mismatched";
    }
  }
}

// Collective over the world team: composes the inner LSA barrier with the
// outer rail-GIN barrier (ncclTeamTagWorld ctor). Mirrors Barrier_TwoRanks'
// "completion == success" philosophy -- a broken inner LSA epoch or outer
// per-peer signal count deadlocks at iter 1 -- but routes through both
// substrates. On single node the outer rail arm degenerates; multi-node it
// crosses rails.
__global__ void barrierSessionHybridKernel(int iters, struct ncclDevComm devComm) {
  ncclGin gin{devComm, /*ginContext=*/0};
  ncclBarrierSession<ncclCoopCta> bar{
      ncclCoopCta(), ncclTeamTagWorld(), gin, /*index=*/blockIdx.x};
  for (int i = 0; i < iters; i++) {
    bar.sync(ncclCoopCta(), cuda::memory_order_relaxed, ncclGinFenceLevel::Relaxed);
  }
}

TEST_F(GinMPIDeviceTests, BarrierSession_Hybrid) {
  if (auto reason = ginProxyTestSkipReason(); !reason.empty())
    GTEST_SKIP() << reason;
  if (auto reason = crossNodeReason(); !reason.empty())
    GTEST_SKIP() << reason;

  // The hybrid session needs both a non-trivial LSA team and a cross-node rail,
  // so at least two nodes each hosting a non-trivial LSA team. The upper bound
  // is the harness limit shared with the other barrier tests.
  constexpr int kMinNodes = 2;
  constexpr int kMinRanks = kMinNodes * kMinLsaRanksPerNode;
  constexpr int kMaxRanks = 8;

  if (!validateTestPrerequisites(/*min_processes=*/kMinRanks,
                                 /*max_processes=*/kMaxRanks))
    GTEST_SKIP() << "Requires " << kMinRanks << "-" << kMaxRanks << " ranks";
  int ranksPerNode = 0;
  if (!uniformNodeLocalRanks(&ranksPerNode) || ranksPerNode < kMinLsaRanksPerNode)
    GTEST_SKIP() << "Requires a uniform placement with at least "
                 << kMinLsaRanksPerNode << " ranks per node";

  ASSERT_EQ(ncclSuccess, createTestCommunicator());
  SKIP_IF_GIN_UNSUPPORTED();
  ncclComm_t  comm   = getActiveCommunicator();
  hipStream_t stream = getActiveStream();

  int nRanks = -1;
  ncclCommCount(comm, &nRanks);
  ASSERT_GE(nRanks, 2);
  ASSERT_LE(nRanks, 8);

  constexpr int kIters = 16;

  // Only barrierCount provisions the three pools consumed by the generic
  // world-team session. Keeping every specialized count at zero ensures an
  // accidental constructor or requirement-routing regression cannot be masked.
  ncclDevCommRequirements reqs = defaultGinReqs();
  reqs.barrierCount = 1;
  ncclDevComm devComm{};
  ASSERT_MPI_EQ(ncclSuccess, ncclDevCommCreate(comm, &reqs, &devComm));
  auto devCommCleanup = makeScopeGuard([&]() {
    (void)ncclDevCommDestroy(comm, &devComm);
  });

  ASSERT_MPI_EQ(1, devComm.hybridLsaBarrier.nBarriers);
  ASSERT_MPI_EQ(0, devComm.lsaBarrier.nBarriers);
  // barrierCount sizes both outer GIN arms: one cell per source rank of the rail team and of the world team.
  ASSERT_MPI_EQ(ncclTeamRail(comm).nRanks + ncclTeamWorld(comm).nRanks, devComm.ginSignalCount);

  MPI_Barrier(MPI_COMM_WORLD);

  // All ranks run the same collective barrier loop; completion means every
  // round's inner LSA epochs and outer rail-GIN per-peer signal counts
  // stayed in lockstep.
  barrierSessionHybridKernel<<<kGinKernelBlocks, kGinKernelThreads, 0, stream>>>(kIters, devComm);
  ASSERT_MPI_EQ(hipSuccess, syncStreamWithinTimeout(stream, /*seconds=*/30));

  MPI_Barrier(MPI_COMM_WORLD);
}

struct BarrierSelectionObservation {
  uint64_t genericLsaBufHandle;
  int genericLsaNBarriers;
  uint32_t genericRailSignal0;
  uint64_t dedicatedLsaBufHandle;
  int dedicatedLsaNBarriers;
  uint32_t directRailSignal0;
  uint32_t directWorldSignal0;
  int genericLsaNRanks;
  int genericRailNRanks;
  int dedicatedLsaNRanks;
  int directRailNRanks;
  int directWorldNRanks;
};

// Selection-only kernel: constructing every session is enough to observe which
// pool it selected. Deliberately do not sync; valid specialized allocations
// must not hide a generic constructor routed to the wrong pool.
__global__ void barrierSelectionObservationKernel(
    BarrierSelectionObservation* observation,
    struct ncclDevComm devComm) {
  ncclGin gin{devComm, /*ginContext=*/0};
  ncclBarrierSession<ncclCoopCta> generic{
      ncclCoopCta(), ncclTeamTagWorld{}, gin, /*index=*/0};
  ncclLsaBarrierSession<ncclCoopCta> dedicatedLsa{
      ncclCoopCta(), devComm, ncclTeamTagLsa{}, /*index=*/0};
  ncclGinBarrierSession<ncclCoopCta> directRail{
      ncclCoopCta(), gin, ncclTeamTagRail{}, /*barrierIndex=*/0};
  ncclGinBarrierSession<ncclCoopCta> directWorld{
      ncclCoopCta(), gin, ncclTeamTagWorld{}, /*barrierIndex=*/0};

  if (threadIdx.x == 0 && blockIdx.x == 0) {
    auto& genericLsa = generic.lsaBarrier();
    auto& genericRail = generic.ginBarrier();
    observation->genericLsaBufHandle = genericLsa.handle.bufHandle;
    observation->genericLsaNBarriers = genericLsa.handle.nBarriers;
    observation->genericRailSignal0 = genericRail.handle.signal0;
    observation->dedicatedLsaBufHandle = dedicatedLsa.handle.bufHandle;
    observation->dedicatedLsaNBarriers = dedicatedLsa.handle.nBarriers;
    observation->directRailSignal0 = directRail.handle.signal0;
    observation->directWorldSignal0 = directWorld.handle.signal0;
    observation->genericLsaNRanks = genericLsa.team.nRanks;
    observation->genericRailNRanks = genericRail.team.nRanks;
    observation->dedicatedLsaNRanks = dedicatedLsa.team.nRanks;
    observation->directRailNRanks = directRail.team.nRanks;
    observation->directWorldNRanks = directWorld.team.nRanks;
  }
}

TEST_F(GinMPIDeviceTests, BarrierPools_AreIsolated) {
  // Two ranks per node keeps the LSA, rail, and world teams distinct, so each
  // barrier flavor has its own team to select.
  constexpr int kNodes = 2;
  constexpr int kRanksPerNode = 2;
  constexpr int kWorldRanks = kNodes * kRanksPerNode;

  if (auto reason = ginProxyTestSkipReason(); !reason.empty())
    GTEST_SKIP() << reason;
  if (auto reason = crossNodeReason(); !reason.empty())
    GTEST_SKIP() << reason;
  if (!validateTestPrerequisites(/*min_processes=*/kWorldRanks,
                                 /*max_processes=*/kWorldRanks,
                                 /*require_power_of_two=*/false,
                                 /*min_nodes=*/kNodes, /*max_nodes=*/kNodes))
    GTEST_SKIP() << "Requires exactly " << kWorldRanks << " ranks on " << kNodes
                 << " nodes";
  int ranksPerNode = 0;
  if (!uniformNodeLocalRanks(&ranksPerNode) || ranksPerNode != kRanksPerNode)
    GTEST_SKIP() << "Requires exactly " << kRanksPerNode << " ranks per node";

  ASSERT_EQ(ncclSuccess, createTestCommunicator());
  SKIP_IF_GIN_UNSUPPORTED();
  ncclComm_t comm = getActiveCommunicator();
  hipStream_t stream = getActiveStream();
  ncclTeam_t lsa = ncclTeamLsa(comm);
  ncclTeam_t rail = ncclTeamRail(comm);
  ncclTeam_t world = ncclTeamWorld(comm);

  ncclDevCommRequirements reqs = defaultGinReqs();
  reqs.ginSignalCount = 1;
  reqs.barrierCount = 1;
  reqs.lsaBarrierCount = 1;
  reqs.railGinBarrierCount = 1;
  reqs.worldGinBarrierCount = 1;
  ncclDevComm devComm{};
  ASSERT_MPI_EQ(ncclSuccess, ncclDevCommCreate(comm, &reqs, &devComm));
  auto devCommCleanup = makeScopeGuard([&]() {
    (void)ncclDevCommDestroy(comm, &devComm);
  });

  using Range = std::array<uint64_t, 2>;
  std::array<Range, 4> ginRanges{{
      {0, 1},
      {devComm.hybridRailGinBarrier.signal0,
       devComm.hybridRailGinBarrier.signal0 + static_cast<uint64_t>(rail.nRanks)},
      {devComm.railGinBarrier.signal0,
       devComm.railGinBarrier.signal0 + static_cast<uint64_t>(rail.nRanks)},
      {devComm.worldGinBarrier.signal0,
       devComm.worldGinBarrier.signal0 + static_cast<uint64_t>(world.nRanks)},
  }};
  bool ginRangesValid = true;
  for (size_t i = 0; i < ginRanges.size(); ++i) {
    ginRangesValid =
        ginRangesValid && ginRanges[i][0] < ginRanges[i][1] &&
        ginRanges[i][1] <= static_cast<uint64_t>(devComm.ginSignalCount);
    for (size_t j = i + 1; j < ginRanges.size(); ++j) {
      ginRangesValid =
          ginRangesValid &&
          (ginRanges[i][1] <= ginRanges[j][0] ||
           ginRanges[j][1] <= ginRanges[i][0]);
    }
  }
  ASSERT_MPI_TRUE(ginRangesValid);

  uint64_t lsaBytes = static_cast<uint64_t>(3 + lsa.nRanks) * sizeof(uint32_t);
  Range hybridLsaRange{
      ncclGetResourceBufferOffset(devComm.hybridLsaBarrier.bufHandle),
      ncclGetResourceBufferOffset(devComm.hybridLsaBarrier.bufHandle) + lsaBytes};
  Range dedicatedLsaRange{
      ncclGetResourceBufferOffset(devComm.lsaBarrier.bufHandle),
      ncclGetResourceBufferOffset(devComm.lsaBarrier.bufHandle) + lsaBytes};
  ASSERT_MPI_TRUE(hybridLsaRange[1] <= dedicatedLsaRange[0] ||
                  dedicatedLsaRange[1] <= hybridLsaRange[0]);

  BarrierSelectionObservation* dObservation = nullptr;
  ASSERT_MPI_EQ(hipSuccess, hipMalloc(&dObservation, sizeof(BarrierSelectionObservation)));
  auto observationCleanup = makeScopeGuard([&]() {
    if (dObservation) (void)hipFree(dObservation);
  });
  ASSERT_MPI_EQ(hipSuccess, hipMemset(dObservation, 0, sizeof(BarrierSelectionObservation)));
  barrierSelectionObservationKernel<<<kGinKernelBlocks, kGinKernelThreads, 0, stream>>>(
      dObservation, devComm);
  ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(stream));

  BarrierSelectionObservation observation{};
  ASSERT_MPI_EQ(hipSuccess,
                hipMemcpy(&observation, dObservation, sizeof(observation), hipMemcpyDeviceToHost));
  ASSERT_MPI_EQ(devComm.hybridLsaBarrier.bufHandle, observation.genericLsaBufHandle);
  ASSERT_MPI_EQ(devComm.hybridLsaBarrier.nBarriers, observation.genericLsaNBarriers);
  ASSERT_MPI_EQ(devComm.hybridRailGinBarrier.signal0, observation.genericRailSignal0);
  ASSERT_MPI_EQ(devComm.lsaBarrier.bufHandle, observation.dedicatedLsaBufHandle);
  ASSERT_MPI_EQ(devComm.lsaBarrier.nBarriers, observation.dedicatedLsaNBarriers);
  ASSERT_MPI_EQ(devComm.railGinBarrier.signal0, observation.directRailSignal0);
  ASSERT_MPI_EQ(devComm.worldGinBarrier.signal0, observation.directWorldSignal0);
  ASSERT_MPI_EQ(lsa.nRanks, observation.genericLsaNRanks);
  ASSERT_MPI_EQ(rail.nRanks, observation.genericRailNRanks);
  ASSERT_MPI_EQ(lsa.nRanks, observation.dedicatedLsaNRanks);
  ASSERT_MPI_EQ(rail.nRanks, observation.directRailNRanks);
  ASSERT_MPI_EQ(world.nRanks, observation.directWorldNRanks);
}

// Arrival totals per GIN barrier pool. Shared cells make one pool count both
// sessions, so every pool holding exactly one session's rounds is the proof.
struct BarrierPoolSignalSums {
  uint64_t rail;
  uint64_t world;
  uint64_t hybridRail;
  uint64_t hybridWorld;
};

__device__ uint64_t sumBarrierSignals(const ncclGin& gin, uint32_t signal0, int nRanks) {
  uint64_t sum = 0;
  for (int i = 0; i < nRanks; i++) sum += gin.readSignal(signal0 + i);
  return sum;
}

// Direct and generic sessions run on barrier index 0 together. The default fence
// keeps the generic one on its world arm, so each round feeds two distinct pools.
__global__ void barrierPoolCrossTalkKernel(
    int iters, BarrierPoolSignalSums* sums, struct ncclDevComm devComm) {
  ncclGin gin{devComm, /*ginContext=*/0};
  ncclGinBarrierSession<ncclCoopCta> direct{
      ncclCoopCta(), gin, ncclTeamTagWorld{}, /*barrierIndex=*/0};
  ncclBarrierSession<ncclCoopCta> generic{
      ncclCoopCta(), ncclTeamTagWorld(), gin, /*index=*/0};
  for (int i = 0; i < iters; i++) {
    direct.sync(ncclCoopCta(), cuda::memory_order_relaxed, ncclGinFenceLevel::Relaxed);
    generic.sync(ncclCoopCta(), cuda::memory_order_relaxed);
  }

  // Leaving the loop means every peer's last round landed in both pools.
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  int railRanks = ncclTeamRail(devComm).nRanks;
  int worldRanks = ncclTeamWorld(devComm).nRanks;
  sums->rail = sumBarrierSignals(gin, devComm.railGinBarrier.signal0, railRanks);
  sums->world = sumBarrierSignals(gin, devComm.worldGinBarrier.signal0, worldRanks);
  sums->hybridRail = sumBarrierSignals(gin, devComm.hybridRailGinBarrier.signal0, railRanks);
  sums->hybridWorld = sumBarrierSignals(gin, devComm.hybridDenseGinBarrier.signal0, worldRanks);
}

// Generic and specialized sessions sharing one index must not share cells.
TEST_F(GinMPIDeviceTests, BarrierPools_NoCrossTalk) {
  if (auto reason = ginProxyTestSkipReason(); !reason.empty())
    GTEST_SKIP() << reason;
  if (auto reason = crossNodeReason(); !reason.empty())
    GTEST_SKIP() << reason;
  if (!validateTestPrerequisites(/*min_processes=*/2, /*max_processes=*/8))
    GTEST_SKIP() << "Requires 2-8 ranks";

  ASSERT_EQ(ncclSuccess, createTestCommunicator());
  SKIP_IF_GIN_UNSUPPORTED();
  ncclComm_t comm = getActiveCommunicator();
  hipStream_t stream = getActiveStream();
  int worldRanks = ncclTeamWorld(comm).nRanks;

  // Enough rounds that a shared cell doubles into an obvious mismatch.
  constexpr int kIters = 8;

  // Every pool is requested at once so an overlapping allocation cannot hide.
  ncclDevCommRequirements reqs = defaultGinReqs();
  reqs.barrierCount = 1;
  reqs.railGinBarrierCount = 1;
  reqs.worldGinBarrierCount = 1;
  ncclDevComm devComm{};
  ASSERT_MPI_EQ(ncclSuccess, ncclDevCommCreate(comm, &reqs, &devComm));
  auto devCommCleanup = makeScopeGuard([&]() {
    (void)ncclDevCommDestroy(comm, &devComm);
  });

  // Railed contexts leave the generic session's world arm unreachable.
  if (devComm.ginContextStride == ncclTeamRail(comm).stride)
    GTEST_SKIP() << "Requires fully connected GIN contexts";

  BarrierPoolSignalSums* dSums = nullptr;
  ASSERT_MPI_EQ(hipSuccess, hipMalloc(&dSums, sizeof(BarrierPoolSignalSums)));
  auto sumsCleanup = makeScopeGuard([&]() {
    if (dSums) (void)hipFree(dSums);
  });
  ASSERT_MPI_EQ(hipSuccess, hipMemset(dSums, 0, sizeof(BarrierPoolSignalSums)));

  MPI_Barrier(MPI_COMM_WORLD);

  barrierPoolCrossTalkKernel<<<kGinKernelBlocks, kGinKernelThreads, 0, stream>>>(
      kIters, dSums, devComm);
  ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(stream));

  BarrierPoolSignalSums sums{};
  ASSERT_MPI_EQ(hipSuccess, hipMemcpy(&sums, dSums, sizeof(sums), hipMemcpyDeviceToHost));

  // A relaxed round is signalled by the peers only, a Put round adds our own slot.
  const uint64_t relaxedRounds = static_cast<uint64_t>(kIters) * (worldRanks - 1);
  const uint64_t putRounds = static_cast<uint64_t>(kIters) * worldRanks;
  ASSERT_MPI_EQ(relaxedRounds, sums.world);
  ASSERT_MPI_EQ(putRounds, sums.hybridWorld);
  ASSERT_MPI_EQ(uint64_t{0}, sums.rail);
  ASSERT_MPI_EQ(uint64_t{0}, sums.hybridRail);

  MPI_Barrier(MPI_COMM_WORLD);
}

// ---------------------------------------------------------------------------
// SignalAdd_AndShadow
//   Walks the signal-shadow API family end-to-end. SignalAdd (variable add)
//   takes a different proxy host path than SignalInc (+1):
//   gin_proxy.h -> ncclGinProxyOpWithSignalAdd. The shadow-side calls
//   (readSignal, increaseSignalShadow, waitSignalMeetShadow,
//   waitSignalFollowShadow) are not exercised by any other test. The shadow
//   lives in GPU memory at comm.ginSignalShadows + ... so it persists across
//   kernel launches on the same rank; only increaseSignalShadow and
//   resetSignal mutate it.
//
//   Phases (rank 0 = producer, rank 1 = consumer):
//     P1: producer 1x put(SignalAdd+5, CounterInc); waitCounter(1).
//         consumer waitSignal(5); readSignal -> must be 5.
//     P2: producer 3x put(SignalAdd+7, CounterInc); waitCounter(4).
//         consumer waitSignalFollowShadow(leastDelta=1, &b, &d) -> b=0,
//         d=26 (signal moved 0->26 since the last shadow snapshot). Then
//         increaseSignalShadow(+100): shadow := 126.
//     P3: producer 1x put(SignalAdd+100); no counter; drained via flush.
//         consumer waitSignalMeetShadow returns when signal >= 126.
//     P4: producer readCounter -> must be 4 (4 counter-bearing puts; P3
//         carried no counter).
//
//   Why waitCounter at the end of P1/P2 producer kernels: local CQ
//   completion (counter bump) implies the remote SignalAdd write for that
//   put has landed on the consumer's signal cell. Without it, the
//   inter-phase sync would not guarantee in-flight signal writes have
//   reached the peer, and the consumer could observe an intermediate signal
//   value (e.g. 5 instead of 26 in P2).
//
//   P2 ordering quirk: waitSignalFollowShadow(leastDelta=1) returns as soon
//   as signal > shadow. If P2's puts and the consumer's wait launched
//   concurrently, the consumer could observe signal=5 (still just P1) and
//   return with delta=5 -- the d==26 assertion would fail spuriously. So
//   P2 producer runs to completion first, then ASSERT_MPI_EQ(stream sync)
//   (MPI_Allreduce) gates the P2 consumer launch. P1 and P3 run concurrently.
// ---------------------------------------------------------------------------

// Producer with counter. Used by P1 (nPuts=1, signalDelta=5) and P2
// (nPuts=3, signalDelta=7). waitCounter at the end gates exit on local CQ
// completion for all `nPuts` puts, which on the proxy backend implies the
// remote SignalAdd writes have landed at the peer.
__global__ void signalAddProducerWithCounterKernel(
    ncclWindow_t srcWin, size_t srcOff,
    ncclWindow_t dstWin, size_t dstOff,
    size_t bytes,
    ncclGinSignal_t sigIdx, uint64_t signalDelta,
    ncclGinCounter_t cntIdx, uint64_t counterExpected,
    int nPuts, int peer,
    struct ncclDevComm devComm) {
  ncclGin gin{devComm, /*ginContext=*/0};
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    for (int i = 0; i < nPuts; i++) {
      gin.put(ncclTeamWorld(devComm), peer,
              dstWin, dstOff, srcWin, srcOff, bytes,
              ncclGin_SignalAdd{sigIdx, signalDelta},   // remote: bump peer's signal by delta
              ncclGin_CounterInc{cntIdx});              // local: bump cntIdx on IB CQE
    }
  }
  gin.waitCounter(ncclCoopCta(), cntIdx, counterExpected);
}

// Producer without counter. Used by P3: a single put carrying only
// ncclGin_SignalAdd{sig, 100}. flush() drains posted GFDs before exit so
// the kernel doesn't return while the SignalAdd is still in flight on the
// proxy.
__global__ void signalAddProducerNoCounterKernel(
    ncclWindow_t srcWin, size_t srcOff,
    ncclWindow_t dstWin, size_t dstOff,
    size_t bytes,
    ncclGinSignal_t sigIdx, uint64_t signalDelta,
    int peer,
    struct ncclDevComm devComm) {
  ncclGin gin{devComm, /*ginContext=*/0};
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    gin.put(ncclTeamWorld(devComm), peer,
            dstWin, dstOff, srcWin, srcOff, bytes,
            ncclGin_SignalAdd{sigIdx, signalDelta});
  }
  gin.flush(ncclCoopCta());
}

// Producer P4: read the counter back. Must be 4 = 1 (P1) + 3 (P2); P3 had
// no counter so it cannot have bumped it.
__global__ void signalAddProducerReadCounterKernel(
    ncclGinCounter_t cntIdx, uint64_t* outCounter,
    struct ncclDevComm devComm) {
  ncclGin gin{devComm, /*ginContext=*/0};
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    *outCounter = gin.readCounter(cntIdx);
  }
}

// Consumer P1: waitSignal(>=5) then readSignal. After P1's single
// SignalAdd+5 the signal cell is exactly 5, so readSignal must return 5.
__global__ void signalAddConsumerPhase1Kernel(
    ncclGinSignal_t sigIdx, uint64_t least,
    uint64_t* outReadSignal,
    struct ncclDevComm devComm) {
  ncclGin gin{devComm, /*ginContext=*/0};
  gin.waitSignal(ncclCoopCta(), sigIdx, least);
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    *outReadSignal = gin.readSignal(sigIdx);
  }
}

// Consumer P2: waitSignalFollowShadow(leastDelta=1) returns once
// signal > shadow by >= 1; P2 producer's waitCounter(4) guarantees signal
// has reached 5+3*7=26 here, so before==0 (initial shadow) and delta==26.
// Then increaseSignalShadow(+100) raises shadow from 26 to 126 for P3.
__global__ void signalAddConsumerPhase2Kernel(
    ncclGinSignal_t sigIdx,
    uint64_t leastDelta,
    uint64_t shadowBump,
    uint64_t* outBefore, uint64_t* outDelta,
    struct ncclDevComm devComm) {
  ncclGin gin{devComm, /*ginContext=*/0};
  uint64_t before = 0, delta = 0;
  gin.waitSignalFollowShadow(ncclCoopCta(), sigIdx, leastDelta, &before, &delta);
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    *outBefore = before;
    *outDelta  = delta;
    gin.increaseSignalShadow(sigIdx, shadowBump);
  }
}

// Consumer P3: shadow was raised to 126 in P2; this waits for the
// producer's SignalAdd+100 to bring signal from 26 -> 126.
__global__ void signalAddConsumerPhase3Kernel(
    ncclGinSignal_t sigIdx, struct ncclDevComm devComm) {
  ncclGin gin{devComm, /*ginContext=*/0};
  gin.waitSignalMeetShadow(ncclCoopCta(), sigIdx);
}

TEST_F(GinMPIDeviceTests, SignalAdd_AndShadow) {
  if (auto reason = ginProxyTestSkipReason(); !reason.empty())
    GTEST_SKIP() << reason;

  if (!validateTestPrerequisites(/*min_processes=*/2, /*max_processes=*/2))
    GTEST_SKIP() << "Requires exactly 2 ranks";

  ASSERT_EQ(ncclSuccess, createTestCommunicator());
  SKIP_IF_GIN_UNSUPPORTED();
  ncclComm_t  comm   = getActiveCommunicator();
  hipStream_t stream = getActiveStream();

  int rank = -1, nRanks = -1;
  ncclCommUserRank(comm, &rank);
  ncclCommCount(comm, &nRanks);
  ASSERT_EQ(2, nRanks);

  // The put is just a vehicle for the SignalAdd + CounterInc actions; 8
  // bytes is the smallest reasonable payload. Bytes correctness is covered
  // by Put_BasicAndOffsets and is not asserted here.
  constexpr size_t kBufBytes      = 64;
  constexpr size_t kTransferBytes = 8;
  constexpr size_t kSrcOff        = 0;
  constexpr size_t kDstOff        = 0;
  constexpr ncclGinSignal_t  kSigIdx = 1;  // non-zero so signal-pool indexing is exercised
  constexpr ncclGinCounter_t kCntIdx = 1;
  constexpr int kPeer = 1;  // rank 0 -> rank 1

  // Symmetric src + dst (window registration is collective for
  // SYMMETRIC-mode windows, so every rank allocates).
  void* dSrc = nullptr;
  void* dDst = nullptr;
  ASSERT_MPI_EQ(ncclSuccess, ncclMemAlloc(&dSrc, kBufBytes));
  ASSERT_MPI_EQ(ncclSuccess, ncclMemAlloc(&dDst, kBufBytes));
  auto memCleanup = makeScopeGuard([&]() {
    if (dSrc) (void)ncclMemFree(dSrc);
    if (dDst) (void)ncclMemFree(dDst);
  });

  ncclWindow_t srcWin = nullptr, dstWin = nullptr;
  ASSERT_MPI_EQ(ncclSuccess,
                ncclCommWindowRegister(comm, dSrc, kBufBytes, &srcWin, NCCL_WIN_COLL_SYMMETRIC));
  ASSERT_MPI_EQ(ncclSuccess,
                ncclCommWindowRegister(comm, dDst, kBufBytes, &dstWin, NCCL_WIN_COLL_SYMMETRIC));
  auto winCleanup = makeScopeGuard([&]() {
    if (srcWin) (void)ncclCommWindowDeregister(comm, srcWin);
    if (dstWin) (void)ncclCommWindowDeregister(comm, dstWin);
  });

  // sigIdx=1 and cntIdx=1 -> ginSignalCount/ginCounterCount must be >= 2.
  ncclDevCommRequirements reqs = defaultGinReqs();
  reqs.railGinBarrierCount = 1;
  reqs.ginSignalCount      = 2;
  reqs.ginCounterCount     = 2;
  ncclDevComm devComm{};
  ASSERT_MPI_EQ(ncclSuccess, ncclDevCommCreate(comm, &reqs, &devComm));
  auto devCommCleanup = makeScopeGuard([&]() {
    (void)ncclDevCommDestroy(comm, &devComm);
  });

  // Producer needs a known fill (bytes aren't asserted but the put must
  // have something to move). Consumer's dst gets zeroed.
  if (rank == 0) {
    std::vector<uint8_t> hostSrc(kBufBytes, 0xA5);
    ASSERT_EQ(hipSuccess, hipMemcpy(dSrc, hostSrc.data(), kBufBytes, hipMemcpyHostToDevice));
  }
  std::vector<uint8_t> hostZero(kBufBytes, 0);
  ASSERT_MPI_EQ(hipSuccess, hipMemcpy(dDst, hostZero.data(), kBufBytes, hipMemcpyHostToDevice));

  // Per-rank result buffer. Layout (uint64_t slots):
  //   producer (rank 0): [0] readCounter (P4)
  //   consumer (rank 1): [0] readSignal (P1), [1] before (P2), [2] delta (P2)
  // Initialized to a sentinel so an unwritten slot is obvious in failure logs.
  constexpr size_t kResultSlots = 4;
  constexpr uint64_t kSentinel  = 0xFFFFFFFFFFFFFFFFull;
  uint64_t* dResults = nullptr;
  ASSERT_EQ(hipSuccess, hipMalloc(&dResults, kResultSlots * sizeof(uint64_t)));
  auto resultsCleanup = makeScopeGuard([&]() { if (dResults) (void)hipFree(dResults); });
  std::vector<uint64_t> hostInit(kResultSlots, kSentinel);
  ASSERT_EQ(hipSuccess,
            hipMemcpy(dResults, hostInit.data(), kResultSlots * sizeof(uint64_t),
                      hipMemcpyHostToDevice));

  MPI_Barrier(MPI_COMM_WORLD);

  // --- P1: producer 1x SignalAdd+5/CounterInc, consumer waitSignal(5) +
  //         readSignal. Concurrent: the consumer's waitSignal blocks until
  //         the put lands, and no later producer activity is in flight that
  //         could push signal>5.
  if (rank == 0) {
    signalAddProducerWithCounterKernel<<<kGinKernelBlocks, kGinKernelThreads, 0, stream>>>(
        srcWin, kSrcOff, dstWin, kDstOff, kTransferBytes,
        kSigIdx, /*signalDelta=*/5,
        kCntIdx, /*counterExpected=*/1,
        /*nPuts=*/1, kPeer, devComm);
  } else {
    signalAddConsumerPhase1Kernel<<<kGinKernelBlocks, kGinKernelThreads, 0, stream>>>(
        kSigIdx, /*least=*/5, &dResults[0], devComm);
  }
  ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(stream));

  // --- P2: producer 3x SignalAdd+7/CounterInc, ending with waitCounter(4).
  //         MUST complete BEFORE the consumer's waitSignalFollowShadow runs
  //         (see banner: leastDelta=1 could otherwise observe signal=5 from
  //         P1 and return with delta=5 instead of 26).
  if (rank == 0) {
    signalAddProducerWithCounterKernel<<<kGinKernelBlocks, kGinKernelThreads, 0, stream>>>(
        srcWin, kSrcOff, dstWin, kDstOff, kTransferBytes,
        kSigIdx, /*signalDelta=*/7,
        kCntIdx, /*counterExpected=*/4,
        /*nPuts=*/3, kPeer, devComm);
  }
  ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(stream));

  if (rank == 1) {
    signalAddConsumerPhase2Kernel<<<kGinKernelBlocks, kGinKernelThreads, 0, stream>>>(
        kSigIdx, /*leastDelta=*/1, /*shadowBump=*/100,
        &dResults[1], &dResults[2], devComm);
  }
  ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(stream));

  // --- P3: producer 1x SignalAdd+100 (no counter, drained via flush);
  //         consumer waitSignalMeetShadow returns when signal >= 126.
  //         Concurrent: consumer is gated on the SignalAdd landing.
  if (rank == 0) {
    signalAddProducerNoCounterKernel<<<kGinKernelBlocks, kGinKernelThreads, 0, stream>>>(
        srcWin, kSrcOff, dstWin, kDstOff, kTransferBytes,
        kSigIdx, /*signalDelta=*/100,
        kPeer, devComm);
  } else {
    signalAddConsumerPhase3Kernel<<<kGinKernelBlocks, kGinKernelThreads, 0, stream>>>(kSigIdx, devComm);
  }
  ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(stream));

  // --- P4: producer reads counter back. The 4 counter-bearing puts (P1: 1,
  //         P2: 3) were all waited for via waitCounter in their kernels;
  //         P3 had no counter. Counter must be exactly 4.
  if (rank == 0) {
    signalAddProducerReadCounterKernel<<<1, 1, 0, stream>>>(
        kCntIdx, &dResults[0], devComm);
  }
  ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(stream));

  // Pull results back per-rank; each rank validates its own slots via MPI-aware
  // checks so a failure on one rank aborts all ranks together.
  std::vector<uint64_t> hostResults(kResultSlots, 0);
  ASSERT_MPI_EQ(hipSuccess,
                hipMemcpy(hostResults.data(), dResults, kResultSlots * sizeof(uint64_t),
                          hipMemcpyDeviceToHost));
  ASSERT_MPI_EQ_ON_RANK(rank, 0, uint64_t{4}, hostResults[0]);
  ASSERT_MPI_EQ_ON_RANK(rank, 1, uint64_t{5}, hostResults[0]);
  ASSERT_MPI_EQ_ON_RANK(rank, 1, uint64_t{0}, hostResults[1]);
  ASSERT_MPI_EQ_ON_RANK(rank, 1, uint64_t{26}, hostResults[2]);

  // ScopeGuards run in reverse order on return.
}

// Producer: drives BOTH symPtr-form shims in a single kernel:
//   1) gin.put<float>(team, peer, dstSym, srcSym, nElts, SignalInc) -- the
//      typed-pointer put shim (gin__funcs.h:168) unpacks
//      ncclSymPtr<T>::{window,offset} and dispatches to the window-form put
//      with byte-size = nElts*sizeof(T).
//   2) gin.putValue<uint32_t>(team, peer, valDstSym, value, SignalInc) --
//      the typed-pointer putValue shim (gin__funcs.h:231) unpacks valDstSym
//      and dispatches to the window-form putValue with the value carried
//      inline in the GFD itself. This drives the 4-byte inline branch of
//      buildGfd (only inlineLow.inlineValLow set, inlineValLow2/inlineValHigh
//      stay zero because sizeof(T) is not > 4 and not > 6 -- gin_proxy.h:84-95),
//      distinct from the uint64_t 4+2+2 split exercised by PutValue_Inline.
// Both posts bump kSigIdx by 1 via SignalInc; the consumer waits on 2.
__global__ void symPtrProducerKernel(
    ncclSymPtr<float> dstSym, ncclSymPtr<float> srcSym, size_t nElts,
    ncclSymPtr<uint32_t> valDstSym, uint32_t inlineValue,
    ncclGinSignal_t sigIdx, int peer,
    struct ncclDevComm devComm) {
  ncclGin gin{devComm, /*ginContext=*/0};
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    gin.put(ncclTeamWorld(devComm), peer,
            dstSym, srcSym, nElts,
            ncclGin_SignalInc{sigIdx});
    gin.putValue<uint32_t>(ncclTeamWorld(devComm), peer,
                           valDstSym, inlineValue,
                           ncclGin_SignalInc{sigIdx});
  }
  // Drain both posted GFDs before exit.
  gin.flush(ncclCoopCta());
}

// Consumer: whole CTA waits for both signal increments from the two posts.
__global__ void symPtrConsumerKernel(
    ncclGinSignal_t sigIdx, uint64_t expectedSignalValue,
    struct ncclDevComm devComm) {
  ncclGin gin{devComm, /*ginContext=*/0};
  gin.waitSignal(ncclCoopCta(), sigIdx, expectedSignalValue);
}

// Exercises the typed-pointer shims (ncclSymPtr<T>) for both gin.put and
// gin.putValue. Rank 0 sends a 512-float array via symPtr put and a 4-byte
// uint32 sentinel via symPtr putValue<uint32_t>; rank 1 verifies both
// land at their respective offsets and nothing else moved.
TEST_F(GinMPIDeviceTests, SymPtr_PutAndPutValue) {
  if (auto reason = ginProxyTestSkipReason(); !reason.empty())
    GTEST_SKIP() << reason;

  if (!validateTestPrerequisites(/*min_processes=*/2, /*max_processes=*/2))
    GTEST_SKIP() << "Requires exactly 2 ranks";

  ASSERT_EQ(ncclSuccess, createTestCommunicator());
  SKIP_IF_GIN_UNSUPPORTED();
  ncclComm_t  comm   = getActiveCommunicator();
  hipStream_t stream = getActiveStream();

  int rank = -1, nRanks = -1;
  ncclCommUserRank(comm, &rank);
  ncclCommCount(comm, &nRanks);
  ASSERT_EQ(2, nRanks);

  // Layout: src window holds a 512-float array starting at srcOff. dst
  // window receives the float array at dstOff (deliberately != srcOff to
  // exercise non-zero offsets), and the 4-byte uint32 inline value lands
  // at valOff (well past the float region so a misrouted put surfaces as
  // a verification mismatch). No src memory is needed for the inline
  // putValue -- the 4 bytes ride inside the GFD itself.
  constexpr size_t   kBufBytes    = 8 * 1024;
  constexpr size_t   kNElts       = 512;
  constexpr size_t   kSrcOff      = 1 * 1024;             // bytes
  constexpr size_t   kDstOff      = 2 * 1024;             // bytes
  constexpr size_t   kValOff      = 6 * 1024;             // bytes (non-overlapping)
  constexpr uint32_t kInlineValue = 0xCAFEBABEu;
  constexpr ncclGinSignal_t kSigIdx = 1;
  constexpr int kPeer = 1;

  static_assert(kSrcOff + kNElts * sizeof(float) <= kBufBytes, "src overflow");
  static_assert(kDstOff + kNElts * sizeof(float) <= kBufBytes, "dst overflow");
  static_assert(kValOff + sizeof(uint32_t)       <= kBufBytes, "val overflow");
  static_assert(kValOff >= kDstOff + kNElts * sizeof(float),
                "val region must not overlap dst float region");

  void* dSrc = nullptr;
  void* dDst = nullptr;
  ASSERT_MPI_EQ(ncclSuccess, ncclMemAlloc(&dSrc, kBufBytes));
  ASSERT_MPI_EQ(ncclSuccess, ncclMemAlloc(&dDst, kBufBytes));
  auto memCleanup = makeScopeGuard([&]() {
    if (dSrc) (void)ncclMemFree(dSrc);
    if (dDst) (void)ncclMemFree(dDst);
  });

  ncclWindow_t srcWin = nullptr, dstWin = nullptr;
  ASSERT_MPI_EQ(ncclSuccess,
                ncclCommWindowRegister(comm, dSrc, kBufBytes, &srcWin, NCCL_WIN_COLL_SYMMETRIC));
  ASSERT_MPI_EQ(ncclSuccess,
                ncclCommWindowRegister(comm, dDst, kBufBytes, &dstWin, NCCL_WIN_COLL_SYMMETRIC));
  auto winCleanup = makeScopeGuard([&]() {
    if (srcWin) (void)ncclCommWindowDeregister(comm, srcWin);
    if (dstWin) (void)ncclCommWindowDeregister(comm, dstWin);
  });

  // ginSignalCount=2 so kSigIdx=1 is in range.
  ncclDevCommRequirements reqs = defaultGinReqs();
  reqs.railGinBarrierCount = 1;
  reqs.ginSignalCount      = 2;
  ncclDevComm devComm{};
  ASSERT_MPI_EQ(ncclSuccess, ncclDevCommCreate(comm, &reqs, &devComm));
  auto devCommCleanup = makeScopeGuard([&]() {
    (void)ncclDevCommDestroy(comm, &devComm);
  });

  // Rank 0 fills its src float array with a deterministic pattern. Both
  // ranks zero their dst so any spurious write outside [dstOff, dstOff+xfer)
  // or near kValOff surfaces as a verification mismatch.
  std::vector<uint8_t> hostSrc(kBufBytes, 0);
  std::vector<uint8_t> hostDst(kBufBytes, 0);
  if (rank == 0) {
    float* srcFloats = reinterpret_cast<float*>(hostSrc.data() + kSrcOff);
    for (size_t i = 0; i < kNElts; i++) {
      srcFloats[i] = static_cast<float>(i) + 0.5f;
    }
  }
  ASSERT_MPI_EQ(hipSuccess, hipMemcpy(dSrc, hostSrc.data(), kBufBytes, hipMemcpyHostToDevice));
  ASSERT_MPI_EQ(hipSuccess, hipMemcpy(dDst, hostDst.data(), kBufBytes, hipMemcpyHostToDevice));

  // Sync so neither rank launches its kernel before setup is done globally.
  MPI_Barrier(MPI_COMM_WORLD);

  // Producer issues both the float-array put and the inline uint32 putValue
  // from a single kernel; consumer waitSignal(2) drains both. Two posts
  // each bump kSigIdx by 1 via SignalInc, so the final value is 2.
  if (rank == 0) {
    ncclSymPtr<float>    srcSym(srcWin, kSrcOff);
    ncclSymPtr<float>    dstSym(dstWin, kDstOff);
    ncclSymPtr<uint32_t> valDstSym(dstWin, kValOff);
    symPtrProducerKernel<<<kGinKernelBlocks, kGinKernelThreads, 0, stream>>>(
        dstSym, srcSym, kNElts,
        valDstSym, kInlineValue,
        kSigIdx, kPeer, devComm);
  } else {
    symPtrConsumerKernel<<<kGinKernelBlocks, kGinKernelThreads, 0, stream>>>(
        kSigIdx, /*expectedSignalValue=*/2, devComm);
  }
  ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(stream));

  MPI_Barrier(MPI_COMM_WORLD);

  // Receiver-side verification.
  if (rank == 1) {
    std::vector<uint8_t> hostResult(kBufBytes, 0);
    ASSERT_EQ(hipSuccess,
              hipMemcpy(hostResult.data(), dDst, kBufBytes, hipMemcpyDeviceToHost));

    // 1) The float array landed at dstOff and matches rank 0's source.
    const float* gotFloats = reinterpret_cast<const float*>(hostResult.data() + kDstOff);
    for (size_t i = 0; i < kNElts; i++) {
      const float expected = static_cast<float>(i) + 0.5f;
      ASSERT_EQ(expected, gotFloats[i])
          << "float[" << i << "] mismatch at dstOff via symPtr put";
    }
    // 2) The 4-byte uint32 inline value landed at valOff. These bytes came
    //    from the inline GFD slot (putValue<uint32_t>), not from any source
    //    MR -- the symPtr shim only carried the destination offset.
    uint32_t gotInline = 0;
    std::memcpy(&gotInline, hostResult.data() + kValOff, sizeof(gotInline));
    ASSERT_EQ(kInlineValue, gotInline)
        << "inline uint32 mismatch at valOff (symPtr putValue path)";
    // 3) Nothing was written outside the two destination regions.
    for (size_t i = 0; i < kDstOff; i++) {
      ASSERT_EQ(0u, hostResult[i])
          << "byte " << i << " before float-dst region was unexpectedly written";
    }
    for (size_t i = kDstOff + kNElts * sizeof(float); i < kValOff; i++) {
      ASSERT_EQ(0u, hostResult[i])
          << "byte " << i << " between float-dst and val-dst was unexpectedly written";
    }
    for (size_t i = kValOff + sizeof(uint32_t); i < kBufBytes; i++) {
      ASSERT_EQ(0u, hostResult[i])
          << "byte " << i << " after val-dst region was unexpectedly written";
    }
  }
}

// Reference single-node alltoall: every rank puts its slice for every peer
// into that peer's recvbuf via gin.put + SignalInc, then waits on its own
// signal cell for nRanks increments. Mirrors ginAlltoAllBody (device impl 3) in
// rccl-tests/src/alltoall.cu, minus its trailing release sync, so a regression
// in put + signal + barrier + flush composed under load surfaces here.
// Body shared by the two reference kernels below. bar is whichever session the
// caller built, so the identical put + signal + flush composition runs under
// both the generic barrier and the dedicated world-team GIN barrier.
template <typename BarT>
__device__ void alltoallPureBody(
    ncclGin& gin, BarT& bar, unsigned int signalIndex, uint64_t signalValue,
    ncclWindow_t sendwin, size_t sendoffset,
    ncclWindow_t recvwin, size_t recvoffset,
    size_t count, struct ncclDevComm devComm) {
  // Cross-rank sync ensures every rank's sendbuf is registered before any
  // peer reads from it via gin.put below.
  bar.sync(ncclCoopCta(), cuda::memory_order_acquire, ncclGinFenceLevel::Relaxed);

  int tid = threadIdx.x + blockIdx.x * blockDim.x;
  int nthreads = blockDim.x * gridDim.x;

  // Each rank writes its per-peer slice into the destination's recvbuf
  // slot (offset = my rank * size). All puts bump signalIndex by 1 on the
  // destination, so the destination's signal cell receives nRanks
  // increments (one per source rank including self).
  const size_t size = count * sizeof(float);
  for (int r = tid; r < devComm.nRanks; r += nthreads) {
    gin.put(ncclTeamWorld(devComm), r,
        recvwin, recvoffset + devComm.rank * size,
        sendwin, sendoffset + r * size,
        size, ncclGin_SignalInc{signalIndex});
  }

  int receivingCta = (devComm.rank % nthreads) / blockDim.x;
  if (blockIdx.x == receivingCta)
    gin.waitSignal(ncclCoopCta(), signalIndex, signalValue + devComm.nRanks);
  gin.flush(ncclCoopCta());
}

// Generic session, provisioned from reqs.barrierCount. This is the rccl-tests
// composition.
__global__ void alltoallPureKernel(
    ncclWindow_t sendwin, size_t sendoffset,
    ncclWindow_t recvwin, size_t recvoffset,
    size_t count, struct ncclDevComm devComm) {
  unsigned int signalIndex = blockIdx.x;
  ncclGin gin{devComm, /*ginContext=*/0};
  // Capture current signal cell so a count-sweep that reuses the same
  // kernel/devComm doesn't conflate increments from past iterations.
  uint64_t signalValue = gin.readSignal(signalIndex);

  ncclBarrierSession<ncclCoopCta> bar{
      ncclCoopCta(), ncclTeamTagWorld(), gin, blockIdx.x};
  alltoallPureBody(gin, bar, signalIndex, signalValue,
      sendwin, sendoffset, recvwin, recvoffset, count, devComm);
}

// Same collective on the dedicated world GIN pool, provisioned from
// reqs.worldGinBarrierCount. This is the composition in
// examples/06_device_api/02_alltoall_gin/c/main.cu.
__global__ void alltoallWorldGinKernel(
    ncclWindow_t sendwin, size_t sendoffset,
    ncclWindow_t recvwin, size_t recvoffset,
    size_t count, struct ncclDevComm devComm) {
  unsigned int signalIndex = blockIdx.x;
  ncclGin gin{devComm, /*ginContext=*/0};
  uint64_t signalValue = gin.readSignal(signalIndex);

  ncclGinBarrierSession<ncclCoopCta> bar{
      ncclCoopCta(), gin, ncclTeamTagWorld{}, blockIdx.x};
  alltoallPureBody(gin, bar, signalIndex, signalValue,
      sendwin, sendoffset, recvwin, recvoffset, count, devComm);
}

// One CTA keeps barrier index 0 the only index in play; 512 threads is the
// rccl-tests production launch shape.
constexpr int kAlltoallRefCTAs    = 1;
constexpr int kAlltoallRefThreads = 512;

// Count sweep shared by the two alltoall reference tests: 1 (alignment/tail
// edges), 1024 (medium), 65536 (saturating). Only reqs and the kernel differ
// between them, so each caller supplies those. launch receives the registered
// windows, the current count and the devComm. Asserts, so callers wrap this in
// ASSERT_NO_FATAL_FAILURE.
template <typename LaunchT>
void runAlltoallReferenceSweep(ncclComm_t comm, hipStream_t stream, int rank, int nRanks,
                               const ncclDevCommRequirements& reqs, LaunchT&& launch) {
  const std::vector<size_t> counts = {1, 1024, size_t{1} << 16};

  // Register windows ONCE (largest count) and reuse, BEFORE ncclDevCommCreate
  // activates GIN: some backends resolve a buffer's address at registration,
  // which only succeeds pre-activation.
  const size_t maxBytes = counts.back() * static_cast<size_t>(nRanks) * sizeof(float);

  void* dSend = nullptr;
  void* dRecv = nullptr;
  ASSERT_MPI_EQ(ncclSuccess, ncclMemAlloc(&dSend, maxBytes));
  ASSERT_MPI_EQ(ncclSuccess, ncclMemAlloc(&dRecv, maxBytes));
  auto memCleanup = makeScopeGuard([&]() {
    if (dSend) (void)ncclMemFree(dSend);
    if (dRecv) (void)ncclMemFree(dRecv);
  });

  ncclWindow_t sendWin = nullptr, recvWin = nullptr;
  ASSERT_MPI_EQ(ncclSuccess,
      ncclCommWindowRegister(comm, dSend, maxBytes, &sendWin, NCCL_WIN_COLL_SYMMETRIC));
  ASSERT_MPI_EQ(ncclSuccess,
      ncclCommWindowRegister(comm, dRecv, maxBytes, &recvWin, NCCL_WIN_COLL_SYMMETRIC));
  auto winCleanup = makeScopeGuard([&]() {
    if (sendWin) (void)ncclCommWindowDeregister(comm, sendWin);
    if (recvWin) (void)ncclCommWindowDeregister(comm, recvWin);
  });

  ncclDevComm devComm{};
  ASSERT_MPI_EQ(ncclSuccess, ncclDevCommCreate(comm, &reqs, &devComm));
  auto devCommCleanup = makeScopeGuard([&]() {
    (void)ncclDevCommDestroy(comm, &devComm);
  });

  for (size_t count : counts) {
    SCOPED_TRACE(::testing::Message() << "count=" << count);

    const size_t totalElements = count * static_cast<size_t>(nRanks);
    const size_t sizeBytes     = totalElements * sizeof(float);

    // Per-source/per-dest pattern: every byte of every slice has a unique
    // expected value, so a misrouted slice surfaces as a mismatch.
    std::vector<float> hostSend(totalElements, 0.0f);
    std::vector<float> hostRecv(totalElements, 0.0f);
    for (int dst = 0; dst < nRanks; dst++) {
      for (size_t i = 0; i < count; i++) {
        hostSend[static_cast<size_t>(dst) * count + i] =
            static_cast<float>(rank * 1000 + dst * 100 + static_cast<int>(i));
      }
    }
    ASSERT_MPI_EQ(hipSuccess,
        hipMemcpy(dSend, hostSend.data(), sizeBytes, hipMemcpyHostToDevice));
    ASSERT_MPI_EQ(hipSuccess,
        hipMemcpy(dRecv, hostRecv.data(), sizeBytes, hipMemcpyHostToDevice));

    MPI_Barrier(MPI_COMM_WORLD);

    launch(sendWin, recvWin, count, devComm);
    ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(stream));

    MPI_Barrier(MPI_COMM_WORLD);

    // recvbuf[src*count + i] on rank R should equal src*1000 + R*100 + i.
    ASSERT_EQ(hipSuccess,
        hipMemcpy(hostRecv.data(), dRecv, sizeBytes, hipMemcpyDeviceToHost));
    for (int src = 0; src < nRanks; src++) {
      for (size_t i = 0; i < count; i++) {
        const float expected =
            static_cast<float>(src * 1000 + rank * 100 + static_cast<int>(i));
        const float got = hostRecv[static_cast<size_t>(src) * count + i];
        ASSERT_EQ(expected, got)
            << "rank=" << rank << " src=" << src << " i=" << i;
      }
    }
  }
}

// Single-node 2-8 ranks. Bit-for-bit verifies the deterministic
// sendbuf[i] = rank*1000 + dst*100 + i pattern landed on the right peer slot.
// The 1<<16 case (256 KiB / direction / peer) saturates ring credit to
// exercise the postGfd credit-wait path.
TEST_F(GinMPIDeviceTests, Alltoall_PureReference) {
  if (auto reason = ginProxyTestSkipReason(); !reason.empty())
    GTEST_SKIP() << reason;

  if (!validateTestPrerequisites(/*min_processes=*/2, /*max_processes=*/8))
    GTEST_SKIP() << "Requires 2-8 ranks";

  ASSERT_EQ(ncclSuccess, createTestCommunicator());
  SKIP_IF_GIN_UNSUPPORTED();
  ncclComm_t  comm   = getActiveCommunicator();
  hipStream_t stream = getActiveStream();

  int rank = -1, nRanks = -1;
  ncclCommUserRank(comm, &rank);
  ncclCommCount(comm, &nRanks);
  ASSERT_GE(nRanks, 2);
  ASSERT_LE(nRanks, 8);

  // ncclBarrierSession(ncclTeamTagWorld) draws on the three hybrid pools, all
  // sized by reqs.barrierCount rather than lsa/railGinBarrierCount, so leaving
  // it 0 hangs the GIN arm. ginSignalCount=1 covers the kernel's signalIndex=0.
  ncclDevCommRequirements reqs = defaultGinReqs();
  reqs.barrierCount   = 1;
  reqs.ginSignalCount = 1;

  ASSERT_NO_FATAL_FAILURE(runAlltoallReferenceSweep(comm, stream, rank, nRanks, reqs,
      [&](ncclWindow_t sendWin, ncclWindow_t recvWin, size_t count, ncclDevComm& devComm) {
        alltoallPureKernel<<<kAlltoallRefCTAs, kAlltoallRefThreads, 0, stream>>>(
            sendWin, /*sendoffset=*/0,
            recvWin, /*recvoffset=*/0,
            count, devComm);
      }));
}

// Same collective and same verification as Alltoall_PureReference, on the
// dedicated world GIN barrier pool instead of the generic one. Keeps the
// ncclTeamTagWorld constructor and worldGinBarrierCount covered, which the
// generic session never touches.
TEST_F(GinMPIDeviceTests, Alltoall_WorldGinBarrierReference) {
  if (auto reason = ginProxyTestSkipReason(); !reason.empty())
    GTEST_SKIP() << reason;

  if (!validateTestPrerequisites(/*min_processes=*/2, /*max_processes=*/8))
    GTEST_SKIP() << "Requires 2-8 ranks";

  ASSERT_EQ(ncclSuccess, createTestCommunicator());
  SKIP_IF_GIN_UNSUPPORTED();
  ncclComm_t  comm   = getActiveCommunicator();
  hipStream_t stream = getActiveStream();

  int rank = -1, nRanks = -1;
  ncclCommUserRank(comm, &rank);
  ncclCommCount(comm, &nRanks);
  ASSERT_GE(nRanks, 2);
  ASSERT_LE(nRanks, 8);

  // worldGinBarrierCount allocates the world pool that the ncclTeamTagWorld
  // constructor binds to, so no manual barrier requirement is needed.
  ncclDevCommRequirements reqs = defaultGinReqs();
  reqs.worldGinBarrierCount = 1;
  reqs.ginSignalCount       = 1;

  ASSERT_NO_FATAL_FAILURE(runAlltoallReferenceSweep(comm, stream, rank, nRanks, reqs,
      [&](ncclWindow_t sendWin, ncclWindow_t recvWin, size_t count, ncclDevComm& devComm) {
        alltoallWorldGinKernel<<<kAlltoallRefCTAs, kAlltoallRefThreads, 0, stream>>>(
            sendWin, /*sendoffset=*/0,
            recvWin, /*recvoffset=*/0,
            count, devComm);
      }));
}

// Hybrid alltoall: LSA stores for intra-node peers + gin.put for cross-node
// peers, bracketed by entry/exit barriers. Ported from
// examples/06_device_api/03_gin_alltoall_hybrid/main.cu (HybridAlltoAllKernel).
// On single-node nNodes==1 so world.nRanks==lsa.nRanks; numRemotePeers==0
// and the gin.put loops are no-ops -- this run primarily exercises the
// LSA-store path + entry/exit barrier composition. The cross-node arm is
// covered by Alltoall_CrossNode per the plan.
__global__ void alltoallHybridKernel(
    ncclWindow_t sendwin, size_t sendoffset,
    ncclWindow_t recvwin, size_t recvoffset,
    size_t count, struct ncclDevComm devComm) {
  constexpr int ginContext = 0;
  constexpr unsigned int signalIndex = 0;
  ncclGin gin{devComm, ginContext};
  uint64_t signalValue = gin.readSignal(signalIndex);

  // ncclBarrierSession (not the gin-only variant) routes through both LSA
  // and rail-team GIN under ncclTeamTagWorld(). Single-node degenerates to
  // an LSA-team barrier; multi-node crosses rails.
  ncclBarrierSession<ncclCoopCta> bar{
      ncclCoopCta(), ncclTeamTagWorld(), gin, blockIdx.x};
  bar.sync(ncclCoopCta(), cuda::memory_order_relaxed, ncclGinFenceLevel::Relaxed);

  int tid = threadIdx.x + blockIdx.x * blockDim.x;
  int nthreads = blockDim.x * gridDim.x;

  ncclTeam world = ncclTeamWorld(devComm);
  ncclTeam lsa   = ncclTeamLsa(devComm);
  const int startLsa = world.rank - lsa.rank;
  const int lsaSize  = lsa.nRanks;

  // Cross-node peers: covers everything outside this node's LSA team
  // (no-op on single-node).
  const size_t size = count * sizeof(float);
  for (int r = tid; r < startLsa; r += nthreads) {
    gin.put(world, r,
        recvwin, recvoffset + world.rank * size,
        sendwin, sendoffset + r * size,
        size, ncclGin_SignalInc{signalIndex});
  }
  for (int r = startLsa + lsaSize + tid; r < world.nRanks; r += nthreads) {
    gin.put(world, r,
        recvwin, recvoffset + world.rank * size,
        sendwin, sendoffset + r * size,
        size, ncclGin_SignalInc{signalIndex});
  }

  // Intra-node peers: write each LSA peer's slot in their recv buffer
  // directly. ncclGetLocalPointer resolves our own sendbuf;
  // ncclGetLsaPointer resolves an LSA peer's recvbuf into our address space.
  float* sendLocal = (float*)ncclGetLocalPointer(sendwin, sendoffset);
  for (size_t offset = tid; offset < count; offset += nthreads) {
    for (int lp = 0; lp < lsa.nRanks; lp++) {
      int wr = startLsa + lp;
      float* recvPtr = (float*)ncclGetLsaPointer(recvwin, recvoffset, lp);
      recvPtr[world.rank * count + offset] = sendLocal[wr * count + offset];
    }
  }

  // Only wait for remote peers' increments; LSA peers don't bump the
  // signal cell. On single-node this returns immediately (delta=0).
  int numRemotePeers = world.nRanks - lsa.nRanks;
  gin.waitSignal(ncclCoopCta(), signalIndex, signalValue + numRemotePeers);
  gin.flush(ncclCoopCta());

  // Final barrier: every rank's LSA stores into peer recvbufs are issued
  // and the local writes from peers are visible before any rank consumes
  // its recvbuf.
  bar.sync(ncclCoopCta(), cuda::memory_order_release, ncclGinFenceLevel::Relaxed);
}

// Same shape and verification as Alltoall_PureReference but exercises the
// LSA-store path and the dual-pool barrier. On single-node the gin.put arm
// is a no-op; the test still validates LSA + rail-team-GIN barrier
// composition + readSignal/waitSignal plumbing with delta=0.
TEST_F(GinMPIDeviceTests, AlltoallHybrid_Reference) {
  if (auto reason = ginProxyTestSkipReason(); !reason.empty())
    GTEST_SKIP() << reason;

  if (!validateTestPrerequisites(/*min_processes=*/2, /*max_processes=*/8))
    GTEST_SKIP() << "Requires 2-8 ranks";

  // Debug HIP compiles of ncclBarrierSession+ncclGin spill ~44 KiB private per
  // thread. Launch then aborts with HSA OUT_OF_RESOURCES and mpirun hangs
  // until the 600s suite timeout. Skip before any launch.
  hipFuncAttributes kattr{};
  int skipSpill = (hipFuncGetAttributes(&kattr, reinterpret_cast<const void*>(alltoallHybridKernel)) !=
                       hipSuccess ||
                   kattr.localSizeBytes > 8192)
                      ? 1
                      : 0;
  MPI_Allreduce(MPI_IN_PLACE, &skipSpill, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
  if (skipSpill) {
    GTEST_SKIP() << "alltoallHybridKernel private spill " << kattr.localSizeBytes
                 << " B/thread exceeds launch budget in this build";
  }

  ASSERT_EQ(ncclSuccess, createTestCommunicator());
  SKIP_IF_GIN_UNSUPPORTED();
  ncclComm_t  comm   = getActiveCommunicator();
  hipStream_t stream = getActiveStream();

  int rank = -1, nRanks = -1;
  ncclCommUserRank(comm, &rank);
  ncclCommCount(comm, &nRanks);
  ASSERT_GE(nRanks, 2);
  ASSERT_LE(nRanks, 8);

  // The world-team ncclBarrierSession sizes its hybrid LSA+rail-GIN barriers from
  // reqs.barrierCount (not lsa/railGinBarrierCount); 0 hangs the rail arm.
  // ginSignalCount=1 covers the cross-node signal cell and triggers GIN activation.
  ncclDevCommRequirements reqs = defaultGinReqs();
  reqs.barrierCount        = 1;
  reqs.ginSignalCount      = 1;

  const std::vector<size_t> counts = {1, 1024, size_t{1} << 16};
  // Debug device builds of this kernel spill ~40 KiB private per thread. A
  // 512-thread CTA then fails HSA allocation (OUT_OF_RESOURCES) and hangs the
  // remainder of GinMPIDeviceTests.* past the 600s suite timeout.
  constexpr int kCTAs          = kGinKernelBlocks;
  constexpr int kThreadsPerCTA = kGinKernelThreads;

  // Register windows ONCE (largest count) and reuse, BEFORE ncclDevCommCreate
  // activates GIN: some backends resolve a buffer's address at registration,
  // which only succeeds pre-activation.
  const size_t maxBytes = counts.back() * static_cast<size_t>(nRanks) * sizeof(float);

  void* dSend = nullptr;
  void* dRecv = nullptr;
  ASSERT_MPI_EQ(ncclSuccess, ncclMemAlloc(&dSend, maxBytes));
  ASSERT_MPI_EQ(ncclSuccess, ncclMemAlloc(&dRecv, maxBytes));
  auto memCleanup = makeScopeGuard([&]() {
    if (dSend) (void)ncclMemFree(dSend);
    if (dRecv) (void)ncclMemFree(dRecv);
  });

  ncclWindow_t sendWin = nullptr, recvWin = nullptr;
  ASSERT_MPI_EQ(ncclSuccess,
      ncclCommWindowRegister(comm, dSend, maxBytes, &sendWin, NCCL_WIN_COLL_SYMMETRIC));
  ASSERT_MPI_EQ(ncclSuccess,
      ncclCommWindowRegister(comm, dRecv, maxBytes, &recvWin, NCCL_WIN_COLL_SYMMETRIC));
  auto winCleanup = makeScopeGuard([&]() {
    if (sendWin) (void)ncclCommWindowDeregister(comm, sendWin);
    if (recvWin) (void)ncclCommWindowDeregister(comm, recvWin);
  });

  ncclDevComm devComm{};
  ASSERT_MPI_EQ(ncclSuccess, ncclDevCommCreate(comm, &reqs, &devComm));
  auto devCommCleanup = makeScopeGuard([&]() {
    (void)ncclDevCommDestroy(comm, &devComm);
  });

  for (size_t count : counts) {
    SCOPED_TRACE(::testing::Message() << "count=" << count);

    const size_t totalElements = count * static_cast<size_t>(nRanks);
    const size_t sizeBytes     = totalElements * sizeof(float);

    // Same deterministic pattern as Alltoall_PureReference.
    std::vector<float> hostSend(totalElements, 0.0f);
    std::vector<float> hostRecv(totalElements, 0.0f);
    for (int dst = 0; dst < nRanks; dst++) {
      for (size_t i = 0; i < count; i++) {
        hostSend[static_cast<size_t>(dst) * count + i] =
            static_cast<float>(rank * 1000 + dst * 100 + static_cast<int>(i));
      }
    }
    ASSERT_MPI_EQ(hipSuccess,
        hipMemcpy(dSend, hostSend.data(), sizeBytes, hipMemcpyHostToDevice));
    ASSERT_MPI_EQ(hipSuccess,
        hipMemcpy(dRecv, hostRecv.data(), sizeBytes, hipMemcpyHostToDevice));

    MPI_Barrier(MPI_COMM_WORLD);

    alltoallHybridKernel<<<kCTAs, kThreadsPerCTA, 0, stream>>>(
        sendWin, /*sendoffset=*/0,
        recvWin, /*recvoffset=*/0,
        count, devComm);
    ASSERT_MPI_EQ(hipSuccess, syncStreamWithinTimeout(stream, /*seconds=*/30));

    MPI_Barrier(MPI_COMM_WORLD);

    ASSERT_EQ(hipSuccess,
        hipMemcpy(hostRecv.data(), dRecv, sizeBytes, hipMemcpyDeviceToHost));
    for (int src = 0; src < nRanks; src++) {
      for (size_t i = 0; i < count; i++) {
        const float expected =
            static_cast<float>(src * 1000 + rank * 100 + static_cast<int>(i));
        const float got = hostRecv[static_cast<size_t>(src) * count + i];
        ASSERT_EQ(expected, got)
            << "rank=" << rank << " src=" << src << " i=" << i;
      }
    }
  }
}

// A 2.29.7-versioned request for indexed GIN resources is rejected because
// those device layouts are not compatible with the 2.30 GIN layout. This is
// intentionally narrower than claiming every possible legacy pure-put binary
// is detected by the compatibility filter.
TEST_F(GinMPIDeviceTests, DevComm_LegacyGinSignalRequestRejected) {
  if (auto reason = ginProxyTestSkipReason(); !reason.empty())
    GTEST_SKIP() << reason;
  if (!validateTestPrerequisites(/*min_processes=*/2, /*max_processes=*/2))
    GTEST_SKIP() << "Requires exactly 2 ranks";

  ASSERT_EQ(ncclSuccess, createTestCommunicator());
  SKIP_IF_GIN_UNSUPPORTED();
  ncclComm_t comm = getActiveCommunicator();

  // GIN device code compiled against 2.29.7 is ABI-incompatible with 2.30.
  ncclDevCommRequirements legacyReqs = defaultGinReqs();
  legacyReqs.version = NCCL_VERSION(2, 29, 7);
  legacyReqs.ginSignalCount = 1;
  ncclDevComm legacyDevComm{};
  ncclResult_t result = ncclDevCommCreate(comm, &legacyReqs, &legacyDevComm);
  if (result == ncclSuccess) {
    (void)ncclDevCommDestroy(comm, &legacyDevComm);
  }
  ASSERT_MPI_EQ(ncclInvalidUsage, result);
}

// A compatible 2.30 request carries its requested ABI version into the returned
// device communicator, rather than the runtime stamping its own version on it.
TEST_F(GinMPIDeviceTests, DevComm_ReturnsRequestedVersion) {
  if (auto reason = ginProxyTestSkipReason(); !reason.empty())
    GTEST_SKIP() << reason;
  if (auto reason = cuMemReason(); !reason.empty())
    GTEST_SKIP() << reason;
  if (!validateTestPrerequisites(/*min_processes=*/2, /*max_processes=*/2))
    GTEST_SKIP() << "Requires exactly 2 ranks";

  ASSERT_EQ(ncclSuccess, createTestCommunicator());
  ncclComm_t comm = getActiveCommunicator();

  // Anything below 2.30.3 maps to GIN proxy backend version 0
  // (proxyBackendMinVersions), which ncclGinProxyGpuCtx_init does not
  // implement, so ncclDevCommCreate fails.
  ncclDevCommRequirements reqs = NCCL_DEV_COMM_REQUIREMENTS_INITIALIZER;
  reqs.version = NCCL_VERSION(2, 31, 0);  ncclDevComm devComm{};
  ncclResult_t created = ncclDevCommCreate(comm, &reqs, &devComm);
  if (created == ncclInvalidUsage)
    GTEST_SKIP() << "ncclDevCommCreate rejected (symmetric/GIN not available on this comm)";
  ASSERT_MPI_EQ(ncclSuccess, created);
  auto devCommCleanup = makeScopeGuard([&]() {
    (void)ncclDevCommDestroy(comm, &devComm);
  });
  ASSERT_MPI_EQ(reqs.version, devComm.version);
}

// Backend-independent ownership check retained for both proxy and rocSHMEM-GDA
// runs. The proxy-only test below adds functional queue/signal/counter coverage.
TEST_F(GinMPIDeviceTests, DevComm_PerInstanceGinHandlesAreDistinct) {
  if (auto reason = ginProxyTestSkipReason(); !reason.empty())
    GTEST_SKIP() << reason;
  if (!validateTestPrerequisites(/*min_processes=*/2, /*max_processes=*/2))
    GTEST_SKIP() << "Requires exactly 2 ranks";

  ASSERT_EQ(ncclSuccess, createTestCommunicator());
  SKIP_IF_GIN_UNSUPPORTED();
  ncclComm_t comm = getActiveCommunicator();
  ncclDevCommRequirements reqs = defaultGinReqs();
  reqs.ginContextCount = 1;
  reqs.ginSignalCount = 1;

  ncclDevComm first{};
  ASSERT_MPI_EQ(ncclSuccess, ncclDevCommCreate(comm, &reqs, &first));
  bool firstLive = true;
  auto firstCleanup = makeScopeGuard([&]() {
    if (firstLive) (void)ncclDevCommDestroy(comm, &first);
  });

  ncclDevComm second{};
  ASSERT_MPI_EQ(ncclSuccess, ncclDevCommCreate(comm, &reqs, &second));
  bool secondLive = true;
  auto secondCleanup = makeScopeGuard([&]() {
    if (secondLive) (void)ncclDevCommDestroy(comm, &second);
  });

  ASSERT_MPI_GT(first.ginConnectionCount, 0);
  ASSERT_MPI_EQ(first.ginConnectionCount, second.ginConnectionCount);
  bool locallyDistinct = true;
  for (int connection = 0; connection < first.ginConnectionCount; ++connection) {
    locallyDistinct =
        locallyDistinct &&
        first.ginHandles[connection] != second.ginHandles[connection];
  }
  int allDistinct = locallyDistinct ? 1 : 0;
  MPI_Allreduce(MPI_IN_PLACE, &allDistinct, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
  if (allDistinct == 0) secondLive = false;
  ASSERT_MPI_TRUE(allDistinct == 1);
}

__global__ void perDevCommIsolationProducerKernel(
    ncclWindow_t srcWin, ncclWindow_t dstWin, size_t offset, size_t bytes,
    uint64_t expectedEpoch, uint64_t timeoutCycles, int* completed,
    struct ncclDevComm devComm) {
  ncclGin gin{devComm, /*ginContext=*/0};
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    gin.put(ncclTeamWorld(devComm), /*peer=*/1,
            dstWin, offset, srcWin, offset, bytes,
            ncclGin_SignalInc{/*signal=*/0},
            ncclGin_CounterInc{/*counter=*/0});
    uint64_t start = clock64();
    while (gin.readCounter(/*counter=*/0) < expectedEpoch &&
           clock64() - start < timeoutCycles) {
    }
    *completed = gin.readCounter(/*counter=*/0) >= expectedEpoch ? 1 : 0;
  }
}

__global__ void perDevCommIsolationConsumerKernel(
    uint64_t expectedEpoch, uint64_t timeoutCycles, int* completed,
    struct ncclDevComm devComm) {
  ncclGin gin{devComm, /*ginContext=*/0};
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    uint64_t start = clock64();
    while (gin.readSignal(/*signal=*/0) < expectedEpoch &&
           clock64() - start < timeoutCycles) {
    }
    *completed = gin.readSignal(/*signal=*/0) >= expectedEpoch ? 1 : 0;
  }
}

__global__ void readPerDevCommStateKernel(
    uint64_t* state, struct ncclDevComm devComm) {
  ncclGin gin{devComm, /*ginContext=*/0};
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    state[0] = gin.readSignal(/*signal=*/0);
    state[1] = gin.readCounter(/*counter=*/0);
  }
}

hipError_t runPerDevCommIsolationPhase(
    int rank, ncclWindow_t srcWin, ncclWindow_t dstWin,
    size_t offset, size_t bytes, uint64_t expectedEpoch,
    ncclDevComm devComm, hipStream_t stream, int* dCompleted,
    bool* completed) {
  constexpr uint64_t kTimeoutCycles = 5000000000ULL;
  MPI_Barrier(MPI_COMM_WORLD);
  if (rank == 0) {
    perDevCommIsolationProducerKernel<<<kGinSingleThreadBlocks,
                                        kGinSingleThreadThreads, 0, stream>>>(
        srcWin, dstWin, offset, bytes, expectedEpoch, kTimeoutCycles,
        dCompleted, devComm);
  } else {
    perDevCommIsolationConsumerKernel<<<kGinSingleThreadBlocks,
                                        kGinSingleThreadThreads, 0, stream>>>(
        expectedEpoch, kTimeoutCycles, dCompleted, devComm);
  }
  hipError_t result = hipStreamSynchronize(stream);
  int hCompleted = 0;
  if (result == hipSuccess) {
    result = hipMemcpy(&hCompleted, dCompleted, sizeof(int), hipMemcpyDeviceToHost);
  }
  if (completed) *completed = hCompleted == 1;
  MPI_Barrier(MPI_COMM_WORLD);
  return result;
}

hipError_t readPerDevCommState(
    ncclDevComm devComm, hipStream_t stream, uint64_t state[2]) {
  uint64_t* dState = nullptr;
  hipError_t result = hipMalloc(&dState, 2 * sizeof(uint64_t));
  if (result != hipSuccess) return result;
  result = hipMemsetAsync(dState, 0, 2 * sizeof(uint64_t), stream);
  if (result == hipSuccess) {
    readPerDevCommStateKernel<<<kGinSingleThreadBlocks, kGinSingleThreadThreads, 0,
                                stream>>>(dState, devComm);
    result = hipStreamSynchronize(stream);
  }
  if (result == hipSuccess) {
    result = hipMemcpy(state, dState, 2 * sizeof(uint64_t), hipMemcpyDeviceToHost);
  }
  (void)hipFree(dState);
  return result;
}

// Exercise two device communicators backed by one host communicator, prove
// their signal/counter epochs are independent, destroy the first out of LIFO
// order, and then prove the second context and queue remain usable.
TEST_F(GinMPIDeviceTests, DevComm_PerInstanceGinResourcesRemainUsable) {
  if (auto reason = ginProxyTestSkipReason(); !reason.empty())
    GTEST_SKIP() << reason;
  if (requestedGinType() != 2)
    GTEST_SKIP() << "Functional resource-isolation oracle requires GIN_IB_PROXY";
  if (!validateTestPrerequisites(/*min_processes=*/2, /*max_processes=*/2))
    GTEST_SKIP() << "Requires exactly 2 ranks";

  ASSERT_EQ(ncclSuccess, createTestCommunicator());
  SKIP_IF_GIN_UNSUPPORTED();
  ncclComm_t comm = getActiveCommunicator();
  hipStream_t stream = getActiveStream();
  int rank = -1;
  ncclCommUserRank(comm, &rank);

  constexpr size_t kSlotBytes = 64;
  constexpr int kSlots = 3;
  constexpr size_t kBufferBytes = kSlots * kSlotBytes;
  void* dSrc = nullptr;
  void* dDst = nullptr;
  ASSERT_MPI_EQ(ncclSuccess, ncclMemAlloc(&dSrc, kBufferBytes));
  auto memCleanup = makeScopeGuard([&]() {
    if (dSrc) (void)ncclMemFree(dSrc);
    if (dDst) (void)ncclMemFree(dDst);
  });
  ASSERT_MPI_EQ(ncclSuccess, ncclMemAlloc(&dDst, kBufferBytes));

  ncclWindow_t srcWin = nullptr, dstWin = nullptr;
  ASSERT_MPI_EQ(ncclSuccess,
                ncclCommWindowRegister(comm, dSrc, kBufferBytes, &srcWin,
                                       NCCL_WIN_COLL_SYMMETRIC));
  auto winCleanup = makeScopeGuard([&]() {
    if (srcWin) (void)ncclCommWindowDeregister(comm, srcWin);
    if (dstWin) (void)ncclCommWindowDeregister(comm, dstWin);
  });
  ASSERT_MPI_EQ(ncclSuccess,
                ncclCommWindowRegister(comm, dDst, kBufferBytes, &dstWin,
                                       NCCL_WIN_COLL_SYMMETRIC));

  std::vector<uint8_t> hostSrc(kBufferBytes, 0);
  std::vector<uint8_t> hostDst(kBufferBytes, 0);
  for (int slot = 0; slot < kSlots; ++slot) {
    for (size_t i = 0; i < kSlotBytes; ++i) {
      hostSrc[slot * kSlotBytes + i] =
          static_cast<uint8_t>(0x20 + slot * 0x20 + (i & 0x1f));
    }
  }
  ASSERT_MPI_EQ(hipSuccess,
                hipMemcpy(dSrc, hostSrc.data(), kBufferBytes, hipMemcpyHostToDevice));
  ASSERT_MPI_EQ(hipSuccess,
                hipMemcpy(dDst, hostDst.data(), kBufferBytes, hipMemcpyHostToDevice));

  ncclDevCommRequirements reqs = defaultGinReqs();
  reqs.ginContextCount = 1;
  reqs.ginSignalCount = 1;
  reqs.ginCounterCount = 1;

  ncclDevComm first{};
  ASSERT_MPI_EQ(ncclSuccess, ncclDevCommCreate(comm, &reqs, &first));
  bool firstLive = true;
  auto firstCleanup = makeScopeGuard([&]() {
    if (firstLive) (void)ncclDevCommDestroy(comm, &first);
  });

  ncclDevComm second{};
  ASSERT_MPI_EQ(ncclSuccess, ncclDevCommCreate(comm, &reqs, &second));
  bool secondLive = true;
  auto secondCleanup = makeScopeGuard([&]() {
    if (secondLive) (void)ncclDevCommDestroy(comm, &second);
  });

  ASSERT_MPI_GT(first.ginConnectionCount, 0);
  ASSERT_MPI_EQ(first.ginConnectionCount, second.ginConnectionCount);
  bool handlesDistinct = true;
  for (int connection = 0; connection < first.ginConnectionCount; ++connection) {
    handlesDistinct =
        handlesDistinct &&
        first.ginHandles[connection] != second.ginHandles[connection];
  }
  int minHandlesDistinct = handlesDistinct ? 1 : 0;
  int maxHandlesDistinct = minHandlesDistinct;
  MPI_Allreduce(MPI_IN_PLACE, &minHandlesDistinct, 1, MPI_INT, MPI_MIN,
                MPI_COMM_WORLD);
  MPI_Allreduce(MPI_IN_PLACE, &maxHandlesDistinct, 1, MPI_INT, MPI_MAX,
                MPI_COMM_WORLD);
  // Avoid a second destroy through an intentionally aliased handle in the
  // fail-before mutation; the process may exit with the leaked test context.
  if (minHandlesDistinct == 0) secondLive = false;
  ASSERT_MPI_TRUE(minHandlesDistinct == 1 && maxHandlesDistinct == 1);

  auto stateMatches = [&](ncclDevComm devComm,
                          uint64_t expectedSignal,
                          uint64_t expectedCounter) {
    uint64_t state[2] = {};
    if (readPerDevCommState(devComm, stream, state) != hipSuccess) return false;
    return state[0] == expectedSignal && state[1] == expectedCounter;
  };

  int* dPhaseCompleted = nullptr;
  ASSERT_MPI_EQ(hipSuccess, hipMalloc(&dPhaseCompleted, sizeof(int)));
  auto phaseStatusCleanup = makeScopeGuard([&]() {
    if (dPhaseCompleted) (void)hipFree(dPhaseCompleted);
  });

  ASSERT_MPI_TRUE(stateMatches(first, 0, 0));
  ASSERT_MPI_TRUE(stateMatches(second, 0, 0));

  bool phaseCompleted = false;
  ASSERT_MPI_EQ(hipSuccess, hipMemset(dPhaseCompleted, 0, sizeof(int)));
  ASSERT_MPI_EQ(hipSuccess,
                runPerDevCommIsolationPhase(rank, srcWin, dstWin,
                                            /*offset=*/0, kSlotBytes,
                                            /*expectedEpoch=*/1, first, stream,
                                            dPhaseCompleted,
                                            &phaseCompleted));
  ASSERT_MPI_TRUE(phaseCompleted);
  ASSERT_MPI_TRUE(stateMatches(first, rank == 1 ? 1 : 0, rank == 0 ? 1 : 0));
  ASSERT_MPI_TRUE(stateMatches(second, 0, 0));

  phaseCompleted = false;
  ASSERT_MPI_EQ(hipSuccess, hipMemset(dPhaseCompleted, 0, sizeof(int)));
  ASSERT_MPI_EQ(hipSuccess,
                runPerDevCommIsolationPhase(rank, srcWin, dstWin,
                                            /*offset=*/kSlotBytes, kSlotBytes,
                                            /*expectedEpoch=*/1, second, stream,
                                            dPhaseCompleted,
                                            &phaseCompleted));
  ASSERT_MPI_TRUE(phaseCompleted);
  ASSERT_MPI_TRUE(stateMatches(first, rank == 1 ? 1 : 0, rank == 0 ? 1 : 0));
  ASSERT_MPI_TRUE(stateMatches(second, rank == 1 ? 1 : 0, rank == 0 ? 1 : 0));

  MPI_Barrier(MPI_COMM_WORLD);
  ncclResult_t firstDestroyResult = ncclDevCommDestroy(comm, &first);
  firstLive = false;
  ASSERT_MPI_EQ(ncclSuccess, firstDestroyResult);
  MPI_Barrier(MPI_COMM_WORLD);

  phaseCompleted = false;
  ASSERT_MPI_EQ(hipSuccess, hipMemset(dPhaseCompleted, 0, sizeof(int)));
  ASSERT_MPI_EQ(hipSuccess,
                runPerDevCommIsolationPhase(rank, srcWin, dstWin,
                                            /*offset=*/2 * kSlotBytes, kSlotBytes,
                                            /*expectedEpoch=*/2, second, stream,
                                            dPhaseCompleted,
                                            &phaseCompleted));
  ASSERT_MPI_TRUE(phaseCompleted);
  ASSERT_MPI_TRUE(stateMatches(second, rank == 1 ? 2 : 0, rank == 0 ? 2 : 0));

  bool payloadMatches = true;
  if (rank == 1) {
    std::vector<uint8_t> hostResult(kBufferBytes, 0);
    payloadMatches =
        hipMemcpy(hostResult.data(), dDst, kBufferBytes, hipMemcpyDeviceToHost) ==
            hipSuccess &&
        hostSrc == hostResult;
  }
  ASSERT_MPI_TRUE(payloadMatches);

  MPI_Barrier(MPI_COMM_WORLD);
  ncclResult_t secondDestroyResult = ncclDevCommDestroy(comm, &second);
  secondLive = false;
  ASSERT_MPI_EQ(ncclSuccess, secondDestroyResult);
  MPI_Barrier(MPI_COMM_WORLD);
}

// World-team barrier whose signals come from a caller-built requirement node
// instead of one of the devComm's built-in barrier pools.
__global__ void userGinBarrierKernel(int iters, ncclGinBarrierHandle_t handle,
                                     struct ncclDevComm devComm) {
  ncclGin gin{devComm, /*ginContext=*/0};
  ncclGinBarrierSession<ncclCoopCta> bar{
      ncclCoopCta(), gin, ncclTeamWorld(devComm), handle, /*barrierIndex=*/0};
  for (int i = 0; i < iters; i++) {
    bar.sync(ncclCoopCta(), cuda::memory_order_relaxed, ncclGinFenceLevel::Relaxed);
  }
}

// Caller-built resource requirement nodes keep their GIN signal and counter
// requests when ncclDevCommCreate is deferred to ncclGroupEnd: each node's
// start index is written and the devComm's counts cover it.
TEST_F(GinMPIDeviceTests, DevComm_GroupedCreateKeepsGinRequirements) {
  if (auto reason = ginProxyTestSkipReason(); !reason.empty())
    GTEST_SKIP() << reason;
  if (!validateTestPrerequisites(/*min_processes=*/2, /*max_processes=*/8))
    GTEST_SKIP() << "Requires 2-8 ranks";

  ASSERT_EQ(ncclSuccess, createTestCommunicator());
  SKIP_IF_GIN_UNSUPPORTED();
  ncclComm_t  comm   = getActiveCommunicator();
  hipStream_t stream = getActiveStream();
  ncclTeam_t  world  = ncclTeamWorld(comm);

  // Nonzero top-level counts, so a start index the create never wrote (still 0)
  // fails the range checks below.
  constexpr int kUserSignals = 3;
  constexpr int kUserCounters = 2;
  constexpr int kBarriers = 1;
  constexpr int kNodeCounters = 4;
  constexpr int kIters = 16;

  ncclDevCommRequirements reqs = defaultGinReqs();
  reqs.ginSignalCount = kUserSignals;
  reqs.ginCounterCount = kUserCounters;

  ncclGinBarrierHandle_t barrierHandle{};
  ncclDevResourceRequirements barrierReq{};
  ASSERT_MPI_EQ(ncclSuccess, ncclGinBarrierCreateRequirement(comm, world, kBarriers,
                                                             &barrierHandle, &barrierReq));
  ncclGinCounter_t counterStart = 0;
  ncclDevResourceRequirements counterReq{};
  counterReq.ginCounterCount = kNodeCounters;
  counterReq.outGinCounterStart = &counterStart;
  barrierReq.next = &counterReq;
  reqs.resourceRequirementsList = &barrierReq;

  ncclDevComm devComm{};
  ASSERT_MPI_EQ(ncclSuccess, ncclGroupStart());
  ncclResult_t createResult = ncclDevCommCreate(comm, &reqs, &devComm);
  // The create runs at ncclGroupEnd, from the copy the call took of the nodes.
  barrierReq = {};
  counterReq = {};
  ncclResult_t groupResult = ncclGroupEnd();
  ASSERT_MPI_EQ(ncclSuccess, createResult);
  ASSERT_MPI_EQ(ncclSuccess, groupResult);
  auto devCommCleanup = makeScopeGuard([&]() {
    (void)ncclDevCommDestroy(comm, &devComm);
  });

  // The caller's own ids stay [0, count); each node's range starts after them
  // and lies inside the devComm.
  const int signal0 = static_cast<int>(barrierHandle.signal0);
  const int counter0 = static_cast<int>(counterStart);
  ASSERT_MPI_TRUE(signal0 >= kUserSignals);
  ASSERT_MPI_TRUE(signal0 + kBarriers * world.nRanks <= devComm.ginSignalCount);
  ASSERT_MPI_TRUE(counter0 >= kUserCounters);
  ASSERT_MPI_TRUE(counter0 + kNodeCounters <= devComm.ginCounterCount);

  // All ranks finished setup before any kernel launches.
  MPI_Barrier(MPI_COMM_WORLD);

  // Every rank completing all rounds shows the backend allocated the node's
  // signals.
  userGinBarrierKernel<<<kGinKernelBlocks, kGinKernelThreads, 0, stream>>>(
      kIters, barrierHandle, devComm);
  ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(stream));
  MPI_Barrier(MPI_COMM_WORLD);
}

// ncclAlltoAll dispatches to ncclAllToAllGinSdma when eligible.
TEST_F(GinMPIDeviceTests, Alltoall_SdmaInternal) {
  if (auto reason = ginProxyTestSkipReason(); !reason.empty())
    GTEST_SKIP() << reason;

  if (auto reason = sdmaInternalA2AEnvSkipReason(); !reason.empty())
    GTEST_SKIP() << reason;

  if (!validateTestPrerequisites(/*min_processes=*/2, /*max_processes=*/8))
    GTEST_SKIP() << "Requires 2-8 ranks";

  ASSERT_EQ(ncclSuccess, createTestCommunicator());
  SKIP_IF_GIN_UNSUPPORTED();
  ncclComm_t  comm   = getActiveCommunicator();
  hipStream_t stream = getActiveStream();

  if (auto reason = sdmaInternalA2ACommSkipReason(comm); !reason.empty())
    GTEST_SKIP() << reason;

  int rank = -1, nRanks = -1;
  ncclCommUserRank(comm, &rank);
  ncclCommCount(comm, &nRanks);
  ASSERT_GE(nRanks, 2);
  ASSERT_LE(nRanks, 8);

  // Mirrors the NCCL_GIN_A2A_SDMA_MIN_BYTES default (enforced by the env skip).
  // Below it ncclAllToAllGinSdma runs ncclGinA2AKernel<false>, at or above <true>.
  constexpr size_t kSdmaMinBytesPerPeer = size_t{8} << 20;
  const std::vector<size_t> counts = {
      1, 1024, size_t{1} << 16,               // 4 B / 4 KiB / 256 KiB per peer -> LSA
      kSdmaMinBytesPerPeer / sizeof(float)};  // 8 MiB per peer -> SDMA engine

  // No ncclDevCommCreate here: the path lazily builds its own private devComm.
  const size_t maxBytes = counts.back() * static_cast<size_t>(nRanks) * sizeof(float);

  void* dSend = nullptr;
  void* dRecv = nullptr;
  ASSERT_MPI_EQ(ncclSuccess, ncclMemAlloc(&dSend, maxBytes));
  ASSERT_MPI_EQ(ncclSuccess, ncclMemAlloc(&dRecv, maxBytes));
  auto memCleanup = makeScopeGuard([&]() {
    if (dSend) (void)ncclMemFree(dSend);
    if (dRecv) (void)ncclMemFree(dRecv);
  });

  // Registered once at the largest size and reused across the sweep.
  ncclWindow_t sendWin = nullptr, recvWin = nullptr;
  ASSERT_MPI_EQ(ncclSuccess,
      ncclCommWindowRegister(comm, dSend, maxBytes, &sendWin, NCCL_WIN_COLL_SYMMETRIC));
  ASSERT_MPI_EQ(ncclSuccess,
      ncclCommWindowRegister(comm, dRecv, maxBytes, &recvWin, NCCL_WIN_COLL_SYMMETRIC));
  auto winCleanup = makeScopeGuard([&]() {
    if (sendWin) (void)ncclCommWindowDeregister(comm, sendWin);
    if (recvWin) (void)ncclCommWindowDeregister(comm, recvWin);
  });

  for (size_t idx = 0; idx < counts.size(); idx++) {
    const size_t count = counts[idx];
    SCOPED_TRACE(::testing::Message() << "count=" << count);

    const size_t totalElements = count * static_cast<size_t>(nRanks);
    const size_t sizeBytes     = totalElements * sizeof(float);

    // Same deterministic pattern as Alltoall_PureReference.
    std::vector<float> hostSend(totalElements, 0.0f);
    std::vector<float> hostRecv(totalElements, 0.0f);
    for (int dst = 0; dst < nRanks; dst++) {
      for (size_t i = 0; i < count; i++) {
        hostSend[static_cast<size_t>(dst) * count + i] =
            static_cast<float>(rank * 1000 + dst * 100 + static_cast<int>(i));
      }
    }
    ASSERT_MPI_EQ(hipSuccess,
        hipMemcpy(dSend, hostSend.data(), sizeBytes, hipMemcpyHostToDevice));
    ASSERT_MPI_EQ(hipSuccess,
        hipMemcpy(dRecv, hostRecv.data(), sizeBytes, hipMemcpyHostToDevice));

    MPI_Barrier(MPI_COMM_WORLD);

    ASSERT_MPI_EQ(ncclSuccess,
        ncclAlltoAll(dSend, dRecv, count, ncclFloat, comm, stream));
    ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(stream));

    // Set by ncclGinA2AInitOnce and sticky for the comm's lifetime, so the first
    // dispatch is the only one that can fail this. Checking it here reports a
    // fallback before the sweep reaches the larger sizes, but it cannot tell the
    // LSA and SDMA tiers apart.
    if (idx == 0) ASSERT_MPI_TRUE(comm->ginA2AState.initialized);

    MPI_Barrier(MPI_COMM_WORLD);

    ASSERT_EQ(hipSuccess,
        hipMemcpy(hostRecv.data(), dRecv, sizeBytes, hipMemcpyDeviceToHost));
    for (int src = 0; src < nRanks; src++) {
      for (size_t i = 0; i < count; i++) {
        const float expected =
            static_cast<float>(src * 1000 + rank * 100 + static_cast<int>(i));
        const float got = hostRecv[static_cast<size_t>(src) * count + i];
        ASSERT_EQ(expected, got)
            << "rank=" << rank << " src=" << src << " i=" << i;
      }
    }
  }
}

// ncclAllGather dispatches to ncclAllGatherGinSdma on a single-segment symmetric window.
// Covers both kernel tiers, in-place and out-of-place, a repeated call, and graph replay.
TEST_F(GinMPIDeviceTests, Allgather_SdmaInternal) {
  if (auto reason = ginProxyTestSkipReason(); !reason.empty())
    GTEST_SKIP() << reason;
  if (auto reason = sdmaInternalAgEnvSkipReason(); !reason.empty())
    GTEST_SKIP() << reason;
  if (!validateTestPrerequisites(/*min_processes=*/2, /*max_processes=*/8))
    GTEST_SKIP() << "Requires 2-8 ranks";

  ASSERT_EQ(ncclSuccess, createTestCommunicator());
  SKIP_IF_GIN_UNSUPPORTED();
  ncclComm_t comm = getActiveCommunicator();
  hipStream_t stream = getActiveStream();
  if (auto reason = sdmaInternalAgCommSkipReason(comm); !reason.empty())
    GTEST_SKIP() << reason;

  int rank = -1, nRanks = -1;
  ncclCommUserRank(comm, &rank);
  ncclCommCount(comm, &nRanks);
  ASSERT_GE(nRanks, 2);
  ASSERT_LE(nRanks, 8);

  constexpr size_t kSdmaMinBytes = size_t{8} << 20;
  // 1 and the SDMA size plus one float are not 16-byte multiples, so the LSA
  // copy takes its 4-byte and byte tails. 1024 and the 8 MiB count cover the
  // aligned LSA and SDMA tiers.
  const size_t sdmaCount = kSdmaMinBytes / sizeof(float);
  const std::vector<size_t> counts = {1, 1024, sdmaCount, sdmaCount + 1};
  const size_t maxBytes = counts.back() * static_cast<size_t>(nRanks) * sizeof(float);
#if defined(ENABLE_ROCSHMEM_GIN)
  if (std::getenv("NCCL_GIN_ALLGATHER_SDMA_MIN_BYTES") == nullptr)
    ASSERT_EQ(64, ncclAllGatherGinSdmaCtaCount(16, size_t{1} << 20));
#endif

  // ASSERT_MPI_EQ returns from the enclosing function, so this stays a macro.
#define EXPECT_GIN_SDMA(countExpr, sendPtr, recvPtr)                                                                 \
  do {                                                                                                               \
    int algo_ = 0, proto_ = 0, channels_ = 0;                                                                        \
    ASSERT_MPI_EQ(ncclSuccess, rcclGetCollImplInfo(comm, ncclFuncAllGather, (countExpr), ncclFloat, ncclSum,         \
                                                   (sendPtr), (recvPtr), /*graphCapturing=*/0, &algo_, &proto_,      \
                                                   &channels_));                                                     \
    ASSERT_MPI_EQ(static_cast<int>(rcclAddonAlgos_t::RCCL_AG_GIN_SDMA), algo_);                                      \
  } while (0)

  void* dSend = nullptr;
  void* dRecv = nullptr;
  ASSERT_MPI_EQ(ncclSuccess, ncclMemAlloc(&dSend, maxBytes));
  ASSERT_MPI_EQ(ncclSuccess, ncclMemAlloc(&dRecv, maxBytes));
  auto memCleanup = makeScopeGuard([&]() {
    if (dSend) (void)ncclMemFree(dSend);
    if (dRecv) (void)ncclMemFree(dRecv);
  });

  ncclWindow_t sendWin = nullptr, recvWin = nullptr;
  ASSERT_MPI_EQ(ncclSuccess, ncclCommWindowRegister(comm, dSend, maxBytes, &sendWin, NCCL_WIN_COLL_SYMMETRIC));
  ASSERT_MPI_EQ(ncclSuccess, ncclCommWindowRegister(comm, dRecv, maxBytes, &recvWin, NCCL_WIN_COLL_SYMMETRIC));
  auto winCleanup = makeScopeGuard([&]() {
    if (sendWin) (void)ncclCommWindowDeregister(comm, sendWin);
    if (recvWin) (void)ncclCommWindowDeregister(comm, recvWin);
  });

  for (size_t count : counts) {
    for (int tag = 0; tag < 2; tag++) {
      SCOPED_TRACE(::testing::Message() << "out-of-place count=" << count << " tag=" << tag);
      const size_t total = count * static_cast<size_t>(nRanks);
      std::vector<float> hostSend(count, 0.0f);
      std::vector<float> hostRecv(total, 0.0f);
      for (size_t i = 0; i < count; i++) hostSend[i] = static_cast<float>(rank * 1000 + tag + static_cast<int>(i));
      ASSERT_MPI_EQ(hipSuccess, hipMemcpy(dSend, hostSend.data(), count * sizeof(float), hipMemcpyHostToDevice));
      ASSERT_MPI_EQ(hipSuccess, hipMemset(dRecv, 0, total * sizeof(float)));
      MPI_Barrier(MPI_COMM_WORLD);
      EXPECT_GIN_SDMA(count, dSend, dRecv);
      ASSERT_MPI_EQ(ncclSuccess, ncclAllGather(dSend, dRecv, count, ncclFloat, comm, stream));
      ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(stream));
      if (tag == 0) ASSERT_MPI_TRUE(comm->ginAllGatherState.initialized);
      ASSERT_MPI_EQ(hipSuccess, hipMemcpy(hostRecv.data(), dRecv, total * sizeof(float), hipMemcpyDeviceToHost));
      for (int src = 0; src < nRanks; src++) {
        for (size_t i = 0; i < count; i++) {
          const float expected = static_cast<float>(src * 1000 + tag + static_cast<int>(i));
          ASSERT_EQ(expected, hostRecv[static_cast<size_t>(src) * count + i])
              << "out-of-place rank=" << rank << " src=" << src << " i=" << i << " tag=" << tag;
        }
      }
    }
  }

  // In-place: this rank's slice already lives in the receive window.
  for (size_t count : counts) {
    SCOPED_TRACE(::testing::Message() << "in-place count=" << count);
    const size_t total = count * static_cast<size_t>(nRanks);
    std::vector<float> host(total, -1.0f);
    for (size_t i = 0; i < count; i++)
      host[static_cast<size_t>(rank) * count + i] = static_cast<float>(rank * 1000 + static_cast<int>(i));
    ASSERT_MPI_EQ(hipSuccess, hipMemcpy(dRecv, host.data(), total * sizeof(float), hipMemcpyHostToDevice));
    void* inPlaceSend = static_cast<char*>(dRecv) + static_cast<size_t>(rank) * count * sizeof(float);
    MPI_Barrier(MPI_COMM_WORLD);
    EXPECT_GIN_SDMA(count, inPlaceSend, dRecv);
    ASSERT_MPI_EQ(ncclSuccess, ncclAllGather(inPlaceSend, dRecv, count, ncclFloat, comm, stream));
    ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(stream));
    ASSERT_MPI_EQ(hipSuccess, hipMemcpy(host.data(), dRecv, total * sizeof(float), hipMemcpyDeviceToHost));
    for (int src = 0; src < nRanks; src++) {
      for (size_t i = 0; i < count; i++) {
        const float expected = static_cast<float>(src * 1000 + static_cast<int>(i));
        ASSERT_EQ(expected, host[static_cast<size_t>(src) * count + i])
            << "in-place rank=" << rank << " src=" << src << " i=" << i;
      }
    }
  }

  // Graph replay of the LSA tier. Init already ran, so capture records only the kernel.
  {
    constexpr size_t count = 1024;
    const size_t total = count * static_cast<size_t>(nRanks);
    std::vector<float> hostSend(count, 0.0f);
    std::vector<float> hostRecv(total, 0.0f);
    for (size_t i = 0; i < count; i++) hostSend[i] = static_cast<float>(rank * 1000 + 7 + static_cast<int>(i));
    ASSERT_MPI_EQ(hipSuccess, hipMemcpy(dSend, hostSend.data(), count * sizeof(float), hipMemcpyHostToDevice));
    ASSERT_MPI_EQ(hipSuccess, hipMemset(dRecv, 0, total * sizeof(float)));
    MPI_Barrier(MPI_COMM_WORLD);
    EXPECT_GIN_SDMA(count, dSend, dRecv);

    ASSERT_MPI_EQ(hipSuccess, hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
    const ncclResult_t captureRes = ncclAllGather(dSend, dRecv, count, ncclFloat, comm, stream);
    hipGraph_t graph = nullptr;
    const hipError_t endCapture = hipStreamEndCapture(stream, &graph);
    ASSERT_MPI_EQ(ncclSuccess, captureRes);
    ASSERT_MPI_EQ(hipSuccess, endCapture);
    ASSERT_NE(graph, nullptr);
    auto graphCleanup = makeScopeGuard([&]() {
      if (graph) (void)hipGraphDestroy(graph);
    });

    hipGraphExec_t exec = nullptr;
    ASSERT_MPI_EQ(hipSuccess, hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    auto execCleanup = makeScopeGuard([&]() {
      if (exec) (void)hipGraphExecDestroy(exec);
    });
    ASSERT_MPI_EQ(hipSuccess, hipGraphLaunch(exec, stream));
    ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(stream));
    ASSERT_MPI_EQ(hipSuccess, hipMemcpy(hostRecv.data(), dRecv, total * sizeof(float), hipMemcpyDeviceToHost));
    for (int src = 0; src < nRanks; src++) {
      for (size_t i = 0; i < count; i++) {
        const float expected = static_cast<float>(src * 1000 + 7 + static_cast<int>(i));
        ASSERT_EQ(expected, hostRecv[static_cast<size_t>(src) * count + i])
            << "graph replay rank=" << rank << " src=" << src << " i=" << i;
      }
    }
  }
}
#undef EXPECT_GIN_SDMA

// 4 floats (16 bytes) times lcm(1..kGinAllReduceMaxRanks), so every rank count the GIN-SDMA
// AllReduce accepts gets a whole, 16-byte aligned slice.
constexpr size_t ginArTwoShotQuantum() {
  size_t l = 1;
  for (size_t n = 2; n <= static_cast<size_t>(kGinAllReduceMaxRanks); n++) l = std::lcm(l, n);
  return 4 * l;
}
// The smallest such count at or above the GIN two-shot floor.
constexpr size_t kGinArTwoShotCount =
    (kGinAllReduceGinTwoShotMinBytes / sizeof(float) + ginArTwoShotQuantum() - 1) / ginArTwoShotQuantum() *
    ginArTwoShotQuantum();
static_assert(kGinArTwoShotCount * sizeof(float) >= kGinAllReduceGinTwoShotMinBytes,
              "count must reach the GIN two-shot floor");

// Small integers, so every sum is exact; differs per run, rank and index.
float ginArTwoShotFill(int run, int rank, size_t i) {
  return run == 0 ? static_cast<float>((rank + 1) * 7 + static_cast<int>(i % 65521))
                  : static_cast<float>((rank + 1) * 11 + static_cast<int>((i * 3 + 1) % 65519));
}

// Reads GIN signal `index` (context 0) of `devComm`.
__global__ void readGinSignalKernel(struct ncclDevComm devComm, unsigned int index, uint64_t* out) {
  ncclGin gin{devComm, /*ginContext=*/0};
  if (threadIdx.x == 0) *out = gin.readSignal(index);
}

// Members of `comm` only. Every failure is voted on `mpiComm` before returning, so no peer is left in a collective.
void runGinSdmaTwoShotAllReduce(ncclComm_t comm, hipStream_t stream, MPI_Comm mpiComm) {
  auto anyFailed = [&](bool localOk) { return !MPIHelpers::allRanksTrue(localOk, mpiComm); };

  int rank = -1, nRanks = -1;
  const bool idOk =
      ncclCommUserRank(comm, &rank) == ncclSuccess && ncclCommCount(comm, &nRanks) == ncclSuccess;
  EXPECT_TRUE(idOk) << "ncclCommUserRank or ncclCommCount failed";
  if (anyFailed(idOk)) return;
  SCOPED_TRACE(::testing::Message() << "nRanks=" << nRanks);
  const size_t count = kGinArTwoShotCount;
  const size_t bytes = count * sizeof(float);

  // Each guard follows its acquisition, so a later failure still releases what came before it.
  // Cleanup failures are test failures too.
  void* dSend = nullptr;
  const ncclResult_t sendAlloc = ncclMemAlloc(&dSend, bytes);
  EXPECT_EQ(ncclSuccess, sendAlloc);
  if (sendAlloc != ncclSuccess) dSend = nullptr;
  auto sendMemCleanup = makeScopeGuard([&]() {
    if (dSend) EXPECT_EQ(ncclSuccess, ncclMemFree(dSend));
  });
  void* dRecv = nullptr;
  const ncclResult_t recvAlloc = ncclMemAlloc(&dRecv, bytes);
  EXPECT_EQ(ncclSuccess, recvAlloc);
  if (recvAlloc != ncclSuccess) dRecv = nullptr;
  auto recvMemCleanup = makeScopeGuard([&]() {
    if (dRecv) EXPECT_EQ(ncclSuccess, ncclMemFree(dRecv));
  });
  if (anyFailed(dSend != nullptr && dRecv != nullptr)) return;

  // Registration is collective, so vote after each one before the next.
  ncclWindow_t sendWin = nullptr;
  const ncclResult_t sendReg = ncclCommWindowRegister(comm, dSend, bytes, &sendWin, NCCL_WIN_COLL_SYMMETRIC);
  EXPECT_EQ(ncclSuccess, sendReg);
  if (sendReg != ncclSuccess) sendWin = nullptr;
  auto sendWinCleanup = makeScopeGuard([&]() {
    if (sendWin) EXPECT_EQ(ncclSuccess, ncclCommWindowDeregister(comm, sendWin));
  });
  if (anyFailed(sendReg == ncclSuccess)) return;
  ncclWindow_t recvWin = nullptr;
  const ncclResult_t recvReg = ncclCommWindowRegister(comm, dRecv, bytes, &recvWin, NCCL_WIN_COLL_SYMMETRIC);
  EXPECT_EQ(ncclSuccess, recvReg);
  if (recvReg != ncclSuccess) recvWin = nullptr;
  auto recvWinCleanup = makeScopeGuard([&]() {
    if (recvWin) EXPECT_EQ(ncclSuccess, ncclCommWindowDeregister(comm, recvWin));
  });
  if (anyFailed(recvReg == ncclSuccess)) return;

  int algo = -1, protocol = -1, maxChannels = -1;
  const ncclResult_t infoRes = rcclGetCollImplInfo(comm, ncclFuncAllReduce, count, ncclFloat32, ncclSum, dSend,
                                                   dRecv, /*graphCapturing=*/0, &algo, &protocol, &maxChannels);
  EXPECT_EQ(ncclSuccess, infoRes);
  const char* algoName = nullptr;
  if (infoRes == ncclSuccess) EXPECT_EQ(ncclSuccess, rcclGetAlgoName(algo, &algoName));
  EXPECT_EQ(static_cast<int>(RCCL_GIN_SDMA), algo) << "selected " << (algoName ? algoName : "?");
  if (anyFailed(infoRes == ncclSuccess && algo == static_cast<int>(RCCL_GIN_SDMA))) return;

  // RCCL_GIN_SDMA also names the LSA two-shot tier, which reports the same sums. Only
  // ginAllReduceTwoShotKernel raises GIN signal 0 on the AllReduce devComm, by nRanks per call.
  uint64_t* dSignal = nullptr;
  const bool sigAlloc = hipMalloc(&dSignal, sizeof(*dSignal)) == hipSuccess;
  EXPECT_TRUE(sigAlloc) << "allocating the signal readback failed";
  auto signalCleanup = makeScopeGuard([&]() {
    if (dSignal) EXPECT_EQ(hipSuccess, hipFree(dSignal));
  });
  if (anyFailed(sigAlloc)) return;
  uint64_t signalAfter[2] = {0, 0};

  std::vector<float> host(count);
  for (int run = 0; run < 2; run++) {
    SCOPED_TRACE(::testing::Message() << "run=" << run);
    for (size_t i = 0; i < count; i++) host[i] = ginArTwoShotFill(run, rank, i);
    // All-ones bits are NaN, so an unwritten element never matches.
    const bool seeded = hipMemcpy(dSend, host.data(), bytes, hipMemcpyHostToDevice) == hipSuccess &&
                        hipMemset(dRecv, 0xFF, bytes) == hipSuccess;
    EXPECT_TRUE(seeded) << "seeding the send or recv buffer failed";
    // The vote also orders every rank's seeding before any launch.
    if (anyFailed(seeded)) return;

    const ncclResult_t launched = ncclAllReduce(dSend, dRecv, count, ncclFloat32, ncclSum, comm, stream);
    EXPECT_EQ(ncclSuccess, launched);
    // No peer barrier before the readback: a put that lands after the kernel returns shows as NaN.
    const hipError_t drain =
        launched == ncclSuccess ? syncStreamWithinTimeout(stream, /*seconds=*/120) : hipSuccess;
    EXPECT_EQ(hipSuccess, drain) << (drain == hipErrorNotReady ? "AllReduce did not finish within 120 s"
                                                               : hipGetErrorString(drain));
    // A hung kernel cannot be cancelled, and destroying the comms under it does not wait for it, so abort.
    if (anyFailed(drain != hipErrorNotReady)) {
      fprintf(stderr, "GIN-SDMA two-shot AllReduce did not drain within 120 s on some rank, aborting\n");
      fflush(stderr);
      MPI_Abort(MPI_COMM_WORLD, 1);
    }
    if (anyFailed(launched == ncclSuccess && drain == hipSuccess)) return;

    readGinSignalKernel<<<1, 1, 0, stream>>>(comm->ginAllReduceState.devComm, /*index=*/0, dSignal);
    const bool sigOk = hipGetLastError() == hipSuccess && hipStreamSynchronize(stream) == hipSuccess &&
                       hipMemcpy(&signalAfter[run], dSignal, sizeof(uint64_t), hipMemcpyDeviceToHost) == hipSuccess;
    EXPECT_TRUE(sigOk) << "reading GIN signal 0 failed";
    if (anyFailed(sigOk)) return;

    const bool readOk = hipMemcpy(host.data(), dRecv, bytes, hipMemcpyDeviceToHost) == hipSuccess;
    EXPECT_TRUE(readOk) << "reading back the recv buffer failed";
    if (anyFailed(readOk)) return;
    size_t mismatches = 0, firstBad = 0;
    float firstExpected = 0.0f;
    for (size_t i = 0; i < count; i++) {
      float expected = 0.0f;
      for (int r = 0; r < nRanks; r++) expected += ginArTwoShotFill(run, r, i);
      if (host[i] != expected && mismatches++ == 0) {
        firstBad = i;
        firstExpected = expected;
      }
    }
    EXPECT_EQ(size_t{0}, mismatches) << "rank " << rank << ": first mismatch at " << firstBad
                                     << " expected " << firstExpected << " got " << host[firstBad];
  }
  EXPECT_EQ(signalAfter[0] + static_cast<uint64_t>(nRanks), signalAfter[1])
      << "GIN signal 0 did not advance by nRanks: the AllReduce did not run ginAllReduceTwoShotKernel";
}

// ginAllReduceTwoShotKernel (>= 256 MiB, gfx950, Anvil SDMA) on the full comm and on 3- and 2-rank splits.
TEST_F(GinMPIDeviceTests, AllReduce_SdmaGinTwoShot) {
  if (auto reason = ginProxyTestSkipReason(); !reason.empty())
    GTEST_SKIP() << reason;
  if (auto reason = sdmaGinAllReduceEnvSkipReason(); !reason.empty())
    GTEST_SKIP() << reason;
  if (!validateTestPrerequisites(/*min_processes=*/3, /*max_processes=*/8))
    GTEST_SKIP() << "Requires 3-8 ranks";

  ASSERT_EQ(ncclSuccess, createTestCommunicator());
  SKIP_IF_GIN_UNSUPPORTED();
  ncclComm_t  comm   = getActiveCommunicator();
  hipStream_t stream = getActiveStream();

  const std::string reason = sdmaGinAllReduceCommSkipReason(comm);
  if (auto skip = mpiCoordinatedSkipReason(!reason.empty(), reason.c_str()); !skip.empty())
    GTEST_SKIP() << skip;

  const int rank = getTestMpiRank();

  runGinSdmaTwoShotAllReduce(comm, stream, MPI_COMM_WORLD);
  ASSERT_MPI_TRUE(!::testing::Test::HasFailure());

  for (int subSize : {3, 2}) {
    SCOPED_TRACE(::testing::Message() << "subComm=" << subSize);
    const bool member = rank < subSize;
    ncclComm_t sub = nullptr;
    ASSERT_MPI_EQ(ncclSuccess,
        ncclCommSplit(comm, member ? 0 : NCCL_SPLIT_NOCOLOR, rank, &sub, nullptr));
    MPI_Comm subMpi = MPI_COMM_NULL;
    MPI_Comm_split(MPI_COMM_WORLD, member ? 0 : MPI_UNDEFINED, rank, &subMpi);
    if (member) {
      EXPECT_NE(nullptr, sub);
      // The helper votes on subMpi, so every member must enter it or none.
      if (MPIHelpers::allRanksTrue(sub != nullptr, subMpi)) runGinSdmaTwoShotAllReduce(sub, stream, subMpi);
    }
    if (sub) EXPECT_EQ(ncclSuccess, ncclCommDestroy(sub));
    if (subMpi != MPI_COMM_NULL) MPI_Comm_free(&subMpi);
    ASSERT_MPI_TRUE(!::testing::Test::HasFailure());
  }
}

// Producer: one block per GIN context. Block b uses ginContext=b, puts into
// its own slot, and signals signal[b] in that context.
__global__ void multiContextProducerKernel(
    ncclWindow_t srcWin, ncclWindow_t dstWin,
    size_t slotStride, size_t bytes, int peer,
    struct ncclDevComm devComm) {
  ncclGin gin{devComm, (int)blockIdx.x};
  const size_t off = (size_t)blockIdx.x * slotStride;
  if (threadIdx.x == 0) {
    gin.put(ncclTeamWorld(devComm), peer,
            dstWin, off,
            srcWin, off,
            bytes,
            ncclGin_SignalInc{(ncclGinSignal_t)blockIdx.x});
  }
  gin.flush(ncclCoopCta());
}

// Consumer: block b waits on signal[b] in its own context, mirroring the
// producer-side mapping.
__global__ void multiContextConsumerKernel(
    uint64_t expectedSignalValue,
    struct ncclDevComm devComm) {
  ncclGin gin{devComm, (int)blockIdx.x};
  gin.waitSignal(ncclCoopCta(), (ncclGinSignal_t)blockIdx.x, expectedSignalValue);
}

// Drives all NCCL_GIN_MAX_CONTEXTS contexts in parallel, each with its own
// slot + per-context signal. Confirms every contextId has a working
// proxy ring + IB QP and that there's no cross-context contamination.
TEST_F(GinMPIDeviceTests, MultiContext_AllFourRoute) {
  if (auto reason = ginProxyTestSkipReason(); !reason.empty())
    GTEST_SKIP() << reason;

  if (!validateTestPrerequisites(/*min_processes=*/2, /*max_processes=*/2))
    GTEST_SKIP() << "Requires exactly 2 ranks";

  ASSERT_EQ(ncclSuccess, createTestCommunicator());
  SKIP_IF_GIN_UNSUPPORTED();
  ncclComm_t  comm   = getActiveCommunicator();
  hipStream_t stream = getActiveStream();

  int rank = -1, nRanks = -1;
  ncclCommUserRank(comm, &rank);
  ncclCommCount(comm, &nRanks);
  ASSERT_EQ(2, nRanks);

  // 4 per-context slots; 1 KiB payload into each 4 KiB slot. The 3 KiB
  // tail per slot is asserted zero to catch cross-context contamination.
  constexpr int    kNumContexts    = NCCL_GIN_MAX_CONTEXTS;  // 4
  constexpr size_t kSlotStride     = 4 * 1024;
  constexpr size_t kTransferBytes  = 1 * 1024;
  constexpr size_t kBufBytes       = kNumContexts * kSlotStride;
  constexpr int    kPeer           = 1;

  // Allocate symmetric src/dst large enough for all contexts' slots.
  void* dSrc = nullptr;
  void* dDst = nullptr;
  ASSERT_MPI_EQ(ncclSuccess, ncclMemAlloc(&dSrc, kBufBytes));
  ASSERT_MPI_EQ(ncclSuccess, ncclMemAlloc(&dDst, kBufBytes));
  auto memCleanup = makeScopeGuard([&]() {
    if (dSrc) (void)ncclMemFree(dSrc);
    if (dDst) (void)ncclMemFree(dDst);
  });

  // Register collective windows over the symmetric buffers.
  ncclWindow_t srcWin = nullptr, dstWin = nullptr;
  ASSERT_MPI_EQ(ncclSuccess,
                ncclCommWindowRegister(comm, dSrc, kBufBytes, &srcWin, NCCL_WIN_COLL_SYMMETRIC));
  ASSERT_MPI_EQ(ncclSuccess,
                ncclCommWindowRegister(comm, dDst, kBufBytes, &dstWin, NCCL_WIN_COLL_SYMMETRIC));
  auto winCleanup = makeScopeGuard([&]() {
    if (srcWin) (void)ncclCommWindowDeregister(comm, srcWin);
    if (dstWin) (void)ncclCommWindowDeregister(comm, dstWin);
  });

  // Bring up GIN. ginContextCount on reqs is a hint; the authoritative
  // value is env-driven and read back from devComm. Each block uses a
  // signal id == blockIdx.x, so we need kNumContexts signal cells per ctx.
  ncclDevCommRequirements reqs = defaultGinReqs();
  reqs.railGinBarrierCount = 1;
  reqs.ginContextCount     = kNumContexts;
  reqs.ginSignalCount      = kNumContexts;
  ncclDevComm devComm{};
  ASSERT_MPI_EQ(ncclSuccess, ncclDevCommCreate(comm, &reqs, &devComm));
  auto devCommCleanup = makeScopeGuard([&]() {
    (void)ncclDevCommDestroy(comm, &devComm);
  });

  // Skip if the runtime didn't actually give us the requested number of ctxs.
  if ((int)devComm.ginContextCount != kNumContexts) {
    GTEST_SKIP() << "Test requires " << kNumContexts << " GIN contexts, got "
                 << (int)devComm.ginContextCount
                 << " (set NCCL_GIN_NCONTEXTS=" << kNumContexts << ")";
  }

  // Stage a distinct pattern (0x10 + b) per context slot so cross-context
  // landings show up as value mismatches rather than missing writes.
  std::vector<uint8_t> hostSrc(kBufBytes, 0);
  std::vector<uint8_t> hostDst(kBufBytes, 0);
  for (int b = 0; b < kNumContexts; b++) {
    const uint8_t pattern = static_cast<uint8_t>(0x10 + b);
    std::fill_n(hostSrc.begin() + b * kSlotStride, kTransferBytes, pattern);
  }
  ASSERT_MPI_EQ(hipSuccess, hipMemcpy(dSrc, hostSrc.data(), kBufBytes, hipMemcpyHostToDevice));
  ASSERT_MPI_EQ(hipSuccess, hipMemcpy(dDst, hostDst.data(), kBufBytes, hipMemcpyHostToDevice));

  MPI_Barrier(MPI_COMM_WORLD);

  // Launch kNumContexts blocks on each side; one block per context.
  if (rank == 0) {
    multiContextProducerKernel<<<kNumContexts, 32, 0, stream>>>(
        srcWin, dstWin, kSlotStride, kTransferBytes, kPeer, devComm);
  } else {
    multiContextConsumerKernel<<<kNumContexts, 32, 0, stream>>>(
        /*expectedSignalValue=*/1, devComm);
  }
  ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(stream));

  MPI_Barrier(MPI_COMM_WORLD);

  // Verify every context's slot independently: payload range matches
  // pattern, slot tail is still zero.
  if (rank == 1) {
    std::vector<uint8_t> hostResult(kBufBytes, 0);
    ASSERT_EQ(hipSuccess,
              hipMemcpy(hostResult.data(), dDst, kBufBytes, hipMemcpyDeviceToHost));

    for (int b = 0; b < kNumContexts; b++) {
      const uint8_t pattern = static_cast<uint8_t>(0x10 + b);
      const size_t base = (size_t)b * kSlotStride;
      for (size_t i = 0; i < kTransferBytes; i++) {
        ASSERT_EQ(pattern, hostResult[base + i])
            << "ctx " << b << ": byte " << i
            << " in transferred range mismatched (expected 0x" << std::hex
            << (int)pattern << ")";
      }
      for (size_t i = kTransferBytes; i < kSlotStride; i++) {
        ASSERT_EQ(0u, hostResult[base + i])
            << "ctx " << b << ": byte " << i
            << " in slot tail was unexpectedly written";
      }
    }
  }
}

// Exercises the non-power-of-2 context count (3), which forces the modulo
// arm of the ncclGin ctor. Producer launches 6 blocks; pairs (0,3), (1,4),
// (2,5) collide on contextId 0/1/2 and each pair writes a disjoint sub-slot.
// Each producer signals signal 0 of its ctx; consumer waits for value 2.
// Requires NCCL_GIN_NCONTEXTS=3 (skipped otherwise).
__global__ void multiContextNpo2ProducerKernel(
    ncclWindow_t srcWin, ncclWindow_t dstWin,
    int numContexts, size_t slotStride, size_t subSlotBytes, int peer,
    struct ncclDevComm devComm) {
  const int    ctx       = (int)blockIdx.x % numContexts;
  const int    subSlotIx = (int)blockIdx.x / numContexts;
  const size_t off       = (size_t)ctx * slotStride + (size_t)subSlotIx * subSlotBytes;
  ncclGin gin{devComm, ctx};
  if (threadIdx.x == 0) {
    gin.put(ncclTeamWorld(devComm), peer,
            dstWin, off,
            srcWin, off,
            subSlotBytes,
            ncclGin_SignalInc{(ncclGinSignal_t)0});
  }
  gin.flush(ncclCoopCta());
}

__global__ void multiContextNpo2ConsumerKernel(
    uint64_t expectedSignalValue,
    struct ncclDevComm devComm) {
  ncclGin gin{devComm, (int)blockIdx.x};
  gin.waitSignal(ncclCoopCta(), (ncclGinSignal_t)0, expectedSignalValue);
}

TEST_F(GinMPIDeviceTests, MultiContext_NonPowerOf2) {
  if (auto reason = ginProxyTestSkipReason(); !reason.empty())
    GTEST_SKIP() << reason;

  if (!validateTestPrerequisites(/*min_processes=*/2, /*max_processes=*/2))
    GTEST_SKIP() << "Requires exactly 2 ranks";

  ASSERT_EQ(ncclSuccess, createTestCommunicator());
  SKIP_IF_GIN_UNSUPPORTED();
  ncclComm_t  comm   = getActiveCommunicator();
  hipStream_t stream = getActiveStream();

  int rank = -1, nRanks = -1;
  ncclCommUserRank(comm, &rank);
  ncclCommCount(comm, &nRanks);
  ASSERT_EQ(2, nRanks);

  // 3 ctx slots * 4 KiB stride; 2 sub-slots of 1 KiB per slot (one per
  // producer block hitting that ctx); 2 KiB tail per slot asserted zero.
  constexpr int    kNumContexts    = 3;
  constexpr int    kBlocksPerCtx   = 2;
  constexpr int    kProducerBlocks = kNumContexts * kBlocksPerCtx;
  constexpr size_t kSubSlotBytes   = 1 * 1024;
  constexpr size_t kSlotStride     = 4 * 1024;
  constexpr size_t kBufBytes       = kNumContexts * kSlotStride;
  constexpr int    kPeer           = 1;

  // Allocate symmetric src/dst.
  void* dSrc = nullptr;
  void* dDst = nullptr;
  ASSERT_MPI_EQ(ncclSuccess, ncclMemAlloc(&dSrc, kBufBytes));
  ASSERT_MPI_EQ(ncclSuccess, ncclMemAlloc(&dDst, kBufBytes));
  auto memCleanup = makeScopeGuard([&]() {
    if (dSrc) (void)ncclMemFree(dSrc);
    if (dDst) (void)ncclMemFree(dDst);
  });

  // Register collective windows over the symmetric buffers.
  ncclWindow_t srcWin = nullptr, dstWin = nullptr;
  ASSERT_MPI_EQ(ncclSuccess,
                ncclCommWindowRegister(comm, dSrc, kBufBytes, &srcWin, NCCL_WIN_COLL_SYMMETRIC));
  ASSERT_MPI_EQ(ncclSuccess,
                ncclCommWindowRegister(comm, dDst, kBufBytes, &dstWin, NCCL_WIN_COLL_SYMMETRIC));
  auto winCleanup = makeScopeGuard([&]() {
    if (srcWin) (void)ncclCommWindowDeregister(comm, srcWin);
    if (dstWin) (void)ncclCommWindowDeregister(comm, dstWin);
  });

  // Bring up GIN with 3 contexts, 1 signal each (signal pools are per-ctx,
  // so signal 0 is independent across the three contexts).
  ncclDevCommRequirements reqs = defaultGinReqs();
  reqs.railGinBarrierCount = 1;
  reqs.ginContextCount     = kNumContexts;
  reqs.ginSignalCount      = 1;
  ncclDevComm devComm{};
  ASSERT_MPI_EQ(ncclSuccess, ncclDevCommCreate(comm, &reqs, &devComm));
  auto devCommCleanup = makeScopeGuard([&]() {
    (void)ncclDevCommDestroy(comm, &devComm);
  });

  // Skip unless the runtime gave us exactly 3 contexts (this test is the
  // only thing exercising the modulo arm of the ctor).
  if ((int)devComm.ginContextCount != kNumContexts) {
    GTEST_SKIP() << "Test requires " << kNumContexts << " GIN contexts, got "
                 << (int)devComm.ginContextCount
                 << " (set NCCL_GIN_NCONTEXTS=" << kNumContexts << ")";
  }

  // Stage a distinct pattern per producer block (0x10 + b) so a stray
  // landing surfaces as a value mismatch.
  std::vector<uint8_t> hostSrc(kBufBytes, 0);
  std::vector<uint8_t> hostDst(kBufBytes, 0);
  for (int b = 0; b < kProducerBlocks; b++) {
    const int    ctx       = b % kNumContexts;
    const int    subSlotIx = b / kNumContexts;
    const size_t off       = (size_t)ctx * kSlotStride + (size_t)subSlotIx * kSubSlotBytes;
    const uint8_t pattern  = static_cast<uint8_t>(0x10 + b);
    std::fill_n(hostSrc.begin() + off, kSubSlotBytes, pattern);
  }
  ASSERT_MPI_EQ(hipSuccess, hipMemcpy(dSrc, hostSrc.data(), kBufBytes, hipMemcpyHostToDevice));
  ASSERT_MPI_EQ(hipSuccess, hipMemcpy(dDst, hostDst.data(), kBufBytes, hipMemcpyHostToDevice));

  MPI_Barrier(MPI_COMM_WORLD);

  // Producer launches 6 blocks (2 per ctx); consumer launches one block
  // per ctx and waits for value 2 on signal 0 of that ctx.
  if (rank == 0) {
    multiContextNpo2ProducerKernel<<<kProducerBlocks, 32, 0, stream>>>(
        srcWin, dstWin, kNumContexts, kSlotStride, kSubSlotBytes, kPeer, devComm);
  } else {
    multiContextNpo2ConsumerKernel<<<kNumContexts, 32, 0, stream>>>(
        /*expectedSignalValue=*/static_cast<uint64_t>(kBlocksPerCtx), devComm);
  }
  ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(stream));

  MPI_Barrier(MPI_COMM_WORLD);

  // Verify both sub-slots of every ctx hold the right pattern, and the
  // tail past the two sub-slots is still zero.
  if (rank == 1) {
    std::vector<uint8_t> hostResult(kBufBytes, 0);
    ASSERT_EQ(hipSuccess,
              hipMemcpy(hostResult.data(), dDst, kBufBytes, hipMemcpyDeviceToHost));

    for (int ctx = 0; ctx < kNumContexts; ctx++) {
      const size_t base = (size_t)ctx * kSlotStride;
      for (int subSlotIx = 0; subSlotIx < kBlocksPerCtx; subSlotIx++) {
        const int     b       = subSlotIx * kNumContexts + ctx;
        const uint8_t pattern = static_cast<uint8_t>(0x10 + b);
        const size_t  off     = base + (size_t)subSlotIx * kSubSlotBytes;
        for (size_t i = 0; i < kSubSlotBytes; i++) {
          ASSERT_EQ(pattern, hostResult[off + i])
              << "ctx " << ctx << " sub-slot " << subSlotIx
              << " (block " << b << "): byte " << i
              << " mismatched (expected 0x" << std::hex << (int)pattern << ")";
        }
      }
      const size_t tailStart = base + (size_t)kBlocksPerCtx * kSubSlotBytes;
      for (size_t i = tailStart; i < base + kSlotStride; i++) {
        ASSERT_EQ(0u, hostResult[i])
            << "ctx " << ctx << ": byte " << (i - base)
            << " in slot tail was unexpectedly written";
      }
    }
  }
}

// Sweep a matrix of aligned + unaligned transfer sizes through the same
// put kernel; reuses one comm / window pair / signal cell across iters
// (signal monotonically bumped, consumer waits for iter+1).
TEST_F(GinMPIDeviceTests, LargeBuffer_Sweep) {
  if (auto reason = ginProxyTestSkipReason(); !reason.empty())
    GTEST_SKIP() << reason;

  if (!validateTestPrerequisites(/*min_processes=*/2, /*max_processes=*/2))
    GTEST_SKIP() << "Requires exactly 2 ranks";

  ASSERT_EQ(ncclSuccess, createTestCommunicator());
  SKIP_IF_GIN_UNSUPPORTED();
  ncclComm_t  comm   = getActiveCommunicator();
  hipStream_t stream = getActiveStream();

  int rank = -1, nRanks = -1;
  ncclCommUserRank(comm, &rank);
  ncclCommCount(comm, &nRanks);
  ASSERT_EQ(2, nRanks);

  // Aligned + unaligned matrix; the +1 variants force a trailing fragment
  // so RDMA tail-byte handling regressions surface.
  const std::vector<size_t> kSizes = {
      1,
      64,
      4 * 1024,
      4 * 1024 + 1,
      1 * 1024 * 1024,
      4 * 1024 * 1024,
      16 * 1024 * 1024,
      16 * 1024 * 1024 + 1,
  };
  const size_t kMaxBytes = kSizes.back();
  constexpr ncclGinSignal_t kSigIdx = 0;
  constexpr int kPeer = 1;

  // Allocate symmetric src/dst sized for the largest sweep entry.
  void* dSrc = nullptr;
  void* dDst = nullptr;
  ASSERT_MPI_EQ(ncclSuccess, ncclMemAlloc(&dSrc, kMaxBytes));
  ASSERT_MPI_EQ(ncclSuccess, ncclMemAlloc(&dDst, kMaxBytes));
  auto memCleanup = makeScopeGuard([&]() {
    if (dSrc) (void)ncclMemFree(dSrc);
    if (dDst) (void)ncclMemFree(dDst);
  });

  // Register collective windows; reused across all iterations.
  ncclWindow_t srcWin = nullptr, dstWin = nullptr;
  ASSERT_MPI_EQ(ncclSuccess,
                ncclCommWindowRegister(comm, dSrc, kMaxBytes, &srcWin, NCCL_WIN_COLL_SYMMETRIC));
  ASSERT_MPI_EQ(ncclSuccess,
                ncclCommWindowRegister(comm, dDst, kMaxBytes, &dstWin, NCCL_WIN_COLL_SYMMETRIC));
  auto winCleanup = makeScopeGuard([&]() {
    if (srcWin) (void)ncclCommWindowDeregister(comm, srcWin);
    if (dstWin) (void)ncclCommWindowDeregister(comm, dstWin);
  });

  // Bring up GIN with one signal cell; we'll bump it once per iter.
  ncclDevCommRequirements reqs = defaultGinReqs();
  reqs.railGinBarrierCount = 1;
  reqs.ginSignalCount      = 1;
  ncclDevComm devComm{};
  ASSERT_MPI_EQ(ncclSuccess, ncclDevCommCreate(comm, &reqs, &devComm));
  auto devCommCleanup = makeScopeGuard([&]() {
    (void)ncclDevCommDestroy(comm, &devComm);
  });

  // Stage src once: src[i] = i & 0xFF. Distinct bytes mod 256 catch
  // byte-shift / off-by-one regressions in the RDMA path.
  std::vector<uint8_t> hostSrc(kMaxBytes, 0);
  for (size_t i = 0; i < kMaxBytes; i++) hostSrc[i] = static_cast<uint8_t>(i & 0xFF);
  ASSERT_MPI_EQ(hipSuccess, hipMemcpy(dSrc, hostSrc.data(), kMaxBytes, hipMemcpyHostToDevice));

  // Reusable buffers: zero pattern for clearing dst, scratch for verify.
  const std::vector<uint8_t> hostZero(kMaxBytes, 0);
  std::vector<uint8_t> hostResult(kMaxBytes, 0);

  uint64_t signalExpected = 0;
  for (size_t iter = 0; iter < kSizes.size(); iter++) {
    const size_t sz = kSizes[iter];

    // Clear dDst so the previous iter's larger payload doesn't leak into
    // this iter's tail-byte assertions.
    ASSERT_MPI_EQ(hipSuccess, hipMemcpy(dDst, hostZero.data(), kMaxBytes, hipMemcpyHostToDevice));

    MPI_Barrier(MPI_COMM_WORLD);

    // Each iter bumps signal[0] by 1; consumer waits for the cumulative count.
    signalExpected++;
    if (rank == 0) {
      putBasicProducerKernel<<<kGinKernelBlocks, kGinKernelThreads, 0, stream>>>(
          srcWin, /*srcOff=*/0,
          dstWin, /*dstOff=*/0,
          sz, kSigIdx, kPeer, devComm);
    } else {
      putBasicConsumerKernel<<<kGinKernelBlocks, kGinKernelThreads, 0, stream>>>(
          kSigIdx, signalExpected, devComm);
    }
    ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(stream));

    MPI_Barrier(MPI_COMM_WORLD);

    // Rank 1 verifies: payload [0,sz) matches src; tail [sz,kMaxBytes) zero.
    if (rank == 1) {
      ASSERT_EQ(hipSuccess,
                hipMemcpy(hostResult.data(), dDst, kMaxBytes, hipMemcpyDeviceToHost));

      const int payloadCmp = std::memcmp(hostResult.data(), hostSrc.data(), sz);
      ASSERT_EQ(0, payloadCmp)
          << "size=" << sz << ": payload range [0," << sz
          << ") differs from source";

      if (sz < kMaxBytes) {
        const int tailCmp =
          std::memcmp(hostResult.data() + sz, hostZero.data(), kMaxBytes - sz);
        ASSERT_EQ(0, tailCmp)
            << "size=" << sz << ": bytes in [" << sz << "," << kMaxBytes
            << ") were unexpectedly written";
      }
    }
  }
}

// Negative test: with NCCL_GIN_ENABLE=0, ncclDevCommCreate must fail.
TEST_F(GinMPIDeviceTests, Disable_Error) {
  const char* e = std::getenv("NCCL_GIN_ENABLE");
  if (!e || std::strcmp(e, "0") != 0)
    GTEST_SKIP() << "Negative-path test; opt in by setting NCCL_GIN_ENABLE=0";

  if (!validateTestPrerequisites(/*min_processes=*/2, /*max_processes=*/2))
    GTEST_SKIP() << "Requires exactly 2 ranks";

  // Skip ginProxyTestSkipReason: bare comm bring-up does not call into GIN,
  // so the data-path gates don't apply here. Do not SKIP_IF_GIN_UNSUPPORTED:
  // ENABLE=0 leaves globalGinSupport NONE, which is the condition under test.
  ASSERT_EQ(ncclSuccess, createTestCommunicator());
  ncclComm_t comm = getActiveCommunicator();

  // ginSignalCount > 0 + ginConnectionType=FULL forces ncclDevCommCreate to
  // attempt GIN bring-up.
  ncclDevCommRequirements reqs = defaultGinReqs();
  reqs.ginSignalCount = 1;
  ncclDevComm devComm{};
  ncclResult_t r = ncclDevCommCreate(comm, &reqs, &devComm);

  ASSERT_TRUE(r == ncclInvalidUsage || r == ncclInvalidArgument)
      << "ncclDevCommCreate must fail with a request-rejected error when "
         "NCCL_GIN_ENABLE=0; got result " << (int)r;
}

// With an oversized signal pool the runtime should silently clamp to its
// internal max; confirm the data path still works after the clamp.
TEST_F(GinMPIDeviceTests, Invalid_SignalPool) {
  if (auto reason = ginProxyTestSkipReason(); !reason.empty())
    GTEST_SKIP() << reason;

  if (!validateTestPrerequisites(/*min_processes=*/2, /*max_processes=*/2))
    GTEST_SKIP() << "Requires exactly 2 ranks";

  // Opt in with an oversized signal pool (>= 1 GiB) to exercise the clamp.
  const char* env = std::getenv("NCCL_GIN_SIGNAL_POOL_SIZE");
  if (!env || std::strtoull(env, nullptr, 0) < (1ULL << 30))
    GTEST_SKIP() << "Set NCCL_GIN_SIGNAL_POOL_SIZE>=0x40000000 to opt in";

  // If clamp + data path are healthy, the basic put round-trip succeeds.
  runBasicPutSelfCheck();
}

// Counterpart of Invalid_SignalPool for the counter pool.
TEST_F(GinMPIDeviceTests, Invalid_CounterPool) {
  if (auto reason = ginProxyTestSkipReason(); !reason.empty())
    GTEST_SKIP() << reason;

  if (!validateTestPrerequisites(/*min_processes=*/2, /*max_processes=*/2))
    GTEST_SKIP() << "Requires exactly 2 ranks";

  // Opt in with an oversized counter pool (>= 1 GiB).
  const char* env = std::getenv("NCCL_GIN_COUNTER_POOL_SIZE");
  if (!env || std::strtoull(env, nullptr, 0) < (1ULL << 30))
    GTEST_SKIP() << "Set NCCL_GIN_COUNTER_POOL_SIZE>=0x40000000 to opt in";

  runBasicPutSelfCheck();
}

// Run a put round-trip, then explicitly tear the comm down and check
// cleanup returns success. Failure here indicates a leak / unjoined proxy
// thread / undeleased MR or QP somewhere in ncclGinFinalize.
TEST_F(GinMPIDeviceTests, Teardown_NoLeaks) {
  if (auto reason = ginProxyTestSkipReason(); !reason.empty())
    GTEST_SKIP() << reason;

  if (!validateTestPrerequisites(/*min_processes=*/2, /*max_processes=*/2))
    GTEST_SKIP() << "Requires exactly 2 ranks";

  // Inner scope so window/devComm/mem guards fire before we call
  // cleanupTestCommunicator() below (they hold refs to the comm).
  {
    // Setup: comm, stream, geometry.
    ASSERT_EQ(ncclSuccess, createTestCommunicator());
    SKIP_IF_GIN_UNSUPPORTED();
    ncclComm_t  comm   = getActiveCommunicator();
    hipStream_t stream = getActiveStream();

    constexpr size_t          kBufBytes      = 64;
    constexpr ncclGinSignal_t kSigIdx        = 0;
    constexpr int             kPeer          = 1;

    int rank = -1, nRanks = -1;
    ncclCommUserRank(comm, &rank);
    ncclCommCount(comm, &nRanks);
    ASSERT_EQ(2, nRanks);

    // Allocate symmetric src/dst.
    void* dSrc = nullptr;
    void* dDst = nullptr;
    ASSERT_MPI_EQ(ncclSuccess, ncclMemAlloc(&dSrc, kBufBytes));
    ASSERT_MPI_EQ(ncclSuccess, ncclMemAlloc(&dDst, kBufBytes));
    auto memCleanup = makeScopeGuard([&]() {
      if (dSrc) (void)ncclMemFree(dSrc);
      if (dDst) (void)ncclMemFree(dDst);
    });

    // Register collective windows.
    ncclWindow_t srcWin = nullptr, dstWin = nullptr;
    ASSERT_MPI_EQ(ncclSuccess,
                  ncclCommWindowRegister(comm, dSrc, kBufBytes, &srcWin, NCCL_WIN_COLL_SYMMETRIC));
    ASSERT_MPI_EQ(ncclSuccess,
                  ncclCommWindowRegister(comm, dDst, kBufBytes, &dstWin, NCCL_WIN_COLL_SYMMETRIC));
    auto winCleanup = makeScopeGuard([&]() {
      if (srcWin) (void)ncclCommWindowDeregister(comm, srcWin);
      if (dstWin) (void)ncclCommWindowDeregister(comm, dstWin);
    });

    // Bring up GIN (1 signal cell suffices for a single round-trip).
    ncclDevCommRequirements reqs = defaultGinReqs();
    reqs.railGinBarrierCount = 1;
    reqs.ginSignalCount      = 1;
    ncclDevComm devComm{};
    ASSERT_MPI_EQ(ncclSuccess, ncclDevCommCreate(comm, &reqs, &devComm));
    auto devCommCleanup = makeScopeGuard([&]() {
      (void)ncclDevCommDestroy(comm, &devComm);
    });

    MPI_Barrier(MPI_COMM_WORLD);

    // Run a single basic put + waitSignal round-trip.
    if (rank == 0) {
      putBasicProducerKernel<<<kGinKernelBlocks, kGinKernelThreads, 0, stream>>>(
          srcWin, /*srcOff=*/0,
          dstWin, /*dstOff=*/0,
          kBufBytes, kSigIdx, kPeer,
          devComm);
    } else {
      putBasicConsumerKernel<<<kGinKernelBlocks, kGinKernelThreads, 0, stream>>>(
          kSigIdx, /*expectedSignalValue=*/1, devComm);
    }
    ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(stream));

    MPI_Barrier(MPI_COMM_WORLD);
  }  // mem/window/devComm guards fire here while comm is still live.

  // Explicit destroy: success implies ncclGinFinalize ran to completion
  // (proxy thread joined, MR/QP released).
  ASSERT_EQ(ncclSuccess, cleanupTestCommunicator());
  ASSERT_EQ(nullptr, getActiveCommunicator());
  ASSERT_EQ(nullptr, getActiveStream());
}

// Hammer create/destroy in a loop. Catches refcount, mutex, and
// finalize-order regressions that only surface across multiple lifecycles.
TEST_F(GinMPIDeviceTests, Init_Destroy_Stress) {
  if (auto reason = ginProxyTestSkipReason(); !reason.empty())
    GTEST_SKIP() << reason;

  if (!validateTestPrerequisites(/*min_processes=*/2, /*max_processes=*/2))
    GTEST_SKIP() << "Requires exactly 2 ranks";

  constexpr int kIterations = 10;
  for (int i = 0; i < kIterations; ++i) {
    // Fresh comm each iter.
    ASSERT_EQ(ncclSuccess, createTestCommunicator()) << "iter " << i;
    SKIP_IF_GIN_UNSUPPORTED();
    ncclComm_t comm = getActiveCommunicator();

    // Allocate + register a tiny window to actually trigger the GIN
    // connect machinery (not just bare comm bring-up).
    void* d = nullptr;
    ASSERT_MPI_EQ(ncclSuccess, ncclMemAlloc(&d, 64));

    ncclWindow_t win = nullptr;
    ASSERT_MPI_EQ(ncclSuccess,
                  ncclCommWindowRegister(comm, d, 64, &win, NCCL_WIN_COLL_SYMMETRIC));

    MPI_Barrier(MPI_COMM_WORLD);

    // Tear everything down in reverse order before the next iter.
    ASSERT_MPI_EQ(ncclSuccess, ncclCommWindowDeregister(comm, win));
    ASSERT_MPI_EQ(ncclSuccess, ncclMemFree(d));

    ASSERT_EQ(ncclSuccess, cleanupTestCommunicator()) << "iter " << i;
  }
}

// Cross-node alltoall using device-side put. Each rank sends one slot to
// every other rank and waits for nRanks-1 signal increments per iter.
// Sweeps tiny/medium/saturating sizes through the same comm and buffers.
TEST_F(GinMPIDeviceTests, Alltoall_CrossNode) {
  if (auto reason = ginProxyTestSkipReason(); !reason.empty())
    GTEST_SKIP() << reason;
  // Single-node would loopback IB; require real cross-node ranks.
  if (auto reason = crossNodeReason(); !reason.empty())
    GTEST_SKIP() << reason;
  if (!validateTestPrerequisites(/*min_processes=*/2))
    GTEST_SKIP() << "Requires >=2 ranks";

  ASSERT_EQ(ncclSuccess, createTestCommunicator());
  SKIP_IF_GIN_UNSUPPORTED();
  ncclComm_t  comm   = getActiveCommunicator();
  hipStream_t stream = getActiveStream();

  int rank = -1, nRanks = -1;
  ncclCommUserRank(comm, &rank);
  ncclCommCount(comm, &nRanks);

  // Geometry: per-peer slot is sized for the largest sweep entry; smaller
  // counts just use the head of each slot.
  using T = uint32_t;
  static constexpr size_t kCounts[]   = {1, 1u << 10, 1u << 20};
  static constexpr size_t kMaxCount   = 1u << 20;
  const size_t slotStrideBytes        = kMaxCount * sizeof(T);
  const size_t bufBytes               = (size_t)nRanks * slotStrideBytes;
  constexpr ncclGinSignal_t kSigIdx   = 0;

  // Allocate symmetric send/recv buffers (one slot per peer).
  void* dSend = nullptr;
  void* dRecv = nullptr;
  ASSERT_MPI_EQ(ncclSuccess, ncclMemAlloc(&dSend, bufBytes));
  ASSERT_MPI_EQ(ncclSuccess, ncclMemAlloc(&dRecv, bufBytes));
  auto memCleanup = makeScopeGuard([&]() {
    if (dSend) (void)ncclMemFree(dSend);
    if (dRecv) (void)ncclMemFree(dRecv);
  });

  // Register collective windows over send/recv.
  ncclWindow_t sendWin = nullptr, recvWin = nullptr;
  ASSERT_MPI_EQ(ncclSuccess,
                ncclCommWindowRegister(comm, dSend, bufBytes, &sendWin, NCCL_WIN_COLL_SYMMETRIC));
  ASSERT_MPI_EQ(ncclSuccess,
                ncclCommWindowRegister(comm, dRecv, bufBytes, &recvWin, NCCL_WIN_COLL_SYMMETRIC));
  auto winCleanup = makeScopeGuard([&]() {
    if (sendWin) (void)ncclCommWindowDeregister(comm, sendWin);
    if (recvWin) (void)ncclCommWindowDeregister(comm, recvWin);
  });

  // Bring up GIN with one signal cell (cumulative across iters).
  ncclDevCommRequirements reqs = defaultGinReqs();
  reqs.railGinBarrierCount = 1;
  reqs.ginSignalCount      = 1;
  ncclDevComm devComm{};
  ASSERT_MPI_EQ(ncclSuccess, ncclDevCommCreate(comm, &reqs, &devComm));
  auto devCommCleanup = makeScopeGuard([&]() {
    (void)ncclDevCommDestroy(comm, &devComm);
  });

  // Encoding: byte[3] = sender rank, byte[2] = dest rank, byte[1:0] =
  // element index. Lets the receiver decode both source and dest from a slot.
  auto pack = [](int sender, int dest, size_t i) -> T {
    return (T)((((uint32_t)sender & 0xFFu) << 24) |
               (((uint32_t)dest   & 0xFFu) << 16) |
               ((uint32_t)i       & 0xFFFFu));
  };

  // Stage send buffer: slot p contains values addressed to peer p.
  std::vector<T> hostSend((size_t)nRanks * kMaxCount);
  for (int p = 0; p < nRanks; ++p) {
    for (size_t i = 0; i < kMaxCount; ++i) {
      hostSend[(size_t)p * kMaxCount + i] = pack(rank, p, i);
    }
  }
  ASSERT_MPI_EQ(hipSuccess,
                hipMemcpy(dSend, hostSend.data(), bufBytes, hipMemcpyHostToDevice));

  // Cumulative across iters; the signal cell is never reset between iters.
  std::vector<T> hostRecv((size_t)nRanks * kMaxCount);
  uint64_t expectedSignal = 0;

  for (size_t count : kCounts) {
    // Kernel skips p == myRank; fill our self slot locally so verify
    // covers all nRanks rows uniformly.
    ASSERT_MPI_EQ(hipSuccess,
                  hipMemcpyAsync((uint8_t*)dRecv + (size_t)rank * slotStrideBytes,
                                 (uint8_t*)dSend + (size_t)rank * slotStrideBytes,
                                 count * sizeof(T),
                                 hipMemcpyDeviceToDevice,
                                 stream));

    // We expect to receive nRanks-1 signal increments per iter.
    expectedSignal += (uint64_t)(nRanks - 1);

    MPI_Barrier(MPI_COMM_WORLD);

    // Single combined kernel: put to every peer + flush + waitSignal.
    alltoallKernel<<<kGinKernelBlocks, kGinKernelThreads, 0, stream>>>(
        sendWin, recvWin,
        count * sizeof(T),
        nRanks, rank,
        slotStrideBytes,
        kSigIdx, expectedSignal,
        devComm);

    ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(stream));

    MPI_Barrier(MPI_COMM_WORLD);

    // Verify each row of the recv buffer holds the bytes packed by sender r.
    ASSERT_EQ(hipSuccess,
              hipMemcpy(hostRecv.data(), dRecv, bufBytes, hipMemcpyDeviceToHost));
    for (int r = 0; r < nRanks; ++r) {
      for (size_t i = 0; i < count; ++i) {
        T expected = pack(r, rank, i);
        T actual   = hostRecv[(size_t)r * kMaxCount + i];
        ASSERT_EQ(expected, actual)
            << "count=" << count << " sender=" << r << " i=" << i;
      }
    }

    // Hold all ranks here so a fast peer can't start the next iter and
    // overwrite a slow rank's recvbuf before it has verified.
    MPI_Barrier(MPI_COMM_WORLD);
  }
}

// =====================================================================
// Coverage for the new NCCL 2.29.7 GIN device-API features. All run on the
// device-API GIN proxy path with cross-node placement (2 ranks on 2
// nodes). Tests for features that depend on topology/library support that
// may be unavailable skip gracefully rather than fail.
// =====================================================================

// nLsaTeams / ginType / railedGinType via ncclCommQueryProperties (2.29.7).
TEST_F(GinMPIDeviceTests, Properties_NLsaTeams) {
  if (auto reason = ginProxyTestSkipReason(); !reason.empty())
    GTEST_SKIP() << reason;
  if (!validateTestPrerequisites(/*min_processes=*/2, /*max_processes=*/8))
    GTEST_SKIP() << "Requires 2-8 ranks";

  ASSERT_EQ(ncclSuccess, createTestCommunicator());
  SKIP_IF_GIN_UNSUPPORTED();
  ncclComm_t comm = getActiveCommunicator();

  int nRanks = -1;
  ncclCommCount(comm, &nRanks);

  ncclCommProperties_t props = NCCL_COMM_PROPERTIES_INITIALIZER;
  ASSERT_EQ(ncclSuccess, ncclCommQueryProperties(comm, &props));

  // Backend type must match the requested NCCL_GIN_TYPE (proxy / rocshmem-gda / anvil-sdma).
  EXPECT_EQ(requestedGinType(), (int)props.ginType);

  // nLsaTeams = nRanks / lsaSize: >= 1 and must evenly divide nRanks.
  // Skip when the runtime reports nLsaTeams==0 on this configuration.
  if (props.nLsaTeams == 0)
    GTEST_SKIP() << "nLsaTeams reported 0 on this configuration";
  EXPECT_GE(props.nLsaTeams, 1);
  EXPECT_EQ(0, nRanks % props.nLsaTeams)
      << "nRanks=" << nRanks << " not divisible by nLsaTeams=" << props.nLsaTeams;
}

// ginContextCount reported by ncclDevCommCreate is the rounded-up allocation.
TEST_F(GinMPIDeviceTests, GinContextCount_ReportsRoundedUp) {
  if (auto reason = ginProxyTestSkipReason(); !reason.empty())
    GTEST_SKIP() << reason;
  if (!validateTestPrerequisites(/*min_processes=*/2, /*max_processes=*/2))
    GTEST_SKIP() << "Requires exactly 2 ranks";

  ASSERT_EQ(ncclSuccess, createTestCommunicator());
  // RAIL/NONE communicators cannot honor a FULL request. Skip together, then
  // fail the probe create on every rank so a regression is not reported as SKIPPED.
  SKIP_IF_GIN_UNSUPPORTED();
  ncclComm_t comm = getActiveCommunicator();

  ncclDevCommRequirements probeReqs = defaultGinReqs();
  probeReqs.railGinBarrierCount = 1;
  probeReqs.ginContextCount = 1;
  probeReqs.ginSignalCount = 1;
  ncclDevComm probe{};
  ASSERT_MPI_EQ(ncclSuccess, ncclDevCommCreate(comm, &probeReqs, &probe));
  // ncclGinConnectOnce already min-reduces ginCommCount across ranks.
  const int connCount = (int)probe.ginConnectionCount;
  ASSERT_MPI_EQ(ncclSuccess, ncclDevCommDestroy(comm, &probe));
  if (auto reason = mpiCoordinatedSkipReason(
          connCount < 2, "Needs >= 2 GIN connections for the request to round up");
      !reason.empty())
    GTEST_SKIP() << reason;

  const int requested = connCount + 1;
  const int expected = ((requested + connCount - 1) / connCount) * connCount;

  ncclDevCommRequirements reqs = defaultGinReqs();
  reqs.railGinBarrierCount = 1;
  reqs.ginContextCount = requested;
  reqs.ginSignalCount = 1;
  ncclDevComm devComm{};
  ASSERT_MPI_EQ(ncclSuccess, ncclDevCommCreate(comm, &reqs, &devComm));
  auto devCommCleanup = makeScopeGuard([&]() {
    (void)ncclDevCommDestroy(comm, &devComm);
  });

  EXPECT_EQ(connCount, (int)devComm.ginConnectionCount);
  EXPECT_EQ(expected, (int)devComm.ginContextCount)
      << "requested " << requested << " contexts on " << connCount
      << " connection(s); nccl#2301 reports the rounded-up allocation";
  EXPECT_GE((int)devComm.ginContextCount, requested);
  EXPECT_EQ(0, (int)devComm.ginContextCount % connCount);
  EXPECT_GT((int)devComm.ginContextCount, requested);
}

// Exclusive GIN contexts -- reqs.ginExclusiveContexts (2.29.7).
TEST_F(GinMPIDeviceTests, MultiContext_Exclusive) {
  if (auto reason = ginProxyTestSkipReason(); !reason.empty())
    GTEST_SKIP() << reason;
  if (!validateTestPrerequisites(/*min_processes=*/2, /*max_processes=*/2))
    GTEST_SKIP() << "Requires exactly 2 ranks";

  ASSERT_EQ(ncclSuccess, createTestCommunicator());
  SKIP_IF_GIN_UNSUPPORTED();
  ncclComm_t  comm   = getActiveCommunicator();
  hipStream_t stream = getActiveStream();

  int rank = -1, nRanks = -1;
  ncclCommUserRank(comm, &rank);
  ncclCommCount(comm, &nRanks);
  ASSERT_EQ(2, nRanks);

  constexpr int    kNumContexts   = 2;
  constexpr size_t kSlotStride    = 4 * 1024;
  constexpr size_t kTransferBytes = 1 * 1024;
  constexpr size_t kBufBytes      = kNumContexts * kSlotStride;
  constexpr int    kPeer          = 1;

  void* dSrc = nullptr; void* dDst = nullptr;
  ASSERT_MPI_EQ(ncclSuccess, ncclMemAlloc(&dSrc, kBufBytes));
  ASSERT_MPI_EQ(ncclSuccess, ncclMemAlloc(&dDst, kBufBytes));
  auto memCleanup = makeScopeGuard([&]() {
    if (dSrc) (void)ncclMemFree(dSrc);
    if (dDst) (void)ncclMemFree(dDst);
  });

  ncclWindow_t srcWin = nullptr, dstWin = nullptr;
  ASSERT_MPI_EQ(ncclSuccess,
                ncclCommWindowRegister(comm, dSrc, kBufBytes, &srcWin, NCCL_WIN_COLL_SYMMETRIC));
  ASSERT_MPI_EQ(ncclSuccess,
                ncclCommWindowRegister(comm, dDst, kBufBytes, &dstWin, NCCL_WIN_COLL_SYMMETRIC));
  auto winCleanup = makeScopeGuard([&]() {
    if (srcWin) (void)ncclCommWindowDeregister(comm, srcWin);
    if (dstWin) (void)ncclCommWindowDeregister(comm, dstWin);
  });

  ncclDevCommRequirements reqs = defaultGinReqs();
  reqs.ginExclusiveContexts = true;          // <-- feature under test
  reqs.railGinBarrierCount  = 1;
  reqs.ginContextCount      = kNumContexts;
  reqs.ginSignalCount       = kNumContexts;
  ncclDevComm devComm{};
  // Exclusive contexts are carved from the same pool as shared contexts: shared
  // allocations grow from index 0 upward while exclusive ones are reserved from
  // the top down. The pool size is NCCL_GIN_NCONTEXTS (rounded up to the GIN
  // connection count). On a small topology (few connections) the default pool
  // can be fully consumed by shared allocations, leaving none to reserve
  // exclusively. Run with NCCL_GIN_NCONTEXTS large enough to leave headroom
  // (e.g. >= shared usage + ginContextCount; 8 is sufficient on a 2-rank/1-NIC
  // setup). Skip (rather than fail) when the pool has no room on this config.
  ncclResult_t cr = ncclDevCommCreate(comm, &reqs, &devComm);
  if (cr != ncclSuccess)
    GTEST_SKIP() << "Exclusive GIN contexts unavailable on this configuration "
                    "(increase NCCL_GIN_NCONTEXTS for more pool headroom); rc=" << (int)cr;
  auto devCommCleanup = makeScopeGuard([&]() {
    (void)ncclDevCommDestroy(comm, &devComm);
  });

  // The runtime rounds the requested context count up to a multiple of the GIN
  // connection count, so expect ROUNDUP(kNumContexts, ginConnectionCount) rather
  // than an exact match. Kernels below only drive [0, kNumContexts), so extras are harmless.
  const int connCount = (int)devComm.ginConnectionCount;
  const int expectedCtxs = connCount > 0
      ? ((kNumContexts + connCount - 1) / connCount) * connCount
      : kNumContexts;
  ASSERT_EQ(expectedCtxs, (int)devComm.ginContextCount)
      << "exclusive allocation returned " << (int)devComm.ginContextCount
      << " for " << connCount << " connection(s) (requested " << kNumContexts << ")";
  ASSERT_GE((int)devComm.ginContextCount, kNumContexts);

  std::vector<uint8_t> hostSrc(kBufBytes, 0), hostDst(kBufBytes, 0);
  for (int b = 0; b < kNumContexts; b++)
    std::fill_n(hostSrc.begin() + b * kSlotStride, kTransferBytes,
                static_cast<uint8_t>(0x20 + b));
  ASSERT_MPI_EQ(hipSuccess, hipMemcpy(dSrc, hostSrc.data(), kBufBytes, hipMemcpyHostToDevice));
  ASSERT_MPI_EQ(hipSuccess, hipMemcpy(dDst, hostDst.data(), kBufBytes, hipMemcpyHostToDevice));

  MPI_Barrier(MPI_COMM_WORLD);
  if (rank == 0) {
    multiContextProducerKernel<<<kNumContexts, 32, 0, stream>>>(
        srcWin, dstWin, kSlotStride, kTransferBytes, kPeer, devComm);
  } else {
    multiContextConsumerKernel<<<kNumContexts, 32, 0, stream>>>(
        /*expectedSignalValue=*/1, devComm);
  }
  ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(stream));

  if (rank == 1) {
    std::vector<uint8_t> res(kBufBytes, 0);
    ASSERT_EQ(hipSuccess, hipMemcpy(res.data(), dDst, kBufBytes, hipMemcpyDeviceToHost));
    for (int b = 0; b < kNumContexts; b++) {
      const uint8_t pat = static_cast<uint8_t>(0x20 + b);
      const size_t base = (size_t)b * kSlotStride;
      for (size_t i = 0; i < kTransferBytes; i++)
        ASSERT_EQ(pat, res[base + i]) << "ctx " << b << " byte " << i;
    }
  }
}

// VA-based GIN signals -- ncclGin_VASignalInc + waitSignal(window, offset) (2.29.7).
// The other tests use the INDEXED signal API (ncclGin_SignalInc + a pool slot
// index). This one addresses the signal by its virtual address -- a (window,
// offset) pair backed by a user-registered symmetric window -- which drives the
// NCCL_GIN_SIGNAL_TYPE_VA descriptor path instead of NCCL_GIN_SIGNAL_TYPE_INDEXED.
// On the proxy backend the VA signal is emitted as a separate GFD after the
// data put (see gin/proxy/gin_proxy.h), so a successful payload+signal here
// proves the VA signal landed.
__global__ void putVASignalProducerKernel(
    ncclWindow_t srcWin, ncclWindow_t dstWin, size_t bytes,
    ncclWindow_t sigWin, size_t sigOff, int peer,
    struct ncclDevComm devComm) {
  ncclGin gin{devComm, /*ginContext=*/0};
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    gin.put(ncclTeamWorld(devComm), peer,
            dstWin, /*dstOff=*/0,
            srcWin, /*srcOff=*/0,
            bytes,
            ncclGin_VASignalInc{sigWin, sigOff});   // <-- VA signal (window,offset)
  }
  gin.flush(ncclCoopCta());
}

__global__ void putVASignalConsumerKernel(
    ncclWindow_t sigWin, size_t sigOff, uint64_t expectedSignalValue,
    struct ncclDevComm devComm) {
  ncclGin gin{devComm, /*ginContext=*/0};
  gin.waitSignal(ncclCoopCta(), sigWin, sigOff, expectedSignalValue);  // <-- VA wait
}

// waitSignal (at-least) then readSignal for exact post-wait value checks.
__global__ void indexedSignalWaitReadConsumerKernel(
    ncclGinSignal_t sigIdx, uint64_t expected,
    uint64_t* outRead, struct ncclDevComm devComm) {
  ncclGin gin{devComm, /*ginContext=*/0};
  gin.waitSignal(ncclCoopCta(), sigIdx, expected);
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    *outRead = gin.readSignal(sigIdx);
  }
}

__global__ void vaSignalWaitReadConsumerKernel(
    ncclWindow_t sigWin, size_t sigOff, uint64_t expected,
    uint64_t* outRead, struct ncclDevComm devComm) {
  ncclGin gin{devComm, /*ginContext=*/0};
  gin.waitSignal(ncclCoopCta(), sigWin, sigOff, expected);
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    *outRead = gin.readSignal(sigWin, sigOff);
  }
}

// Context-aware VA-signal producer/consumer for VASignal_Put: one block per
// GIN context (ctx = blockIdx.x). Each context owns a payload slot at
// ctx*payloadStride and a distinct VA signal cell at sigOff+ctx*sigStride
// inside the shared sigWin. Dedicated (not the shared putVASignal* kernels,
// which VASignal_StrictOrderingFlag reuses with a fixed signature). Launched
// with 1 block this matches the original single-context behavior.
__global__ void putVAMultiCtxProducerKernel(
    ncclWindow_t srcWin, ncclWindow_t dstWin, size_t bytes, size_t payloadStride,
    ncclWindow_t sigWin, size_t sigOff, size_t sigStride, int peer,
    struct ncclDevComm devComm) {
  const int    ctx  = (int)blockIdx.x;
  const size_t base = (size_t)ctx * payloadStride;
  const size_t so   = sigOff + (size_t)ctx * sigStride;
  ncclGin gin{devComm, ctx};
  if (threadIdx.x == 0) {
    gin.put(ncclTeamWorld(devComm), peer,
            dstWin, base,
            srcWin, base,
            bytes,
            ncclGin_VASignalInc{sigWin, so});   // <-- VA signal (window,offset)
  }
  gin.flush(ncclCoopCta());
}

__global__ void putVAMultiCtxConsumerKernel(
    ncclWindow_t sigWin, size_t sigOff, size_t sigStride, uint64_t expectedSignalValue,
    struct ncclDevComm devComm) {
  const int ctx = (int)blockIdx.x;
  ncclGin gin{devComm, ctx};
  gin.waitSignal(ncclCoopCta(), sigWin, sigOff + (size_t)ctx * sigStride,
                 expectedSignalValue);          // <-- VA wait
}

void GinMPIDeviceTests::runVASignalPut(int nContexts) {
  if (auto reason = ginProxyTestSkipReason(); !reason.empty())
    GTEST_SKIP() << reason;
  if (!validateTestPrerequisites(/*min_processes=*/2, /*max_processes=*/2))
    GTEST_SKIP() << "Requires exactly 2 ranks";

  ASSERT_EQ(ncclSuccess, createTestCommunicator());
  SKIP_IF_GIN_UNSUPPORTED();
  ncclComm_t  comm   = getActiveCommunicator();
  hipStream_t stream = getActiveStream();
  int rank = -1, nRanks = -1;
  ncclCommUserRank(comm, &rank);
  ncclCommCount(comm, &nRanks);
  ASSERT_EQ(2, nRanks);

  constexpr size_t kSlotBytes = 4096;  // per-context payload slot
  constexpr size_t kSigStride = 64;    // per-context 8B VA signal cell
  constexpr size_t kSigOff    = 0;
  constexpr int    kPeer      = 1;
  constexpr uint64_t kExpectedSignal = 1;  // SignalInc from 0 on producer put
  const size_t kBytes    = (size_t)nContexts * kSlotBytes;
  const size_t kSigBytes = (size_t)nContexts * kSigStride;

  // Separate buffers for payload (src/dst) and the VA signal cells.
  void* dSrc = nullptr; void* dDst = nullptr; void* dSig = nullptr;
  ASSERT_MPI_EQ(ncclSuccess, ncclMemAlloc(&dSrc, kBytes));
  ASSERT_MPI_EQ(ncclSuccess, ncclMemAlloc(&dDst, kBytes));
  ASSERT_MPI_EQ(ncclSuccess, ncclMemAlloc(&dSig, kSigBytes));
  auto memCleanup = makeScopeGuard([&]() {
    if (dSrc) (void)ncclMemFree(dSrc);
    if (dDst) (void)ncclMemFree(dDst);
    if (dSig) (void)ncclMemFree(dSig);
  });

  // The VA signal is addressed through its own symmetric window; the payload
  // uses ordinary symmetric windows.
  ncclWindow_t srcWin = nullptr, dstWin = nullptr, sigWin = nullptr;
  ASSERT_MPI_EQ(ncclSuccess,
                ncclCommWindowRegister(comm, dSrc, kBytes, &srcWin, NCCL_WIN_COLL_SYMMETRIC));
  ASSERT_MPI_EQ(ncclSuccess,
                ncclCommWindowRegister(comm, dDst, kBytes, &dstWin, NCCL_WIN_COLL_SYMMETRIC));
  ASSERT_MPI_EQ(ncclSuccess,
                ncclCommWindowRegister(comm, dSig, kSigBytes, &sigWin, NCCL_WIN_COLL_SYMMETRIC));
  auto winCleanup = makeScopeGuard([&]() {
    if (srcWin) (void)ncclCommWindowDeregister(comm, srcWin);
    if (dstWin) (void)ncclCommWindowDeregister(comm, dstWin);
    if (sigWin) (void)ncclCommWindowDeregister(comm, sigWin);
  });

  ncclDevCommRequirements reqs = defaultGinReqs();
  reqs.railGinBarrierCount = 1;
  reqs.ginContextCount     = nContexts;
  reqs.ginSignalCount      = 1;
  ncclDevComm devComm{};
  ASSERT_MPI_EQ(ncclSuccess, ncclDevCommCreate(comm, &reqs, &devComm));
  auto devCommCleanup = makeScopeGuard([&]() {
    (void)ncclDevCommDestroy(comm, &devComm);
  });

  if ((int)devComm.ginContextCount < nContexts) {
    GTEST_SKIP() << "Test requires >= " << nContexts << " GIN contexts, got "
                 << (int)devComm.ginContextCount
                 << " (set NCCL_GIN_NCONTEXTS=" << nContexts << ")";
  }

  // Stage per-context payload; zero the destination and every VA signal cell on
  // every rank (each signal is incremented from 0 -> 1 by its producer put).
  std::vector<uint8_t> hs(kBytes, 0), hd(kBytes, 0), hsig(kSigBytes, 0);
  for (int ctx = 0; ctx < nContexts; ctx++) {
    const size_t base = (size_t)ctx * kSlotBytes;
    for (size_t i = 0; i < kSlotBytes; i++)
      hs[base + i] = static_cast<uint8_t>(0x37 + ((i + ctx) & 0x1F));
  }
  ASSERT_MPI_EQ(hipSuccess, hipMemcpy(dSrc, hs.data(),   kBytes,    hipMemcpyHostToDevice));
  ASSERT_MPI_EQ(hipSuccess, hipMemcpy(dDst, hd.data(),   kBytes,    hipMemcpyHostToDevice));
  ASSERT_MPI_EQ(hipSuccess, hipMemcpy(dSig, hsig.data(), kSigBytes, hipMemcpyHostToDevice));

  MPI_Barrier(MPI_COMM_WORLD);
  if (rank == 0)
    putVAMultiCtxProducerKernel<<<nContexts, kGinKernelThreads, 0, stream>>>(
        srcWin, dstWin, kSlotBytes, kSlotBytes, sigWin, kSigOff, kSigStride, kPeer, devComm);
  else
    putVAMultiCtxConsumerKernel<<<nContexts, kGinKernelThreads, 0, stream>>>(
        sigWin, kSigOff, kSigStride, kExpectedSignal, devComm);
  ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(stream));

  {
    std::vector<uint8_t> r(kBytes, 0);
    hipError_t hipErr = hipSuccess;
    if (rank == 1)
      hipErr = hipMemcpy(r.data(), dDst, kBytes, hipMemcpyDeviceToHost);
    ASSERT_MPI_HIP_OK_ON_RANK(rank, 1, hipErr);
    ASSERT_MPI_BUFFER_EQ_ON_RANK(rank, 1, hs, r);
  }
}

TEST_F(GinMPIDeviceTests, VASignal_Put) {
  runVASignalPut(/*nContexts=*/1);
}

TEST_F(GinMPIDeviceTests, VASignal_Put_MultiContext) {
  int n = ginEnvContextCount();
  if (n == 0) GTEST_SKIP() << "Set NCCL_GIN_NCONTEXTS>1 to run the multi-context variant";
  runVASignalPut(n);
}

// ---------------------------------------------------------------------------
// Phase-1 signal coverage (NCCL device GIN API gaps vs GinDeviceMPITests)
// ---------------------------------------------------------------------------

__global__ void putVASignalAddProducerKernel(
    ncclWindow_t srcWin, ncclWindow_t dstWin, size_t bytes,
    ncclWindow_t sigWin, size_t sigOff, uint64_t addend, int peer,
    struct ncclDevComm devComm) {
  ncclGin gin{devComm, /*ginContext=*/0};
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    gin.put(ncclTeamWorld(devComm), peer,
            dstWin, /*dstOff=*/0,
            srcWin, /*srcOff=*/0,
            bytes,
            ncclGin_VASignalAdd{sigWin, sigOff, addend});
  }
  gin.flush(ncclCoopCta());
}

__global__ void vaSignalOnlyIncProducerKernel(
    ncclWindow_t sigWin, size_t sigOff, int peer, struct ncclDevComm devComm) {
  ncclGin gin{devComm, /*ginContext=*/0};
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    gin.signal(ncclTeamWorld(devComm), peer, ncclGin_VASignalInc{sigWin, sigOff});
  }
  gin.flush(ncclCoopCta());
}

__global__ void vaSignalOnlyAddProducerKernel(
    ncclWindow_t sigWin, size_t sigOff, uint64_t addend, int peer, struct ncclDevComm devComm) {
  ncclGin gin{devComm, /*ginContext=*/0};
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    gin.signal(ncclTeamWorld(devComm), peer, ncclGin_VASignalAdd{sigWin, sigOff, addend});
  }
  gin.flush(ncclCoopCta());
}

__global__ void indexedSignalOnlyAddProducerKernel(
    ncclGinSignal_t sigIdx, uint64_t addend, int peer, struct ncclDevComm devComm) {
  ncclGin gin{devComm, /*ginContext=*/0};
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    gin.signal(ncclTeamWorld(devComm), peer, ncclGin_SignalAdd{sigIdx, addend});
  }
  gin.flush(ncclCoopCta());
}

__global__ void vaSignalReadResetConsumerKernel(
    ncclWindow_t sigWin, size_t sigOff, uint64_t expected,
    uint64_t* outRead, uint64_t* outAfterReset, struct ncclDevComm devComm) {
  ncclGin gin{devComm, /*ginContext=*/0};
  gin.waitSignal(ncclCoopCta(), sigWin, sigOff, expected);
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    *outRead = gin.readSignal(sigWin, sigOff);
    gin.resetSignal(sigWin, sigOff);
    *outAfterReset = gin.readSignal(sigWin, sigOff);
  }
}

__global__ void indexedSignalReadResetConsumerKernel(
    ncclGinSignal_t sigIdx, uint64_t expected,
    uint64_t* outRead, uint64_t* outAfterReset, struct ncclDevComm devComm) {
  ncclGin gin{devComm, /*ginContext=*/0};
  gin.waitSignal(ncclCoopCta(), sigIdx, expected);
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    *outRead = gin.readSignal(sigIdx);
    gin.resetSignal(sigIdx);
    *outAfterReset = gin.readSignal(sigIdx);
  }
}

__global__ void putValueSignalAddProducerKernel(
    ncclWindow_t dstWin, size_t dstOff, uint64_t value,
    ncclGinSignal_t sigIdx, uint64_t addend, int peer, struct ncclDevComm devComm) {
  ncclGin gin{devComm, /*ginContext=*/0};
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    gin.putValue<uint64_t>(ncclTeamWorld(devComm), peer,
                           dstWin, dstOff, value,
                           ncclGin_SignalAdd{sigIdx, addend});
  }
  gin.flush(ncclCoopCta());
}

__global__ void signalIncRepeatProducerKernel(
    ncclGinSignal_t sigIdx, int nSignals, int peer, struct ncclDevComm devComm) {
  ncclGin gin{devComm, /*ginContext=*/0};
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    auto team = ncclTeamWorld(devComm);
    for (int i = 0; i < nSignals; ++i) {
      gin.signal(team, peer, ncclGin_SignalInc{sigIdx});
    }
  }
  gin.flush(ncclCoopCta());
}

__global__ void signalAddOnceProducerKernel(
    ncclGinSignal_t sigIdx, uint64_t addend, int peer, struct ncclDevComm devComm) {
  ncclGin gin{devComm, /*ginContext=*/0};
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    gin.signal(ncclTeamWorld(devComm), peer, ncclGin_SignalAdd{sigIdx, addend});
  }
  gin.flush(ncclCoopCta());
}

__global__ void signalWaitReadLow32BitsConsumerKernel(
    ncclGinSignal_t sigIdx, uint64_t least, int bits, uint64_t* outRead,
    struct ncclDevComm devComm) {
  ncclGin gin{devComm, /*ginContext=*/0};
  gin.waitSignal(ncclCoopCta(), sigIdx, least, bits);
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    *outRead = gin.readSignal(sigIdx, bits);
  }
}

__global__ void signalShadowPtrKernel(
    ncclGinSignal_t sigIdx, uint64_t bumpAmount, uint64_t* outInitial, uint64_t* outAfterBump,
    struct ncclDevComm devComm) {
  ncclGin gin{devComm, /*ginContext=*/0};
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    uint64_t* shadow = gin.getSignalShadowPtr(sigIdx);
    *outInitial = *shadow;
    gin.increaseSignalShadow(sigIdx, bumpAmount);
    *outAfterBump = *shadow;
  }
}

__global__ void indexedSignalResetOnlyKernel(
    ncclGinSignal_t sigIdx, struct ncclDevComm devComm) {
  ncclGin gin{devComm, /*ginContext=*/0};
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    gin.resetSignal(sigIdx);
  }
}

// gin.signal() with VA Inc/Add and indexed SignalAdd (no payload GFDs).
TEST_F(GinMPIDeviceTests, VASignal_NoPayload_IncAndAdd) {
  if (auto reason = ginProxyTestSkipReason(); !reason.empty())
    GTEST_SKIP() << reason;
  if (!validateTestPrerequisites(/*min_processes=*/2, /*max_processes=*/2))
    GTEST_SKIP() << "Requires exactly 2 ranks";

  ASSERT_EQ(ncclSuccess, createTestCommunicator());
  SKIP_IF_GIN_UNSUPPORTED();
  ncclComm_t  comm   = getActiveCommunicator();
  hipStream_t stream = getActiveStream();
  int rank = -1, nRanks = -1;
  ncclCommUserRank(comm, &rank);
  ncclCommCount(comm, &nRanks);
  ASSERT_EQ(2, nRanks);

  constexpr size_t kSigBytes = 64;
  constexpr size_t kSigOff   = 0;
  constexpr ncclGinSignal_t kSigIdx = 1;
  constexpr int kPeer = 1;
  constexpr uint64_t kPhaseAExpected = 1;   // VA SignalInc: 0 -> 1
  constexpr uint64_t kPhaseBAddend   = 7;
  constexpr uint64_t kPhaseCAddend   = 3;

  void* dSig = nullptr;
  ASSERT_MPI_EQ(ncclSuccess, ncclMemAlloc(&dSig, kSigBytes));
  auto memCleanup = makeScopeGuard([&]() {
    if (dSig) (void)ncclMemFree(dSig);
  });

  ncclWindow_t sigWin = nullptr;
  ASSERT_MPI_EQ(ncclSuccess,
                ncclCommWindowRegister(comm, dSig, kSigBytes, &sigWin,
                                       NCCL_WIN_COLL_SYMMETRIC | NCCL_WIN_STRICT_ORDERING));
  auto winCleanup = makeScopeGuard([&]() {
    if (sigWin) (void)ncclCommWindowDeregister(comm, sigWin);
  });

  ncclDevCommRequirements reqs = defaultGinReqs();
  reqs.railGinBarrierCount = 1;
  reqs.ginSignalCount      = 2;
  ncclDevComm devComm{};
  ASSERT_MPI_EQ(ncclSuccess, ncclDevCommCreate(comm, &reqs, &devComm));
  auto devCommCleanup = makeScopeGuard([&]() {
    (void)ncclDevCommDestroy(comm, &devComm);
  });

  std::vector<uint8_t> z(kSigBytes, 0);
  ASSERT_MPI_EQ(hipSuccess, hipMemcpy(dSig, z.data(), kSigBytes, hipMemcpyHostToDevice));

  void* dOut = nullptr;
  ASSERT_MPI_EQ(hipSuccess, hipMalloc(&dOut, sizeof(uint64_t)));
  auto outCleanup = makeScopeGuard([&]() {
    if (dOut) (void)hipFree(dOut);
  });

  // Phase A: VA signal-only Inc (0 -> 1).
  MPI_Barrier(MPI_COMM_WORLD);
  ASSERT_MPI_EQ(hipSuccess, hipMemset(dOut, 0, sizeof(uint64_t)));
  if (rank == 0)
    vaSignalOnlyIncProducerKernel<<<kGinKernelBlocks, kGinKernelThreads, 0, stream>>>(sigWin, kSigOff, kPeer, devComm);
  else
    vaSignalWaitReadConsumerKernel<<<kGinKernelBlocks, kGinKernelThreads, 0, stream>>>(
        sigWin, kSigOff, kPhaseAExpected, (uint64_t*)dOut, devComm);
  ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(stream));
  {
    uint64_t readVal = 0;
    hipError_t hipErr = hipSuccess;
    if (rank == 1)
      hipErr = hipMemcpy(&readVal, dOut, sizeof(readVal), hipMemcpyDeviceToHost);
    ASSERT_MPI_HIP_OK_ON_RANK(rank, 1, hipErr);
    ASSERT_MPI_EQ_ON_RANK(rank, 1, kPhaseAExpected, readVal);
  }

  ASSERT_MPI_EQ(hipSuccess, hipMemset(dSig, 0, kSigBytes));

  // Phase B: VA signal-only Add (0 -> kPhaseBAddend).
  ASSERT_MPI_EQ(hipSuccess, hipMemset(dOut, 0, sizeof(uint64_t)));
  if (rank == 0)
    vaSignalOnlyAddProducerKernel<<<kGinKernelBlocks, kGinKernelThreads, 0, stream>>>(
        sigWin, kSigOff, kPhaseBAddend, kPeer, devComm);
  else
    vaSignalWaitReadConsumerKernel<<<kGinKernelBlocks, kGinKernelThreads, 0, stream>>>(
        sigWin, kSigOff, kPhaseBAddend, (uint64_t*)dOut, devComm);
  ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(stream));
  {
    uint64_t readVal = 0;
    hipError_t hipErr = hipSuccess;
    if (rank == 1)
      hipErr = hipMemcpy(&readVal, dOut, sizeof(readVal), hipMemcpyDeviceToHost);
    ASSERT_MPI_HIP_OK_ON_RANK(rank, 1, hipErr);
    ASSERT_MPI_EQ_ON_RANK(rank, 1, kPhaseBAddend, readVal);
  }

  // Phase C: indexed signal-only SignalAdd (pool cell 1: 0 -> kPhaseCAddend).
  ASSERT_MPI_EQ(hipSuccess, hipMemset(dOut, 0, sizeof(uint64_t)));
  if (rank == 0)
    indexedSignalOnlyAddProducerKernel<<<kGinKernelBlocks, kGinKernelThreads, 0, stream>>>(
        kSigIdx, kPhaseCAddend, kPeer, devComm);
  else
    indexedSignalWaitReadConsumerKernel<<<kGinKernelBlocks, kGinKernelThreads, 0, stream>>>(
        kSigIdx, kPhaseCAddend, (uint64_t*)dOut, devComm);
  ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(stream));
  {
    uint64_t readVal = 0;
    hipError_t hipErr = hipSuccess;
    if (rank == 1)
      hipErr = hipMemcpy(&readVal, dOut, sizeof(readVal), hipMemcpyDeviceToHost);
    ASSERT_MPI_HIP_OK_ON_RANK(rank, 1, hipErr);
    ASSERT_MPI_EQ_ON_RANK(rank, 1, kPhaseCAddend, readVal);
  }
}

// readSignal / resetSignal for VA and indexed pool cells.
TEST_F(GinMPIDeviceTests, VASignal_ReadAndReset) {
  if (auto reason = ginProxyTestSkipReason(); !reason.empty())
    GTEST_SKIP() << reason;
  if (!validateTestPrerequisites(/*min_processes=*/2, /*max_processes=*/2))
    GTEST_SKIP() << "Requires exactly 2 ranks";

  ASSERT_EQ(ncclSuccess, createTestCommunicator());
  SKIP_IF_GIN_UNSUPPORTED();
  ncclComm_t  comm   = getActiveCommunicator();
  hipStream_t stream = getActiveStream();
  int rank = -1, nRanks = -1;
  ncclCommUserRank(comm, &rank);
  ncclCommCount(comm, &nRanks);
  ASSERT_EQ(2, nRanks);

  constexpr size_t kBytes    = 4096;
  constexpr size_t kSigBytes = 64;
  constexpr size_t kSigOff   = 8;   // non-zero, 8-byte aligned VA signal cell
  constexpr ncclGinSignal_t kSigIdx = 1;
  constexpr uint64_t kVaAddend = 5;
  constexpr uint64_t kIdxAddend = 9;
  constexpr uint64_t kIdxPutIncAddend = kIdxAddend - 1;  // put SignalInc + one SignalAdd
  constexpr uint64_t kResetExpected = 0;
  constexpr int kPeer = 1;

  void* dSrc = nullptr;
  void* dDst = nullptr;
  void* dSig = nullptr;
  void* dOut = nullptr;
  ASSERT_MPI_EQ(ncclSuccess, ncclMemAlloc(&dSrc, kBytes));
  ASSERT_MPI_EQ(ncclSuccess, ncclMemAlloc(&dDst, kBytes));
  ASSERT_MPI_EQ(ncclSuccess, ncclMemAlloc(&dSig, kSigBytes));
  ASSERT_MPI_EQ(hipSuccess, hipMalloc(&dOut, 2 * sizeof(uint64_t)));
  auto memCleanup = makeScopeGuard([&]() {
    if (dSrc) (void)ncclMemFree(dSrc);
    if (dDst) (void)ncclMemFree(dDst);
    if (dSig) (void)ncclMemFree(dSig);
    if (dOut) (void)hipFree(dOut);
  });

  ncclWindow_t srcWin = nullptr, dstWin = nullptr, sigWin = nullptr;
  ASSERT_MPI_EQ(ncclSuccess,
                ncclCommWindowRegister(comm, dSrc, kBytes, &srcWin, NCCL_WIN_COLL_SYMMETRIC));
  ASSERT_MPI_EQ(ncclSuccess,
                ncclCommWindowRegister(comm, dDst, kBytes, &dstWin, NCCL_WIN_COLL_SYMMETRIC));
  ASSERT_MPI_EQ(ncclSuccess,
                ncclCommWindowRegister(comm, dSig, kSigBytes, &sigWin,
                                       NCCL_WIN_COLL_SYMMETRIC | NCCL_WIN_STRICT_ORDERING));
  auto winCleanup = makeScopeGuard([&]() {
    if (srcWin) (void)ncclCommWindowDeregister(comm, srcWin);
    if (dstWin) (void)ncclCommWindowDeregister(comm, dstWin);
    if (sigWin) (void)ncclCommWindowDeregister(comm, sigWin);
  });

  ncclDevCommRequirements reqs = defaultGinReqs();
  reqs.railGinBarrierCount = 1;
  reqs.ginSignalCount      = 2;
  ncclDevComm devComm{};
  ASSERT_MPI_EQ(ncclSuccess, ncclDevCommCreate(comm, &reqs, &devComm));
  auto devCommCleanup = makeScopeGuard([&]() {
    (void)ncclDevCommDestroy(comm, &devComm);
  });

  std::vector<uint8_t> hs(kBytes, 0), hd(kBytes, 0), hsig(kSigBytes, 0);
  for (size_t i = 0; i < kBytes; i++) hs[i] = static_cast<uint8_t>(0x11 + (i & 0x0F));
  ASSERT_MPI_EQ(hipSuccess, hipMemcpy(dSrc, hs.data(), kBytes, hipMemcpyHostToDevice));
  ASSERT_MPI_EQ(hipSuccess, hipMemcpy(dDst, hd.data(), kBytes, hipMemcpyHostToDevice));
  ASSERT_MPI_EQ(hipSuccess, hipMemcpy(dSig, hsig.data(), kSigBytes, hipMemcpyHostToDevice));
  ASSERT_MPI_EQ(hipSuccess, hipMemset(dOut, 0, 2 * sizeof(uint64_t)));

  // VA: put + VASignalAdd (STRICT_ORDERING, non-zero sigOff), read/reset, payload check.
  MPI_Barrier(MPI_COMM_WORLD);
  if (rank == 0) {
    putVASignalAddProducerKernel<<<kGinKernelBlocks, kGinKernelThreads, 0, stream>>>(
        srcWin, dstWin, kBytes, sigWin, kSigOff, kVaAddend, kPeer, devComm);
  } else {
    vaSignalReadResetConsumerKernel<<<kGinKernelBlocks, kGinKernelThreads, 0, stream>>>(
        sigWin, kSigOff, kVaAddend, (uint64_t*)dOut, (uint64_t*)dOut + 1, devComm);
  }
  ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(stream));

  {
    uint64_t hostOut[2] = {0, 0};
    hipError_t hipErr = hipSuccess;
    if (rank == 1)
      hipErr = hipMemcpy(hostOut, dOut, sizeof(hostOut), hipMemcpyDeviceToHost);
    ASSERT_MPI_HIP_OK_ON_RANK(rank, 1, hipErr);
    ASSERT_MPI_EQ_ON_RANK(rank, 1, kVaAddend, hostOut[0]);
    ASSERT_MPI_EQ_ON_RANK(rank, 1, kResetExpected, hostOut[1]);
  }
  {
    std::vector<uint8_t> r(kBytes, 0);
    hipError_t hipErr = hipSuccess;
    if (rank == 1)
      hipErr = hipMemcpy(r.data(), dDst, kBytes, hipMemcpyDeviceToHost);
    ASSERT_MPI_HIP_OK_ON_RANK(rank, 1, hipErr);
    ASSERT_MPI_BUFFER_EQ_ON_RANK(rank, 1, hs, r);
  }

  // Indexed: put + SignalAdd, then read/reset on consumer.
  ASSERT_MPI_EQ(hipSuccess, hipMemset(dOut, 0, 2 * sizeof(uint64_t)));
  if (rank == 0) {
    putBasicProducerKernel<<<kGinKernelBlocks, kGinKernelThreads, 0, stream>>>(
        srcWin, 0, dstWin, 0, kBytes, kSigIdx, kPeer, devComm);
    signalAddOnceProducerKernel<<<kGinKernelBlocks, kGinKernelThreads, 0, stream>>>(
        kSigIdx, kIdxPutIncAddend, kPeer, devComm);
  } else {
    indexedSignalReadResetConsumerKernel<<<kGinKernelBlocks, kGinKernelThreads, 0, stream>>>(
        kSigIdx, kIdxAddend, (uint64_t*)dOut, (uint64_t*)dOut + 1, devComm);
  }
  ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(stream));

  {
    uint64_t hostOut[2] = {0, 0};
    hipError_t hipErr = hipSuccess;
    if (rank == 1)
      hipErr = hipMemcpy(hostOut, dOut, sizeof(hostOut), hipMemcpyDeviceToHost);
    ASSERT_MPI_HIP_OK_ON_RANK(rank, 1, hipErr);
    ASSERT_MPI_EQ_ON_RANK(rank, 1, kIdxAddend, hostOut[0]);
    ASSERT_MPI_EQ_ON_RANK(rank, 1, kResetExpected, hostOut[1]);
  }
}

// putValue + ncclGin_SignalAdd (variable addend, not Inc).
TEST_F(GinMPIDeviceTests, SignalAdd_PutValue) {
  if (auto reason = ginProxyTestSkipReason(); !reason.empty())
    GTEST_SKIP() << reason;
  if (!validateTestPrerequisites(/*min_processes=*/2, /*max_processes=*/2))
    GTEST_SKIP() << "Requires exactly 2 ranks";

  ASSERT_EQ(ncclSuccess, createTestCommunicator());
  SKIP_IF_GIN_UNSUPPORTED();
  ncclComm_t  comm   = getActiveCommunicator();
  hipStream_t stream = getActiveStream();
  int rank = -1, nRanks = -1;
  ncclCommUserRank(comm, &rank);
  ncclCommCount(comm, &nRanks);
  ASSERT_EQ(2, nRanks);

  constexpr size_t   kBufBytes = 4 * 1024;
  constexpr size_t   kDstOff   = 512;
  constexpr uint64_t kValue    = 0xA5A5A5A5A5A5A5A5ULL;
  constexpr ncclGinSignal_t kSigIdx = 1;
  constexpr uint64_t kAddend = 5;
  constexpr int kPeer = 1;

  void* dDst = nullptr;
  ASSERT_MPI_EQ(ncclSuccess, ncclMemAlloc(&dDst, kBufBytes));
  auto memCleanup = makeScopeGuard([&]() {
    if (dDst) (void)ncclMemFree(dDst);
  });

  ncclWindow_t dstWin = nullptr;
  ASSERT_MPI_EQ(ncclSuccess,
                ncclCommWindowRegister(comm, dDst, kBufBytes, &dstWin, NCCL_WIN_COLL_SYMMETRIC));
  auto winCleanup = makeScopeGuard([&]() {
    if (dstWin) (void)ncclCommWindowDeregister(comm, dstWin);
  });

  ncclDevCommRequirements reqs = defaultGinReqs();
  reqs.railGinBarrierCount = 1;
  reqs.ginSignalCount      = 2;
  ncclDevComm devComm{};
  ASSERT_MPI_EQ(ncclSuccess, ncclDevCommCreate(comm, &reqs, &devComm));
  auto devCommCleanup = makeScopeGuard([&]() {
    (void)ncclDevCommDestroy(comm, &devComm);
  });

  std::vector<uint8_t> hostDst(kBufBytes, 0);
  ASSERT_MPI_EQ(hipSuccess, hipMemcpy(dDst, hostDst.data(), kBufBytes, hipMemcpyHostToDevice));

  MPI_Barrier(MPI_COMM_WORLD);
  if (rank == 0) {
    putValueSignalAddProducerKernel<<<kGinKernelBlocks, kGinKernelThreads, 0, stream>>>(
        dstWin, kDstOff, kValue, kSigIdx, kAddend, kPeer, devComm);
  } else {
    putBasicConsumerKernel<<<kGinKernelBlocks, kGinKernelThreads, 0, stream>>>(kSigIdx, kAddend, devComm);
  }
  ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(stream));

  {
    std::vector<uint8_t> hostResult(kBufBytes, 0);
    hipError_t hipErr = hipSuccess;
    uint64_t got = 0;
    if (rank == 1) {
      hipErr = hipMemcpy(hostResult.data(), dDst, kBufBytes, hipMemcpyDeviceToHost);
      std::memcpy(&got, hostResult.data() + kDstOff, sizeof(got));
    }
    ASSERT_MPI_HIP_OK_ON_RANK(rank, 1, hipErr);
    ASSERT_MPI_EQ_ON_RANK(rank, 1, kValue, got);
  }
}

// SignalInc repetition, optional Inc/Add mixing, recovery via resetSignal.
TEST_F(GinMPIDeviceTests, SignalInc_MixingRule) {
  if (auto reason = ginProxyTestSkipReason(); !reason.empty())
    GTEST_SKIP() << reason;
  if (!validateTestPrerequisites(/*min_processes=*/2, /*max_processes=*/2))
    GTEST_SKIP() << "Requires exactly 2 ranks";

  ASSERT_EQ(ncclSuccess, createTestCommunicator());
  SKIP_IF_GIN_UNSUPPORTED();
  ncclComm_t  comm   = getActiveCommunicator();
  hipStream_t stream = getActiveStream();
  int rank = -1, nRanks = -1;
  ncclCommUserRank(comm, &rank);
  ncclCommCount(comm, &nRanks);
  ASSERT_EQ(2, nRanks);

  constexpr ncclGinSignal_t kSigIdx = 1;
  constexpr int kPeer = 1;
  constexpr int kIncRepeatCount = 2;
  constexpr uint64_t kPhase1Expected = kIncRepeatCount;
  constexpr uint64_t kPhase2Addend   = 5;
  constexpr uint64_t kPhase2Expected = kPhase1Expected + kPhase2Addend;
  constexpr uint64_t kPhase3Addend   = 10;
  constexpr uint64_t kPhase3Expected = kPhase3Addend;
  constexpr int kResetKernelBlocks  = 1;
  constexpr int kResetKernelThreads = 1;

  ncclDevCommRequirements reqs = defaultGinReqs();
  reqs.railGinBarrierCount = 1;
  reqs.ginSignalCount      = 2;
  ncclDevComm devComm{};
  ASSERT_MPI_EQ(ncclSuccess, ncclDevCommCreate(comm, &reqs, &devComm));
  auto devCommCleanup = makeScopeGuard([&]() {
    (void)ncclDevCommDestroy(comm, &devComm);
  });

  void* dOut = nullptr;
  ASSERT_MPI_EQ(hipSuccess, hipMalloc(&dOut, sizeof(uint64_t)));
  auto outCleanup = makeScopeGuard([&]() {
    if (dOut) (void)hipFree(dOut);
  });

  // P1: consecutive SignalInc -> signal cell reaches kPhase1Expected.
  MPI_Barrier(MPI_COMM_WORLD);
  ASSERT_MPI_EQ(hipSuccess, hipMemset(dOut, 0, sizeof(uint64_t)));
  if (rank == 0)
    signalIncRepeatProducerKernel<<<kGinKernelBlocks, kGinKernelThreads, 0, stream>>>(
        kSigIdx, kIncRepeatCount, kPeer, devComm);
  else
    indexedSignalWaitReadConsumerKernel<<<kGinKernelBlocks, kGinKernelThreads, 0, stream>>>(
        kSigIdx, kPhase1Expected, (uint64_t*)dOut, devComm);
  ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(stream));
  {
    uint64_t readVal = 0;
    hipError_t hipErr = hipSuccess;
    if (rank == 1)
      hipErr = hipMemcpy(&readVal, dOut, sizeof(readVal), hipMemcpyDeviceToHost);
    ASSERT_MPI_HIP_OK_ON_RANK(rank, 1, hipErr);
    ASSERT_MPI_EQ_ON_RANK(rank, 1, kPhase1Expected, readVal);
  }

  // P2: SignalAdd without reset (NCCL spec forbids mixing; RCCL may allow).
  ASSERT_MPI_EQ(hipSuccess, hipMemset(dOut, 0, sizeof(uint64_t)));
  if (rank == 0)
    signalAddOnceProducerKernel<<<kGinKernelBlocks, kGinKernelThreads, 0, stream>>>(
        kSigIdx, kPhase2Addend, kPeer, devComm);
  else
    indexedSignalWaitReadConsumerKernel<<<kGinKernelBlocks, kGinKernelThreads, 0, stream>>>(
        kSigIdx, kPhase2Expected, (uint64_t*)dOut, devComm);
  ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(stream));
  {
    uint64_t readVal = 0;
    hipError_t hipErr = hipSuccess;
    if (rank == 1)
      hipErr = hipMemcpy(&readVal, dOut, sizeof(readVal), hipMemcpyDeviceToHost);
    ASSERT_MPI_HIP_OK_ON_RANK(rank, 1, hipErr);
    ASSERT_MPI_EQ_ON_RANK(rank, 1, kPhase2Expected, readVal);
  }

  // P3: reset on consumer, then Add-only sequence must land at absolute kPhase3Expected.
  if (rank == 1)
    indexedSignalResetOnlyKernel<<<kResetKernelBlocks, kResetKernelThreads, 0, stream>>>(
        kSigIdx, devComm);
  ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(stream));

  ASSERT_MPI_EQ(hipSuccess, hipMemset(dOut, 0, sizeof(uint64_t)));
  if (rank == 0)
    signalAddOnceProducerKernel<<<kGinKernelBlocks, kGinKernelThreads, 0, stream>>>(
        kSigIdx, kPhase3Addend, kPeer, devComm);
  else
    indexedSignalWaitReadConsumerKernel<<<kGinKernelBlocks, kGinKernelThreads, 0, stream>>>(
        kSigIdx, kPhase3Expected, (uint64_t*)dOut, devComm);
  ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(stream));
  {
    uint64_t readVal = 0;
    hipError_t hipErr = hipSuccess;
    if (rank == 1)
      hipErr = hipMemcpy(&readVal, dOut, sizeof(readVal), hipMemcpyDeviceToHost);
    ASSERT_MPI_HIP_OK_ON_RANK(rank, 1, hipErr);
    ASSERT_MPI_EQ_ON_RANK(rank, 1, kPhase3Expected, readVal);
  }
}

// waitSignal/readSignal(..., bits=32): masked low-32-bit compare and readback.
TEST_F(GinMPIDeviceTests, Signal_WaitRead_Low32Bits) {
  if (auto reason = ginProxyTestSkipReason(); !reason.empty())
    GTEST_SKIP() << reason;
  if (!validateTestPrerequisites(/*min_processes=*/2, /*max_processes=*/2))
    GTEST_SKIP() << "Requires exactly 2 ranks";

  ASSERT_EQ(ncclSuccess, createTestCommunicator());
  SKIP_IF_GIN_UNSUPPORTED();
  ncclComm_t  comm   = getActiveCommunicator();
  hipStream_t stream = getActiveStream();
  int rank = -1, nRanks = -1;
  ncclCommUserRank(comm, &rank);
  ncclCommCount(comm, &nRanks);
  ASSERT_EQ(2, nRanks);

  constexpr ncclGinSignal_t kSigIdx = 1;
  constexpr int kPeer = 1;
  constexpr uint64_t kLargeAdd = 0x100000002ULL;
  constexpr uint64_t kLeast32  = 2;
  constexpr int kBits = 32;

  ncclDevCommRequirements reqs = defaultGinReqs();
  reqs.railGinBarrierCount = 1;
  reqs.ginSignalCount      = 2;
  ncclDevComm devComm{};
  ASSERT_MPI_EQ(ncclSuccess, ncclDevCommCreate(comm, &reqs, &devComm));
  auto devCommCleanup = makeScopeGuard([&]() {
    (void)ncclDevCommDestroy(comm, &devComm);
  });

  void* dOut = nullptr;
  ASSERT_MPI_EQ(hipSuccess, hipMalloc(&dOut, sizeof(uint64_t)));
  auto outCleanup = makeScopeGuard([&]() {
    if (dOut) (void)hipFree(dOut);
  });
  ASSERT_MPI_EQ(hipSuccess, hipMemset(dOut, 0, sizeof(uint64_t)));

  MPI_Barrier(MPI_COMM_WORLD);
  if (rank == 0)
    signalAddOnceProducerKernel<<<kGinKernelBlocks, kGinKernelThreads, 0, stream>>>(kSigIdx, kLargeAdd, kPeer, devComm);
  else
    signalWaitReadLow32BitsConsumerKernel<<<kGinKernelBlocks, kGinKernelThreads, 0, stream>>>(
        kSigIdx, kLeast32, kBits, (uint64_t*)dOut, devComm);
  ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(stream));

  {
    uint64_t readVal = 0;
    hipError_t hipErr = hipSuccess;
    if (rank == 1)
      hipErr = hipMemcpy(&readVal, dOut, sizeof(readVal), hipMemcpyDeviceToHost);
    ASSERT_MPI_HIP_OK_ON_RANK(rank, 1, hipErr);
    constexpr uint64_t kExpectedMasked = kLargeAdd & ((1ULL << kBits) - 1);
    ASSERT_MPI_EQ_ON_RANK(rank, 1, kExpectedMasked, readVal);
  }
}

// NCCL docs: VA signals should use NCCL_WIN_STRICT_ORDERING on the signal window.
TEST_F(GinMPIDeviceTests, VASignal_StrictOrderingFlag) {
  if (auto reason = ginProxyTestSkipReason(); !reason.empty())
    GTEST_SKIP() << reason;
  if (!validateTestPrerequisites(/*min_processes=*/2, /*max_processes=*/2))
    GTEST_SKIP() << "Requires exactly 2 ranks";

  ASSERT_EQ(ncclSuccess, createTestCommunicator());
  SKIP_IF_GIN_UNSUPPORTED();
  ncclComm_t  comm   = getActiveCommunicator();
  hipStream_t stream = getActiveStream();
  int rank = -1, nRanks = -1;
  ncclCommUserRank(comm, &rank);
  ncclCommCount(comm, &nRanks);
  ASSERT_EQ(2, nRanks);

  constexpr size_t kSigBytes = 64;
  constexpr size_t kSigOff = 0;
  constexpr int kPeer = 1;
  constexpr uint64_t kAddend = 1;
  constexpr uint64_t kExpected = kAddend;

  auto runSmoke = [&](int sigWinFlags) -> bool {
    void* dSig = nullptr;
    if (ncclMemAlloc(&dSig, kSigBytes) != ncclSuccess) return false;
    ncclWindow_t sigWin = nullptr;
    ncclResult_t reg =
      ncclCommWindowRegister(comm, dSig, kSigBytes, &sigWin, sigWinFlags);
    if (reg != ncclSuccess) {
      (void)ncclMemFree(dSig);
      return false;
    }

    ncclDevCommRequirements r = defaultGinReqs();
    r.railGinBarrierCount = 1;
    r.ginSignalCount = 1;
    ncclDevComm dc{};
    if (ncclDevCommCreate(comm, &r, &dc) != ncclSuccess) {
      (void)ncclCommWindowDeregister(comm, sigWin);
      (void)ncclMemFree(dSig);
      return false;
    }

    std::vector<uint8_t> z(kSigBytes, 0);
    (void)hipMemcpy(dSig, z.data(), kSigBytes, hipMemcpyHostToDevice);
    MPI_Barrier(MPI_COMM_WORLD);
    if (rank == 0)
      vaSignalOnlyAddProducerKernel<<<kGinKernelBlocks, kGinKernelThreads, 0, stream>>>(
          sigWin, kSigOff, kAddend, kPeer, dc);
    else
      putVASignalConsumerKernel<<<kGinKernelBlocks, kGinKernelThreads, 0, stream>>>(
          sigWin, kSigOff, kExpected, dc);
    hipError_t hipRet = hipStreamSynchronize(stream);
    MPI_Barrier(MPI_COMM_WORLD);

    (void)ncclDevCommDestroy(comm, &dc);
    (void)ncclCommWindowDeregister(comm, sigWin);
    (void)ncclMemFree(dSig);
    return hipRet == hipSuccess;
  };

  ASSERT_TRUE(runSmoke(NCCL_WIN_COLL_SYMMETRIC | NCCL_WIN_STRICT_ORDERING))
      << "VA signal with NCCL_WIN_STRICT_ORDERING must succeed";

  // RCCL currently registers all symmetric MRs with REMOTE_ATOMIC; this may
  // still pass without STRICT_ORDERING. Outcome is informational only.
  (void)runSmoke(NCCL_WIN_COLL_SYMMETRIC);
}

// getSignalShadowPtr + increaseSignalShadow on the indexed shadow table.
TEST_F(GinMPIDeviceTests, SignalShadow_GetPtr) {
  if (auto reason = ginProxyTestSkipReason(); !reason.empty())
    GTEST_SKIP() << reason;
  if (!validateTestPrerequisites(/*min_processes=*/2, /*max_processes=*/2))
    GTEST_SKIP() << "Requires exactly 2 ranks";

  ASSERT_EQ(ncclSuccess, createTestCommunicator());
  SKIP_IF_GIN_UNSUPPORTED();
  ncclComm_t  comm   = getActiveCommunicator();
  hipStream_t stream = getActiveStream();

  ncclDevCommRequirements reqs = defaultGinReqs();
  reqs.railGinBarrierCount = 1;
  reqs.ginSignalCount      = 2;
  ncclDevComm devComm{};
  ASSERT_MPI_EQ(ncclSuccess, ncclDevCommCreate(comm, &reqs, &devComm));
  auto devCommCleanup = makeScopeGuard([&]() {
    (void)ncclDevCommDestroy(comm, &devComm);
  });

  void* dOut = nullptr;
  ASSERT_MPI_EQ(hipSuccess, hipMalloc(&dOut, 2 * sizeof(uint64_t)));
  auto outCleanup = makeScopeGuard([&]() {
    if (dOut) (void)hipFree(dOut);
  });
  ASSERT_MPI_EQ(hipSuccess, hipMemset(dOut, 0, 2 * sizeof(uint64_t)));

  constexpr ncclGinSignal_t kSigIdx = 1;
  constexpr uint64_t kInitialExpected = 0;
  constexpr uint64_t kShadowBump      = 42;
  constexpr int kSingleThreadBlocks  = 1;
  constexpr int kSingleThreadThreads = 1;
  signalShadowPtrKernel<<<kSingleThreadBlocks, kSingleThreadThreads, 0, stream>>>(
      kSigIdx, kShadowBump, (uint64_t*)dOut, (uint64_t*)dOut + 1, devComm);
  ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(stream));

  uint64_t hostOut[2] = {0, 0};
  ASSERT_MPI_EQ(hipSuccess, hipMemcpy(hostOut, dOut, sizeof(hostOut), hipMemcpyDeviceToHost));
  ASSERT_MPI_EQ(kInitialExpected, hostOut[0]);
  ASSERT_MPI_EQ(kShadowBump, hostOut[1]);
}

// ---------------------------------------------------------------------------
// Reset without zeroing (NCCL 2.30.7, NVIDIA/nccl#2155).
//   On the proxy backend resetSignal(id) leaves the NIC-visible signal cell
//   untouched and snapshots it into a per-context offset; readSignal,
//   waitSignal and the shadow APIs all work relative to that offset. Other
//   backends still zero the cell and report offset 0. Every test checks the
//   logical contract (values after a reset count from 0) on all backends;
//   SignalReset_SnapshotsOffsetInsteadOfZeroing additionally checks the raw
//   cell and offset on proxy.
// ---------------------------------------------------------------------------

namespace {

// Rank 0 sends, rank 1 receives and resets.
constexpr int kResetProducerRank = 0;
constexpr int kResetConsumerRank = 1;

// Signal level reached before the reset, well above every post-reset delta so
// a read or wait that ignores the offset cannot land on the expected value.
constexpr uint64_t kResetBaseline = 1000;

constexpr int kResetDrainTimeoutSec = 60;
constexpr uint64_t kResultSentinel  = ~uint64_t(0);

bool ginTypeIsProxy() { return requestedGinType() == NCCL_NET_DEVICE_GIN_PROXY; }

// A kernel still running past the deadline cannot be cancelled, and returning
// from the test would let the scope guards free memory and the devComm it is
// still using, so a timeout aborts the whole job instead.
[[noreturn]] void abortResetTest(const char* what) {
  fprintf(stderr, "GIN reset test: %s did not finish within %d s, aborting\n", what,
          kResetDrainTimeoutSec);
  fflush(stderr);
  MPI_Abort(MPI_COMM_WORLD, 1);
  std::abort();
}

hipError_t drainResetStream(hipStream_t stream) {
  const hipError_t status = syncStreamWithinTimeout(stream, kResetDrainTimeoutSec);
  if (status == hipErrorNotReady) abortResetTest("stream drain");
  return status;
}

// Blocks until the consumer kernel has raised *armed, i.e. is about to poll.
void waitConsumerArmed(const volatile int* armed) {
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(kResetDrainTimeoutSec);
  while (*armed == 0) {
    if (std::chrono::steady_clock::now() >= deadline) abortResetTest("consumer wait arm");
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
}

// Copies nSlots result slots back on checkRank; other ranks report hipSuccess.
hipError_t copyResultsOnRank(int rank, int checkRank, const uint64_t* dOut, uint64_t* hOut, size_t nSlots) {
  if (rank != checkRank) return hipSuccess;
  return hipMemcpy(hOut, dOut, nSlots * sizeof(uint64_t), hipMemcpyDeviceToHost);
}

}  // namespace

// Same backend hook that readSignal/waitSignal use to find the cell and offset.
__device__ ncclGinOffsetPtr signalPtrAndOffset(const ncclGin& gin, ncclGinSignal_t sigIdx) {
  return ncclGinCall<ncclGinApi_GetSignalPtr>(gin._makeCtx(), sigIdx);
}

// Raises the host-mapped *armed flag right before the block starts polling, so
// the host can hold the producer back until the wait is live.
__device__ void markConsumerArmed(int* armed) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    __threadfence_system();
    *(volatile int*)armed = 1;
  }
}

// out: [0] raw cell, [1] offset, [2] readSignal, [3] shadow -- all after reset.
// The shadow is raised first so the reset has a non-zero shadow to clear.
__global__ void signalWaitResetSnapshotKernel(
    ncclGinSignal_t sigIdx, uint64_t least, uint64_t shadowBump, uint64_t* out,
    struct ncclDevComm devComm) {
  ncclGin gin{devComm, /*ginContext=*/0};
  gin.waitSignal(ncclCoopCta(), sigIdx, least);
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    gin.increaseSignalShadow(sigIdx, shadowBump);
    gin.resetSignal(sigIdx);
    ncclGinOffsetPtr cell = signalPtrAndOffset(gin, sigIdx);
    out[0] = *(volatile uint64_t*)cell.ptr;
    out[1] = cell.offset;
    out[2] = gin.readSignal(sigIdx);
    out[3] = *gin.getSignalShadowPtr(sigIdx);
  }
}

// out: [0] before, [1] delta, [2] shadow after the follow.
__global__ void signalFollowShadowKernel(
    ncclGinSignal_t sigIdx, uint64_t leastDelta, uint64_t shadowBump, uint64_t* out,
    struct ncclDevComm devComm) {
  ncclGin gin{devComm, /*ginContext=*/0};
  uint64_t before = 0, delta = 0;
  gin.waitSignalFollowShadow(ncclCoopCta(), sigIdx, leastDelta, &before, &delta);
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    out[0] = before;
    out[1] = delta;
    out[2] = *gin.getSignalShadowPtr(sigIdx);
    gin.increaseSignalShadow(sigIdx, shadowBump);
  }
}

__global__ void signalArmedWaitReadKernel(
    ncclGinSignal_t sigIdx, uint64_t least, int* armed, uint64_t* outRead,
    struct ncclDevComm devComm) {
  ncclGin gin{devComm, /*ginContext=*/0};
  markConsumerArmed(armed);
  gin.waitSignal(ncclCoopCta(), sigIdx, least);
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    *outRead = gin.readSignal(sigIdx);
  }
}

__global__ void signalMeetShadowReadKernel(
    ncclGinSignal_t sigIdx, int* armed, uint64_t* outRead, struct ncclDevComm devComm) {
  ncclGin gin{devComm, /*ginContext=*/0};
  markConsumerArmed(armed);
  gin.waitSignalMeetShadow(ncclCoopCta(), sigIdx);
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    *outRead = gin.readSignal(sigIdx);
  }
}

// out: [0] readSignal(bits), [1] readSignal(64).
__global__ void signalWaitReadMaskedAndFullKernel(
    ncclGinSignal_t sigIdx, uint64_t least, int bits, uint64_t* out, struct ncclDevComm devComm) {
  ncclGin gin{devComm, /*ginContext=*/0};
  gin.waitSignal(ncclCoopCta(), sigIdx, least, bits);
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    out[0] = gin.readSignal(sigIdx, bits);
    out[1] = gin.readSignal(sigIdx);
  }
}

// One block per GIN context; context c adds (addendBase + c).
__global__ void signalAddPerContextProducerKernel(
    ncclGinSignal_t sigIdx, uint64_t addendBase, int peer, struct ncclDevComm devComm) {
  const int ctx = (int)blockIdx.x;
  ncclGin gin{devComm, ctx};
  if (threadIdx.x == 0) {
    gin.signal(ncclTeamWorld(devComm), peer, ncclGin_SignalAdd{sigIdx, addendBase + ctx});
  }
  gin.flush(ncclCoopCta());
}

__global__ void signalWaitPerContextKernel(
    ncclGinSignal_t sigIdx, uint64_t leastBase, struct ncclDevComm devComm) {
  const int ctx = (int)blockIdx.x;
  ncclGin gin{devComm, ctx};
  gin.waitSignal(ncclCoopCta(), sigIdx, leastBase + ctx);
}

__global__ void signalResetOnContextKernel(
    ncclGinSignal_t sigIdx, int ctx, struct ncclDevComm devComm) {
  ncclGin gin{devComm, ctx};
  gin.resetSignal(sigIdx);
}

// out[2*c]: readSignal, out[2*c+1]: offset, for context c = blockIdx.x.
__global__ void signalReadPerContextKernel(
    ncclGinSignal_t sigIdx, uint64_t* out, struct ncclDevComm devComm) {
  const int ctx = (int)blockIdx.x;
  ncclGin gin{devComm, ctx};
  if (threadIdx.x == 0) {
    out[2 * ctx]     = gin.readSignal(sigIdx);
    out[2 * ctx + 1] = signalPtrAndOffset(gin, sigIdx).offset;
  }
}

// out: [0] readCounter before reset, [1] right after reset, [2] after nAfter puts.
__global__ void counterResetProducerKernel(
    ncclWindow_t srcWin, ncclWindow_t dstWin, size_t bytes,
    ncclGinCounter_t cntIdx, int nBefore, int nAfter, int peer,
    uint64_t* out, struct ncclDevComm devComm) {
  ncclGin gin{devComm, /*ginContext=*/0};
  const bool leader = threadIdx.x == 0 && blockIdx.x == 0;
  if (leader) {
    for (int i = 0; i < nBefore; i++)
      gin.put(ncclTeamWorld(devComm), peer, dstWin, 0, srcWin, 0, bytes,
              ncclGin_None{}, ncclGin_CounterInc{cntIdx});
  }
  gin.waitCounter(ncclCoopCta(), cntIdx, (uint64_t)nBefore);
  if (leader) {
    out[0] = gin.readCounter(cntIdx);
    gin.resetCounter(cntIdx);
    out[1] = gin.readCounter(cntIdx);
    for (int i = 0; i < nAfter; i++)
      gin.put(ncclTeamWorld(devComm), peer, dstWin, 0, srcWin, 0, bytes,
              ncclGin_None{}, ncclGin_CounterInc{cntIdx});
  }
  gin.waitCounter(ncclCoopCta(), cntIdx, (uint64_t)nAfter);
  if (leader) {
    out[2] = gin.readCounter(cntIdx);
  }
}

// Two resets in a row: after each one readSignal and the shadow (raised just
// before the reset) are 0 and the raw cell equals the offset. On proxy the cell keeps the cumulative value
// (1000, then 1023); a reset that zeroes the cell fails here. The second wait
// asks for 23 on top of an offset of 1000, so it also checks that waitSignal
// adds the offset.
TEST_F(GinMPIDeviceTests, SignalReset_SnapshotsOffsetInsteadOfZeroing) {
  if (auto reason = ginProxyTestSkipReason(); !reason.empty())
    GTEST_SKIP() << reason;
  if (!validateTestPrerequisites(/*min_processes=*/2, /*max_processes=*/2))
    GTEST_SKIP() << "Requires exactly 2 ranks";

  ASSERT_EQ(ncclSuccess, createTestCommunicator());
  SKIP_IF_GIN_UNSUPPORTED();
  ncclComm_t  comm   = getActiveCommunicator();
  hipStream_t stream = getActiveStream();
  int rank = -1, nRanks = -1;
  ncclCommUserRank(comm, &rank);
  ncclCommCount(comm, &nRanks);
  ASSERT_EQ(2, nRanks);

  constexpr ncclGinSignal_t kSigIdx = 1;
  constexpr size_t kSlots = 4;

  ncclDevCommRequirements reqs = defaultGinReqs();
  reqs.railGinBarrierCount = 1;
  reqs.ginSignalCount      = 2;
  ncclDevComm devComm{};
  ASSERT_MPI_EQ(ncclSuccess, ncclDevCommCreate(comm, &reqs, &devComm));
  auto devCommCleanup = makeScopeGuard([&]() {
    (void)ncclDevCommDestroy(comm, &devComm);
  });

  uint64_t* dOut = nullptr;
  ASSERT_MPI_EQ(hipSuccess, hipMalloc(&dOut, kSlots * sizeof(uint64_t)));
  auto outCleanup = makeScopeGuard([&]() {
    if (dOut) (void)hipFree(dOut);
  });

  const bool proxy = ginTypeIsProxy();
  struct Phase {
    uint64_t addend;
    uint64_t cumulative;
  };
  constexpr uint64_t kSecondAddend = 23;
  constexpr uint64_t kShadowBump   = 7;
  const Phase phases[] = {{kResetBaseline, kResetBaseline},
                          {kSecondAddend, kResetBaseline + kSecondAddend}};

  for (const Phase& phase : phases) {
    ASSERT_MPI_EQ(hipSuccess, hipMemset(dOut, 0xFF, kSlots * sizeof(uint64_t)));
    MPI_Barrier(MPI_COMM_WORLD);
    if (rank == kResetProducerRank)
      signalAddOnceProducerKernel<<<kGinKernelBlocks, kGinKernelThreads, 0, stream>>>(
          kSigIdx, phase.addend, kResetConsumerRank, devComm);
    else
      signalWaitResetSnapshotKernel<<<kGinKernelBlocks, kGinKernelThreads, 0, stream>>>(
          kSigIdx, phase.addend, kShadowBump, dOut, devComm);
    ASSERT_MPI_EQ(hipSuccess, drainResetStream(stream));

    uint64_t h[kSlots] = {kResultSentinel, kResultSentinel, kResultSentinel, kResultSentinel};
    ASSERT_MPI_HIP_OK_ON_RANK(rank, kResetConsumerRank,
                              copyResultsOnRank(rank, kResetConsumerRank, dOut, h, kSlots));
    const uint64_t raw = h[0], offset = h[1], read = h[2], shadow = h[3];
    ASSERT_MPI_EQ_ON_RANK(rank, kResetConsumerRank, uint64_t{0}, read);
    ASSERT_MPI_EQ_ON_RANK(rank, kResetConsumerRank, uint64_t{0}, shadow);
    ASSERT_MPI_EQ_ON_RANK(rank, kResetConsumerRank, raw, offset);
    const uint64_t expectedRaw = proxy ? phase.cumulative : 0;
    ASSERT_MPI_EQ_ON_RANK(rank, kResetConsumerRank, expectedRaw, raw);
  }
}

// After a reset the consumer's waitSignal(5) starts while the cell still holds
// the pre-reset 1000, and only then does the producer send 5 increments. A wait
// that ignores the offset returns at once and readSignal gives 0 instead of 5;
// one that applies it twice never returns.
TEST_F(GinMPIDeviceTests, SignalReset_WaitAndReadAreRelative) {
  if (auto reason = ginProxyTestSkipReason(); !reason.empty())
    GTEST_SKIP() << reason;
  if (!validateTestPrerequisites(/*min_processes=*/2, /*max_processes=*/2))
    GTEST_SKIP() << "Requires exactly 2 ranks";

  ASSERT_EQ(ncclSuccess, createTestCommunicator());
  SKIP_IF_GIN_UNSUPPORTED();
  ncclComm_t  comm   = getActiveCommunicator();
  hipStream_t stream = getActiveStream();
  int rank = -1, nRanks = -1;
  ncclCommUserRank(comm, &rank);
  ncclCommCount(comm, &nRanks);
  ASSERT_EQ(2, nRanks);

  constexpr ncclGinSignal_t kSigIdx = 1;
  constexpr int kIncCount = 5;
  constexpr size_t kSlots = 3;

  ncclDevCommRequirements reqs = defaultGinReqs();
  reqs.railGinBarrierCount = 1;
  reqs.ginSignalCount      = 2;
  ncclDevComm devComm{};
  ASSERT_MPI_EQ(ncclSuccess, ncclDevCommCreate(comm, &reqs, &devComm));
  auto devCommCleanup = makeScopeGuard([&]() {
    (void)ncclDevCommDestroy(comm, &devComm);
  });

  uint64_t* dOut = nullptr;
  ASSERT_MPI_EQ(hipSuccess, hipMalloc(&dOut, kSlots * sizeof(uint64_t)));
  auto outCleanup = makeScopeGuard([&]() {
    if (dOut) (void)hipFree(dOut);
  });
  ASSERT_MPI_EQ(hipSuccess, hipMemset(dOut, 0xFF, kSlots * sizeof(uint64_t)));
  int* armed = nullptr;
  ASSERT_MPI_EQ(hipSuccess, hipHostMalloc(&armed, sizeof(int), hipHostMallocMapped));
  auto armedCleanup = makeScopeGuard([&]() {
    if (armed) (void)hipHostFree(armed);
  });
  *armed = 0;

  MPI_Barrier(MPI_COMM_WORLD);
  if (rank == kResetProducerRank)
    signalAddOnceProducerKernel<<<kGinKernelBlocks, kGinKernelThreads, 0, stream>>>(
        kSigIdx, kResetBaseline, kResetConsumerRank, devComm);
  else
    indexedSignalReadResetConsumerKernel<<<kGinKernelBlocks, kGinKernelThreads, 0, stream>>>(
        kSigIdx, kResetBaseline, &dOut[0], &dOut[1], devComm);
  ASSERT_MPI_EQ(hipSuccess, drainResetStream(stream));

  if (rank == kResetConsumerRank) {
    signalArmedWaitReadKernel<<<kGinKernelBlocks, kGinKernelThreads, 0, stream>>>(
        kSigIdx, kIncCount, armed, &dOut[2], devComm);
    waitConsumerArmed(armed);
  }
  MPI_Barrier(MPI_COMM_WORLD);
  if (rank == kResetProducerRank)
    signalIncRepeatProducerKernel<<<kGinKernelBlocks, kGinKernelThreads, 0, stream>>>(
        kSigIdx, kIncCount, kResetConsumerRank, devComm);
  ASSERT_MPI_EQ(hipSuccess, drainResetStream(stream));

  uint64_t h[kSlots] = {kResultSentinel, kResultSentinel, kResultSentinel};
  ASSERT_MPI_HIP_OK_ON_RANK(rank, kResetConsumerRank,
                            copyResultsOnRank(rank, kResetConsumerRank, dOut, h, kSlots));
  ASSERT_MPI_EQ_ON_RANK(rank, kResetConsumerRank, kResetBaseline, h[0]);
  ASSERT_MPI_EQ_ON_RANK(rank, kResetConsumerRank, uint64_t{0}, h[1]);
  ASSERT_MPI_EQ_ON_RANK(rank, kResetConsumerRank, uint64_t{kIncCount}, h[2]);
}

// Shadow APIs after a reset: waitSignalFollowShadow must report the delta and
// store the shadow in logical units (21, not 1021), and waitSignalMeetShadow
// must add the offset to the shadow before comparing with the cell.
TEST_F(GinMPIDeviceTests, SignalReset_ShadowApisAreRelative) {
  if (auto reason = ginProxyTestSkipReason(); !reason.empty())
    GTEST_SKIP() << reason;
  if (!validateTestPrerequisites(/*min_processes=*/2, /*max_processes=*/2))
    GTEST_SKIP() << "Requires exactly 2 ranks";

  ASSERT_EQ(ncclSuccess, createTestCommunicator());
  SKIP_IF_GIN_UNSUPPORTED();
  ncclComm_t  comm   = getActiveCommunicator();
  hipStream_t stream = getActiveStream();
  int rank = -1, nRanks = -1;
  ncclCommUserRank(comm, &rank);
  ncclCommCount(comm, &nRanks);
  ASSERT_EQ(2, nRanks);

  constexpr ncclGinSignal_t kSigIdx = 1;
  constexpr uint64_t kFollowAddend = 21;
  constexpr uint64_t kShadowBump   = 100;
  constexpr uint64_t kMeetExpected = kFollowAddend + kShadowBump;
  // Slots: [0] read before reset, [1] read after reset, [2..4] follow
  // before/delta/shadow, [5] read after meet.
  constexpr size_t kSlots = 6;

  ncclDevCommRequirements reqs = defaultGinReqs();
  reqs.railGinBarrierCount = 1;
  reqs.ginSignalCount      = 2;
  ncclDevComm devComm{};
  ASSERT_MPI_EQ(ncclSuccess, ncclDevCommCreate(comm, &reqs, &devComm));
  auto devCommCleanup = makeScopeGuard([&]() {
    (void)ncclDevCommDestroy(comm, &devComm);
  });

  uint64_t* dOut = nullptr;
  ASSERT_MPI_EQ(hipSuccess, hipMalloc(&dOut, kSlots * sizeof(uint64_t)));
  auto outCleanup = makeScopeGuard([&]() {
    if (dOut) (void)hipFree(dOut);
  });
  ASSERT_MPI_EQ(hipSuccess, hipMemset(dOut, 0xFF, kSlots * sizeof(uint64_t)));
  int* armed = nullptr;
  ASSERT_MPI_EQ(hipSuccess, hipHostMalloc(&armed, sizeof(int), hipHostMallocMapped));
  auto armedCleanup = makeScopeGuard([&]() {
    if (armed) (void)hipHostFree(armed);
  });
  *armed = 0;

  MPI_Barrier(MPI_COMM_WORLD);
  if (rank == kResetProducerRank)
    signalAddOnceProducerKernel<<<kGinKernelBlocks, kGinKernelThreads, 0, stream>>>(
        kSigIdx, kResetBaseline, kResetConsumerRank, devComm);
  else
    indexedSignalReadResetConsumerKernel<<<kGinKernelBlocks, kGinKernelThreads, 0, stream>>>(
        kSigIdx, kResetBaseline, &dOut[0], &dOut[1], devComm);
  ASSERT_MPI_EQ(hipSuccess, drainResetStream(stream));

  // leastDelta is the full addend, so the result does not depend on how the
  // producer and consumer interleave.
  if (rank == kResetProducerRank)
    signalAddOnceProducerKernel<<<kGinKernelBlocks, kGinKernelThreads, 0, stream>>>(
        kSigIdx, kFollowAddend, kResetConsumerRank, devComm);
  else
    signalFollowShadowKernel<<<kGinKernelBlocks, kGinKernelThreads, 0, stream>>>(
        kSigIdx, kFollowAddend, kShadowBump, &dOut[2], devComm);
  ASSERT_MPI_EQ(hipSuccess, drainResetStream(stream));

  if (rank == kResetConsumerRank) {
    signalMeetShadowReadKernel<<<kGinKernelBlocks, kGinKernelThreads, 0, stream>>>(
        kSigIdx, armed, &dOut[5], devComm);
    waitConsumerArmed(armed);
  }
  MPI_Barrier(MPI_COMM_WORLD);
  if (rank == kResetProducerRank)
    signalAddOnceProducerKernel<<<kGinKernelBlocks, kGinKernelThreads, 0, stream>>>(
        kSigIdx, kShadowBump, kResetConsumerRank, devComm);
  ASSERT_MPI_EQ(hipSuccess, drainResetStream(stream));

  uint64_t h[kSlots];
  std::fill(h, h + kSlots, kResultSentinel);
  ASSERT_MPI_HIP_OK_ON_RANK(rank, kResetConsumerRank,
                            copyResultsOnRank(rank, kResetConsumerRank, dOut, h, kSlots));
  ASSERT_MPI_EQ_ON_RANK(rank, kResetConsumerRank, kResetBaseline, h[0]);
  ASSERT_MPI_EQ_ON_RANK(rank, kResetConsumerRank, uint64_t{0}, h[1]);
  ASSERT_MPI_EQ_ON_RANK(rank, kResetConsumerRank, uint64_t{0}, h[2]);
  ASSERT_MPI_EQ_ON_RANK(rank, kResetConsumerRank, kFollowAddend, h[3]);
  ASSERT_MPI_EQ_ON_RANK(rank, kResetConsumerRank, kFollowAddend, h[4]);
  ASSERT_MPI_EQ_ON_RANK(rank, kResetConsumerRank, kMeetExpected, h[5]);
}

// Reset at 0xFFFFFFF0, then add 0x20: on proxy the raw cell crosses 2^32 and
// its low 32 bits (0x10) are below the requested 0x20. waitSignal(bits=32)
// must still return and both masked and full reads must give 0x20.
TEST_F(GinMPIDeviceTests, SignalReset_Low32BitWrap) {
  if (auto reason = ginProxyTestSkipReason(); !reason.empty())
    GTEST_SKIP() << reason;
  if (!validateTestPrerequisites(/*min_processes=*/2, /*max_processes=*/2))
    GTEST_SKIP() << "Requires exactly 2 ranks";

  ASSERT_EQ(ncclSuccess, createTestCommunicator());
  SKIP_IF_GIN_UNSUPPORTED();
  ncclComm_t  comm   = getActiveCommunicator();
  hipStream_t stream = getActiveStream();
  int rank = -1, nRanks = -1;
  ncclCommUserRank(comm, &rank);
  ncclCommCount(comm, &nRanks);
  ASSERT_EQ(2, nRanks);

  constexpr ncclGinSignal_t kSigIdx = 1;
  constexpr uint64_t kNearWrap = 0xFFFFFFF0ULL;
  constexpr uint64_t kDelta    = 0x20;
  constexpr int kBits = 32;
  constexpr size_t kSlots = 4;

  ncclDevCommRequirements reqs = defaultGinReqs();
  reqs.railGinBarrierCount = 1;
  reqs.ginSignalCount      = 2;
  ncclDevComm devComm{};
  ASSERT_MPI_EQ(ncclSuccess, ncclDevCommCreate(comm, &reqs, &devComm));
  auto devCommCleanup = makeScopeGuard([&]() {
    (void)ncclDevCommDestroy(comm, &devComm);
  });

  uint64_t* dOut = nullptr;
  ASSERT_MPI_EQ(hipSuccess, hipMalloc(&dOut, kSlots * sizeof(uint64_t)));
  auto outCleanup = makeScopeGuard([&]() {
    if (dOut) (void)hipFree(dOut);
  });
  ASSERT_MPI_EQ(hipSuccess, hipMemset(dOut, 0xFF, kSlots * sizeof(uint64_t)));

  MPI_Barrier(MPI_COMM_WORLD);
  if (rank == kResetProducerRank)
    signalAddOnceProducerKernel<<<kGinKernelBlocks, kGinKernelThreads, 0, stream>>>(
        kSigIdx, kNearWrap, kResetConsumerRank, devComm);
  else
    indexedSignalReadResetConsumerKernel<<<kGinKernelBlocks, kGinKernelThreads, 0, stream>>>(
        kSigIdx, kNearWrap, &dOut[0], &dOut[1], devComm);
  ASSERT_MPI_EQ(hipSuccess, drainResetStream(stream));

  if (rank == kResetProducerRank)
    signalAddOnceProducerKernel<<<kGinKernelBlocks, kGinKernelThreads, 0, stream>>>(
        kSigIdx, kDelta, kResetConsumerRank, devComm);
  else
    signalWaitReadMaskedAndFullKernel<<<kGinKernelBlocks, kGinKernelThreads, 0, stream>>>(
        kSigIdx, kDelta, kBits, &dOut[2], devComm);
  ASSERT_MPI_EQ(hipSuccess, drainResetStream(stream));

  uint64_t h[kSlots];
  std::fill(h, h + kSlots, kResultSentinel);
  ASSERT_MPI_HIP_OK_ON_RANK(rank, kResetConsumerRank,
                            copyResultsOnRank(rank, kResetConsumerRank, dOut, h, kSlots));
  ASSERT_MPI_EQ_ON_RANK(rank, kResetConsumerRank, kNearWrap, h[0]);
  ASSERT_MPI_EQ_ON_RANK(rank, kResetConsumerRank, uint64_t{0}, h[1]);
  ASSERT_MPI_EQ_ON_RANK(rank, kResetConsumerRank, kDelta, h[2]);
  ASSERT_MPI_EQ_ON_RANK(rank, kResetConsumerRank, kDelta, h[3]);
}

// Resetting a signal on context 0 must not change the same signal id on other
// contexts: their reads keep their values and their offsets stay 0.
TEST_F(GinMPIDeviceTests, SignalReset_IsPerContext_MultiContext) {
  int nContexts = ginEnvContextCount();
  if (nContexts == 0) GTEST_SKIP() << "Set NCCL_GIN_NCONTEXTS>1 to run the multi-context variant";
  if (auto reason = ginProxyTestSkipReason(); !reason.empty())
    GTEST_SKIP() << reason;
  // rocSHMEM GDA and Anvil SDMA ignore ctx.contextId and share one signal array
  // across the contexts of a connection.
  if (!ginTypeIsProxy()) GTEST_SKIP() << "Per-context signals are only provided by the proxy backend";
  if (!validateTestPrerequisites(/*min_processes=*/2, /*max_processes=*/2))
    GTEST_SKIP() << "Requires exactly 2 ranks";

  ASSERT_EQ(ncclSuccess, createTestCommunicator());
  SKIP_IF_GIN_UNSUPPORTED();
  ncclComm_t  comm   = getActiveCommunicator();
  hipStream_t stream = getActiveStream();
  int rank = -1, nRanks = -1;
  ncclCommUserRank(comm, &rank);
  ncclCommCount(comm, &nRanks);
  ASSERT_EQ(2, nRanks);

  constexpr ncclGinSignal_t kSigIdx = 1;
  constexpr int kResetCtx = 0;

  ncclDevCommRequirements reqs = defaultGinReqs();
  reqs.railGinBarrierCount = 1;
  reqs.ginContextCount     = nContexts;
  reqs.ginSignalCount      = 2;
  ncclDevComm devComm{};
  ASSERT_MPI_EQ(ncclSuccess, ncclDevCommCreate(comm, &reqs, &devComm));
  auto devCommCleanup = makeScopeGuard([&]() {
    (void)ncclDevCommDestroy(comm, &devComm);
  });
  if ((int)devComm.ginContextCount < nContexts) {
    GTEST_SKIP() << "Test requires >= " << nContexts << " GIN contexts, got "
                 << (int)devComm.ginContextCount
                 << " (set NCCL_GIN_NCONTEXTS=" << nContexts << ")";
  }

  const size_t nSlots = 2 * (size_t)nContexts;
  uint64_t* dOut = nullptr;
  ASSERT_MPI_EQ(hipSuccess, hipMalloc(&dOut, nSlots * sizeof(uint64_t)));
  auto outCleanup = makeScopeGuard([&]() {
    if (dOut) (void)hipFree(dOut);
  });
  ASSERT_MPI_EQ(hipSuccess, hipMemset(dOut, 0xFF, nSlots * sizeof(uint64_t)));

  MPI_Barrier(MPI_COMM_WORLD);
  if (rank == kResetProducerRank)
    signalAddPerContextProducerKernel<<<nContexts, kGinKernelThreads, 0, stream>>>(
        kSigIdx, kResetBaseline, kResetConsumerRank, devComm);
  else
    signalWaitPerContextKernel<<<nContexts, kGinKernelThreads, 0, stream>>>(
        kSigIdx, kResetBaseline, devComm);
  ASSERT_MPI_EQ(hipSuccess, drainResetStream(stream));

  if (rank == kResetConsumerRank) {
    signalResetOnContextKernel<<<kGinSingleThreadBlocks, kGinSingleThreadThreads, 0, stream>>>(
        kSigIdx, kResetCtx, devComm);
    signalReadPerContextKernel<<<nContexts, kGinSingleThreadThreads, 0, stream>>>(
        kSigIdx, dOut, devComm);
  }
  ASSERT_MPI_EQ(hipSuccess, drainResetStream(stream));

  std::vector<uint64_t> h(nSlots, kResultSentinel);
  ASSERT_MPI_HIP_OK_ON_RANK(rank, kResetConsumerRank,
                            copyResultsOnRank(rank, kResetConsumerRank, dOut, h.data(), nSlots));
  for (int ctx = 0; ctx < nContexts; ctx++) {
    const uint64_t added = kResetBaseline + ctx;
    const uint64_t expectedRead   = ctx == kResetCtx ? 0 : added;
    const uint64_t expectedOffset = ctx == kResetCtx ? added : 0;
    ASSERT_MPI_EQ_ON_RANK(rank, kResetConsumerRank, expectedRead, h[2 * ctx]);
    ASSERT_MPI_EQ_ON_RANK(rank, kResetConsumerRank, expectedOffset, h[2 * ctx + 1]);
  }
}

// readCounter/waitCounter after resetCounter count from 0. Proxy resetCounter
// still zeroes the cell (upstream removed counter offsets from the CPU proxy in
// 149b4dad), so this checks the logical contract only.
TEST_F(GinMPIDeviceTests, CounterReset_ReadAndWaitAreRelative) {
  if (auto reason = ginProxyTestSkipReason(); !reason.empty())
    GTEST_SKIP() << reason;
  if (!validateTestPrerequisites(/*min_processes=*/2, /*max_processes=*/2))
    GTEST_SKIP() << "Requires exactly 2 ranks";

  ASSERT_EQ(ncclSuccess, createTestCommunicator());
  SKIP_IF_GIN_UNSUPPORTED();
  ncclComm_t  comm   = getActiveCommunicator();
  hipStream_t stream = getActiveStream();
  int rank = -1, nRanks = -1;
  ncclCommUserRank(comm, &rank);
  ncclCommCount(comm, &nRanks);
  ASSERT_EQ(2, nRanks);

  constexpr size_t kBufBytes = 64;
  constexpr ncclGinCounter_t kCntIdx = 1;
  constexpr int kPutsBefore = 3;
  constexpr int kPutsAfter  = 2;
  constexpr size_t kSlots = 3;

  void* dSrc = nullptr;
  void* dDst = nullptr;
  ASSERT_MPI_EQ(ncclSuccess, ncclMemAlloc(&dSrc, kBufBytes));
  ASSERT_MPI_EQ(ncclSuccess, ncclMemAlloc(&dDst, kBufBytes));
  auto memCleanup = makeScopeGuard([&]() {
    if (dSrc) (void)ncclMemFree(dSrc);
    if (dDst) (void)ncclMemFree(dDst);
  });
  ncclWindow_t srcWin = nullptr, dstWin = nullptr;
  ASSERT_MPI_EQ(ncclSuccess,
                ncclCommWindowRegister(comm, dSrc, kBufBytes, &srcWin, NCCL_WIN_COLL_SYMMETRIC));
  ASSERT_MPI_EQ(ncclSuccess,
                ncclCommWindowRegister(comm, dDst, kBufBytes, &dstWin, NCCL_WIN_COLL_SYMMETRIC));
  auto winCleanup = makeScopeGuard([&]() {
    if (srcWin) (void)ncclCommWindowDeregister(comm, srcWin);
    if (dstWin) (void)ncclCommWindowDeregister(comm, dstWin);
  });

  ncclDevCommRequirements reqs = defaultGinReqs();
  reqs.railGinBarrierCount = 1;
  reqs.ginCounterCount     = 2;
  ncclDevComm devComm{};
  ASSERT_MPI_EQ(ncclSuccess, ncclDevCommCreate(comm, &reqs, &devComm));
  auto devCommCleanup = makeScopeGuard([&]() {
    (void)ncclDevCommDestroy(comm, &devComm);
  });

  uint64_t* dOut = nullptr;
  ASSERT_MPI_EQ(hipSuccess, hipMalloc(&dOut, kSlots * sizeof(uint64_t)));
  auto outCleanup = makeScopeGuard([&]() {
    if (dOut) (void)hipFree(dOut);
  });
  ASSERT_MPI_EQ(hipSuccess, hipMemset(dOut, 0xFF, kSlots * sizeof(uint64_t)));

  // Rank 1 is a passive RDMA target; rank 0 owns the counter.
  MPI_Barrier(MPI_COMM_WORLD);
  if (rank == kResetProducerRank)
    counterResetProducerKernel<<<kGinKernelBlocks, kGinKernelThreads, 0, stream>>>(
        srcWin, dstWin, kBufBytes, kCntIdx, kPutsBefore, kPutsAfter, kResetConsumerRank, dOut, devComm);
  ASSERT_MPI_EQ(hipSuccess, drainResetStream(stream));

  uint64_t h[kSlots] = {kResultSentinel, kResultSentinel, kResultSentinel};
  ASSERT_MPI_HIP_OK_ON_RANK(rank, kResetProducerRank,
                            copyResultsOnRank(rank, kResetProducerRank, dOut, h, kSlots));
  ASSERT_MPI_EQ_ON_RANK(rank, kResetProducerRank, uint64_t{kPutsBefore}, h[0]);
  ASSERT_MPI_EQ_ON_RANK(rank, kResetProducerRank, uint64_t{0}, h[1]);
  ASSERT_MPI_EQ_ON_RANK(rank, kResetProducerRank, uint64_t{kPutsAfter}, h[2]);
}

// RAIL / no-cross-rail connection type -- ginConnectionType=RAIL (2.29.7).
TEST_F(GinMPIDeviceTests, RailConnection_Create) {
  if (auto reason = ginProxyTestSkipReason(); !reason.empty())
    GTEST_SKIP() << reason;
  if (!validateTestPrerequisites(/*min_processes=*/2, /*max_processes=*/2))
    GTEST_SKIP() << "Requires exactly 2 ranks";

  // ginIsRailed reflects the communicator's connection mode (RAIL only when the
  // system cannot cross NICs). Opt in by disabling cross-NIC: NCCL_CROSS_NIC=0.
  const char* crossNic = std::getenv("NCCL_CROSS_NIC");
  if (!crossNic || std::strcmp(crossNic, "0") != 0)
    GTEST_SKIP() << "RAIL connection requires NCCL_CROSS_NIC=0 (rail-only mode)";

  ASSERT_EQ(ncclSuccess, createTestCommunicator());
  // RAIL is the connection under test. Skip only when GIN is absent; a
  // rail-only communicator must not take the FULL skip used by defaultGinReqs().
  SKIP_IF_GIN_REQUIRES(NCCL_GIN_CONNECTION_RAIL);
  ncclComm_t comm = getActiveCommunicator();

  // RAIL is only valid when the communicator advertises a railed GIN type.
  ncclCommProperties_t props = NCCL_COMM_PROPERTIES_INITIALIZER;
  ASSERT_EQ(ncclSuccess, ncclCommQueryProperties(comm, &props));
  if (props.railedGinType == NCCL_GIN_TYPE_NONE)
    GTEST_SKIP() << "Communicator does not advertise railed GIN (railedGinType=NONE)";

  ncclDevCommRequirements reqs = defaultGinReqs();
  reqs.ginConnectionType   = NCCL_GIN_CONNECTION_RAIL;   // <-- feature under test
  reqs.railGinBarrierCount = 1;
  reqs.ginSignalCount      = 1;
  ncclDevComm devComm{};
  ASSERT_MPI_EQ(ncclSuccess, ncclDevCommCreate(comm, &reqs, &devComm));
  if (devComm.ginConnectionStride <= 1) {
    (void)ncclDevCommDestroy(comm, &devComm);
    GTEST_SKIP() << "system did not instantiate railed GIN (ginConnectionStride="
                 << devComm.ginConnectionStride << ")";
  }
  EXPECT_GT(devComm.ginConnectionStride, 1) << "devComm should report railed GIN (stride>1)";
  (void)ncclDevCommDestroy(comm, &devComm);
}


namespace {

// Collective: uniformNodeLocalRanks() gives every rank the same verdict, so an
// uneven placement (e.g. 2+1) skips on every node instead of leaving the
// larger node blocked in createTestCommunicator().
std::string intraNodeSymReason() {
  int ranksPerNode = 0;
  if (!uniformNodeLocalRanks(&ranksPerNode) || ranksPerNode < kMinLsaRanksPerNode)
    return "Symmetric hierarchical collectives require a uniform placement with >=" +
           std::to_string(kMinLsaRanksPerNode) + " ranks per node";
  return "";
}

// Shared skip prologue for the symmetric (LSA + rail GIN) collective tests.
// anvil-sdma needs no explicit check: anvilSingleNodeReason() (inside
// ginProxyTestSkipReason()) skips it multi-node and crossNodeReason() skips it
// single-node. Every check that reaches MPI returns the same verdict on all
// ranks, so all ranks make the same collective calls in the same order. The one
// local check, cuMemReason() inside ginProxyTestSkipReason(), is not collective:
// it agrees across ranks only when every node has the same runtime and driver.
std::string symmetricCollSkipReason(const char* kernel) {
  if (requestedGinType() == NCCL_NET_DEVICE_GIN_ROCSHMEM_GDA)
    return std::string("Skipping symmetric ") + kernel + " for rocSHMEM-GDA";
  for (auto check : {ginProxyTestSkipReason, crossNodeReason, intraNodeSymReason}) {
    if (auto reason = check(); !reason.empty()) return reason;
  }
  return "";
}

}  // namespace

namespace {

// Element types for the symmetric RS tests. maxExactSum bounds every partial
// sum so it stays an exactly representable integer (0 = no bound).
struct RsSymDtype {
  ncclDataType_t type;
  const char*    name;
  int            maxExactSum;
};

// float covers loadMem's 4/16-byte branches; bf16 and fp8 cover alignof 2 and 1.
const RsSymDtype kRsSymDtypes[] = {
    {ncclFloat32, "f32", 0},
    {ncclBfloat16, "bf16", 256},
    {ncclFloat8e4m3, "f8e4m3", 16},
};

// Host encode/decode of exact integer values in the device's native format.
void rsSymEncode(ncclDataType_t type, float v, bool fp8Fnuz, uint8_t* out) {
  switch (type) {
  case ncclBfloat16: {
    uint32_t u;
    std::memcpy(&u, &v, sizeof(u));
    const uint16_t b = static_cast<uint16_t>(u >> 16);
    std::memcpy(out, &b, sizeof(b));
    break;
  }
  case ncclFloat8e4m3:
    *out = rcclFloatToFp8(v, /*isE5m2=*/false, fp8Fnuz);
    break;
  default:
    std::memcpy(out, &v, sizeof(v));
    break;
  }
}

float rsSymDecode(ncclDataType_t type, const uint8_t* in, bool fp8Fnuz) {
  switch (type) {
  case ncclBfloat16: {
    uint16_t b;
    std::memcpy(&b, in, sizeof(b));
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float v;
    std::memcpy(&v, &u, sizeof(v));
    return v;
  }
  case ncclFloat8e4m3:
    return rcclFp8ToFloat(*in, /*isE5m2=*/false, fp8Fnuz);
  default: {
    float v;
    std::memcpy(&v, in, sizeof(v));
    return v;
  }
  }
}

// gfx1250's arch table withdraws symmetric RS below 2 MiB (SPX symMaxR2 = 0, SPX/DPX symMinR2 = 2 MiB),
// so the symmetric RS tests run there only with the window lifted; the mi455 suites set both vars.
// Collective: every rank must call it.
std::string gfx1250SymRsSkipReason(ncclComm_t comm, size_t maxBytes) {
  const bool gfx1250 = comm->archName != nullptr && std::strstr(comm->archName, "gfx1250") != nullptr;
  const bool lifted  = rcclParamSymKMinBytes() == 0 && rcclParamSymKMaxBytes() >= static_cast<int64_t>(maxBytes);
  return mpiCoordinatedSkipReason(gfx1250 && !lifted,
                                  "Symmetric ReduceScatter is withdrawn on gfx1250 at these sizes; set "
                                  "RCCL_SYM_K_MIN_BYTES=0 and RCCL_SYM_K_MAX_BYTES=9223372036854775807 in the "
                                  "launch environment");
}

}  // namespace

// RailRing_LsaST AllGather gates; the placement check is collective so every rank gets the same verdict.
std::string railRingAllGatherSkipReason() {
  if (requestedGinType() == NCCL_NET_DEVICE_GIN_ROCSHMEM_GDA)
    return "Skipping symmetric AllGather (RailRing_LsaST) for rocSHMEM-GDA";
  // anvil-sdma needs no explicit check: anvilSingleNodeReason() (inside ginProxyTestSkipReason()) skips it
  // multi-node and crossNodeReason() skips single-node.
  if (auto reason = ginProxyTestSkipReason(); !reason.empty()) return reason;
  if (auto reason = crossNodeReason(); !reason.empty()) return reason;
  int ranksPerNode = 0;
  if (!uniformNodeLocalRanks(&ranksPerNode) || ranksPerNode < kMinLsaRanksPerNode)
    return "Requires a uniform placement with >=" + std::to_string(kMinLsaRanksPerNode) + " ranks per node";
  return "";
}

std::string railRingAllGatherWindowSkipReason(ncclComm_t comm, size_t maximumBytes) {
  const auto reason = ginAllGatherWindowSkipReason(
      comm->archName, rcclParamSymKMinBytes(), rcclParamSymKMaxBytes(), maximumBytes, comm->spansTrays);
  return mpiCoordinatedSkipReason(!reason.empty(), reason.c_str());
}

// End-to-end ReduceScatter through the public collective API on symmetric
// (NCCL_WIN_COLL_SYMMETRIC) buffers. Registering the buffers makes the
// symmetric-memory RS kernel (RailA2A_LsaLD) eligible, so this drives the
// production kernel path -- not a hand-written reference kernel. Each dtype
// in kRsSymDtypes runs so every alignof branch of loadMem(GMemTag) is hit.
TEST_F(GinMPIDeviceTests, ReduceScatter_Symmetric) {
  if (auto reason = symmetricCollSkipReason("ReduceScatter (RailA2A_LsaLD)"); !reason.empty())
    GTEST_SKIP() << reason;

  if (!validateTestPrerequisites(/*min_processes=*/2, /*max_processes=*/8))
    GTEST_SKIP() << "Requires 2-8 ranks";

  ASSERT_EQ(ncclSuccess, createTestCommunicator());
  ncclComm_t  comm   = getActiveCommunicator();
  hipStream_t stream = getActiveStream();

  int rank = -1, nRanks = -1;
  ncclCommUserRank(comm, &rank);
  ncclCommCount(comm, &nRanks);
  ASSERT_GE(nRanks, 2);
  ASSERT_LE(nRanks, 8);
  const bool fp8Fnuz = rcclFp8DeviceIsFnuz(comm->archName);

  // 1 (alignment/tail edges), 1024 (medium), 65536 (saturating).
  const std::vector<size_t> counts = {1, 1024, size_t{1} << 16};

  if (auto reason = gfx1250SymRsSkipReason(comm, counts.back() * nRanks * sizeof(float)); !reason.empty())
    GTEST_SKIP() << reason;

  for (const RsSymDtype& dt : kRsSymDtypes) {
    const size_t eltSize = ncclTypeSize(dt.type);
    // float: j + rank (< 2^24, exact). Narrow types: (j + rank) % period, so no sum exceeds maxExactSum.
    const size_t period = dt.maxExactSum == 0 ? 0 : static_cast<size_t>(dt.maxExactSum / nRanks + 1);
    auto inputValue = [&](size_t j, int r) -> double {
      const size_t v = j + static_cast<size_t>(r);
      return static_cast<double>(period == 0 ? v : v % period);
    };

    for (size_t count : counts) {
      SCOPED_TRACE(::testing::Message() << "dtype=" << dt.name << " count=" << count);

      // Send buffer holds one block per rank; recv holds this rank's block.
      const size_t sendElems = count * static_cast<size_t>(nRanks);
      const size_t sendBytes = sendElems * eltSize;
      const size_t recvBytes = count * eltSize;

      void* dSend = nullptr;
      void* dRecv = nullptr;
      ASSERT_MPI_EQ(ncclSuccess, ncclMemAlloc(&dSend, sendBytes));
      ASSERT_MPI_EQ(ncclSuccess, ncclMemAlloc(&dRecv, recvBytes));
      // Cleanup failures fail the test; EXPECT is non-fatal, so every rank still runs the collective deregister.
      auto memCleanup = makeScopeGuard([&]() {
        if (dSend) EXPECT_EQ(ncclSuccess, ncclMemFree(dSend));
        if (dRecv) EXPECT_EQ(ncclSuccess, ncclMemFree(dRecv));
      });

      ncclWindow_t sendWin = nullptr, recvWin = nullptr;
      ASSERT_MPI_EQ(ncclSuccess,
          ncclCommWindowRegister(comm, dSend, sendBytes, &sendWin, NCCL_WIN_COLL_SYMMETRIC));
      ASSERT_MPI_EQ(ncclSuccess,
          ncclCommWindowRegister(comm, dRecv, recvBytes, &recvWin, NCCL_WIN_COLL_SYMMETRIC));
      auto winCleanup = makeScopeGuard([&]() {
        if (sendWin) EXPECT_EQ(ncclSuccess, ncclCommWindowDeregister(comm, sendWin));
        if (recvWin) EXPECT_EQ(ncclSuccess, ncclCommWindowDeregister(comm, recvWin));
      });

      // A silent fallback to a non-symmetric backend must not pass.
      int algo = -1, proto = -1, nCh = -1;
      ASSERT_MPI_EQ(ncclSuccess, rcclGetCollImplInfo(comm, ncclFuncReduceScatter, count, dt.type, ncclSum, dSend,
                                                     dRecv, /*graphCapturing=*/0, &algo, &proto, &nCh));
      ASSERT_MPI_TRUE(algo == static_cast<int>(RCCL_SYMMETRIC) || algo == static_cast<int>(RCCL_SYMMETRIC_TDM));

      std::vector<uint8_t> hostSend(sendBytes);
      for (size_t j = 0; j < sendElems; j++)
        rsSymEncode(dt.type, static_cast<float>(inputValue(j, rank)), fp8Fnuz, &hostSend[j * eltSize]);
      std::vector<uint8_t> hostRecv(recvBytes);
      for (size_t i = 0; i < count; i++)
        rsSymEncode(dt.type, -1.0f, fp8Fnuz, &hostRecv[i * eltSize]);
      ASSERT_MPI_EQ(hipSuccess,
          hipMemcpy(dSend, hostSend.data(), sendBytes, hipMemcpyHostToDevice));
      ASSERT_MPI_EQ(hipSuccess,
          hipMemcpy(dRecv, hostRecv.data(), recvBytes, hipMemcpyHostToDevice));

      MPI_Barrier(MPI_COMM_WORLD);

      ASSERT_MPI_EQ(ncclSuccess,
          ncclReduceScatter(dSend, dRecv, count, dt.type, ncclSum, comm, stream));
      ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(stream));

      MPI_Barrier(MPI_COMM_WORLD);

      // Rank r's element i is the exact sum over ranks s of inputValue(r*count + i, s).
      ASSERT_MPI_EQ(hipSuccess,
          hipMemcpy(hostRecv.data(), dRecv, recvBytes, hipMemcpyDeviceToHost));
      size_t nBad = 0;
      for (size_t i = 0; i < count; i++) {
        const size_t j = static_cast<size_t>(rank) * count + i;
        double expected = 0;
        for (int s = 0; s < nRanks; s++) expected += inputValue(j, s);
        const float got = rsSymDecode(dt.type, &hostRecv[i * eltSize], fp8Fnuz);
        if (static_cast<double>(got) != expected && nBad++ == 0)
          ADD_FAILURE() << "rank=" << rank << " i=" << i << " expected=" << expected << " got=" << got;
      }
      ASSERT_MPI_EQ(size_t{0}, nBad);
    }
  }
}

// Same as ReduceScatter_Symmetric but exercises ncclAvg, which drives the
// FuncSumPostDiv post-divide path on the symmetric RS kernel (RailA2A_LsaLD).
TEST_F(GinMPIDeviceTests, ReduceScatter_Symmetric_Avg) {
  if (auto reason = symmetricCollSkipReason("ReduceScatter (RailA2A_LsaLD)"); !reason.empty())
    GTEST_SKIP() << reason;

  if (!validateTestPrerequisites(/*min_processes=*/2, /*max_processes=*/8))
    GTEST_SKIP() << "Requires 2-8 ranks";

  ASSERT_EQ(ncclSuccess, createTestCommunicator());
  ncclComm_t  comm   = getActiveCommunicator();
  hipStream_t stream = getActiveStream();

  int rank = -1, nRanks = -1;
  ncclCommUserRank(comm, &rank);
  ncclCommCount(comm, &nRanks);
  ASSERT_GE(nRanks, 2);
  ASSERT_LE(nRanks, 8);

  const std::vector<size_t> counts = {1, 1024, size_t{1} << 16};

  for (size_t count : counts) {
    SCOPED_TRACE(::testing::Message() << "count=" << count);

    const size_t sendElems = count * static_cast<size_t>(nRanks);
    const size_t sendBytes = sendElems * sizeof(float);
    const size_t recvBytes = count * sizeof(float);

    void* dSend = nullptr;
    void* dRecv = nullptr;
    ASSERT_MPI_EQ(ncclSuccess, ncclMemAlloc(&dSend, sendBytes));
    ASSERT_MPI_EQ(ncclSuccess, ncclMemAlloc(&dRecv, recvBytes));
    auto memCleanup = makeScopeGuard([&]() {
      if (dSend) (void)ncclMemFree(dSend);
      if (dRecv) (void)ncclMemFree(dRecv);
    });

    ncclWindow_t sendWin = nullptr, recvWin = nullptr;
    ASSERT_MPI_EQ(ncclSuccess,
        ncclCommWindowRegister(comm, dSend, sendBytes, &sendWin, NCCL_WIN_COLL_SYMMETRIC));
    ASSERT_MPI_EQ(ncclSuccess,
        ncclCommWindowRegister(comm, dRecv, recvBytes, &recvWin, NCCL_WIN_COLL_SYMMETRIC));
    auto winCleanup = makeScopeGuard([&]() {
      if (sendWin) (void)ncclCommWindowDeregister(comm, sendWin);
      if (recvWin) (void)ncclCommWindowDeregister(comm, recvWin);
    });

    std::vector<float> hostSend(sendElems);
    for (size_t j = 0; j < sendElems; j++)
      hostSend[j] = static_cast<float>(j + static_cast<size_t>(rank));
    std::vector<float> hostRecv(count, -1.0f);
    ASSERT_MPI_EQ(hipSuccess,
        hipMemcpy(dSend, hostSend.data(), sendBytes, hipMemcpyHostToDevice));
    ASSERT_MPI_EQ(hipSuccess,
        hipMemcpy(dRecv, hostRecv.data(), recvBytes, hipMemcpyHostToDevice));

    MPI_Barrier(MPI_COMM_WORLD);

    ASSERT_MPI_EQ(ncclSuccess,
        ncclReduceScatter(dSend, dRecv, count, ncclFloat32, ncclAvg, comm, stream));
    ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(stream));

    MPI_Barrier(MPI_COMM_WORLD);

    // Avg = sum/nRanks; expected[i] on rank r = (r*count + i) + (nRanks-1)/2.
    // The kernel multiplies by a float 1/nRanks, so allow a small tolerance.
    ASSERT_EQ(hipSuccess,
        hipMemcpy(hostRecv.data(), dRecv, recvBytes, hipMemcpyDeviceToHost));
    const double sumOfRanks = static_cast<double>(nRanks) * (nRanks - 1) / 2.0;
    for (size_t i = 0; i < count; i++) {
      const double base = static_cast<double>(static_cast<size_t>(rank) * count + i);
      const double expected = (nRanks * base + sumOfRanks) / nRanks;
      const double tol = (expected < 0 ? -expected : expected) * 1e-5 + 1e-3;
      ASSERT_NEAR(expected, static_cast<double>(hostRecv[i]), tol)
          << "rank=" << rank << " i=" << i;
    }
  }
}

// rsAlgoHier with counts that span several chunks and end in a partial one.
// NCCL_SYM_RS_GIN_CHUNK_SIZE=4096 sizes the per-block accumulator to 8 KiB (2048
// floats, the chunk cap) and NCCL_SYM_CTAS=1 gives one block the whole count.
// NCCL_PARAM caches both on first read, so they must come from the launch environment.
TEST_F(GinMPIDeviceTests, ReduceScatter_RailA2AChunkRemainder) {
  if (requestedGinType() == NCCL_NET_DEVICE_GIN_ROCSHMEM_GDA)
    GTEST_SKIP() << "Skipping symmetric ReduceScatter (RailA2A_LsaLD) for rocSHMEM-GDA";
  if (requestedGinType() == NCCL_NET_DEVICE_GIN_ANVIL_SDMA)
    GTEST_SKIP() << "Symmetric ReduceScatter not supported for anvil-sdma: single-node backend";
  if (auto reason = ginProxyTestSkipReason(); !reason.empty())
    GTEST_SKIP() << reason;

  if (auto reason = crossNodeReason(); !reason.empty())
    GTEST_SKIP() << reason;

  if (auto reason = intraNodeSymReason(); !reason.empty())
    GTEST_SKIP() << reason;

  if (!validateTestPrerequisites(/*min_processes=*/2, /*max_processes=*/8))
    GTEST_SKIP() << "Requires 2-8 ranks";

  constexpr uint32_t kChunkBytes = 4096;
  auto envIs = [](const char* name, const char* value) {
    const char* e = std::getenv(name);
    return e != nullptr && std::strcmp(e, value) == 0;
  };
  if (!MPIHelpers::allRanksTrue(envIs("NCCL_SYM_RS_GIN_CHUNK_SIZE", "4096") && envIs("NCCL_SYM_CTAS", "1")))
    GTEST_SKIP() << "Requires NCCL_SYM_RS_GIN_CHUNK_SIZE=4096 and NCCL_SYM_CTAS=1 in the launch environment on every rank";

  ASSERT_EQ(ncclSuccess, createTestCommunicator());
  ncclComm_t  comm   = getActiveCommunicator();
  hipStream_t stream = getActiveStream();

  int rank = -1, nRanks = -1;
  ncclCommUserRank(comm, &rank);
  ncclCommCount(comm, &nRanks);
  ASSERT_GE(nRanks, 2);
  ASSERT_LE(nRanks, 8);

  // Accumulator holds 2 chunks of kChunkBytes; the kernel caps a chunk at its float capacity.
  constexpr uint32_t kAccumBytes = 2 * kChunkBytes;
  constexpr size_t kMaxChunkElts = kAccumBytes / sizeof(float);
  // Full chunks plus a remainder; 2065 and 7145 also leave a non-16-byte tail.
  const std::vector<size_t> counts = {2 * kMaxChunkElts + 1000, kMaxChunkElts + 17, 3 * kMaxChunkElts + 1001};
  const size_t maxCount = *std::max_element(counts.begin(), counts.end());
  if (auto reason = gfx1250SymRsSkipReason(comm, maxCount * nRanks * sizeof(float)); !reason.empty())
    GTEST_SKIP() << reason;
  constexpr size_t kGuardElems = 64;
  constexpr float kGuard = -7777.0f;
  // Shifts every input per repeat so a stale result from the previous round cannot match.
  constexpr size_t kRepeatShift = size_t{1} << 16;
  constexpr int kRepeats = 2;

  for (size_t count : counts) {
    SCOPED_TRACE(::testing::Message() << "count=" << count);

    const size_t sendElems = count * static_cast<size_t>(nRanks);
    const size_t sendBytes = sendElems * sizeof(float);
    const size_t recvElems = count + kGuardElems;
    const size_t recvBytes = recvElems * sizeof(float);

    void* dSend = nullptr;
    void* dRecv = nullptr;
    ASSERT_MPI_EQ(ncclSuccess, ncclMemAlloc(&dSend, sendBytes));
    ASSERT_MPI_EQ(ncclSuccess, ncclMemAlloc(&dRecv, recvBytes));
    // Cleanup failures fail the test; EXPECT is non-fatal, so every rank still runs the collective deregister.
    auto memCleanup = makeScopeGuard([&]() {
      if (dSend) EXPECT_EQ(ncclSuccess, ncclMemFree(dSend));
      if (dRecv) EXPECT_EQ(ncclSuccess, ncclMemFree(dRecv));
    });

    ncclWindow_t sendWin = nullptr, recvWin = nullptr;
    ASSERT_MPI_EQ(ncclSuccess,
        ncclCommWindowRegister(comm, dSend, sendBytes, &sendWin, NCCL_WIN_COLL_SYMMETRIC));
    ASSERT_MPI_EQ(ncclSuccess,
        ncclCommWindowRegister(comm, dRecv, recvBytes, &recvWin, NCCL_WIN_COLL_SYMMETRIC));
    auto winCleanup = makeScopeGuard([&]() {
      if (sendWin) EXPECT_EQ(ncclSuccess, ncclCommWindowDeregister(comm, sendWin));
      if (recvWin) EXPECT_EQ(ncclSuccess, ncclCommWindowDeregister(comm, recvWin));
    });

    // A silent fallback to a non-symmetric backend must not pass.
    int algo = -1, proto = -1, nCh = -1;
    ASSERT_MPI_EQ(ncclSuccess, rcclGetCollImplInfo(comm, ncclFuncReduceScatter, count, ncclFloat32, ncclSum, dSend,
                                                   dRecv, /*graphCapturing=*/0, &algo, &proto, &nCh));
    ASSERT_MPI_TRUE(algo == static_cast<int>(RCCL_SYMMETRIC) || algo == static_cast<int>(RCCL_SYMMETRIC_TDM));
    // The query initialized the symmetric state. Both vars came from the launch environment, so a mismatch
    // means the accumulator sizing or the CTA override changed and the counts above no longer test chunking.
    ASSERT_MPI_EQ(kAccumBytes, comm->symkState.kcomm.rsGinAccumBytesPerBlock);
    ASSERT_MPI_EQ(1, nCh);

    std::vector<float> hostRecv(recvElems, -1.0f);
    std::fill(hostRecv.begin() + count, hostRecv.end(), kGuard);
    ASSERT_MPI_EQ(hipSuccess,
        hipMemcpy(dRecv, hostRecv.data(), recvBytes, hipMemcpyHostToDevice));

    std::vector<float> hostSend(sendElems);
    for (int rep = 0; rep < kRepeats; rep++) {
      SCOPED_TRACE(::testing::Message() << "repeat=" << rep);
      const size_t shift = static_cast<size_t>(rep) * kRepeatShift;
      for (size_t j = 0; j < sendElems; j++)
        hostSend[j] = static_cast<float>(j + static_cast<size_t>(rank) + shift);
      ASSERT_MPI_EQ(hipSuccess,
          hipMemcpy(dSend, hostSend.data(), sendBytes, hipMemcpyHostToDevice));

      MPI_Barrier(MPI_COMM_WORLD);

      ASSERT_MPI_EQ(ncclSuccess,
          ncclReduceScatter(dSend, dRecv, count, ncclFloat32, ncclSum, comm, stream));
      ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(stream));

      MPI_Barrier(MPI_COMM_WORLD);

      // Expected[i] on rank r = nRanks*(r*count + i + shift) + nRanks*(nRanks-1)/2 (< 2^24, exact).
      ASSERT_MPI_EQ(hipSuccess,
          hipMemcpy(hostRecv.data(), dRecv, recvBytes, hipMemcpyDeviceToHost));
      const double sumOfRanks = static_cast<double>(nRanks) * (nRanks - 1) / 2.0;
      size_t nBad = 0;
      for (size_t i = 0; i < recvElems; i++) {
        const double base = static_cast<double>(static_cast<size_t>(rank) * count + i + shift);
        const float expected = i < count ? static_cast<float>(nRanks * base + sumOfRanks) : kGuard;
        if (hostRecv[i] != expected && nBad++ == 0)
          ADD_FAILURE() << "rank=" << rank << " i=" << i << (i < count ? "" : " (guard)")
                        << " expected=" << expected << " got=" << hostRecv[i];
      }
      ASSERT_MPI_EQ(size_t{0}, nBad);
    }
  }
}

TEST_F(GinMPIDeviceTests, AllGather_Symmetric) {
  if (auto reason = symmetricCollSkipReason("AllGather (RailRing_LsaST)"); !reason.empty())
    GTEST_SKIP() << reason;

  if (!validateTestPrerequisites(/*min_processes=*/2, /*max_processes=*/8,
                                 /*require_power_of_two=*/false))
    GTEST_SKIP() << "Requires 2-8 ranks";

  MPIHelpers::MpiEnvGuard symKernelGuard("NCCL_SYM_KERNEL", "AllGather_RailRing_LsaST");
  ASSERT_EQ(ncclSuccess, createTestCommunicator());
  ncclComm_t  comm   = getActiveCommunicator();
  hipStream_t stream = getActiveStream();

  int rank = -1, nRanks = -1;
  ncclCommUserRank(comm, &rank);
  ncclCommCount(comm, &nRanks);
  ASSERT_GE(nRanks, 2);
  ASSERT_LE(nRanks, 8);

  // 1 (alignment/tail edges), 1024 (medium), 65536 (saturating), 524288 (multi-chunk).
  const std::vector<size_t> counts = {1, 1024, size_t{1} << 16, size_t{1} << 19};
  if (auto reason = railRingAllGatherWindowSkipReason(comm, counts.back() * nRanks * sizeof(float));
      !reason.empty())
    GTEST_SKIP() << reason;

  for (size_t count : counts) {
    SCOPED_TRACE(::testing::Message() << "count=" << count);

    // Send buffer holds this rank's block; recv holds one block per rank.
    const size_t sendBytes = count * sizeof(float);
    const size_t recvElems = count * static_cast<size_t>(nRanks);
    const size_t recvBytes = recvElems * sizeof(float);

    void* dSend = nullptr;
    void* dRecv = nullptr;
    ASSERT_MPI_EQ(ncclSuccess, ncclMemAlloc(&dSend, sendBytes));
    ASSERT_MPI_EQ(ncclSuccess, ncclMemAlloc(&dRecv, recvBytes));
    auto memCleanup = makeScopeGuard([&]() {
      if (dSend) (void)ncclMemFree(dSend);
      if (dRecv) (void)ncclMemFree(dRecv);
    });

    ncclWindow_t sendWin = nullptr, recvWin = nullptr;
    ASSERT_MPI_EQ(ncclSuccess,
        ncclCommWindowRegister(comm, dSend, sendBytes, &sendWin, NCCL_WIN_COLL_SYMMETRIC));
    ASSERT_MPI_EQ(ncclSuccess,
        ncclCommWindowRegister(comm, dRecv, recvBytes, &recvWin, NCCL_WIN_COLL_SYMMETRIC));
    auto winCleanup = makeScopeGuard([&]() {
      if (sendWin) (void)ncclCommWindowDeregister(comm, sendWin);
      if (recvWin) (void)ncclCommWindowDeregister(comm, recvWin);
    });
    ASSERT_MPI_NE(sendWin, nullptr);
    ASSERT_MPI_NE(recvWin, nullptr);

    std::vector<float> hostSend(count);
    for (size_t i = 0; i < count; i++)
      hostSend[i] = static_cast<float>(static_cast<size_t>(rank) * count + i);
    std::vector<float> hostRecv(recvElems, -1.0f);
    ASSERT_MPI_EQ(hipSuccess,
        hipMemcpy(dSend, hostSend.data(), sendBytes, hipMemcpyHostToDevice));
    ASSERT_MPI_EQ(hipSuccess,
        hipMemcpy(dRecv, hostRecv.data(), recvBytes, hipMemcpyHostToDevice));

    int algorithm = -1, protocol = -1, channels = 0;
    ASSERT_MPI_EQ(ncclSuccess, rcclGetCollImplInfo(comm, ncclFuncAllGather, count, ncclFloat32, ncclSum,
        dSend, dRecv, /*graphCapturing=*/0, &algorithm, &protocol, &channels));
    ASSERT_MPI_EQ(static_cast<int>(RCCL_SYMMETRIC), algorithm);

    MPI_Barrier(MPI_COMM_WORLD);

    ASSERT_MPI_EQ(ncclSuccess,
        ncclAllGather(dSend, dRecv, count, ncclFloat32, comm, stream));
    ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(stream));

    MPI_Barrier(MPI_COMM_WORLD);

    ASSERT_EQ(hipSuccess,
        hipMemcpy(hostRecv.data(), dRecv, recvBytes, hipMemcpyDeviceToHost));
    for (size_t j = 0; j < recvElems; j++)
      ASSERT_EQ(static_cast<float>(j), hostRecv[j])
          << "rank=" << rank << " j=" << j << " (src=" << j / count << " i=" << j % count << ")";
  }
}

TEST_F(GinMPIDeviceTests, AllGather_Symmetric_InPlace) {
  if (auto reason = symmetricCollSkipReason("AllGather (RailRing_LsaST)"); !reason.empty())
    GTEST_SKIP() << reason;

  if (!validateTestPrerequisites(/*min_processes=*/2, /*max_processes=*/8,
                                 /*require_power_of_two=*/false))
    GTEST_SKIP() << "Requires 2-8 ranks";

  MPIHelpers::MpiEnvGuard symKernelGuard("NCCL_SYM_KERNEL", "AllGather_RailRing_LsaST");
  ASSERT_EQ(ncclSuccess, createTestCommunicator());
  ncclComm_t  comm   = getActiveCommunicator();
  hipStream_t stream = getActiveStream();

  int rank = -1, nRanks = -1;
  ncclCommUserRank(comm, &rank);
  ncclCommCount(comm, &nRanks);
  ASSERT_GE(nRanks, 2);
  ASSERT_LE(nRanks, 8);

  // 1 (alignment/tail edges), 1024 (medium), 65536 (saturating), 524288 (multi-chunk).
  const std::vector<size_t> counts = {1, 1024, size_t{1} << 16, size_t{1} << 19};
  if (auto reason = railRingAllGatherWindowSkipReason(comm, counts.back() * nRanks * sizeof(float));
      !reason.empty())
    GTEST_SKIP() << reason;

  for (size_t count : counts) {
    SCOPED_TRACE(::testing::Message() << "count=" << count);

    // One buffer holds one block per rank; this rank's block is the send buffer.
    const size_t recvElems = count * static_cast<size_t>(nRanks);
    const size_t recvBytes = recvElems * sizeof(float);
    const size_t ownOffset = static_cast<size_t>(rank) * count;

    void* dRecv = nullptr;
    ASSERT_MPI_EQ(ncclSuccess, ncclMemAlloc(&dRecv, recvBytes));
    auto memCleanup = makeScopeGuard([&]() {
      if (dRecv) (void)ncclMemFree(dRecv);
    });

    ncclWindow_t recvWin = nullptr;
    ASSERT_MPI_EQ(ncclSuccess,
        ncclCommWindowRegister(comm, dRecv, recvBytes, &recvWin, NCCL_WIN_COLL_SYMMETRIC));
    auto winCleanup = makeScopeGuard([&]() {
      if (recvWin) (void)ncclCommWindowDeregister(comm, recvWin);
    });
    ASSERT_MPI_NE(recvWin, nullptr);

    float* dSend = static_cast<float*>(dRecv) + ownOffset;

    std::vector<float> hostRecv(recvElems, -1.0f);
    for (size_t i = 0; i < count; i++)
      hostRecv[ownOffset + i] = static_cast<float>(ownOffset + i);
    ASSERT_MPI_EQ(hipSuccess,
        hipMemcpy(dRecv, hostRecv.data(), recvBytes, hipMemcpyHostToDevice));

    int algorithm = -1, protocol = -1, channels = 0;
    ASSERT_MPI_EQ(ncclSuccess, rcclGetCollImplInfo(comm, ncclFuncAllGather, count, ncclFloat32, ncclSum,
        dSend, dRecv, /*graphCapturing=*/0, &algorithm, &protocol, &channels));
    ASSERT_MPI_EQ(static_cast<int>(RCCL_SYMMETRIC), algorithm);

    MPI_Barrier(MPI_COMM_WORLD);

    ASSERT_MPI_EQ(ncclSuccess,
        ncclAllGather(dSend, dRecv, count, ncclFloat32, comm, stream));
    ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(stream));

    MPI_Barrier(MPI_COMM_WORLD);

    ASSERT_EQ(hipSuccess,
        hipMemcpy(hostRecv.data(), dRecv, recvBytes, hipMemcpyDeviceToHost));
    for (size_t j = 0; j < recvElems; j++)
      ASSERT_EQ(static_cast<float>(j), hostRecv[j])
          << "rank=" << rank << " j=" << j << " (src=" << j / count << " i=" << j % count << ")";
  }
}

// uint8 RailRing AllGather whose LSA broadcast ends in a ragged byte tail (nBytes % 4 == 1).
TEST_F(GinMPIDeviceTests, AllGather_RailRing_ByteTail) {
  if (auto reason = railRingAllGatherSkipReason(); !reason.empty())
    GTEST_SKIP() << reason;

  if (!validateTestPrerequisites(/*min_processes=*/2, /*max_processes=*/8,
                                 /*require_power_of_two=*/false))
    GTEST_SKIP() << "Requires 2-8 ranks";

  // Read at communicator init; a forced kernel that cannot run fails the call instead of falling back.
  MPIHelpers::MpiEnvGuard symKernelGuard("NCCL_SYM_KERNEL", "AllGather_RailRing_LsaST");
  ASSERT_EQ(ncclSuccess, createTestCommunicator());
  ncclComm_t  comm   = getActiveCommunicator();
  hipStream_t stream = getActiveStream();

  int rank = -1, nRanks = -1;
  ncclCommUserRank(comm, &rank);
  ncclCommCount(comm, &nRanks);
  ASSERT_GE(nRanks, 2);
  ASSERT_LE(nRanks, 8);

  // Odd byte counts misalign every peer's head and leave a 1-byte tail after the 16 B and 4 B tiers.
  const std::vector<size_t> counts = {17, 1021, 4101, 12301};
  if (auto reason = railRingAllGatherWindowSkipReason(comm, counts.back() * nRanks); !reason.empty())
    GTEST_SKIP() << reason;
  // Never 0xFF, the prefill, so an unwritten byte cannot match.
  auto pattern = [](size_t src, size_t i) { return static_cast<uint8_t>((i + 37 * src) % 251); };
  // Trailing bytes past each buffer; catches a tail written or read one past the block.
  constexpr size_t kGuard = 64;

  for (size_t count : counts) {
    for (bool inPlace : {false, true}) {
      SCOPED_TRACE(::testing::Message() << "count=" << count << " inPlace=" << inPlace);

      const size_t recvBytes = count * static_cast<size_t>(nRanks);
      const size_t ownOffset = static_cast<size_t>(rank) * count;

      void* dSendBuf = nullptr;
      void* dRecv = nullptr;
      if (!inPlace) ASSERT_MPI_EQ(ncclSuccess, ncclMemAlloc(&dSendBuf, count + kGuard));
      ASSERT_MPI_EQ(ncclSuccess, ncclMemAlloc(&dRecv, recvBytes + kGuard));
      auto memCleanup = makeScopeGuard([&]() {
        if (dSendBuf) (void)ncclMemFree(dSendBuf);
        if (dRecv) (void)ncclMemFree(dRecv);
      });

      ncclWindow_t sendWin = nullptr, recvWin = nullptr;
      if (!inPlace) {
        ASSERT_MPI_EQ(ncclSuccess,
            ncclCommWindowRegister(comm, dSendBuf, count + kGuard, &sendWin, NCCL_WIN_COLL_SYMMETRIC));
      }
      ASSERT_MPI_EQ(ncclSuccess,
          ncclCommWindowRegister(comm, dRecv, recvBytes + kGuard, &recvWin, NCCL_WIN_COLL_SYMMETRIC));
      auto winCleanup = makeScopeGuard([&]() {
        if (sendWin) (void)ncclCommWindowDeregister(comm, sendWin);
        if (recvWin) (void)ncclCommWindowDeregister(comm, recvWin);
      });
      ASSERT_MPI_NE(recvWin, nullptr);

      uint8_t* dSend = inPlace ? static_cast<uint8_t*>(dRecv) + ownOffset : static_cast<uint8_t*>(dSendBuf);

      // Send padding is 0xFE (never a pattern byte), so an over-read tail shows up in the recv guard.
      std::vector<uint8_t> hostSend(count + kGuard, 0xFE);
      for (size_t i = 0; i < count; i++) hostSend[i] = pattern(static_cast<size_t>(rank), i);
      std::vector<uint8_t> hostRecv(recvBytes + kGuard, 0xFF);
      if (inPlace) std::copy(hostSend.begin(), hostSend.begin() + count, hostRecv.begin() + ownOffset);
      ASSERT_MPI_EQ(hipSuccess, hipMemcpy(dRecv, hostRecv.data(), hostRecv.size(), hipMemcpyHostToDevice));
      if (!inPlace)
        ASSERT_MPI_EQ(hipSuccess, hipMemcpy(dSend, hostSend.data(), hostSend.size(), hipMemcpyHostToDevice));

      int algo = -1, proto = -1, nChannels = 0;
      ASSERT_MPI_EQ(ncclSuccess, rcclGetCollImplInfo(comm, ncclFuncAllGather, count, ncclUint8, ncclSum, dSend,
                                                     dRecv, /*graphCapturing=*/0, &algo, &proto, &nChannels));
      ASSERT_MPI_EQ(static_cast<int>(RCCL_SYMMETRIC), algo);

      MPI_Barrier(MPI_COMM_WORLD);

      ASSERT_MPI_EQ(ncclSuccess, ncclAllGather(dSend, dRecv, count, ncclUint8, comm, stream));
      ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(stream));

      MPI_Barrier(MPI_COMM_WORLD);

      ASSERT_MPI_EQ(hipSuccess, hipMemcpy(hostRecv.data(), dRecv, hostRecv.size(), hipMemcpyDeviceToHost));
      // Bytes past recvBytes are the guard band and must stay 0xFF.
      auto expectedAt = [&](size_t j) { return j < recvBytes ? pattern(j / count, j % count) : uint8_t{0xFF}; };
      size_t firstBad = hostRecv.size();
      for (size_t j = 0; j < hostRecv.size(); j++) {
        if (hostRecv[j] != expectedAt(j)) {
          firstBad = j;
          break;
        }
      }
      if (firstBad != hostRecv.size()) {
        ADD_FAILURE() << "rank=" << rank << " j=" << firstBad << " (src=" << firstBad / count
                      << " i=" << firstBad % count << ") expected=" << static_cast<int>(expectedAt(firstBad))
                      << " got=" << static_cast<int>(hostRecv[firstBad]);
      }
      ASSERT_MPI_EQ(hostRecv.size(), firstBad);
    }
  }
}

// One CTA carries the whole per-rank count, so lsaRank 1 starts 1 MiB in, wraps, and ends on a ragged chunk.
TEST_F(GinMPIDeviceTests, AllGather_RailRing_MultiChunk) {
  if (auto reason = railRingAllGatherSkipReason(); !reason.empty())
    GTEST_SKIP() << reason;

  if (!validateTestPrerequisites(/*min_processes=*/2, /*max_processes=*/8))
    GTEST_SKIP() << "Requires 2-8 ranks";

  // NCCL_SYM_CTAS is cached on first read, so it must come from the launch environment.
  const char* ctasEnv = std::getenv("NCCL_SYM_CTAS");
  if (!MPIHelpers::allRanksTrue(ctasEnv != nullptr && std::strcmp(ctasEnv, "1") == 0))
    GTEST_SKIP() << "Requires NCCL_SYM_CTAS=1 in the launch environment on every rank";

  // Read at communicator init; a forced kernel that cannot run fails the call instead of falling back.
  MPIHelpers::MpiEnvGuard symKernelGuard("NCCL_SYM_KERNEL", "AllGather_RailRing_LsaST");
  ASSERT_EQ(ncclSuccess, createTestCommunicator());
  ncclComm_t  comm   = getActiveCommunicator();
  hipStream_t stream = getActiveStream();

  int rank = -1, nRanks = -1;
  ncclCommUserRank(comm, &rank);
  ncclCommCount(comm, &nRanks);
  ASSERT_GE(nRanks, 2);
  ASSERT_LE(nRanks, 8);

  // 3,149,836 bytes: lsaRank 1 sends chunks at 1, 2 and 3 MiB (the last 4108 bytes), then wraps to 0.
  constexpr size_t count = 787459;
  if (auto reason = railRingAllGatherWindowSkipReason(comm, count * nRanks * sizeof(float)); !reason.empty())
    GTEST_SKIP() << reason;
  // Mirror agAlgoHier's start offset for lsaRank 1 (multiplier 1) so a change to either kernel constant
  // fails the build instead of leaving a test that no longer rotates, wraps or ends ragged.
  constexpr size_t kChunkBytes = ncclSymkAllGather_RailRing_ChunkSize;
  constexpr size_t kBlockBytes = count * sizeof(float);
  constexpr size_t kLsaRank1Start =
    static_cast<size_t>(ncclSymkMcPerRankOffsetBytes) % kBlockBytes / kChunkBytes * kChunkBytes;
  static_assert(kLsaRank1Start != 0, "lsaRank 1 must start past chunk 0 so its chunk walk wraps");
  static_assert(kBlockBytes - kLsaRank1Start > kChunkBytes, "lsaRank 1 must send >=2 chunks before wrapping");
  static_assert(kBlockBytes % kChunkBytes != 0, "the block must end on a ragged chunk");
  const size_t sendBytes = count * sizeof(float);
  const size_t recvElems = count * static_cast<size_t>(nRanks);
  const size_t recvBytes = recvElems * sizeof(float);
  // Distinct per run and never the -1 prefill, so a stale or skipped chunk cannot match.
  auto expected = [](int run, size_t j) {
    return run == 0 ? static_cast<float>(j) : -static_cast<float>(j + 2);
  };

  for (bool inPlace : {false, true}) {
    SCOPED_TRACE(::testing::Message() << "inPlace=" << inPlace);
    const size_t ownOffset = static_cast<size_t>(rank) * count;

    void* dSendBuf = nullptr;
    void* dRecv = nullptr;
    if (!inPlace) ASSERT_MPI_EQ(ncclSuccess, ncclMemAlloc(&dSendBuf, sendBytes));
    ASSERT_MPI_EQ(ncclSuccess, ncclMemAlloc(&dRecv, recvBytes));
    auto memCleanup = makeScopeGuard([&]() {
      if (dSendBuf) (void)ncclMemFree(dSendBuf);
      if (dRecv) (void)ncclMemFree(dRecv);
    });

    ncclWindow_t sendWin = nullptr, recvWin = nullptr;
    if (!inPlace) {
      ASSERT_MPI_EQ(ncclSuccess,
          ncclCommWindowRegister(comm, dSendBuf, sendBytes, &sendWin, NCCL_WIN_COLL_SYMMETRIC));
    }
    ASSERT_MPI_EQ(ncclSuccess,
        ncclCommWindowRegister(comm, dRecv, recvBytes, &recvWin, NCCL_WIN_COLL_SYMMETRIC));
    auto winCleanup = makeScopeGuard([&]() {
      if (sendWin) (void)ncclCommWindowDeregister(comm, sendWin);
      if (recvWin) (void)ncclCommWindowDeregister(comm, recvWin);
    });
    ASSERT_MPI_NE(recvWin, nullptr);

    float* dSend = inPlace ? static_cast<float*>(dRecv) + ownOffset : static_cast<float*>(dSendBuf);

    int algo = -1, proto = -1, nChannels = 0;
    ASSERT_MPI_EQ(ncclSuccess, rcclGetCollImplInfo(comm, ncclFuncAllGather, count, ncclFloat32, ncclSum, dSend,
                                                   dRecv, /*graphCapturing=*/0, &algo, &proto, &nChannels));
    ASSERT_MPI_EQ(static_cast<int>(RCCL_SYMMETRIC), algo);
    ASSERT_MPI_EQ(1, nChannels);

    // Back-to-back runs on one comm also check the signal credit each call carries into the next.
    for (int run = 0; run < 2; run++) {
      SCOPED_TRACE(::testing::Message() << "run=" << run);

      std::vector<float> hostSend(count);
      for (size_t i = 0; i < count; i++) hostSend[i] = expected(run, ownOffset + i);
      std::vector<float> hostRecv(recvElems, -1.0f);
      if (inPlace) std::copy(hostSend.begin(), hostSend.end(), hostRecv.begin() + ownOffset);
      ASSERT_MPI_EQ(hipSuccess, hipMemcpy(dRecv, hostRecv.data(), recvBytes, hipMemcpyHostToDevice));
      if (!inPlace) {
        ASSERT_MPI_EQ(hipSuccess, hipMemcpy(dSend, hostSend.data(), sendBytes, hipMemcpyHostToDevice));
      }

      MPI_Barrier(MPI_COMM_WORLD);

      ASSERT_MPI_EQ(ncclSuccess, ncclAllGather(dSend, dRecv, count, ncclFloat32, comm, stream));
      ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(stream));

      MPI_Barrier(MPI_COMM_WORLD);

      ASSERT_MPI_EQ(hipSuccess, hipMemcpy(hostRecv.data(), dRecv, recvBytes, hipMemcpyDeviceToHost));
      size_t firstBad = recvElems;
      for (size_t j = 0; j < recvElems; j++) {
        if (hostRecv[j] != expected(run, j)) {
          firstBad = j;
          break;
        }
      }
      if (firstBad != recvElems) {
        ADD_FAILURE() << "rank=" << rank << " j=" << firstBad << " (src=" << firstBad / count
                      << " byte=" << (firstBad % count) * sizeof(float) << ") expected="
                      << expected(run, firstBad) << " got=" << hostRecv[firstBad];
      }
      ASSERT_MPI_EQ(recvElems, firstBad);
    }
  }
}

// GIN_CONNECTION_NONE DevComm then PROXY put: must complete (no thread-start hang).
TEST_F(GinMPIDeviceTests, Recycle_NonGinThenProxyPut) {
  if (auto reason = proxyNthreadsTwoRankSkipReason(); !reason.empty()) GTEST_SKIP() << reason;

  ASSERT_EQ(ncclSuccess, createTestCommunicator());
  SKIP_IF_GIN_UNSUPPORTED();
  ncclComm_t comm = getActiveCommunicator();
  checkProxyNthreads_ = true;

  ncclDevCommRequirements none = NCCL_DEV_COMM_REQUIREMENTS_INITIALIZER;
  none.ginConnectionType = NCCL_GIN_CONNECTION_NONE;
  ncclDevComm skipped{};
  ncclResult_t skippedSt = ncclDevCommCreate(comm, &none, &skipped);
  bool skippedLive = (skippedSt == ncclSuccess);
  auto skippedCleanup = makeScopeGuard([&]() {
    if (skippedLive) (void)ncclDevCommDestroy(comm, &skipped);
  });
  ASSERT_MPI_EQ(ncclSuccess, skippedSt);
  ncclResult_t skippedDestroySt = ncclDevCommDestroy(comm, &skipped);
  skippedLive = false;
  ASSERT_MPI_EQ(ncclSuccess, skippedDestroySt);
  MPI_Barrier(MPI_COMM_WORLD);

  runPutWaitRoundTrip(comm, getActiveStream());
}

// GIN DevComm then GIN_CONNECTION_NONE DevComm: the second gets no GIN contexts (AICOMRCCL-3230).
TEST_F(GinMPIDeviceTests, GinThenNonGin_NonGinGetsNoGinContexts) {
  // The GIN DevComm needs symmetric memory; without it ncclDevCommCreate fails rather than skipping.
  if (auto reason = cuMemReason(); !reason.empty()) GTEST_SKIP() << reason;

  ASSERT_EQ(ncclSuccess, createTestCommunicator());
  SKIP_IF_GIN_UNSUPPORTED();
  ncclComm_t comm = getActiveCommunicator();

  ncclDevCommRequirements reqs = defaultGinReqs();
  ncclDevComm gin{};
  ncclResult_t ginSt = ncclDevCommCreate(comm, &reqs, &gin);
  bool ginLive = (ginSt == ncclSuccess);
  auto ginCleanup = makeScopeGuard([&]() {
    if (ginLive) (void)ncclDevCommDestroy(comm, &gin);
  });
  ASSERT_MPI_EQ(ncclSuccess, ginSt);
  ASSERT_MPI_GT((int)gin.ginContextCount, 0);

  ncclDevCommRequirements none = NCCL_DEV_COMM_REQUIREMENTS_INITIALIZER;
  none.ginConnectionType = NCCL_GIN_CONNECTION_NONE;
  ncclDevComm nonGin{};
  ncclResult_t nonGinSt = ncclDevCommCreate(comm, &none, &nonGin);
  bool nonGinLive = (nonGinSt == ncclSuccess);
  auto nonGinCleanup = makeScopeGuard([&]() {
    if (nonGinLive) (void)ncclDevCommDestroy(comm, &nonGin);
  });
  ASSERT_MPI_EQ(ncclSuccess, nonGinSt);
  ASSERT_MPI_EQ(0, (int)nonGin.ginContextCount);

  ncclResult_t nonGinDestroySt = ncclDevCommDestroy(comm, &nonGin);
  nonGinLive = false;
  ASSERT_MPI_EQ(ncclSuccess, nonGinDestroySt);
  ncclResult_t ginDestroySt = ncclDevCommDestroy(comm, &gin);
  ginLive = false;
  ASSERT_MPI_EQ(ncclSuccess, ginDestroySt);
}

// Destroy a PROXY DevComm, create another: put/waitSignal still succeeds.
TEST_F(GinMPIDeviceTests, Recycle_DestroyThenProxyPut) {
  if (auto reason = proxyNthreadsTwoRankSkipReason(); !reason.empty()) GTEST_SKIP() << reason;

  ASSERT_EQ(ncclSuccess, createTestCommunicator());
  SKIP_IF_GIN_UNSUPPORTED();
  ncclComm_t comm = getActiveCommunicator();
  checkProxyNthreads_ = true;

  ncclDevCommRequirements reqs = defaultGinReqs();
  reqs.railGinBarrierCount = 1;
  reqs.ginSignalCount = 1;
  ncclDevComm first{};
  ncclResult_t firstSt = ncclDevCommCreate(comm, &reqs, &first);
  bool firstLive = (firstSt == ncclSuccess);
  auto firstCleanup = makeScopeGuard([&]() {
    if (firstLive) (void)ncclDevCommDestroy(comm, &first);
  });
  ASSERT_MPI_EQ(ncclSuccess, firstSt);
  ncclResult_t firstDestroySt = ncclDevCommDestroy(comm, &first);
  firstLive = false;
  ASSERT_MPI_EQ(ncclSuccess, firstDestroySt);
  MPI_Barrier(MPI_COMM_WORLD);

  runPutWaitRoundTrip(comm, getActiveStream());
}

class GinProxyNthreadsSplitTests : public GinMPIDeviceTests {
 protected:
  ncclResult_t createTestCommunicator() override {
    int world_rank = MPIEnvironment::world_rank;
    int world_size = MPIEnvironment::world_size;
    if (world_rank == 0) RCCL_TEST_CHECK(ncclGetUniqueId(&nccl_id_));
    MPI_Bcast(&nccl_id_, sizeof(ncclUniqueId), MPI_BYTE, 0, MPI_COMM_WORLD);

    ncclConfig_t config = NCCL_CONFIG_INITIALIZER;
    config.splitShare = 1;

    RCCL_TEST_CHECK(ncclGroupStart());
    auto group_guard = makeScopeGuard([]() { (void)ncclGroupEnd(); });
    RCCL_TEST_CHECK(ncclCommInitRankConfig(&test_comm_, world_size, nccl_id_, world_rank, &config));
    auto comm_guard = makeScopeGuard([this]() {
      if (test_comm_) {
        (void)ncclCommDestroy(test_comm_);
        test_comm_ = nullptr;
      }
    });
    RCCL_TEST_CHECK(ncclGroupEnd());
    group_guard.dismiss();
    HIP_TEST_CHECK(hipStreamCreate(&test_stream_));
    comm_guard.dismiss();
    MPI_Barrier(MPI_COMM_WORLD);
    return ncclSuccess;
  }
};

// splitShare=1 child shares ginState; put on the child's DevComm succeeds.
TEST_F(GinProxyNthreadsSplitTests, SplitShare_SecondDevCommPut) {
  if (auto reason = proxyNthreadsTwoRankSkipReason(); !reason.empty()) GTEST_SKIP() << reason;

  ASSERT_EQ(ncclSuccess, createTestCommunicator());
  SKIP_IF_GIN_UNSUPPORTED();
  ncclComm_t parent = getActiveCommunicator();
  checkProxyNthreads_ = true;

  ncclDevCommRequirements reqs = defaultGinReqs();
  reqs.railGinBarrierCount = 1;
  reqs.ginSignalCount = 1;
  ncclDevComm parentDev{};
  ncclResult_t parentDevSt = ncclDevCommCreate(parent, &reqs, &parentDev);
  bool parentDevLive = (parentDevSt == ncclSuccess);
  auto parentDevCleanup = makeScopeGuard([&]() {
    if (parentDevLive) (void)ncclDevCommDestroy(parent, &parentDev);
  });
  ASSERT_MPI_EQ(ncclSuccess, parentDevSt);

  ncclComm_t child = nullptr;
  ASSERT_MPI_EQ(ncclSuccess, ncclCommSplit(parent, 0, getTestMpiRank(), &child, nullptr));
  ASSERT_MPI_TRUE(child != nullptr);
  auto childCleanup = makeScopeGuard([&]() {
    if (child) (void)ncclCommDestroy(child);
  });
  ASSERT_MPI_EQ(parent->sharedRes, child->sharedRes);

  MPI_Barrier(MPI_COMM_WORLD);
  runPutWaitRoundTrip(child, getActiveStream());
}

// Two ranks, two physical hosts, NCCL_GIN_TYPE unset (AICOMRCCL-3417). Outside
// a gfx1250 fabric pod Anvil SDMA must not stay active, because it can only
// reach a peer whose memory is fabric-mapped: PROXY is the default, a symmetric
// window registers, a default DevComm and an explicit PROXY DevComm each
// complete a cross-host put/signal, and an explicit Anvil DevComm is rejected.
// Inside one pod (MNNVL, one clique covering the communicator) with
// RCCL_GIN_ANVIL_FABRIC_POD=1 and RCCL_GIN_ANVIL_FABRIC_MEM=1 on every rank,
// Anvil stays active and an explicit Anvil DevComm must complete that
// put/signal itself. With both opt-ins set outside a pod, the test skips and
// names the missing condition.
TEST_F(GinMPIDeviceTests, MixedBackends_TwoNodeUnsetType) {
  if (auto reason = mixedBackendTwoNodeSkipReason(); !reason.empty()) GTEST_SKIP() << reason;
  if (auto reason = mpiCoordinatedSkipReason(
          !validateTestPrerequisites(/*min_processes=*/2, /*max_processes=*/2,
                                     /*require_power_of_two=*/false, /*min_nodes=*/2, /*max_nodes=*/2),
          "Requires exactly 2 ranks on 2 hosts");
      !reason.empty())
    GTEST_SKIP() << reason;

  ASSERT_EQ(ncclSuccess, createTestCommunicator());
  SKIP_IF_GIN_UNSUPPORTED();
  ncclComm_t comm = getActiveCommunicator();
  if (auto reason = mpiCoordinatedSkipReason(comm->topo->nHosts < 2, "Requires topo->nHosts >= 2");
      !reason.empty())
    GTEST_SKIP() << reason;
  ASSERT_MPI_EQ(true, comm->topo->nHosts >= 2);

  ncclCommProperties_t props = NCCL_COMM_PROPERTIES_INITIALIZER;
  ASSERT_MPI_EQ(ncclSuccess, ncclCommQueryProperties(comm, &props));
  auto envIsOne = [](const char* name) {
    const char* v = std::getenv(name);
    return v != nullptr && std::strcmp(v, "1") == 0;
  };
  if (envIsOne("RCCL_GIN_ANVIL_FABRIC_POD") && envIsOne("RCCL_GIN_ANVIL_FABRIC_MEM")) {
    // Both opt-ins ask for Anvil across hosts, so a missing pod condition skips
    // with its reason instead of passing on the PROXY assertions below.
    const std::string missing = fabricPodMissingReason(comm);
    if (auto reason = mpiCoordinatedSkipReason(!missing.empty(), missing.empty() ? nullptr : missing.c_str());
        !reason.empty())
      GTEST_SKIP() << reason;
    // ROCSHMEM_GDA ranks with Anvil, so the default may be either one.
    ASSERT_MPI_EQ(true, props.ginSupport[NCCL_GIN_TYPE_ANVIL_SDMA]);
    runPutWaitRoundTrip(comm, getActiveStream(), NCCL_GIN_TYPE_ANVIL_SDMA);
    return;
  }
  ASSERT_MPI_EQ(NCCL_GIN_TYPE_PROXY, props.ginType);
  ASSERT_MPI_EQ(true, props.ginSupport[NCCL_GIN_TYPE_PROXY]);
  ASSERT_MPI_EQ(false, props.ginSupport[NCCL_GIN_TYPE_ANVIL_SDMA]);

  ncclDevCommRequirements anvilReqs = defaultGinReqs();
  anvilReqs.ginType = NCCL_GIN_TYPE_ANVIL_SDMA;
  anvilReqs.railGinBarrierCount = 1;
  anvilReqs.ginSignalCount = 1;
  ncclDevComm anvil{};
  ncclResult_t anvilSt = ncclDevCommCreate(comm, &anvilReqs, &anvil);
  if (anvilSt == ncclSuccess) (void)ncclDevCommDestroy(comm, &anvil);
  ASSERT_MPI_EQ(ncclInternalError, anvilSt);

  // Default backend (ginType unset on the DevComm) and an explicit PROXY one.
  runPutWaitRoundTrip(comm, getActiveStream());
  ASSERT_MPI_TRUE(!HasFatalFailure());
  runPutWaitRoundTrip(comm, getActiveStream(), NCCL_GIN_TYPE_PROXY);
}

// 2 ranks per host, NCCL_GIN_TYPE unset (AICOMRCCL-3501): a per-host split keeps Anvil SDMA,
// since the drop keys on the comm's own nHosts, not the job's.
TEST_F(GinMPIDeviceTests, MixedBackends_TwoNodePerHostSplitKeepsAnvil) {
  if (auto reason = mixedBackendTwoNodeSkipReason(); !reason.empty()) GTEST_SKIP() << reason;
  int ranksPerNode = 0;
  const bool uniform = uniformNodeLocalRanks(&ranksPerNode);
  if (auto reason = mpiCoordinatedSkipReason(
          !validateTestPrerequisites(/*min_processes=*/4, /*max_processes=*/4,
                                     /*require_power_of_two=*/false, /*min_nodes=*/2, /*max_nodes=*/2) ||
              !uniform || ranksPerNode != 2,
          "Requires exactly 4 ranks, 2 on each of 2 hosts");
      !reason.empty())
    GTEST_SKIP() << reason;

  // No GIN gate on the world comm: only the per-host comms use GIN, and a
  // 2-host job without a GIN-capable NIC leaves the world comm with none.
  ASSERT_EQ(ncclSuccess, createTestCommunicator());
  ncclComm_t world = getActiveCommunicator();
  ASSERT_MPI_EQ(2, world->topo->nHosts);
  ncclCommProperties_t worldProps = NCCL_COMM_PROPERTIES_INITIALIZER;
  ASSERT_MPI_EQ(ncclSuccess, ncclCommQueryProperties(world, &worldProps));
  ASSERT_MPI_EQ(false, worldProps.ginSupport[NCCL_GIN_TYPE_ANVIL_SDMA]);

  ncclComm_t host = nullptr;
  ASSERT_MPI_EQ(ncclSuccess, ncclCommSplit(world, world->topo->hostIdx, getTestMpiRank(), &host, nullptr));
  ASSERT_MPI_TRUE(host != nullptr);
  auto hostCleanup = makeScopeGuard([&]() {
    if (host) (void)ncclCommDestroy(host);
  });
  ASSERT_MPI_EQ(1, host->topo->nHosts);

  ncclCommProperties_t props = NCCL_COMM_PROPERTIES_INITIALIZER;
  ASSERT_MPI_EQ(ncclSuccess, ncclCommQueryProperties(host, &props));
  ASSERT_MPI_EQ(NCCL_GIN_TYPE_ANVIL_SDMA, props.ginType);
  ASSERT_MPI_EQ(true, props.ginSupport[NCCL_GIN_TYPE_ANVIL_SDMA]);
  ASSERT_MPI_EQ(NCCL_GIN_CONNECTION_FULL, host->globalGinSupport);

  runPutWaitRoundTrip(host, getActiveStream());
}

// ---------------------------------------------------------------------------
// Device-side timeouts on flush, wait, waitSignal and waitCounter, plus their C
// entry points. Every timeout is forced by construction rather than by timing:
// a wait asks for a value nobody sends, and flush or wait check a bulk put with
// a zero budget, which no backend can drain in a single poll.
// ---------------------------------------------------------------------------

namespace {

// Far above the default Anvil SDMA threshold and still in flight right after the put.
constexpr size_t kTimeoutBulkBytes  = size_t(256) << 20;
constexpr size_t kTimeoutSmallBytes = 4096;
constexpr size_t kTimeoutVaSigOff   = 8;
constexpr ncclGinSignal_t  kTimeoutSigIdx = 0;
constexpr ncclGinCounter_t kTimeoutCntIdx = 0;
constexpr int kTimeoutDrainSec = 60;
constexpr size_t kTimeoutResultSlots = 4 * kGinKernelThreads + 1;

std::string clock64WrapReason() {
  int dev = 0;
  hipDeviceProp_t prop{};
  if (hipGetDevice(&dev) != hipSuccess || hipGetDeviceProperties(&prop, dev) != hipSuccess) return "";
  if (std::strncmp(prop.gcnArchName, "gfx11", 5) == 0)
    return "gfx11 lowers clock64() to a 20-bit counter, so device timeouts can fire early";
  return "";
}

std::string sdmaBulkThresholdReason() {
  if (requestedGinType() != NCCL_NET_DEVICE_GIN_ANVIL_SDMA) return "";
  if (anvilSdmaThresholdFromEnv() >= kTimeoutBulkBytes)
    return "Timeout tests need NCCL_GIN_ANVIL_SDMA_THRESHOLD below the 256 MiB bulk put";
  return "";
}

// clock64() budgets of about 10 ms and 10 s.
struct TimeoutBudgets {
  uint64_t shortCycles;
  uint64_t longCycles;
};

TimeoutBudgets timeoutBudgets() {
  int dev = 0;
  int clockKhz = 0;
  (void)hipGetDevice(&dev);
  (void)hipDeviceGetAttribute(&clockKhz, hipDeviceAttributeClockRate, dev);
  const uint64_t cyclesPerMs = static_cast<uint64_t>(std::max(clockKhz, 1));
  return {10 * cyclesPerMs, 10000 * cyclesPerMs};
}

// A hung kernel cannot be cancelled, so abort the job before the scope guards free what it uses.
hipError_t drainTimeoutStream(hipStream_t stream) {
  const hipError_t status = syncStreamWithinTimeout(stream, kTimeoutDrainSec);
  if (status == hipErrorNotReady) {
    fprintf(stderr, "GIN timeout test: stream did not drain within %d s, aborting\n", kTimeoutDrainSec);
    fflush(stderr);
    MPI_Abort(MPI_COMM_WORLD, 1);
    std::abort();
  }
  return status;
}

uint8_t timeoutFillByte(int rank) { return static_cast<uint8_t>(0x5A + rank); }

}  // namespace

__global__ void timeoutWaitSignalBeforeKernel(uint64_t shortCycles, int* results, struct ncclDevComm devComm) {
  ncclGin gin{devComm, /*ginContext=*/0};
  const auto ord = cuda::memory_order_acquire;
  ncclResult_t unmet = gin.waitSignal(ncclCoopCta(), kTimeoutSigIdx, 1, 64, ord, shortCycles);
  if (threadIdx.x == 0) results[0] = unmet;
}

__global__ void timeoutWaitSignalAfterKernel(int peer, uint64_t longCycles, int* results,
                                             struct ncclDevComm devComm) {
  ncclGin gin{devComm, /*ginContext=*/0};
  const auto ord = cuda::memory_order_acquire;
  if (threadIdx.x == 0) gin.signal(ncclTeamWorld(devComm), peer, ncclGin_WeakSignalInc{kTimeoutSigIdx});
  ncclResult_t met = gin.waitSignal(ncclCoopCta(), kTimeoutSigIdx, 1, 64, ord, longCycles);
  ncclResult_t metZero = gin.waitSignal(ncclCoopCta(), kTimeoutSigIdx, 1, 64, ord, 0);
  ncclResult_t unmetZero = gin.waitSignal(ncclCoopCta(), kTimeoutSigIdx, 2, 64, ord, 0);
  gin.flush(ncclCoopCta());
  if (threadIdx.x == 0) {
    results[1] = met;
    results[2] = metZero;
    results[3] = unmetZero;
  }
}

__global__ void timeoutWaitSignalVaBeforeKernel(ncclWindow_t sigWin, uint64_t shortCycles, int* results,
                                                struct ncclDevComm devComm) {
  ncclGin gin{devComm, /*ginContext=*/0};
  const auto ord = cuda::memory_order_acquire;
  ncclResult_t unmet = gin.waitSignal(ncclCoopCta(), sigWin, kTimeoutVaSigOff, 1, 64, ord, shortCycles);
  ncclResult_t unmetZero = gin.waitSignal(ncclCoopCta(), sigWin, kTimeoutVaSigOff, 1, 64, ord, 0);
  if (threadIdx.x == 0) {
    results[0] = unmet;
    results[1] = unmetZero;
  }
}

__global__ void timeoutWaitSignalVaAfterKernel(ncclWindow_t sigWin, int peer, uint64_t longCycles, int* results,
                                               struct ncclDevComm devComm) {
  ncclGin gin{devComm, /*ginContext=*/0};
  const auto ord = cuda::memory_order_acquire;
  if (threadIdx.x == 0) {
    gin.signal(ncclTeamWorld(devComm), peer, ncclGin_WeakVASignalInc{sigWin, kTimeoutVaSigOff});
  }
  ncclResult_t met = gin.waitSignal(ncclCoopCta(), sigWin, kTimeoutVaSigOff, 1, 64, ord, longCycles);
  ncclResult_t metZero = gin.waitSignal(ncclCoopCta(), sigWin, kTimeoutVaSigOff, 1, 64, ord, 0);
  ncclResult_t unmetZero = gin.waitSignal(ncclCoopCta(), sigWin, kTimeoutVaSigOff, 2, 64, ord, 0);
  gin.flush(ncclCoopCta());
  if (threadIdx.x == 0) {
    results[2] = met;
    results[3] = metZero;
    results[4] = unmetZero;
  }
}

__global__ void timeoutWaitCounterKernel(ncclWindow_t srcWin, ncclWindow_t dstWin, int peer, uint64_t shortCycles,
                                         uint64_t longCycles, int* results, struct ncclDevComm devComm) {
  ncclGin gin{devComm, /*ginContext=*/0};
  const auto ord = cuda::memory_order_acquire;
  ncclResult_t beforePut = gin.waitCounter(ncclCoopCta(), kTimeoutCntIdx, 1, 56, ord, shortCycles);
  if (threadIdx.x == 0) {
    gin.put(ncclTeamWorld(devComm), peer, dstWin, 0, srcWin, 0, kTimeoutSmallBytes, ncclGin_None{},
            ncclGin_WeakCounterInc{kTimeoutCntIdx});
  }
  ncclResult_t met = gin.waitCounter(ncclCoopCta(), kTimeoutCntIdx, 1, 56, ord, longCycles);
  ncclResult_t metZero = gin.waitCounter(ncclCoopCta(), kTimeoutCntIdx, 1, 56, ord, 0);
  ncclResult_t unmet = gin.waitCounter(ncclCoopCta(), kTimeoutCntIdx, 2, 56, ord, shortCycles);
  gin.flush(ncclCoopCta());
  if (threadIdx.x == 0) {
    results[0] = beforePut;
    results[1] = met;
    results[2] = metZero;
    results[3] = unmet;
  }
}

// Thread t flushes peers t, t + blockDim.x and so on, so only the thread owning the peer queue
// sees the bulk put outstanding.
__global__ void timeoutFlushKernel(ncclWindow_t srcWin, ncclWindow_t dstWin, int peer, uint64_t longCycles,
                                   int* results, struct ncclDevComm devComm) {
  ncclGin gin{devComm, /*ginContext=*/0};
  const auto ord = cuda::memory_order_acquire;
  const int n = blockDim.x;
  const int t = threadIdx.x;
  results[t] = gin.flush(ncclCoopCta(), ord, ncclGin_None{}, 0);
  if (t == 0) gin.put(ncclTeamWorld(devComm), peer, dstWin, 0, srcWin, 0, kTimeoutBulkBytes);
  results[n + t] = gin.flush(ncclCoopCta(), ord, ncclGin_None{}, 0);
  results[2 * n + t] = gin.flush(ncclCoopCta(), ord, ncclGin_None{}, 0);
  results[3 * n + t] = gin.flush(ncclCoopCta(), ord, ncclGin_None{}, longCycles);
  if (t == 0) gin.signal(ncclTeamWorld(devComm), peer, ncclGin_WeakSignalInc{kTimeoutSigIdx});
  ncclResult_t peerDone = gin.waitSignal(ncclCoopCta(), kTimeoutSigIdx, 1, 64, ord, longCycles);
  gin.flush(ncclCoopCta());
  if (t == 0) results[4 * n] = peerDone;
}

// Every lane holds its own request for the same peer, so all lanes must report the same result.
__global__ void timeoutFlushAsyncWaitKernel(ncclWindow_t srcWin, ncclWindow_t dstWin, int peer, uint64_t longCycles,
                                            int* results, struct ncclDevComm devComm) {
  ncclGin gin{devComm, /*ginContext=*/0};
  ncclTeam team = ncclTeamWorld(devComm);
  const auto ord = cuda::memory_order_acquire;
  const int n = blockDim.x;
  const int t = threadIdx.x;
  if (t == 0) gin.put(team, peer, dstWin, 0, srcWin, 0, kTimeoutBulkBytes);
  __syncthreads();
  ncclGinRequest_t request;
  gin.flushAsync(team, peer, &request);
  results[t] = gin.wait(request, ncclCoopThread(), ncclGin_None{}, ord, 0);
  results[n + t] = gin.wait(request, ncclCoopThread(), ncclGin_None{}, ord, longCycles);
  results[2 * n + t] = gin.wait(request, ncclCoopThread(), ncclGin_None{}, ord, 0);
  if (t == 0) gin.signal(team, peer, ncclGin_WeakSignalInc{kTimeoutSigIdx});
  ncclResult_t peerDone = gin.waitSignal(ncclCoopCta(), kTimeoutSigIdx, 1, 64, ord, longCycles);
  gin.flush(ncclCoopCta());
  if (t == 0) results[3 * n] = peerDone;
}

// Each of the five timed operations, waitSignal (indexed and VA), waitCounter, flush and flushAsync + wait, times out
// while unmet. All but the VA waitSignal then succeed once met, the indexed waitSignal in timeoutAllOpsAfterKernel.
__global__ void timeoutAllOpsBeforeKernel(ncclWindow_t srcWin, ncclWindow_t dstWin, ncclWindow_t sigWin, int peer,
                                          uint64_t shortCycles, uint64_t longCycles, int* results,
                                          struct ncclDevComm devComm) {
  ncclGin net{devComm, /*contextIndex=*/0};
  ncclTeam team = ncclTeamWorld(devComm);
  const auto ord = cuda::memory_order_acquire;
  const auto given = cuda::thread_scope_thread;
  const auto required = cuda::thread_scope_device;
  const int t = threadIdx.x;
  ncclResult_t sigUnmet = net.waitSignal(ncclCoopCta(), kTimeoutSigIdx, 1, 64, ord, shortCycles);
  ncclResult_t vaUnmet = net.waitSignal(ncclCoopCta(), sigWin, kTimeoutVaSigOff, 1, 64, ord, shortCycles);
  ncclResult_t cntUnmet = net.waitCounter(ncclCoopCta(), kTimeoutCntIdx, 1, 56, ord, shortCycles);
  if (t == 0) {
    net.put(team, peer, dstWin, 0, srcWin, 0, kTimeoutBulkBytes, ncclGin_None{}, ncclGin_None{}, ncclCoopThread(),
            ncclGin_None{}, given, required);
  }
  ncclResult_t flushUnmet = net.flush(ncclCoopCta(), ord, ncclGin_None{}, 0);
  ncclGinRequest_t request;
  net.flushAsync(team, peer, &request, ncclCoopThread(), ncclGinOptFlagsDefault, ncclGin_None{});
  ncclResult_t waitUnmet = net.wait(request, ncclCoopThread(), ncclGin_None{}, ord, 0);
  ncclResult_t waitMet = net.wait(request, ncclCoopThread(), ncclGin_None{}, ord, longCycles);
  ncclResult_t flushMet = net.flush(ncclCoopCta(), ord, ncclGin_None{}, longCycles);
  if (t == 0) {
    net.put(team, peer, dstWin, 0, srcWin, 0, kTimeoutSmallBytes, ncclGin_None{}, ncclGin_CounterInc{kTimeoutCntIdx},
            ncclCoopThread(), ncclGin_None{}, given, required);
  }
  ncclResult_t cntMet = net.waitCounter(ncclCoopCta(), kTimeoutCntIdx, 1, 56, ord, longCycles);
  net.flush(ncclCoopCta(), ord);
  if (t == 0) {
    results[0] = sigUnmet;
    results[1] = vaUnmet;
    results[2] = cntUnmet;
    results[4] = waitUnmet;
    results[5] = waitMet;
    results[7] = cntMet;
  }
  // Flush results are per thread, and only the thread owning the peer queue saw the bulk put.
  if (t == peer) {
    results[3] = flushUnmet;
    results[6] = flushMet;
  }
}

__global__ void timeoutAllOpsAfterKernel(int peer, uint64_t longCycles, int* results, struct ncclDevComm devComm) {
  ncclGin net{devComm, /*contextIndex=*/0};
  const auto ord = cuda::memory_order_acquire;
  if (threadIdx.x == 0) {
    net.signal(ncclTeamWorld(devComm), peer, ncclGin_SignalInc{kTimeoutSigIdx}, ncclCoopThread(), ncclGin_None{},
               cuda::thread_scope_thread, cuda::thread_scope_device);
  }
  ncclResult_t sigMet = net.waitSignal(ncclCoopCta(), kTimeoutSigIdx, 1, 64, ord, longCycles);
  net.flush(ncclCoopCta(), ord);
  if (threadIdx.x == 0) results[8] = sigMet;
}

__global__ void timeoutPayloadMismatchKernel(const uint8_t* buf, size_t bytes, uint8_t expected,
                                             unsigned long long* mismatches) {
  unsigned long long local = 0;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < bytes; i += (size_t)gridDim.x * blockDim.x) {
    local += buf[i] != expected;
  }
  if (local != 0) atomicAdd(mismatches, local);
}

// Both ranks run the same kernels against each other, so every result is checked on both.
void GinMPIDeviceTests::runDeviceTimeout(DeviceTimeoutCase timeoutCase) {
  const bool bulk = timeoutCase == DeviceTimeoutCase::Flush || timeoutCase == DeviceTimeoutCase::FlushAsyncWait ||
                    timeoutCase == DeviceTimeoutCase::AllOps;
  if (auto reason = ginProxyTestSkipReason(); !reason.empty())
    GTEST_SKIP() << reason;
  if (auto reason = clock64WrapReason(); !reason.empty())
    GTEST_SKIP() << reason;
  if (auto reason = bulk ? sdmaBulkThresholdReason() : std::string(); !reason.empty())
    GTEST_SKIP() << reason;
  if (!validateTestPrerequisites(/*min_processes=*/2, /*max_processes=*/2))
    GTEST_SKIP() << "Requires exactly 2 ranks";

  ASSERT_EQ(ncclSuccess, createTestCommunicator());
  SKIP_IF_GIN_UNSUPPORTED();
  ncclComm_t  comm   = getActiveCommunicator();
  hipStream_t stream = getActiveStream();
  int rank = -1, nRanks = -1;
  ncclCommUserRank(comm, &rank);
  ncclCommCount(comm, &nRanks);
  ASSERT_EQ(2, nRanks);
  const int peer = 1 - rank;

  const size_t bufBytes = bulk ? kTimeoutBulkBytes : kTimeoutSmallBytes;
  void* dSrc = nullptr;
  void* dDst = nullptr;
  void* dSig = nullptr;
  ASSERT_MPI_EQ(ncclSuccess, ncclMemAlloc(&dSrc, bufBytes));
  ASSERT_MPI_EQ(ncclSuccess, ncclMemAlloc(&dDst, bufBytes));
  ASSERT_MPI_EQ(ncclSuccess, ncclMemAlloc(&dSig, kTimeoutSmallBytes));
  auto memCleanup = makeScopeGuard([&]() {
    if (dSrc) (void)ncclMemFree(dSrc);
    if (dDst) (void)ncclMemFree(dDst);
    if (dSig) (void)ncclMemFree(dSig);
  });

  ncclWindow_t srcWin = nullptr, dstWin = nullptr, sigWin = nullptr;
  ASSERT_MPI_EQ(ncclSuccess, ncclCommWindowRegister(comm, dSrc, bufBytes, &srcWin, NCCL_WIN_COLL_SYMMETRIC));
  ASSERT_MPI_EQ(ncclSuccess, ncclCommWindowRegister(comm, dDst, bufBytes, &dstWin, NCCL_WIN_COLL_SYMMETRIC));
  ASSERT_MPI_EQ(ncclSuccess,
                ncclCommWindowRegister(comm, dSig, kTimeoutSmallBytes, &sigWin, NCCL_WIN_COLL_SYMMETRIC));
  auto winCleanup = makeScopeGuard([&]() {
    if (srcWin) (void)ncclCommWindowDeregister(comm, srcWin);
    if (dstWin) (void)ncclCommWindowDeregister(comm, dstWin);
    if (sigWin) (void)ncclCommWindowDeregister(comm, sigWin);
  });

  ncclDevCommRequirements reqs = defaultGinReqs();
  reqs.ginSignalCount  = 1;
  reqs.ginCounterCount = 1;
  ncclDevComm devComm{};
  ASSERT_MPI_EQ(ncclSuccess, ncclDevCommCreate(comm, &reqs, &devComm));
  auto devCommCleanup = makeScopeGuard([&]() {
    (void)ncclDevCommDestroy(comm, &devComm);
  });

  int* dResults = nullptr;
  unsigned long long* dMismatches = nullptr;
  ASSERT_MPI_EQ(hipSuccess, hipMalloc(&dResults, kTimeoutResultSlots * sizeof(int)));
  ASSERT_MPI_EQ(hipSuccess, hipMalloc(&dMismatches, sizeof(unsigned long long)));
  auto resultCleanup = makeScopeGuard([&]() {
    if (dResults) (void)hipFree(dResults);
    if (dMismatches) (void)hipFree(dMismatches);
  });
  ASSERT_MPI_EQ(hipSuccess, hipMemset(dResults, 0xFF, kTimeoutResultSlots * sizeof(int)));
  ASSERT_MPI_EQ(hipSuccess, hipMemset(dMismatches, 0, sizeof(unsigned long long)));
  ASSERT_MPI_EQ(hipSuccess, hipMemset(dSrc, timeoutFillByte(rank), bufBytes));
  ASSERT_MPI_EQ(hipSuccess, hipMemset(dDst, 0, bufBytes));
  ASSERT_MPI_EQ(hipSuccess, hipMemset(dSig, 0, kTimeoutSmallBytes));

  const TimeoutBudgets budgets = timeoutBudgets();
  const int n = kGinKernelThreads;
  std::vector<int> expected;
  MPI_Barrier(MPI_COMM_WORLD);
  switch (timeoutCase) {
  case DeviceTimeoutCase::WaitSignal:
    // Before any signal, then met with a long and a zero budget, then unmet with a zero budget.
    expected = {ncclTimeout, ncclSuccess, ncclSuccess, ncclTimeout};
    timeoutWaitSignalBeforeKernel<<<kGinKernelBlocks, n, 0, stream>>>(budgets.shortCycles, dResults, devComm);
    ASSERT_MPI_EQ(hipSuccess, drainTimeoutStream(stream));
    MPI_Barrier(MPI_COMM_WORLD);
    timeoutWaitSignalAfterKernel<<<kGinKernelBlocks, n, 0, stream>>>(peer, budgets.longCycles, dResults, devComm);
    break;
  case DeviceTimeoutCase::WaitSignalVA:
    // Unmet with a short and a zero budget, then met with a long and a zero budget, then unmet with a zero budget.
    expected = {ncclTimeout, ncclTimeout, ncclSuccess, ncclSuccess, ncclTimeout};
    timeoutWaitSignalVaBeforeKernel<<<kGinKernelBlocks, n, 0, stream>>>(sigWin, budgets.shortCycles, dResults, devComm);
    ASSERT_MPI_EQ(hipSuccess, drainTimeoutStream(stream));
    MPI_Barrier(MPI_COMM_WORLD);
    timeoutWaitSignalVaAfterKernel<<<kGinKernelBlocks, n, 0, stream>>>(sigWin, peer, budgets.longCycles, dResults,
                                                                       devComm);
    break;
  case DeviceTimeoutCase::WaitCounter:
    // Before any put, then met with a long and a zero budget, then more completions than were issued.
    expected = {ncclTimeout, ncclSuccess, ncclSuccess, ncclTimeout};
    timeoutWaitCounterKernel<<<kGinKernelBlocks, n, 0, stream>>>(srcWin, dstWin, peer, budgets.shortCycles,
                                                                budgets.longCycles, dResults, devComm);
    break;
  case DeviceTimeoutCase::Flush:
    // Per thread: idle, bulk in flight twice, then a long budget. The last slot is the peer handshake.
    expected.assign(4 * n + 1, ncclSuccess);
    expected[n + peer] = ncclTimeout;
    expected[2 * n + peer] = ncclTimeout;
    timeoutFlushKernel<<<kGinKernelBlocks, n, 0, stream>>>(srcWin, dstWin, peer, budgets.longCycles, dResults, devComm);
    break;
  case DeviceTimeoutCase::FlushAsyncWait:
    // Per lane: bulk in flight, a long budget, then a zero budget once complete. The last slot is the handshake.
    expected.assign(3 * n + 1, ncclSuccess);
    std::fill_n(expected.begin(), n, ncclTimeout);
    timeoutFlushAsyncWaitKernel<<<kGinKernelBlocks, n, 0, stream>>>(srcWin, dstWin, peer, budgets.longCycles, dResults,
                                                                   devComm);
    break;
  case DeviceTimeoutCase::AllOps:
    // waitSignal, waitSignal VA, waitCounter, flush and wait unmet, then wait, flush, waitCounter, waitSignal met.
    expected = {ncclTimeout, ncclTimeout, ncclTimeout, ncclTimeout, ncclTimeout,
                ncclSuccess, ncclSuccess, ncclSuccess, ncclSuccess};
    timeoutAllOpsBeforeKernel<<<kGinKernelBlocks, n, 0, stream>>>(srcWin, dstWin, sigWin, peer, budgets.shortCycles,
                                                                  budgets.longCycles, dResults, devComm);
    ASSERT_MPI_EQ(hipSuccess, drainTimeoutStream(stream));
    MPI_Barrier(MPI_COMM_WORLD);
    timeoutAllOpsAfterKernel<<<kGinKernelBlocks, n, 0, stream>>>(peer, budgets.longCycles, dResults, devComm);
    break;
  }
  ASSERT_MPI_EQ(hipSuccess, drainTimeoutStream(stream));

  std::vector<int> results(expected.size(), -1);
  ASSERT_MPI_EQ(hipSuccess,
                hipMemcpy(results.data(), dResults, results.size() * sizeof(int), hipMemcpyDeviceToHost));
  for (size_t i = 0; i < expected.size(); ++i) {
    SCOPED_TRACE(::testing::Message() << "result slot " << i << ": expected "
                                      << ncclGetErrorString(static_cast<ncclResult_t>(expected[i])) << ", got "
                                      << ncclGetErrorString(static_cast<ncclResult_t>(results[i])));
    ASSERT_MPI_EQ(expected[i], results[i]);
  }

  if (bulk) {
    timeoutPayloadMismatchKernel<<<256, 256, 0, stream>>>(static_cast<const uint8_t*>(dDst), bufBytes,
                                                           timeoutFillByte(peer), dMismatches);
    ASSERT_MPI_EQ(hipSuccess, drainTimeoutStream(stream));
    unsigned long long mismatches = ~0ULL;
    ASSERT_MPI_EQ(hipSuccess, hipMemcpy(&mismatches, dMismatches, sizeof(mismatches), hipMemcpyDeviceToHost));
    ASSERT_MPI_EQ(0ULL, mismatches);
  }
}

TEST_F(GinMPIDeviceTests, Timeout_WaitSignal) {
  runDeviceTimeout(DeviceTimeoutCase::WaitSignal);
}

TEST_F(GinMPIDeviceTests, Timeout_WaitSignalVA) {
  runDeviceTimeout(DeviceTimeoutCase::WaitSignalVA);
}

TEST_F(GinMPIDeviceTests, Timeout_WaitCounter) {
  runDeviceTimeout(DeviceTimeoutCase::WaitCounter);
}

TEST_F(GinMPIDeviceTests, Timeout_Flush) {
  runDeviceTimeout(DeviceTimeoutCase::Flush);
}

TEST_F(GinMPIDeviceTests, Timeout_FlushAsyncWait) {
  runDeviceTimeout(DeviceTimeoutCase::FlushAsyncWait);
}

TEST_F(GinMPIDeviceTests, Timeout_AllOps) {
  runDeviceTimeout(DeviceTimeoutCase::AllOps);
}

template <bool PutFence>
__global__ void mixedSegmentPutKernel(
    ncclDevComm devComm, int peer, ncclWindow_t source, size_t sourceOffset,
    ncclWindow_t destination, size_t destinationOffset, size_t bytes, uint64_t expected,
    const uint8_t* received, const uint8_t* expectedData, size_t destinationSize, uint64_t* mismatches) {
  ncclGin gin{devComm, 0};
  if (threadIdx.x == 0) {
    gin.put(ncclTeamWorld(devComm), peer, destination, destinationOffset, source, sourceOffset, bytes,
            ncclGin_SignalInc{0}, ncclGin_CounterInc{0}, ncclCoopThread{}, ncclGin_None{},
            cuda::thread_scope_thread, cuda::thread_scope_device, ncclGinOptFlagsDefault,
            ncclGin_SegmentMixed{});
  }
  if constexpr (PutFence) {
    ncclGinBarrierSession<ncclCoopCta> barrier{ncclCoopCta{}, gin, ncclTeamTagRail{}, 0};
    barrier.sync(ncclCoopCta{}, cuda::memory_order_acq_rel, ncclGinFenceLevel::Put);
    for (size_t offset = threadIdx.x; offset < destinationSize; offset += blockDim.x) {
      if (static_cast<const volatile uint8_t*>(received)[offset] != expectedData[offset])
        atomicAdd(reinterpret_cast<unsigned long long*>(mismatches), 1ULL);
    }
  } else {
    gin.flush(ncclCoopCta{});
  }
  gin.waitCounter(ncclCoopCta{}, 0, expected);
  gin.waitSignal(ncclCoopCta{}, 0, expected);
}

__global__ void mixedSegmentCountsKernel(ncclDevComm devComm, uint64_t* counts) {
  ncclGin gin{devComm, 0};
  if (threadIdx.x == 0) {
    counts[0] = gin.readCounter(0);
    counts[1] = gin.readSignal(0);
  }
}

class GinMixedSegmentMPITests : public GinMPIDeviceTests {
 protected:
  void runPut(bool mixedWindow, bool startsInHost, bool putFence = false) {
    if (auto reason = proxyNthreadsSkipReason(); !reason.empty()) {
      GTEST_SKIP() << reason;
    }
    if (!validateTestPrerequisites(2, 8, true, 2, 2)) {
      GTEST_SKIP() << "Requires two nodes with uniform rank placement";
    }
    int ranksPerNode = 0;
    if (!uniformNodeLocalRanks(&ranksPerNode)) {
      GTEST_SKIP() << "Requires uniform rank placement";
    }
    const RCCLTestHelpers::MsegPrereq prerequisite{"RCCL_TEST_NET_MSEG_REQUIRE"};
    const bool enabled = MPIHelpers::getEnvParam<int>("NCCL_MULTI_SEGMENT_REGISTER", 0) == 1 &&
        (!mixedWindow || MPIHelpers::getEnvParam<int>("NCCL_ELASTIC_BUFFER_REGISTER", 0) == 1);
    if (prerequisite.Skip(!enabled, "Requires multi-segment and, for mixed windows, elastic registration")) {
      GTEST_SKIP() << "Registration options are disabled";
    }
#if !NCCL_CUMEM_HOST_GATE
    if (mixedWindow) {
      prerequisite.FailIfRequired("Host VMM is unavailable in this build");
      GTEST_SKIP() << "Host VMM is unavailable in this build";
    }
#endif
    ASSERT_MPI_EQ(ncclSuccess, createTestCommunicator());
    SKIP_IF_GIN_UNSUPPORTED();
    ncclComm_t comm = getActiveCommunicator();
    hipStream_t stream = getActiveStream();
    int rank = -1;
    ASSERT_MPI_EQ(ncclSuccess, ncclCommUserRank(comm, &rank));
    MPI_Comm localComm = MPI_COMM_NULL;
    ASSERT_MPI_EQ(MPI_SUCCESS, MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank,
                                                 MPI_INFO_NULL, &localComm));
    int localRank = -1;
    ASSERT_MPI_EQ(MPI_SUCCESS, MPI_Comm_rank(localComm, &localRank));
    ASSERT_MPI_EQ(MPI_SUCCESS, MPI_Comm_free(&localComm));
    const int peer = MPIHelpers::findRemotePeerForLocalRank(localRank);
    ASSERT_MPI_TRUE(peer >= 0);

    constexpr size_t granule = 2 * 1024 * 1024;
    RCCLTestHelpers::OwnedVmmPool buffers;
    auto* source = mixedWindow ? buffers.AllocDeepEpElastic(granule, granule)
                              : buffers.AllocUniform(1, granule);
    auto* destination = mixedWindow ? buffers.AllocDeepEpElastic(2 * granule, granule)
                                   : buffers.AllocUniform(1, granule);
    if (prerequisite.Skip(source == nullptr || destination == nullptr, "VMM allocation failed")) {
      GTEST_SKIP() << "VMM allocation failed";
    }
    if (mixedWindow) {
      ASSERT_MPI_EQ(granule, source->segSizes[0]);
      ASSERT_MPI_EQ(2 * granule, destination->segSizes[0]);
    }

    ncclWindow_t sourceWindow = nullptr, destinationWindow = nullptr;
    auto windowCleanup = makeScopeGuard([&]() {
      if (destinationWindow) EXPECT_EQ(ncclSuccess, ncclCommWindowDeregister(comm, destinationWindow));
      if (sourceWindow) EXPECT_EQ(ncclSuccess, ncclCommWindowDeregister(comm, sourceWindow));
    });
    ASSERT_MPI_EQ(ncclSuccess, ncclCommWindowRegister(
        comm, source->ptr, source->totalSize, &sourceWindow, NCCL_WIN_COLL_SYMMETRIC));
    ASSERT_MPI_EQ(ncclSuccess, ncclCommWindowRegister(
        comm, destination->ptr, destination->totalSize, &destinationWindow, NCCL_WIN_COLL_SYMMETRIC));
    ASSERT_MPI_HELPER(expectDevrWindowSegments(comm, source->ptr, mixedWindow ? 2 : 1, mixedWindow));
    ASSERT_MPI_HELPER(expectDevrWindowSegments(comm, destination->ptr, mixedWindow ? 2 : 1, mixedWindow));

    ncclDevCommRequirements requirements = defaultGinReqs();
    requirements.ginType = NCCL_GIN_TYPE_PROXY;
    requirements.ginSignalCount = 1;
    requirements.ginCounterCount = 1;
    requirements.railGinBarrierCount = putFence ? 1 : 0;
    ncclDevComm devComm{};
    ASSERT_MPI_EQ(ncclSuccess, ncclDevCommCreate(comm, &requirements, &devComm));
    auto devCommCleanup = makeScopeGuard([&]() { EXPECT_EQ(ncclSuccess, ncclDevCommDestroy(comm, &devComm)); });
    ASSERT_MPI_EQ(static_cast<int>(NCCL_NET_DEVICE_GIN_PROXY), static_cast<int>(devComm.ginNetDeviceTypes[0]));
    for (ncclWindow_t window : {sourceWindow, destinationWindow}) {
      ncclWindow_vidmem metadata{};
      ASSERT_MPI_EQ(hipSuccess, hipMemcpy(&metadata, window, sizeof(metadata), hipMemcpyDeviceToHost));
      ASSERT_MPI_EQ(mixedWindow ? 2 : 1, metadata.numSegments);
      if (mixedWindow) ASSERT_MPI_NE(nullptr, metadata.ginMultiSegmentWins);
    }
    uint64_t* deviceCounts = nullptr;
    ASSERT_MPI_EQ(hipSuccess, hipMalloc(&deviceCounts, 3 * sizeof(uint64_t)));
    auto countsCleanup = makeScopeGuard([&]() { EXPECT_EQ(hipSuccess, hipFree(deviceCounts)); });
    uint8_t* deviceExpected = nullptr;
    auto expectedCleanup = makeScopeGuard([&]() {
      if (deviceExpected) EXPECT_EQ(hipSuccess, hipFree(deviceExpected));
    });
    if (putFence) ASSERT_MPI_EQ(hipSuccess, hipMalloc(&deviceExpected, destination->totalSize));

    const std::array<size_t, 4> lengths{1, 257, 4099, 65537};
    for (size_t iteration = 0; iteration < lengths.size(); ++iteration) {
      const size_t bytes = lengths[iteration];
      const size_t sourceOffset = mixedWindow
          ? (startsInHost ? granule + 4093 : granule - (bytes == 1 ? 1 : 63)) : 127;
      const size_t destinationOffset = mixedWindow ? 2 * granule - (bytes == 1 ? 1 : 129) : 193;
      SCOPED_TRACE(::testing::Message() << "bytes=" << bytes << " sourceOffset=" << sourceOffset
                                      << " destinationOffset=" << destinationOffset);
      ASSERT_MPI_TRUE(sourceOffset + bytes <= source->totalSize);
      ASSERT_MPI_TRUE(destinationOffset + bytes <= destination->totalSize);
      std::vector<uint8_t> input(source->totalSize);
      for (size_t offset = 0; offset < input.size(); ++offset) {
        input[offset] = RCCLTestHelpers::SegPatternByte(rank + 17 * iteration, offset);
      }
      ASSERT_MPI_EQ(hipSuccess, hipMemcpy(source->ptr, input.data(), input.size(), hipMemcpyHostToDevice));
      ASSERT_MPI_EQ(hipSuccess, hipMemset(destination->ptr, RCCLTestHelpers::kSegPatternSentinel,
                                       destination->totalSize));
      std::vector<uint8_t> expectedData(destination->totalSize, RCCLTestHelpers::kSegPatternSentinel);
      for (size_t offset = 0; offset < bytes; ++offset) {
        expectedData[destinationOffset + offset] =
            RCCLTestHelpers::SegPatternByte(peer + 17 * iteration, sourceOffset + offset);
      }
      if (putFence) {
        ASSERT_MPI_EQ(hipSuccess, hipMemcpy(deviceExpected, expectedData.data(), expectedData.size(),
                                          hipMemcpyHostToDevice));
      }
      ASSERT_MPI_EQ(hipSuccess, hipMemset(deviceCounts, 0, 3 * sizeof(uint64_t)));
      ASSERT_MPI_EQ(MPI_SUCCESS, MPI_Barrier(MPI_COMM_WORLD));
      if (putFence) {
        mixedSegmentPutKernel<true><<<1, kGinKernelThreads, 0, stream>>>(
            devComm, peer, sourceWindow, sourceOffset, destinationWindow, destinationOffset, bytes, iteration + 1,
            static_cast<const uint8_t*>(destination->ptr), deviceExpected, destination->totalSize, deviceCounts + 2);
      } else {
        mixedSegmentPutKernel<false><<<1, kGinKernelThreads, 0, stream>>>(
            devComm, peer, sourceWindow, sourceOffset, destinationWindow, destinationOffset, bytes, iteration + 1,
            nullptr, nullptr, 0, nullptr);
      }
      ASSERT_MPI_EQ(hipSuccess, hipGetLastError());
      ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(stream));
      ASSERT_MPI_EQ(MPI_SUCCESS, MPI_Barrier(MPI_COMM_WORLD));
      mixedSegmentCountsKernel<<<1, kGinKernelThreads, 0, stream>>>(devComm, deviceCounts);
      ASSERT_MPI_EQ(hipSuccess, hipGetLastError());
      ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(stream));
      uint64_t counts[3]{};
      ASSERT_MPI_EQ(hipSuccess, hipMemcpy(counts, deviceCounts, sizeof(counts), hipMemcpyDeviceToHost));
      ASSERT_MPI_EQ(iteration + 1, counts[0]);
      ASSERT_MPI_EQ(iteration + 1, counts[1]);
      ASSERT_MPI_EQ(0u, counts[2]);
      std::vector<uint8_t> output(destination->totalSize);
      ASSERT_MPI_EQ(hipSuccess, hipMemcpy(output.data(), destination->ptr, output.size(), hipMemcpyDeviceToHost));
      size_t mismatches = 0;
      for (size_t offset = 0; offset < output.size(); ++offset) {
        const uint8_t expected = expectedData[offset];
        if (output[offset] != expected && mismatches++ == 0) {
          ADD_FAILURE() << "rank=" << rank << " offset=" << offset << " expected=" << int(expected)
                        << " observed=" << int(output[offset]);
        }
      }
      ASSERT_MPI_EQ(size_t{0}, mismatches);
    }
  }
};

TEST_F(GinMixedSegmentMPITests, SingleSegmentMixedTag) {
  runPut(false, false);
}

TEST_F(GinMixedSegmentMPITests, PutAcrossDeviceHostBoundaries) {
  runPut(true, false);
}

TEST_F(GinMixedSegmentMPITests, PutFromHostSegment) {
  runPut(true, true);
}

TEST_F(GinMixedSegmentMPITests, PutFenceAcrossDeviceHostBoundaries) {
  runPut(true, false, true);
}

TEST_F(GinMixedSegmentMPITests, PutFenceFromHostSegment) {
  runPut(true, true, true);
}

#endif  // MPI_TESTS_ENABLED
