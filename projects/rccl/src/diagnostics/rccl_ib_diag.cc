/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#include "rccl_ib_diag.h"

#include "os.h"

#if defined(NCCL_OS_LINUX)

#include "alloc.h"
#include "bootstrap.h"
#include "comm.h"
#include "debug.h"
#include "diagnostics.h"
#include "diagnostics_log.h"
#include "graph.h"
#include "ib_write_bw.h"
#include "param.h"
#include "transport.h"
#include "utils.h"

#include <algorithm>
#include <memory>
#include <vector>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

RCCL_PARAM(DiagIbMemory, "DIAGNOSTICS_IB_MEMORY", 0);
// ib_write_bw.cc; the latency check gets its own budget of the same length.
int64_t ncclParamDiagIbBwTimeout();

thread_local rcclDiagIbMemory rcclDiagIbBwMemory = rcclDiagIbMemoryAuto;

#define IB_LAT_NAME_SIZE 64
#define IB_LAT_HOSTNAME_SIZE 1024
#define IB_LAT_TOOL_OUTPUT_BYTES 32768
#define IB_LAT_COMMAND_BYTES 512
#define IB_LAT_PAYLOAD_BYTES 64
#define IB_LAT_ITERS 1000
// Per-tool watchdog; healthy runs finish well under a second, so it only catches wedged tools.
#define IB_LAT_TIMEOUT_SEC 5
// Distinct from the ib_write_bw tags (0x1b000001, 0x1b000002).
#define IB_LAT_PAIR_SYNC_TAG 0x1b000003
#define IB_LAT_SERVER_READY_TAG 0x1b000004
#define IB_LAT_PORT_BASE 10000
#define IB_LAT_PORT_SPAN 20000
#define IB_LAT_DMA_SUFFIX "_dma"
// Per-rank outlier lines printed per mode before the remainder is reported as one count.
#define IB_LAT_OUTLIER_REPORT_MAX 8
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
#define IB_LAT_GPU_FLAG "--use_rocm"
#define IB_LAT_GPU_DMABUF_FLAG "--use_rocm_dmabuf"
#define IB_LAT_GPU_MEMORY "rocm"
#else
#define IB_LAT_GPU_FLAG "--use_cuda"
#define IB_LAT_GPU_DMABUF_FLAG "--use_cuda_dmabuf"
#define IB_LAT_GPU_MEMORY "cuda"
#endif

rcclDiagIbMemory rcclDiagIbAgreeMemory(ncclComm* comm, bool& ok) {
  int64_t value = rcclParamDiagIbMemory();
  if (value < rcclDiagIbMemoryAuto || value > rcclDiagIbMemoryBoth) {
    if (comm->rank == 0)
      DIAG_PRINT("NCCL DIAG [INFO] net: invalid RCCL_DIAGNOSTICS_IB_MEMORY=%ld, using 0 (auto) in comm 0x%lx",
                 (long)value, (unsigned long)comm->commHash);
    value = rcclDiagIbMemoryAuto;
  }
  std::vector<int> values(comm->nRanks);
  values[comm->rank] = (int)value;
  ok = bootstrapAllGather(comm->bootstrap, values.data(), sizeof(int)) == ncclSuccess;
  if (!ok) return rcclDiagIbMemoryAuto;
  for (int rank = 1; rank < comm->nRanks; rank++) {
    if (values[rank] == values[0]) continue;
    if (comm->rank == 0)
      DIAG_PRINT("NCCL DIAG [INFO] net: RCCL_DIAGNOSTICS_IB_MEMORY differs across ranks, using %d from rank 0 in "
                 "comm 0x%lx",
                 values[0], (unsigned long)comm->commHash);
    break;
  }
  return (rcclDiagIbMemory)values[0];
}

int rcclDiagIbMemoryPasses(rcclDiagIbMemory memory, rcclDiagIbMemory passes[2]) {
  if (memory == rcclDiagIbMemoryBoth) {
    passes[0] = rcclDiagIbMemoryHost;
    passes[1] = rcclDiagIbMemoryGpu;
    return 2;
  }
  passes[0] = memory;
  return 1;
}

const char* rcclDiagIbModeLabel(bool cross, rcclDiagIbMemory pass) {
  if (pass == rcclDiagIbMemoryHost) return cross ? "cross-nic host" : "same-nic host";
  if (pass == rcclDiagIbMemoryGpu) return cross ? "cross-nic gpu" : "same-nic gpu";
  return cross ? "cross-nic" : "same-nic";
}

const char* rcclDiagIbMemoryFailure(rcclDiagIbMemory pass, bool gpuSupported) {
  return pass == rcclDiagIbMemoryGpu && !gpuSupported ? "GPU memory not supported by perftest" : nullptr;
}

namespace {
// Its own namespace, since the ib_write_bw host test includes this file next to ib_write_bw.cc.
namespace ibLat {

// Why a rank cannot run the check; rank 0 prints the first one.
enum SetupIssue : int {
  kSetupOk = 0,
  kNoHostname,
  kToolMissing,
  kProbeTimeout,
  kNotIbPlugin,
  kNoNetDevices,
  kNoChannels,
  kNoLocalNet,
  kNoDeviceProperties,
  kUnknownDevice,
};

const char* setupIssueText(int issue) {
  switch (issue) {
  case kNoHostname:
    return "cannot determine the hostname";
  case kToolMissing:
    return "ib_write_lat not found";
  case kProbeTimeout:
    return "ib_write_lat capability probe timed out";
  case kNotIbPlugin:
    return "selected network plugin does not support IB";
  case kNoNetDevices:
    return "no usable IB device";
  case kNoChannels:
    return "no channels";
  case kNoLocalNet:
    return "cannot select a local network device";
  case kNoDeviceProperties:
    return "cannot query the selected network device";
  case kUnknownDevice:
    return "cannot resolve the selected IB device";
  default:
    return "setup failed";
  }
}

struct LatInfo {
  int port; // physical port of `device`
  int setupIssue;
  bool gpu; // ib_write_lat can register GPU memory
  bool dmabuf;
  char hostname[IB_LAT_HOSTNAME_SIZE];
  char device[IB_LAT_NAME_SIZE];
};

struct RankLatency {
  double direct; // average one-way latency in us, or -1 without a measurement
  double cross;
};

// Hostnames and device names must be terminated and safe as a single, non-option shell argument.
bool isSafeShellArgument(const char* name, size_t size) {
  size_t length = strnlen(name, size);
  if (length == 0 || length == size || name[0] == '-') return false;
  return strspn(name, "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-") == length;
}

// The pairing below follows ib_write_bw.cc, so latency runs on the same server and client ranks as bandwidth.

struct DeviceGroup {
  const char* name;
  std::vector<int> ranks;
};

std::vector<DeviceGroup> nodeInventory(const ncclComm* comm, const LatInfo* rankInfo, int node) {
  std::vector<DeviceGroup> inventory;
  for (int localRank = 0; localRank < comm->nodeRanks[node].localRanks; localRank++) {
    int rank = comm->nodeRanks[node].localRankToRank[localRank];
    const char* name = rankInfo[rank].device;
    size_t group = 0;
    while (group < inventory.size() && strcmp(inventory[group].name, name) != 0) group++;
    if (group == inventory.size()) inventory.push_back({name, {rank}});
    else inventory[group].ranks.push_back(rank);
  }
  return inventory;
}

int findGroup(const std::vector<DeviceGroup>& inventory, const char* name) {
  for (size_t i = 0; i < inventory.size(); i++) {
    if (strcmp(inventory[i].name, name) == 0) return (int)i;
  }
  return -1;
}

int rankPosition(const DeviceGroup& group, int rank) {
  for (size_t i = 0; i < group.ranks.size(); i++) {
    if (group.ranks[i] == rank) return (int)i;
  }
  return -1;
}

// Hosts form a ring; parity-p nodes serve their +1 neighbor in phase p (odd rings skip the wrap). Server devices
// anchor on the same-named client device, rotated by one when cross; ranks sharing a device pair k-th with k-th.
bool findPair(const ncclComm* comm, const LatInfo* rankInfo, int phase, bool cross, int& serverRank, int& clientRank) {
  int nNodes = comm->nNodes;
  int serverNode, clientNode;
  if (comm->node % 2 == phase) {
    serverNode = comm->node;
    clientNode = (comm->node + 1) % nNodes;
  } else {
    serverNode = (comm->node + nNodes - 1) % nNodes;
    clientNode = comm->node;
  }
  if (nNodes % 2 != 0 && serverNode == nNodes - 1) return false;
  std::vector<DeviceGroup> client = nodeInventory(comm, rankInfo, clientNode);
  int rotation = cross ? 1 : 0;
  if (rotation >= (int)client.size()) return false;
  const char* myDevice = rankInfo[comm->rank].device;
  if (comm->node == serverNode) {
    std::vector<DeviceGroup> server = nodeInventory(comm, rankInfo, serverNode);
    int occurrence = rankPosition(server[findGroup(server, myDevice)], comm->rank);
    int anchor = findGroup(client, myDevice);
    if (anchor < 0) return false;
    const DeviceGroup& target = client[(anchor + rotation) % client.size()];
    if (occurrence >= (int)target.ranks.size()) return false;
    serverRank = comm->rank;
    clientRank = target.ranks[occurrence];
  } else {
    int mine = findGroup(client, myDevice);
    int occurrence = rankPosition(client[mine], comm->rank);
    int anchor = (mine + (int)client.size() - rotation) % (int)client.size();
    std::vector<DeviceGroup> server = nodeInventory(comm, rankInfo, serverNode);
    int source = findGroup(server, client[anchor].name);
    if (source < 0) return false;
    if (occurrence >= (int)server[source].ranks.size()) return false;
    serverRank = server[source].ranks[occurrence];
    clientRank = comm->rank;
  }
  return true;
}

bool commUsesCrossNic(const ncclComm* comm) {
  for (int algo = 0; algo < NCCL_NUM_ALGORITHMS; algo++) {
    if (comm->graphs[algo].nChannels > 0 && comm->graphs[algo].crossNic != 0) return true;
  }
  return false;
}

int benchmarkPort(const ncclComm* comm, int gpuIndex) {
  return IB_LAT_PORT_BASE + (unsigned int)(comm->commHash + gpuIndex) % IB_LAT_PORT_SPAN;
}

const char* toolFailure(int exitCode) {
  if (exitCode == 0) return nullptr;
  if (exitCode == 124) return "tool run timed out";
  if (exitCode == 127) return "tool missing";
  return "tool run failed";
}

bool pluginNameIs(const char* name, const char* plugin) {
  const size_t len = strlen(plugin);
  return name != nullptr && strncmp(name, plugin, len) == 0 &&
         (name[len] == '\0' || name[len] == '_' || name[len] == ' ');
}

bool pluginSupportsIb(const char* name) {
  static const char* const kIbPluginNames[] = {
    "IB",      "IBext", "SPCX", "NCCL RDMA Plugin",
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
    "IB-CAST",
#endif
  };
  for (const char* plugin : kIbPluginNames) {
    if (pluginNameIs(name, plugin)) return true;
  }
  return false;
}

bool ibDeviceExists(const char* name) {
  char path[PATH_MAX];
  int length = snprintf(path, sizeof(path), "/sys/class/infiniband/%s", name);
  return length > 0 && length < static_cast<int>(sizeof(path)) && access(path, F_OK) == 0;
}

// Resolves the first segment of a (possibly merged) device name, cutting a "_dma" suffix that sysfs does not know.
bool resolveDeviceName(const char* name, char out[IB_LAT_NAME_SIZE]) {
  if (name == nullptr) return false;
  const char* end = strchr(name, '+');
  size_t length = end ? static_cast<size_t>(end - name) : strlen(name);
  if (length == 0 || length >= IB_LAT_NAME_SIZE) return false;
  memcpy(out, name, length);
  out[length] = '\0';
  if (ibDeviceExists(out)) return true;
  const size_t suffixLength = sizeof(IB_LAT_DMA_SUFFIX) - 1;
  if (length <= suffixLength || strcmp(out + length - suffixLength, IB_LAT_DMA_SUFFIX) != 0) return false;
  out[length - suffixLength] = '\0';
  return ibDeviceExists(out);
}

int discoverLocal(ncclComm* comm, LatInfo* local) {
  memset(local, 0, sizeof(*local));
  if (gethostname(local->hostname, sizeof(local->hostname) - 1) != 0) return kNoHostname;

  char output[IB_LAT_TOOL_OUTPUT_BYTES];
  int probeExit = ncclDiagChildRun("ib_write_lat --help", IB_LAT_TIMEOUT_SEC, output, IB_LAT_TOOL_OUTPUT_BYTES);
  if (probeExit == 127) return kToolMissing;
  if (probeExit == 124) return kProbeTimeout;
  local->gpu = comm->cudaDev >= 0 && strstr(output, IB_LAT_GPU_FLAG) != nullptr;
  local->dmabuf = local->gpu && comm->dmaBufSupport && strstr(output, IB_LAT_GPU_DMABUF_FLAG) != nullptr;

  if (comm->ncclNet == nullptr || !pluginSupportsIb(comm->ncclNet->name)) return kNotIbPlugin;
  int count = 0;
  if (comm->ncclNet->devices(&count) != ncclSuccess || count <= 0 || comm->topo == nullptr) return kNoNetDevices;
  if (comm->nChannels <= 0) return kNoChannels;
  // Channel 0's device, as ib_write_bw measures.
  int device = -1;
  if (ncclTopoGetLocalNet(comm->topo, comm->rank, /*channelId=*/0, nullptr, &device) != ncclSuccess) return kNoLocalNet;
  if (device < 0 || device >= count) return kNoNetDevices;
  ncclNetProperties_t properties = {};
  if (comm->ncclNet->getProperties(device, &properties) != ncclSuccess) return kNoDeviceProperties;
  if (!resolveDeviceName(properties.name, local->device)) return kUnknownDevice;
  local->port = properties.port;
  return kSetupOk;
}

// Builds the ib_write_lat command line; the client form appends the server hostname. Returns false on unsafe
// names or truncation.
bool buildCommand(char* out, int outSize, bool server, const LatInfo& local, const LatInfo& serverInfo, bool gpu,
                  bool dmabuf, int cudaDev, int port) {
  if (!isSafeShellArgument(local.device, sizeof(local.device)) ||
      (!server && !isSafeShellArgument(serverInfo.hostname, sizeof(serverInfo.hostname))))
    return false;
  char memory[80] = "";
  if (gpu)
    snprintf(memory, sizeof(memory), " " IB_LAT_GPU_FLAG "=%d%s", cudaDev, dmabuf ? " " IB_LAT_GPU_DMABUF_FLAG : "");
  int n = snprintf(out, outSize, "ib_write_lat -d %s -i %d -s %d -p %d -n %d%s", local.device, local.port,
                   IB_LAT_PAYLOAD_BYTES, port, IB_LAT_ITERS, memory);
  if (!server && n > 0 && n < outSize) {
    n += snprintf(out + n, outSize - n, " %s", serverInfo.hostname);
  }
  return n > 0 && n < outSize;
}

// perftest prints bytes, iterations, min, max and typical (median) one-way latency in us.
bool parseLatency(const char* output, double& typical) {
  for (const char* line = output; line != nullptr && *line != '\0';) {
    const char* end = strchr(line, '\n');
    // Parse one line at a time, since sscanf would read the numbers of a short row from the next line.
    char row[256];
    size_t length = end ? static_cast<size_t>(end - line) : strlen(line);
    if (length >= sizeof(row)) length = sizeof(row) - 1;
    memcpy(row, line, length);
    row[length] = '\0';
    unsigned bytes, iterations;
    double minimum, maximum, median;
    if (sscanf(row, "%u %u %lf %lf %lf", &bytes, &iterations, &minimum, &maximum, &median) == 5 &&
        bytes == IB_LAT_PAYLOAD_BYTES && iterations == IB_LAT_ITERS && isfinite(minimum) && isfinite(maximum) &&
        isfinite(median) && minimum >= 0 && median >= minimum && median <= maximum && median > 0) {
      typical = median;
      return true;
    }
    line = end ? end + 1 : nullptr;
  }
  return false;
}

// One allgather vote: true only when `localOk` was true on every rank. It is also the lockstep point.
bool allRanksOk(ncclComm* comm, bool* votes, bool localOk, bool& transportOk) {
  votes[comm->rank] = localOk;
  transportOk = bootstrapAllGather(comm->bootstrap, votes, sizeof(*votes)) == ncclSuccess;
  if (!transportOk) return false;
  bool ok = true;
  for (int rank = 0; rank < comm->nRanks; rank++) ok = ok && votes[rank];
  return ok;
}

// Echoes the client's measurement to the server, so both endpoints hold the same value. With `discard` the
// server echoes -1: a ping-pong latency needs both tools to finish, even if the client printed a result first.
bool syncPair(ncclComm* comm, bool isServer, int peer, double& sample, bool discard) {
  bool ok;
  if (!isServer) {
    ok = bootstrapSend(comm->bootstrap, peer, IB_LAT_PAIR_SYNC_TAG, &sample, sizeof(sample)) == ncclSuccess;
    ok = ok && bootstrapRecv(comm->bootstrap, peer, IB_LAT_PAIR_SYNC_TAG, &sample, sizeof(sample)) == ncclSuccess;
  } else {
    ok = bootstrapRecv(comm->bootstrap, peer, IB_LAT_PAIR_SYNC_TAG, &sample, sizeof(sample)) == ncclSuccess;
    if (discard) sample = -1;
    ok = ok && bootstrapSend(comm->bootstrap, peer, IB_LAT_PAIR_SYNC_TAG, &sample, sizeof(sample)) == ncclSuccess;
  }
  return ok;
}

void reportStats(const ncclComm* comm, const LatInfo* rankInfo, const RankLatency* latency, bool cross, bool complete,
                 rcclDiagIbMemory pass) {
  if (comm->rank != 0) return;
  const char* mode = rcclDiagIbModeLabel(cross, pass);
  std::vector<double> sorted;
  for (int rank = 0; rank < comm->nRanks; rank++) {
    double value = cross ? latency[rank].cross : latency[rank].direct;
    if (value >= 0) sorted.push_back(value);
  }
  if (sorted.empty()) return;
  std::sort(sorted.begin(), sorted.end());
  size_t middle = sorted.size() / 2;
  double median = sorted.size() % 2 != 0 ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2;
  // Only a latency above the median is slow.
  auto outlier = [median](double value) { return value > 1.3 * median; };
  DIAG_PRINT("NCCL DIAG [%s] net lat: %.2f/%.2f/%.2f us min/median/max %s 64 B write latency (across %d ranks) in "
             "comm 0x%lx",
             !complete || outlier(sorted.back()) ? "INFO" : "OK", sorted.front(), median, sorted.back(), mode,
             (int)sorted.size(), (unsigned long)comm->commHash);
  int outliers = 0;
  for (int rank = 0; rank < comm->nRanks; rank++) {
    double value = cross ? latency[rank].cross : latency[rank].direct;
    if (value < 0 || !outlier(value)) continue;
    if (++outliers > IB_LAT_OUTLIER_REPORT_MAX) continue;
    DIAG_PRINT("NCCL DIAG [INFO] net lat: %s rank %d (%s): %.2f us, >30%% above median %.2f us in comm 0x%lx", mode,
               rank, rankInfo[rank].hostname, value, median, (unsigned long)comm->commHash);
  }
  if (outliers > IB_LAT_OUTLIER_REPORT_MAX)
    DIAG_PRINT("NCCL DIAG [INFO] net lat: %s: %d more ranks >30%% above median in comm 0x%lx", mode,
               outliers - IB_LAT_OUTLIER_REPORT_MAX, (unsigned long)comm->commHash);
}

// The server sends its client one status byte: 1 when the tool announces its listen socket, 0 if it ends without
// doing so.
struct ServerReadyCtx {
  ncclComm* comm;
  int clientRank;
  bool sent;
};

void serverListenLine(const char* line, void* opaque) {
  ServerReadyCtx* ctx = static_cast<ServerReadyCtx*>(opaque);
  if (ctx->sent || strstr(line, "Waiting for client") == nullptr) return;
  bool ready = true;
  ctx->sent = true;
  (void)bootstrapSend(ctx->comm->bootstrap, ctx->clientRank, IB_LAT_SERVER_READY_TAG, &ready, sizeof(ready));
}

// Returns the client-measured one-way latency in us (identical on both endpoints), or -1 without a measurement.
double runPair(ncclComm* comm, const LatInfo* rankInfo, int serverRank, int clientRank, bool cross,
               rcclDiagIbMemory pass) {
  bool isServer = comm->rank == serverRank;
  int peer = isServer ? clientRank : serverRank;
  const LatInfo& serverInfo = rankInfo[serverRank];
  const LatInfo& clientInfo = rankInfo[clientRank];
  const LatInfo& local = rankInfo[comm->rank];
  bool gpuSupported = serverInfo.gpu && clientInfo.gpu;
  bool gpu = pass == rcclDiagIbMemoryGpu && gpuSupported;
  bool dmabuf = gpu && serverInfo.dmabuf && clientInfo.dmabuf;
  int port = benchmarkPort(comm, comm->peerInfo[serverRank].nvmlDev);
  char command[IB_LAT_COMMAND_BYTES] = "";
  const char* detail = rcclDiagIbMemoryFailure(pass, gpuSupported);
  double sample = -1;
  if (detail == nullptr &&
      !buildCommand(command, sizeof(command), isServer, local, serverInfo, gpu, dmabuf, comm->cudaDev, port)) {
    detail = "cannot build command";
  }
  const char* memory = gpu ? (dmabuf ? IB_LAT_GPU_MEMORY "+dmabuf" : IB_LAT_GPU_MEMORY) : "host";

  if (isServer) {
    ServerReadyCtx ready = {comm, clientRank, false};
    if (detail == nullptr)
      detail = toolFailure(ncclDiagChildRunStream(command, IB_LAT_TIMEOUT_SEC, nullptr, 0, serverListenLine, &ready));
    if (!ready.sent) {
      bool serverUp = false;
      (void)bootstrapSend(comm->bootstrap, clientRank, IB_LAT_SERVER_READY_TAG, &serverUp, sizeof(serverUp));
    }
  } else {
    char output[IB_LAT_TOOL_OUTPUT_BYTES];
    // Receive the status byte even after a local failure, or it corrupts a later phase.
    bool serverReady = false;
    if (bootstrapRecv(comm->bootstrap, serverRank, IB_LAT_SERVER_READY_TAG, &serverReady, sizeof(serverReady)) !=
        ncclSuccess) {
      if (detail == nullptr) detail = "cannot receive the server status";
    } else if (!serverReady && detail == nullptr) {
      detail = "server did not start";
    }
    if (detail == nullptr)
      detail = toolFailure(ncclDiagChildRun(command, IB_LAT_TIMEOUT_SEC, output, IB_LAT_TOOL_OUTPUT_BYTES));
    double typical = 0;
    if (detail == nullptr && !parseLatency(output, typical)) detail = "no latency data";
    if (detail == nullptr) sample = typical;
  }
  if (detail != nullptr) {
    DIAG_PRINT("NCCL DIAG [INFO] net lat: mode=%s server_rank=%d server_host=%s server_device=%s client_rank=%d "
               "client_host=%s client_device=%s memory=%s %s in comm 0x%lx",
               cross ? "cross" : "same", serverRank, serverInfo.hostname, serverInfo.device, clientRank,
               clientInfo.hostname, clientInfo.device, memory, detail, (unsigned long)comm->commHash);
  }
  if (!syncPair(comm, isServer, peer, sample, isServer && detail != nullptr)) {
    DIAG_PRINT("NCCL DIAG [INFO] net lat: cannot exchange the measurement with rank %d in comm 0x%lx", peer,
               (unsigned long)comm->commHash);
    return -1;
  }
  return sample;
}

// Each phase opens with a vote that keeps phases in lockstep and stops all ranks together when the time limit
// runs out. Pair failures report locally; the return value is transport health only.
bool runSchedule(ncclComm* comm, const LatInfo* rankInfo, bool* votes, bool useCrossNic, rcclDiagIbMemory pass,
                 RankLatency& result, bool& allPairsRan) {
  double directSum = 0, crossSum = 0;
  int directCount = 0, crossCount = 0;
  bool complete = true;
  int64_t timeout = ncclParamDiagIbBwTimeout();
  if (timeout < 1) timeout = IB_LAT_TIMEOUT_SEC;
  uint64_t deadlineNs = clockNano() + (uint64_t)timeout * 1000000000ULL;
  result = {-1, -1};
  for (int phase = 0; phase < 2; phase++) {
    bool transportOk = true;
    bool beforeDeadline = allRanksOk(comm, votes, clockNano() < deadlineNs, transportOk);
    if (!transportOk) return false;
    if (!beforeDeadline) {
      if (comm->rank == 0)
        DIAG_PRINT("NCCL DIAG [INFO] net lat: test unable to complete in allocated time; ran %d of %d test phases "
                   "in comm 0x%lx",
                   phase, 2, (unsigned long)comm->commHash);
      complete = false;
      break;
    }
    bool cross = useCrossNic && phase == 0; // the cross rotation runs in phase 0, device-aligned in 1
    int serverRank, clientRank;
    if (!findPair(comm, rankInfo, phase, cross, serverRank, clientRank)) continue;
    double sample = runPair(comm, rankInfo, serverRank, clientRank, cross, pass);
    if (sample >= 0) {
      (cross ? crossSum : directSum) += sample;
      (cross ? crossCount : directCount)++;
    } else {
      complete = false;
    }
  }
  if (directCount > 0) result.direct = directSum / directCount;
  if (crossCount > 0) result.cross = crossSum / crossCount;
  // Closing vote: every rank learns whether all scheduled pairs produced a measurement.
  bool transportOk;
  allPairsRan = allRanksOk(comm, votes, complete, transportOk);
  return transportOk;
}

// Gathers the setup of every rank. False, with one line from rank 0, when any rank cannot run the check.
bool setupAllRanks(ncclComm* comm, LatInfo* rankInfo, bool& transportOk) {
  rankInfo[comm->rank].setupIssue = discoverLocal(comm, &rankInfo[comm->rank]);
  transportOk = bootstrapAllGather(comm->bootstrap, rankInfo, sizeof(LatInfo)) == ncclSuccess;
  if (!transportOk) return false;
  int firstRank = -1, failedRanks = 0;
  for (int rank = 0; rank < comm->nRanks; rank++) {
    LatInfo& info = rankInfo[rank];
    if (info.setupIssue == kSetupOk && (!isSafeShellArgument(info.hostname, sizeof(info.hostname)) ||
                                        !isSafeShellArgument(info.device, sizeof(info.device)))) {
      info.setupIssue = -1;
    }
    if (info.setupIssue == kSetupOk) continue;
    if (firstRank < 0) firstRank = rank;
    failedRanks++;
  }
  if (failedRanks == 0) return true;
  if (comm->rank == 0) {
    const char* issue = rankInfo[firstRank].setupIssue < 0 ? "invalid hostname or device" :
                                                             setupIssueText(rankInfo[firstRank].setupIssue);
    DIAG_PRINT("NCCL DIAG [INFO] net lat: skipped: %s on rank %d (%d of %d ranks) in comm 0x%lx", issue, firstRank,
               failedRanks, comm->nRanks, (unsigned long)comm->commHash);
  }
  return false;
}

void run(ncclComm* comm, const rcclDiagIbMemory* passes, int nPasses) {
  if (comm == nullptr || comm->peerInfo == nullptr || comm->nodeRanks == nullptr || comm->nRanks <= 0) return;
  std::vector<LatInfo> rankInfo(comm->nRanks);
  std::vector<RankLatency> latency(comm->nRanks);
  std::unique_ptr<bool[]> votes(new bool[comm->nRanks]());
  bool transportOk = true;
  bool useCrossNic = false;

  if (!setupAllRanks(comm, rankInfo.data(), transportOk)) {
    if (!transportOk) goto bootstrapError;
    return;
  }
  useCrossNic = commUsesCrossNic(comm);
  for (int pass = 0; pass < nPasses; pass++) {
    bool allPairsRan = true;
    if (!runSchedule(comm, rankInfo.data(), votes.get(), useCrossNic, passes[pass], latency[comm->rank], allPairsRan)) {
      goto bootstrapError;
    }
    // The summary allgather is also the closing synchronization point.
    if (bootstrapAllGather(comm->bootstrap, latency.data(), sizeof(RankLatency)) != ncclSuccess) {
      goto bootstrapError;
    }
    reportStats(comm, rankInfo.data(), latency.data(), /*cross=*/false, allPairsRan, passes[pass]);
    if (useCrossNic) reportStats(comm, rankInfo.data(), latency.data(), /*cross=*/true, allPairsRan, passes[pass]);
  }
  return;
bootstrapError:
  DIAG_PRINT("NCCL DIAG [INFO] net lat: bootstrap failure, aborting check in comm 0x%lx",
             (unsigned long)comm->commHash);
}

} // namespace ibLat
} // namespace

void rcclDiagRunNet(ncclComm* comm) {
  if (comm == nullptr || comm->nRanks <= 0) return;
  bool ok = true;
  rcclDiagIbMemory passes[2];
  int nPasses = rcclDiagIbMemoryPasses(rcclDiagIbAgreeMemory(comm, ok), passes);
  if (!ok) {
    DIAG_PRINT("NCCL DIAG [INFO] net: bootstrap failure, aborting checks in comm 0x%lx", (unsigned long)comm->commHash);
    return;
  }
  for (int pass = 0; pass < nPasses; pass++) {
    rcclDiagIbBwMemory = passes[pass];
    ncclDiagRunIbWriteBw(comm);
  }
  rcclDiagIbBwMemory = rcclDiagIbMemoryAuto;
  ibLat::run(comm, passes, nPasses);
}

#endif // NCCL_OS_LINUX
