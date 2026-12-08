/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#include "ib_write_bw.h"

#include "os.h"

#if defined(NCCL_OS_LINUX)

#include "alloc.h"
#include "bootstrap.h"
#include "comm.h"
#include "debug.h"
#include "diagnostics.h"
#include "diagnostics_log.h"
#include "graph.h"
#include "param.h"
#include "transport.h"
#include "utils.h"

#include <algorithm>
#include <vector>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

USE_NCCL_PARAM(ncclParamIbQpsPerConn, int32_t);
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
extern int64_t ncclParamIbCastQpsPerConn();
#endif

NCCL_PARAM(DiagIbBwTimeout, "DIAGNOSTICS_IB_BW_TIMEOUT", 5);

#define IB_BW_NAME_SIZE 64
#define IB_BW_HOSTNAME_SIZE 1024
#define IB_BW_TOOL_OUTPUT_BYTES 32768
#define IB_BW_COMMAND_BYTES 512
#define IB_BW_PAYLOAD_BYTES 65536
#define IB_WRITE_ITERS 1000
#define IB_LAT_PAYLOAD_BYTES 64
// Per-tool watchdog; healthy runs finish well under a second, so it only catches wedged tools.
#define IB_BW_TIMEOUT_SEC 5
#define IB_BW_PAIR_SYNC_TAG 0x1b000001
#define IB_BW_SERVER_READY_TAG 0x1b000002
#define IB_BW_PORT_BASE 10000
#define IB_BW_PORT_SPAN 20000
#define IB_BW_DMA_SUFFIX "_dma"
// Per-rank outlier lines printed per mode before the remainder is reported as one count.
#define IB_BW_OUTLIER_REPORT_MAX 8
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
// [RCCL] ROCm perftest spells it --use_rocm; a CUDA build needs libcuda.so, so that build runs from host memory.
#define IB_BW_GPU_FLAG "--use_rocm"
#define IB_BW_GPU_DMABUF_FLAG "--use_rocm_dmabuf"
#define IB_BW_GPU_MEMORY "rocm"
#else
#define IB_BW_GPU_FLAG "--use_cuda"
#define IB_BW_GPU_DMABUF_FLAG "--use_cuda_dmabuf"
#define IB_BW_GPU_MEMORY "cuda"
#endif

namespace {

enum class Metric {
  Bandwidth,
  Latency
};

// How rank 0 prints one metric. A bandwidth outlier is off the median in either direction, a latency outlier only
// above it.
struct MetricFormat {
  const char* name;
  const char* label;
  const char* unit;
  int precision;
  const char* deviation;
};

static const MetricFormat& metricFormat(Metric metric) {
  static const MetricFormat kBandwidth = {"bw", "bw", "Gbit/s", 1, "off"};
  static const MetricFormat kLatency = {"lat", "64 B write latency", "us", 2, "above"};
  return metric == Metric::Bandwidth ? kBandwidth : kLatency;
}

static const char* metricName(Metric metric) {
  return metricFormat(metric).name;
}

struct LocalInfo {
  int deviceCount; // distinct devices this rank's channels use; only `device` is measured
  int port; // physical port of `device`, from the plugin's properties
  bool cuda;
  bool dmabuf;
  bool setupFailed;
  char hostname[IB_BW_HOSTNAME_SIZE];
  char device[IB_BW_NAME_SIZE];
};

// Hostnames and device names must be terminated and safe as a single, non-option shell argument.
static bool isSafeShellArgument(const char* name, size_t size) {
  size_t length = strnlen(name, size);
  if (length == 0 || length == size || name[0] == '-') return false;
  return strspn(name, "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-") == length;
}

struct RankMeasurements {
  double direct;
  double cross;
};

// One device of a node and the ranks sharing it, in local-rank order.
struct DeviceGroup {
  const char* name;
  std::vector<int> ranks;
};

// Distinct first-device names in first-appearance order (the pairing geometry), each with its ranks.
static std::vector<DeviceGroup> nodeInventory(const ncclComm* comm, const LocalInfo* rankInfo, int node) {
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

static int findGroup(const std::vector<DeviceGroup>& inventory, const char* name) {
  for (size_t i = 0; i < inventory.size(); i++) {
    if (strcmp(inventory[i].name, name) == 0) return (int)i;
  }
  return -1;
}

// Position of `rank` among the ranks sharing its device: its pairing occurrence.
static int rankPosition(const DeviceGroup& group, int rank) {
  for (size_t i = 0; i < group.ranks.size(); i++) {
    if (group.ranks[i] == rank) return (int)i;
  }
  return -1;
}

// Hosts form a ring; parity-p nodes serve their +1 neighbor in phase p (odd rings skip the wrap).
// Server devices anchor on the same-named client device, rotated by one when cross; ranks sharing
// a device pair k-th with k-th. False when this rank has no check this phase.
static bool findPair(const ncclComm* comm, const LocalInfo* rankInfo, int phase, bool cross, int& serverRank,
                     int& clientRank) {
  int nNodes = comm->nNodes;
  int serverNode, clientNode;
  if (comm->node % 2 == phase) {
    serverNode = comm->node;
    clientNode = (comm->node + 1) % nNodes;
  } else {
    serverNode = (comm->node + nNodes - 1) % nNodes;
    clientNode = comm->node;
  }
  if (nNodes % 2 != 0 && serverNode == nNodes - 1) return false; // odd ring: wrapping pair skipped
  std::vector<DeviceGroup> client = nodeInventory(comm, rankInfo, clientNode);
  int rotation = cross ? 1 : 0;
  if (rotation >= (int)client.size()) return false; // cross-device needs a second client device
  const char* myDevice = rankInfo[comm->rank].device;
  if (comm->node == serverNode) {
    std::vector<DeviceGroup> server = nodeInventory(comm, rankInfo, serverNode);
    int occurrence = rankPosition(server[findGroup(server, myDevice)], comm->rank);
    int anchor = findGroup(client, myDevice);
    if (anchor < 0) return false; // device not in common
    const DeviceGroup& target = client[(anchor + rotation) % client.size()];
    if (occurrence >= (int)target.ranks.size()) return false; // fewer ranks share the client device
    serverRank = comm->rank;
    clientRank = target.ranks[occurrence];
  } else {
    int mine = findGroup(client, myDevice); // my own node's inventory: always present
    int occurrence = rankPosition(client[mine], comm->rank);
    int anchor = (mine + (int)client.size() - rotation) % (int)client.size();
    std::vector<DeviceGroup> server = nodeInventory(comm, rankInfo, serverNode);
    int source = findGroup(server, client[anchor].name);
    if (source < 0) return false; // anchor device missing on the server node
    if (occurrence >= (int)server[source].ranks.size()) return false; // fewer ranks share the server device
    serverRank = server[source].ranks[occurrence];
    clientRank = comm->rank;
  }
  return true;
}

// Keyed on the communicator and the server GPU's host-global index (nvmlDev): distinct per server
// host within a comm, and comms initializing concurrently on the same host land on distinct ports
// with high probability. The band sits above privileged ports, below the ephemeral range (32768+).
static int benchmarkPort(const ncclComm* comm, int gpuIndex) {
  return IB_BW_PORT_BASE + (unsigned int)(comm->commHash + gpuIndex) % IB_BW_PORT_SPAN;
}

// Failure description for a tool exit code; nullptr on success.
static const char* toolFailure(int exitCode) {
  if (exitCode == 0) return nullptr;
  if (exitCode == 124) return "tool run timed out";
  if (exitCode == 127) return "tool missing";
  return "tool run failed";
}

// True when name is plugin, exactly or followed by a delimiter, so that prefix-sharing names do not match.
static bool pluginNameIs(const char* name, const char* plugin) {
  const size_t len = strlen(plugin);
  return name != nullptr && strncmp(name, plugin, len) == 0 &&
         (name[len] == '\0' || name[len] == '_' || name[len] == ' ');
}

// Matches the plugins whose devices ib_write_bw can use.
static bool pluginSupportsIb(const char* name) {
  static const char* const kIbPluginNames[] = {
    "IB",
    "IBext",
    "SPCX",
    "NCCL RDMA Plugin",
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
    // [RCCL] RCCL's verbs transport (net_ib_cast), the AMD AINIC default; it names devices and ports like IB.
    "IB-CAST",
#endif
  };
  for (const char* plugin : kIbPluginNames) {
    if (pluginNameIs(name, plugin)) return true;
  }
  return false;
}

// QPs per connection of the selected transport, so the measurement uses as many QPs as that transport does.
static int64_t qpsPerConnection(const ncclComm* comm) {
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
  // [RCCL] IB-CAST reads NCCL_IB_QPS_PER_CONNECTION through its own parameter, which defaults to 2, not 1.
  if (comm->ncclNet != nullptr && pluginNameIs(comm->ncclNet->name, "IB-CAST")) return ncclParamIbCastQpsPerConn();
#endif
  return ncclParamIbQpsPerConn();
}

static bool ibDeviceExists(const char* name) {
  char path[PATH_MAX];
  int length = snprintf(path, sizeof(path), "/sys/class/infiniband/%s", name);
  return length > 0 && length < static_cast<int>(sizeof(path)) && access(path, F_OK) == 0;
}

// Resolves one segment of a (possibly merged) device name, cutting a "_dma" suffix that sysfs
// does not know. False when the name is malformed or not present in sysfs.
static bool resolveDeviceName(const char* start, size_t length, char out[IB_BW_NAME_SIZE]) {
  if (length == 0 || length >= IB_BW_NAME_SIZE) return false;
  memcpy(out, start, length);
  out[length] = '\0';
  if (ibDeviceExists(out)) return true;
  const size_t suffixLength = sizeof(IB_BW_DMA_SUFFIX) - 1;
  if (length <= suffixLength || strcmp(out + length - suffixLength, IB_BW_DMA_SUFFIX) != 0) return false;
  out[length - suffixLength] = '\0';
  return ibDeviceExists(out);
}

// Physical devices in a (possibly merged) device name: its '+'-separated segments.
static int segmentCount(const char* name) {
  if (name == nullptr) return 0;
  int count = 1;
  for (const char* c = name; *c != '\0'; c++) count += *c == '+';
  return count;
}

static int probeCapabilities(LocalInfo* local) {
  char output[IB_BW_TOOL_OUTPUT_BYTES];
  int exitCode = ncclDiagChildRun("ib_write_bw --help", IB_BW_TIMEOUT_SEC, output, IB_BW_TOOL_OUTPUT_BYTES);
  local->cuda = strstr(output, IB_BW_GPU_FLAG) != nullptr;
  local->dmabuf = local->cuda && strstr(output, IB_BW_GPU_DMABUF_FLAG) != nullptr;
  return exitCode;
}

static void discoverLocal(ncclComm* comm, LocalInfo* local) {
  memset(local, 0, sizeof(*local));

  if (gethostname(local->hostname, sizeof(local->hostname) - 1) != 0) {
    DIAG_PRINT("NCCL DIAG [INFO] net bw: cannot determine local hostname in comm 0x%lx", (unsigned long)comm->commHash);
    local->setupFailed = true;
    return;
  }

  int probeExit = probeCapabilities(local); // also sets local->cuda / local->dmabuf
  if (probeExit == 127) {
    DIAG_PRINT("NCCL DIAG [INFO] net bw: required external tool missing in comm 0x%lx", (unsigned long)comm->commHash);
    local->setupFailed = true;
    return;
  }
  if (probeExit == 124) {
    DIAG_PRINT("NCCL DIAG [INFO] net bw: capability probe timed out in comm 0x%lx", (unsigned long)comm->commHash);
    local->setupFailed = true;
    return;
  }
  local->cuda &= comm->cudaDev >= 0;
  local->dmabuf &= local->cuda && comm->dmaBufSupport;

  if (comm->ncclNet == nullptr || !pluginSupportsIb(comm->ncclNet->name)) {
    DIAG_PRINT("NCCL DIAG [INFO] net bw: failed: selected network plugin does not support IB in comm 0x%lx",
               (unsigned long)comm->commHash);
    local->setupFailed = true;
    return;
  }
  int count = 0;
  if (comm->ncclNet->devices(&count) != ncclSuccess) {
    DIAG_PRINT("NCCL DIAG [INFO] net bw: cannot enumerate network devices in comm 0x%lx",
               (unsigned long)comm->commHash);
    local->setupFailed = true;
    return;
  }
  if (count <= 0 || comm->topo == nullptr) {
    DIAG_PRINT("NCCL DIAG [INFO] net bw: failed: no usable IB device in comm 0x%lx", (unsigned long)comm->commHash);
    local->setupFailed = true;
    return;
  }
  if (comm->nChannels <= 0) {
    DIAG_PRINT("NCCL DIAG [INFO] net bw: invalid channel count=%d in comm 0x%lx", comm->nChannels,
               (unsigned long)comm->commHash);
    local->setupFailed = true;
    return;
  }

  // Only channel 0's device is validated strictly: its name is what reaches ib_write_bw.
  int device = -1;
  if (ncclTopoGetLocalNet(comm->topo, comm->rank, /*channelId=*/0, nullptr, &device) != ncclSuccess) {
    DIAG_PRINT("NCCL DIAG [INFO] net bw: cannot select a local network device in comm 0x%lx",
               (unsigned long)comm->commHash);
    local->setupFailed = true;
    return;
  }
  if (device < 0 || device >= count) {
    DIAG_PRINT("NCCL DIAG [INFO] net bw: failed: no usable IB device in comm 0x%lx", (unsigned long)comm->commHash);
    local->setupFailed = true;
    return;
  }
  ncclNetProperties_t properties = {};
  if (comm->ncclNet->getProperties(device, &properties) != ncclSuccess) {
    DIAG_PRINT("NCCL DIAG [INFO] net bw: cannot query the selected network device in comm 0x%lx",
               (unsigned long)comm->commHash);
    local->setupFailed = true;
    return;
  }
  const char* segmentEnd = properties.name == nullptr ? nullptr : strchr(properties.name, '+');
  size_t segmentLength = properties.name == nullptr ?
                           0 :
                           (segmentEnd ? static_cast<size_t>(segmentEnd - properties.name) : strlen(properties.name));
  if (!resolveDeviceName(properties.name, segmentLength, local->device)) {
    DIAG_PRINT("NCCL DIAG [INFO] net bw: failed: cannot resolve the selected IB device in comm 0x%lx",
               (unsigned long)comm->commHash);
    local->setupFailed = true;
    return;
  }

  // Merged members beyond the first are not measured; the count feeds the untested-devices line.
  local->deviceCount = segmentCount(properties.name);
  local->port = properties.port;
}

// Builds the perftest command line; the client form appends the server hostname (the connect
// target). Returns false on unsafe names or truncation.
static bool buildCommand(char* out, int outSize, bool server, const LocalInfo& local, const LocalInfo& serverInfo,
                         bool cudaEnabled, bool dmabufEnabled, int cudaDev, int port, int qps, Metric metric) {
  if (!isSafeShellArgument(local.device, sizeof(local.device)) ||
      (!server && !isSafeShellArgument(serverInfo.hostname, sizeof(serverInfo.hostname))))
    return false;
  char cuda[80] = "";
  if (cudaEnabled) {
    snprintf(cuda, sizeof(cuda), " " IB_BW_GPU_FLAG "=%d%s", cudaDev, dmabufEnabled ? " " IB_BW_GPU_DMABUF_FLAG : "");
  }
  int n;
  if (metric == Metric::Latency) {
    // One ping-pong stream in host memory, also on systems with GPU-enabled perftest.
    n = snprintf(out, outSize, "ib_write_lat -d %s -i %d -s %d -p %d -n %d", local.device, local.port,
                 IB_LAT_PAYLOAD_BYTES, port, IB_WRITE_ITERS);
  } else {
    n = snprintf(out, outSize, "ib_write_bw -d %s -i %d -s %d --report_gbits -q %d -p %d -n %d%s", local.device,
                 local.port, IB_BW_PAYLOAD_BYTES, qps, port, IB_WRITE_ITERS, cuda);
  }
  if (!server && n > 0 && n < outSize) {
    n += snprintf(out + n, outSize - n, " %s", serverInfo.hostname);
  }
  return n > 0 && n < outSize;
}

// Finds the "#bytes #iterations peak average" result row and extracts the average bandwidth.
static bool parseBandwidth(const char* output, double& average) {
  for (const char* line = output; line != nullptr && *line != '\0';) {
    double peak;
    if (sscanf(line, "%*u %*u %lf %lf", &peak, &average) == 2 && isfinite(peak) && isfinite(average)) return true;
    line = strchr(line, '\n');
    if (line != nullptr) line++;
  }
  return false;
}

// perftest prints bytes, iterations, min, max and typical (median) one-way latency in us.
static bool parseLatency(const char* output, double& typical) {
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
        bytes == IB_LAT_PAYLOAD_BYTES && iterations == IB_WRITE_ITERS && isfinite(minimum) && isfinite(maximum) &&
        isfinite(median) && minimum >= 0 && median >= minimum && median <= maximum && median > 0) {
      typical = median;
      return true;
    }
    line = end ? end + 1 : nullptr;
  }
  return false;
}

static int computeStats(const RankMeasurements* measurements, int nRanks, bool cross, double* sorted, double& minimum,
                        double& median, double& maximum) {
  int measuredRanks = 0;
  for (int rank = 0; rank < nRanks; rank++) {
    double value = cross ? measurements[rank].cross : measurements[rank].direct;
    if (value >= 0) sorted[measuredRanks++] = value;
  }
  if (measuredRanks == 0) return 0;
  std::sort(sorted, sorted + measuredRanks);
  minimum = sorted[0];
  maximum = sorted[measuredRanks - 1];
  int middle = measuredRanks / 2;
  median = measuredRanks % 2 != 0 ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2;
  return measuredRanks;
}

// One-byte allgather vote: true only when `localOk` was true on every rank. Completing the
// allgather is also the lockstep point, so a rank that cannot proceed never strands a pair peer.
// `transportOk` reports the transport; on failure the vote is false.
static bool allRanksOk(ncclComm* comm, bool* votes, bool localOk, bool& transportOk) {
  votes[comm->rank] = localOk;
  transportOk = bootstrapAllGather(comm->bootstrap, votes, sizeof(*votes)) == ncclSuccess;
  if (!transportOk) return false;
  bool ok = true;
  for (int rank = 0; rank < comm->nRanks; rank++) ok = ok && votes[rank];
  return ok;
}

// Echoes the client's measurement to the server, so both endpoints hold the client-measured value.
static bool syncPair(ncclComm* comm, bool isServer, int peer, double& sample, bool discardSample) {
  bool ok;
  if (!isServer) {
    ok = bootstrapSend(comm->bootstrap, peer, IB_BW_PAIR_SYNC_TAG, &sample, sizeof(sample)) == ncclSuccess;
    ok = ok && bootstrapRecv(comm->bootstrap, peer, IB_BW_PAIR_SYNC_TAG, &sample, sizeof(sample)) == ncclSuccess;
  } else {
    ok = bootstrapRecv(comm->bootstrap, peer, IB_BW_PAIR_SYNC_TAG, &sample, sizeof(sample)) == ncclSuccess;
    if (discardSample) sample = -1;
    ok = ok && bootstrapSend(comm->bootstrap, peer, IB_BW_PAIR_SYNC_TAG, &sample, sizeof(sample)) == ncclSuccess;
  }
  return ok;
}

// A measurement is an outlier when it deviates by more than 30% from the median.
static bool bandwidthOutlier(double value, double median) {
  return value < 0.7 * median || value > 1.3 * median;
}

static void reportStats(const ncclComm* comm, const LocalInfo* rankInfo, const RankMeasurements* measurements,
                        double* sorted, bool cross, bool complete, Metric metric) {
  if (comm->rank != 0) return;
  const char* mode = cross ? "cross-nic" : "same-nic";
  const MetricFormat& format = metricFormat(metric);
  const int precision = format.precision;
  double minimum = 0, median = 0, maximum = 0;
  int measuredRanks = computeStats(measurements, comm->nRanks, cross, sorted, minimum, median, maximum);
  if (measuredRanks == 0) return;
  auto outlier = [&](double value) {
    return metric == Metric::Latency ? value > 1.3 * median : bandwidthOutlier(value, median);
  };
  DIAG_PRINT("NCCL DIAG [%s] net %s: %.*f/%.*f/%.*f %s min/median/max %s %s (across %d ranks) in comm 0x%lx",
             !complete || outlier(minimum) || outlier(maximum) ? "INFO" : "OK", format.name, precision, minimum,
             precision, median, precision, maximum, format.unit, mode, format.label, measuredRanks,
             (unsigned long)comm->commHash);
  int outliers = 0;
  for (int rank = 0; rank < comm->nRanks; rank++) {
    double value = cross ? measurements[rank].cross : measurements[rank].direct;
    if (value < 0 || !outlier(value)) continue;
    if (++outliers > IB_BW_OUTLIER_REPORT_MAX) continue;
    DIAG_PRINT("NCCL DIAG [INFO] net %s: %s rank %d (%s): %.*f %s, >30%% %s median %.*f %s in comm 0x%lx", format.name,
               mode, rank, rankInfo[rank].hostname, precision, value, format.unit, format.deviation, precision, median,
               format.unit, (unsigned long)comm->commHash);
  }
  if (outliers > IB_BW_OUTLIER_REPORT_MAX)
    DIAG_PRINT("NCCL DIAG [INFO] net %s: %s: %d more ranks >30%% %s median in comm 0x%lx", format.name, mode,
               outliers - IB_BW_OUTLIER_REPORT_MAX, format.deviation, (unsigned long)comm->commHash);
}

// The server sends its client one status byte: 1 when the tool announces its listen socket, 0 if
// it ends without doing so. A failed send surfaces as the client's recv failure, so it is not
// tracked here.
struct ServerReadyCtx {
  ncclComm* comm;
  int clientRank;
  bool sent;
};

static void serverListenLine(const char* line, void* opaque) {
  ServerReadyCtx* ctx = static_cast<ServerReadyCtx*>(opaque);
  if (ctx->sent || strstr(line, "Waiting for client") == nullptr) return;
  bool ready = true;
  ctx->sent = true;
  (void)bootstrapSend(ctx->comm->bootstrap, ctx->clientRank, IB_BW_SERVER_READY_TAG, &ready, sizeof(ready));
}

// Returns client-measured Gbit/s or microseconds (identical on both endpoints, see syncPair),
// or -1 when the pair produced no measurement.
static double runPair(ncclComm* comm, const LocalInfo* rankInfo, int serverRank, int clientRank, bool cross,
                      Metric metric, int toolTimeout) {
  bool isServer = comm->rank == serverRank;
  int peer = isServer ? clientRank : serverRank;
  const LocalInfo& serverInfo = rankInfo[serverRank];
  const LocalInfo& clientInfo = rankInfo[clientRank];

  bool cudaEnabled = metric == Metric::Bandwidth && serverInfo.cuda && clientInfo.cuda;
  bool dmabufEnabled = cudaEnabled && serverInfo.dmabuf && clientInfo.dmabuf;

  const LocalInfo& local = rankInfo[comm->rank];
  int port = benchmarkPort(comm, comm->peerInfo[serverRank].nvmlDev);
  const int64_t qps = metric == Metric::Bandwidth ? qpsPerConnection(comm) : 1;
  if (qps < 1 || qps > INT_MAX) {
    DIAG_PRINT("NCCL DIAG [INFO] net bw: invalid qps parameter=%ld in comm 0x%lx", (long)qps,
               (unsigned long)comm->commHash);
    return -1;
  }
  char command[IB_BW_COMMAND_BYTES] = "";
  const char* detail = nullptr;
  double sample = -1;
  if (!buildCommand(command, sizeof(command), isServer, local, serverInfo, cudaEnabled, dmabufEnabled, comm->cudaDev,
                    port, (int)qps, metric)) {
    detail = "cannot build command";
  }

  if (isServer) {
    ServerReadyCtx ready = {comm, clientRank, false};
    if (detail == nullptr)
      detail = toolFailure(ncclDiagChildRunStream(command, toolTimeout, nullptr, 0, serverListenLine, &ready));
    if (!ready.sent) { // command build failed, or the tool ended without announcing its socket
      bool serverUp = false;
      (void)bootstrapSend(comm->bootstrap, clientRank, IB_BW_SERVER_READY_TAG, &serverUp, sizeof(serverUp));
    }
    if (detail != nullptr) {
      DIAG_PRINT("NCCL DIAG [INFO] net %s: mode=%s server_rank=%d server_host=%s server_device=%s client_rank=%d "
                 "client_host=%s client_device=%s %s in comm 0x%lx",
                 metricName(metric), cross ? "cross" : "same", serverRank, serverInfo.hostname, serverInfo.device,
                 clientRank, clientInfo.hostname, clientInfo.device, detail, (unsigned long)comm->commHash);
    }
  } else {
    char output[IB_BW_TOOL_OUTPUT_BYTES];
    // Receive the status byte even after a local failure, or it corrupts a later phase.
    bool serverReady = false;
    if (bootstrapRecv(comm->bootstrap, serverRank, IB_BW_SERVER_READY_TAG, &serverReady, sizeof(serverReady)) !=
        ncclSuccess) {
      if (detail == nullptr) detail = "cannot receive the server status";
    } else if (!serverReady && detail == nullptr) {
      detail = "server did not start";
    }
    if (detail == nullptr)
      detail = toolFailure(ncclDiagChildRun(command, toolTimeout, output, IB_BW_TOOL_OUTPUT_BYTES));
    if (detail == nullptr) {
      double value;
      bool parsed = metric == Metric::Bandwidth ? parseBandwidth(output, value) : parseLatency(output, value);
      if (parsed) sample = value;
      else detail = metric == Metric::Bandwidth ? "no bandwidth data" : "no 64 B write latency data";
    }
    if (detail != nullptr) {
      DIAG_PRINT("NCCL DIAG [INFO] net %s: mode=%s server_rank=%d server_host=%s server_device=%s client_rank=%d "
                 "client_host=%s client_device=%s "
                 "memory=%s %s in comm 0x%lx",
                 metricName(metric), cross ? "cross" : "same", serverRank, serverInfo.hostname, serverInfo.device,
                 clientRank, clientInfo.hostname, clientInfo.device,
                 cudaEnabled ? (dmabufEnabled ? IB_BW_GPU_MEMORY "+dmabuf" : IB_BW_GPU_MEMORY) : "host", detail,
                 (unsigned long)comm->commHash);
    }
  }
  // A ping-pong latency needs both tools to finish, even if the client printed a result first.
  if (!syncPair(comm, isServer, peer, sample, metric == Metric::Latency && detail != nullptr)) {
    DIAG_PRINT("NCCL DIAG [INFO] net %s: cannot exchange the measurement with rank %d in comm "
               "0x%lx",
               metricName(metric), peer, (unsigned long)comm->commHash);
    return -1;
  }
  return sample;
}

static uint64_t benchmarkDeadline() {
  int64_t timeout = ncclParamDiagIbBwTimeout();
  if (timeout < 1) timeout = IB_BW_TIMEOUT_SEC;
  uint64_t start = clockNano();
  uint64_t seconds = std::min<uint64_t>(timeout, (UINT64_MAX - start) / 1000000000ULL);
  return start + seconds * 1000000000ULL;
}

// Each phase opens with a vote that keeps phases in lockstep and stops all ranks together when the
// allocated time runs out. Pair failures report locally; the return value is transport health only.
static bool runSchedule(ncclComm* comm, const LocalInfo* rankInfo, bool* votes, bool useCrossNic,
                        RankMeasurements& result, bool& allPairsRan, Metric metric, uint64_t deadlineNs) {
  double directSum = 0, crossSum = 0;
  int directCount = 0, crossCount = 0;
  bool complete = true;
  result = {-1, -1};
  for (int phase = 0; phase < 2; phase++) {
    bool transportOk = true;
    uint64_t now = clockNano();
    bool beforeDeadline = allRanksOk(comm, votes, now < deadlineNs, transportOk);
    if (!transportOk) return false;
    if (!beforeDeadline) {
      if (comm->rank == 0) {
        DIAG_PRINT("NCCL DIAG [INFO] net %s: test unable to complete in allocated time; ran %d of %d test "
                   "phases in comm 0x%lx",
                   metricName(metric), phase, 2, (unsigned long)comm->commHash);
      }
      complete = false;
      break;
    }
    bool cross = useCrossNic && phase == 0; // the cross rotation runs in phase 0, device-aligned in 1
    int serverRank, clientRank;
    if (!findPair(comm, rankInfo, phase, cross, serverRank, clientRank)) continue;
    // Round up the remaining phase budget to whole seconds for the child watchdog.
    int toolTimeout = (int)std::min<uint64_t>(1 + (deadlineNs - now - 1) / 1000000000ULL, IB_BW_TIMEOUT_SEC);
    double sample = runPair(comm, rankInfo, serverRank, clientRank, cross, metric, toolTimeout);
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

static bool commUsesCrossNic(const ncclComm* comm) {
  for (int algo = 0; algo < NCCL_NUM_ALGORITHMS; algo++) {
    if (comm->graphs[algo].nChannels > 0 && comm->graphs[algo].crossNic != 0) return true;
  }
  return false;
}

} // namespace

void ncclDiagRunIbWriteBw(ncclComm* comm) {
  if (comm == nullptr || comm->peerInfo == nullptr || comm->nodeRanks == nullptr || comm->nRanks <= 0) return;
  LocalInfo* rankInfo = nullptr;
  bool* votes = nullptr;
  RankMeasurements* allMeasurements = nullptr;
  double* sorted = nullptr;
  bool useCrossNic = false;

  // Pre-collective allocations: a rank that cannot allocate its gather buffers cannot join any
  // exchange either way (same exposure as the p2p check's setupResults buffer).
  if (ncclCalloc(&rankInfo, comm->nRanks) != ncclSuccess || ncclCalloc(&votes, comm->nRanks) != ncclSuccess ||
      ncclCalloc(&allMeasurements, comm->nRanks) != ncclSuccess || ncclCalloc(&sorted, comm->nRanks) != ncclSuccess) {
    DIAG_PRINT("NCCL DIAG [INFO] net bw: cannot allocate diagnostic state in comm 0x%lx",
               (unsigned long)comm->commHash);
    goto cleanup;
  }
  discoverLocal(comm, &rankInfo[comm->rank]);
  if (bootstrapAllGather(comm->bootstrap, rankInfo, sizeof(LocalInfo)) != ncclSuccess) {
    DIAG_PRINT("NCCL DIAG [INFO] net bw: cannot share local configuration in comm 0x%lx",
               (unsigned long)comm->commHash);
    goto cleanup;
  }
  // Gathered data is identical everywhere, so all ranks take this exit together.
  for (int rank = 0; rank < comm->nRanks; rank++) {
    if (rankInfo[rank].setupFailed) {
      if (comm->rank == 0)
        DIAG_PRINT(
          "NCCL DIAG [INFO] net bw: setup failed on rank %d; skipping bandwidth and 64 B write latency in comm 0x%lx",
          rank, (unsigned long)comm->commHash);
      goto cleanup;
    }
    // Validate received strings before comparisons, logging, or command construction.
    if (!isSafeShellArgument(rankInfo[rank].hostname, sizeof(rankInfo[rank].hostname)) ||
        !isSafeShellArgument(rankInfo[rank].device, sizeof(rankInfo[rank].device))) {
      if (comm->rank == 0)
        DIAG_PRINT("NCCL DIAG [INFO] net bw: invalid hostname or device on rank %d in comm 0x%lx", rank,
                   (unsigned long)comm->commHash);
      goto cleanup;
    }
  }

  if (comm->rank == 0) {
    // A rank with multiple devices only measures its first one; make the coverage gap visible.
    for (int rank = 0; rank < comm->nRanks; rank++) {
      if (rankInfo[rank].deviceCount <= 1) continue;
      DIAG_PRINT("NCCL DIAG [INFO] net bw: multiple net devices per rank detected, only the first device is "
                 "tested in comm 0x%lx",
                 (unsigned long)comm->commHash);
      break;
    }
    // Ranks sharing a device measure it concurrently, splitting its bandwidth.
    bool shared = false;
    for (int node = 0; node < comm->nNodes && !shared; node++) {
      for (const DeviceGroup& group : nodeInventory(comm, rankInfo, node)) {
        if (group.ranks.size() > 1) {
          shared = true;
          break;
        }
      }
    }
    if (shared)
      DIAG_PRINT("NCCL DIAG [INFO] net bw: net devices are shared across ranks, concurrent use can lower the "
                 "bandwidth in comm 0x%lx",
                 (unsigned long)comm->commHash);
  }

  // Pairings are a pure function of the gathered rankInfo, so all ranks stay in lockstep.
  useCrossNic = commUsesCrossNic(comm);
  {
    uint64_t deadline = benchmarkDeadline();
    for (Metric metric : {Metric::Bandwidth, Metric::Latency}) {
      bool complete;
      if (!runSchedule(comm, rankInfo, votes, useCrossNic, allMeasurements[comm->rank], complete, metric, deadline))
        goto bootstrapError;
      if (bootstrapAllGather(comm->bootstrap, allMeasurements, sizeof(RankMeasurements)) != ncclSuccess)
        goto bootstrapError;
      reportStats(comm, rankInfo, allMeasurements, sorted, false, complete, metric);
      if (useCrossNic) reportStats(comm, rankInfo, allMeasurements, sorted, true, complete, metric);
    }
  }

cleanup:
  free(sorted);
  free(allMeasurements);
  free(votes);
  free(rankInfo);
  // Observational check: findings were already reported via DIAG_PRINT; nothing is returned.
  return;
bootstrapError:
  DIAG_PRINT("NCCL DIAG [INFO] net bw: bootstrap failure, aborting check in comm 0x%lx", (unsigned long)comm->commHash);
  goto cleanup;
}

#endif // NCCL_OS_LINUX
