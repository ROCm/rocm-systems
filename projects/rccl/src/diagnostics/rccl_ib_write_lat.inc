/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// [RCCL] Included at the end of ib_write_bw.cc, so the latency check reuses its file-static helpers (pairing, ports,
// plugin and sysfs checks, votes, the server-ready handshake) without changing them. See rccl_ib_diag.h.

#include <memory>

RCCL_PARAM(DiagIbMemory, "DIAGNOSTICS_IB_MEMORY", 0);
RCCL_PARAM(DiagIbLatTimeout, "DIAGNOSTICS_IB_LAT_TIMEOUT", 5);

#define IB_LAT_PAYLOAD_BYTES 64
#define IB_LAT_ITERS 1000

thread_local rcclDiagIbMemory rcclDiagIbBwMemory = rcclDiagIbMemoryAuto;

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

// Like discoverLocal, but probes ib_write_lat, so a missing ib_write_bw does not stop this check.
static void discoverLatency(ncclComm* comm, LocalInfo* local) {
  memset(local, 0, sizeof(*local));
  const char* failure = nullptr;
  char output[IB_BW_TOOL_OUTPUT_BYTES] = "";
  int count = 0, device = -1;
  ncclNetProperties_t properties = {};
  if (gethostname(local->hostname, sizeof(local->hostname) - 1) != 0) failure = "cannot determine local hostname";
  if (failure == nullptr) {
    int probeExit = ncclDiagChildRun("ib_write_lat --help", IB_BW_TIMEOUT_SEC, output, IB_BW_TOOL_OUTPUT_BYTES);
    if (probeExit == 127) failure = "ib_write_lat not found";
    if (probeExit == 124) failure = "capability probe timed out";
  }
  if (failure == nullptr && (comm->ncclNet == nullptr || !pluginSupportsIb(comm->ncclNet->name)))
    failure = "selected network plugin does not support IB";
  if (failure == nullptr &&
      (comm->ncclNet->devices(&count) != ncclSuccess || count <= 0 || comm->topo == nullptr || comm->nChannels <= 0))
    failure = "no usable IB device";
  if (failure == nullptr &&
      (ncclTopoGetLocalNet(comm->topo, comm->rank, /*channelId=*/0, nullptr, &device) != ncclSuccess || device < 0 ||
       device >= count || comm->ncclNet->getProperties(device, &properties) != ncclSuccess))
    failure = "cannot select a local network device";
  if (failure == nullptr) {
    const char* end = properties.name == nullptr ? nullptr : strchr(properties.name, '+');
    size_t length = properties.name == nullptr ? 0 : (end ? (size_t)(end - properties.name) : strlen(properties.name));
    if (!resolveDeviceName(properties.name, length, local->device)) failure = "cannot resolve the selected IB device";
  }
  if (failure != nullptr) {
    DIAG_PRINT("NCCL DIAG [INFO] net lat: %s in comm 0x%lx", failure, (unsigned long)comm->commHash);
    local->setupFailed = true;
    return;
  }
  local->cuda = comm->cudaDev >= 0 && strstr(output, IB_BW_GPU_FLAG) != nullptr;
  local->dmabuf = local->cuda && comm->dmaBufSupport && strstr(output, IB_BW_GPU_DMABUF_FLAG) != nullptr;
  local->deviceCount = 1;
  local->port = properties.port;
}

static bool buildLatencyCommand(char* out, int outSize, bool server, const LocalInfo& local,
                                const LocalInfo& serverInfo, bool gpu, bool dmabuf, int cudaDev, int port) {
  if (!isSafeShellArgument(local.device, sizeof(local.device)) ||
      (!server && !isSafeShellArgument(serverInfo.hostname, sizeof(serverInfo.hostname))))
    return false;
  char memory[80] = "";
  if (gpu)
    snprintf(memory, sizeof(memory), " " IB_BW_GPU_FLAG "=%d%s", cudaDev, dmabuf ? " " IB_BW_GPU_DMABUF_FLAG : "");
  int n = snprintf(out, outSize, "ib_write_lat -d %s -i %d -s %d -p %d -n %d%s", local.device, local.port,
                   IB_LAT_PAYLOAD_BYTES, port, IB_LAT_ITERS, memory);
  if (!server && n > 0 && n < outSize) n += snprintf(out + n, outSize - n, " %s", serverInfo.hostname);
  return n > 0 && n < outSize;
}

// perftest prints bytes, iterations, min, max and typical (median) one-way latency in us.
static bool parseLatency(const char* output, double& typical) {
  for (const char* line = output; line != nullptr && *line != '\0';) {
    const char* end = strchr(line, '\n');
    // One line at a time, since sscanf would read the numbers of a short row from the next line.
    char row[256];
    size_t length = end ? (size_t)(end - line) : strlen(line);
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

// syncPair, except that with `discard` the server echoes -1: a ping-pong needs both tools to finish, even if the
// client printed a result first.
static bool syncLatencyPair(ncclComm* comm, bool isServer, int peer, double& sample, bool discard) {
  if (!isServer) return syncPair(comm, isServer, peer, sample);
  bool ok = bootstrapRecv(comm->bootstrap, peer, IB_BW_PAIR_SYNC_TAG, &sample, sizeof(sample)) == ncclSuccess;
  if (discard) sample = -1;
  return ok && bootstrapSend(comm->bootstrap, peer, IB_BW_PAIR_SYNC_TAG, &sample, sizeof(sample)) == ncclSuccess;
}

static void reportLatency(const ncclComm* comm, const LocalInfo* rankInfo, const RankBandwidth* latency, double* sorted,
                          bool cross, bool complete, rcclDiagIbMemory pass) {
  if (comm->rank != 0) return;
  const char* mode = rcclDiagIbModeLabel(cross, pass);
  double minimum = 0, median = 0, maximum = 0;
  int measuredRanks = computeBandwidthStats(latency, comm->nRanks, cross, sorted, minimum, median, maximum);
  if (measuredRanks == 0) return;
  // Only a latency above the median is slow.
  auto slow = [median](double value) { return value > 1.3 * median; };
  DIAG_PRINT("NCCL DIAG [%s] net lat: %.2f/%.2f/%.2f us min/median/max %s 64 B write latency (across %d ranks) in "
             "comm 0x%lx",
             !complete || slow(maximum) ? "INFO" : "OK", minimum, median, maximum, mode, measuredRanks,
             (unsigned long)comm->commHash);
  int outliers = 0;
  for (int rank = 0; rank < comm->nRanks; rank++) {
    double value = cross ? latency[rank].cross : latency[rank].direct;
    if (value < 0 || !slow(value)) continue;
    if (++outliers > IB_BW_OUTLIER_REPORT_MAX) continue;
    DIAG_PRINT("NCCL DIAG [INFO] net lat: %s rank %d (%s): %.2f us, >30%% above median %.2f us in comm 0x%lx", mode,
               rank, rankInfo[rank].hostname, value, median, (unsigned long)comm->commHash);
  }
  if (outliers > IB_BW_OUTLIER_REPORT_MAX)
    DIAG_PRINT("NCCL DIAG [INFO] net lat: %s: %d more ranks >30%% above median in comm 0x%lx", mode,
               outliers - IB_BW_OUTLIER_REPORT_MAX, (unsigned long)comm->commHash);
}

// runPair for ib_write_lat: one queue pair, host memory unless the pass asks for GPU memory.
static double runLatencyPair(ncclComm* comm, const LocalInfo* rankInfo, int serverRank, int clientRank, bool cross,
                             rcclDiagIbMemory pass) {
  bool isServer = comm->rank == serverRank;
  int peer = isServer ? clientRank : serverRank;
  const LocalInfo& serverInfo = rankInfo[serverRank];
  const LocalInfo& clientInfo = rankInfo[clientRank];
  bool gpuSupported = serverInfo.cuda && clientInfo.cuda;
  bool gpu = pass == rcclDiagIbMemoryGpu && gpuSupported;
  bool dmabuf = gpu && serverInfo.dmabuf && clientInfo.dmabuf;
  int port = benchmarkPort(comm, comm->peerInfo[serverRank].nvmlDev);
  char command[IB_BW_COMMAND_BYTES] = "";
  const char* detail = rcclDiagIbMemoryFailure(pass, gpuSupported);
  double sample = -1;
  if (detail == nullptr && !buildLatencyCommand(command, sizeof(command), isServer, rankInfo[comm->rank], serverInfo,
                                                gpu, dmabuf, comm->cudaDev, port))
    detail = "cannot build command";

  if (isServer) {
    ServerReadyCtx ready = {comm, clientRank, false};
    if (detail == nullptr)
      detail = toolFailure(ncclDiagChildRunStream(command, IB_BW_TIMEOUT_SEC, nullptr, 0, serverListenLine, &ready));
    if (!ready.sent) {
      bool serverUp = false;
      (void)bootstrapSend(comm->bootstrap, clientRank, IB_BW_SERVER_READY_TAG, &serverUp, sizeof(serverUp));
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
      detail = toolFailure(ncclDiagChildRun(command, IB_BW_TIMEOUT_SEC, output, IB_BW_TOOL_OUTPUT_BYTES));
    double typical = 0;
    if (detail == nullptr && !parseLatency(output, typical)) detail = "no latency data";
    if (detail == nullptr) sample = typical;
  }
  if (detail != nullptr) {
    DIAG_PRINT("NCCL DIAG [INFO] net lat: mode=%s server_rank=%d server_host=%s server_device=%s client_rank=%d "
               "client_host=%s client_device=%s memory=%s %s in comm 0x%lx",
               cross ? "cross" : "same", serverRank, serverInfo.hostname, serverInfo.device, clientRank,
               clientInfo.hostname, clientInfo.device,
               gpu ? (dmabuf ? IB_BW_GPU_MEMORY "+dmabuf" : IB_BW_GPU_MEMORY) : "host", detail,
               (unsigned long)comm->commHash);
  }
  if (!syncLatencyPair(comm, isServer, peer, sample, isServer && detail != nullptr)) {
    DIAG_PRINT("NCCL DIAG [INFO] net lat: cannot exchange the measurement with rank %d in comm 0x%lx", peer,
               (unsigned long)comm->commHash);
    return -1;
  }
  return sample;
}

// runSchedule for ib_write_lat, with its own time limit.
static bool runLatencySchedule(ncclComm* comm, const LocalInfo* rankInfo, bool* votes, bool useCrossNic,
                               rcclDiagIbMemory pass, RankBandwidth& result, bool& allPairsRan) {
  double directSum = 0, crossSum = 0;
  int directCount = 0, crossCount = 0;
  bool complete = true;
  int64_t timeout = rcclParamDiagIbLatTimeout();
  if (timeout < 1) timeout = IB_BW_TIMEOUT_SEC;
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
    bool cross = useCrossNic && phase == 0;
    int serverRank, clientRank;
    if (!findPair(comm, rankInfo, phase, cross, serverRank, clientRank)) continue;
    double sample = runLatencyPair(comm, rankInfo, serverRank, clientRank, cross, pass);
    if (sample >= 0) {
      (cross ? crossSum : directSum) += sample;
      (cross ? crossCount : directCount)++;
    } else {
      complete = false;
    }
  }
  if (directCount > 0) result.direct = directSum / directCount;
  if (crossCount > 0) result.cross = crossSum / crossCount;
  bool transportOk;
  allPairsRan = allRanksOk(comm, votes, complete, transportOk);
  return transportOk;
}

static void runLatency(ncclComm* comm, const rcclDiagIbMemory* passes, int nPasses) {
  if (comm->peerInfo == nullptr || comm->nodeRanks == nullptr) return;
  std::vector<LocalInfo> rankInfo(comm->nRanks);
  std::vector<RankBandwidth> latency(comm->nRanks);
  std::vector<double> sorted(comm->nRanks);
  std::unique_ptr<bool[]> votes(new bool[comm->nRanks]());
  int failedRank = -1, failedRanks = 0;
  bool useCrossNic = false;

  discoverLatency(comm, &rankInfo[comm->rank]);
  if (bootstrapAllGather(comm->bootstrap, rankInfo.data(), sizeof(LocalInfo)) != ncclSuccess) goto bootstrapError;
  // Gathered data is identical everywhere, so all ranks take this exit together.
  for (int rank = 0; rank < comm->nRanks; rank++) {
    const LocalInfo& info = rankInfo[rank];
    if (!info.setupFailed && isSafeShellArgument(info.hostname, sizeof(info.hostname)) &&
        isSafeShellArgument(info.device, sizeof(info.device)))
      continue;
    if (failedRank < 0) failedRank = rank;
    failedRanks++;
  }
  if (failedRanks > 0) {
    if (comm->rank == 0)
      DIAG_PRINT("NCCL DIAG [INFO] net lat: setup failed on rank %d (%d of %d ranks) in comm 0x%lx", failedRank,
                 failedRanks, comm->nRanks, (unsigned long)comm->commHash);
    return;
  }
  useCrossNic = commUsesCrossNic(comm);
  for (int pass = 0; pass < nPasses; pass++) {
    bool allPairsRan = true;
    if (!runLatencySchedule(comm, rankInfo.data(), votes.get(), useCrossNic, passes[pass], latency[comm->rank],
                            allPairsRan))
      goto bootstrapError;
    if (bootstrapAllGather(comm->bootstrap, latency.data(), sizeof(RankBandwidth)) != ncclSuccess) goto bootstrapError;
    reportLatency(comm, rankInfo.data(), latency.data(), sorted.data(), /*cross=*/false, allPairsRan, passes[pass]);
    if (useCrossNic)
      reportLatency(comm, rankInfo.data(), latency.data(), sorted.data(), /*cross=*/true, allPairsRan, passes[pass]);
  }
  return;
bootstrapError:
  DIAG_PRINT("NCCL DIAG [INFO] net lat: bootstrap failure, aborting check in comm 0x%lx",
             (unsigned long)comm->commHash);
}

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
  runLatency(comm, passes, nPasses);
}
