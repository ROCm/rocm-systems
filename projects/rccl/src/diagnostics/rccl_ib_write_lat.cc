/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#include "rccl_ib_write_lat.h"

#include "os.h"

#if defined(NCCL_OS_LINUX)

#include "comm.h"
#include "diagnostics_log.h"

#include <algorithm>
#include <vector>
#include <math.h>
#include <stdio.h>
#include <string.h>

#define IB_LAT_PAYLOAD_BYTES 64
#define IB_LAT_ITERS 1000
// Per-rank outlier lines printed per mode before the remainder is reported as one count.
#define IB_LAT_OUTLIER_REPORT_MAX 8

static bool isSafeLatArgument(const char* name) {
  size_t length = name == nullptr ? 0 : strlen(name);
  if (length == 0 || name[0] == '-') return false;
  return strspn(name, "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-") == length;
}

bool rcclIbWriteLatCommand(char* out, int outSize, bool server, const char* device, int ibPort, int tcpPort,
                           const char* serverHost) {
  if (!isSafeLatArgument(device) || (!server && !isSafeLatArgument(serverHost))) return false;
  // One ping-pong stream in host memory, also on systems with GPU-enabled perftest.
  int n = snprintf(out, outSize, "ib_write_lat -d %s -i %d -s %d -p %d -n %d", device, ibPort, IB_LAT_PAYLOAD_BYTES,
                   tcpPort, IB_LAT_ITERS);
  if (!server && n > 0 && n < outSize) {
    n += snprintf(out + n, outSize - n, " %s", serverHost);
  }
  return n > 0 && n < outSize;
}

// perftest prints bytes, iterations, min, max and typical (median) one-way latency in us.
bool rcclIbWriteLatParse(const char* output, double& typical) {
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

void rcclIbWriteLatReport(const ncclComm* comm, const rcclIbWriteLatRank* ranks, bool cross, bool complete) {
  if (comm->rank != 0) return;
  const char* mode = cross ? "cross-nic" : "same-nic";
  std::vector<double> sorted;
  for (int rank = 0; rank < comm->nRanks; rank++) {
    double value = cross ? ranks[rank].cross : ranks[rank].direct;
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
    double value = cross ? ranks[rank].cross : ranks[rank].direct;
    if (value < 0 || !outlier(value)) continue;
    if (++outliers > IB_LAT_OUTLIER_REPORT_MAX) continue;
    DIAG_PRINT("NCCL DIAG [INFO] net lat: %s rank %d (%s): %.2f us, >30%% above median %.2f us in comm 0x%lx", mode,
               rank, ranks[rank].hostname, value, median, (unsigned long)comm->commHash);
  }
  if (outliers > IB_LAT_OUTLIER_REPORT_MAX)
    DIAG_PRINT("NCCL DIAG [INFO] net lat: %s: %d more ranks >30%% above median in comm 0x%lx", mode,
               outliers - IB_LAT_OUTLIER_REPORT_MAX, (unsigned long)comm->commHash);
}

#endif // NCCL_OS_LINUX
