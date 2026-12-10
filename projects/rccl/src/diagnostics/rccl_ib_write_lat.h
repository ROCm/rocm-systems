/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#ifndef RCCL_DIAG_IB_WRITE_LAT_H_
#define RCCL_DIAG_IB_WRITE_LAT_H_

struct ncclComm;

// [RCCL] 64-byte RDMA write latency, measured with ib_write_lat on the pairs and in the time budget of the
// ib_write_bw diagnostic (ib_write_bw.cc), after its bandwidth report.

struct rcclIbWriteLatRank {
  const char* hostname;
  double direct; // average one-way latency in us, or -1 without a measurement
  double cross;
};

// Builds the ib_write_lat command line; the client form appends the server hostname. Returns false on unsafe
// names or truncation.
bool rcclIbWriteLatCommand(char* out, int outSize, bool server, const char* device, int ibPort, int tcpPort,
                           const char* serverHost);

// Extracts the typical (median) one-way latency in us from the ib_write_lat result row.
bool rcclIbWriteLatParse(const char* output, double& typical);

// Prints the latency summary and the ranks more than 30% above the median. Only rank 0 prints.
void rcclIbWriteLatReport(const ncclComm* comm, const rcclIbWriteLatRank* ranks, bool cross, bool complete);

#endif
