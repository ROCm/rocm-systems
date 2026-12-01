/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#ifndef RCCL_NET_IB_GIN_WO_INSPECT_H_
#define RCCL_NET_IB_GIN_WO_INSPECT_H_

#include <stdint.h>
#include "nccl.h"

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Test-only checks of the net_ib GIN write-only signal path (RCCL_GIN_WRITE_ONLY),
 * run on fake verbs: three in-process ranks, puts and signals copied in memory.
 */

struct ncclGinIbWoTestResult {
  int atomicsPosted;        /* atomic work requests seen by the fake NIC */
  int readsPosted;          /* RDMA READ work requests seen by the fake NIC */
  int signalWordWrittenEarly; /* a signal word changed before the target proxy ran */
  int putDataOk;            /* put payloads landed on the target */
  uint64_t idSignal;        /* INC x3 (ranks 0, 0 and 1) on one word */
  uint64_t vaSignal;        /* ADD 5 + ADD 7 (ranks 2 and 0) on another word */
  uint64_t wrapSignal;      /* final value after more INCs than ring slots */
  uint64_t wrapExpected;
  ncclResult_t igetResult;  /* get in write-only mode */
  int iflushNull;           /* flush returned no request */
};

/* Runs the scenario and fills out; returns the first unexpected error. */
ncclResult_t ncclGinIbWoTestSignalPath(struct ncclGinIbWoTestResult* out);

/* Descriptor key round trip; returns 1 if key encodes, 0 if rejected. */
int ncclGinIbWoTestKey(uint32_t ordinal, uint64_t offset, uint32_t* ordinalOut, uint64_t* offsetOut);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* RCCL_NET_IB_GIN_WO_INSPECT_H_ */
