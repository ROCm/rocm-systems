/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#ifndef RCCL_NET_IB_CAST_INSPECT_H_
#define RCCL_NET_IB_CAST_INSPECT_H_

#include <stdint.h>
#include "net_ib_limits.h"
#include "plugin/nccl_net.h"  /* NCCL_NET_MAX_DEVS_PER_NIC */

#ifdef __cplusplus
#include "nccl.h"  /* ncclResult_t */
extern "C" {
#else
#include "nccl.h"
#endif

/*
 * Test-only introspection API for the net-ib-cast WRR scheduler.
 * Shared between librccl.so and the unit tests so the struct layout
 * and signatures cannot diverge.
 */

struct ncclIbCastSchedState {
  int nqps;
  int qpIndex;          /* current WRR cursor */
  int initTotTokens;
  int initQpTokens[NCCL_IB_MAX_QPS];
  int activeTotTokens;
  int activeQpTokens[NCCL_IB_MAX_QPS];
  uint32_t splitDataMin;
  bool schedInit;        /* true once IbCastQpSchedUpdateTx has fired */
  bool schedEnable;
  bool doWrr;
  bool splitData;
};

/* Copy scheduler state out of a connected sendComm.
 * Returns ncclInvalidArgument on null pointers. */
ncclResult_t ncclIbCastGetSchedState(void* sendComm, struct ncclIbCastSchedState* out);

/* *out is 1 when optional recv completion is enabled. */
ncclResult_t ncclIbCastGetOptRecvCompletion(void* comm, int* out);

/* Force-initialize the WRR token table, bypassing RTT-driven scheduling.
 * nqps must match the connection's nqps. */
ncclResult_t ncclIbCastSetTokens(void* sendComm, const int* qpTokens, int nqps);

/* Override schedParms; takes effect on the next isend, no reconnect needed. */
ncclResult_t ncclIbCastSetSchedParms(void* sendComm, bool schedEnable, bool doWrr, bool splitData,
                                     uint32_t splitDataMin);

/* ── Hardware capabilities of a vNic device, probed once and cached. ── */
struct ncclIbCastDeviceCaps {
  bool udSupported;
  bool rdmaReadSupported;
  bool atomicSupported;
};

ncclResult_t ncclIbCastGetDeviceCaps(int dev, struct ncclIbCastDeviceCaps* out);

/* ── UDMA pinning shared helpers and introspection ── */

/* Normalize a raw UDMA count from the driver.  A zero value (driver too old
 * or symbol unavailable) falls back to 2 to match legacy 2-engine behavior.
 * The UDMA mask is a uint8_t, so at most 8 engines (bits 0-7) are addressable;
 * clamp to avoid shifting a bit off the end.
 * Used by both init.cc (production) and unit tests. */
#define NCCL_IB_CAST_UDMA_MAX_ENGINES ((uint8_t)(sizeof(uint8_t) * 8))
static inline uint8_t ncclIbCastNormalizeUdmaCount(uint8_t raw) {
  if (raw == 0) return 2;
  return (raw > NCCL_IB_CAST_UDMA_MAX_ENGINES) ? NCCL_IB_CAST_UDMA_MAX_ENGINES : raw;
}

/* Compute the single-bit UDMA mask for the next channel/QP in a round-robin
 * sequence.  *cursor is the current engine index (0-based) and is advanced to
 * the next engine on return.  This is the exact function called by both the
 * production QP-creation path (ncclIbCreateQpIonic) and the test inspect API,
 * so host-only unit tests cover the shipped code path.
 * Returns mask = 1u << old_cursor. */
static inline uint8_t ncclIbCastUdmaRoundRobinMask(uint8_t udmaCount, uint8_t* cursor) {
  uint8_t mask = 1u << (*cursor);
  *cursor = (*cursor + 1) % udmaCount;
  return mask;
}

/* Simulates the UDMA round-robin assignment for nChannels channels on a device
 * with udmaCount UDMA engines. Writes the assigned UDMA mask (1u << udId) for
 * each channel into outMasks[0..nChannels-1].
 * Returns ncclInvalidArgument if pointers are null, udmaCount==0, or nChannels<=0. */
ncclResult_t ncclIbCastTestUdmaRoundRobin(uint8_t udmaCount, int nChannels, uint8_t* outMasks);

/* Returns the udmaCount stored on physical device ibDevN (0-based).
 * Returns 0 if ibDevN is out of range. */
uint8_t ncclIbCastTestGetDevUdmaCount(int ibDevN);

/* ── Test-only wrappers over internal static helpers (host-only, no HW). ── */
ncclResult_t ncclIbCastTestGetPlaneIndex(int devPlane, int16_t* count, int16_t* planes, int16_t* idx);
int ncclIbCastTestGidSameSubnet(const uint8_t localGid[16], const uint8_t remoteGid[16], int prefixLen);
int ncclIbCastTestSubnetMatchesAny(const uint8_t localGid[16], const uint8_t* remoteGids, int nRemote, int prefixLen);

/* IbCastSpeed(active_speed|active_speed_ex bitmask) -> Mb/s, via the static ibvSpeeds[] table. */
int ncclIbCastTestSpeed(int speed);

/* *fromQuery is 1 if IbCastDevs[dev].speed came from ibv_query_port_speed(),
 * 0 if it came from the active_speed(_ex)/active_width fallback.
 * Returns ncclInvalidArgument if dev is out of range or fromQuery is null. */
ncclResult_t ncclIbCastTestSpeedSource(int dev, int* fromQuery);

/* Number of raw (pre-merge) devices in IbCastDevs[], i.e. the valid range
 * [0, ncclIbCastTestGetNDevs()) for ncclIbCastTestSpeedSource()'s dev arg. */
int ncclIbCastTestGetNDevs(void);

/* GRH (global route header) state per active QP, read back from the driver.
 * isGlobal is queried from the live QP via ibv_query_qp (ah_attr.is_global), so
 * it reflects what the driver actually programmed at RTR, not just intent.
 * linkLayer is the rtrAttr.linkLayer used to configure the QP. */
struct ncclIbCastGrhState {
  int      nqps;
  uint8_t  linkLayer[NCCL_IB_MAX_QPS];  /* IBV_LINK_LAYER_ETHERNET (RoCE) / _INFINIBAND */
  uint8_t  isGlobal[NCCL_IB_MAX_QPS];   /* ah_attr.is_global read back from the QP */
  bool     queryOk[NCCL_IB_MAX_QPS];    /* false if ibv_query_qp failed for this QP */
  uint32_t qpNum[NCCL_IB_MAX_QPS];      /* ibv_qp.qp_num for CI diagnostics */
};

/* Copy per-QP GRH state out of a connected send or recv comm.
 * Returns ncclInvalidArgument on null pointers. */
ncclResult_t ncclIbCastGetGrhState(void* sendComm, struct ncclIbCastGrhState* out);

/* ── UDMA pinning introspection (HW: reads per-QP UDMA index from driver). ── */

struct ncclIbCastUdmaState {
  int      nqps;                          /* number of active QPs */
  uint8_t  udmaCount;                     /* from capsProvider.ionic.udmaCount */
  uint8_t  udmaIdx[NCCL_IB_MAX_QPS];     /* per-QP UDMA index read back via ionic_dv_qp_get_udma_idx */
  bool     queryOk[NCCL_IB_MAX_QPS];     /* false if readback unavailable for this QP */
};

/* Copy per-QP UDMA pinning state out of a connected sendComm.
 * Returns ncclInvalidArgument on null pointers. */
ncclResult_t ncclIbCastGetUdmaState(void* sendComm, struct ncclIbCastUdmaState* out);

/* Test-only. hostMem is the flush dummy payload; gpuMem is device dev's RO=0
 * scratchpad, or null when that device has none. recvComm is an IbCastAccept comm. */
ncclResult_t ncclIbCastGdrFlushGetScratch(void* recvComm, int dev, int** hostMem, int** gpuMem);

/* ── Multiplane test-only wrappers (host-only, no HW). ── */

/* Convert an IPv4 or IPv6 address string to the 16-byte ibv_gid representation.
 * IPv4 addresses are stored as IPv4-mapped IPv6 (::ffff:x.x.x.x).
 * Returns ncclInvalidArgument on unparseable input. */
ncclResult_t ncclIbCastTestIpToGid(const char* ipStr, uint8_t gid[16]);

/* Convert a 16-byte GID to colon-separated hex string
 * (e.g. "fe80:0000:...:0002").  buf must be at least 40 bytes. */
void ncclIbCastTestGidToString(const uint8_t gid[16], char* buf, int bufLen);

/* Reset multiplane module state so IbCastMultiplaneLoad() can be called again.
 * Test-only: not thread-safe, must not be called while other threads may be
 * loading or querying multiplane state. */
void ncclIbCastTestMultiplaneReset(void);

/* ── Resiliency state introspection (requires ENABLE_FAULT_INJECTION) ── */
#ifdef ENABLE_FAULT_INJECTION

struct ncclIbCastResiliencyState {
  bool recoveryEnabled;
  bool inProgress;
  int outstandingRequests;
  int outstandingRecovery;
  int ndevs;
  int devState[NCCL_NET_MAX_DEVS_PER_NIC];
  int recoveryCount[NCCL_NET_MAX_DEVS_PER_NIC];
};

/* Fills out with the current resiliency state of the communicator.
 * sendComm must have resiliency enabled (NCCL_IB_RESILIENCY_PORT_FAILOVER=1).
 * Returns ncclInvalidArgument if resiliency context is NULL. */
ncclResult_t ncclIbCastGetResiliencyState(void* sendComm, struct ncclIbCastResiliencyState* out);

/* Returns the number of times IbCastResiliencyRepostRequest was called
 * (i.e. selective retransmit count). Counter is stored in the resiliency
 * context and incremented in p2p_resiliency.cc. */
ncclResult_t ncclIbCastGetRepostCount(void* sendComm, int* out);

#endif /* ENABLE_FAULT_INJECTION */


/* Host-only checks for the net_ib error-path port (AICOMRCCL-2750).
 * No NIC: the helpers build the arguments and call the real functions. */

/* Returns IbCastReqTypeStr[NCCL_NET_IB_REQ_GIN_IGET] ("IGet"). A short array
 * would read out of bounds here, not return NULL. */
const char* ncclIbCastTestGinIgetName(void);

/* Two CQEs, success then error, with devBases[1] left NULL.
 * Returns whatever IbCastRmaIbProxyTest returns. */
ncclResult_t ncclIbCastTestRmaProxyErrorCompletion(void);

/* wc->wr_id == NET_IB_MAX_REQUESTS on the receiver error path.
 * The fixed bound rejects it with ncclInternalError. */
ncclResult_t ncclIbCastTestRecvWrIdBound(void);

/* GIN allgather must poll the posted receive while isend is still returning
 * NULL (CTS not ready). *recvPolledBeforeSend is 1 when that happens.
 * Returns the allgather result. Not thread-safe: it swaps netIbCast ops. */
ncclResult_t ncclIbCastTestGinAllGatherPollsRecv(int* recvPolledBeforeSend);


#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* RCCL_NET_IB_CAST_INSPECT_H_ */
