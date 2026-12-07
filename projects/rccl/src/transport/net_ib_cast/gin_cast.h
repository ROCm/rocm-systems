/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2016-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#ifndef _NCCL_NET_IB_GIN_H_
#define _NCCL_NET_IB_GIN_H_

#include <stddef.h>
#include <stdint.h>
#include "nccl.h"
#include "plugin/nccl_net.h"

// WRITE_WITH_IMM type tags. Operands live in the mailbox slot, not in imm_data.
#define IBCAST_GIN_IMM_ATOMIC 1u
#define IBCAST_GIN_IMM_GET 2u
#define IBCAST_GIN_IMM_GET_DATA 3u

// Mailbox ring depth: GIN proxy queue size is capped by NCCL_NET_MAX_REQUESTS.
#define IBCAST_GIN_MAILBOX_DEPTH NCCL_NET_MAX_REQUESTS

// One cache-line slot. Origin fills it, then WRITE_WITH_IMM to the peer ring.
struct IbCastGinMailboxSlot {
  uint64_t cellAddr;  // ATOMIC: target VA of the u64 signal cell
  uint64_t addend;
  uint64_t srcAddr;  // GET: target VA of the source window
  uint64_t dstAddr;  // GET: origin VA of the destination window
  uint64_t size;
  uint32_t dstRkey;
  uint32_t signalOp;
  uint32_t isCuda;
  uint32_t _pad0;
  uint64_t _pad1;
};
static_assert(sizeof(struct IbCastGinMailboxSlot) == 64, "mailbox slot is one cache line");

struct CastIbGinCollComm {
  void* ctx;
  int rank;
  int nranks;
  void* recvComm;
  void* sendComm;
  int dev;
  volatile uint32_t* abortFlag;
  struct {
    struct ibv_context* context;
    struct ibv_pd* pd;
  } ib;
  ncclResult_t (*getProperties)(int dev, void* props);
  ncclResult_t (*allGather)(struct CastIbGinCollComm* cComm, void* srcBuf, void* recvBuf, size_t len);
  ncclResult_t (*allToAll)(struct CastIbGinCollComm* cComm, void* srcBuf, void* recvBuf, size_t len);
  ncclResult_t (*getGidIndex)(struct ibv_context* context, uint8_t portNum, struct ibv_port_attr* portAttr,
                              int* gidIndex);
  // Symmetric MRs registered on this coll comm; write-only GET looks up lkey by VA.
  void* rmaMrHead;
};

#endif
