/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 ************************************************************************/

#ifndef RCCL_TRANSPORT_MSEG_WR_MSEG_H_
#define RCCL_TRANSPORT_MSEG_WR_MSEG_H_

#include <string.h>

// Same selector as ibvwrap.h. Host tests compile against ibvcore.h.
#ifdef NCCL_BUILD_RDMA_CORE
#include <infiniband/verbs.h>
#else
#include "ibvcore.h"
#endif

#include "seg_mseg.h"

// RCCL: verbs fill for one slice of a local and a remote segment table. The caller links the chain and writes its
// own tail (signal, imm).
static inline void rcclIbSegFillWr(const struct rcclIbSegTable* local, uint32_t lkey,
                                   const struct rcclIbSegTable* remote, uint32_t rkey,
                                   const struct rcclIbSegSlice* slice, enum ibv_wr_opcode opcode,
                                   struct ibv_send_wr* wr, struct ibv_sge* sge) {
  memset(wr, 0, sizeof(*wr));
  memset(sge, 0, sizeof(*sge));
  wr->opcode = opcode;
  wr->sg_list = sge;
  wr->num_sge = 1;
  wr->wr.rdma.remote_addr = remote->base + slice->remoteOff;
  wr->wr.rdma.rkey = rkey;
  sge->addr = (uintptr_t)(local->base + slice->localOff);
  sge->length = (uint32_t)slice->len;
  sge->lkey = lkey;
}

// The chain builder for every segmented post: WR count, or -1 past maxWr, past a table or with no local key. With
// covered set it stops there instead, *covered is the bytes it moves, and -1 means none.
struct rcclIbSegWrIn {
  const struct rcclIbSegTable* local;
  const uint32_t* lkeys; // indexed by local segment; NULL to use lkeyAt
  const struct rcclIbSegTable* remote;
  const uint32_t* rkeys;
  uint64_t localOff;
  uint64_t remoteOff;
  uint64_t len;
  enum ibv_wr_opcode opcode;
  int maxWr;
  uint64_t* covered;
  bool (*lkeyAt)(const void* ctx, int seg, uint32_t* lkey);
  const void* lkeyCtx;
  uint64_t wrId;
  uint64_t maxWrBytes; // 0 for no cap; else no WR moves more (a NIC's per-WR message cap)
  bool* laterSeg;      // set when a WR starts past the first segment of either table
};

static inline int rcclIbSegAppendWrs(const struct rcclIbSegWrIn* in, struct ibv_send_wr* wrs, struct ibv_sge* sges) {
  if (in == NULL || in->remote == NULL || in->rkeys == NULL) return -1;
  if (in->len == 0) return 0;
  if (wrs == NULL || sges == NULL || in->local == NULL || (in->lkeys == NULL && in->lkeyAt == NULL)) return -1;
  struct rcclIbSegCursor cur;
  rcclIbSegCursorInit(&cur, in->local, in->remote, in->localOff, in->remoteOff, in->len);
  int n = 0;
  uint64_t moved = 0;
  struct rcclIbSegSlice slice;
  while (rcclIbSegCursorNext(&cur, in->local, in->remote, &slice)) {
    uint32_t lkey;
    if (in->lkeys != NULL) {
      lkey = in->lkeys[slice.localSeg];
    } else if (!in->lkeyAt(in->lkeyCtx, slice.localSeg, &lkey)) {
      return -1;
    }
    const uint32_t rkey = in->rkeys[slice.remoteSeg];
    const bool later = slice.localSeg > 0 || slice.remoteSeg > 0;
    for (uint64_t done = 0; done < slice.len;) {
      if (n >= in->maxWr) {
        if (in->covered == NULL) return -1;
        *in->covered = moved;
        return n > 0 ? n : -1;
      }
      struct rcclIbSegSlice piece = slice;
      piece.localOff += done;
      piece.remoteOff += done;
      piece.len = slice.len - done;
      if (in->maxWrBytes != 0 && piece.len > in->maxWrBytes) piece.len = in->maxWrBytes;
      rcclIbSegFillWr(in->local, lkey, in->remote, rkey, &piece, in->opcode, &wrs[n], &sges[n]);
      wrs[n].wr_id = in->wrId;
      if (later && in->laterSeg != NULL) *in->laterSeg = true;
      if (n > 0) wrs[n - 1].next = &wrs[n];
      n++;
      done += piece.len;
      moved += piece.len;
    }
    if (in->covered != NULL && n == in->maxWr) break;
  }
  if (in->covered != NULL) {
    *in->covered = moved;
    return n > 0 ? n : -1;
  }
  if (cur.remaining != 0) return -1;
  return n;
}

#endif
